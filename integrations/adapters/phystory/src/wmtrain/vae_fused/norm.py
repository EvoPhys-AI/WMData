"""Inference-only norm/activation fusion preserving BF16 rounding stages."""
from pathlib import Path
from types import MethodType
import torch
from torch import nn

_extension=None
_silu_tables={}
_configuration=None


def configure_backend(build_directory, device):
    """Use the allocated device and an explicit private compiler directory."""
    global _configuration
    directory=Path(build_directory).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    capability=tuple(torch.cuda.get_device_capability(device))
    configuration=(directory,capability)
    if _configuration is not None and _configuration!=configuration:
        raise ValueError('A worker owns one fixed VAE normalization build/device configuration')
    _configuration=configuration


def get_silu_table(x):
    global _extension
    if _extension is None:
        if _configuration is None:
            raise ValueError('Configure a private VAE norm CUDA backend before encoding')
        from torch.utils.cpp_extension import load
        directory,(major,minor)=_configuration
        architecture=f'{major}{minor}'
        _extension=load(name=f'wmtrain_vae_norm_sm{architecture}',
            sources=[str((Path(__file__).parent/'csrc/norm_pointwise.cu').resolve())],
            build_directory=str(directory),
            extra_cuda_cflags=['-O3','-lineinfo','--fmad=false',
                              f'-gencode=arch=compute_{architecture},code=sm_{architecture}'])
    if x.device not in _silu_tables:
        _silu_tables[x.device]=_extension.make_table(x)
    return _silu_tables[x.device]


def norm_pointwise(x,gamma,scale,silu):
    if torch.is_grad_enabled() or x.dtype!=torch.bfloat16 or not x.is_cuda:
        raise ValueError('Fused VAE normalization requires no-grad CUDA BF16 input')
    table=get_silu_table(x)
    denominator=x.norm(p=2,dim=1,keepdim=True).clamp_min(1e-12)
    return _extension.forward(x,denominator.contiguous(),gamma.contiguous(),
                              table,scale,silu)


class NormPatch:
    def __init__(self,vae,*,encoder=False):
        from diffsynth.models.wan_video_vae import RMS_norm
        self.norms=[]
        self.activations=[]
        self.calls=0
        target=vae.model.encoder if encoder else vae.model.decoder
        for module in target.modules():
            if isinstance(module,RMS_norm):
                assert module.channel_first and not torch.is_tensor(module.bias) and module.bias==0
                self.norms.append((module,module.forward))
            if isinstance(module,nn.Sequential):
                children=list(module.children())
                for i in range(len(children)-1):
                    if isinstance(children[i],RMS_norm) and isinstance(children[i+1],nn.SiLU):
                        self.activations.append((module,str(i+1),children[i+1],children[i]))

    def enable(self):
        def fused(module,x):
            self.calls+=1
            return norm_pointwise(x,module.gamma,module.scale,module._vae_fused_silu)
        for module,_ in self.norms:
            module._vae_fused_silu=False
            module.forward=MethodType(fused,module)
        for parent,key,_,norm in self.activations:
            norm._vae_fused_silu=True
            parent._modules[key]=nn.Identity()

    def disable(self):
        for module,original in self.norms:
            module.forward=original
            if hasattr(module,'_vae_fused_silu'):
                del module._vae_fused_silu
        for parent,key,original,_ in self.activations:
            parent._modules[key]=original
