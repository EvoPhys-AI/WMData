"""Image-only causal Conv3d specialization using its last temporal weight plane."""
from types import MethodType
import torch
from torch.nn import functional as F


class ImageEncodeConv2dPatch:
    """Keep video/history calls native and leave original weights untouched.

    Enable after loading weights and moving the eval-mode VAE to its device and
    dtype. Spatial weight planes are immutable inference copies of those weights.
    """
    def __init__(self,vae,channels_last=True,implicit_padding=True,min_batch=1):
        from diffsynth.models.wan_video_vae import CausalConv3d
        if vae.training:raise ValueError('Image-only VAE encoding requires eval mode')
        self.vae=vae
        self.channels_last=channels_last
        self.implicit_padding=implicit_padding
        self.min_batch=min_batch
        self.image_call=False
        self.calls=0
        self.original_encode=vae.model.encode
        fmt=torch.channels_last if channels_last else torch.contiguous_format
        self.modules=[]
        for root in (vae.model.encoder,vae.model.conv1):
            for module in root.modules():
                if not isinstance(module,CausalConv3d):continue
                kt=module.kernel_size[0]
                if module.stride[0]!=1 or module.dilation[0]!=1 or module._padding[4]!=kt-1:continue
                weight=module.weight[:,:,kt-1].detach().contiguous(memory_format=fmt)
                self.modules.append((module,module.forward,weight))

    def enable(self):
        def encode(module,x,scale):
            self.image_call=x.shape[2]==1 and x.shape[0]>=self.min_batch
            out=self.original_encode(x,scale)
            self.image_call=False
            return out
        def wrap(original,weight):
            def forward(module,x,cache_x=None):
                if not self.image_call or x.shape[2]!=1 or cache_x is not None:
                    return original(x,cache_x)
                if torch.is_grad_enabled():raise ValueError('Image-only Conv2d encoding is inference-only')
                value=x[:,:,0].to(dtype=module.weight.dtype,device=module.weight.device)
                ph,pw=module._padding[2],module._padding[0]
                if self.implicit_padding:padding=(ph,pw)
                else:
                    value=F.pad(value,module._padding[:4])
                    padding=(0,0)
                self.calls+=1
                out=F.conv2d(value,weight,module.bias,module.stride[1:],padding,module.dilation[1:],module.groups)
                return out.unsqueeze(2)
            return forward
        self.vae.model.encode=MethodType(encode,self.vae.model)
        for module,original,weight in self.modules:module.forward=MethodType(wrap(original,weight),module)

    def disable(self):
        self.vae.model.encode=self.original_encode
        for module,original,_ in self.modules:module.forward=original
        self.image_call=False


def set_image_encode_conv2d(vae,enabled=True,channels_last=False,implicit_padding=False,min_batch=8):
    """Enable/disable image-only specialization; T>1 and decoder stay native."""
    if hasattr(vae,'_image_encode_conv2d_state'):
        state=vae._image_encode_conv2d_state
        state.disable()
        del vae._image_encode_conv2d_state
    if enabled:
        state=ImageEncodeConv2dPatch(vae,channels_last=channels_last,implicit_padding=implicit_padding,min_batch=min_batch)
        state.enable()
        vae._image_encode_conv2d_state=state
    return dict(enabled=enabled,channels_last=channels_last,implicit_padding=implicit_padding,
                min_batch=min_batch,policy='image_only_last_temporal_plane_conv2d')
