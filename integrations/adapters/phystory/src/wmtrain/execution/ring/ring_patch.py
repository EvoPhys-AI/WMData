"""Write normalized frames into their next convolution's causal-prefix buffer."""
from pathlib import Path
from types import MethodType
import torch
from torch.nn import functional as F


class RingPatch:
    def __init__(self, fusion, build_directory):
        from diffsynth.models.wan_video_vae import CausalConv3d, ResidualBlock, _module_parameter_dtype_device
        from torch.utils.cpp_extension import load
        from wmtrain.vae_fused import norm
        self.fusion, self.norm = fusion, norm
        self.conv_type, self.dtype_device = CausalConv3d, _module_parameter_dtype_device
        self.blocks = [m for m in fusion.vae.model.encoder.modules() if isinstance(m, ResidualBlock)]
        self.pairs = {}
        for block in self.blocks:
            for norm_index, conv_index in ((0, 2), (3, 6)):
                conv = block.residual[conv_index]
                assert conv._padding[4] == 2 and conv.stride[0] == 1
                self.pairs[block.residual[norm_index].gamma.data_ptr()] = conv
        path = Path(build_directory)
        path.mkdir(parents=True, exist_ok=True)
        major, minor = torch.cuda.get_device_capability()
        self.extension = load(name=f"wmtrain_norm_ring_sm{major}{minor}",
            sources=[str(Path(__file__).with_name("norm_ring.cu"))], build_directory=str(path),
            extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false",
                              f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"])
        self.produced = self.consumed = self.cache_views = 0

    def normalize(self, x, gamma, scale, silu):
        if gamma.data_ptr() not in self.pairs:
            return self.original_norm(x, gamma, scale, silu)
        denominator = x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
        table = self.norm.get_silu_table(x)
        view, buffer = self.extension.forward(x, denominator.contiguous(), gamma.contiguous(), table, scale, silu)
        view._wmtrain_prefix_buffer = buffer
        view._wmtrain_prefix_conv = self.pairs[gamma.data_ptr()]
        self.produced += 1
        return view

    def convolution(self, module, x, cache_x=None):
        if not hasattr(x, "_wmtrain_prefix_buffer"):
            return self.original_padding(module, x, cache_x)
        assert x._wmtrain_prefix_conv is module
        buffer = x._wmtrain_prefix_buffer
        count = 0 if cache_x is None else cache_x.shape[2]
        if count < 2:
            buffer[:, :, :2-count].zero_()
        if count:
            buffer[:, :, 2-count:2].copy_(cache_x)
        self.consumed += 1
        return F.conv3d(buffer, module.weight, module.bias, module.stride,
                        (0, module._padding[2], module._padding[0]), module.dilation, module.groups)

    def residual(self, module, x, feat_cache=None, feat_idx=[0]):
        dtype, device = self.dtype_device(module)
        if dtype is not None:
            x = x.to(dtype=dtype, device=device)
        h = module.shortcut(x)
        for layer in module.residual:
            if isinstance(layer, self.conv_type) and feat_cache is not None:
                index = feat_idx[0]
                cache_x = x[:, :, -2:]
                if hasattr(x, "_wmtrain_prefix_buffer"):
                    self.cache_views += 1
                else:
                    cache_x = cache_x.clone()
                if cache_x.shape[2] < 2 and feat_cache[index] is not None:
                    cache_x = torch.cat([feat_cache[index][:, :, -1:].to(cache_x.device), cache_x], dim=2)
                x = layer(x, feat_cache[index])
                feat_cache[index] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h, feat_cache, feat_idx

    def __enter__(self):
        self.original_norm = self.norm.norm_pointwise
        self.original_padding = self.fusion.padding._forward
        self.original_blocks = [(m, m.forward) for m in self.blocks]
        self.norm.norm_pointwise = self.normalize
        self.fusion.padding._forward = self.convolution
        for module, _ in self.original_blocks:
            module.forward = MethodType(self.residual, module)
        return self

    def __exit__(self, *error):
        self.norm.norm_pointwise = self.original_norm
        self.fusion.padding._forward = self.original_padding
        for module, forward in self.original_blocks:
            module.forward = forward
        return False
