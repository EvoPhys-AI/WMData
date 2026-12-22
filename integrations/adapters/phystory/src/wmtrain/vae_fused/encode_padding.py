"""Scoped encoder-only implicit spatial padding for causal video convolutions."""
from types import MethodType

import torch
from torch.nn import functional as F


class EncodeSpatialPadding:
    """Install only around a complete video encode, never the memory-image path.

    Internal first-chunk T1 convolutions remain part of that video call. Cache
    concatenation and signed temporal padding match CausalConv3d.forward; only
    its symmetric spatial zero padding moves into conv3d.
    """

    def __init__(self, vae):
        from diffsynth.models.wan_video_vae import CausalConv3d

        self.modules = [module
                        for root in (vae.model.encoder, vae.model.conv1)
                        for module in root.modules()
                        if isinstance(module, CausalConv3d)]
        self.original_forwards = []
        self.enabled = False
        self.calls = self.cache_calls = self.spatial_pad_calls = 0
        self.no_spatial_pad_calls = self.temporal_pad_calls = 0
        self.temporal_crop_calls = self.zero_temporal_pad_calls = 0

    def _forward(self, module, x, cache_x=None):
        temporal_pad = module._padding[4]
        self.calls += 1
        if cache_x is not None and temporal_pad > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            temporal_pad -= cache_x.shape[2]
            self.cache_calls += 1
        if temporal_pad:
            x = F.pad(x, (0, 0, 0, 0, temporal_pad, 0))
            if temporal_pad > 0:
                self.temporal_pad_calls += 1
            else:
                self.temporal_crop_calls += 1
        else:
            self.zero_temporal_pad_calls += 1
        ph, pw = module._padding[2], module._padding[0]
        if ph or pw:
            self.spatial_pad_calls += 1
        else:
            self.no_spatial_pad_calls += 1
        x = x.to(dtype=module.weight.dtype, device=module.weight.device)
        return F.conv3d(x, module.weight, module.bias, module.stride,
                        (0, ph, pw), module.dilation, module.groups)

    def enable(self):
        if self.enabled:
            return self
        self.original_forwards = [(module, module.forward) for module in self.modules]
        for module in self.modules:
            module.forward = MethodType(self._forward, module)
        self.enabled = True
        return self

    def disable(self):
        for module, original in self.original_forwards:
            module.forward = original
        self.original_forwards = []
        self.enabled = False

    def __enter__(self):
        return self.enable()

    def __exit__(self, exc_type, exc_value, traceback):
        self.disable()
        return False

    def statistics(self):
        return {"modules": len(self.modules), "enabled": self.enabled,
                "calls": self.calls, "cache_calls": self.cache_calls,
                "spatial_pad_calls": self.spatial_pad_calls,
                "no_spatial_pad_calls": self.no_spatial_pad_calls,
                "temporal_pad_calls": self.temporal_pad_calls,
                "temporal_crop_calls": self.temporal_crop_calls,
                "zero_temporal_pad_calls": self.zero_temporal_pad_calls}
