"""Scoped encoder down-block shortcut references without activation copies."""
from types import MethodType

import torch


class EncodeShortcutNoClone:
    """Install only around a complete no-grad video encode, not memory images.

    Down-block children and AvgDown3D consume their inputs read-only. Keep the
    original shortcut activation alive instead of cloning it; temporal cache
    snapshots, residual arithmetic and all decoder methods remain unchanged.
    """

    def __init__(self, vae):
        from diffsynth.models.wan_video_vae import Down_ResidualBlock

        self.modules = [module for module in vae.model.encoder.modules()
                        if isinstance(module, Down_ResidualBlock)]
        self.original_forwards = []
        self.enabled = False
        self.calls = self.skipped_clone_elements = self.skipped_clone_bytes = 0

    def _forward(self, module, x, feat_cache=None, feat_idx=[0]):
        if torch.is_grad_enabled() or module.training:
            raise ValueError('Encoder shortcut copy elision requires no-grad eval mode')
        self.calls += 1
        self.skipped_clone_elements += x.numel()
        self.skipped_clone_bytes += x.numel() * x.element_size()
        x_copy = x
        for child in module.downsamples:
            x, feat_cache, feat_idx = child(x, feat_cache, feat_idx)
        return x + module.avg_shortcut(x_copy), feat_cache, feat_idx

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
        return {'modules': len(self.modules), 'enabled': self.enabled, 'calls': self.calls,
                'skipped_clone_elements': self.skipped_clone_elements,
                'skipped_clone_bytes': self.skipped_clone_bytes}
