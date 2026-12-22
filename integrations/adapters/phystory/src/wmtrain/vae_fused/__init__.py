"""Encode-only fused VAE helper kernels for WMData training preparation."""


class EncoderFusion:
    def __init__(self, vae, mode, batch_size, build_directory, device):
        from .norm import NormPatch, configure_backend

        if mode not in ('memory_image', 'encoder_norm', 'memory_image_encoder_norm',
                        'memory_image_encoder_norm_spatial'):
            raise ValueError('Unsupported encode-only VAE fusion mode: ' + mode)
        configure_backend(build_directory, device)
        self.vae, self.mode = vae, mode
        self.memory, self.norm = None, None
        self.padding = None
        self.t1_calls = self.t33_calls = self.native_video_calls = 0
        if mode in ('memory_image', 'memory_image_encoder_norm', 'memory_image_encoder_norm_spatial'):
            from .image_encode import MemoryImageEncoder
            self.memory = MemoryImageEncoder(vae, batch_size, fast=True)
            self.norm = self.memory.norm
        else:
            self.norm = NormPatch(vae, encoder=True)
        if mode == 'memory_image_encoder_norm_spatial':
            from .encode_padding import EncodeSpatialPadding
            self.padding = EncodeSpatialPadding(vae)
        if not self.norm.norms or not self.norm.activations:
            raise ValueError('The selected VAE encoder contains no supported RMS_norm/SiLU pairs')
        if self.memory is not None and not self.memory.conv.modules:
            raise ValueError('The selected VAE encoder contains no supported image-only CausalConv3d')

    def encode(self, batch, device):
        if batch.shape[2] == 1:
            self.t1_calls += 1
        else:
            self.t33_calls += 1
        if self.memory is not None:
            if batch.shape[2] == 1:
                # Preserve the caller's batch shape, including the smaller tail.
                self.memory.batch_size = batch.shape[0]
                return self.memory.encode(batch, graph=False)
            self.native_video_calls += 1
            if self.mode == 'memory_image':
                return self.vae.single_encode(batch, device)
        self.norm.enable()
        try:
            if self.padding is not None:
                with self.padding:
                    return self.vae.single_encode(batch, device)
            return self.vae.single_encode(batch, device)
        finally:
            self.norm.disable()

    def statistics(self):
        conv = self.memory.conv if self.memory is not None else None
        result = {'vae_patch_counts': {'encoder_norm_modules': len(self.norm.norms),
                    'encoder_silu_pairs': len(self.norm.activations),
                    'image_causal_conv_modules': len(conv.modules) if conv is not None else 0,
                    'implicit_spatial_conv_modules': len(self.padding.modules) if self.padding is not None else 0},
                'fused_norm_cuda_calls': self.norm.calls,
                'fused_image_conv2d_calls': conv.calls if conv is not None else 0,
                'vae_t1_calls': self.t1_calls, 'vae_video_calls': self.t33_calls,
                'native_video_calls': self.native_video_calls}
        if self.padding is not None:
            result.update({'padding_' + key: value for key, value in self.padding.statistics().items()
                           if key not in ('modules', 'enabled')})
        return result
