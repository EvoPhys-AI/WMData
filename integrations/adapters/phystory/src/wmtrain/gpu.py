"""Scoped CUDA input backend for the generic prepared-plan VAE encoder."""
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np


def cuda_arch_flags(major, minor):
    architecture = f'{major}{minor}'
    return [f'-gencode=arch=compute_{architecture},code=sm_{architecture}']


def build_extension(build_directory, device):
    """Build for the allocated device; calling this function initializes CUDA."""
    import torch
    from torch.utils.cpp_extension import load

    root = (Path(__file__).resolve().parent / 'kernels').resolve()
    directory = Path(build_directory)
    directory.mkdir(parents=True, exist_ok=True)
    major, minor = torch.cuda.get_device_capability(device)
    return load(name='wmtrain_u8_cuda',
                sources=[str(root / 'u8_input.cpp'), str(root / 'u8_input.cu')],
                build_directory=str(directory), extra_cflags=['-O3'],
                extra_cuda_cflags=['-O3', '-lineinfo', *cuda_arch_flags(major, minor)],
                verbose=True)


def image_uint8_array(image):
    return np.asarray(image, dtype=np.uint8).copy()


@contextmanager
def _target_cudnn_scope(enabled, limit):
    """Override only search flags; cuDNN may share plans with matching T1 shapes."""
    if not enabled:
        yield
        return
    import torch
    previous = torch.backends.cudnn.benchmark, torch.backends.cudnn.benchmark_limit
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = limit
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark, torch.backends.cudnn.benchmark_limit = previous


class EncoderBackend:
    """Patch only an isolated worker's encoder; always restore its public hooks.

    The original encoder remains unmodified in baseline mode. CUDA profiling is
    opt-in because recording events adds work to small batches. Timed stages
    include transfers and the existing synchronous return to CPU, not just VAE
    arithmetic. A backend owns no VAE weights and can span many prepared plans.
    """

    def __init__(self, pipe, *, mode, channels_last, build_directory,
                 extension, profile_cuda, encoder, vae_fusion, memory_batch_size,
                 target_cudnn_benchmark, target_cudnn_benchmark_limit):
        if mode not in ('baseline', 'exact_u8'):
            raise ValueError('mode must be baseline or exact_u8')
        if channels_last and mode != 'exact_u8':
            raise ValueError('channels_last is an explicit exact_u8 candidate')
        if vae_fusion not in ('none', 'memory_image', 'encoder_norm', 'memory_image_encoder_norm',
                              'memory_image_encoder_norm_spatial'):
            raise ValueError('Unsupported encode-only VAE fusion mode: ' + vae_fusion)
        if vae_fusion != 'none' and mode != 'exact_u8':
            raise ValueError('VAE fusion requires the explicit exact_u8 CUDA backend')
        if target_cudnn_benchmark and mode != 'exact_u8':
            raise ValueError('T33 cuDNN tuning requires the explicit exact_u8 CUDA backend')
        if mode == 'exact_u8' and extension is None and build_directory is None:
            raise ValueError('exact_u8 requires an extension or explicit build_directory')
        self.pipe = pipe
        self.mode = mode
        self.channels_last = channels_last
        self.build_directory = build_directory
        self.extension = extension
        self.profile_cuda = profile_cuda
        self.encoder = encoder
        self.vae_fusion = vae_fusion
        self.memory_batch_size = memory_batch_size
        self.target_cudnn_benchmark = target_cudnn_benchmark
        self.target_cudnn_benchmark_limit = target_cudnn_benchmark_limit
        self.fusion = None
        self.original_hooks = None
        self.original_layouts = []
        self.stats = {
            'mode': mode, 'channels_last': channels_last, 'vae_fusion': vae_fusion,
            'target_cudnn': {'benchmark': target_cudnn_benchmark,
                            'benchmark_limit': target_cudnn_benchmark_limit},
            'cudnn_tuned_video_calls': 0,
            'calls': 0, 'images': 0, 'input_elements': 0,
            'h2d_uint8_bytes': 0, 'h2d_baseline_bf16_bytes': 0,
            'cpu_staging_seconds': 0.0, 'h2d_host_seconds': 0.0,
            'normalize_host_seconds': 0.0, 'vae_and_return_host_seconds': 0.0,
            'encode_batch_host_seconds': 0.0,
            'cuda_profiled': profile_cuda and mode == 'exact_u8',
            'cuda_h2d_ms': 0.0, 'cuda_normalize_ms': 0.0,
            'cuda_vae_ms': 0.0, 'cuda_d2h_ms': 0.0,
        }

    def __enter__(self):
        if self.mode == 'baseline':
            return self
        import torch

        if self.pipe.torch_dtype != torch.bfloat16:
            raise ValueError('exact_u8 reproduces the BF16 VAE input contract only')
        if torch.device(self.pipe.device).type != 'cuda':
            raise ValueError('exact_u8 requires CUDA; CPU encoding is not a fallback')
        if self.encoder is None:
            from wmtrain.model.preprocess import encode_wmdata
            self.encoder = encode_wmdata
        if self.extension is None:
            self.extension = build_extension(self.build_directory, self.pipe.device)
        self.table = (torch.arange(256, dtype=torch.float32) / 127.5 - 1).to(
            torch.bfloat16).to(self.pipe.device)
        if self.channels_last:
            for module in self.pipe.vae.modules():
                if isinstance(module, torch.nn.Conv3d):
                    layout = torch.channels_last_3d
                elif isinstance(module, torch.nn.Conv2d):
                    layout = torch.channels_last
                else:
                    continue
                previous = layout if module.weight.is_contiguous(memory_format=layout) else torch.contiguous_format
                self.original_layouts.append((module, previous))
                module.to(memory_format=layout)
        if self.vae_fusion != 'none':
            from .vae_fused import EncoderFusion
            self.fusion = EncoderFusion(self.pipe.vae, self.vae_fusion,
                self.memory_batch_size * 2, Path(self.build_directory) / 'vae_norm',
                self.pipe.device)
        self.original_hooks = (self.encoder.image_tensor, self.encoder.encode_batch)
        self.encoder.image_tensor = self.image_tensor
        self.encoder.encode_batch = self.encode_batch
        return self

    def __exit__(self, error_type, error, traceback):
        if self.original_hooks is not None:
            self.encoder.image_tensor, self.encoder.encode_batch = self.original_hooks
        # A failing worker discards its own VAE; do not touch a failed context.
        if error_type is None:
            for module, layout in self.original_layouts:
                module.to(memory_format=layout)
        return False

    def image_tensor(self, image):
        import torch
        return torch.from_numpy(image_uint8_array(image)).permute(2, 0, 1)

    def encode_batch(self, pipe, videos, args):
        import torch

        if pipe is not self.pipe:
            raise ValueError('encoder backend is bound to its persistent VAE')
        if not args.pinned_vae_input or not args.vectorized_vae or args.tiled:
            raise ValueError('exact_u8 requires pinned, vectorized, untiled VAE input')
        started = perf_counter()
        staging = torch.empty((len(videos), *videos[0].shape), dtype=torch.uint8,
                              pin_memory=True)
        for target, source in zip(staging, videos):
            if source.dtype != torch.uint8:
                raise ValueError('exact_u8 input must stay UInt8 through CPU assembly')
            target.copy_(source)
        staged = perf_counter()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if self.profile_cuda else None
        if events is not None:
            events[0].record()
        pixels = staging.to(device=pipe.device, non_blocking=True)
        copied = perf_counter()
        if events is not None:
            events[1].record()
        batch = self.extension.normalize(pixels, self.table)
        normalized = perf_counter()
        if events is not None:
            events[2].record()
        tuned = self.target_cudnn_benchmark and batch.shape[2] > 1
        with torch.no_grad(), _target_cudnn_scope(tuned, self.target_cudnn_benchmark_limit):
            latent = (pipe.vae.single_encode(batch, pipe.device) if self.fusion is None
                      else self.fusion.encode(batch, pipe.device))
        if tuned:
            self.stats['cudnn_tuned_video_calls'] += 1
        if events is not None:
            events[3].record()
        result = latent.detach().cpu()
        if events is not None:
            events[4].record()
            events[4].synchronize()
            for index, key in enumerate(('cuda_h2d_ms', 'cuda_normalize_ms', 'cuda_vae_ms', 'cuda_d2h_ms')):
                self.stats[key] += events[index].elapsed_time(events[index + 1])
        finished = perf_counter()
        count = staging.numel()
        self.stats['calls'] += 1
        self.stats['images'] += len(videos)
        self.stats['input_elements'] += count
        self.stats['h2d_uint8_bytes'] += count
        self.stats['h2d_baseline_bf16_bytes'] += count * 2
        self.stats['cpu_staging_seconds'] += staged - started
        self.stats['h2d_host_seconds'] += copied - staged
        self.stats['normalize_host_seconds'] += normalized - copied
        self.stats['vae_and_return_host_seconds'] += finished - normalized
        self.stats['encode_batch_host_seconds'] += finished - started
        return result

    def statistics(self):
        result = dict(self.stats)
        if self.fusion is not None:
            result.update(self.fusion.statistics())
        return result


def install_encoder(pipe, mode='exact_u8', channels_last=False, *,
                    build_directory=None, extension=None, profile_cuda=False, encoder=None,
                    vae_fusion='none', memory_batch_size=8, target_cudnn_benchmark=False,
                    target_cudnn_benchmark_limit=4):
    """Return a scoped backend; do not share its patched module across workers."""
    return EncoderBackend(pipe, mode=mode, channels_last=channels_last,
        build_directory=build_directory, extension=extension,
        profile_cuda=profile_cuda, encoder=encoder, vae_fusion=vae_fusion,
        memory_batch_size=memory_batch_size, target_cudnn_benchmark=target_cudnn_benchmark,
        target_cudnn_benchmark_limit=target_cudnn_benchmark_limit)
