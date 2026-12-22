"""Prepare paired pinned Target inputs on the existing frame-prefetch path."""
from time import perf_counter


class PinnedTarget:
    def __init__(self, backend):
        self.backend = backend
        self.module = backend.encoder
        if "direct_pinned_target_calls" not in backend.stats:
            backend.stats["direct_pinned_target_calls"] = 0

    def pin_frame(self, frame):
        import torch
        index, rgb, hand, decode_seconds, video, hand_video, pack_seconds = frame
        if video is None:
            return frame
        assert video.dtype == torch.uint8 and hand_video.dtype == torch.uint8
        at = perf_counter()
        pair = torch.empty((2, *video.shape), dtype=torch.uint8, pin_memory=True)
        pair[0].copy_(video)
        pair[1].copy_(hand_video)
        video, hand_video = pair[0], pair[1]
        video._wmtrain_pinned_pair = pair
        hand_video._wmtrain_pinned_pair = pair
        return index, rgb, hand, decode_seconds, video, hand_video, pack_seconds + perf_counter() - at

    def prepared_frames(self, metadata, arrays, usable_frames, prefetch, pack_clips=False):
        assert pack_clips, "Direct pinned Target input requires the clip-packing producer"
        frames = self.original_frames(metadata, arrays, usable_frames, prefetch, pack_clips)
        try:
            yield from self.module.prefetch_map(self.pin_frame, frames, prefetch)
        finally:
            frames.close()

    def encode(self, pipe, videos, args):
        if videos[0].shape[1] == 1:
            return self.original_encode(pipe, videos, args)
        import torch
        from wmtrain.gpu import _target_cudnn_scope
        backend = self.backend
        assert pipe is backend.pipe and args.pinned_vae_input and args.vectorized_vae and not args.tiled
        assert len(videos) == 2 and videos[0].shape[1] == 33
        started = perf_counter()
        staging = videos[0]._wmtrain_pinned_pair
        assert staging is videos[1]._wmtrain_pinned_pair
        staged = perf_counter()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if backend.profile_cuda else None
        if events is not None:
            events[0].record()
        pixels = staging.to(device=pipe.device, non_blocking=True)
        copied = perf_counter()
        if events is not None:
            events[1].record()
        batch = backend.extension.normalize(pixels, backend.table)
        normalized = perf_counter()
        if events is not None:
            events[2].record()
        with torch.no_grad(), _target_cudnn_scope(backend.target_cudnn_benchmark, backend.target_cudnn_benchmark_limit):
            latent = (pipe.vae.single_encode(batch, pipe.device) if backend.fusion is None
                      else backend.fusion.encode(batch, pipe.device))
        if backend.target_cudnn_benchmark:
            backend.stats["cudnn_tuned_video_calls"] += 1
        if events is not None:
            events[3].record()
        result = latent.detach().cpu()
        if events is not None:
            events[4].record()
            events[4].synchronize()
            for index, key in enumerate(("cuda_h2d_ms", "cuda_normalize_ms", "cuda_vae_ms", "cuda_d2h_ms")):
                backend.stats[key] += events[index].elapsed_time(events[index + 1])
        finished = perf_counter()
        count = staging.numel()
        backend.stats["calls"] += 1
        backend.stats["images"] += len(videos)
        backend.stats["input_elements"] += count
        backend.stats["h2d_uint8_bytes"] += count
        backend.stats["h2d_baseline_bf16_bytes"] += count * 2
        backend.stats["cpu_staging_seconds"] += staged - started
        backend.stats["h2d_host_seconds"] += copied - staged
        backend.stats["normalize_host_seconds"] += normalized - copied
        backend.stats["vae_and_return_host_seconds"] += finished - normalized
        backend.stats["encode_batch_host_seconds"] += finished - started
        backend.stats["direct_pinned_target_calls"] += 1
        return result

    def __enter__(self):
        self.original_frames = self.module.prepared_frames
        self.original_encode = self.module.encode_batch
        self.module.prepared_frames = self.prepared_frames
        self.module.encode_batch = self.encode
        return self

    def __exit__(self, *error):
        self.module.prepared_frames = self.original_frames
        self.module.encode_batch = self.original_encode
        return False
