"""Apply the frozen pipelined execution changes to a production encoder lifetime."""
from contextlib import ExitStack, contextmanager
from pathlib import Path


@contextmanager
def optimized_runtime(encoder):
    from wmtrain.execution.async_shards import asynchronous_shards
    from wmtrain.execution.parallel_frames import ParallelFrames
    from wmtrain.execution.pinned_target import PinnedTarget
    from wmtrain.execution.ring.ring_patch import RingPatch

    encoder._load()
    backend = encoder.backend
    ring = RingPatch(backend.fusion, Path(encoder.config["build_directory"]) / "ring")
    original_encode = backend.fusion.encode
    original_statistics = backend.statistics

    def encode(batch, device):
        if batch.shape[2] == 1:
            return original_encode(batch, device)
        with ring:
            return original_encode(batch, device)

    def statistics():
        return {**original_statistics(), "prefix_buffer_calls": ring.consumed,
                "prefix_buffer_cache_views": ring.cache_views}

    backend.fusion.encode = encode
    backend.statistics = statistics
    try:
        with ExitStack() as stack:
            stack.enter_context(asynchronous_shards())
            stack.enter_context(ParallelFrames(backend.encoder, 4))
            stack.enter_context(PinnedTarget(backend))
            yield encoder
    finally:
        backend.fusion.encode = original_encode
        backend.statistics = original_statistics
