"""Bound lossless shard compression while preserving the original writer contract."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def asynchronous_shards():
    import torch
    from wmtrain.model.preprocess import encode_wmdata as module
    original = module.LatentShardWriter
    outstanding = deque()
    with ThreadPoolExecutor(1) as pool:
        class Writer(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.futures = []

            def flush(self):
                if not self.frames:
                    return
                tensor = torch.stack(self.latents, dim=0).contiguous()
                relative = Path("shards") / f"{self.kind}_shard{len(self.shards):05d}.zst"
                if len(outstanding) == 2:
                    outstanding.popleft().result()
                future = pool.submit(module.save_latent_shard,
                    {"format": "evophys_indexed_latent_shard_v2", "kind": self.kind,
                     "frames": list(self.frames), "latents": tensor}, self.sequence_root / relative)
                outstanding.append(future)
                self.futures.append(future)
                self.shards.append({"path": relative.as_posix(), "frames": list(self.frames),
                                    "shape": list(tensor.shape), "dtype": str(tensor.dtype)})
                self.frames.clear()
                self.latents.clear()

            def finish(self):
                self.flush()
                for future in self.futures:
                    future.result()
                return self.shards

        module.LatentShardWriter = Writer
        try:
            yield
        finally:
            module.LatentShardWriter = original
            for future in outstanding:
                future.result()
