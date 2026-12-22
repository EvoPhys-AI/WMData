import pytest
"""CPU contracts for the pipelined scheduling changes and lossless compression."""
import time

torch = pytest.importorskip("torch")

from wmtrain.execution.async_shards import asynchronous_shards
from wmtrain.execution.parallel_frames import ordered_map
from wmtrain.model.dataset.latent_storage import load_latent_shard
from wmtrain.model.preprocess import encode_wmdata


def test_ordered_transform_pool_does_not_reorder_frames():
    def transform(value):
        time.sleep((7 - value % 8) * 0.001)
        return value * 2
    assert list(ordered_map(transform, range(40), 4, 8)) == [i * 2 for i in range(40)]


def test_async_compression_keeps_every_frame_and_tensor(tmp_path):
    values = torch.arange(21 * 4, dtype=torch.float32).reshape(21, 1, 2, 2).to(torch.bfloat16)
    frames = list(range(0, 63, 3))
    original = encode_wmdata.LatentShardWriter
    reference = original(tmp_path / 'reference', 'rgb', 5)
    reference.add(frames, values)
    expected = reference.finish()
    with asynchronous_shards():
        writer = encode_wmdata.LatentShardWriter(tmp_path / 'candidate', 'rgb', 5)
        writer.add(frames, values)
        actual = writer.finish()
    assert encode_wmdata.LatentShardWriter is original
    assert actual == expected
    for shard in actual:
        left = load_latent_shard(tmp_path / 'reference' / shard['path'])
        right = load_latent_shard(tmp_path / 'candidate' / shard['path'])
        assert left['frames'] == right['frames']
        assert torch.equal(left['latents'], right['latents'])
