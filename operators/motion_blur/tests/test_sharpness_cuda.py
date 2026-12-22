"""CUDA grayscale must preserve the CPU sharpness and worker failure contract."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from video_preprocess import scoring_pipeline


def test_cpu_preparation_keeps_the_reference_sharpness_path(monkeypatch):
    frame = SimpleNamespace(rgb24=object(), timestamp_s=0.0,
                            duration_s=0.1, timestamp_source="pts")
    monkeypatch.setattr(scoring_pipeline, "batch_frame_sharpness",
                        lambda frames, short_edge: [(1.0, 2.0)])

    def unexpected(*args, **kwargs):
        raise AssertionError("CPU plan must not use CUDA")

    monkeypatch.setattr(scoring_pipeline, "_batch_frame_sharpness_cuda", unexpected)
    # The pre-existing scoring API also supports duck-typed scorers without config.
    scorer = SimpleNamespace(prepare_frames=lambda frames: "prepared")
    result = scoring_pipeline._prepare_batch([frame], scorer, 180)
    assert result.sharpness == ((1.0, 2.0),)
    assert result.quality_input == "prepared"


def test_quality_only_does_not_prepare_shared_sharpness_input():
    frame = SimpleNamespace(rgb24=object(), timestamp_s=0.0,
                            duration_s=0.1, timestamp_source="pts")

    def unexpected(*args, **kwargs):
        raise AssertionError("quality-only calls must not prepare sharpness")

    scorer = SimpleNamespace(config=SimpleNamespace(device="cuda:0", preprocessing_backend="cpu_tensor"),
        prepare_frames=lambda frames: "prepared", _prepare_stacked_rgb=unexpected)
    result = scoring_pipeline._prepare_batch([frame], scorer, None)
    assert result.sharpness is None
    assert result.quality_input == "prepared"


def test_cuda_preparation_failure_propagates_from_worker(monkeypatch):
    class DeviceFailure(RuntimeError):
        pass

    def fail(*args, **kwargs):
        raise DeviceFailure("preserve the failed run; no CPU fallback")

    monkeypatch.setattr(scoring_pipeline, "_batch_frame_sharpness_cuda", fail)
    frame = SimpleNamespace(rgb24=object(), timestamp_s=0.0,
                            duration_s=0.1, timestamp_source="pts")
    scorer = SimpleNamespace(config=SimpleNamespace(device="cuda:0"), load=lambda: None)
    with pytest.raises(DeviceFailure, match="no CPU fallback"):
        list(scoring_pipeline.iter_scored_frame_batches(
            [[frame]], scorer, prefetch_batches=2, sharpness_short_edge=180))


@pytest.mark.parametrize("override", ["subclass", "instance"])
def test_shared_preparation_respects_public_method_overrides(monkeypatch, override):
    from video_preprocess.motion_blur.arniqa import ArniqaCsiqScorer
    from video_preprocess.motion_blur.config import QualityConfig

    class CustomScorer(ArniqaCsiqScorer):
        def prepare_frames(self, frames):
            return "custom"

    scorer = (CustomScorer if override == "subclass" else ArniqaCsiqScorer)(
        QualityConfig(device="cuda:0"))
    if override == "instance":
        scorer.prepare_frames = lambda frames: "custom"
    monkeypatch.setattr(scoring_pipeline, "_batch_frame_sharpness_cuda",
                        lambda *args, **kwargs: [(1.0, 2.0)])
    frame = SimpleNamespace(rgb24=object(), timestamp_s=0.0,
                            duration_s=0.1, timestamp_source="pts")
    result = scoring_pipeline._prepare_batch([frame], scorer, 180)
    assert result.quality_input == "custom"
    assert result.sharpness == ((1.0, 2.0),)


@pytest.mark.skipif(os.environ.get("WMDATA_BLUR_CUDA_TESTS") != "1",
                    reason="explicit real CUDA validation required")
@pytest.mark.parametrize("shape", [(1, 24, 32), (7, 73, 97), (16, 240, 320)])
def test_cuda_sharpness_equals_cpu_for_full_and_tail_batches(shape):
    from video_preprocess.motion_blur.features import (
        _batch_frame_sharpness_cuda, batch_frame_sharpness)

    count, height, width = shape
    rng = np.random.default_rng(20261023)
    frames = [rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
              for _ in range(count)]
    assert _batch_frame_sharpness_cuda(frames, 180, "cuda:0") == batch_frame_sharpness(frames, 180)


@pytest.mark.skipif(os.environ.get("WMDATA_BLUR_CUDA_TESTS") != "1",
                    reason="explicit real CUDA validation required")
def test_cuda_gray_matches_every_possible_uint8_rgb_value():
    import torch
    from torchvision.transforms.functional import rgb_to_grayscale
    from video_preprocess.motion_blur.features import _grayscale_on_cuda

    values = np.arange(1 << 24, dtype=np.uint32).view(np.uint8).reshape(-1, 4)[:, :3]
    rgb = torch.from_numpy(values.reshape(1, 65536, 256, 3)).permute(0, 3, 1, 2)
    assert torch.equal(_grayscale_on_cuda(rgb, "cuda:0"),
                       rgb_to_grayscale(rgb, num_output_channels=1))


@pytest.mark.skipif(os.environ.get("WMDATA_BLUR_CUDA_TESTS") != "1",
                    reason="explicit real CUDA validation required")
def test_cuda_gray_chunks_across_rows_and_frames_without_reordering(monkeypatch):
    import torch
    from torchvision.transforms.functional import rgb_to_grayscale
    from video_preprocess.motion_blur import features

    monkeypatch.setattr(features, "_CUDA_GRAY_MAX_PIXELS", 17)
    frames = np.random.default_rng(7).integers(0, 256, (3, 9, 11, 3), dtype=np.uint8)
    rgb = torch.from_numpy(frames).permute(0, 3, 1, 2)
    assert torch.equal(features._grayscale_on_cuda(rgb, "cuda:0"),
                       rgb_to_grayscale(rgb, num_output_channels=1))


@pytest.mark.skipif(os.environ.get("WMDATA_BLUR_CUDA_TESTS") != "1",
                    reason="explicit real CUDA validation required")
def test_shared_rgb_preparation_preserves_inputs_and_reference_views():
    import torch
    from video_preprocess.motion_blur.arniqa import ArniqaCsiqScorer
    from video_preprocess.motion_blur.config import QualityConfig
    from video_preprocess.motion_blur.features import batch_frame_sharpness

    frames = [np.random.default_rng(i).integers(0, 256, (73, 97, 3), dtype=np.uint8)
              for i in range(3)]
    saved = [frame.copy() for frame in frames]
    scorer = ArniqaCsiqScorer(QualityConfig(device="cuda:0"))
    reference = scorer.prepare_frames(frames)
    timed = [SimpleNamespace(rgb24=frame, timestamp_s=i/30,
                             duration_s=1/30, timestamp_source="pts")
             for i, frame in enumerate(frames)]
    result = scoring_pipeline._prepare_batch(timed, scorer, 180)
    assert torch.equal(result.quality_input.full_scale, reference.full_scale)
    assert torch.equal(result.quality_input.half_scale, reference.half_scale)
    assert result.sharpness == tuple(batch_frame_sharpness(frames, 180))
    assert all(np.array_equal(frame, old) for frame, old in zip(frames, saved))
