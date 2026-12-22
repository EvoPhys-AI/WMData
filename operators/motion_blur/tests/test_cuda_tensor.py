"""Explicit native preprocessing selection and opt-in device-view gates."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from types import SimpleNamespace

import numpy as np
import pytest

from video_preprocess import scoring_pipeline
from video_preprocess.motion_blur.arniqa import ArniqaCsiqScorer
from video_preprocess.motion_blur.config import MotionBlurConfig, QualityConfig, validate_motion_blur_config
from video_preprocess.motion_blur.cuda_resize import validate_reference_runtime


def test_cpu_tensor_remains_the_default():
    assert QualityConfig().preprocessing_backend == "cpu_tensor"
    assert MotionBlurConfig().quality.preprocessing_backend == "cpu_tensor"


@pytest.mark.parametrize("device", ["cpu", "musa:0"])
def test_native_cuda_selection_rejects_non_cuda_devices(device):
    config = MotionBlurConfig(quality=QualityConfig(device=device, preprocessing_backend="cuda_tensor"))
    with pytest.raises(ValueError, match="requires a CUDA device"):
        validate_motion_blur_config(config)


def test_native_cuda_is_an_explicit_config_not_cpu_fallback():
    config = MotionBlurConfig(quality=QualityConfig(device="cuda:0", preprocessing_backend="cuda_tensor"))
    validate_motion_blur_config(config)
    assert ArniqaCsiqScorer(config.quality).metadata["preprocessing_backend"] == "cuda_tensor"
    assert ArniqaCsiqScorer(config.quality).metadata["cuda_preprocess_version"] == "torch213-aa-int16-cuda-v1"


@pytest.mark.parametrize("torch_version,vision_version", [("2.7.0", "0.22.0"), ("2.13.0", "0.22.0")])
def test_optin_native_backend_rejects_other_reference_runtimes(torch_version, vision_version):
    with pytest.raises(RuntimeError, match="no CPU fallback"):
        validate_reference_runtime(SimpleNamespace(__version__=torch_version),
                                   SimpleNamespace(__version__=vision_version))


def test_cpu_and_cuda_backend_keep_public_scorer_overrides(monkeypatch):
    class Custom(ArniqaCsiqScorer):
        def prepare_frames(self, frames):
            return "custom-public-prepare"

        def _prepare_cuda_stacked_rgb(self, *args):
            raise AssertionError("custom public preparation must not be bypassed")

    scorer = Custom(QualityConfig(device="cuda:0", preprocessing_backend="cuda_tensor"))
    monkeypatch.setattr(scoring_pipeline, "_batch_frame_sharpness_cuda", lambda *args, **kwargs: [(1., 2.)])
    frame = SimpleNamespace(rgb24=object(), timestamp_s=0., duration_s=.1, timestamp_source="pts")
    result = scoring_pipeline._prepare_batch([frame], scorer, 180)
    assert result.quality_input == "custom-public-prepare" and result.sharpness == ((1., 2.),)


def test_native_backend_prepares_one_shared_stack_without_optional_config_defaults(monkeypatch):
    scorer = ArniqaCsiqScorer(QualityConfig(device="cuda:0", preprocessing_backend="cuda_tensor"))
    monkeypatch.setattr(scoring_pipeline, "stack_rgb24_frames", lambda frames: "shared-rgb")
    calls = []

    def prepare(batch, edge):
        calls.append((batch, edge))
        return "native-device-views", ((1., 2.),)

    monkeypatch.setattr(scorer, "_prepare_cuda_stacked_rgb", prepare)
    frame = SimpleNamespace(rgb24=object(), timestamp_s=0., duration_s=.1, timestamp_source="pts")
    result = scoring_pipeline._prepare_batch([frame], scorer, 180)
    assert calls == [("shared-rgb", 180)]
    assert result.quality_input == "native-device-views" and result.sharpness == ((1., 2.),)


real_cuda = pytest.mark.skipif(os.environ.get("WMDATA_BLUR_CUDA_TESTS") != "1",
                               reason="explicit allocated CUDA gate, not a CPU result")


@real_cuda
@pytest.mark.parametrize("shape,size", [((1, 37, 53, 3), (18, 24)), ((3, 73, 97, 3), (180, 239))])
def test_host_row_tiles_and_gray_match_the_cpu_uint8_boundary(shape, size):
    import cupy as cp
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import rgb_to_grayscale
    from torchvision.transforms.v2.functional import resize
    from video_preprocess.motion_blur.cuda_resize import resize_host_uint8

    host = np.random.default_rng(20261023).integers(0, 256, shape, dtype=np.uint8)
    tensor = torch.from_numpy(host).permute(0, 3, 1, 2)
    stream = torch.cuda.current_stream()
    with cp.cuda.ExternalStream(stream.cuda_stream):
        for grayscale in (False, True):
            source = rgb_to_grayscale(tensor) if grayscale else tensor
            mode = InterpolationMode.BILINEAR if grayscale else InterpolationMode.BICUBIC
            expected = resize(source, list(size), interpolation=mode, antialias=True).permute(0, 2, 3, 1).numpy()
            actual = resize_host_uint8(host, list(size), mode="bilinear" if grayscale else "bicubic",
                                      grayscale=grayscale, max_scratch_bytes=4096).get()
            assert np.array_equal(actual, expected)


@real_cuda
def test_all_768_normalized_values_and_channels_last_strides_match_cpu():
    import cupy as cp
    import torch
    from torchvision.transforms.functional import normalize
    from video_preprocess.motion_blur.cuda_resize import normalize_rgb

    host = np.repeat(np.arange(256, dtype=np.uint8)[None, None, :, None], 3, axis=3)
    cpu = torch.from_numpy(host).permute(0, 3, 1, 2).float().div_(255.)
    expected = normalize(cpu, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    stream = torch.cuda.current_stream()
    with cp.cuda.ExternalStream(stream.cuda_stream):
        actual = torch.from_dlpack(normalize_rgb(cp.asarray(host))).permute(0, 3, 1, 2)
    assert tuple(actual.stride()) == tuple(expected.stride())
    assert actual.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(actual.cpu(), expected)


@real_cuda
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("sharpness_edge", [None, 180])
@pytest.mark.parametrize("geometry", [(73, 97), (448, 595)])
def test_worker_nondefault_stream_full_tail_views_and_sharpness(count, sharpness_edge, geometry):
    import cupy as cp
    import torch
    from video_preprocess.motion_blur.features import batch_frame_sharpness
    from video_preprocess.motion_blur import cuda_resize

    frames = [np.random.default_rng(index).integers(0, 256, (*geometry, 3), dtype=np.uint8)
              for index in range(count)]
    original = [frame.copy() for frame in frames]
    cpu = ArniqaCsiqScorer(QualityConfig(device="cuda:0"))
    expected = cpu.prepare_frames(frames)
    scorer = ArniqaCsiqScorer(replace(cpu.config, preprocessing_backend="cuda_tensor"))
    timed = [SimpleNamespace(rgb24=frame, timestamp_s=index / 30,
                             duration_s=1 / 30, timestamp_source="pts")
             for index, frame in enumerate(frames)]
    producer, other_producer, consumer = (torch.cuda.Stream() for _ in range(3))

    def prepare(stream):
        with torch.cuda.stream(stream):
            return scoring_pipeline._prepare_batch(timed, scorer, sharpness_edge)

    class Model:
        def __call__(self, full, half):
            assert tuple(full.stride()) == tuple(expected.full_scale.stride())
            assert tuple(half.stride()) == tuple(expected.half_scale.stride())
            assert torch.equal(full.cpu(), expected.full_scale)
            assert torch.equal(half.cpu(), expected.half_scale)
            return torch.zeros(count, device=full.device)

    scorer._model = Model()
    with ThreadPoolExecutor(max_workers=1) as pool:
        # The second preparation reuses coefficient caches initialized on another stream.
        for stream in (producer, other_producer):
            prepared = pool.submit(prepare, stream).result()
            assert prepared.quality_input.source_owner[1]
            # Eviction must not drop an in-flight batch's coefficient owners.
            cuda_resize._device_weights.cache_clear()
            with torch.cuda.stream(consumer):
                assert scorer.score_prepared(prepared.quality_input) == [1.] * count
            reference = (None if sharpness_edge is None else
                         tuple(batch_frame_sharpness(frames, sharpness_edge)))
            assert prepared.sharpness == reference
    assert all(np.array_equal(a, b) for a, b in zip(frames, original))
