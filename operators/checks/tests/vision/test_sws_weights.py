"""Fixed-point tent-filter resampling weights must conserve mass and stay within bounds."""
from __future__ import annotations

import av
from av.video.reformatter import Interpolation
import numpy as np
import pytest

from wmdata_checks.vision._shared.cuda.sws_weights import bilinear_weights


def _horizontal(plane: np.ndarray, target_width: int, position: int) -> np.ndarray:
    positions, weights = bilinear_weights(plane.shape[1], target_width, position, 128, 14, 4)
    taps = positions[:, None] + np.arange(weights.shape[1])
    return np.minimum((plane[:, taps].astype(np.int64) * weights[None]).sum(axis=-1) >> 7, 32767)


def _vertical(plane: np.ndarray, target_height: int) -> np.ndarray:
    positions, weights = bilinear_weights(plane.shape[0], target_height, 128, 128, 12, 2)
    taps = positions[:, None] + np.arange(weights.shape[1])
    return ((plane[taps] * weights[:, :, None]).sum(axis=1) + (1 << 18)) >> 19


def _screen(nv12: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(1.0, 192 / max(width, height))
    w = max(8, round(width * scale))
    h = max(8, round(height * scale))
    y = _vertical(_horizontal(nv12[:height], w, 128), h)
    u = _vertical(_horizontal(nv12[height:, ::2], (w + 1) // 2, 64), h)[:, np.arange(w) // 2]
    v = _vertical(_horizontal(nv12[height:, 1::2], (w + 1) // 2, 64), h)[:, np.arange(w) // 2]
    cy, rv, bu, gu, gv = 76309, 89830, 113537, -22049, -45756
    offsets = [
        (v * rv >> 16) - (rv >> 9),
        (u * gu >> 16) - (gu >> 9) + (v * gv >> 16) - (gv >> 9),
        (u * bu >> 16) - (bu >> 9),
    ]
    base = -384 * 65536 - 16 * 65536 + 326 * cy
    return np.stack(
        [np.clip(((y + o) * cy + base + 32768) >> 16, 0, 255) for o in offsets],
        axis=-1,
    ).astype(np.uint8)


@pytest.mark.parametrize("source,target", [(120, 144), (96, 192), (100, 191), (192, 192), (540, 108)])
def test_filter_weights_stay_inside_source_and_preserve_constant(source: int, target: int) -> None:
    positions, weights = bilinear_weights(source, target, 128, 128, 12, 2)
    assert np.all(positions >= 0)
    assert np.all(positions + weights.shape[1] <= source)
    assert np.all(weights >= 0)
    np.testing.assert_array_equal(weights.astype(np.int64).sum(axis=1), np.full(target, 1 << 12))


@pytest.mark.parametrize("width,height", [(194, 146), (256, 192), (320, 240), (382, 286), (384, 288), (1920, 1080)])
def test_integer_screen_closely_tracks_bilinear_reference(width: int, height: int) -> None:
    rgb = np.repeat(
        np.random.default_rng(71).integers(0, 256, (height, width, 1), dtype=np.uint8),
        3,
        axis=2,
    )
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
    nv12 = frame.to_ndarray(format="nv12")
    actual = _screen(nv12, width, height)
    expected = frame.reformat(width=actual.shape[1], height=actual.shape[0], format="rgb24").to_ndarray()
    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    assert float(diff.mean()) < 1.0
    assert int(diff.max()) <= 6


@pytest.mark.parametrize("source,target", [(120, 144), (96, 192), (73, 144), (143, 144), (100, 191)])
def test_vertical_upsample_coefficients_preserve_linear_and_random_fields(source: int, target: int) -> None:
    image = np.random.default_rng(44).integers(0, 256, (source, 16), dtype=np.uint8)
    positions, weights = bilinear_weights(source, target, 128, 128, 12, 2)
    taps = positions[:, None] + np.arange(weights.shape[1])
    actual = ((image[taps].astype(np.int64) * weights[:, :, None]).sum(axis=1) + 2048) >> 12
    expected = av.VideoFrame.from_ndarray(image, format="gray").reformat(
        width=16,
        height=target,
        format="gray",
        interpolation=Interpolation.BILINEAR | Interpolation.ACCURATE_RND,
    ).to_ndarray()
    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    assert int(diff.max()) <= 1
