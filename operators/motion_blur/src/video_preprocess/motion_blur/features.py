from __future__ import annotations

import bisect
import math
from statistics import median
from typing import Sequence

from ..rgb24 import resize_cpu_batch_short_edge, stack_rgb24_frames
from .config import TemporalConfig
from .models import FrameEvidenceTrace

# Bound CUDA temporaries independently of source resolution and frame batch.
_CUDA_GRAY_MAX_PIXELS = 8 * 1024 * 1024


def batch_frame_sharpness(
    frames: Sequence[object],
    short_edge: int = 180,
) -> list[tuple[float, float]]:
    """Return Laplacian variance and Tenengrad energy for an RGB24 batch."""

    from torchvision.transforms.functional import rgb_to_grayscale

    if short_edge < 3:
        raise ValueError("short_edge must be at least 3")
    if not frames:
        return []
    gray = rgb_to_grayscale(stack_rgb24_frames(frames), num_output_channels=1)
    return _sharpness_from_gray(gray, short_edge)


def _grayscale_on_cuda(batch, device: str):
    """Keep the reference's separate FP operations and uint8 rounding.

    The blocking CPU copy completes the worker-thread CUDA work before CPU
    resize consumes it. No FMA, alternate resize or reduced precision is used.
    """
    import torch
    from torchvision.transforms.functional import rgb_to_grayscale

    count, _, height, width = batch.shape
    pixels = batch.permute(0, 2, 3, 1).reshape(-1, 3)
    gray = torch.empty(pixels.shape[0], dtype=torch.uint8, device="cpu")
    for start in range(0, pixels.shape[0], _CUDA_GRAY_MAX_PIXELS):
        stop = min(start + _CUDA_GRAY_MAX_PIXELS, pixels.shape[0])
        # Flattening preserves RGB triplets and also bounds a single 8K frame.
        rgb = pixels[start:stop].to(device).transpose(0, 1).reshape(1, 3, 1, -1)
        part = rgb_to_grayscale(rgb, num_output_channels=1).cpu().reshape(-1)
        gray[start:stop].copy_(part)
        del rgb
    return gray.reshape(count, 1, height, width)


def _batch_frame_sharpness_cuda(
    frames: Sequence[object], short_edge: int, device: str
) -> list[tuple[float, float]]:
    if short_edge < 3:
        raise ValueError("short_edge must be at least 3")
    if not frames:
        return []
    return _batch_tensor_sharpness_cuda(stack_rgb24_frames(frames), short_edge, device)


def _batch_tensor_sharpness_cuda(
    batch, short_edge: int, device: str
) -> list[tuple[float, float]]:
    if short_edge < 3:
        raise ValueError("short_edge must be at least 3")
    gray = _grayscale_on_cuda(batch, device)
    return _sharpness_from_gray(gray, short_edge)


def _sharpness_from_gray(gray, short_edge: int) -> list[tuple[float, float]]:
    resized = resize_cpu_batch_short_edge(
        gray,
        short_edge,
        interpolation="bilinear",
    )
    return _sharpness_from_resized(resized)


def _sharpness_from_resized(resized) -> list[tuple[float, float]]:
    import torch

    array = resized.to(torch.float32)
    center = array[:, :, 1:-1, 1:-1]
    laplacian = (
        array[:, :, :-2, 1:-1]
        + array[:, :, 2:, 1:-1]
        + array[:, :, 1:-1, :-2]
        + array[:, :, 1:-1, 2:]
        - 4.0 * center
    )
    gradient_x = array[:, :, 1:-1, 2:] - array[:, :, 1:-1, :-2]
    gradient_y = array[:, :, 2:, 1:-1] - array[:, :, :-2, 1:-1]
    laplacian_variance = laplacian.flatten(1).var(dim=1, correction=0)
    tenengrad = (gradient_x.square() + gradient_y.square()).flatten(1).mean(dim=1)
    return [
        (float(laplacian_value), float(tenengrad_value))
        for laplacian_value, tenengrad_value in zip(laplacian_variance, tenengrad)
    ]


def rolling_log_baseline(
    values: Sequence[float],
    timestamps_s: Sequence[float],
    *,
    window_seconds: float,
    guard_seconds: float,
) -> list[float]:
    if len(values) != len(timestamps_s):
        raise ValueError("values and timestamps_s must have equal lengths")
    if not values:
        raise ValueError("values cannot be empty")
    if any(
        not math.isfinite(float(value))
        for sequence in (values, timestamps_s)
        for value in sequence
    ):
        raise ValueError("values and timestamps_s must be finite")
    if any(
        current <= previous
        for previous, current in zip(timestamps_s, timestamps_s[1:])
    ):
        raise ValueError("timestamps_s must be strictly increasing")

    logs = [math.log(max(float(value), 1e-12)) for value in values]
    half_window = window_seconds / 2.0
    result: list[float] = []
    for timestamp, value in zip(timestamps_s, logs):
        window_start = bisect.bisect_left(timestamps_s, timestamp - half_window)
        window_end = bisect.bisect_right(timestamps_s, timestamp + half_window)
        guard_start = bisect.bisect_left(timestamps_s, timestamp - guard_seconds)
        guard_end = bisect.bisect_right(timestamps_s, timestamp + guard_seconds)
        neighborhood = logs[window_start:guard_start] + logs[guard_end:window_end]
        result.append(float(median(neighborhood or [value])))
    return result


def local_sharpness_ratios(
    laplacian_variance: Sequence[float],
    tenengrad: Sequence[float],
    timestamps_s: Sequence[float],
    config: TemporalConfig,
) -> tuple[list[float], list[float]]:
    if len(laplacian_variance) != len(tenengrad):
        raise ValueError("Laplacian and Tenengrad arrays must have equal lengths")
    laplacian_baseline = rolling_log_baseline(
        laplacian_variance,
        timestamps_s,
        window_seconds=config.baseline_window_s,
        guard_seconds=config.baseline_guard_s,
    )
    tenengrad_baseline = rolling_log_baseline(
        tenengrad,
        timestamps_s,
        window_seconds=config.baseline_window_s,
        guard_seconds=config.baseline_guard_s,
    )
    laplacian_ratio = [
        math.exp(math.log(max(float(value), 1e-12)) - baseline)
        for value, baseline in zip(laplacian_variance, laplacian_baseline)
    ]
    tenengrad_ratio = [
        math.exp(math.log(max(float(value), 1e-12)) - baseline)
        for value, baseline in zip(tenengrad, tenengrad_baseline)
    ]
    return laplacian_ratio, tenengrad_ratio


def build_frame_evidence_trace(
    *,
    frame_starts_s: Sequence[float],
    frame_ends_s: Sequence[float],
    quality_drop: Sequence[float],
    laplacian_variance: Sequence[float],
    tenengrad: Sequence[float],
    temporal_config: TemporalConfig,
) -> FrameEvidenceTrace:
    laplacian_ratio, tenengrad_ratio = local_sharpness_ratios(
        laplacian_variance,
        tenengrad,
        frame_starts_s,
        temporal_config,
    )
    return FrameEvidenceTrace.from_sequences(
        frame_starts_s=frame_starts_s,
        frame_ends_s=frame_ends_s,
        quality_drop=quality_drop,
        laplacian_ratio=laplacian_ratio,
        tenengrad_ratio=tenengrad_ratio,
    )
