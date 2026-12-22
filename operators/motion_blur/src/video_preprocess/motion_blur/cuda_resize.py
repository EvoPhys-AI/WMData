"""Opt-in uint8 AA resize candidate matching the Torch 2.13 CPU int16 path."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np


REFERENCE_TORCH_COMMIT = "cf30153c4c131c8164ee7798e5022d810682e2cb"
CUDA_PREPROCESS_VERSION = "torch213-aa-int16-cuda-v1"


def validate_reference_runtime(torch, torchvision):
    if not (torch.__version__.startswith("2.13.") and torchvision.__version__.startswith("0.28.")):
        raise RuntimeError("cuda_tensor requires the validated Torch2.13/torchvision0.28 runtime; no CPU fallback")


@dataclass(frozen=True)
class AxisWeights:
    starts: np.ndarray
    counts: np.ndarray
    weights: np.ndarray
    precision: int


def _filter(value: float, mode: str) -> float:
    value = abs(value)
    if mode == "bilinear":
        return 1.0 - value if value < 1.0 else 0.0
    if value < 1.0:
        return ((1.5 * value - 2.5) * value) * value + 1.0
    if value < 2.0:
        return ((-0.5 * value + 2.5) * value - 4.0) * value + 2.0
    return 0.0


@lru_cache(maxsize=32)
def axis_weights(input_size: int, output_size: int, mode: str) -> AxisWeights:
    """Cache only one-axis geometry; no images or model data are retained."""
    if input_size < 1 or output_size < 1:
        raise ValueError("resize dimensions must be positive")
    if mode not in ("bilinear", "bicubic"):
        raise ValueError("resize mode must be bilinear or bicubic")
    scale = input_size / output_size
    support = (1.0 if mode == "bilinear" else 2.0) * max(1.0, scale)
    taps = math.ceil(support) * 2 + 1
    starts = np.empty(output_size, dtype=np.int32)
    counts = np.empty(output_size, dtype=np.int32)
    floating = np.zeros((output_size, taps), dtype=np.float64)
    maximum = 0.0
    inverse_scale = 1.0 / scale if scale >= 1.0 else 1.0
    for index in range(output_size):
        center = scale * (index + 0.5)
        first = max(int(center - support + 0.5), 0)
        count = min(max(min(int(center + support + 0.5), input_size) - first, 0), taps)
        total = 0.0
        for tap in range(count):
            value = _filter((tap + first - center + 0.5) * inverse_scale, mode)
            floating[index, tap] = value
            total += value
        if total != 0.0:
            for tap in range(count):
                floating[index, tap] /= total
                maximum = max(maximum, float(floating[index, tap]))
        starts[index], counts[index] = first, count
    precision = 0
    while precision < 22:
        if int(0.5 + maximum * (1 << (precision + 1))) >= (1 << 15):
            break
        precision += 1
    integer = np.empty_like(floating, dtype=np.int16)
    for index in range(output_size):
        for tap in range(taps):
            value = floating[index, tap] * (1 << precision)
            integer[index, tap] = int(value - 0.5 if value < 0 else value + 0.5)
    for array in (starts, counts, integer):
        array.flags.writeable = False
    return AxisWeights(starts, counts, integer, precision)


def row_bands(vertical: AxisWeights, row_bytes: int, max_scratch_bytes: int):
    """Partition output rows so each horizontal intermediate has a fixed bound."""
    bands = []
    top = 0
    while top < len(vertical.starts):
        bottom = top + 1
        source_top = int(vertical.starts[top])
        source_bottom = source_top + int(vertical.counts[top])
        if (source_bottom - source_top) * row_bytes > max_scratch_bytes:
            raise ValueError("scratch bound cannot hold one output row's AA footprint")
        while bottom < len(vertical.starts):
            next_bottom = int(vertical.starts[bottom]) + int(vertical.counts[bottom])
            if (max(source_bottom, next_bottom) - source_top) * row_bytes > max_scratch_bytes:
                break
            source_bottom = max(source_bottom, next_bottom)
            bottom += 1
        bands.append((top, bottom, source_top, source_bottom))
        top = bottom
    return bands


@lru_cache(maxsize=8)
def _module(device: int):
    import cupy as cp

    with cp.cuda.Device(device):
        return cp.RawModule(code=Path(__file__).with_name("resize_uint8.cu").read_text(),
                            options=("--std=c++17", "--fmad=false"))


@lru_cache(maxsize=32)
def _device_weights(device: int, input_size: int, output_size: int, mode: str):
    import cupy as cp

    axis = axis_weights(input_size, output_size, mode)
    with cp.cuda.Device(device):
        arrays = tuple(cp.asarray(value) for value in (axis.starts, axis.counts, axis.weights))
        ready = cp.cuda.Event(disable_timing=True)
        ready.record()
        return arrays, ready, axis


def _current_weights(device: int, input_size: int, output_size: int, mode: str, owners):
    import cupy as cp

    entry = _device_weights(device, input_size, output_size, mode)
    arrays, ready, _ = entry
    cp.cuda.get_current_stream().wait_event(ready)
    if owners is not None:
        owners.append(entry)
    return arrays


def resize_uint8(source, size, *, mode: str, max_scratch_bytes: int = 32 * 1024 * 1024,
                 _owners=None):
    """Resize device NHWC uint8 C1/C3; no backend fallback or default integration.

    Input/output tensors are caller-sized. Only the extra horizontal temporary
    is bounded, including a single frame whose source geometry exceeds the cap.
    """
    import cupy as cp

    if not isinstance(source, cp.ndarray) or source.dtype != cp.uint8:
        raise TypeError("source must be a CuPy uint8 array")
    if source.ndim != 4 or source.shape[-1] not in (1, 3) or not source.flags.c_contiguous:
        raise ValueError("source must be contiguous NHWC with one or three channels")
    if len(size) != 2 or any(type(value) is not int or value < 1 for value in size):
        raise ValueError("size must contain positive output height and width")
    count, height, width, channels = source.shape
    if count < 1 or height < 1 or width < 1 or max_scratch_bytes < 1:
        raise ValueError("source dimensions and scratch bound must be positive")
    out_height, out_width = size
    vertical = axis_weights(height, out_height, mode)
    horizontal = axis_weights(width, out_width, mode)
    bands = row_bands(vertical, out_width * channels, max_scratch_bytes)
    device = source.device.id
    if cp.cuda.runtime.getDevice() != device:
        raise ValueError("source must be on the current CUDA device")
    xstart, xcount, xweights = _current_weights(device, width, out_width, mode, _owners)
    ystart, ycount, yweights = _current_weights(device, height, out_height, mode, _owners)
    horizontal_kernel = _module(device).get_function("resize_horizontal")
    vertical_kernel = _module(device).get_function("resize_vertical")
    result = cp.empty((count, out_height, out_width, channels), dtype=cp.uint8)
    for frame in range(count):
        for top, bottom, first, stop in bands:
            temporary = cp.empty((stop - first, out_width, channels), dtype=cp.uint8)
            elements = temporary.size
            horizontal_kernel(((elements + 255) // 256,), (256,), (
                source, temporary, xstart, xcount, xweights,
                np.int64(frame * height * width * channels), np.int32(first),
                np.int32(stop - first), np.int32(width), np.int32(out_width),
                np.int32(channels), np.int32(horizontal.weights.shape[1]),
                np.int32(horizontal.precision)))
            elements = (bottom - top) * out_width * channels
            vertical_kernel(((elements + 255) // 256,), (256,), (
                temporary, result, ystart, ycount, yweights,
                np.int64(frame * out_height * out_width * channels),
                np.int32(first), np.int32(top), np.int32(bottom), np.int32(out_width),
                np.int32(channels), np.int32(vertical.weights.shape[1]),
                np.int32(vertical.precision)))
    return result


def resize_host_uint8(source: np.ndarray, size, *, mode: str, grayscale: bool = False,
                      max_scratch_bytes: int = 32 * 1024 * 1024, _owners=None):
    """Upload bounded source-row bands; both source and horizontal scratch fit the cap.

    The caller retains the host source until its stream completes. Grayscale is
    computed before resizing, preserving the CPU reference's uint8 boundary.
    """
    import cupy as cp

    if (not isinstance(source, np.ndarray) or source.dtype != np.uint8
            or source.ndim != 4 or source.shape[-1] != 3 or not source.flags.c_contiguous):
        raise ValueError("host source must be contiguous NHWC uint8 RGB")
    if len(size) != 2 or any(type(value) is not int or value < 1 for value in size):
        raise ValueError("size must contain positive output height and width")
    count, height, width, _ = source.shape
    if count < 1 or height < 1 or width < 1 or max_scratch_bytes < 1:
        raise ValueError("source dimensions and scratch bound must be positive")
    channels = 1 if grayscale else 3
    out_height, out_width = size
    vertical = axis_weights(height, out_height, mode)
    horizontal = axis_weights(width, out_width, mode)
    bands = row_bands(vertical, max(width * 3, out_width * channels), max_scratch_bytes)
    device = cp.cuda.runtime.getDevice()
    xstart, xcount, xweights = _current_weights(device, width, out_width, mode, _owners)
    ystart, ycount, yweights = _current_weights(device, height, out_height, mode, _owners)
    module = _module(device)
    horizontal_kernel = module.get_function("resize_horizontal")
    vertical_kernel = module.get_function("resize_vertical")
    gray_kernel = module.get_function("rgb_to_gray") if grayscale else None
    result = cp.empty((count, out_height, out_width, channels), dtype=cp.uint8)
    for frame in range(count):
        for top, bottom, first, stop in bands:
            uploaded = cp.asarray(source[frame, first:stop])
            if grayscale:
                gray = cp.empty((stop - first, width, 1), dtype=cp.uint8)
                pixels = (stop - first) * width
                gray_kernel(((pixels + 255) // 256,), (256,), (uploaded, gray, np.int64(pixels)))
                input_array = gray
            else:
                input_array = uploaded
            temporary = cp.empty((stop - first, out_width, channels), dtype=cp.uint8)
            elements = temporary.size
            horizontal_kernel(((elements + 255) // 256,), (256,), (
                input_array, temporary, xstart, xcount, xweights, np.int64(0), np.int32(0),
                np.int32(stop - first), np.int32(width), np.int32(out_width),
                np.int32(channels), np.int32(horizontal.weights.shape[1]),
                np.int32(horizontal.precision)))
            elements = (bottom - top) * out_width * channels
            vertical_kernel(((elements + 255) // 256,), (256,), (
                temporary, result, ystart, ycount, yweights,
                np.int64(frame * out_height * out_width * channels),
                np.int32(first), np.int32(top), np.int32(bottom), np.int32(out_width),
                np.int32(channels), np.int32(vertical.weights.shape[1]),
                np.int32(vertical.precision)))
    return result


def normalize_rgb(source):
    """Preserve three separate correctly-rounded FP32 divide/subtract/divide steps."""
    import cupy as cp

    if source.dtype != cp.uint8 or source.ndim != 4 or source.shape[-1] != 3:
        raise ValueError("normalization requires NHWC RGB uint8")
    output = cp.empty(source.shape, dtype=cp.float32)
    kernel = _module(source.device.id).get_function("normalize_rgb")
    kernel(((source.size + 255) // 256,), (256,), (source, output, np.int64(source.size)))
    return output
