from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray


Rgb24Frame: TypeAlias = NDArray[np.uint8]


def validate_rgb24_frames(frames: Sequence[object]) -> list[Rgb24Frame]:
    if not frames:
        raise ValueError("RGB24 frame batch cannot be empty")

    validated: list[Rgb24Frame] = []
    expected_shape: tuple[int, int, int] | None = None
    for index, frame in enumerate(frames):
        if not isinstance(frame, np.ndarray):
            raise TypeError(f"frame {index} must be a NumPy array")
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"frame {index} must have HxWx3 uint8 RGB24 layout; "
                f"got shape={frame.shape}, dtype={frame.dtype}"
            )
        if expected_shape is None:
            expected_shape = frame.shape
        elif frame.shape != expected_shape:
            raise ValueError(
                f"all RGB24 frames in a batch must have the same shape; "
                f"frame 0 is {expected_shape}, frame {index} is {frame.shape}"
            )
        validated.append(frame)
    return validated


def stack_rgb24_frames(frames: Sequence[object]):
    import torch

    validated = validate_rgb24_frames(frames)
    nhwc = np.stack(validated, axis=0)
    return torch.from_numpy(nhwc).permute(0, 3, 1, 2)


def short_edge_size(height: int, width: int, short_edge: int) -> list[int]:
    if height < 1 or width < 1:
        raise ValueError("frame dimensions must be positive")
    if short_edge < 1:
        raise ValueError("short_edge must be positive")
    scale = short_edge / min(height, width)
    return [max(1, round(height * scale)), max(1, round(width * scale))]


def resize_cpu_batch(
    batch,
    size: Sequence[int],
    *,
    interpolation: Literal["bilinear", "bicubic"],
):
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.v2.functional import resize

    if batch.ndim != 4:
        raise ValueError(f"expected NCHW batch, got shape {tuple(batch.shape)}")
    if batch.device.type != "cpu":
        raise ValueError("batched frame resize must run on CPU")
    if len(size) != 2 or any(int(value) < 1 for value in size):
        raise ValueError(f"resize size must be positive [height, width], got {size}")
    mode = {
        "bilinear": InterpolationMode.BILINEAR,
        "bicubic": InterpolationMode.BICUBIC,
    }[interpolation]
    return resize(batch, list(size), interpolation=mode, antialias=True)


def resize_cpu_batch_short_edge(
    batch,
    short_edge: int,
    *,
    interpolation: Literal["bilinear", "bicubic"],
):
    height, width = batch.shape[-2:]
    return resize_cpu_batch(
        batch,
        short_edge_size(height, width, short_edge),
        interpolation=interpolation,
    )
