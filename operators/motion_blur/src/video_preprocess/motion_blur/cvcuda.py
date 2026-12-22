from __future__ import annotations

from typing import Any, Sequence

from ..rgb24 import short_edge_size, validate_rgb24_frames


BACKEND_NAME = "cvcuda_pillow_cubic"


def cvcuda_module() -> Any:
    try:
        import cvcuda
    except ImportError as error:
        raise RuntimeError(
            "cvcuda_pillow_cubic requires an installed CV-CUDA Python package (cvcuda)"
        ) from error
    return cvcuda


def stack_rgb24_nhwc(frames: Sequence[object]):
    import numpy as np
    import torch

    return torch.from_numpy(np.stack(validate_rgb24_frames(frames), axis=0))


def prepare_device_views(
    source_cpu,
    *,
    short_edge: int,
    device: str,
):
    """Resize RGB24 NHWC tensors with CV-CUDA and normalize on the target device."""

    import torch

    cvcuda = cvcuda_module()
    if source_cpu.ndim != 4 or source_cpu.shape[-1] != 3:
        raise ValueError(
            f"expected NHWC RGB24 batch, got shape {tuple(source_cpu.shape)}"
        )
    if source_cpu.device.type != "cpu" or source_cpu.dtype != torch.uint8:
        raise ValueError("CV-CUDA source batch must be a CPU uint8 tensor")

    source = source_cpu.to(device)
    batch_size, height, width, channels = source.shape
    full_height, full_width = short_edge_size(height, width, short_edge)
    half_height = max(1, full_height // 2)
    half_width = max(1, full_width // 2)
    full = torch.empty(
        (batch_size, full_height, full_width, channels),
        dtype=torch.uint8,
        device=device,
    )
    half = torch.empty(
        (batch_size, half_height, half_width, channels),
        dtype=torch.uint8,
        device=device,
    )

    cv_source = cvcuda.as_tensor(source, "NHWC")
    cv_full = cvcuda.as_tensor(full, "NHWC")
    cv_half = cvcuda.as_tensor(half, "NHWC")
    cvcuda.pillowresize_into(
        cv_full,
        cv_source,
        cvcuda.Format.RGB8,
        cvcuda.Interp.CUBIC,
    )
    cvcuda.pillowresize_into(
        cv_half,
        cv_full,
        cvcuda.Format.RGB8,
        cvcuda.Interp.CUBIC,
    )
    cvcuda.Stream.current.sync()

    mean = torch.tensor(
        [0.485, 0.456, 0.406], dtype=torch.float32, device=device
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        [0.229, 0.224, 0.225], dtype=torch.float32, device=device
    ).view(1, 3, 1, 1)

    def normalize(batch):
        return (
            batch.permute(0, 3, 1, 2)
            .to(torch.float32)
            .div_(255.0)
            .sub_(mean)
            .div_(std)
        )

    full_normalized = normalize(full)
    half_normalized = normalize(half)
    if device.startswith("musa") and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    del cv_half, cv_full, cv_source
    return full_normalized, half_normalized
