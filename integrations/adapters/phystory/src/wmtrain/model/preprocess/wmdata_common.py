from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image

from wmtrain.model.utils.memory_context import (
    FRAMES_PER_CLIP,
    SECTION_STEP,
    SHORT_CONTEXT_STRIDE,
    TARGET_LENGTH,
    target_frame_indices_for_clip,
)


MODEL_FPS = 30
MEMORY_STRIDE = 15
MEMORY_FPS = MODEL_FPS / MEMORY_STRIDE
DEFAULT_MEMORY_BINS = (32, 64, 128, 256, 512, 1024, 2048)
OUTPUT_RESOLUTIONS = ((640, 352), (640, 480), (640, 640))
CALIBRATION_VECTOR_SIZE = 16
CALIBRATION_SCHEMAS = {
    "camera_calibration/pinhole@v1": ("fx", "fy", "cx", "cy"),
    "camera_calibration/pinhole@v2": ("fx", "fy", "cx", "cy"),
    "camera_calibration/opencv_radtan5@v1": (
        "fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2",
    ),
    "camera_calibration/opencv_fisheye4@v1": (
        "fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4", "alpha",
    ),
    "camera_calibration/fisheye624@v1": (
        "fx", "fy", "cx", "cy",
        "k0", "k1", "k2", "k3", "k4", "k5",
        "p0", "p1", "s0", "s1", "s2", "s3",
    ),
}


def memory_frame_indices(frame_count: int) -> np.ndarray:
    """Sample at 2 fps on the 30-fps timeline, with 15-frame gaps."""
    return np.arange(0, frame_count, MEMORY_STRIDE, dtype=np.int64)


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=".tmp_", suffix=".json", delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp_path, path)
    path.chmod(0o644)


def atomic_numpy_savez(path: str | Path, **arrays) -> None:
    with tempfile.TemporaryFile() as staging:
        np.savez(staging, **arrays)
        _publish_seekable_file(staging, path)


def _publish_seekable_file(staging, path: str | Path) -> None:
    """Serialize on local disk; object-storage mounts receive sequential writes only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging.seek(0)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".tmp_", suffix=path.suffix, delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        shutil.copyfileobj(staging, handle, length=8 * 1024**2)
    os.replace(tmp_path, path)
    path.chmod(0o644)


def atomic_torch_save(value, path: str | Path) -> None:
    with tempfile.TemporaryFile() as staging:
        torch.save(value, staging)
        _publish_seekable_file(staging, path)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def choose_output_resolution(source_width: int, source_height: int) -> tuple[int, int]:
    source_ratio = float(source_width) / float(source_height)
    return min(
        OUTPUT_RESOLUTIONS,
        key=lambda size: abs(math.log(source_ratio / (size[0] / size[1]))),
    )


def letterbox_transform(
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
) -> dict:
    scale = min(output_width / source_width, output_height / source_height)
    resized_width = min(output_width, round(source_width * scale))
    resized_height = min(output_height, round(source_height * scale))
    pad_left = (output_width - resized_width) // 2
    pad_top = (output_height - resized_height) // 2
    return {
        "method": "fit_with_symmetric_padding",
        "source_width": int(source_width),
        "source_height": int(source_height),
        "output_width": int(output_width),
        "output_height": int(output_height),
        "resized_width": int(resized_width),
        "resized_height": int(resized_height),
        "pad_left": int(pad_left),
        "pad_top": int(pad_top),
        "pad_right": int(output_width - resized_width - pad_left),
        "pad_bottom": int(output_height - resized_height - pad_top),
    }


def apply_letterbox(image: Image.Image, transform: dict) -> Image.Image:
    resized = image.resize(
        (transform["resized_width"], transform["resized_height"]),
        resample=Image.Resampling.BILINEAR,
    )
    output = Image.new(
        "RGB",
        (transform["output_width"], transform["output_height"]),
        (0, 0, 0),
    )
    output.paste(resized, (transform["pad_left"], transform["pad_top"]))
    return output


def pose9_to_matrix(pose9: Sequence[float]) -> np.ndarray:
    pose9 = np.asarray(pose9, dtype=np.float64)
    axis_x = pose9[3:6]
    axis_y = pose9[6:9]
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = axis_y - axis_x * np.dot(axis_x, axis_y)
    axis_y = axis_y / np.linalg.norm(axis_y)
    axis_z = np.cross(axis_x, axis_y)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.stack((axis_x, axis_y, axis_z), axis=1)
    matrix[:3, 3] = pose9[:3]
    return matrix


def relative_pose12(anchor_c2w: np.ndarray, c2ws: Iterable[np.ndarray]) -> torch.Tensor:
    anchor_w2c = np.linalg.inv(np.asarray(anchor_c2w, dtype=np.float64))
    rows = [
        (anchor_w2c @ np.asarray(c2w, dtype=np.float64))[:3].reshape(-1)
        for c2w in c2ws
    ]
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def model_timestamps_ns(start_ns: int, end_ns: int, max_frames: int | None) -> np.ndarray:
    frame_count = int(np.floor((int(end_ns) - int(start_ns)) * MODEL_FPS / 1_000_000_000)) + 1
    if max_frames is not None:
        frame_count = min(frame_count, int(max_frames))
    indices = np.arange(max(0, frame_count), dtype=np.int64)
    return int(start_ns) + np.rint(indices * (1_000_000_000 / MODEL_FPS)).astype(np.int64)


def nearest_indices(source_timestamps: np.ndarray, query_timestamps: np.ndarray) -> np.ndarray:
    source_timestamps = np.asarray(source_timestamps, dtype=np.int64)
    query_timestamps = np.asarray(query_timestamps, dtype=np.int64)
    right = np.searchsorted(source_timestamps, query_timestamps, side="left")
    right = np.clip(right, 0, len(source_timestamps) - 1)
    left = np.clip(right - 1, 0, len(source_timestamps) - 1)
    choose_right = np.abs(source_timestamps[right] - query_timestamps) < np.abs(
        source_timestamps[left] - query_timestamps
    )
    return np.where(choose_right, right, left)


def contiguous_true_ranges(mask: np.ndarray, minimum_length: int) -> list[tuple[int, int]]:
    boundaries = np.diff(np.pad(np.asarray(mask, dtype=np.int8), (1, 1)))
    starts = np.flatnonzero(boundaries == 1)
    ends = np.flatnonzero(boundaries == -1)
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if int(end - start) >= int(minimum_length)
    ]


def usable_model_frame_count(frame_count: int) -> int:
    if frame_count < FRAMES_PER_CLIP:
        return 0
    return ((int(frame_count) - 1) // SECTION_STEP) * SECTION_STEP + 1


def target_frame_indices(clip_idx: int) -> list[int]:
    return target_frame_indices_for_clip(int(clip_idx))


def sample_id(sequence_id: str, clip_idx: int) -> str:
    return f"{sequence_id}_clip{int(clip_idx):06d}"


def calibration_vector(row: dict, schema_id: str) -> np.ndarray:
    names = CALIBRATION_SCHEMAS[schema_id]
    values = np.zeros(CALIBRATION_VECTOR_SIZE, dtype=np.float64)
    values[: len(names)] = [row[name] for name in names]
    return values


def project_camera_points(
    points_camera: np.ndarray,
    calibration: np.ndarray,
    schema_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points_camera, dtype=np.float64)
    calibration = np.asarray(calibration, dtype=np.float64)
    finite = np.isfinite(points).all(axis=1)
    if schema_id == "camera_calibration/fisheye624@v1":
        norms = np.linalg.norm(points, axis=1)
        radius_xy = np.hypot(points[:, 0], points[:, 1])
        theta_all = np.arctan2(radius_xy, points[:, 2])
        valid = finite & (norms > 1e-5) & (theta_all < np.pi * 0.99)
    else:
        valid = finite & (points[:, 2] > 1e-5)
    pos_z = finite & (points[:, 2] > 1e-5)
    x = np.zeros(len(points), dtype=np.float64)
    y = np.zeros(len(points), dtype=np.float64)
    x[pos_z] = points[pos_z, 0] / points[pos_z, 2]
    y[pos_z] = points[pos_z, 1] / points[pos_z, 2]
    fx, fy, cx, cy = calibration[:4]

    if schema_id in {"camera_calibration/pinhole@v1", "camera_calibration/pinhole@v2"}:
        distorted_x = x
        distorted_y = y
    elif schema_id == "camera_calibration/opencv_radtan5@v1":
        k1, k2, k3, p1, p2 = calibration[4:9]
        radius2 = x * x + y * y
        radial = 1.0 + k1 * radius2 + k2 * radius2 ** 2 + k3 * radius2 ** 3
        distorted_x = x * radial + 2.0 * p1 * x * y + p2 * (radius2 + 2.0 * x * x)
        distorted_y = y * radial + p1 * (radius2 + 2.0 * y * y) + 2.0 * p2 * x * y
    elif schema_id == "camera_calibration/opencv_fisheye4@v1":
        k1, k2, k3, k4, alpha = calibration[4:9]
        radius = np.sqrt(x * x + y * y)
        theta = np.arctan(radius)
        theta2 = theta * theta
        theta_distorted = theta * (
            1.0 + k1 * theta2 + k2 * theta2 ** 2 + k3 * theta2 ** 3 + k4 * theta2 ** 4
        )
        scale = np.ones_like(radius)
        nonzero = radius > 0
        scale[nonzero] = theta_distorted[nonzero] / radius[nonzero]
        base_x = scale * x
        distorted_y = scale * y
        distorted_x = base_x + alpha * distorted_y
    elif schema_id == "camera_calibration/fisheye624@v1":
        k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3 = calibration[4:16]
        theta = np.arctan2(np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2), points[:, 2])
        phi = np.arctan2(points[:, 1], points[:, 0])
        theta2 = theta * theta
        radius = theta * (
            1.0 + k0 * theta2 + k1 * theta2 ** 2 + k2 * theta2 ** 3
            + k3 * theta2 ** 4 + k4 * theta2 ** 5 + k5 * theta2 ** 6
        )
        base_x = radius * np.cos(phi)
        base_y = radius * np.sin(phi)
        radius2 = radius * radius
        tangent_x = p0 * (2.0 * base_x * base_x + radius2) + 2.0 * p1 * base_x * base_y
        tangent_y = p1 * (2.0 * base_y * base_y + radius2) + 2.0 * p0 * base_x * base_y
        distorted_x = base_x + tangent_x + s0 * radius2 + s1 * radius2 ** 2
        distorted_y = base_y + tangent_y + s2 * radius2 + s3 * radius2 ** 2
    else:
        raise ValueError(f"Unsupported calibration schema: {schema_id}")

    pixels = np.stack((fx * distorted_x + cx, fy * distorted_y + cy), axis=1)
    valid &= np.isfinite(pixels).all(axis=1)
    return pixels, valid


def training_contract() -> dict:
    return {
        "model_timeline_fps": MODEL_FPS,
        "history_sampling_fps": MEMORY_FPS,
        "history_stride_model_frames": MEMORY_STRIDE,
        "target_source_frames_per_clip": FRAMES_PER_CLIP,
        "target_section_step_model_frames": SECTION_STEP,
        "target_latent_frames": TARGET_LENGTH,
        "target_predicted_latent_stride_model_frames": SHORT_CONTEXT_STRIDE,
        "target_predicted_latent_fps": MODEL_FPS / SHORT_CONTEXT_STRIDE,
    }
