"""Camera geometry needed to project reference-frame hands into review video."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

CALIBRATION_MODELS: dict[str, tuple[str, tuple[str, ...]]] = {
    "camera_calibration/pinhole@v1": ("pinhole", ("fx", "fy", "cx", "cy")),
    "camera_calibration/pinhole@v2": ("pinhole", ("fx", "fy", "cx", "cy")),
    "camera_calibration/double_sphere@v1": (
        "double_sphere", ("fx", "fy", "cx", "cy", "xi", "alpha"),
    ),
    "camera_calibration/opencv_radtan5@v1": (
        "opencv_radtan5", ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2"),
    ),
    "camera_calibration/opencv_fisheye4@v1": (
        "opencv_fisheye4", ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4", "alpha"),
    ),
    "camera_calibration/fisheye624@v1": (
        "fisheye624",
        ("fx", "fy", "cx", "cy", "k0", "k1", "k2", "k3", "k4", "k5",
         "p0", "p1", "s0", "s1", "s2", "s3"),
    ),
}

MAX_CAMERA_POSE_DELTA_NS = 100_000_000


def camera_pose_alignment_policy() -> dict[str, Any]:
    """Return the fixed, receipt-safe RGB-to-camera-pose alignment policy."""

    return {
        "anchor": "rgb_timestamp_ns",
        "exact": "exact_valid",
        "interpolation": "translation_linear_rotation_slerp",
        "fallback": "nearest_within_threshold",
        "max_pose_delta_ms": MAX_CAMERA_POSE_DELTA_NS / 1_000_000,
        "crosses_invalid_samples": False,
    }


def rotation_from_6d(value: Sequence[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (6,) or not np.isfinite(array).all():
        raise ValueError("Rotation6D must be finite float[6]")
    first = array[:3]
    first_norm = float(np.linalg.norm(first))
    if first_norm <= 1e-12:
        raise ValueError("degenerate Rotation6D first axis")
    axis0 = first / first_norm
    residual = array[3:] - float(np.dot(axis0, array[3:])) * axis0
    residual_norm = float(np.linalg.norm(residual))
    if residual_norm <= 1e-12:
        raise ValueError("degenerate Rotation6D second axis")
    axis1 = residual / residual_norm
    return np.column_stack((axis0, axis1, np.cross(axis0, axis1)))


def pose9_to_matrix(value: Sequence[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (9,) or not np.isfinite(array).all():
        raise ValueError("pose9 must be finite float[9]")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation_from_6d(array[3:])
    transform[:3, 3] = array[:3]
    return transform


@dataclass(frozen=True)
class PoseSample:
    """One timestamped ``T_R_from_C`` sample, or an explicit invalid sample."""

    timestamp_ns: int
    transform: np.ndarray | None


@dataclass(frozen=True)
class PoseIndex:
    """A strictly ordered camera-pose timeline used for RGB-time lookup."""

    samples: tuple[PoseSample, ...]
    timestamps_ns: tuple[int, ...]

    @classmethod
    def from_rows(cls, rows: Sequence[dict[str, Any]]) -> PoseIndex:
        samples = tuple(
            sorted(
                (_pose_sample(row) for row in rows),
                key=lambda item: item.timestamp_ns,
            )
        )
        timestamps_ns = tuple(sample.timestamp_ns for sample in samples)
        if any(left >= right for left, right in pairwise(timestamps_ns)):
            raise ValueError("camera pose timestamps must be unique and strictly increasing")
        return cls(samples=samples, timestamps_ns=timestamps_ns)


def resolve_pose(
    index: PoseIndex,
    timestamp_ns: int,
    *,
    max_delta_ns: int = MAX_CAMERA_POSE_DELTA_NS,
) -> np.ndarray | None:
    """Resolve ``T_R_from_C`` at an RGB timestamp without crossing bad data.

    Exact samples win. Interior timestamps interpolate between their two
    adjacent valid samples when both are within ``max_delta_ns``. Otherwise,
    the closest timestamp is used when it is within the same bound and valid.
    The fallback never skips over a closer invalid sample.
    """

    if max_delta_ns < 0:
        raise ValueError("max_delta_ns must be non-negative")
    if not index.samples:
        return None

    target = int(timestamp_ns)
    insertion = bisect_left(index.timestamps_ns, target)
    if insertion < len(index.samples) and index.timestamps_ns[insertion] == target:
        return index.samples[insertion].transform

    if 0 < insertion < len(index.samples):
        left = index.samples[insertion - 1]
        right = index.samples[insertion]
        if (
            left.transform is not None
            and right.transform is not None
            and target - left.timestamp_ns <= max_delta_ns
            and right.timestamp_ns - target <= max_delta_ns
        ):
            fraction = (target - left.timestamp_ns) / (right.timestamp_ns - left.timestamp_ns)
            return _interpolate_pose(left.transform, right.transform, fraction)

    candidate_indices = [
        candidate
        for candidate in (insertion - 1, insertion)
        if 0 <= candidate < len(index.samples)
    ]
    nearest = min(
        candidate_indices,
        key=lambda candidate: abs(index.timestamps_ns[candidate] - target),
    )
    sample = index.samples[nearest]
    if abs(sample.timestamp_ns - target) > max_delta_ns:
        return None
    return sample.transform


def _pose_sample(row: dict[str, Any]) -> PoseSample:
    transform = None
    if row.get("status") == "valid" and row.get("pose9") is not None:
        try:
            transform = pose9_to_matrix(row["pose9"])
        except (TypeError, ValueError):
            transform = None
    return PoseSample(timestamp_ns=int(row["timestamp_ns"]), transform=transform)


def _interpolate_pose(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    alpha = float(fraction)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {alpha}")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _slerp_rotations(left[:3, :3], right[:3, :3], alpha)
    transform[:3, 3] = (1.0 - alpha) * left[:3, 3] + alpha * right[:3, 3]
    return transform


def _slerp_rotations(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    first = _rotation_to_quaternion_xyzw(left)
    second = _rotation_to_quaternion_xyzw(right)
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    if dot > 0.9995:
        quaternion = _normalize_quaternion(first + fraction * (second - first))
    else:
        theta = math.acos(float(np.clip(dot, -1.0, 1.0)))
        sin_theta = math.sin(theta)
        quaternion = (
            math.sin((1.0 - fraction) * theta) / sin_theta * first
            + math.sin(fraction * theta) / sin_theta * second
        )
    return _quaternion_xyzw_to_rotation(quaternion)


def _normalize_quaternion(value: Sequence[float]) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if quaternion.shape != (4,) or not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("quaternion must be a finite non-zero float[4]")
    return quaternion / norm


def _rotation_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("rotation must be a finite 3x3 matrix")

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = [
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            0.25 * scale,
        ]
    else:
        axis = int(np.argmax(np.diag(matrix)))
        if axis == 0:
            scale = math.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
            quaternion = [
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
            ]
        elif axis == 1:
            scale = math.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
            quaternion = [
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
            ]
        else:
            scale = math.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
            quaternion = [
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
    return _normalize_quaternion(quaternion)


def _quaternion_xyzw_to_rotation(value: Sequence[float]) -> np.ndarray:
    x, y, z, w = _normalize_quaternion(value)
    return np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def transform_reference_to_camera(points_ref: np.ndarray, pose_r_from_c: np.ndarray) -> np.ndarray:
    points = np.asarray(points_ref, dtype=np.float64)
    rotation = pose_r_from_c[:3, :3]
    translation = pose_r_from_c[:3, 3]
    return (points - translation) @ rotation


@dataclass(frozen=True)
class Calibration:
    timestamp_ns: int
    status: str
    width: int
    height: int
    schema_id: str
    model: str
    parameters: dict[str, float]


def parse_calibrations(schema_id: str, rows: list[dict[str, Any]]) -> list[Calibration]:
    if schema_id not in CALIBRATION_MODELS:
        raise ValueError(f"unsupported calibration schema: {schema_id}")
    model, names = CALIBRATION_MODELS[schema_id]
    result = []
    for row in rows:
        result.append(Calibration(
            timestamp_ns=int(row["timestamp_ns"]),
            status=str(row.get("status")),
            width=int(row["image_width"]),
            height=int(row["image_height"]),
            schema_id=schema_id,
            model=model,
            parameters={name: float(row[name]) for name in names if row.get(name) is not None},
        ))
    return sorted(result, key=lambda sample: sample.timestamp_ns)


def active_calibration(samples: list[Calibration], timestamp_ns: int) -> Calibration | None:
    active = None
    for sample in samples:
        if sample.timestamp_ns > timestamp_ns:
            break
        active = sample
    return active


def project_camera_points(
    camera_points: np.ndarray,
    calibration: Calibration,
) -> tuple[np.ndarray, np.ndarray]:
    camera = np.asarray(camera_points, dtype=np.float64)
    if camera.ndim != 2 or camera.shape[1] != 3:
        raise ValueError("camera_points must have shape [N,3]")
    depth = camera[:, 2]
    pixels = np.full((len(camera), 2), np.nan, dtype=np.float64)
    finite = np.isfinite(camera).all(axis=1)
    valid = finite & (
        (np.linalg.norm(camera, axis=1) > 1e-12)
        if calibration.model in {"fisheye624", "double_sphere"} else (depth > 1e-12)
    )
    if not np.any(valid) or calibration.status != "valid":
        return pixels, depth
    p = calibration.parameters
    required = CALIBRATION_MODELS[calibration.schema_id][1]
    if any(name not in p or not math.isfinite(p[name]) for name in required):
        return pixels, depth
    points = camera[valid]
    if calibration.model == "double_sphere":
        xi, alpha = p["xi"], p["alpha"]
        if not 0.0 <= alpha <= 1.0:
            return pixels, depth
        distance = np.linalg.norm(points, axis=1)
        zeta = xi * distance + points[:, 2]
        d2 = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2 + zeta ** 2)
        denominator = alpha * d2 + (1.0 - alpha) * zeta
        w1 = alpha / (1.0 - alpha) if alpha <= 0.5 else (1.0 - alpha) / alpha
        domain_scale = np.sqrt(2.0 * w1 * xi + xi * xi + 1.0)
        w2 = (w1 + xi) / domain_scale if domain_scale > 0.0 else np.nan
        # Registered DS domain: positive denominator alone admits folded rear rays.
        in_domain = (denominator > 1e-12) & (points[:, 2] > -w2 * distance)
        xd = np.divide(points[:, 0], denominator,
                       out=np.full_like(denominator, np.nan), where=in_domain)
        yd = np.divide(points[:, 1], denominator,
                       out=np.full_like(denominator, np.nan), where=in_domain)
    elif calibration.model == "fisheye624":
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        radius_xy = np.sqrt(x * x + y * y)
        theta = np.arctan2(radius_xy, z)
        phi = np.arctan2(y, x)
        theta2 = theta * theta
        radial = theta.copy()
        power = theta * theta2
        for index in range(6):
            radial += p[f"k{index}"] * power
            power *= theta2
        ur, vr = radial * np.cos(phi), radial * np.sin(phi)
        r2 = radial * radial
        xd = ur + p["p0"] * (2.0 * ur * ur + r2) + 2.0 * p["p1"] * ur * vr
        yd = vr + p["p1"] * (2.0 * vr * vr + r2) + 2.0 * p["p0"] * ur * vr
        xd += p["s0"] * r2 + p["s1"] * r2 * r2
        yd += p["s2"] * r2 + p["s3"] * r2 * r2
    else:
        x, y = points[:, 0] / points[:, 2], points[:, 1] / points[:, 2]
        if calibration.model == "pinhole":
            xd, yd = x, y
        elif calibration.model == "opencv_radtan5":
            r2 = x * x + y * y
            radial = 1.0 + p["k1"] * r2 + p["k2"] * r2**2 + p["k3"] * r2**3
            xy = x * y
            xd = x * radial + 2.0 * p["p1"] * xy + p["p2"] * (r2 + 2.0 * x * x)
            yd = y * radial + p["p1"] * (r2 + 2.0 * y * y) + 2.0 * p["p2"] * xy
        else:
            radius = np.sqrt(x * x + y * y)
            theta = np.arctan(radius)
            theta2 = theta * theta
            theta_d = theta * (1.0 + p["k1"] * theta2 + p["k2"] * theta2**2
                               + p["k3"] * theta2**3 + p["k4"] * theta2**4)
            scale = np.ones_like(radius)
            nonzero = radius > 1e-12
            scale[nonzero] = theta_d[nonzero] / radius[nonzero]
            x_prime, y_prime = x * scale, y * scale
            xd, yd = x_prime + p["alpha"] * y_prime, y_prime
    pixels[valid, 0] = p["fx"] * xd + p["cx"]
    pixels[valid, 1] = p["fy"] * yd + p["cy"]
    return pixels, depth
