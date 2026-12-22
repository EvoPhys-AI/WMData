"""Shared WMData package reading and geometry for post-conversion review."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Sequence

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RGB_SCHEMA = "rgb/frames@v1"
CAMERA_POSE_SCHEMA = "camera_pose/pose9@v1"
LANDMARK_SCHEMA = "hand/landmarks21@v1"
JOINT_POSES_SCHEMA = "hand/joint_poses25@v1"
WRIST_SCHEMA = "hand/wrist_pose@v1"
MANO_SCHEMA = "hand/mano@v1"
MANO_FLAT_MEAN_SCHEMA = "hand/mano_flat_mean@v1"
MANO_WILOR_SCHEMA = "hand/mano_wilor@v1"
MANO_SCHEMAS = frozenset({MANO_SCHEMA, MANO_FLAT_MEAN_SCHEMA, MANO_WILOR_SCHEMA})

CALIBRATION_MODELS: dict[str, tuple[str, tuple[str, ...]]] = {
    "camera_calibration/pinhole@v1": (
        "pinhole",
        ("fx", "fy", "cx", "cy"),
    ),
    "camera_calibration/pinhole@v2": (
        "pinhole",
        ("fx", "fy", "cx", "cy"),
    ),
    "camera_calibration/double_sphere@v1": (
        "double_sphere",
        ("fx", "fy", "cx", "cy", "xi", "alpha"),
    ),
    "camera_calibration/opencv_radtan5@v1": (
        "opencv_radtan5",
        ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2"),
    ),
    "camera_calibration/opencv_fisheye4@v1": (
        "opencv_fisheye4",
        ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4", "alpha"),
    ),
    "camera_calibration/fisheye624@v1": (
        "fisheye624",
        (
            "fx", "fy", "cx", "cy", "k0", "k1", "k2", "k3", "k4", "k5",
            "p0", "p1", "s0", "s1", "s2", "s3",
        ),
    ),
}

HAND_CONTENT_TYPES = {
    LANDMARK_SCHEMA: "hand_landmarks",
    JOINT_POSES_SCHEMA: "hand_joint_poses",
    WRIST_SCHEMA: "wrist_pose",
    MANO_SCHEMA: "hand_mano",
    MANO_FLAT_MEAN_SCHEMA: "hand_mano",
    MANO_WILOR_SCHEMA: "hand_mano",
}

LANDMARK_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

JOINT_POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8), (8, 9),
    (0, 10), (10, 11), (11, 12), (12, 13), (13, 14),
    (0, 15), (15, 16), (16, 17), (17, 18), (18, 19),
    (0, 20), (20, 21), (21, 22), (22, 23), (23, 24),
)


def safe_package_path(dataset_root: Path, relative_value: str) -> Path:
    """Resolve a package catalog path without permitting root escape."""

    root = dataset_root.expanduser().resolve(strict=True)
    relative = PurePosixPath(str(relative_value))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"unsafe package-relative path: {relative_value!r}")
    path = root.joinpath(*relative.parts).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"package path escapes Dataset Root: {relative_value!r}")
    return path


def ensure_output_outside_dataset(dataset_root: Path, output_path: Path) -> None:
    root = dataset_root.expanduser().resolve(strict=True)
    destination = output_path.expanduser().resolve()
    if destination == root or destination.is_relative_to(root):
        raise ValueError("review outputs must be written outside the immutable Dataset Root")


class PackageReader:
    """Read only objects registered by a published WMData package catalog."""

    def __init__(self, dataset_root: Path):
        self.root = dataset_root.expanduser().resolve(strict=True)
        self.files_read: set[str] = set()
        self.dataset = json.loads(self._read_text("dataset.json"))
        self.trajectories = self._table("meta/trajectories.parquet").to_pylist()
        self.streams = self._table("meta/streams.parquet").to_pylist()
        self.provenance = self._table("meta/provenance.parquet").to_pylist()
        self.files = self._table("meta/files.parquet").to_pylist()
        self.extents = self._table("meta/extents.parquet").to_pylist()
        self.files_by_id = {str(row["file_id"]): row for row in self.files}
        self.streams_by_id = {str(row["stream_id"]): row for row in self.streams}

    def _read_text(self, relative: str) -> str:
        path = safe_package_path(self.root, relative)
        self.files_read.add(relative)
        return path.read_text(encoding="utf-8")

    def _table(self, relative: str) -> pa.Table:
        path = safe_package_path(self.root, relative)
        self.files_read.add(relative)
        return pq.read_table(path)

    def trajectory_streams(self, trajectory_index: int) -> list[dict[str, Any]]:
        return [
            row for row in self.streams
            if int(row["trajectory_index"]) == int(trajectory_index)
        ]

    def component(self, stream_id: str, content_type: str) -> pa.Table:
        pieces: list[tuple[int, pa.Table]] = []
        for extent in self.extents:
            if str(extent["stream_id"]) != stream_id:
                continue
            file_row = self.files_by_id[str(extent["file_id"])]
            if file_row.get("storage_type") != "parquet":
                continue
            if file_row.get("content_type") != content_type:
                continue
            relative = str(file_row["relative_path"])
            path = safe_package_path(self.root, relative)
            self.files_read.add(relative)
            row_group = extent.get("row_group_id")
            if row_group is None:
                raise ValueError(f"Parquet extent for {stream_id} has no row_group_id")
            table = pq.ParquetFile(path).read_row_group(int(row_group))
            pieces.append((int(extent["logical_sample_start"]), table))
        if not pieces:
            raise ValueError(f"missing {content_type} Parquet extents for stream {stream_id}")
        pieces.sort(key=lambda item: item[0])
        return pa.concat_tables([table for _, table in pieces], promote_options="default")

    def video_extents(self, stream_id: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for extent in self.extents:
            if str(extent["stream_id"]) != stream_id:
                continue
            file_row = self.files_by_id[str(extent["file_id"])]
            if (
                file_row.get("storage_type") == "video"
                and file_row.get("content_type") == "rgb_video"
            ):
                result.append({**extent, "file": file_row})
        return sorted(result, key=lambda row: int(row["logical_sample_start"]))

    def rgb_metadata(self, stream_id: str) -> list[dict[str, int]]:
        rows: list[dict[str, int]] = []
        for extent in self.video_extents(stream_id):
            logical_start = int(extent["logical_sample_start"])
            count = int(extent["logical_sample_count"])
            frame_pts = extent.get("video_frame_pts") or []
            timestamps = extent.get("video_timestamp_ns") or []
            if len(frame_pts) != count or len(timestamps) != count:
                raise ValueError(
                    f"RGB video extent for {stream_id} has an incomplete frame mapping"
                )
            rows.extend(
                {
                    "frame_index": logical_start + offset,
                    "timestamp_ns": int(timestamps[offset]),
                    "video_pts": int(frame_pts[offset]),
                }
                for offset in range(count)
            )
        if not rows:
            raise ValueError(f"missing rgb_video extents for stream {stream_id}")
        return rows

    def iter_video_frames(
        self,
        stream_id: str,
        wanted_indices: set[int] | None = None,
    ) -> Iterator[tuple[int, Any]]:
        """Yield ``(logical_frame_index, av.VideoFrame)`` over all video Extents.

        Per-frame PTS mappings define logical ownership. A file may contain more
        than one Extent and an RGB Stream may use more than one file.
        """

        extents_by_file: dict[str, list[dict[str, Any]]] = {}
        for extent in self.video_extents(stream_id):
            extents_by_file.setdefault(str(extent["file_id"]), []).append(extent)
        for file_id, extents in sorted(
            extents_by_file.items(),
            key=lambda item: min(int(row["logical_sample_start"]) for row in item[1]),
        ):
            file_row = self.files_by_id[file_id]
            relative = str(file_row["relative_path"])
            path = safe_package_path(self.root, relative)
            self.files_read.add(relative)
            logical_by_pts: dict[int, int] = {}
            for extent in sorted(extents, key=lambda row: int(row["logical_sample_start"])):
                count = int(extent["logical_sample_count"])
                logical_start = int(extent["logical_sample_start"])
                frame_pts = extent.get("video_frame_pts") or []
                if len(frame_pts) != count:
                    raise ValueError(f"incomplete video_frame_pts for {stream_id}")
                for offset, pts in enumerate(frame_pts):
                    if int(pts) in logical_by_pts:
                        raise ValueError(f"duplicate video PTS ownership for {stream_id}")
                    logical_by_pts[int(pts)] = logical_start + offset
            container = av.open(str(path))
            try:
                video_streams = [stream for stream in container.streams if stream.type == "video"]
                if len(video_streams) != 1:
                    raise ValueError(f"expected one video stream in {relative}")
                for frame in container.decode(video_streams[0]):
                    if frame.pts is None or int(frame.pts) not in logical_by_pts:
                        continue
                    logical_index = logical_by_pts[int(frame.pts)]
                    if wanted_indices is None or logical_index in wanted_indices:
                        yield logical_index, frame
            finally:
                container.close()


def nearest_indices(source: np.ndarray, targets: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    if not len(source):
        raise ValueError("cannot align an empty timestamp Stream")
    right = np.searchsorted(source, targets, side="left")
    previous = np.clip(right - 1, 0, len(source) - 1)
    following = np.clip(right, 0, len(source) - 1)
    use_following = np.abs(source[following] - targets) < np.abs(source[previous] - targets)
    return np.where(use_following, following, previous).astype(np.int64)


def active_indices(source: np.ndarray, targets: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    if not len(source):
        return np.full(len(targets), -1, dtype=np.int64)
    return np.searchsorted(source, targets, side="right").astype(np.int64) - 1


def rotation_from_6d(value: Sequence[float]) -> tuple[np.ndarray, dict[str, float]]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (6,) or not np.isfinite(array).all():
        raise ValueError("Rotation6D must be finite float[6]")
    a1, a2 = array[:3], array[3:]
    n1 = float(np.linalg.norm(a1))
    if n1 <= 1e-12:
        raise ValueError("degenerate Rotation6D first axis")
    b1 = a1 / n1
    residual = a2 - float(np.dot(b1, a2)) * b1
    n2 = float(np.linalg.norm(residual))
    if n2 <= 1e-12:
        raise ValueError("degenerate Rotation6D second axis")
    b2 = residual / n2
    b3 = np.cross(b1, b2)
    rotation = np.column_stack((b1, b2, b3))
    return rotation, {
        "axis0_norm_error": abs(n1 - 1.0),
        "axis1_norm_error": abs(float(np.linalg.norm(a2)) - 1.0),
        "axis_dot_error": abs(float(np.dot(a1, a2))),
        "det_error": abs(float(np.linalg.det(rotation)) - 1.0),
        "orthonormal_error": float(np.max(np.abs(rotation.T @ rotation - np.eye(3)))),
    }


def pose9_to_matrix(value: Sequence[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (9,) or not np.isfinite(array).all():
        raise ValueError("pose9 must be finite float[9]")
    rotation, _ = rotation_from_6d(array[3:])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = array[:3]
    return transform


def axis_angle_to_matrix(value: Sequence[float]) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("axis-angle must be finite float[3]")
    angle = float(np.linalg.norm(vector))
    if angle <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = vector / angle
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


@dataclass(frozen=True)
class CalibrationSample:
    timestamp_ns: int
    status: str
    width: int
    height: int
    schema_id: str
    model: str
    parameters: dict[str, float]


def calibration_samples(
    schema_id: str,
    rows: Sequence[dict[str, Any]],
) -> tuple[CalibrationSample, ...]:
    if schema_id not in CALIBRATION_MODELS:
        raise ValueError(f"unregistered calibration schema: {schema_id}")
    model, names = CALIBRATION_MODELS[schema_id]
    result: list[CalibrationSample] = []
    for row in rows:
        status = str(row.get("status"))
        parameters = {
            name: float(row[name])
            for name in names
            if row.get(name) is not None
        }
        result.append(
            CalibrationSample(
                timestamp_ns=int(row["timestamp_ns"]),
                status=status,
                width=int(row["image_width"]),
                height=int(row["image_height"]),
                schema_id=schema_id,
                model=model,
                parameters=parameters,
            )
        )
    return tuple(sorted(result, key=lambda sample: sample.timestamp_ns))


def project_camera_points(
    camera_points: np.ndarray,
    calibration: CalibrationSample,
) -> tuple[np.ndarray, np.ndarray]:
    """Project C-frame points using every registered calibration model."""

    camera = np.asarray(camera_points, dtype=np.float64)
    if camera.ndim != 2 or camera.shape[1] != 3:
        raise ValueError("camera_points must have shape [N,3]")
    depth = camera[:, 2]
    pixels = np.full((len(camera), 2), np.nan, dtype=np.float64)
    finite = np.isfinite(camera).all(axis=1)
    valid = finite & (
        (np.linalg.norm(camera, axis=1) > 1e-12)
        if calibration.model in {"fisheye624", "double_sphere"}
        else (depth > 1e-12)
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
        if not (p["fx"] > 0 and p["fy"] > 0 and 0 <= alpha <= 1):
            return pixels, depth
        # Usenko et al., Eqs. 40–45: the denominator alone also admits
        # folded rays, so retain only the one-to-one projection domain.
        w1 = alpha / (1 - alpha) if alpha <= 0.5 else (1 - alpha) / alpha
        domain_squared = 2 * w1 * xi + xi * xi + 1
        if not math.isfinite(domain_squared) or domain_squared <= 0:
            return pixels, depth
        w2 = (w1 + xi) / math.sqrt(domain_squared)
        norm = np.linalg.norm(points, axis=1)
        zeta = xi * norm + points[:, 2]
        d2 = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2 + zeta ** 2)
        denominator = alpha * d2 + (1 - alpha) * zeta
        domain = (
            (points[:, 2] > -w2 * norm)
            & ((norm + xi * points[:, 2]) > 1e-12)
            & np.isfinite(denominator)
            & (denominator > 1e-12)
        )
        xd = np.divide(points[:, 0], denominator, out=np.full(len(points), np.nan), where=domain)
        yd = np.divide(points[:, 1], denominator, out=np.full(len(points), np.nan), where=domain)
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
        ur = radial * np.cos(phi)
        vr = radial * np.sin(phi)
        r2 = radial * radial
        tx = p["p0"] * (2.0 * ur * ur + r2) + 2.0 * p["p1"] * ur * vr
        ty = p["p1"] * (2.0 * vr * vr + r2) + 2.0 * p["p0"] * ur * vr
        tpx = p["s0"] * r2 + p["s1"] * r2 * r2
        tpy = p["s2"] * r2 + p["s3"] * r2 * r2
        xd, yd = ur + tx + tpx, vr + ty + tpy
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
        elif calibration.model == "opencv_fisheye4":
            radius = np.sqrt(x * x + y * y)
            theta = np.arctan(radius)
            theta2 = theta * theta
            theta_d = theta * (
                1.0 + p["k1"] * theta2 + p["k2"] * theta2**2
                + p["k3"] * theta2**3 + p["k4"] * theta2**4
            )
            scale = np.ones_like(radius)
            nonzero = radius > 1e-12
            scale[nonzero] = theta_d[nonzero] / radius[nonzero]
            x_prime, y_prime = x * scale, y * scale
            xd = x_prime + p["alpha"] * y_prime
            yd = y_prime
        else:  # pragma: no cover - registry and parser guard this branch
            raise ValueError(f"unsupported calibration model {calibration.model!r}")
    pixels[valid, 0] = p["fx"] * xd + p["cx"]
    pixels[valid, 1] = p["fy"] * yd + p["cy"]
    return pixels, depth


def _angular_ray(coordinates: np.ndarray) -> np.ndarray:
    """Map a 2D angular vector around +Z to a unit camera ray."""

    coordinates = np.asarray(coordinates, dtype=np.float64)
    theta = float(np.linalg.norm(coordinates))
    if theta <= 1e-12:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    direction = coordinates / theta
    return np.asarray([
        math.sin(theta) * direction[0],
        math.sin(theta) * direction[1],
        math.cos(theta),
    ], dtype=np.float64)


def _unproject_double_sphere(
    targets: np.ndarray,
    calibration: CalibrationSample,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form DS inverse, Usenko et al., Eqs. 46–51.

    https://arxiv.org/abs/1807.08957. Out-of-domain pixels stay invalid;
    neither square root is clamped to manufacture a bearing vector.
    """

    rays = np.full((len(targets), 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(targets), dtype=bool)
    p = calibration.parameters
    if any(name not in p or not math.isfinite(p[name]) for name in CALIBRATION_MODELS[calibration.schema_id][1]):
        return rays, valid
    xi, alpha = p["xi"], p["alpha"]
    if not (p["fx"] > 0 and p["fy"] > 0 and 0 <= alpha <= 1):
        return rays, valid
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        mx = (targets[:, 0] - p["cx"]) / p["fx"]
        my = (targets[:, 1] - p["cy"]) / p["fy"]
        r2 = mx * mx + my * my
        first_root = 1 - (2 * alpha - 1) * r2
        mz = (1 - alpha * alpha * r2) / (alpha * np.sqrt(first_root) + 1 - alpha)
        second_root = mz * mz + (1 - xi * xi) * r2
        factor = (mz * xi + np.sqrt(second_root)) / (mz * mz + r2)
        vectors = np.column_stack((factor * mx, factor * my, factor * mz - xi))
        norms = np.linalg.norm(vectors, axis=1)
        valid = (
            np.isfinite(targets).all(axis=1) & (first_root >= 0) & (second_root >= 0)
            & np.isfinite(vectors).all(axis=1) & (norms > 1e-12)
        )
        rays[valid] = vectors[valid] / norms[valid, None]
    # The schema permits arbitrary finite xi. Reject the wrong inverse
    # branch and singular boundaries using the same forward model domain.
    reproduced, _ = project_camera_points(rays, calibration)
    valid &= np.isfinite(reproduced).all(axis=1) & (np.linalg.norm(reproduced - targets, axis=1) <= 1e-4)
    rays[~valid] = np.nan
    return rays, valid


def unproject_pixels(
    pixels: np.ndarray,
    calibration: CalibrationSample,
    *,
    iterations: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert every registered calibration to unit C-frame rays.

    DS and pinhole use closed forms; the other models use Newton iteration.
    The inverse is used for diagnostic camera frustums, not Dataset truth.
    ``valid`` is false outside the model domain or when inversion fails.
    """

    targets = np.asarray(pixels, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("pixels must have shape [N,2]")
    rays = np.full((len(targets), 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(targets), dtype=bool)
    if calibration.status != "valid":
        return rays, valid
    if calibration.model == "double_sphere":
        return _unproject_double_sphere(targets, calibration)
    p = calibration.parameters
    if calibration.model == "pinhole":
        vectors = np.column_stack((
            (targets[:, 0] - p["cx"]) / p["fx"],
            (targets[:, 1] - p["cy"]) / p["fy"],
            np.ones(len(targets)),
        ))
        norms = np.linalg.norm(vectors, axis=1)
        valid = np.isfinite(vectors).all(axis=1) & (norms > 1e-12)
        rays[valid] = vectors[valid] / norms[valid, None]
        return rays, valid

    maximum_theta = math.pi - 1e-4 if calibration.model == "fisheye624" else math.pi / 2 - 1e-4
    for index, target in enumerate(targets):
        normalized = np.asarray([
            (target[0] - p["cx"]) / p["fx"],
            (target[1] - p["cy"]) / p["fy"],
        ])
        radius = float(np.linalg.norm(normalized))
        coordinates = normalized.copy()
        if radius > 1e-12:
            coordinates *= min(maximum_theta * 0.9, math.atan(radius)) / radius
        for _ in range(iterations):
            ray = _angular_ray(coordinates)
            projected, _ = project_camera_points(ray[None, :], calibration)
            if not np.isfinite(projected[0]).all():
                break
            residual = projected[0] - target
            if float(np.linalg.norm(residual)) <= 1e-7:
                break
            epsilon = 1e-6
            jacobian = np.empty((2, 2), dtype=np.float64)
            for axis in range(2):
                perturbed = coordinates.copy()
                perturbed[axis] += epsilon
                pixel_plus, _ = project_camera_points(_angular_ray(perturbed)[None, :], calibration)
                perturbed[axis] -= 2.0 * epsilon
                pixel_minus, _ = project_camera_points(_angular_ray(perturbed)[None, :], calibration)
                if not np.isfinite(pixel_plus[0]).all() or not np.isfinite(pixel_minus[0]).all():
                    jacobian[:] = np.nan
                    break
                jacobian[:, axis] = (pixel_plus[0] - pixel_minus[0]) / (2.0 * epsilon)
            if not np.isfinite(jacobian).all():
                break
            try:
                step = np.linalg.solve(jacobian, residual)
            except np.linalg.LinAlgError:
                break
            coordinates -= step
            theta = float(np.linalg.norm(coordinates))
            if theta > maximum_theta:
                coordinates *= maximum_theta / theta
        ray = _angular_ray(coordinates)
        reproduced, _ = project_camera_points(ray[None, :], calibration)
        if np.isfinite(reproduced[0]).all() and float(np.linalg.norm(reproduced[0] - target)) <= 1e-4:
            rays[index] = ray
            valid[index] = True
    return rays, valid


@dataclass(frozen=True)
class HandGeometrySample:
    timestamp_ns: int
    status: str
    points_ref: np.ndarray | None
    poses_ref: np.ndarray | None
    root_pose_ref: np.ndarray | None


def hand_geometry_samples(
    schema_id: str,
    rows: Sequence[dict[str, Any]],
) -> tuple[HandGeometrySample, ...]:
    """Expose only geometry directly encoded by a registered Hand schema.

    MANO mesh/joints are deliberately not synthesized because model files are
    external to the published WMData package. Its encoded root transform is
    still available for 3D/2D review.
    """

    result: list[HandGeometrySample] = []
    for row in rows:
        status = str(row.get("status"))
        points: np.ndarray | None = None
        poses: np.ndarray | None = None
        root: np.ndarray | None = None
        if status == "valid":
            if schema_id == LANDMARK_SCHEMA:
                points = np.asarray(row["positions_ref"], dtype=np.float64)
            elif schema_id == JOINT_POSES_SCHEMA:
                encoded = np.asarray(row["joint_pose_ref"], dtype=np.float64)
                poses = np.stack([pose9_to_matrix(value) for value in encoded])
                points = poses[:, :3, 3]
                root = poses[0]
            elif schema_id == WRIST_SCHEMA:
                root = pose9_to_matrix(row["wrist_pose9"])
                poses = root[None, ...]
                points = root[None, :3, 3]
            elif schema_id in MANO_SCHEMAS:
                root = np.eye(4, dtype=np.float64)
                if schema_id == MANO_WILOR_SCHEMA:
                    root[:3, :3] = row["global_orient_ref"]
                    root[:3, 3] = row["wrist_ref"]
                else:
                    root[:3, :3] = axis_angle_to_matrix(row["global_orient_ref"])
                    root[:3, 3] = row["transl_ref"]
                poses = root[None, ...]
                points = root[None, :3, 3]
            else:
                raise ValueError(f"not a registered Hand schema: {schema_id}")
        result.append(
            HandGeometrySample(
                timestamp_ns=int(row["timestamp_ns"]),
                status=status,
                points_ref=points,
                poses_ref=poses,
                root_pose_ref=root,
            )
        )
    return tuple(sorted(result, key=lambda sample: sample.timestamp_ns))


def transform_reference_to_camera(points_ref: np.ndarray, pose_r_from_c: np.ndarray) -> np.ndarray:
    points = np.asarray(points_ref, dtype=np.float64)
    rotation = pose_r_from_c[:3, :3]
    translation = pose_r_from_c[:3, 3]
    return (points - translation) @ rotation


def contiguous_runs(mask: np.ndarray, *, value: bool = True) -> Iterable[tuple[int, int]]:
    array = np.asarray(mask, dtype=bool)
    start: int | None = None
    for index, item in enumerate(array):
        matches = bool(item) is value
        if matches and start is None:
            start = index
        elif not matches and start is not None:
            yield start, index - 1
            start = None
    if start is not None:
        yield start, len(array) - 1
