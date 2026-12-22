"""Self-contained camera projection, rectification, and WMData metadata reader.

Implements registered WMData camera calibration models (including Double Sphere,
Usenko et al. 2018) and virtual pinhole rectification without external private
submodules.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_RGB = "rgb/frames@v1"
SCHEMA_PINHOLE = "camera_calibration/pinhole@v1"
SCHEMA_PINHOLE_V2 = "camera_calibration/pinhole@v2"
SCHEMA_RADTAN = "camera_calibration/opencv_radtan5@v1"
SCHEMA_FISHEYE4 = "camera_calibration/opencv_fisheye4@v1"
SCHEMA_FISHEYE624 = "camera_calibration/fisheye624@v1"
SCHEMA_DOUBLE_SPHERE = "camera_calibration/double_sphere@v1"
SUPPORTED_CALIBRATION_SCHEMAS = (
    SCHEMA_PINHOLE,
    SCHEMA_PINHOLE_V2,
    SCHEMA_RADTAN,
    SCHEMA_FISHEYE4,
    SCHEMA_FISHEYE624,
    SCHEMA_DOUBLE_SPHERE,
)


class CameraGeometry(Protocol):
    """Structural contract required by image-geometry processing."""

    camera_id: str
    resolution: tuple[int, int]
    model: str
    distortion_model: str
    intrinsics: np.ndarray
    distortion_coeffs: np.ndarray


@dataclass(frozen=True)
class CameraCalibration:
    """Immutable intrinsic calibration for one physical camera."""

    camera_id: str
    resolution: tuple[int, int]
    model: str
    distortion_model: str
    intrinsics: np.ndarray
    distortion_coeffs: np.ndarray

    def __post_init__(self) -> None:
        camera_id = str(self.camera_id).strip()
        if not camera_id:
            raise ValueError("camera_id must be non-empty")

        resolution = tuple(int(value) for value in self.resolution)
        if len(resolution) != 2 or any(value <= 0 for value in resolution):
            raise ValueError(
                f"resolution must contain positive width and height, got {self.resolution}"
            )

        intrinsics = np.asarray(self.intrinsics, dtype=np.float64).reshape(-1).copy()
        if intrinsics.shape != (4,) or not np.isfinite(intrinsics).all():
            raise ValueError("intrinsics must contain finite [fx, fy, cx, cy]")
        if np.any(intrinsics[:2] <= 0.0):
            raise ValueError("camera focal lengths must be positive")

        distortion = np.asarray(self.distortion_coeffs, dtype=np.float64).reshape(-1).copy()
        if not np.isfinite(distortion).all():
            raise ValueError("distortion coefficients must be finite")

        intrinsics.setflags(write=False)
        distortion.setflags(write=False)
        object.__setattr__(self, "camera_id", camera_id)
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "model", str(self.model))
        object.__setattr__(self, "distortion_model", str(self.distortion_model))
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "distortion_coeffs", distortion)


class CameraModelId(str, Enum):
    """Canonical projection identifiers registered in WMData."""

    PINHOLE = "pinhole"
    OPENCV_RADTAN5 = "opencv_radtan5"
    OPENCV_FISHEYE4 = "opencv_fisheye4"
    FISHEYE624 = "fisheye624"
    DOUBLE_SPHERE = "double_sphere"
    OPENCV_RATIONAL_THIN_PRISM12 = "opencv_rational_thin_prism12"


_MODEL_ALIASES: Mapping[str, CameraModelId] = {
    "none": CameraModelId.PINHOLE,
    "pinhole": CameraModelId.PINHOLE,
    "radtan": CameraModelId.OPENCV_RADTAN5,
    "plumb_bob": CameraModelId.OPENCV_RADTAN5,
    "opencv_radtan5": CameraModelId.OPENCV_RADTAN5,
    "equidistant": CameraModelId.OPENCV_FISHEYE4,
    "opencv_fisheye4": CameraModelId.OPENCV_FISHEYE4,
    "fisheye624": CameraModelId.FISHEYE624,
    "double_sphere": CameraModelId.DOUBLE_SPHERE,
    "double-sphere": CameraModelId.DOUBLE_SPHERE,
    "opencv_double_sphere": CameraModelId.DOUBLE_SPHERE,
    "opencv_ds": CameraModelId.DOUBLE_SPHERE,
    "ds": CameraModelId.DOUBLE_SPHERE,
    "opencv_rational_thin_prism12": CameraModelId.OPENCV_RATIONAL_THIN_PRISM12,
}


@dataclass(frozen=True)
class CameraProjector:
    """Validated projection from physical-camera rays to source pixels."""

    model_id: CameraModelId
    camera_matrix: np.ndarray
    coefficients: np.ndarray

    def __post_init__(self) -> None:
        matrix = np.asarray(self.camera_matrix, dtype=np.float64).reshape(3, 3).copy()
        coefficients = np.asarray(self.coefficients, dtype=np.float64).reshape(-1).copy()
        if not np.isfinite(matrix).all() or not np.isfinite(coefficients).all():
            raise ValueError("camera projection parameters must be finite")
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            raise ValueError("camera focal lengths must be positive")
        expected = {
            CameraModelId.PINHOLE: 0,
            CameraModelId.OPENCV_RADTAN5: 5,
            CameraModelId.OPENCV_FISHEYE4: 5,
            CameraModelId.FISHEYE624: 12,
            CameraModelId.DOUBLE_SPHERE: 2,
            CameraModelId.OPENCV_RATIONAL_THIN_PRISM12: 12,
        }[self.model_id]
        if coefficients.size != expected:
            raise ValueError(
                f"{self.model_id.value} requires {expected} coefficients, got {coefficients.size}"
            )
        if self.model_id is CameraModelId.DOUBLE_SPHERE and not 0.0 <= coefficients[1] <= 1.0:
            raise ValueError("double_sphere alpha must satisfy 0 <= alpha <= 1")
        matrix.setflags(write=False)
        coefficients.setflags(write=False)
        object.__setattr__(self, "camera_matrix", matrix)
        object.__setattr__(self, "coefficients", coefficients)

    @property
    def is_native_pinhole(self) -> bool:
        return self.model_id in {
            CameraModelId.PINHOLE,
            CameraModelId.OPENCV_RADTAN5,
            CameraModelId.OPENCV_RATIONAL_THIN_PRISM12,
        } and bool(np.all(self.coefficients == 0.0))

    def project(self, rays_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model_id is CameraModelId.PINHOLE:
            return _project_pinhole(rays_camera, self.camera_matrix)
        if self.model_id is CameraModelId.OPENCV_RADTAN5:
            return _project_radtan5(rays_camera, self.camera_matrix, self.coefficients)
        if self.model_id is CameraModelId.OPENCV_FISHEYE4:
            return _project_fisheye4(rays_camera, self.camera_matrix, self.coefficients)
        if self.model_id is CameraModelId.FISHEYE624:
            return _project_fisheye624(rays_camera, self.camera_matrix, self.coefficients)
        if self.model_id is CameraModelId.DOUBLE_SPHERE:
            return _project_double_sphere(rays_camera, self.camera_matrix, self.coefficients)
        if self.model_id is CameraModelId.OPENCV_RATIONAL_THIN_PRISM12:
            return _project_rational_thin_prism12(
                rays_camera, self.camera_matrix, self.coefficients
            )
        raise AssertionError(f"unhandled camera model: {self.model_id}")


def camera_projector(geometry: CameraGeometry) -> CameraProjector:
    base_model = str(geometry.model).strip().lower()
    if base_model not in {"pinhole", "perspective"}:
        raise ValueError(f"unsupported base projection model: {geometry.model!r}")
    source_model = str(geometry.distortion_model).strip().lower()
    try:
        model_id = _MODEL_ALIASES[source_model]
    except KeyError as exc:
        raise ValueError(f"unsupported camera model: {geometry.distortion_model!r}") from exc

    fx, fy, cx, cy = np.asarray(geometry.intrinsics, dtype=np.float64).reshape(4)
    matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    source = np.asarray(geometry.distortion_coeffs, dtype=np.float64).reshape(-1)
    if model_id is CameraModelId.PINHOLE:
        if np.any(source != 0.0):
            raise ValueError("pinhole camera calibration has non-zero distortion coefficients")
        coefficients = np.empty(0, dtype=np.float64)
    elif model_id is CameraModelId.OPENCV_RADTAN5 and source_model in {"radtan", "plumb_bob"} and source.size == 4:
        coefficients = np.concatenate((source, np.zeros(1, dtype=np.float64)))
    elif model_id is CameraModelId.OPENCV_FISHEYE4 and source_model == "equidistant":
        if source.size != 4:
            raise ValueError(f"equidistant requires four coefficients, got {source.size}")
        coefficients = np.concatenate((source, np.zeros(1, dtype=np.float64)))
    else:
        coefficients = source
    return CameraProjector(model_id, matrix, coefficients)


def _pixels_from_normalized(
    x: np.ndarray, y: np.ndarray, camera_matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    return matrix[0, 0] * x + matrix[0, 2], matrix[1, 1] * y + matrix[1, 2]


def _positive_depth_normalized(rays_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rays = np.asarray(rays_camera, dtype=np.float64)
    z = rays[..., 2]
    valid = np.isfinite(rays).all(axis=-1) & (z > 1e-12)
    x = np.divide(rays[..., 0], z, out=np.full_like(z, np.nan, dtype=np.float64), where=valid)
    y = np.divide(rays[..., 1], z, out=np.full_like(z, np.nan, dtype=np.float64), where=valid)
    return x, y


def _project_pinhole(rays_camera: np.ndarray, camera_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = _positive_depth_normalized(rays_camera)
    return _pixels_from_normalized(x, y, camera_matrix)


def _project_radtan5(
    rays_camera: np.ndarray, camera_matrix: np.ndarray, coefficients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x, y = _positive_depth_normalized(rays_camera)
    k1, k2, p1, p2, k3 = np.asarray(coefficients, dtype=np.float64).reshape(5)
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    xy = x * y
    distorted_x = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    distorted_y = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
    return _pixels_from_normalized(distorted_x, distorted_y, camera_matrix)


def _project_fisheye4(
    rays_camera: np.ndarray, camera_matrix: np.ndarray, coefficients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    a, b = _positive_depth_normalized(rays_camera)
    r = np.hypot(a, b)
    theta = np.arctan(r)
    theta2 = theta * theta
    k1, k2, k3, k4, alpha = np.asarray(coefficients, dtype=np.float64).reshape(5)
    theta_distorted = theta * (
        1.0 + k1 * theta2 + k2 * theta2**2 + k3 * theta2**3 + k4 * theta2**4
    )
    valid_r = np.isfinite(r) & (r > 1e-12)
    scale = np.divide(theta_distorted, r, out=np.ones_like(r), where=valid_r)
    x_prime = a * scale
    y_prime = b * scale
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    return (
        matrix[0, 0] * (x_prime + alpha * y_prime) + matrix[0, 2],
        matrix[1, 1] * y_prime + matrix[1, 2],
    )


def _project_fisheye624(
    rays_camera: np.ndarray, camera_matrix: np.ndarray, coefficients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rays = np.asarray(rays_camera, dtype=np.float64)
    radial_coeffs = np.asarray(coefficients[:6], dtype=np.float64)
    p0, p1 = np.asarray(coefficients[6:8], dtype=np.float64)
    s0, s1, s2, s3 = np.asarray(coefficients[8:12], dtype=np.float64)
    finite = np.isfinite(rays).all(axis=-1)
    safe_rays = np.where(finite[..., None], rays, 0.0)
    norm = np.where(finite, np.linalg.norm(safe_rays, axis=-1), np.nan)
    nonzero = finite & np.isfinite(norm) & (norm > 1e-12)
    ux = np.divide(safe_rays[..., 0], norm, out=np.zeros_like(norm), where=nonzero)
    uy = np.divide(safe_rays[..., 1], norm, out=np.zeros_like(norm), where=nonzero)
    uz = np.divide(safe_rays[..., 2], norm, out=np.ones_like(norm), where=nonzero)
    radius_xy = np.hypot(ux, uy)
    optical_axis = radius_xy <= 1e-12
    valid = nonzero & ~(optical_axis & (uz <= 0.0))
    theta = np.arctan2(radius_xy, uz)
    theta2 = theta * theta
    radial = theta.copy()
    power = theta * theta2
    for coefficient in radial_coeffs:
        radial += coefficient * power
        power *= theta2
    direction_x = np.divide(ux, radius_xy, out=np.ones_like(radius_xy), where=~optical_axis)
    direction_y = np.divide(uy, radius_xy, out=np.zeros_like(radius_xy), where=~optical_axis)
    ur = np.where(optical_axis, 0.0, radial * direction_x)
    vr = np.where(optical_axis, 0.0, radial * direction_y)
    r2 = radial * radial
    r4 = r2 * r2
    uv = ur * vr
    tangential_x = p0 * (2.0 * ur * ur + r2) + 2.0 * p1 * uv
    tangential_y = p1 * (2.0 * vr * vr + r2) + 2.0 * p0 * uv
    thin_prism_x = s0 * r2 + s1 * r4
    thin_prism_y = s2 * r2 + s3 * r4
    xd = np.where(valid, ur + tangential_x + thin_prism_x, np.nan)
    yd = np.where(valid, vr + tangential_y + thin_prism_y, np.nan)
    return _pixels_from_normalized(xd, yd, camera_matrix)


def _project_double_sphere(
    rays_camera: np.ndarray, camera_matrix: np.ndarray, coefficients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project rays with the Double Sphere (DS) camera model (Usenko et al., Eq. 5)."""
    rays = np.asarray(rays_camera, dtype=np.float64)
    xi, alpha = np.asarray(coefficients, dtype=np.float64).reshape(2)
    out_shape = rays.shape[:-1]
    if not (np.isfinite(xi) and np.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        nan_out = np.full(out_shape, np.nan, dtype=np.float64)
        return nan_out, nan_out.copy()
    w1 = alpha / (1.0 - alpha) if alpha <= 0.5 else (1.0 - alpha) / alpha
    domain_sq = 2.0 * w1 * xi + xi * xi + 1.0
    if not np.isfinite(domain_sq) or domain_sq <= 0.0:
        nan_out = np.full(out_shape, np.nan, dtype=np.float64)
        return nan_out, nan_out.copy()
    w2 = (w1 + xi) / np.sqrt(domain_sq)
    finite = np.isfinite(rays).all(axis=-1)
    safe_rays = np.where(finite[..., None], rays, 0.0)
    with np.errstate(invalid="ignore", over="ignore"):
        norm = np.where(finite, np.linalg.norm(safe_rays, axis=-1), np.nan)
        zeta = xi * norm + safe_rays[..., 2]
        d2 = np.sqrt(safe_rays[..., 0] ** 2 + safe_rays[..., 1] ** 2 + zeta**2)
        denominator = alpha * d2 + (1.0 - alpha) * zeta
        valid = (
            finite
            & np.isfinite(norm)
            & (norm > 1e-12)
            & ((norm + xi * safe_rays[..., 2]) > 1e-12)
            & np.isfinite(denominator)
            & (denominator > 1e-12)
            & (safe_rays[..., 2] > -w2 * norm)
        )
    normalized_x = np.divide(safe_rays[..., 0], denominator, out=np.full(out_shape, np.nan, dtype=np.float64), where=valid)
    normalized_y = np.divide(safe_rays[..., 1], denominator, out=np.full(out_shape, np.nan, dtype=np.float64), where=valid)
    return _pixels_from_normalized(normalized_x, normalized_y, camera_matrix)


def _project_rational_thin_prism12(
    rays_camera: np.ndarray, camera_matrix: np.ndarray, coefficients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x, y = _positive_depth_normalized(rays_camera)
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = np.asarray(coefficients, dtype=np.float64).reshape(12)
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    numerator = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=np.abs(denominator) > 1e-12)
    xy = x * y
    distorted_x = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x) + s1 * r2 + s2 * r4
    distorted_y = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy + s3 * r2 + s4 * r4
    return _pixels_from_normalized(distorted_x, distorted_y, camera_matrix)


@dataclass(frozen=True, init=False)
class RectificationMap:
    camera_id: str
    source_resolution: tuple[int, int]
    distortion_model: str
    camera_matrix: np.ndarray
    distortion_coeffs: np.ndarray
    new_camera_matrix: np.ndarray
    _map1: np.ndarray | None
    _map2: np.ndarray | None
    projector: CameraProjector
    is_identity: bool

    def __init__(
        self,
        camera_id,
        source_resolution,
        distortion_model,
        camera_matrix,
        distortion_coeffs,
        new_camera_matrix,
        map1,
        map2,
        projector,
        *,
        is_identity: bool = False,
    ) -> None:
        for name, value in (
            ("camera_id", camera_id),
            ("source_resolution", source_resolution),
            ("distortion_model", distortion_model),
            ("camera_matrix", camera_matrix),
            ("distortion_coeffs", distortion_coeffs),
            ("new_camera_matrix", new_camera_matrix),
            ("_map1", map1),
            ("_map2", map2),
            ("projector", projector),
            ("is_identity", bool(is_identity)),
        ):
            object.__setattr__(self, name, value)

    def _ensure_maps(self) -> None:
        if self._map1 is not None:
            return
        if not self.is_identity:
            raise RuntimeError("non-identity rectification map is missing")
        import cv2

        map1, map2 = cv2.initUndistortRectifyMap(
            self.camera_matrix,
            np.zeros(5, dtype=np.float64),
            np.eye(3),
            self.new_camera_matrix,
            self.source_resolution,
            cv2.CV_16SC2,
        )
        object.__setattr__(self, "_map1", map1)
        object.__setattr__(self, "_map2", map2)

    @property
    def map1(self) -> np.ndarray:
        self._ensure_maps()
        return self._map1  # type: ignore[return-value]

    @property
    def map2(self) -> np.ndarray:
        self._ensure_maps()
        return self._map2  # type: ignore[return-value]

    def validate_source_image(self, image_bgr: np.ndarray) -> None:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"camera {self.camera_id!r} expects a BGR image with shape HxWx3, got {image_bgr.shape}"
            )
        actual_resolution = (int(image_bgr.shape[1]), int(image_bgr.shape[0]))
        if actual_resolution != self.source_resolution:
            raise ValueError(
                f"camera {self.camera_id!r} image resolution {actual_resolution} does not "
                f"match calibration resolution {self.source_resolution}"
            )

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        import cv2

        self.validate_source_image(image_bgr)
        if self.is_identity:
            return image_bgr
        return cv2.remap(
            image_bgr,
            self.map1,
            self.map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )


def _manual_camera_matrix(size: tuple[int, int], focal: float) -> np.ndarray:
    width, height = size
    return np.array(
        [
            [float(focal), 0.0, (width - 1.0) / 2.0],
            [0.0, float(focal), (height - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _pinhole_ray_grid(camera_matrix: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
    )
    rays = np.stack(
        [
            (grid_x - matrix[0, 2]) / matrix[0, 0],
            (grid_y - matrix[1, 2]) / matrix[1, 1],
            np.ones_like(grid_x),
        ],
        axis=-1,
    )
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def _is_reasonable_new_matrix(matrix: np.ndarray, size: tuple[int, int]) -> bool:
    width, height = size
    fx, fy, cx, cy = float(matrix[0, 0]), float(matrix[1, 1]), float(matrix[0, 2]), float(matrix[1, 2])
    min_focal = 0.05 * min(width, height)
    max_focal = 3.0 * max(width, height)
    return bool(
        np.all(np.isfinite(matrix))
        and min_focal <= fx <= max_focal
        and min_focal <= fy <= max_focal
        and 0.0 <= cx < width
        and 0.0 <= cy < height
    )


class CameraRectifier:
    """Rectify calibrated source images into global virtual pinhole views."""

    def __init__(
        self,
        camera_specs: Mapping[str, CameraGeometry],
        *,
        focal: float | None = 480.0,
        balance: float = 0.0,
        fov_scale: float = 1.0,
    ) -> None:
        self.maps = {
            camera_id: self._build_map(spec, focal=focal, balance=balance, fov_scale=fov_scale)
            for camera_id, spec in camera_specs.items()
        }

    def rectify(self, camera_id: str, image_bgr: np.ndarray) -> np.ndarray:
        return self.maps[camera_id].apply(image_bgr)

    @staticmethod
    def _build_map(
        spec: CameraGeometry,
        *,
        focal: float | None,
        balance: float,
        fov_scale: float,
    ) -> RectificationMap:
        import cv2

        width, height = spec.resolution
        dim = (int(width), int(height))
        projector = camera_projector(spec)
        if projector.is_native_pinhole:
            return RectificationMap(
                camera_id=spec.camera_id,
                source_resolution=dim,
                distortion_model=projector.model_id.value,
                camera_matrix=projector.camera_matrix,
                distortion_coeffs=projector.coefficients,
                new_camera_matrix=projector.camera_matrix.copy(),
                map1=None,
                map2=None,
                projector=projector,
                is_identity=True,
            )
        if focal is not None:
            new_matrix = _manual_camera_matrix(dim, focal)
        elif projector.model_id is CameraModelId.OPENCV_FISHEYE4:
            estimated = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                projector.camera_matrix,
                projector.coefficients[:4].reshape(4, 1),
                dim,
                np.eye(3),
                balance=float(balance),
                new_size=dim,
                fov_scale=float(fov_scale),
            )
            new_matrix = estimated if _is_reasonable_new_matrix(estimated, dim) else projector.camera_matrix.copy()
        elif projector.model_id in {CameraModelId.FISHEYE624, CameraModelId.DOUBLE_SPHERE}:
            new_matrix = projector.camera_matrix.copy()
        else:
            new_matrix = cv2.getOptimalNewCameraMatrix(
                projector.camera_matrix, projector.coefficients, dim, alpha=1.0, newImgSize=dim
            )[0]

        if (
            projector.model_id is CameraModelId.OPENCV_FISHEYE4
            and abs(float(projector.coefficients[4])) <= 1e-15
        ):
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                projector.camera_matrix,
                projector.coefficients[:4].reshape(4, 1),
                np.eye(3),
                new_matrix,
                dim,
                cv2.CV_16SC2,
            )
        elif projector.model_id in {
            CameraModelId.OPENCV_RADTAN5,
            CameraModelId.OPENCV_RATIONAL_THIN_PRISM12,
        }:
            map1, map2 = cv2.initUndistortRectifyMap(
                projector.camera_matrix,
                projector.coefficients,
                np.eye(3),
                new_matrix,
                dim,
                cv2.CV_16SC2,
            )
        else:
            target_rays = _pinhole_ray_grid(new_matrix, dim)
            map1, map2 = projector.project(target_rays)
            invalid = ~np.isfinite(map1) | ~np.isfinite(map2)
            map1 = np.asarray(map1, dtype=np.float32)
            map2 = np.asarray(map2, dtype=np.float32)
            map1[invalid] = -1.0
            map2[invalid] = -1.0
        return RectificationMap(
            camera_id=spec.camera_id,
            source_resolution=dim,
            distortion_model=projector.model_id.value,
            camera_matrix=projector.camera_matrix,
            distortion_coeffs=projector.coefficients,
            new_camera_matrix=new_matrix,
            map1=map1,
            map2=map2,
            projector=projector,
        )


class WMDataDataset:
    """Lightweight reader for WMData package metadata tables."""

    _METADATA_TABLES = ("trajectories", "streams", "provenance", "files", "extents")

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.manifest = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
        self.tables: dict[str, pa.Table] = {
            name: pq.read_table(self.root / "meta" / f"{name}.parquet")
            for name in self._METADATA_TABLES
        }
        self.streams = self.tables["streams"].to_pylist()
        self.extents = self.tables["extents"].to_pylist()
        self.files = {row["file_id"]: row for row in self.tables["files"].to_pylist()}
        self.provenance = {
            row["provenance_id"]: row for row in self.tables["provenance"].to_pylist()
        }

    def stream_extents(self, stream: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        rows = sorted(
            (
                (extent, self.files[extent["file_id"]])
                for extent in self.extents
                if extent["stream_id"] == stream["stream_id"]
            ),
            key=lambda item: int(item[0]["logical_sample_start"]),
        )
        if not rows and int(stream.get("sample_count", -1)) != 0:
            raise RuntimeError(f"stream {stream['stream_id']} has no extent")
        return rows


def camera_calibration(
    dataset_name: str,
    trajectory_index: int,
    calibration: dict[str, Any],
    schema_id: str,
    *,
    camera_id: str | None = None,
) -> CameraCalibration:
    """Convert a supported WMData calibration row into a CameraCalibration."""
    if schema_id not in SUPPORTED_CALIBRATION_SCHEMAS:
        raise RuntimeError(f"unsupported WMData calibration schema: {schema_id}")
    if calibration.get("status") != "valid":
        raise RuntimeError(f"invalid calibration for {dataset_name}/{trajectory_index}")
    intrinsics = np.asarray(
        [calibration["fx"], calibration["fy"], calibration["cx"], calibration["cy"]],
        dtype=np.float64,
    )
    if schema_id == SCHEMA_RADTAN:
        distortion_model = "opencv_radtan5"
        distortion = np.asarray(
            [calibration["k1"], calibration["k2"], calibration["p1"], calibration["p2"], calibration["k3"]],
            dtype=np.float64,
        )
    elif schema_id == SCHEMA_FISHEYE4:
        distortion_model = "opencv_fisheye4"
        distortion = np.asarray(
            [calibration["k1"], calibration["k2"], calibration["k3"], calibration["k4"], calibration["alpha"]],
            dtype=np.float64,
        )
    elif schema_id == SCHEMA_FISHEYE624:
        distortion_model = "fisheye624"
        distortion = np.asarray(
            [
                calibration["k0"], calibration["k1"], calibration["k2"],
                calibration["k3"], calibration["k4"], calibration["k5"],
                calibration["p0"], calibration["p1"],
                calibration["s0"], calibration["s1"], calibration["s2"], calibration["s3"],
            ],
            dtype=np.float64,
        )
    elif schema_id == SCHEMA_DOUBLE_SPHERE:
        distortion_model = "double_sphere"
        distortion = np.asarray([calibration["xi"], calibration["alpha"]], dtype=np.float64)
    else:
        distortion_model = "pinhole"
        distortion = np.empty(0, dtype=np.float64)

    resolution = (int(calibration["image_width"]), int(calibration["image_height"]))
    return CameraCalibration(
        camera_id=str(camera_id or f"camera-{trajectory_index}"),
        resolution=resolution,
        model="pinhole",
        distortion_model=distortion_model,
        intrinsics=intrinsics,
        distortion_coeffs=distortion,
    )
