from __future__ import annotations

import numpy as np
import pytest
from wmdata_hand_review.geometry import (
    Calibration,
    PoseIndex,
    parse_calibrations,
    pose9_to_matrix,
    project_camera_points,
    resolve_pose,
    transform_reference_to_camera,
)


def _pose_row(
    timestamp_ns: int,
    *,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    angle_degrees: float = 0.0,
    status: str = "valid",
) -> dict[str, object]:
    angle = np.deg2rad(angle_degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return {
        "timestamp_ns": timestamp_ns,
        "status": status,
        "pose9": [*translation, cosine, sine, 0.0, -sine, cosine, 0.0],
    }


@pytest.mark.parametrize("schema_id", ["camera_calibration/pinhole@v1", "camera_calibration/pinhole@v2"])
def test_pinhole_projection_and_reference_transform(schema_id: str) -> None:
    pose = pose9_to_matrix([1, 2, 3, 1, 0, 0, 0, 1, 0])
    points_ref = np.asarray([[1, 2, 4], [2, 2, 5]], dtype=np.float64)
    camera = transform_reference_to_camera(points_ref, pose)
    np.testing.assert_allclose(camera, [[0, 0, 1], [1, 0, 2]])
    calibration = parse_calibrations(schema_id, [{
        "timestamp_ns": 0, "status": "valid", "image_width": 200, "image_height": 100,
        "fx": 100, "fy": 100, "cx": 100, "cy": 50,
    }])[0]
    pixels, depth = project_camera_points(camera, calibration)
    np.testing.assert_allclose(pixels, [[100, 50], [150, 50]])
    np.testing.assert_allclose(depth, [1, 2])


def test_resolve_pose_returns_exact_valid_sample() -> None:
    index = PoseIndex.from_rows([
        _pose_row(20, translation=(2.0, 3.0, 4.0)),
        _pose_row(10, translation=(1.0, 2.0, 3.0)),
    ])

    pose = resolve_pose(index, 10, max_delta_ns=0)

    assert pose is not None
    np.testing.assert_allclose(pose[:3, 3], [1.0, 2.0, 3.0])


def test_resolve_pose_interpolates_translation_and_rotation() -> None:
    index = PoseIndex.from_rows([
        _pose_row(0, translation=(0.0, 2.0, 4.0), angle_degrees=0.0),
        _pose_row(100, translation=(10.0, 4.0, 8.0), angle_degrees=90.0),
    ])

    pose = resolve_pose(index, 50, max_delta_ns=50)

    assert pose is not None
    np.testing.assert_allclose(pose[:3, 3], [5.0, 3.0, 6.0])
    expected = np.asarray([
        [np.sqrt(0.5), -np.sqrt(0.5), 0.0],
        [np.sqrt(0.5), np.sqrt(0.5), 0.0],
        [0.0, 0.0, 1.0],
    ])
    np.testing.assert_allclose(pose[:3, :3], expected, atol=1e-12)


def test_resolve_pose_slerps_along_shortest_rotation_arc() -> None:
    index = PoseIndex.from_rows([
        _pose_row(0, angle_degrees=170.0),
        _pose_row(100, angle_degrees=-170.0),
    ])

    pose = resolve_pose(index, 50, max_delta_ns=50)

    assert pose is not None
    np.testing.assert_allclose(pose[:3, :3], np.diag([-1.0, -1.0, 1.0]), atol=1e-12)


def test_resolve_pose_fallback_uses_only_the_nearest_sample_around_invalid_data() -> None:
    index = PoseIndex.from_rows([
        _pose_row(0),
        _pose_row(100, status="fail"),
        _pose_row(200, translation=(2.0, 0.0, 0.0)),
    ])

    before_invalid = resolve_pose(index, 25, max_delta_ns=100)
    after_invalid = resolve_pose(index, 175, max_delta_ns=100)

    assert before_invalid is not None
    assert after_invalid is not None
    np.testing.assert_allclose(before_invalid[:3, 3], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(after_invalid[:3, 3], [2.0, 0.0, 0.0])
    assert resolve_pose(index, 75, max_delta_ns=100) is None
    assert resolve_pose(index, 100, max_delta_ns=100) is None
    assert resolve_pose(index, 125, max_delta_ns=100) is None


def test_resolve_pose_falls_back_near_large_gap_endpoint_but_rejects_far_target() -> None:
    index = PoseIndex.from_rows([
        _pose_row(0),
        _pose_row(300, translation=(3.0, 0.0, 0.0)),
    ])

    near_left = resolve_pose(index, 50, max_delta_ns=100)

    assert near_left is not None
    np.testing.assert_allclose(near_left[:3, 3], [0.0, 0.0, 0.0])
    assert resolve_pose(index, 150, max_delta_ns=100) is None


def test_resolve_pose_uses_bounded_nearest_sample_at_stream_boundary() -> None:
    index = PoseIndex.from_rows([
        _pose_row(100, translation=(1.0, 0.0, 0.0)),
        _pose_row(200, translation=(2.0, 0.0, 0.0)),
    ])

    before = resolve_pose(index, 50, max_delta_ns=50)
    after = resolve_pose(index, 250, max_delta_ns=50)

    assert before is not None
    assert after is not None
    np.testing.assert_allclose(before[:3, 3], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(after[:3, 3], [2.0, 0.0, 0.0])
    assert resolve_pose(index, 49, max_delta_ns=50) is None
    assert resolve_pose(index, 251, max_delta_ns=50) is None


def test_double_sphere_projection_respects_wide_angle_domain():
    calibration = Calibration(
        timestamp_ns=0, status="valid", width=400, height=200,
        schema_id="camera_calibration/double_sphere@v1", model="double_sphere",
        parameters={"fx": 100, "fy": 100, "cx": 200, "cy": 100, "xi": 0.5, "alpha": 0.5},
    )
    points = np.array([[0, 0, 1], [1, 0, 0], [1, 0, -0.2], [0, 0, -1], [0, 0, 0]])
    pixels, depth = project_camera_points(points, calibration)
    np.testing.assert_allclose(pixels[0], [200, 100])
    np.testing.assert_allclose(pixels[1], [200 + 100 / (0.5 * np.sqrt(1.25) + 0.25), 100])
    assert np.isfinite(pixels[2]).all()
    assert np.isnan(pixels[3:]).all()
    np.testing.assert_array_equal(depth, points[:, 2])
