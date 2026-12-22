from __future__ import annotations

import json

import numpy as np
import pytest

from wmdata_qc_review.common import (
    CALIBRATION_MODELS,
    HAND_CONTENT_TYPES,
    PackageReader,
    CalibrationSample,
    axis_angle_to_matrix,
    calibration_samples,
    hand_geometry_samples,
    project_camera_points,
    unproject_pixels,
)
from wmdata_qc_review.scan_wmdata import DEFAULT_POLICY
from wmdata_standard.contracts import registered_schemas


def _parameters(schema_id: str) -> dict[str, float]:
    values = {name: 0.0 for name in CALIBRATION_MODELS[schema_id][1]}
    values.update({"fx": 100.0, "fy": 120.0, "cx": 50.0, "cy": 40.0})
    if schema_id == "camera_calibration/double_sphere@v1":
        values.update(xi=-0.144, alpha=0.641)
    return values


@pytest.mark.parametrize("schema_id", sorted(CALIBRATION_MODELS))
def test_every_registered_calibration_projects_optical_axis_to_principal_point(schema_id: str) -> None:
    model = CALIBRATION_MODELS[schema_id][0]
    sample = CalibrationSample(0, "valid", 100, 80, schema_id, model, _parameters(schema_id))
    pixels, depth = project_camera_points(np.asarray([[0.0, 0.0, 1.0]]), sample)
    np.testing.assert_allclose(pixels, [[50.0, 40.0]], atol=1e-12)
    np.testing.assert_allclose(depth, [1.0])


def test_fisheye4_alpha_is_part_of_projection() -> None:
    schema_id = "camera_calibration/opencv_fisheye4@v1"
    base = _parameters(schema_id)
    zero = CalibrationSample(0, "valid", 100, 80, schema_id, "opencv_fisheye4", base)
    skewed = CalibrationSample(0, "valid", 100, 80, schema_id, "opencv_fisheye4", {**base, "alpha": 0.2})
    point = np.asarray([[0.0, 0.5, 1.0]])
    zero_pixel, _ = project_camera_points(point, zero)
    skewed_pixel, _ = project_camera_points(point, skewed)
    assert skewed_pixel[0, 0] > zero_pixel[0, 0]
    assert skewed_pixel[0, 1] == pytest.approx(zero_pixel[0, 1])


@pytest.mark.parametrize("schema_id", sorted(CALIBRATION_MODELS))
def test_every_registered_calibration_round_trips_frustum_pixels(schema_id: str) -> None:
    model = CALIBRATION_MODELS[schema_id][0]
    sample = CalibrationSample(0, "valid", 100, 80, schema_id, model, _parameters(schema_id))
    pixels = np.asarray([[0.0, 0.0], [99.0, 0.0], [99.0, 79.0], [0.0, 79.0], [50.0, 40.0]])
    rays, valid = unproject_pixels(pixels, sample)
    assert np.all(valid)
    reproduced, _ = project_camera_points(rays, sample)
    np.testing.assert_allclose(reproduced, pixels, atol=1e-4)


def test_qc_coverage_matches_every_registered_calibration_and_hand_schema() -> None:
    schemas = registered_schemas()["schemas"]
    calibrations = {key for key, value in schemas.items() if value["modality"] == "camera_calibration"}
    hands = {key for key, value in schemas.items() if value["modality"] == "hand"}
    assert set(CALIBRATION_MODELS) == calibrations
    assert set(HAND_CONTENT_TYPES) == hands


def _ds_sample(**parameters: float) -> CalibrationSample:
    schema_id = "camera_calibration/double_sphere@v1"
    return calibration_samples(schema_id, [{
        "timestamp_ns": 0, "status": "valid", "image_width": 100, "image_height": 80,
        **_parameters(schema_id), **parameters,
    }])[0]


@pytest.mark.parametrize("alpha,denominator", [(0.0, 12.0), (0.5, 12.5), (1.0, 13.0)])
def test_double_sphere_special_cases(alpha: float, denominator: float) -> None:
    # With xi=0, these are pinhole, stereographic and orthographic projections.
    sample = _ds_sample(xi=0.0, alpha=alpha)
    points = np.asarray([[3.0, 4.0, 12.0]])
    pixels, _ = project_camera_points(points, sample)
    np.testing.assert_allclose(pixels, [[50 + 300 / denominator, 40 + 480 / denominator]])
    rays, valid = unproject_pixels(pixels, sample)
    assert valid.tolist() == [True]
    np.testing.assert_allclose(rays, points / 13, atol=1e-12)


def test_double_sphere_keeps_visible_rear_rays_and_rejects_folded_rays() -> None:
    sample = _ds_sample()
    points = np.asarray([
        [0, 0, 1], [1, 0, -0.1], [0, 1, -0.1],
        [0, 0, -1], [1, 0, -0.9], [0, 0, 0], [np.nan, 0, 1], [np.inf, 0, 1],
    ], dtype=np.float64)
    pixels, depth = project_camera_points(points, sample)
    assert np.isfinite(pixels).all(axis=1).tolist() == [True] * 3 + [False] * 5
    assert depth[1] < 0
    rays, valid = unproject_pixels(pixels[:3], sample)
    assert valid.all()
    np.testing.assert_allclose(rays, points[:3] / np.linalg.norm(points[:3], axis=1)[:, None], atol=1e-12)


def test_double_sphere_rejects_first_sphere_folded_rays_when_xi_exceeds_one() -> None:
    # For xi = 2.0, alpha = 0.5: w1 = 1, w2 = 1 (-w2*norm = -1.0), so z > -w2*norm and denominator > 0
    # still hold on back-hemisphere rays like [0.2, 0.0, -sqrt(0.96)], which fold onto front pixels
    # unless the first-sphere injectivity bound (norm + xi * z > 0) is enforced.
    sample = _ds_sample(xi=2.0, alpha=0.5)
    front_z = float(np.sqrt(1.0 - 0.04))
    points = np.asarray(
        [
            [0.2, 0.0, front_z],
            [0.2, 0.0, -front_z],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    pixels, _ = project_camera_points(points, sample)
    assert np.isfinite(pixels[0]).all()
    assert np.isnan(pixels[1]).all()
    assert np.isnan(pixels[2]).all()
    rays, valid = unproject_pixels(pixels[:1], sample)
    assert valid.tolist() == [True]
    np.testing.assert_allclose(rays[0], points[0], atol=1e-12)


@pytest.mark.parametrize("xi,alpha,radius", [(-0.144, 0.641, 2.0), (1.5, 0.4, 1.0)])
def test_double_sphere_rejects_pixels_outside_either_inverse_sphere(xi, alpha, radius) -> None:
    sample = _ds_sample(xi=xi, alpha=alpha)
    rays, valid = unproject_pixels(np.asarray([[50 + 100 * radius, 40], [np.nan, 40], [np.inf, 40]]), sample)
    assert not valid.any()
    assert np.isnan(rays).all()


@pytest.mark.parametrize("parameters", [{"fx": 0.0}, {"alpha": 1.1}, {"xi": np.nan}])
def test_double_sphere_invalid_parameters_do_not_produce_geometry(parameters) -> None:
    sample = _ds_sample(**parameters)
    pixels, _ = project_camera_points(np.asarray([[0, 0, 1]]), sample)
    rays, valid = unproject_pixels(np.asarray([[50, 40]]), sample)
    assert np.isnan(pixels).all() and np.isnan(rays).all()
    assert not valid.any()


def test_all_hand_representations_expose_direct_geometry() -> None:
    pose9 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    fixtures = {
        "hand/landmarks21@v1": {"positions_ref": np.zeros((21, 3)).tolist()},
        "hand/joint_poses25@v1": {"joint_pose_ref": [pose9] * 25},
        "hand/wrist_pose@v1": {"wrist_pose9": pose9},
        "hand/mano@v1": {"transl_ref": [1.0, 2.0, 3.0], "global_orient_ref": [0.0, 0.0, 0.0]},
        "hand/mano_flat_mean@v1": {"transl_ref": [1.0, 2.0, 3.0], "global_orient_ref": [0.0, 0.0, 0.0]},
        "hand/mano_wilor@v1": {"wrist_ref": [1.0, 2.0, 3.0],
                               "global_orient_ref": [[0, -1, 0], [1, 0, 0], [0, 0, 1]]},
    }
    for schema_id, payload in fixtures.items():
        sample = hand_geometry_samples(schema_id, [{"timestamp_ns": 0, "status": "valid", **payload}])[0]
        assert sample.points_ref is not None
        assert np.isfinite(sample.points_ref).all()
        if schema_id == "hand/mano_wilor@v1":
            np.testing.assert_array_equal(sample.points_ref[0], payload["wrist_ref"])
            np.testing.assert_array_equal(sample.root_pose_ref[:3, :3], payload["global_orient_ref"])
    np.testing.assert_allclose(axis_angle_to_matrix([0.0, 0.0, 0.0]), np.eye(3))


def test_default_policy_declares_policy_not_core_contract() -> None:
    policy = json.loads(DEFAULT_POLICY.read_text())
    assert policy["policy_schema"] == "wmdata_qc_policy_v1"
    assert policy["hand"]["require_wrist_landmarks_exact_sync"] is True


def test_rgb_metadata_comes_from_video_extent_mapping() -> None:
    reader = PackageReader.__new__(PackageReader)
    reader.extents = [
        {
            "stream_id": "rgb-0",
            "logical_sample_start": 2,
            "logical_sample_count": 2,
            "file_id": 1,
            "video_frame_pts": [8, 9],
            "video_timestamp_ns": [20, 30],
        }
    ]
    reader.files_by_id = {
        "1": {"storage_type": "video", "content_type": "rgb_video"}
    }
    assert reader.rgb_metadata("rgb-0") == [
        {"frame_index": 2, "timestamp_ns": 20, "video_pts": 8},
        {"frame_index": 3, "timestamp_ns": 30, "video_pts": 9},
    ]
