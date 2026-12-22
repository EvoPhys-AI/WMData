from __future__ import annotations

import json

import numpy as np
import pytest

from wmdata_qc_review.common import (
    LANDMARK_SCHEMA,
    WRIST_SCHEMA,
    CalibrationSample,
    HandGeometrySample,
)
from wmdata_qc_review.scan_wmdata import DEFAULT_POLICY, projection_checks


def _policy() -> dict:
    return json.loads(DEFAULT_POLICY.read_text())


def _profiles(landmark_depths: np.ndarray, wrist_depth: float) -> tuple[list, list, list, list]:
    rgb = [{
        "summary": {
            "stream_id": "rgb",
            "camera_frame_id": "camera",
            "pixel_domain_id": "pixels",
        },
        "rows": [{"timestamp_ns": 0}],
    }]
    pose = [{
        "summary": {"stream_id": "pose", "camera_frame_id": "camera"},
        "rows": [{"timestamp_ns": 0}],
        "transforms": (np.eye(4),),
    }]
    calibration_sample = CalibrationSample(
        0,
        "valid",
        100,
        80,
        "camera_calibration/pinhole@v1",
        "pinhole",
        {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 40.0},
    )
    calibration = [{
        "summary": {
            "stream_id": "calibration",
            "schema_id": calibration_sample.schema_id,
            "camera_frame_id": "camera",
            "pixel_domain_id": "pixels",
        },
        "samples": (calibration_sample,),
    }]
    landmark_points = np.zeros((21, 3), dtype=np.float64)
    landmark_points[:, 2] = landmark_depths
    wrist_point = np.asarray([[0.0, 0.0, wrist_depth]])
    hands = [
        {
            "summary": {"stream_id": "landmarks", "schema_id": LANDMARK_SCHEMA, "side": "left"},
            "geometry": (HandGeometrySample(0, "valid", landmark_points, None, None),),
        },
        {
            "summary": {"stream_id": "wrist", "schema_id": WRIST_SCHEMA, "side": "left"},
            "geometry": (HandGeometrySample(0, "valid", wrist_point, None, np.eye(4)),),
        },
    ]
    return rgb, pose, calibration, hands


def test_negative_wrist_root_does_not_claim_whole_hand_is_behind_camera() -> None:
    depths = np.full(21, 0.1)
    depths[0] = -0.005
    views, events = projection_checks(*_profiles(depths, -0.005), _policy(), 45)
    assert not [item for item in events if item["event_type"] == "hand_behind_camera"]
    wrist_stats = views[0]["root_only_depth_stats"]["wrist"]
    assert wrist_stats["minimum_depth_m"] == -0.005
    assert wrist_stats["all_nonpositive_rule"] == "not_applied_to_root_only_representation"


def test_full_landmark_geometry_behind_camera_remains_an_error() -> None:
    _, events = projection_checks(*_profiles(np.full(21, -0.1), -0.1), _policy(), 45)
    behind = [item for item in events if item["event_type"] == "hand_behind_camera"]
    assert len(behind) == 1
    assert behind[0]["metrics"]["hand_schema_id"] == LANDMARK_SCHEMA


@pytest.mark.parametrize("x,expected_errors", [(1.0, 0), (0.0, 1)])
def test_ds_negative_depth_uses_projection_domain(x: float, expected_errors: int) -> None:
    profiles = _profiles(np.full(21, -0.1), -0.1)
    sample = CalibrationSample(
        0, "valid", 100, 80, "camera_calibration/double_sphere@v1", "double_sphere",
        {"fx": 20.0, "fy": 20.0, "cx": 50.0, "cy": 40.0, "xi": -0.144, "alpha": 0.641},
    )
    profiles[2][0]["samples"] = (sample,)
    profiles[2][0]["summary"]["schema_id"] = sample.schema_id
    for hand in profiles[3]:
        hand["geometry"][0].points_ref[:, 0] = x
    views, events = projection_checks(*profiles, _policy(), 45)
    assert views[0]["projection_available"]
    behind = [item for item in events if item["event_type"] == "hand_behind_camera"]
    assert len(behind) == expected_errors
