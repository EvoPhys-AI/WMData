from __future__ import annotations

import numpy as np

from wmdata_qc_review.common import LANDMARK_SCHEMA, CalibrationSample, HandGeometrySample
from wmdata_qc_review.visualize_wmdata import ActiveHand, HandTrack, draw_hand_2d


def test_ds_overlay_draws_visible_negative_depth_points_and_excludes_folded_rays() -> None:
    calibration = CalibrationSample(
        0, "valid", 100, 80, "camera_calibration/double_sphere@v1", "double_sphere",
        {"fx": 20.0, "fy": 20.0, "cx": 50.0, "cy": 40.0, "xi": -0.144, "alpha": 0.641},
    )
    sample = HandGeometrySample(
        0, "valid", np.asarray([[1, 0, -0.1], [1, 0.1, -0.1], [0, 0, -1]]), None, None,
    )
    track = HandTrack("landmarks", LANDMARK_SCHEMA, "left", np.asarray([0]), (sample,), ((0, 1), (1, 2)))
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    inside, total = draw_hand_2d(image, ActiveHand(track, sample, 0), np.eye(4), calibration, 1.0)
    assert (inside, total) == (2, 3)
    assert np.count_nonzero(image) > 0
