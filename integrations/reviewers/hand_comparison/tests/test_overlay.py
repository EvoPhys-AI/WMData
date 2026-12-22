from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
from wmdata_hand_review import overlay
from wmdata_hand_review.fonts import FONT_PATH, draw_text, text_mask


def test_draw_skeleton_ignores_unprojectable_points_without_warning() -> None:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    pixels = np.full((21, 2), np.nan, dtype=np.float64)
    depth = np.full(21, np.nan, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        overlay._draw_skeleton(
            image,
            pixels,
            depth,
            color=(0, 255, 0),
            candidate=True,
        )


def test_bundled_font_rasterizes_chinese_overlay_text() -> None:
    assert FONT_PATH.is_file()
    mask = text_mask("左手外推", 18)
    assert mask.size > 0
    assert int(mask.max()) > 0

    image = np.zeros((48, 180, 3), dtype=np.uint8)
    draw_text(image, "左手外推", (4, 4), (255, 255, 255), size=18)
    assert int(image.max()) == 255


def test_render_frame_uses_chinese_overlay_labels(monkeypatch, assert_chinese_only) -> None:
    labels: list[str] = []
    monkeypatch.setattr(
        overlay,
        "_text",
        lambda _image, value, _origin, **_kwargs: labels.append(value),
    )
    monkeypatch.setattr(overlay, "_draw_status_strip", lambda *args, **kwargs: None)
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    sample = {
        "sample_id": "sample-1",
        "reason": "investigate-high-error",
        "start_timestamp_ns": 0,
        "end_timestamp_ns": 1,
    }

    overlay._render_frame(
        image.copy(),
        timestamp_ns=0,
        sample=sample,
        display_label="抽样片段 01/01",
        pose_matrix=None,
        calibration=SimpleNamespace(status="valid", width=320, height=180),
        rows_by_side_time={},
        rgb_timestamps=[0],
        style={},
    )
    assert labels == ["当前 RGB 帧缺少有效的相机位姿"]

    labels.clear()
    overlay._render_frame(
        image.copy(),
        timestamp_ns=0,
        sample=sample,
        display_label="抽样片段 01/01",
        pose_matrix=np.eye(4),
        calibration=None,
        rows_by_side_time={},
        rgb_timestamps=[0],
        style={},
    )
    assert labels == ["当前 RGB 帧缺少有效的相机标定"]

    labels.clear()
    overlay._render_frame(
        image.copy(),
        timestamp_ns=0,
        sample=sample,
        display_label="抽样片段 01/01",
        pose_matrix=np.eye(4),
        calibration=SimpleNamespace(status="fail", width=320, height=180),
        rows_by_side_time={},
        rgb_timestamps=[0],
        style={},
    )
    assert labels == ["当前 RGB 帧缺少有效的相机标定"]

    labels.clear()
    left_row = {
        "candidate_kind": "measured",
        "candidate_status": "valid",
        "alignment_method": "interpolated",
        "alignment_failure_reason": None,
        "baseline_positions_ref": None,
        "candidate_positions_ref": None,
        "wrist_distance_mm": 1.0,
        "shape_difference_mm": 2.0,
        "palm_angle_deg": 3.0,
    }
    overlay._render_frame(
        image.copy(),
        timestamp_ns=0,
        sample=sample,
        display_label="抽样片段 01/01",
        pose_matrix=np.eye(4),
        calibration=SimpleNamespace(status="valid", width=320, height=180),
        rows_by_side_time={"left": {0: left_row}},
        rgb_timestamps=[0],
        style={"side": {"left": "#2676D2", "right": "#ED7D31"}},
    )
    assert any("原始数据：虚线 + 空心点" in label for label in labels)
    assert any("抽样片段 01/01" in label for label in labels)
    assert not any("sample-1" in label or "investigate-high-error" in label for label in labels)
    assert any("左手［实测｜原始数据线性插值］" in label for label in labels)
    assert "右手：没有比较数据" in labels
    assert_chinese_only(labels)

    labels.clear()
    left_row["candidate_kind"] = "predicted"
    overlay._render_frame(
        image.copy(),
        timestamp_ns=0,
        sample=sample,
        display_label="抽样片段 01/01",
        pose_matrix=np.eye(4),
        calibration=SimpleNamespace(status="valid", width=320, height=180),
        rows_by_side_time={"left": {0: left_row}},
        rgb_timestamps=[0],
        style={"side": {"left": "#2676D2", "right": "#ED7D31"}},
    )
    assert any("左手［外推｜原始数据线性插值］" in label for label in labels)
    assert_chinese_only(labels)

    labels.clear()
    left_row["candidate_kind"] = "unexpected-machine-kind"
    overlay._render_frame(
        image.copy(),
        timestamp_ns=0,
        sample=sample,
        display_label="抽样片段 01/01",
        pose_matrix=np.eye(4),
        calibration=SimpleNamespace(status="valid", width=320, height=180),
        rows_by_side_time={"left": {0: left_row}},
        rgb_timestamps=[0],
        style={"side": {"left": "#2676D2", "right": "#ED7D31"}},
    )
    assert any("左手［未知｜原始数据线性插值］" in label for label in labels)
    assert not any("unexpected-machine-kind" in label for label in labels)
    assert_chinese_only(labels)

    labels.clear()
    left_row["candidate_kind"] = "measured"
    left_row["alignment_method"] = "unmatched"
    left_row["alignment_failure_reason"] = "invalid_bracket"
    overlay._render_frame(
        image.copy(),
        timestamp_ns=0,
        sample=sample,
        display_label="抽样片段 01/01",
        pose_matrix=np.eye(4),
        calibration=SimpleNamespace(status="valid", width=320, height=180),
        rows_by_side_time={"left": {0: left_row}},
        rgb_timestamps=[0],
        style={"side": {"left": "#2676D2", "right": "#ED7D31"}},
    )
    assert any("原始数据未对齐：相邻原始样本含无效帧" in label for label in labels)
    assert_chinese_only(labels)


def test_skeleton_preserves_projectable_wide_angle_rays():
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    overlay._draw_skeleton(image, np.full((21, 2), [32, 24]), np.full(21, -0.2),
                           color=(0, 255, 0), candidate=True)
    assert image.any()
