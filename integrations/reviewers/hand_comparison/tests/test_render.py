from __future__ import annotations

import re
import warnings
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from wmdata_hand_review.fonts import configure_matplotlib_font
from wmdata_hand_review.render import _status_codes, render_review


def test_status_strip_describes_fastgarland_not_baseline_alignment() -> None:
    codes = _status_codes([
        {
            "candidate_status": "valid",
            "candidate_kind": "measured",
            "coverage_state": "only_candidate",
        },
        {
            "candidate_status": "valid",
            "candidate_kind": "predicted",
            "coverage_state": "only_candidate",
        },
        {
            "candidate_status": "fail",
            "candidate_kind": None,
            "coverage_state": "only_baseline",
        },
    ])
    assert codes.tolist() == [0, 1, 2]


def test_render_writes_fixed_figure_set(tmp_path: Path, assert_chinese_only) -> None:
    rows = []
    for side, offset in (("left", -0.2), ("right", 0.2)):
        for index in range(4):
            wrist = [offset + index * 0.01, index * 0.01, -0.4]
            positions = [[wrist[0] + joint * 0.001, wrist[1], wrist[2]] for joint in range(21)]
            rows.append({
                "trajectory_index": 0, "trajectory_id": "trajectory-0", "side": side,
                "timestamp_ns": index * 100_000_000, "coverage_state": "both_valid",
                "candidate_status": "valid", "candidate_kind": "measured",
                "baseline_wrist_ref": wrist,
                "candidate_wrist_ref": [wrist[0] + 0.001, wrist[1], wrist[2]],
                "baseline_positions_ref": positions, "candidate_positions_ref": positions,
                "wrist_distance_mm": 1.0, "shape_difference_mm": 2.0,
                "palm_angle_deg": 3.0, "hand_scale_ratio": 1.01,
                "baseline_fluctuation_mm": 0.5, "candidate_fluctuation_mm": 0.8,
                "joint_difference_mm": [float(joint) for joint in range(21)],
            })
    comparison = tmp_path / "comparison.parquet"
    pq.write_table(pa.Table.from_pylist(rows), comparison)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manifest = render_review(comparison_path=comparison, output_root=tmp_path)
    assert not [warning for warning in caught if "Glyph" in str(warning.message)]
    assert len(manifest["trajectories"]) == 1
    for paths in manifest["trajectories"][0]["outputs"].values():
        assert all(not Path(path).is_absolute() for path in paths)
        assert all((tmp_path / path).is_file() for path in paths)
    directory = tmp_path / "figures" / "trajectory-00000"
    expected_labels = {
        "motion-orthogonal": "整段腕点轨迹",
        "motion-timeline": "轨迹波动",
        "difference-distributions": "帧级直接差异分布",
        "joint-difference": "逐关节直接差异",
    }
    for stem, expected_label in expected_labels.items():
        assert (directory / f"{stem}.svg").is_file()
        assert (directory / f"{stem}.png").is_file()
        svg = (directory / f"{stem}.svg").read_text(encoding="utf-8")
        assert expected_label in svg
        assert "<text" not in svg
        comments = re.findall(r"<!--\s*(.*?)\s*-->", svg)
        assert_chinese_only(comments)


def test_render_uses_bundled_chinese_font() -> None:
    assert configure_matplotlib_font() == "Source Han Sans CN"
