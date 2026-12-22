from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from wmdata_hand_review.metrics import (
    MAX_INTERPOLATION_GAP_MS,
    MAX_NEAREST_DELTA_MS,
    add_motion_fields,
    alignment_policy,
    compare_rows,
    direct_differences,
    summarize_rows,
)


def _hand() -> np.ndarray:
    points = np.zeros((21, 3), dtype=np.float64)
    points[:, 0] = np.arange(21) * 0.01
    points[5] = [0.0, 0.05, 0.0]
    points[17] = [0.04, 0.0, 0.0]
    return points


def _row(timestamp_ns: int, *, offset_x: float = 0.0, status: str = "valid") -> dict:
    points = _hand() + np.asarray([offset_x, 0.0, 0.0])
    return {
        "timestamp_ns": timestamp_ns,
        "status": status,
        "positions_ref": points.tolist(),
    }


def _compare(
    baseline_rows: list[dict],
    candidate_rows: list[dict],
) -> list[dict]:
    return compare_rows(
        trajectory_index=0,
        trajectory_id="trajectory-0",
        side="right",
        baseline_stream_id="baseline",
        candidate_stream_id="candidate",
        baseline_rows=baseline_rows,
        candidate_rows=candidate_rows,
    )


def test_direct_differences_separates_translation_from_shape() -> None:
    baseline = _hand()
    candidate = baseline + np.asarray([0.01, -0.02, 0.03])
    metrics = direct_differences(baseline, candidate)
    assert metrics["wrist_distance_mm"] == np.linalg.norm([10.0, -20.0, 30.0])
    assert metrics["shape_difference_mm"] < 1e-10
    assert abs(metrics["hand_scale_ratio"] - 1.0) < 1e-12
    assert metrics["palm_angle_deg"] < 1e-10


def test_motion_does_not_cross_invalid_gap_and_uses_true_dt() -> None:
    rows = [
        {"timestamp_ns": 0, "baseline_wrist_ref": [0, 0, 0], "candidate_wrist_ref": [0, 0, 0]},
        {"timestamp_ns": 100_000_000, "baseline_wrist_ref": [0.1, 0, 0], "candidate_wrist_ref": [0.1, 0, 0]},
        {"timestamp_ns": 200_000_000, "baseline_wrist_ref": None, "candidate_wrist_ref": None},
        {"timestamp_ns": 400_000_000, "baseline_wrist_ref": [2, 0, 0], "candidate_wrist_ref": [2, 0, 0]},
    ]
    add_motion_fields(rows)
    assert rows[1]["baseline_speed_mps"] == 1.0
    assert rows[2]["baseline_speed_mps"] is None
    assert rows[3]["baseline_speed_mps"] is None


def test_compare_rows_uses_candidate_timestamps_and_interpolates_baseline() -> None:
    rows = _compare(
        [_row(0, offset_x=0.0), _row(20_000_000, offset_x=0.02)],
        [_row(10_000_000, offset_x=0.015)],
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["timestamp_ns"] == 10_000_000
    assert row["frame_index"] == 0
    assert row["coverage_state"] == "both_valid"
    assert row["alignment_method"] == "interpolated"
    assert row["alignment_source_timestamps_ns"] == [0, 20_000_000]
    assert row["alignment_delta_ms"] == 10.0
    assert row["alignment_bracket_gap_ms"] == 20.0
    assert row["alignment_failure_reason"] is None
    assert np.allclose(row["baseline_positions_ref"], _hand() + [0.01, 0.0, 0.0])
    assert row["wrist_distance_mm"] == pytest.approx(5.0)


def test_compare_rows_uses_nearest_only_at_stream_boundaries() -> None:
    rows = _compare(
        [_row(10_000_000), _row(20_000_000)],
        [_row(5_000_000), _row(25_000_000)],
    )

    assert [row["alignment_method"] for row in rows] == ["nearest", "nearest"]
    assert [row["alignment_source_timestamps_ns"] for row in rows] == [
        [10_000_000],
        [20_000_000],
    ]
    assert [row["alignment_delta_ms"] for row in rows] == [5.0, 5.0]


@pytest.mark.parametrize(
    ("baseline_rows", "candidate_timestamp", "reason", "sources"),
    [
        ([], 0, "no_baseline_samples", []),
        ([_row(10_000_000, status="fail")], 10_000_000,
         "invalid_exact_sample", [10_000_000]),
        ([_row(0), _row(10_000_000, status="fail"), _row(20_000_000)],
         15_000_000, "invalid_bracket", [10_000_000, 20_000_000]),
        ([_row(0), _row(30_000_000)], 15_000_000,
         "bracket_gap_exceeded", [0, 30_000_000]),
        ([_row(20_000_000)], 0, "nearest_too_far", [20_000_000]),
    ],
)
def test_compare_rows_rejects_unsafe_alignment(
    baseline_rows: list[dict],
    candidate_timestamp: int,
    reason: str,
    sources: list[int],
) -> None:
    row = _compare(baseline_rows, [_row(candidate_timestamp)])[0]

    assert row["alignment_method"] == "unmatched"
    assert row["alignment_failure_reason"] == reason
    assert row["alignment_source_timestamps_ns"] == sources
    assert row["baseline_positions_ref"] is None
    assert row["coverage_state"] == "only_candidate"


def test_candidate_motion_uses_continuous_candidate_sequence() -> None:
    baseline_rows = [_row(timestamp) for timestamp in range(0, 200_000_001, 50_000_000)]
    candidate_rows = [
        _row(0, offset_x=0.0),
        _row(100_000_000, offset_x=0.1),
        _row(200_000_000, offset_x=0.2),
    ]

    rows = _compare(baseline_rows, candidate_rows)

    assert len(rows) == len(candidate_rows)
    assert rows[0]["candidate_speed_mps"] is None
    assert rows[1]["candidate_speed_mps"] == pytest.approx(1.0)
    assert rows[2]["candidate_speed_mps"] == pytest.approx(1.0)


def test_summary_separates_candidate_valid_alignment_counts() -> None:
    rows = _compare(
        [_row(0), _row(20_000_000)],
        [
            _row(10_000_000),
            _row(20_000_000, status="fail"),
            _row(30_000_000),
            _row(50_000_000),
        ],
    )

    summary = summarize_rows(rows)

    assert summary["sample_count"] == 4
    assert summary["candidate_valid_count"] == 3
    assert summary["comparable_count"] == 2
    assert summary["alignment_method"] == {
        "interpolated": 1,
        "exact": 1,
        "nearest": 1,
        "unmatched": 1,
    }
    assert summary["alignment_method_candidate_valid"] == {
        "exact": 0,
        "interpolated": 1,
        "nearest": 1,
        "unmatched": 1,
    }
    assert summary["alignment_failure_reason_candidate_valid"] == {
        "no_baseline_samples": 0,
        "invalid_exact_sample": 0,
        "invalid_bracket": 0,
        "bracket_gap_exceeded": 0,
        "nearest_too_far": 1,
    }
    assert summary["metrics"]["alignment_delta_ms"]["count"] == 2
    assert summary["metrics"]["alignment_bracket_gap_ms"]["count"] == 1


def test_alignment_policy_exposes_the_fixed_thresholds() -> None:
    assert alignment_policy() == {
        "anchor": "candidate_left_rgb_timestamp_ns",
        "baseline_resampling": (
            "linear_between_adjacent_valid_samples_then_boundary_nearest"
        ),
        "max_interpolation_gap_ms": MAX_INTERPOLATION_GAP_MS,
        "max_nearest_delta_ms": MAX_NEAREST_DELTA_MS,
    }


def test_alignment_count_maps_keep_a_stable_parquet_schema(tmp_path: Path) -> None:
    fully_aligned = summarize_rows(_compare(
        [_row(0), _row(20_000_000)],
        [_row(10_000_000)],
    ))
    with_failure = summarize_rows(_compare(
        [_row(0), _row(20_000_000, status="fail")],
        [_row(10_000_000)],
    ))

    path = tmp_path / "summaries.parquet"
    pq.write_table(pa.Table.from_pylist([fully_aligned, with_failure]), path)
    loaded = pq.read_table(path).to_pylist()

    assert loaded[0]["alignment_failure_reason_candidate_valid"] == {
        "no_baseline_samples": 0,
        "invalid_exact_sample": 0,
        "invalid_bracket": 0,
        "bracket_gap_exceeded": 0,
        "nearest_too_far": 0,
    }
    assert loaded[1]["alignment_failure_reason_candidate_valid"]["invalid_bracket"] == 1
