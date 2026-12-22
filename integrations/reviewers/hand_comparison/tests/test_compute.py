from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from wmdata_hand_review import compute
from wmdata_hand_review.compute import (
    _require_candidate_rgb_timestamps,
    _require_nonempty_comparison,
)
from wmdata_hand_review.io import StreamPair


def _rows(*timestamps: int) -> list[dict[str, int]]:
    return [{"timestamp_ns": value} for value in timestamps]


def test_candidate_timestamps_must_exactly_follow_selected_rgb() -> None:
    _require_candidate_rgb_timestamps(
        candidate_stream_id="hand-right",
        candidate_rows=_rows(10, 20, 30),
        rgb_stream_id="rgb-left",
        rgb_timestamps=(10, 20, 30),
    )

    with pytest.raises(
        ValueError,
        match=(
            r"candidate Stream hand-right.*RGB Stream rgb-left.*"
            r"frame 1: candidate=21, rgb=20"
        ),
    ):
        _require_candidate_rgb_timestamps(
            candidate_stream_id="hand-right",
            candidate_rows=_rows(10, 21, 30),
            rgb_stream_id="rgb-left",
            rgb_timestamps=(10, 20, 30),
        )


def test_candidate_timestamp_count_mismatch_is_reported() -> None:
    with pytest.raises(
        ValueError,
        match=r"frame 2: candidate=<missing>, rgb=30; candidate_count=2, rgb_count=3",
    ):
        _require_candidate_rgb_timestamps(
            candidate_stream_id="hand-left",
            candidate_rows=_rows(10, 20),
            rgb_stream_id="rgb-left",
            rgb_timestamps=(10, 20, 30),
        )


def test_zero_comparable_frames_fail_only_when_both_inputs_are_usable() -> None:
    with pytest.raises(ValueError, match="zero comparable frames"):
        _require_nonempty_comparison({
            "coverage": {"only_candidate": 7, "only_baseline": 8}
        })

    _require_nonempty_comparison({"coverage": {"only_candidate": 7}})
    _require_nonempty_comparison({"coverage": {"only_baseline": 8}})
    _require_nonempty_comparison({
        "coverage": {"both_valid": 1, "only_candidate": 7, "only_baseline": 8}
    })


def test_compute_preserves_explicit_baseline_selection_in_summary_and_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    output = tmp_path / "review"
    reader = SimpleNamespace(
        root=dataset,
        rgb_metadata=lambda stream_id: [{"timestamp_ns": 10}],
    )
    selected = ["original-right", "original-left"]

    def discover(baseline_reader, candidate_reader, **kwargs):
        assert baseline_reader is reader and candidate_reader is reader
        assert kwargs["baseline_stream_ids"] == selected
        return [
            StreamPair(
                trajectory_index=0,
                trajectory_id="trajectory-0",
                side=side,
                baseline={"stream_id": f"original-{side}"},
                candidate={"stream_id": f"candidate-{side}"},
            )
            for side in ("left", "right")
        ]

    monkeypatch.setattr(compute, "PackageReader", lambda root: reader)
    monkeypatch.setattr(compute, "discover_stream_pairs", discover)
    monkeypatch.setattr(
        compute, "find_camera_bundle", lambda *args, **kwargs: ({"stream_id": "rgb-left"}, {}, {}),
    )
    monkeypatch.setattr(compute, "read_landmark_rows", lambda *args: [{
        "timestamp_ns": 10,
        "status": "valid",
        "positions_ref": [[index * 0.002, (index % 4) * 0.003, 1.0] for index in range(21)],
    }])

    summary = compute.compute_review(
        baseline_root=dataset,
        candidate_root=dataset,
        output_root=output,
        baseline_stream_ids=selected,
    )

    assert summary["baseline_stream_ids"] == sorted(selected)
    saved = json.loads((output / "dataset_summary.json").read_text(encoding="utf-8"))
    assert saved["baseline_stream_ids"] == sorted(selected)
    rows = pq.read_table(output / "comparison_samples.parquet").to_pylist()
    assert {row["baseline_stream_id"] for row in rows} == set(selected)
    assert summary["summary"]["coverage"]["both_valid"] == 2
