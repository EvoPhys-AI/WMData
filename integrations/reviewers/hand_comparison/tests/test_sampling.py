from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from wmdata_hand_review.sampling import create_sampling_manifest, load_sampling_manifest


def test_sampling_is_balanced_and_deterministic(tmp_path: Path) -> None:
    rows = []
    for trajectory in (0, 1):
        for side in ("left", "right"):
            for timestamp in range(0, 10_000_000_001, 1_000_000_000):
                rows.append({
                    "trajectory_index": trajectory,
                    "trajectory_id": f"trajectory-{trajectory}",
                    "side": side,
                    "timestamp_ns": timestamp,
                    "frame_index": timestamp // 1_000_000_000,
                })
    comparison = tmp_path / "comparison.parquet"
    manifest_path = tmp_path / "samples.parquet"
    pq.write_table(pa.Table.from_pylist(rows), comparison)
    first = create_sampling_manifest(
        comparison_path=comparison, output_path=manifest_path,
        samples_per_trajectory=3, clip_seconds=2,
    )
    second = load_sampling_manifest(manifest_path)
    assert first == second
    assert len(first) == 6
    assert [row["anchor_timestamp_ns"] for row in first[:3]] == [2_000_000_000, 5_000_000_000, 7_000_000_000]
    assert [row["reason"] for row in first[:3]] == ["均匀抽样 1/3", "均匀抽样 2/3", "均匀抽样 3/3"]


def test_manifest_rejects_sample_id_path_escape(tmp_path: Path) -> None:
    path = tmp_path / "samples.json"
    path.write_text(
        '[{"sample_id":"../escape","trajectory_index":0,'
        '"start_timestamp_ns":0,"end_timestamp_ns":1}]',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sample_id"):
        load_sampling_manifest(path)
