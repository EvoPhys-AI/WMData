"""Build the canonical per-frame comparison table and descriptive summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .io import (
    DEFAULT_CANDIDATE_METHOD,
    PackageReader,
    discover_stream_pairs,
    ensure_output_outside_datasets,
    find_camera_bundle,
    read_landmark_rows,
)
from .metrics import alignment_policy, compare_rows, summarize_rows


def _read_audit(
    audit_root: Path | None,
    candidate_root: Path,
    trajectory_index: int,
    side: str,
) -> dict[int, dict[str, Any]]:
    if audit_root is None:
        return {}
    audit_root = audit_root.expanduser().resolve(strict=True)
    roots = [audit_root, audit_root / candidate_root.name]
    candidates = [root / f"trajectory-{trajectory_index:05d}" / f"{side}.parquet" for root in roots]
    candidates.extend(sorted(audit_root.glob(
        f"*/trajectory-{trajectory_index:05d}/{side}.parquet"
    )))
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        raise ValueError(
            f"audit root has no trajectory-{trajectory_index:05d}/{side}.parquet"
        )
    unique = list(dict.fromkeys(path.resolve() for path in existing))
    if len(unique) != 1:
        raise ValueError(
            f"audit root has ambiguous trajectory-{trajectory_index:05d}/{side}.parquet: {unique}"
        )
    rows = pq.read_table(unique[0]).to_pylist()
    result = {int(row["timestamp_ns"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate timestamps in audit file {unique[0]}")
    return result


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _require_candidate_rgb_timestamps(
    *,
    candidate_stream_id: str,
    candidate_rows: list[dict[str, Any]],
    rgb_stream_id: str,
    rgb_timestamps: tuple[int, ...],
) -> None:
    candidate_timestamps = tuple(int(row["timestamp_ns"]) for row in candidate_rows)
    if candidate_timestamps == rgb_timestamps:
        return
    shared_count = min(len(candidate_timestamps), len(rgb_timestamps))
    mismatch_index = next(
        (
            index
            for index in range(shared_count)
            if candidate_timestamps[index] != rgb_timestamps[index]
        ),
        shared_count,
    )
    candidate_value = (
        candidate_timestamps[mismatch_index]
        if mismatch_index < len(candidate_timestamps)
        else "<missing>"
    )
    rgb_value = (
        rgb_timestamps[mismatch_index]
        if mismatch_index < len(rgb_timestamps)
        else "<missing>"
    )
    raise ValueError(
        f"candidate Stream {candidate_stream_id} timestamps must exactly follow "
        f"RGB Stream {rgb_stream_id}; first mismatch at frame {mismatch_index}: "
        f"candidate={candidate_value}, rgb={rgb_value}; "
        f"candidate_count={len(candidate_timestamps)}, rgb_count={len(rgb_timestamps)}"
    )


def _require_nonempty_comparison(summary: dict[str, Any]) -> None:
    coverage = summary.get("coverage", {})
    comparable = int(coverage.get("both_valid", 0))
    candidate_valid = comparable + int(coverage.get("only_candidate", 0))
    baseline_aligned = comparable + int(coverage.get("only_baseline", 0))
    if candidate_valid > 0 and baseline_aligned > 0 and comparable == 0:
        raise ValueError(
            "review alignment produced zero comparable frames even though both "
            f"inputs contain usable samples on the candidate RGB timeline "
            f"(candidate_valid={candidate_valid}, baseline_aligned={baseline_aligned})"
        )


def compute_review(
    *,
    baseline_root: Path,
    candidate_root: Path,
    output_root: Path,
    audit_root: Path | None = None,
    baseline_method: str | None = None,
    baseline_stream_ids: list[str] | None = None,
    candidate_method: str = DEFAULT_CANDIDATE_METHOD,
    motion_window_seconds: float = 0.5,
    camera_side: str = "left",
    camera_frame_id: str | None = None,
) -> dict[str, Any]:
    ensure_output_outside_datasets([baseline_root, candidate_root], output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    baseline_reader = PackageReader(baseline_root)
    candidate_reader = PackageReader(candidate_root)
    pairs = discover_stream_pairs(
        baseline_reader,
        candidate_reader,
        baseline_method=baseline_method,
        baseline_stream_ids=baseline_stream_ids,
        candidate_method=candidate_method,
    )
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    rgb_by_trajectory: dict[int, tuple[str, tuple[int, ...]]] = {}
    for pair in pairs:
        baseline_rows = read_landmark_rows(baseline_reader, pair.baseline)
        candidate_rows = read_landmark_rows(candidate_reader, pair.candidate)
        if pair.trajectory_index not in rgb_by_trajectory:
            rgb_stream, _, _ = find_camera_bundle(
                candidate_reader,
                pair.trajectory_index,
                camera_side=camera_side,
                camera_frame_id=camera_frame_id,
            )
            rgb_stream_id = str(rgb_stream["stream_id"])
            rgb_by_trajectory[pair.trajectory_index] = (
                rgb_stream_id,
                tuple(
                    int(row["timestamp_ns"])
                    for row in candidate_reader.rgb_metadata(rgb_stream_id)
                ),
            )
        rgb_stream_id, rgb_timestamps = rgb_by_trajectory[pair.trajectory_index]
        _require_candidate_rgb_timestamps(
            candidate_stream_id=str(pair.candidate["stream_id"]),
            candidate_rows=candidate_rows,
            rgb_stream_id=rgb_stream_id,
            rgb_timestamps=rgb_timestamps,
        )
        audit_by_timestamp = _read_audit(
            audit_root,
            candidate_root,
            pair.trajectory_index,
            pair.side,
        )
        if audit_by_timestamp and set(audit_by_timestamp) != {
            int(row["timestamp_ns"]) for row in candidate_rows
        }:
            raise ValueError(
                f"audit timestamps do not exactly match candidate Stream {pair.candidate['stream_id']}"
            )
        rows = compare_rows(
            trajectory_index=pair.trajectory_index,
            trajectory_id=pair.trajectory_id,
            side=pair.side,
            baseline_stream_id=str(pair.baseline["stream_id"]),
            candidate_stream_id=str(pair.candidate["stream_id"]),
            baseline_rows=baseline_rows,
            candidate_rows=candidate_rows,
            audit_by_timestamp=audit_by_timestamp,
            motion_window_seconds=motion_window_seconds,
        )
        summary = summarize_rows(rows)
        summaries.append({
            "trajectory_index": pair.trajectory_index,
            "trajectory_id": pair.trajectory_id,
            "side": pair.side,
            "baseline_stream_id": str(pair.baseline["stream_id"]),
            "candidate_stream_id": str(pair.candidate["stream_id"]),
            **summary,
        })
        all_rows.extend(rows)
    comparison_path = output_root / "comparison_samples.parquet"
    aggregate_summary = summarize_rows(all_rows)
    _require_nonempty_comparison(aggregate_summary)
    dataset_summary = {
        "format_version": 1,
        "baseline_root": str(baseline_reader.root),
        "candidate_root": str(candidate_reader.root),
        "baseline_method": baseline_method,
        "baseline_stream_ids": (
            None if baseline_stream_ids is None else sorted(baseline_stream_ids)
        ),
        "candidate_method": candidate_method,
        "motion_window_seconds": motion_window_seconds,
        "camera_side": camera_side,
        "camera_frame_id": camera_frame_id,
        "trajectory_side_count": len(summaries),
        "sample_count": len(all_rows),
        "alignment": alignment_policy(),
        "summary": aggregate_summary,
        "trajectory_sides": summaries,
    }
    pq.write_table(pa.Table.from_pylist(all_rows), comparison_path, compression="zstd")
    summary_path = output_root / "trajectory_summary.parquet"
    pq.write_table(pa.Table.from_pylist(summaries), summary_path, compression="zstd")
    _write_json(output_root / "dataset_summary.json", dataset_summary)
    return dataset_summary
