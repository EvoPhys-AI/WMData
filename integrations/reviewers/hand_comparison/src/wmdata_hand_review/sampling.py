"""Deterministic, trajectory-balanced sampling manifests for review clips."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .artifacts import SAFE_IDENTIFIER


def _trajectory_rows(rows: list[dict[str, Any]]) -> dict[tuple[int, str], list[dict[str, Any]]]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["trajectory_index"]), str(row["trajectory_id"]))
        grouped.setdefault(key, []).append(row)
    return grouped


def create_sampling_manifest(
    *,
    comparison_path: Path,
    output_path: Path,
    samples_per_trajectory: int = 3,
    clip_seconds: float = 6.0,
) -> list[dict[str, Any]]:
    if samples_per_trajectory <= 0:
        raise ValueError("samples_per_trajectory must be positive")
    if clip_seconds <= 0:
        raise ValueError("clip_seconds must be positive")
    rows = pq.read_table(comparison_path).to_pylist()
    manifest: list[dict[str, Any]] = []
    half_window = int(clip_seconds * 1e9 / 2.0)
    for (trajectory_index, trajectory_id), trajectory_rows in sorted(_trajectory_rows(rows).items()):
        timestamps = sorted({
            int(row["timestamp_ns"]) for row in trajectory_rows
            if row.get("frame_index") is not None
        })
        if not timestamps:
            continue
        start, end = timestamps[0], timestamps[-1]
        # Interior quantiles give every trajectory equal representation and avoid
        # overfitting sampling to a particular difference metric.
        for sample_index in range(samples_per_trajectory):
            # Integer arithmetic keeps the manifest stable across NumPy/Python
            # versions. Ties intentionally select the earlier timestamp.
            anchor = start + (end - start) * (sample_index + 1) // (samples_per_trajectory + 1)
            nearest = min(timestamps, key=lambda value: (abs(value - anchor), value))
            clip_start = max(start, nearest - half_window)
            clip_end = min(end, nearest + half_window)
            manifest.append({
                "sample_id": f"t{trajectory_index:05d}-uniform-{sample_index + 1:02d}",
                "trajectory_index": trajectory_index,
                "trajectory_id": trajectory_id,
                "start_timestamp_ns": clip_start,
                "end_timestamp_ns": clip_end,
                "anchor_timestamp_ns": nearest,
                "reason": f"均匀抽样 {sample_index + 1}/{samples_per_trajectory}",
            })
    write_sampling_manifest(manifest, output_path)
    return manifest


def write_sampling_manifest(manifest: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        pq.write_table(pa.Table.from_pylist(manifest), output_path, compression="zstd")
    else:
        output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_sampling_manifest(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        rows = pq.read_table(path).to_pylist()
    elif suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
        rows = value["samples"] if isinstance(value, dict) and "samples" in value else value
    required = {"sample_id", "trajectory_index", "start_timestamp_ns", "end_timestamp_ns"}
    for index, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise ValueError(f"sampling row {index} is missing {sorted(missing)}")
        if int(row["end_timestamp_ns"]) <= int(row["start_timestamp_ns"]):
            raise ValueError(f"sampling row {index} has an empty timestamp interval")
        if not SAFE_IDENTIFIER.fullmatch(str(row["sample_id"])):
            raise ValueError(
                f"sampling row {index} sample_id must contain only letters, digits, '.', '_', or '-'"
            )
    ids = [str(row["sample_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("sample_id values must be unique")
    return rows
