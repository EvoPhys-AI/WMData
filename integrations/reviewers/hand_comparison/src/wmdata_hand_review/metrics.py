"""Direct, descriptive differences between two hand landmark Streams."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

MAX_INTERPOLATION_GAP_MS = 25.0
MAX_NEAREST_DELTA_MS = 10.0
_NS_PER_MS = 1_000_000.0
_COVERAGE_STATES = ("both_valid", "only_baseline", "only_candidate", "neither")
_ALIGNMENT_METHODS = ("exact", "interpolated", "nearest", "unmatched")
_ALIGNMENT_FAILURE_REASONS = (
    "no_baseline_samples",
    "invalid_exact_sample",
    "invalid_bracket",
    "bracket_gap_exceeded",
    "nearest_too_far",
)


def alignment_policy() -> dict[str, Any]:
    """Return the single, recorded time-alignment policy used by the review."""

    return {
        "anchor": "candidate_left_rgb_timestamp_ns",
        "baseline_resampling": (
            "linear_between_adjacent_valid_samples_then_boundary_nearest"
        ),
        "max_interpolation_gap_ms": MAX_INTERPOLATION_GAP_MS,
        "max_nearest_delta_ms": MAX_NEAREST_DELTA_MS,
    }


@dataclass(frozen=True)
class _BaselineAlignment:
    positions: np.ndarray | None
    status: str | None
    method: str
    source_timestamps_ns: tuple[int, ...]
    delta_ms: float | None
    bracket_gap_ms: float | None
    failure_reason: str | None


def valid_positions(row: dict[str, Any] | None) -> np.ndarray | None:
    if row is None or str(row.get("status")) != "valid" or row.get("positions_ref") is None:
        return None
    value = np.asarray(row["positions_ref"], dtype=np.float64)
    if value.shape != (21, 3) or not np.isfinite(value).all():
        return None
    return value


def hand_scale(points: np.ndarray) -> float:
    return float(sum(np.linalg.norm(points[b] - points[a]) for a, b in HAND_CONNECTIONS))


def palm_normal(points: np.ndarray) -> np.ndarray | None:
    normal = np.cross(points[5] - points[0], points[17] - points[0])
    norm = float(np.linalg.norm(normal))
    return None if norm <= 1e-12 else normal / norm


def direct_differences(
    baseline: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, Any]:
    joint_mm = np.linalg.norm(candidate - baseline, axis=1) * 1000.0
    base_shape = baseline - baseline[0]
    candidate_shape = candidate - candidate[0]
    shape_joint_mm = np.linalg.norm(candidate_shape - base_shape, axis=1) * 1000.0
    base_normal = palm_normal(baseline)
    candidate_normal = palm_normal(candidate)
    angle: float | None = None
    if base_normal is not None and candidate_normal is not None:
        angle = math.degrees(math.acos(float(np.clip(np.dot(base_normal, candidate_normal), -1.0, 1.0))))
    base_scale = hand_scale(baseline)
    candidate_scale = hand_scale(candidate)
    return {
        "baseline_wrist_ref": baseline[0].tolist(),
        "candidate_wrist_ref": candidate[0].tolist(),
        "wrist_delta_xyz_mm": ((candidate[0] - baseline[0]) * 1000.0).tolist(),
        "wrist_distance_mm": float(joint_mm[0]),
        "shape_difference_mm": float(np.mean(shape_joint_mm[1:])),
        "palm_angle_deg": angle,
        "hand_scale_ratio": None if base_scale <= 1e-12 else float(candidate_scale / base_scale),
        "joint_difference_mm": joint_mm.tolist(),
    }


def _valid_runs(rows: list[dict[str, Any]], key: str) -> Iterable[tuple[int, int]]:
    start: int | None = None
    for index, row in enumerate(rows):
        valid = row.get(key) is not None
        if valid and start is None:
            start = index
        if start is not None and (not valid or index == len(rows) - 1):
            end = index + 1 if valid else index
            yield start, end
            start = None


def add_motion_fields(rows: list[dict[str, Any]], window_seconds: float = 0.5) -> None:
    """Add speed and centered-trend residuals without crossing invalid gaps."""

    radius_ns = max(1, int(window_seconds * 1e9 / 2.0))
    for method in ("baseline", "candidate"):
        wrist_key = f"{method}_wrist_ref"
        speed_key = f"{method}_speed_mps"
        fluctuation_key = f"{method}_fluctuation_mm"
        for row in rows:
            row[speed_key] = None
            row[fluctuation_key] = None
        for start, end in _valid_runs(rows, wrist_key):
            timestamps = np.asarray([rows[i]["timestamp_ns"] for i in range(start, end)], dtype=np.int64)
            points = np.asarray([rows[i][wrist_key] for i in range(start, end)], dtype=np.float64)
            if len(points) >= 2:
                dt = np.diff(timestamps).astype(np.float64) / 1e9
                distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
                for offset, (distance, seconds) in enumerate(zip(distances, dt), start=1):
                    if seconds > 0:
                        rows[start + offset][speed_key] = float(distance / seconds)
            if len(points) >= 3:
                cumulative = np.vstack([np.zeros(3), np.cumsum(points, axis=0)])
                for offset, timestamp in enumerate(timestamps):
                    left = int(np.searchsorted(timestamps, timestamp - radius_ns, side="left"))
                    right = int(np.searchsorted(timestamps, timestamp + radius_ns, side="right"))
                    if right - left < 3:
                        continue
                    trend = (cumulative[right] - cumulative[left]) / (right - left)
                    rows[start + offset][fluctuation_key] = float(
                        np.linalg.norm(points[offset] - trend) * 1000.0
                    )
    for row in rows:
        baseline = row["baseline_fluctuation_mm"]
        candidate = row["candidate_fluctuation_mm"]
        row["fluctuation_difference_mm"] = (
            None if baseline is None or candidate is None else abs(float(candidate) - float(baseline))
        )


def _ordered_unique_rows(
    rows: list[dict[str, Any]],
    *,
    stream_label: str,
) -> tuple[list[dict[str, Any]], list[int]]:
    ordered = sorted(rows, key=lambda row: int(row["timestamp_ns"]))
    timestamps = [int(row["timestamp_ns"]) for row in ordered]
    if any(left == right for left, right in pairwise(timestamps)):
        raise ValueError(f"duplicate timestamps in {stream_label} Stream")
    return ordered, timestamps


def _unmatched_alignment(
    *,
    source_rows: tuple[dict[str, Any], ...] = (),
    timestamp_ns: int,
    failure_reason: str,
    bracket_gap_ms: float | None = None,
) -> _BaselineAlignment:
    source_timestamps = tuple(int(row["timestamp_ns"]) for row in source_rows)
    delta_ms = (
        min(abs(timestamp_ns - source) for source in source_timestamps) / _NS_PER_MS
        if source_timestamps
        else None
    )
    status = (
        str(source_rows[0].get("status"))
        if len(source_rows) == 1 and source_rows[0].get("status") is not None
        else None
    )
    return _BaselineAlignment(
        positions=None,
        status=status,
        method="unmatched",
        source_timestamps_ns=source_timestamps,
        delta_ms=delta_ms,
        bracket_gap_ms=bracket_gap_ms,
        failure_reason=failure_reason,
    )


def _align_baseline(
    timestamp_ns: int,
    baseline_rows: list[dict[str, Any]],
    baseline_timestamps: list[int],
) -> _BaselineAlignment:
    if not baseline_rows:
        return _unmatched_alignment(
            timestamp_ns=timestamp_ns,
            failure_reason="no_baseline_samples",
        )

    insertion = bisect_left(baseline_timestamps, timestamp_ns)
    if insertion < len(baseline_rows) and baseline_timestamps[insertion] == timestamp_ns:
        source_row = baseline_rows[insertion]
        positions = valid_positions(source_row)
        if positions is None:
            return _unmatched_alignment(
                source_rows=(source_row,),
                timestamp_ns=timestamp_ns,
                failure_reason="invalid_exact_sample",
            )
        return _BaselineAlignment(
            positions=positions,
            status="valid",
            method="exact",
            source_timestamps_ns=(timestamp_ns,),
            delta_ms=0.0,
            bracket_gap_ms=None,
            failure_reason=None,
        )

    if insertion == 0 or insertion == len(baseline_rows):
        source_row = baseline_rows[0] if insertion == 0 else baseline_rows[-1]
        source_timestamp = int(source_row["timestamp_ns"])
        delta_ms = abs(timestamp_ns - source_timestamp) / _NS_PER_MS
        positions = valid_positions(source_row)
        if positions is None:
            return _unmatched_alignment(
                source_rows=(source_row,),
                timestamp_ns=timestamp_ns,
                failure_reason="invalid_bracket",
            )
        if delta_ms > MAX_NEAREST_DELTA_MS:
            return _unmatched_alignment(
                source_rows=(source_row,),
                timestamp_ns=timestamp_ns,
                failure_reason="nearest_too_far",
            )
        return _BaselineAlignment(
            positions=positions,
            status="valid",
            method="nearest",
            source_timestamps_ns=(source_timestamp,),
            delta_ms=delta_ms,
            bracket_gap_ms=None,
            failure_reason=None,
        )

    lower_row = baseline_rows[insertion - 1]
    upper_row = baseline_rows[insertion]
    lower_timestamp = baseline_timestamps[insertion - 1]
    upper_timestamp = baseline_timestamps[insertion]
    bracket_gap_ms = (upper_timestamp - lower_timestamp) / _NS_PER_MS
    lower = valid_positions(lower_row)
    upper = valid_positions(upper_row)
    if lower is None or upper is None:
        return _unmatched_alignment(
            source_rows=(lower_row, upper_row),
            timestamp_ns=timestamp_ns,
            failure_reason="invalid_bracket",
            bracket_gap_ms=bracket_gap_ms,
        )
    if bracket_gap_ms > MAX_INTERPOLATION_GAP_MS:
        return _unmatched_alignment(
            source_rows=(lower_row, upper_row),
            timestamp_ns=timestamp_ns,
            failure_reason="bracket_gap_exceeded",
            bracket_gap_ms=bracket_gap_ms,
        )
    weight = (timestamp_ns - lower_timestamp) / (upper_timestamp - lower_timestamp)
    positions = lower + weight * (upper - lower)
    return _BaselineAlignment(
        positions=positions,
        status="valid",
        method="interpolated",
        source_timestamps_ns=(lower_timestamp, upper_timestamp),
        delta_ms=(
            min(timestamp_ns - lower_timestamp, upper_timestamp - timestamp_ns)
            / _NS_PER_MS
        ),
        bracket_gap_ms=bracket_gap_ms,
        failure_reason=None,
    )


def compare_rows(
    *,
    trajectory_index: int,
    trajectory_id: str,
    side: str,
    baseline_stream_id: str,
    candidate_stream_id: str,
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    audit_by_timestamp: dict[int, dict[str, Any]] | None = None,
    motion_window_seconds: float = 0.5,
) -> list[dict[str, Any]]:
    ordered_baseline, baseline_timestamps = _ordered_unique_rows(
        baseline_rows,
        stream_label="baseline",
    )
    ordered_candidate, candidate_timestamps = _ordered_unique_rows(
        candidate_rows,
        stream_label="candidate",
    )
    result: list[dict[str, Any]] = []
    for frame_index, (timestamp, candidate_row) in enumerate(
        zip(candidate_timestamps, ordered_candidate)
    ):
        alignment = _align_baseline(timestamp, ordered_baseline, baseline_timestamps)
        baseline = alignment.positions
        candidate = valid_positions(candidate_row)
        if baseline is not None and candidate is not None:
            coverage = "both_valid"
        elif baseline is not None:
            coverage = "only_baseline"
        elif candidate is not None:
            coverage = "only_candidate"
        else:
            coverage = "neither"
        audit = (audit_by_timestamp or {}).get(timestamp, {})
        row: dict[str, Any] = {
            "trajectory_index": trajectory_index,
            "trajectory_id": trajectory_id,
            "side": side,
            "frame_index": frame_index,
            "timestamp_ns": timestamp,
            "baseline_stream_id": baseline_stream_id,
            "candidate_stream_id": candidate_stream_id,
            "baseline_status": alignment.status,
            "candidate_status": candidate_row.get("status"),
            "candidate_kind": audit.get("kind"),
            "epoch_id": audit.get("epoch_id"),
            "coverage_state": coverage,
            "alignment_method": alignment.method,
            "alignment_source_timestamps_ns": list(alignment.source_timestamps_ns),
            "alignment_delta_ms": alignment.delta_ms,
            "alignment_bracket_gap_ms": alignment.bracket_gap_ms,
            "alignment_failure_reason": alignment.failure_reason,
            "baseline_positions_ref": None if baseline is None else baseline.tolist(),
            "candidate_positions_ref": None if candidate is None else candidate.tolist(),
            "baseline_wrist_ref": None if baseline is None else baseline[0].tolist(),
            "candidate_wrist_ref": None if candidate is None else candidate[0].tolist(),
            "wrist_delta_xyz_mm": None,
            "wrist_distance_mm": None,
            "shape_difference_mm": None,
            "palm_angle_deg": None,
            "hand_scale_ratio": None,
            "joint_difference_mm": None,
        }
        if baseline is not None and candidate is not None:
            row.update(direct_differences(baseline, candidate))
        result.append(row)
    add_motion_fields(result, window_seconds=motion_window_seconds)
    return result


def distribution(values: Iterable[Any]) -> dict[str, float | int | None]:
    array = np.asarray([float(value) for value in values if value is not None and math.isfinite(float(value))])
    if not len(array):
        return {"count": 0, "min": None, "p05": None, "p50": None, "p90": None,
                "p95": None, "p99": None, "max": None, "mean": None}
    quantiles = np.quantile(array, [0.05, 0.5, 0.9, 0.95, 0.99])
    return {
        "count": len(array),
        "min": float(np.min(array)),
        "p05": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "p95": float(quantiles[3]),
        "p99": float(quantiles[4]),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    # Keep these maps structurally stable even when a count is zero. Besides
    # making the JSON easier to consume, this avoids empty/different Arrow
    # struct schemas across trajectory-side rows in trajectory_summary.parquet.
    coverage = {key: 0 for key in _COVERAGE_STATES}
    kinds: dict[str, int] = {}
    alignment_methods = {key: 0 for key in _ALIGNMENT_METHODS}
    candidate_valid_alignment_methods = {key: 0 for key in _ALIGNMENT_METHODS}
    candidate_valid_failure_reasons = {
        key: 0 for key in _ALIGNMENT_FAILURE_REASONS
    }
    candidate_valid_rows: list[dict[str, Any]] = []
    comparable_rows: list[dict[str, Any]] = []
    for row in rows:
        coverage[str(row["coverage_state"])] = coverage.get(str(row["coverage_state"]), 0) + 1
        kind = str(row.get("candidate_kind") or row.get("candidate_status") or "unknown")
        kinds[kind] = kinds.get(kind, 0) + 1
        method = str(row.get("alignment_method") or "unmatched")
        alignment_methods[method] = alignment_methods.get(method, 0) + 1
        if row.get("candidate_wrist_ref") is not None:
            candidate_valid_rows.append(row)
            candidate_valid_alignment_methods[method] = (
                candidate_valid_alignment_methods.get(method, 0) + 1
            )
            failure_reason = row.get("alignment_failure_reason")
            if failure_reason is not None:
                reason = str(failure_reason)
                candidate_valid_failure_reasons[reason] = (
                    candidate_valid_failure_reasons.get(reason, 0) + 1
                )
            if row.get("baseline_wrist_ref") is not None:
                comparable_rows.append(row)
    fields = (
        "wrist_distance_mm", "shape_difference_mm", "palm_angle_deg",
        "hand_scale_ratio", "baseline_speed_mps", "candidate_speed_mps",
        "baseline_fluctuation_mm", "candidate_fluctuation_mm",
        "fluctuation_difference_mm",
    )
    joint_values = [[] for _ in range(21)]
    for row in rows:
        values = row.get("joint_difference_mm")
        if values is not None:
            for index, value in enumerate(values):
                joint_values[index].append(value)
    return {
        "sample_count": len(rows),
        "candidate_valid_count": len(candidate_valid_rows),
        "comparable_count": len(comparable_rows),
        "coverage": coverage,
        "candidate_kind": kinds,
        "alignment_method": alignment_methods,
        "alignment_method_candidate_valid": candidate_valid_alignment_methods,
        "alignment_failure_reason_candidate_valid": candidate_valid_failure_reasons,
        "metrics": {
            **{field: distribution(row.get(field) for row in rows) for field in fields},
            "alignment_delta_ms": distribution(
                row.get("alignment_delta_ms") for row in comparable_rows
            ),
            "alignment_bracket_gap_ms": distribution(
                row.get("alignment_bracket_gap_ms") for row in comparable_rows
            ),
        },
        "joint_difference_mm": [distribution(values) for values in joint_values],
    }
