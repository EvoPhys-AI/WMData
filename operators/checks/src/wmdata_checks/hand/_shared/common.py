"""Shared configuration, evidence records and continuous landmark segments."""
from __future__ import annotations

import math
import numpy as np

from wmdata_qc_review.common import LANDMARK_SCHEMA


DEFAULTS = {
    "max_continuity_gap_ms": 100.0,
    "bone_length_jump_absolute_m": 0.01,
    "bone_length_jump_relative": 0.20,
    "bone_min_length_m": 0.0001,
    "motion_min_displacement_m": 0.02,
    "motion_speed_warning_mps": 2.0,
    "motion_fastgarland_speed_warning_mps": 1.5,
    "motion_baseline_mad_multiplier": 6.0,
    "motion_context_window_ms": 250.0,
    "motion_min_baseline_edges": 4,
    "wrist_landmark_origin_error_m": 0.02,
}

def settings(policy, stream):
    rule = {**DEFAULTS, **policy["hand"]}
    rule.update(rule.get("stream_overrides", {}).get(str(stream["stream_id"]), {}))
    for key in DEFAULTS:
        value = rule[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"hand.{key} must be finite and positive")
    count = rule["motion_min_baseline_edges"]
    if type(count) is not int or count < 2:
        raise ValueError("motion_min_baseline_edges must be an integer >= 2")
    return rule


def result(streams, timestamp, operator, label, reason, metrics=None, thresholds=None, start=None):
    return {
        "operator_id": operator, "operator_version": "2",
        "timestamp_ns": int(timestamp),
        "start_timestamp_ns": int(timestamp if start is None else start),
        "end_timestamp_ns": int(timestamp), "side": streams[0].get("side"),
        "input_stream_ids": [s["stream_id"] for s in streams],
        "provenance_ids": [s.get("provenance_id") for s in streams],
        "label": "unknown" if label is None else ("true" if label else "false"),
        "reason_code": reason, "metrics": metrics or {}, "thresholds": thresholds or {},
        "review_status": "pending" if label else "not_requested", "review_conclusion": None,
    }


def valid_points(sample, schema=LANDMARK_SCHEMA):
    """Numerical completeness is not a claim of visibility or tracking accuracy."""
    points = sample.points_ref
    return (schema == LANDMARK_SCHEMA and sample.status == "valid" and points is not None
            and points.shape == (21, 3) and np.isfinite(points).all())


def segment_ids(profile, rule):
    """Continuous valid landmarks only; no bridging missing rows or clock gaps."""
    samples, rows = profile["geometry"], profile["rows"]
    if len(samples) != len(rows):
        raise ValueError("geometry and source rows must have identical lengths")
    times = [s.timestamp_ns for s in samples]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("hand timestamps must be unique and strictly increasing")
    starts = set(rule.get("segment_start_timestamps_ns", []))
    ids, group = [], -1
    for i, sample in enumerate(samples):
        if not valid_points(sample, profile["stream"]["schema_id"]):
            ids.append(None)
            continue
        if (i == 0 or ids[i - 1] is None
                or times[i] - times[i - 1] > rule["max_continuity_gap_ms"] * 1e6
                or rows[i].get("segment_id") != rows[i - 1].get("segment_id")
                or times[i] in starts):
            group += 1
        ids.append(group)
    return ids
