#!/usr/bin/env python3
"""Scan a published WMData Core 1.0 package for human-review candidates.

The standard validator remains authoritative for conformance. This scanner is
a read-only, post-conversion QC View whose thresholds come from an explicit
policy. It never reads raw/source/converter paths and never writes into the
immutable Dataset Root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from wmdata_standard.contracts import registered_schemas
from wmdata_standard.validator import validate_dataset

try:
    from . import POLICY_SCHEMA, REPORT_SCHEMA
    from .common import (
        CALIBRATION_MODELS,
        CAMERA_POSE_SCHEMA,
        HAND_CONTENT_TYPES,
        JOINT_POSES_SCHEMA,
        LANDMARK_SCHEMA,
        MANO_SCHEMAS,
        RGB_SCHEMA,
        WRIST_SCHEMA,
        PackageReader,
        active_indices,
        calibration_samples,
        contiguous_runs,
        ensure_output_outside_dataset,
        hand_geometry_samples,
        nearest_indices,
        pose9_to_matrix,
        project_camera_points,
        transform_reference_to_camera,
    )
except ImportError:  # direct script execution
    from __init__ import POLICY_SCHEMA, REPORT_SCHEMA
    from common import (
        CALIBRATION_MODELS,
        CAMERA_POSE_SCHEMA,
        HAND_CONTENT_TYPES,
        JOINT_POSES_SCHEMA,
        LANDMARK_SCHEMA,
        MANO_SCHEMAS,
        RGB_SCHEMA,
        WRIST_SCHEMA,
        PackageReader,
        active_indices,
        calibration_samples,
        contiguous_runs,
        ensure_output_outside_dataset,
        hand_geometry_samples,
        nearest_indices,
        pose9_to_matrix,
        project_camera_points,
        transform_reference_to_camera,
    )


DEFAULT_POLICY = Path(__file__).with_name("policy.default.json")
SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def numeric_stats(values: Sequence[float] | np.ndarray, scale: float = 1.0) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64) * scale
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0, "min": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "count": int(len(array)),
        "min": float(np.min(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(np.max(array)),
    }


def load_policy(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.expanduser().resolve(strict=True).read_bytes()
    policy = json.loads(raw)
    if policy.get("policy_schema") != POLICY_SCHEMA:
        raise ValueError(f"policy_schema must equal {POLICY_SCHEMA!r}")
    required = {"rgb_gap", "camera_pose", "hand", "video", "review"}
    missing = sorted(required - set(policy))
    if missing:
        raise ValueError("QC policy is missing sections: " + ", ".join(missing))
    return policy, "sha256:" + hashlib.sha256(raw).hexdigest()


def nominal_interval_ns(timestamps: np.ndarray) -> int | None:
    differences = np.diff(np.asarray(timestamps, dtype=np.int64))
    positive = differences[differences > 0]
    return int(round(float(np.median(positive)))) if len(positive) else None


def angular_step_degrees(left: np.ndarray, right: np.ndarray) -> float:
    cosine = (float(np.trace(left.T @ right)) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def make_event(
    event_type: str,
    severity: str,
    timestamp_ns: int,
    message_zh: str,
    *,
    metrics: dict[str, Any],
    stream_ids: Sequence[str],
    policy_rule: str,
    rgb_stream_id: str | None = None,
    frame_index: int | None = None,
    context_frames: int = 45,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "event_type": event_type,
        "severity": severity,
        "timestamp_ns": int(timestamp_ns),
        "message_zh": message_zh,
        "metrics": metrics,
        "stream_ids": list(stream_ids),
        "policy_rule": policy_rule,
    }
    if rgb_stream_id is not None:
        result["rgb_stream_id"] = rgb_stream_id
    if frame_index is not None:
        result["frame_index"] = int(frame_index)
        result["review_frame_start"] = max(0, int(frame_index) - context_frames)
        result["review_frame_end"] = int(frame_index) + context_frames
    return result


def cap_events(events: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
    for item in events:
        groups[(item["event_type"], tuple(item["stream_ids"]))].append(item)
    kept: list[dict[str, Any]] = []
    for items in groups.values():
        items.sort(key=lambda item: (
            SEVERITY_ORDER[item["severity"]],
            -float(item.get("metrics", {}).get("score", 0.0)),
            int(item["timestamp_ns"]),
        ))
        kept.extend(items[:limit])
    return sorted(kept, key=lambda item: (int(item["timestamp_ns"]), SEVERITY_ORDER[item["severity"]]))


def scan_rgb_stream(reader: PackageReader, stream: dict[str, Any], policy: dict[str, Any], context_frames: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    stream_id = str(stream["stream_id"])
    rows = reader.rgb_metadata(stream_id)
    rows.sort(key=lambda row: int(row["frame_index"]))
    timestamps = np.asarray([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    frame_indices = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)
    nominal = nominal_interval_ns(timestamps)
    rule = policy["rgb_gap"]
    warning_threshold = None if nominal is None else max(int(round(float(rule["warning_floor_ms"]) * 1e6)), int(round(float(rule["warning_factor"]) * nominal)))
    error_threshold = None if nominal is None else max(int(round(float(rule["error_floor_ms"]) * 1e6)), int(round(float(rule["error_factor"]) * nominal)))
    events: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    if nominal is not None:
        for pair, delta in enumerate(np.diff(timestamps)):
            severity = "error" if error_threshold is not None and delta > error_threshold else (
                "warning" if warning_threshold is not None and delta > warning_threshold else None
            )
            if severity is None:
                continue
            detail = {
                "frame_before": int(frame_indices[pair]),
                "frame_after": int(frame_indices[pair + 1]),
                "delta_ns": int(delta),
                "nominal_interval_ns": nominal,
                "warning_threshold_ns": warning_threshold,
                "error_threshold_ns": error_threshold,
            }
            gaps.append({**detail, "severity": severity})
            events.append(make_event(
                "rgb_capture_gap", severity, int(timestamps[pair + 1]),
                "RGB 真实采集时间轴存在异常间隔",
                metrics={**detail, "score": float(delta / max(1, nominal))},
                stream_ids=[stream_id], policy_rule="rgb_gap",
                rgb_stream_id=stream_id, frame_index=int(frame_indices[pair + 1]),
                context_frames=context_frames,
            ))
    return {
        "stream_id": stream_id,
        "schema_id": stream["schema_id"],
        "camera_frame_id": stream.get("camera_frame_id"),
        "pixel_domain_id": stream.get("pixel_domain_id"),
        "timestamp_origin": stream.get("timestamp_origin"),
        "sample_count": len(rows),
        "timestamp_start_ns": int(timestamps[0]),
        "timestamp_end_ns": int(timestamps[-1]),
        "nominal_interval_ns": nominal,
        "delta_ms": numeric_stats(np.diff(timestamps), 1e-6),
        "capture_gaps": gaps,
    }, events, rows


def scan_pose_stream(reader: PackageReader, stream: dict[str, Any], policy: dict[str, Any], context_frames: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], tuple[np.ndarray | None, ...]]:
    stream_id = str(stream["stream_id"])
    rows = reader.component(stream_id, "camera_pose").to_pylist()
    rows.sort(key=lambda row: int(row["timestamp_ns"]))
    timestamps = np.asarray([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    statuses = np.asarray([str(row["status"]) for row in rows], dtype=object)
    transforms: list[np.ndarray | None] = []
    for row in rows:
        try:
            transform = pose9_to_matrix(row["pose9"]) if row["status"] == "valid" else None
        except (KeyError, TypeError, ValueError):
            transform = None
        transforms.append(transform)
    translation_speed = np.full(max(0, len(rows) - 1), np.nan, dtype=np.float64)
    rotation_speed = np.full_like(translation_speed, np.nan)
    events: list[dict[str, Any]] = []
    rule = policy["camera_pose"]
    for pair in range(len(rows) - 1):
        delta_ns = int(timestamps[pair + 1] - timestamps[pair])
        if delta_ns <= 0 or transforms[pair] is None or transforms[pair + 1] is None:
            continue
        delta_seconds = delta_ns / 1e9
        left, right = transforms[pair], transforms[pair + 1]
        translation_speed[pair] = float(np.linalg.norm(right[:3, 3] - left[:3, 3]) / delta_seconds)
        rotation_speed[pair] = angular_step_degrees(left[:3, :3], right[:3, :3]) / delta_seconds
        if translation_speed[pair] > float(rule["translation_speed_warning_mps"]) or rotation_speed[pair] > float(rule["rotation_speed_warning_dps"]):
            events.append(make_event(
                "camera_pose_motion_outlier", "warning", int(timestamps[pair + 1]),
                "相机位姿运动超过人工复查阈值",
                metrics={
                    "translation_speed_mps": translation_speed[pair],
                    "rotation_speed_dps": rotation_speed[pair],
                    "score": max(translation_speed[pair] / float(rule["translation_speed_warning_mps"]), rotation_speed[pair] / float(rule["rotation_speed_warning_dps"])),
                },
                stream_ids=[stream_id], policy_rule="camera_pose", context_frames=context_frames,
            ))
    invalid_runs = [{
        "sample_start": start,
        "sample_end": end,
        "timestamp_start_ns": int(timestamps[start]),
        "timestamp_end_ns": int(timestamps[end]),
        "sample_count": end - start + 1,
    } for start, end in contiguous_runs(statuses != "valid")]
    return {
        "stream_id": stream_id,
        "schema_id": stream["schema_id"],
        "camera_frame_id": stream.get("camera_frame_id"),
        "timestamp_origin": stream.get("timestamp_origin"),
        "sample_count": len(rows),
        "invalid_runs": invalid_runs,
        "translation_speed_mps": numeric_stats(translation_speed),
        "rotation_speed_dps": numeric_stats(rotation_speed),
    }, events, rows, tuple(transforms)


def scan_pose_sync(rgb: dict[str, Any], pose: dict[str, Any], policy: dict[str, Any], context_frames: int) -> list[dict[str, Any]]:
    rgb_ts = np.asarray([int(row["timestamp_ns"]) for row in rgb["rows"]], dtype=np.int64)
    pose_ts = np.asarray([int(row["timestamp_ns"]) for row in pose["rows"]], dtype=np.int64)
    nominal = rgb["summary"]["nominal_interval_ns"]
    if not len(rgb_ts) or not len(pose_ts) or nominal is None:
        return []
    nearest = nearest_indices(pose_ts, rgb_ts)
    delta = pose_ts[nearest] - rgb_ts
    threshold = int(round(float(policy["camera_pose"]["sync_error_nominal_frame_factor"]) * nominal))
    result: list[dict[str, Any]] = []
    for start, end in contiguous_runs(np.abs(delta) > threshold):
        worst = start + int(np.argmax(np.abs(delta[start:end + 1])))
        result.append(make_event(
            "camera_pose_sync", "error", int(rgb_ts[worst]),
            "最近相机位姿与 RGB 相差超过一个正常帧间隔",
            metrics={
                "signed_delta_ns": int(delta[worst]),
                "absolute_delta_ns": int(abs(delta[worst])),
                "threshold_ns": threshold,
                "run_frame_start": start,
                "run_frame_end": end,
                "score": float(abs(delta[worst]) / max(1, threshold)),
            },
            stream_ids=[rgb["summary"]["stream_id"], pose["summary"]["stream_id"]],
            policy_rule="camera_pose.sync_error_nominal_frame_factor",
            rgb_stream_id=rgb["summary"]["stream_id"], frame_index=worst,
            context_frames=context_frames,
        ))
    return result


def scan_calibration_stream(reader: PackageReader, stream: dict[str, Any]) -> dict[str, Any]:
    stream_id = str(stream["stream_id"])
    rows = reader.component(stream_id, "camera_calibration").to_pylist()
    samples = calibration_samples(str(stream["schema_id"]), rows)
    return {
        "summary": {
            "stream_id": stream_id,
            "schema_id": stream["schema_id"],
            "camera_frame_id": stream.get("camera_frame_id"),
            "pixel_domain_id": stream.get("pixel_domain_id"),
            "timestamp_origin": stream.get("timestamp_origin"),
            "sample_count": len(samples),
            "valid_sample_count": sum(sample.status == "valid" for sample in samples),
            "image_sizes": sorted({(sample.width, sample.height) for sample in samples}),
        },
        "stream": stream, "rows": rows, "samples": samples,
    }


def missing_intervals(rgb_rows: Sequence[dict[str, Any]], hand_timestamps: np.ndarray, hand_valid: np.ndarray, max_delta_ns: int) -> list[dict[str, Any]]:
    rgb_ts = np.asarray([int(row["timestamp_ns"]) for row in rgb_rows], dtype=np.int64)
    if not len(rgb_ts):
        return []
    active = np.zeros(len(rgb_ts), dtype=bool)
    if len(hand_timestamps):
        nearest = nearest_indices(hand_timestamps, rgb_ts)
        active = (np.abs(hand_timestamps[nearest] - rgb_ts) <= max_delta_ns) & hand_valid[nearest]
    nominal = nominal_interval_ns(rgb_ts) or 0
    result = []
    for start, end in contiguous_runs(active, value=False):
        end_exclusive = int(rgb_ts[end + 1]) if end + 1 < len(rgb_ts) else int(rgb_ts[end]) + nominal
        result.append({
            "frame_start": start, "frame_end": end, "frame_count": end - start + 1,
            "timestamp_start_ns": int(rgb_ts[start]), "timestamp_end_ns": int(rgb_ts[end]),
            "duration_ns": max(0, end_exclusive - int(rgb_ts[start])),
        })
    return result


def scan_hand_stream(reader: PackageReader, stream: dict[str, Any], rgb_profiles: Sequence[dict[str, Any]], policy: dict[str, Any], context_frames: int) -> tuple[dict[str, Any], list[dict[str, Any]], tuple[Any, ...], list[dict[str, Any]]]:
    stream_id = str(stream["stream_id"])
    schema_id = str(stream["schema_id"])
    rows = reader.component(stream_id, HAND_CONTENT_TYPES[schema_id]).to_pylist()
    geometry = hand_geometry_samples(schema_id, rows)
    timestamps = np.asarray([sample.timestamp_ns for sample in geometry], dtype=np.int64)
    valid = np.asarray([sample.status == "valid" and sample.points_ref is not None for sample in geometry], dtype=bool)
    root_speed = np.full(max(0, len(geometry) - 1), np.nan, dtype=np.float64)
    non_root_speed = np.full_like(root_speed, np.nan)
    events: list[dict[str, Any]] = []
    rule = policy["hand"]
    for pair in range(len(geometry) - 1):
        delta_ns = int(timestamps[pair + 1] - timestamps[pair])
        left, right = geometry[pair], geometry[pair + 1]
        if delta_ns <= 0 or not valid[pair] or not valid[pair + 1] or left.points_ref.shape != right.points_ref.shape:
            continue
        speeds = np.linalg.norm(right.points_ref - left.points_ref, axis=1) / (delta_ns / 1e9)
        root_speed[pair] = float(speeds[0])
        if len(speeds) > 1:
            non_root_speed[pair] = float(np.max(speeds[1:]))
        if root_speed[pair] > float(rule["root_speed_error_mps"]):
            events.append(make_event(
                "hand_root_motion_outlier", "error", int(timestamps[pair + 1]),
                "手部根点在参考系 R 中的速度超过红牌阈值",
                metrics={"speed_mps": root_speed[pair], "threshold_mps": float(rule["root_speed_error_mps"]), "schema_id": schema_id, "score": root_speed[pair] / float(rule["root_speed_error_mps"])},
                stream_ids=[stream_id], policy_rule="hand.root_speed_error_mps", context_frames=context_frames,
            ))
        if len(speeds) > 1 and non_root_speed[pair] > float(rule["non_root_point_speed_warning_mps"]):
            events.append(make_event(
                "hand_non_root_motion_outlier", "warning", int(timestamps[pair + 1]),
                "非根手点速度超过黄牌阈值",
                metrics={"speed_mps": non_root_speed[pair], "threshold_mps": float(rule["non_root_point_speed_warning_mps"]), "schema_id": schema_id, "score": non_root_speed[pair] / float(rule["non_root_point_speed_warning_mps"])},
                stream_ids=[stream_id], policy_rule="hand.non_root_point_speed_warning_mps", context_frames=context_frames,
            ))
    max_delta_ns = int(round(float(rule["nearest_display_limit_ms"]) * 1e6))
    coverage = {rgb["summary"]["stream_id"]: missing_intervals(rgb["rows"], timestamps, valid, max_delta_ns) for rgb in rgb_profiles}
    return {
        "stream_id": stream_id,
        "schema_id": schema_id,
        "side": stream.get("side"),
        "timestamp_origin": stream.get("timestamp_origin"),
        "sample_count": len(rows),
        "valid_sample_count": int(np.count_nonzero(valid)),
        "root_speed_mps": numeric_stats(root_speed),
        "non_root_point_speed_mps": numeric_stats(non_root_speed),
        "missing_on_rgb_timeline": coverage,
        "render_capability": "direct_3d_skeleton" if schema_id in {LANDMARK_SCHEMA, JOINT_POSES_SCHEMA} else "direct_root_pose_only",
        "mano_mesh_not_synthesized": schema_id in MANO_SCHEMAS,
    }, events, geometry, rows


def wrist_landmark_policy_checks(hand_profiles: Sequence[dict[str, Any]], policy: dict[str, Any], context_frames: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    if not bool(policy["hand"]["require_wrist_landmarks_exact_sync"]):
        return checks, events
    for side in ("left", "right"):
        landmarks = [item for item in hand_profiles if item["stream"].get("side") == side and item["stream"]["schema_id"] == LANDMARK_SCHEMA]
        wrists = [item for item in hand_profiles if item["stream"].get("side") == side and item["stream"]["schema_id"] == WRIST_SCHEMA]
        if not landmarks and not wrists:
            continue
        check: dict[str, Any] = {
            "side": side, "policy_rule": "hand.require_wrist_landmarks_exact_sync",
            "landmark_stream_ids": [item["stream"]["stream_id"] for item in landmarks],
            "wrist_stream_ids": [item["stream"]["stream_id"] for item in wrists],
        }
        if len(landmarks) != 1 or len(wrists) != 1:
            check.update({"evaluated": False, "reason": "policy needs exactly one landmarks21 and one wrist_pose Stream for the side"})
            checks.append(check)
            continue
        landmark, wrist = landmarks[0], wrists[0]
        landmark_ts = np.asarray([int(row["timestamp_ns"]) for row in landmark["rows"]], dtype=np.int64)
        wrist_ts = np.asarray([int(row["timestamp_ns"]) for row in wrist["rows"]], dtype=np.int64)
        landmark_status = [str(row["status"]) for row in landmark["rows"]]
        wrist_status = [str(row["status"]) for row in wrist["rows"]]
        exact = np.array_equal(landmark_ts, wrist_ts) and landmark_status == wrist_status
        check.update({"evaluated": True, "exact": exact})
        checks.append(check)
        if not exact:
            timestamp = int(landmark_ts[0]) if len(landmark_ts) else (int(wrist_ts[0]) if len(wrist_ts) else 0)
            events.append(make_event(
                "wrist_landmarks_policy_mismatch", "error", timestamp,
                "腕位姿与 landmarks21 不满足当前质检策略要求的逐样本同步",
                metrics={"landmark_sample_count": len(landmark_ts), "wrist_sample_count": len(wrist_ts), "standard_contract": "independent asynchronous Streams; this is a QC policy, not Core conformance", "score": 1.0},
                stream_ids=[str(landmark["stream"]["stream_id"]), str(wrist["stream"]["stream_id"])],
                policy_rule="hand.require_wrist_landmarks_exact_sync", context_frames=context_frames,
            ))
            continue
        origin_threshold = float(policy["hand"]["wrist_landmark_origin_error_m"])
        cosine_threshold = float(policy["hand"]["wrist_palm_direction_min_cosine"])
        for index, (landmark_sample, wrist_sample) in enumerate(zip(landmark["geometry"], wrist["geometry"])):
            if landmark_sample.points_ref is None or wrist_sample.root_pose_ref is None:
                continue
            points = landmark_sample.points_ref
            wrist_transform = wrist_sample.root_pose_ref
            origin_error = float(np.linalg.norm(wrist_transform[:3, 3] - points[0]))
            if origin_error > origin_threshold:
                events.append(make_event(
                    "wrist_pose_origin_mismatch", "error", landmark_sample.timestamp_ns,
                    "腕位姿原点与 landmark 0 距离过大",
                    metrics={"distance_m": origin_error, "threshold_m": origin_threshold, "score": origin_error / origin_threshold},
                    stream_ids=[str(landmark["stream"]["stream_id"]), str(wrist["stream"]["stream_id"])],
                    policy_rule="hand.wrist_landmark_origin_error_m", context_frames=context_frames,
                ))
            palm = np.mean(points[[5, 9, 13, 17]], axis=0)
            expected = palm - points[0]
            norm = float(np.linalg.norm(expected))
            if norm > 1e-12:
                expected /= norm
                cosine = float(np.dot(-wrist_transform[:3, 2], expected))
                if cosine < cosine_threshold:
                    events.append(make_event(
                        "wrist_pose_orientation_mismatch", "warning", landmark_sample.timestamp_ns,
                        "腕坐标系 -Z 与腕点指向掌心的方向不一致",
                        metrics={"cosine": cosine, "minimum_cosine": cosine_threshold, "sample_index": index, "score": cosine_threshold - cosine},
                        stream_ids=[str(landmark["stream"]["stream_id"]), str(wrist["stream"]["stream_id"])],
                        policy_rule="hand.wrist_palm_direction_min_cosine", context_frames=context_frames,
                    ))
    return checks, events


def projection_checks(rgb_profiles: Sequence[dict[str, Any]], pose_profiles: Sequence[dict[str, Any]], calibration_profiles: Sequence[dict[str, Any]], hand_profiles: Sequence[dict[str, Any]], policy: dict[str, Any], context_frames: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    views: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    hand_limit_ns = int(round(float(policy["hand"]["nearest_display_limit_ms"]) * 1e6))
    for rgb in rgb_profiles:
        rgb_summary = rgb["summary"]
        rgb_stream_id = rgb_summary["stream_id"]
        rgb_ts = np.asarray([int(row["timestamp_ns"]) for row in rgb["rows"]], dtype=np.int64)
        poses = [item for item in pose_profiles if item["summary"]["camera_frame_id"] == rgb_summary["camera_frame_id"]]
        calibrations = [item for item in calibration_profiles if item["summary"]["camera_frame_id"] == rgb_summary["camera_frame_id"] and item["summary"]["pixel_domain_id"] == rgb_summary["pixel_domain_id"]]
        if not calibrations:
            views.append({"rgb_stream_id": rgb_stream_id, "pose_stream_ids": [item["summary"]["stream_id"] for item in poses], "calibration_stream_ids": [], "projection_available": False, "reason": "camera_calibration is optional and absent for this RGB pixel domain"})
            continue
        for pose in poses:
            pose_ts = np.asarray([int(row["timestamp_ns"]) for row in pose["rows"]], dtype=np.int64)
            pose_nearest = nearest_indices(pose_ts, rgb_ts)
            for calibration in calibrations:
                calibration_ts = np.asarray([sample.timestamp_ns for sample in calibration["samples"]], dtype=np.int64)
                calibration_active = active_indices(calibration_ts, rgb_ts)
                view_id = ":".join((rgb_stream_id, pose["summary"]["stream_id"], calibration["summary"]["stream_id"]))
                behind_counts: Counter[str] = Counter()
                evaluated_counts: Counter[str] = Counter()
                root_only_depth_stats: dict[str, dict[str, Any]] = {}
                for hand in hand_profiles:
                    hand_ts = np.asarray([sample.timestamp_ns for sample in hand["geometry"]], dtype=np.int64)
                    if not len(hand_ts):
                        continue
                    hand_nearest = nearest_indices(hand_ts, rgb_ts)
                    behind_mask = np.zeros(len(rgb_ts), dtype=bool)
                    minimum_depths: list[float] = []
                    maximum_depths: list[float] = []
                    for frame_index, timestamp in enumerate(rgb_ts):
                        pose_transform = pose["transforms"][int(pose_nearest[frame_index])]
                        calibration_index = int(calibration_active[frame_index])
                        hand_index = int(hand_nearest[frame_index])
                        if pose_transform is None or calibration_index < 0:
                            continue
                        calibration_sample = calibration["samples"][calibration_index]
                        hand_sample = hand["geometry"][hand_index]
                        if calibration_sample.status != "valid" or hand_sample.points_ref is None or hand_sample.status != "valid" or abs(hand_sample.timestamp_ns - int(timestamp)) > hand_limit_ns:
                            continue
                        camera = transform_reference_to_camera(hand_sample.points_ref, pose_transform)
                        pixels, depth = project_camera_points(camera, calibration_sample)
                        evaluated_counts[hand["summary"]["stream_id"]] += 1
                        finite_depth = depth[np.isfinite(depth)]
                        if len(finite_depth):
                            minimum_depths.append(float(np.min(finite_depth)))
                            maximum_depths.append(float(np.max(finite_depth)))
                        # A single wrist/MANO root can cross the optical plane by
                        # millimetres while the rest of the hand remains in front.
                        # The red-card rule therefore applies only to a registered
                        # full point/joint representation.
                        if hand["summary"]["schema_id"] in {LANDMARK_SCHEMA, JOINT_POSES_SCHEMA}:
                            behind_mask[frame_index] = not np.any(np.isfinite(depth) & (depth > 1e-12))
                            # A DS view can include rays behind the optical plane.
                            # Such a hand is not an error if any point projects.
                            if calibration_sample.model == "double_sphere" and np.any(np.isfinite(pixels).all(axis=1)):
                                behind_mask[frame_index] = False
                    if hand["summary"]["schema_id"] == WRIST_SCHEMA or hand[
                        "summary"
                    ]["schema_id"] in MANO_SCHEMAS:
                        root_only_depth_stats[hand["summary"]["stream_id"]] = {
                            "evaluated_frame_count": len(minimum_depths),
                            "minimum_depth_m": min(minimum_depths) if minimum_depths else None,
                            "maximum_depth_m": max(maximum_depths) if maximum_depths else None,
                            "all_nonpositive_rule": "not_applied_to_root_only_representation",
                        }
                    for start, end in contiguous_runs(behind_mask):
                        middle = (start + end) // 2
                        behind_counts[hand["summary"]["stream_id"]] += end - start + 1
                        events.append(make_event(
                            "hand_behind_camera", "error", int(rgb_ts[middle]),
                            f"{hand['summary']['side']} {hand['summary']['schema_id']} 的活动几何全部位于相机非正深度侧",
                            metrics={
                                "view_id": view_id,
                                "hand_side": hand["summary"]["side"],
                                "hand_schema_id": hand["summary"]["schema_id"],
                                "frame_start": start,
                                "frame_end": end,
                                "frame_count": end - start + 1,
                                "score": float(end - start + 1),
                            },
                            stream_ids=[rgb_stream_id, pose["summary"]["stream_id"], calibration["summary"]["stream_id"], hand["summary"]["stream_id"]],
                            policy_rule="projection.positive_depth", rgb_stream_id=rgb_stream_id,
                            frame_index=middle, context_frames=context_frames,
                        ))
                views.append({
                    "view_id": view_id,
                    "rgb_stream_id": rgb_stream_id,
                    "pose_stream_id": pose["summary"]["stream_id"],
                    "calibration_stream_id": calibration["summary"]["stream_id"],
                    "calibration_schema_id": calibration["summary"]["schema_id"],
                    "projection_available": True,
                    "evaluated_frames_by_hand_stream": dict(evaluated_counts),
                    "all_nonpositive_depth_frames_by_hand_stream": dict(behind_counts),
                    "root_only_depth_stats": root_only_depth_stats,
                })
    return views, events


def decode_rgb_stream(reader: PackageReader, rgb: dict[str, Any], calibration_profiles: Sequence[dict[str, Any]], detect_freezes: bool, policy: dict[str, Any], context_frames: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stream_id = rgb["summary"]["stream_id"]
    timestamps = np.asarray([int(row["timestamp_ns"]) for row in rgb["rows"]], dtype=np.int64)
    decoded_indices: list[int] = []
    decoded_sizes: set[tuple[int, int]] = set()
    low_motion_transitions: list[int] = []
    previous_small: np.ndarray | None = None
    previous_index: int | None = None
    for logical_index, frame in reader.iter_video_frames(stream_id):
        decoded_indices.append(logical_index)
        decoded_sizes.add((int(frame.width), int(frame.height)))
        if detect_freezes:
            small = frame.reformat(width=64, height=48, format="gray").to_ndarray().astype(np.int16)
            if previous_small is not None and previous_index is not None and logical_index == previous_index + 1 and small.shape == previous_small.shape and float(np.mean(np.abs(small - previous_small))) < 0.25:
                low_motion_transitions.append(logical_index)
            previous_small = small
            previous_index = logical_index
    summary: dict[str, Any] = {
        "decoded": True,
        "decoded_frame_count": len(decoded_indices),
        "expected_frame_count": len(timestamps),
        "logical_frame_mapping_complete": decoded_indices == list(range(len(timestamps))),
        "decoded_sizes": [list(item) for item in sorted(decoded_sizes)],
        "freeze_detection_evaluated": detect_freezes,
    }
    bound_sizes = {(sample.width, sample.height) for profile in calibration_profiles if profile["summary"]["camera_frame_id"] == rgb["summary"]["camera_frame_id"] and profile["summary"]["pixel_domain_id"] == rgb["summary"]["pixel_domain_id"] for sample in profile["samples"]}
    summary["bound_calibration_sizes"] = [list(item) for item in sorted(bound_sizes)]
    summary["size_matches_bound_calibration"] = decoded_sizes.issubset(bound_sizes) if bound_sizes else None
    events: list[dict[str, Any]] = []
    if detect_freezes and low_motion_transitions:
        mask = np.zeros(len(timestamps), dtype=bool)
        mask[np.asarray(low_motion_transitions, dtype=np.int64)] = True
        minimum_ns = int(round(float(policy["video"]["freeze_min_duration_ms"]) * 1e6))
        ignored = 0
        long_runs = []
        for start_transition, end_transition in contiguous_runs(mask):
            frame_start, frame_end = max(0, start_transition - 1), end_transition
            duration_ns = int(timestamps[frame_end] - timestamps[frame_start])
            if duration_ns < minimum_ns:
                ignored += 1
                continue
            detail = {"frame_start": frame_start, "frame_end": frame_end, "frame_count": frame_end - frame_start + 1, "duration_ns": duration_ns}
            long_runs.append(detail)
            events.append(make_event(
                "video_freeze", "error", int(timestamps[(frame_start + frame_end) // 2]),
                "RGB 内容长时间几乎不变化",
                metrics={**detail, "threshold_ns": minimum_ns, "score": duration_ns / minimum_ns},
                stream_ids=[stream_id], policy_rule="video.freeze_min_duration_ms",
                rgb_stream_id=stream_id, frame_index=(frame_start + frame_end) // 2,
                context_frames=context_frames,
            ))
        summary["short_low_motion_run_count_ignored"] = ignored
        summary["long_freeze_candidates"] = long_runs
    return summary, events


def scan_trajectory(reader: PackageReader, trajectory: dict[str, Any], policy: dict[str, Any], decode_video: bool, detect_freezes: bool) -> dict[str, Any]:
    trajectory_index = int(trajectory["trajectory_index"])
    streams = reader.trajectory_streams(trajectory_index)
    context_frames = int(policy["review"]["context_frames"])
    limit = int(policy["review"]["max_events_per_type_per_stream"])
    events: list[dict[str, Any]] = []

    rgb_profiles = []
    for stream in sorted((row for row in streams if row.get("schema_id") == RGB_SCHEMA), key=lambda row: str(row["stream_id"])):
        summary, found, rows = scan_rgb_stream(reader, stream, policy, context_frames)
        rgb_profiles.append({"stream": stream, "summary": summary, "rows": rows})
        events.extend(found)
    pose_profiles = []
    for stream in sorted((row for row in streams if row.get("schema_id") == CAMERA_POSE_SCHEMA), key=lambda row: str(row["stream_id"])):
        summary, found, rows, transforms = scan_pose_stream(reader, stream, policy, context_frames)
        profile = {"stream": stream, "summary": summary, "rows": rows, "transforms": transforms}
        pose_profiles.append(profile)
        events.extend(found)
    for rgb in rgb_profiles:
        for pose in pose_profiles:
            if rgb["summary"]["camera_frame_id"] == pose["summary"]["camera_frame_id"]:
                events.extend(scan_pose_sync(rgb, pose, policy, context_frames))

    calibration_profiles = [scan_calibration_stream(reader, stream) for stream in sorted((row for row in streams if row.get("schema_id") in CALIBRATION_MODELS), key=lambda row: str(row["stream_id"]))]
    hand_profiles = []
    for stream in sorted((row for row in streams if row.get("schema_id") in HAND_CONTENT_TYPES), key=lambda row: (str(row.get("side")), str(row.get("schema_id")), str(row["stream_id"]))):
        summary, found, geometry, rows = scan_hand_stream(reader, stream, rgb_profiles, policy, context_frames)
        profile = {"stream": stream, "summary": summary, "geometry": geometry, "rows": rows}
        hand_profiles.append(profile)
        events.extend(found)
    wrist_checks, found = wrist_landmark_policy_checks(hand_profiles, policy, context_frames)
    events.extend(found)
    views, found = projection_checks(rgb_profiles, pose_profiles, calibration_profiles, hand_profiles, policy, context_frames)
    events.extend(found)

    video_summaries: dict[str, Any] = {}
    if decode_video:
        for rgb in rgb_profiles:
            summary, found = decode_rgb_stream(reader, rgb, calibration_profiles, detect_freezes, policy, context_frames)
            video_summaries[rgb["summary"]["stream_id"]] = summary
            events.extend(found)
    registered = set(registered_schemas()["schemas"])
    extensions = [{
        "stream_id": stream["stream_id"], "modality": stream["modality"],
        "schema_id": stream["schema_id"],
        "review_behavior": "listed_only_unknown_extension_is_not_interpreted",
    } for stream in streams if stream.get("schema_id") not in registered]
    events = cap_events(events, limit)
    for index, item in enumerate(events):
        item["event_id"] = f"t{trajectory_index:05d}-e{index:04d}"
    outcome = "error" if any(item["severity"] == "error" for item in events) else ("warning" if any(item["severity"] == "warning" for item in events) else "pass")
    return {
        "trajectory_index": trajectory_index,
        "trajectory_id": str(trajectory["trajectory_id"]),
        "published_trajectory_status": trajectory.get("status"),
        "qc_review_outcome": outcome,
        "stream_inventory": dict(sorted(Counter(str(row["schema_id"]) for row in streams).items())),
        "rgb_streams": [item["summary"] for item in rgb_profiles],
        "camera_pose_streams": [item["summary"] for item in pose_profiles],
        "camera_calibration_streams": [item["summary"] for item in calibration_profiles],
        "hand_streams": [item["summary"] for item in hand_profiles],
        "wrist_landmarks_policy_checks": wrist_checks,
        "projection_views": views,
        "video": video_summaries,
        "experimental_extensions": extensions,
        "events": events,
    }


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    ensure_output_outside_dataset(args.dataset_root, args.report)
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {args.report}")
    policy, policy_digest = load_policy(args.policy)
    conformance = validate_dataset(args.dataset_root, deep=args.deep_conformance)
    report: dict[str, Any] = {
        "report_schema": REPORT_SCHEMA,
        "report_kind": "non_normative_post_conversion_quality_review",
        "dataset_root_policy": "published package only; no raw/source/converter inputs",
        "policy": {"policy_id": policy.get("policy_id"), "policy_digest": policy_digest, "values": policy},
        "conformance": conformance.to_dict(),
        "qc_review_outcome": "not_run",
        "trajectories": [],
    }
    if not conformance.ok and not args.allow_nonconformant:
        report["not_run_reason"] = "WMData conformance failed; use --allow-nonconformant only for diagnosis"
        write_report(args.report, report)
        return report
    reader = PackageReader(args.dataset_root)
    selected = reader.trajectories
    if args.trajectory_index is not None:
        selected = [row for row in selected if int(row["trajectory_index"]) == args.trajectory_index]
        if not selected:
            raise ValueError(f"unknown trajectory_index {args.trajectory_index}")
    trajectories = [scan_trajectory(reader, row, policy, args.decode_video, args.detect_freezes) for row in selected]
    outcome = "error" if any(row["qc_review_outcome"] == "error" for row in trajectories) else ("warning" if any(row["qc_review_outcome"] == "warning" for row in trajectories) else "pass")
    report.update({
        "dataset": {key: reader.dataset.get(key) for key in ("wmdata_version", "dataset_id", "dataset_version", "storage_profile")},
        "qc_review_outcome": outcome,
        "trajectory_count": len(trajectories),
        "event_count": sum(len(row["events"]) for row in trajectories),
        "severity_counts": {severity: sum(item["severity"] == severity for row in trajectories for item in row["events"]) for severity in ("error", "warning", "info")},
        "trajectories": trajectories,
        "package_files_read": sorted(reader.files_read),
    })
    write_report(args.report, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--trajectory-index", type=int)
    parser.add_argument("--deep-conformance", action="store_true", help="Run checksum, full payload and full video validation before QC")
    parser.add_argument("--allow-nonconformant", action="store_true", help="Continue only for diagnosis after conformance errors")
    parser.add_argument("--decode-video", action="store_true")
    parser.add_argument("--detect-freezes", action="store_true", help="Decode all RGB and check long low-motion runs; requires --decode-video")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.detect_freezes and not args.decode_video:
        raise ValueError("--detect-freezes requires --decode-video")
    try:
        report = run(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"report": str(args.report), "conformance_ok": report["conformance"]["ok"], "qc_review_outcome": report["qc_review_outcome"], "event_count": report.get("event_count", 0)}, ensure_ascii=False))
    return 0 if report["conformance"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
