#!/usr/bin/env python3
"""Build per-camera, pose-valid WMData plans for PhyStory training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
from scipy.spatial.transform import Rotation, Slerp

from wmtrain.common import RGB_FRAME_LOCATOR
from wmtrain.model.preprocess.wmdata_common import (
    CALIBRATION_SCHEMAS,
    FRAMES_PER_CLIP,
    atomic_json_dump,
    atomic_numpy_savez,
    calibration_vector,
    choose_output_resolution,
    contiguous_true_ranges,
    letterbox_transform,
    model_timestamps_ns,
    nearest_indices,
    pose9_to_matrix,
    training_contract,
    usable_model_frame_count,
)
from wmtrain.model.preprocess.wmdata_reader import WMDataPackage, resolve_package_roots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wmdata-root", type=Path, action="append", default=[])
    parser.add_argument("--package-list", type=Path)
    parser.add_argument("--plan-root", type=Path, required=True)
    parser.add_argument("--package-index", type=int, action="append")
    parser.add_argument("--max-packages", type=int)
    parser.add_argument("--sequence-index", type=int, action="append")
    parser.add_argument("--rgb-stream-id", action="append", default=[])
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--max-model-frames", type=int)
    parser.add_argument("--max-pose-gap-ms", type=float)
    parser.add_argument("--max-hand-distance-ms", type=float, default=100.0)
    parser.add_argument("--missing-hand-policy", choices=("allow", "reject"), default="allow")
    return parser.parse_args()


def valid_rows(table: pa.Table, payload_field: str) -> list[dict]:
    return [
        row for row in table.to_pylist()
        if row["status"] == "valid" and row[payload_field] is not None
    ]


def interpolate_camera_poses(
    rows: list[dict],
    query_timestamps: np.ndarray,
    max_gap_ns: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    ordered = sorted(rows, key=lambda row: int(row["timestamp_ns"]))
    valid = [row for row in ordered if row["status"] == "valid" and row["pose9"] is not None]
    if len(valid) < 2:
        raise ValueError("Camera pose stream has fewer than two valid observations")
    timestamps = np.asarray([row["timestamp_ns"] for row in valid], dtype=np.int64)
    matrices = np.stack([pose9_to_matrix(row["pose9"]) for row in valid])
    timestamps, unique_positions = np.unique(timestamps, return_index=True)
    matrices = matrices[unique_positions]
    fail_timestamps = np.asarray(
        [row["timestamp_ns"] for row in ordered if row["status"] == "fail"],
        dtype=np.int64,
    )

    raw_right = np.searchsorted(timestamps, query_timestamps, side="left")
    exact = (raw_right < len(timestamps)) & (
        timestamps[np.clip(raw_right, 0, len(timestamps) - 1)] == query_timestamps
    )
    right = np.clip(raw_right, 1, len(timestamps) - 1)
    left = right - 1
    covered = (query_timestamps >= timestamps[0]) & (query_timestamps <= timestamps[-1])
    interpolation_valid = covered.copy()
    if max_gap_ns is not None:
        interpolation_valid &= exact | ((timestamps[right] - timestamps[left]) <= max_gap_ns)
    if len(fail_timestamps):
        failures_after_left = np.searchsorted(fail_timestamps, timestamps[left], side="right")
        failures_before_right = np.searchsorted(fail_timestamps, timestamps[right], side="left")
        interpolation_valid &= exact | (failures_before_right == failures_after_left)

    seconds = (timestamps - timestamps[0]).astype(np.float64) / 1e9
    clipped_queries = np.clip(query_timestamps, timestamps[0], timestamps[-1])
    query_seconds = (clipped_queries - timestamps[0]).astype(np.float64) / 1e9
    rotations = Slerp(seconds, Rotation.from_matrix(matrices[:, :3, :3]))(
        query_seconds
    ).as_matrix()
    translations = np.stack(
        [np.interp(query_seconds, seconds, matrices[:, axis, 3]) for axis in range(3)],
        axis=1,
    )
    output = np.repeat(np.eye(4, dtype=np.float64)[None], len(query_timestamps), axis=0)
    output[:, :3, :3] = rotations
    output[:, :3, 3] = translations
    return output.astype(np.float32), interpolation_valid


def align_hand_stream(
    table: pa.Table,
    query_timestamps: np.ndarray,
    max_distance_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Match the original timeline, including failed observations. Filtering first
    # would replace an explicitly invalid hand with a nearby valid observation.
    rows = table.to_pylist()
    output = np.full((len(query_timestamps), 21, 3), np.nan, dtype=np.float32)
    valid = np.zeros(len(query_timestamps), dtype=np.bool_)
    if not rows:
        return output, valid
    timestamps = np.asarray([row["timestamp_ns"] for row in rows], dtype=np.int64)
    source_valid = np.asarray([row["status"] == "valid" and row["positions_ref"] is not None
                               for row in rows], dtype=np.bool_)
    positions = np.full((len(rows), 21, 3), np.nan, dtype=np.float32)
    positions[source_valid] = np.asarray([row["positions_ref"] for row in rows
                                          if row["status"] == "valid" and row["positions_ref"] is not None],
                                         dtype=np.float32).reshape(-1, 21, 3)
    selected = nearest_indices(timestamps, query_timestamps)
    valid = source_valid[selected] & (np.abs(timestamps[selected] - query_timestamps) <= max_distance_ns)
    output[valid] = positions[selected[valid]]
    return output, valid


def align_calibration(
    package: WMDataPackage,
    stream: dict | None,
    query_timestamps: np.ndarray,
) -> tuple[str | None, np.ndarray, np.ndarray]:
    output = np.zeros((len(query_timestamps), 16), dtype=np.float64)
    valid = np.zeros(len(query_timestamps), dtype=np.bool_)
    if stream is None:
        return None, output, valid
    schema_id = stream["schema_id"]
    if schema_id not in CALIBRATION_SCHEMAS:
        raise ValueError(f"Unsupported registered calibration schema: {schema_id}")
    rows = package.stream_table(stream).to_pylist()
    if not rows:
        return schema_id, output, valid
    timestamps = np.asarray([row["timestamp_ns"] for row in rows], dtype=np.int64)
    selected = np.searchsorted(timestamps, query_timestamps, side="right") - 1
    valid = selected >= 0
    selected = np.clip(selected, 0, len(rows) - 1)
    valid &= np.asarray([row['status'] == 'valid' for row in rows], dtype=np.bool_)[selected]
    for output_index, row_index in enumerate(selected):
        if valid[output_index]:
            output[output_index] = calibration_vector(rows[int(row_index)], schema_id)
    valid &= np.isfinite(output).all(axis=1) & (output[:, :2] > 0).all(axis=1)
    return schema_id, output, valid


def prepare_sequence(sequence: dict, plan_root: Path, args: argparse.Namespace) -> tuple[list[dict], dict | None]:
    package = sequence["package"]
    trajectory = sequence["trajectory"]
    rgb_stream = sequence["rgb_stream"]
    pose_stream = sequence["pose_stream"]
    hand_streams = sequence["hand_streams"]
    if args.missing_hand_policy == "reject" and not hand_streams:
        return [], {
            "base_sequence_id": sequence["base_sequence_id"],
            "reason": "missing_hand_landmarks21",
        }
    if sequence["calibration_stream"] is None:
        return [], {
            "base_sequence_id": sequence["base_sequence_id"],
            "reason": "missing_camera_calibration",
        }

    video = package.video_descriptor(rgb_stream)
    pose_rows = package.stream_table(pose_stream).to_pylist()
    pose_valid_rows = [
        row for row in pose_rows
        if row["status"] == "valid" and row["pose9"] is not None
    ]
    if len(pose_valid_rows) < 2:
        return [], {
            "base_sequence_id": sequence["base_sequence_id"],
            "reason": "insufficient_valid_camera_pose",
        }

    rgb_timestamps = video["timestamps_ns"]
    pose_timestamps = np.asarray([row["timestamp_ns"] for row in pose_valid_rows], dtype=np.int64)
    start_ns = max(int(rgb_timestamps[0]), int(pose_timestamps.min()))
    end_ns = min(int(rgb_timestamps[-1]), int(pose_timestamps.max()))
    model_timestamps = model_timestamps_ns(start_ns, end_ns, args.max_model_frames)
    if len(model_timestamps) < FRAMES_PER_CLIP:
        return [], {
            "base_sequence_id": sequence["base_sequence_id"],
            "reason": "fewer_than_33_model_frames",
        }

    rgb_positions = nearest_indices(rgb_timestamps, model_timestamps)
    selected_rgb_timestamps = rgb_timestamps[rgb_positions]
    selected_decode_frames = package.video_frame_indices(rgb_stream)[rgb_positions]
    max_gap_ns = None if args.max_pose_gap_ms is None else int(args.max_pose_gap_ms * 1e6)
    c2ws, pose_valid = interpolate_camera_poses(
        pose_rows,
        selected_rgb_timestamps,
        max_gap_ns,
    )

    hands = np.full((len(model_timestamps), 2, 21, 3), np.nan, dtype=np.float32)
    hand_valid = np.zeros((len(model_timestamps), 2), dtype=np.bool_)
    side_positions = {"left": 0, "right": 1}
    for stream in hand_streams:
        side_position = side_positions[stream["side"]]
        aligned, valid = align_hand_stream(
            package.stream_table(stream),
            selected_rgb_timestamps,
            int(args.max_hand_distance_ms * 1e6),
        )
        hands[:, side_position] = aligned
        hand_valid[:, side_position] = valid

    calibration_schema, calibration_values, calibration_valid = align_calibration(
        package,
        sequence["calibration_stream"],
        selected_rgb_timestamps,
    )
    if not calibration_valid.all():
        return [], {
            "base_sequence_id": sequence["base_sequence_id"],
            "reason": "invalid_camera_calibration",
        }
    output_width, output_height = choose_output_resolution(video["width"], video["height"])
    spatial_transform = letterbox_transform(
        video["width"], video["height"], output_width, output_height
    )

    plans = []
    ranges = contiguous_true_ranges(pose_valid, FRAMES_PER_CLIP)
    if 'continuity_breaks_ns' in sequence:
        cuts = np.unique(np.searchsorted(selected_rgb_timestamps, sequence['continuity_breaks_ns']))
        split_ranges = []
        for begin, end in ranges:
            boundaries = [begin, *[int(cut) for cut in cuts if begin < cut < end], end]
            split_ranges.extend((left, right) for left, right in zip(boundaries, boundaries[1:])
                                if right - left >= FRAMES_PER_CLIP)
        ranges = split_ranges
    for segment_index, (segment_start, segment_end) in enumerate(ranges):
        usable_frames = usable_model_frame_count(segment_end - segment_start)
        if not usable_frames:
            continue
        segment_end = segment_start + usable_frames
        sequence_id = f"{sequence['base_sequence_id']}__seg{segment_index:04d}"
        sequence_root = plan_root / sequence_id
        timeline_path = sequence_root / "timeline.npz"
        atomic_numpy_savez(
            timeline_path,
            model_timestamps_ns=model_timestamps[segment_start:segment_end],
            source_timestamps_ns=selected_rgb_timestamps[segment_start:segment_end],
            source_frame_indices=selected_decode_frames[segment_start:segment_end],
            c2ws=c2ws[segment_start:segment_end],
            hand_landmarks_ref=hands[segment_start:segment_end],
            hand_valid=hand_valid[segment_start:segment_end],
            calibration_values=calibration_values[segment_start:segment_end],
            calibration_valid=calibration_valid[segment_start:segment_end],
        )
        metadata = {
            "format": "evophys_wmdata_training_sequence_plan_v2",
            "wmdata_root": str(package.root),
            "dataset_id": package.dataset["dataset_id"],
            "dataset_version": package.dataset["dataset_version"],
            "trajectory_index": int(trajectory["trajectory_index"]),
            "trajectory_id": trajectory["trajectory_id"],
            "source_recording_id": trajectory.get("source_recording_id"),
            "sequence_id": sequence_id,
            "segment_index": segment_index,
            "segment_model_frame_offset": segment_start,
            "rgb_stream_id": rgb_stream["stream_id"],
            "camera_pose_stream_id": pose_stream["stream_id"],
            "camera_calibration_stream_id": (
                None if sequence["calibration_stream"] is None
                else sequence["calibration_stream"]["stream_id"]
            ),
            "hand_stream_ids": [stream["stream_id"] for stream in hand_streams],
            "camera_frame_id": rgb_stream["camera_frame_id"],
            "pixel_domain_id": rgb_stream["pixel_domain_id"],
            "video_path": video["path"],
            "video_filter": None,
            "video_stream_index": None,
            "rgb_frame_locator": RGB_FRAME_LOCATOR,
            "model_frame_count": usable_frames,
            "source_resolution": [video["width"], video["height"]],
            "output_resolution": [output_width, output_height],
            "spatial_transform": spatial_transform,
            "calibration_schema": calibration_schema,
            "timeline_path": str(timeline_path.resolve()),
            "training_contract": training_contract(),
            "pose_gap_policy_ms": args.max_pose_gap_ms,
            "missing_hand_policy": args.missing_hand_policy,
        }
        atomic_json_dump(metadata, sequence_root / "plan.json")
        plans.append(metadata)
    if not plans:
        return [], {
            "base_sequence_id": sequence["base_sequence_id"],
            "reason": "no_pose_valid_segment_with_33_frames",
        }
    return plans, None


def main() -> None:
    args = parse_args()
    package_roots = resolve_package_roots(args.wmdata_root, args.package_list)
    indexed_packages = list(enumerate(package_roots))
    if args.package_index:
        requested_packages = set(args.package_index)
        indexed_packages = [item for item in indexed_packages if item[0] in requested_packages]
    if args.max_packages is not None:
        indexed_packages = indexed_packages[: args.max_packages]
    selected_package_roots = [path for _, path in indexed_packages]
    sequences = []
    for package_root in selected_package_roots:
        package = WMDataPackage(package_root)
        sequences.extend(
            package.sequence_descriptors(
                accepted_trajectory_status={"ready"},
                rgb_stream_ids=set(args.rgb_stream_id),
            )
        )
    indexed_sequences = list(enumerate(sequences))
    if args.sequence_index:
        requested = set(args.sequence_index)
        indexed_sequences = [item for item in indexed_sequences if item[0] in requested]
    if args.max_sequences is not None:
        indexed_sequences = indexed_sequences[: args.max_sequences]

    plans = []
    rejected = []
    for sequence_index, sequence in indexed_sequences:
        sequence_plans, rejection = prepare_sequence(sequence, args.plan_root, args)
        for plan in sequence_plans:
            plan["sequence_index"] = sequence_index
        plans.extend(sequence_plans)
        if rejection is not None:
            rejection["sequence_index"] = sequence_index
            rejected.append(rejection)
    atomic_json_dump(
        {
            "format": "evophys_wmdata_training_plan_index_v2",
            "training_contract": training_contract(),
            "package_roots": [str(path) for path in selected_package_roots],
            "input_sequence_count": len(indexed_sequences),
            "output_segment_count": len(plans),
            "rejected_sequence_count": len(rejected),
            "sequences": plans,
            "rejected": rejected,
        },
        args.plan_root / "index.json",
    )
    print(
        f"Prepared {len(plans)} segments from {len(indexed_sequences)} sequences; "
        f"rejected={len(rejected)}"
    )


if __name__ == "__main__":
    main()
