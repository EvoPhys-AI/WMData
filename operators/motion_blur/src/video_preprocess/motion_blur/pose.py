from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PoseCandidateConfig:
    threshold_deg_s: float = 90.0
    smoothing_window_frames: int = 5
    minimum_contiguous_duration_s: float = 0.2
    padding_each_side_s: float = 0.5


@dataclass(frozen=True)
class PoseInterval:
    start_s: float
    end_s: float
    peak_time_s: float
    peak_speed_deg_s: float


@dataclass(frozen=True)
class PoseMotionAnalysis:
    timestamps_s: tuple[float, ...]
    angular_speed_deg_s: tuple[float, ...]
    smoothed_speed_deg_s: tuple[float, ...]
    intervals: tuple[PoseInterval, ...]
    peak_time_s: float
    peak_speed_deg_s: float


def _validated_timestamps(timestamps_s: Sequence[float]) -> np.ndarray:
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    if timestamps.ndim != 1 or timestamps.size < 2:
        raise ValueError("pose timestamps must contain at least two samples")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("pose timestamps must be finite")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("pose timestamps must be strictly increasing")
    return timestamps


def compute_angular_speed_deg_s(
    c2ws: Sequence[Sequence[Sequence[float]]],
    timestamps_s: Sequence[float],
) -> np.ndarray:
    timestamps = _validated_timestamps(timestamps_s)
    poses = np.asarray(c2ws, dtype=np.float64)
    if poses.shape != (timestamps.size, 4, 4):
        raise ValueError(
            "c2ws must have shape (len(timestamps_s), 4, 4); "
            f"received {poses.shape}"
        )
    rotations = poses[:, :3, :3]
    if not np.all(np.isfinite(rotations)):
        raise ValueError("pose rotations must be finite")

    relative = np.matmul(np.transpose(rotations[:-1], (0, 2, 1)), rotations[1:])
    cosine = np.clip(
        (np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    angles_deg = np.degrees(np.arccos(cosine))
    speeds = np.empty(timestamps.size, dtype=np.float64)
    speeds[1:] = angles_deg / np.diff(timestamps)
    speeds[0] = speeds[1]
    return speeds


def centered_median_filter(
    values: Sequence[float], window_frames: int = 5
) -> np.ndarray:
    if window_frames <= 0 or window_frames % 2 == 0:
        raise ValueError("window_frames must be a positive odd integer")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("values must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")
    radius = window_frames // 2
    return np.asarray(
        [
            np.median(array[max(0, index - radius) : index + radius + 1])
            for index in range(array.size)
        ],
        dtype=np.float64,
    )


def find_pose_intervals(
    timestamps_s: Sequence[float],
    smoothed_speed_deg_s: Sequence[float],
    config: PoseCandidateConfig,
    *,
    total_duration_s: float | None = None,
) -> tuple[PoseInterval, ...]:
    _validate_pose_candidate_config(config)
    timestamps = _validated_timestamps(timestamps_s)
    speeds = np.asarray(smoothed_speed_deg_s, dtype=np.float64)
    if speeds.shape != timestamps.shape or not np.all(np.isfinite(speeds)):
        raise ValueError("smoothed pose speed must be finite and match timestamps")

    deltas = np.diff(timestamps)
    typical_delta = float(np.median(deltas))
    frame_ends = np.concatenate((timestamps[1:], [timestamps[-1] + typical_delta]))
    maximum_gap = max(0.2, 3.0 * typical_delta)
    active = speeds >= config.threshold_deg_s
    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for index, is_active in enumerate(active):
        separated = index > 0 and timestamps[index] - timestamps[index - 1] > maximum_gap
        if is_active and (run_start is None or separated):
            if run_start is not None:
                runs.append((run_start, index - 1))
            run_start = index
        elif not is_active and run_start is not None:
            runs.append((run_start, index - 1))
            run_start = None
    if run_start is not None:
        runs.append((run_start, timestamps.size - 1))

    duration_limit = (
        float(total_duration_s)
        if total_duration_s is not None
        else float(frame_ends[-1])
    )
    intervals: list[PoseInterval] = []
    for start_index, end_index in runs:
        evidence_duration = frame_ends[end_index] - timestamps[start_index]
        if evidence_duration + 1e-9 < config.minimum_contiguous_duration_s:
            continue
        peak_offset = int(np.argmax(speeds[start_index : end_index + 1]))
        peak_index = start_index + peak_offset
        interval = PoseInterval(
            start_s=max(0.0, float(timestamps[start_index] - config.padding_each_side_s)),
            end_s=min(
                duration_limit,
                float(frame_ends[end_index] + config.padding_each_side_s),
            ),
            peak_time_s=float(timestamps[peak_index]),
            peak_speed_deg_s=float(speeds[peak_index]),
        )
        if interval.end_s <= interval.start_s:
            continue
        if intervals and interval.start_s <= intervals[-1].end_s:
            previous = intervals[-1]
            peak = (
                interval
                if interval.peak_speed_deg_s > previous.peak_speed_deg_s
                else previous
            )
            intervals[-1] = PoseInterval(
                start_s=previous.start_s,
                end_s=max(previous.end_s, interval.end_s),
                peak_time_s=peak.peak_time_s,
                peak_speed_deg_s=peak.peak_speed_deg_s,
            )
        else:
            intervals.append(interval)
    return tuple(intervals)


def analyze_c2w_motion(
    c2ws: Sequence[Sequence[Sequence[float]]],
    timestamps_s: Sequence[float],
    config: PoseCandidateConfig = PoseCandidateConfig(),
    *,
    total_duration_s: float | None = None,
) -> PoseMotionAnalysis:
    _validate_pose_candidate_config(config)
    timestamps = _validated_timestamps(timestamps_s)
    speed = compute_angular_speed_deg_s(c2ws, timestamps)
    smoothed = centered_median_filter(speed, config.smoothing_window_frames)
    intervals = find_pose_intervals(
        timestamps,
        smoothed,
        config,
        total_duration_s=total_duration_s,
    )
    peak_index = int(np.argmax(smoothed))
    peak_speed = float(smoothed[peak_index])
    if not math.isfinite(peak_speed):
        raise ValueError("pose peak speed must be finite")
    return PoseMotionAnalysis(
        timestamps_s=tuple(float(value) for value in timestamps),
        angular_speed_deg_s=tuple(float(value) for value in speed),
        smoothed_speed_deg_s=tuple(float(value) for value in smoothed),
        intervals=intervals,
        peak_time_s=float(timestamps[peak_index]),
        peak_speed_deg_s=peak_speed,
    )


def _validate_pose_candidate_config(config: PoseCandidateConfig) -> None:
    if config.threshold_deg_s <= 0:
        raise ValueError("pose threshold must be positive")
    if config.smoothing_window_frames <= 0 or config.smoothing_window_frames % 2 == 0:
        raise ValueError("pose smoothing window must be a positive odd integer")
    if config.minimum_contiguous_duration_s <= 0:
        raise ValueError("minimum pose duration must be positive")
    if config.padding_each_side_s < 0:
        raise ValueError("pose padding cannot be negative")
