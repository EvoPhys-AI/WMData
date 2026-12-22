from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from statistics import median
from typing import Sequence

from ..video_io import resolve_frame_time_bounds
from .config import TemporalConfig


@dataclass(frozen=True)
class QualityTrace:
    frame_timestamps_s: tuple[float, ...]
    frame_end_timestamps_s: tuple[float, ...]
    quality_scores: tuple[float, ...]
    local_baseline: tuple[float, ...]
    local_mad: tuple[float, ...]
    quality_drop: tuple[float, ...]
    robust_z: tuple[float, ...]

    def as_record(self) -> dict[str, list[float]]:
        return {
            "frame_timestamps_s": list(self.frame_timestamps_s),
            "frame_end_timestamps_s": list(self.frame_end_timestamps_s),
            "quality_scores": list(self.quality_scores),
            "local_baseline": list(self.local_baseline),
            "local_mad": list(self.local_mad),
            "quality_drop": list(self.quality_drop),
            "robust_z": list(self.robust_z),
        }


def rolling_robust_baseline(
    values: Sequence[float],
    timestamps_s: Sequence[float],
    config: TemporalConfig,
) -> tuple[list[float], list[float]]:
    if len(values) != len(timestamps_s):
        raise ValueError("values and timestamps_s must have equal lengths")
    timestamps = [float(value) for value in timestamps_s]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("frame timestamps must be strictly increasing")

    samples = [float(value) for value in values]
    half_window = config.baseline_window_s / 2.0
    baseline: list[float] = []
    mad: list[float] = []
    for timestamp, sample in zip(timestamps, samples):
        window_start = bisect.bisect_left(timestamps, timestamp - half_window)
        window_end = bisect.bisect_right(timestamps, timestamp + half_window)
        guard_start = bisect.bisect_left(
            timestamps, timestamp - config.baseline_guard_s
        )
        guard_end = bisect.bisect_right(
            timestamps, timestamp + config.baseline_guard_s
        )
        neighborhood = (
            samples[window_start:guard_start] + samples[guard_end:window_end]
        )
        reference = neighborhood or [sample]
        center = float(median(reference))
        baseline.append(center)
        mad.append(float(median(abs(value - center) for value in reference)))
    return baseline, mad


def build_quality_trace(
    quality_scores: Sequence[float],
    *,
    timestamps_s: Sequence[float],
    durations_s: Sequence[float | None],
    fallback_fps: float,
    config: TemporalConfig,
) -> QualityTrace:
    scores = [float(value) for value in quality_scores]
    if not scores:
        raise ValueError("quality_scores must be non-empty")
    if any(not math.isfinite(value) for value in scores):
        raise ValueError("quality_scores contains NaN or Inf")

    frame_starts, frame_ends = resolve_frame_time_bounds(
        len(scores),
        fallback_fps=fallback_fps,
        timestamps_s=timestamps_s,
        durations_s=durations_s,
    )
    baseline, mad = rolling_robust_baseline(scores, frame_starts, config)
    drops = [center - value for center, value in zip(baseline, scores)]
    scales = [max(1.4826 * value, config.minimum_mad_scale) for value in mad]
    robust_z = [drop / scale for drop, scale in zip(drops, scales)]
    return QualityTrace(
        frame_timestamps_s=tuple(frame_starts),
        frame_end_timestamps_s=tuple(frame_ends),
        quality_scores=tuple(scores),
        local_baseline=tuple(baseline),
        local_mad=tuple(mad),
        quality_drop=tuple(drops),
        robust_z=tuple(robust_z),
    )
