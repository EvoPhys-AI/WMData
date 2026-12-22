from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from typing import Any

from .config import MotionBlurConfig, TemporalConfig, VisualEvidenceConfig
from .features import build_frame_evidence_trace
from .models import (
    FrameEvidenceTrace,
    MotionBlurCandidate,
    MotionBlurEvaluation,
    MotionBlurResult,
    MotionBlurSegment,
)


def trace_from_score_record(
    score_record: Mapping[str, Any],
    temporal_config: TemporalConfig,
) -> FrameEvidenceTrace:
    required = (
        "frame_timestamps_s",
        "frame_end_timestamps_s",
        "quality_drop",
        "laplacian_variance",
        "tenengrad",
    )
    missing = [name for name in required if name not in score_record]
    if missing:
        raise ValueError(f"score record is missing fields: {', '.join(missing)}")
    return build_frame_evidence_trace(
        frame_starts_s=score_record["frame_timestamps_s"],
        frame_ends_s=score_record["frame_end_timestamps_s"],
        quality_drop=score_record["quality_drop"],
        laplacian_variance=score_record["laplacian_variance"],
        tenengrad=score_record["tenengrad"],
        temporal_config=temporal_config,
    )


def candidate_frame_indices(
    trace: FrameEvidenceTrace,
    candidate: MotionBlurCandidate,
) -> tuple[int, ...]:
    first = bisect.bisect_left(trace.frame_starts_s, candidate.start_s)
    stop = bisect.bisect_left(trace.frame_starts_s, candidate.end_s)
    if first >= stop:
        label = f" {candidate.candidate_id!r}" if candidate.candidate_id else ""
        raise ValueError(f"motion candidate{label} does not overlap scored frame starts")
    return tuple(range(first, stop))


def visual_evidence_mask(
    trace: FrameEvidenceTrace,
    config: VisualEvidenceConfig,
) -> tuple[bool, ...]:
    return tuple(
        quality_drop >= config.quality_drop_min
        and laplacian_ratio <= config.laplacian_ratio_max
        and tenengrad_ratio <= config.tenengrad_ratio_max
        for quality_drop, laplacian_ratio, tenengrad_ratio in zip(
            trace.quality_drop,
            trace.laplacian_ratio,
            trace.tenengrad_ratio,
        )
    )


def evaluate_candidate(
    trace: FrameEvidenceTrace,
    candidate: MotionBlurCandidate,
    config: VisualEvidenceConfig,
) -> MotionBlurResult:
    indices = candidate_frame_indices(trace, candidate)
    mask = visual_evidence_mask(trace, config)

    segments: list[MotionBlurSegment] = []
    longest_duration = 0.0
    run_start: float | None = None
    run_end: float | None = None
    run_start_frame: int | None = None
    run_stop_frame: int | None = None

    def finish_run() -> None:
        nonlocal longest_duration
        nonlocal run_start, run_end, run_start_frame, run_stop_frame
        if (
            run_start is not None
            and run_end is not None
            and run_start_frame is not None
            and run_stop_frame is not None
        ):
            duration = run_end - run_start
            longest_duration = max(longest_duration, duration)
            if duration + 1e-9 >= config.minimum_evidence_duration_s:
                segments.append(
                    MotionBlurSegment(
                        start_s=run_start,
                        end_s=run_end,
                        start_frame=run_start_frame,
                        stop_frame=run_stop_frame,
                    )
                )
        run_start = None
        run_end = None
        run_start_frame = None
        run_stop_frame = None

    for index in indices:
        frame_start = trace.frame_starts_s[index]
        frame_end = trace.frame_ends_s[index]
        if mask[index]:
            if run_start is None or run_end is None or frame_start > run_end + 1e-6:
                finish_run()
                run_start = frame_start
                run_end = frame_end
                run_start_frame = index
                run_stop_frame = index + 1
            else:
                run_end = max(run_end, frame_end)
                run_stop_frame = index + 1
        else:
            finish_run()
    finish_run()

    return MotionBlurResult(
        candidate=candidate,
        segments=tuple(segments),
        longest_evidence_duration_s=longest_duration,
        interval_frame_count=len(indices),
        max_quality_drop=max(trace.quality_drop[index] for index in indices),
        min_laplacian_ratio=min(trace.laplacian_ratio[index] for index in indices),
        min_tenengrad_ratio=min(trace.tenengrad_ratio[index] for index in indices),
    )


def detect_motion_blur(
    score_record: Mapping[str, Any],
    candidates: Sequence[MotionBlurCandidate],
    config: MotionBlurConfig,
) -> MotionBlurEvaluation:
    trace = trace_from_score_record(score_record, config.temporal)
    return MotionBlurEvaluation(
        trace=trace,
        results=tuple(
            evaluate_candidate(trace, candidate, config.visual_evidence)
            for candidate in candidates
        ),
    )
