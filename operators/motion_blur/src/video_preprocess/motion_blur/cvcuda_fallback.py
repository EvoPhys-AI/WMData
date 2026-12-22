from __future__ import annotations

import bisect
import copy
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ..video_io import iter_timed_video_frame_batches
from .arniqa import ArniqaCsiqScorer
from .candidates import parse_candidate_report
from .config import (
    CvcudaCpuFallbackConfig,
    MotionBlurConfig,
    VisualEvidenceConfig,
    validate_motion_blur_config,
)
from .cvcuda import BACKEND_NAME as CVCUDA_BACKEND_NAME
from .detector import candidate_frame_indices, detect_motion_blur
from .models import FrameEvidenceTrace, MotionBlurCandidate, MotionBlurResult
from .quality import build_quality_trace
from .score_report import ScoreReportIndex


def is_cvcuda_score_report(report: Mapping[str, Any]) -> bool:
    scorer = report.get("scorer")
    return (
        isinstance(scorer, Mapping)
        and scorer.get("preprocessing_backend") == CVCUDA_BACKEND_NAME
    )


def _empty_scope() -> dict[str, int]:
    return {
        "triggered_candidate_count": 0,
        "rescored_video_count": 0,
        "rescored_frame_count": 0,
        "changed_candidate_result_count": 0,
    }


def borderline_reasons(
    trace: FrameEvidenceTrace,
    result: MotionBlurResult,
    visual_config: VisualEvidenceConfig,
    fallback_config: CvcudaCpuFallbackConfig,
) -> tuple[str, ...]:
    indices = candidate_frame_indices(trace, result.candidate)
    sharpness_eligible = [
        trace.laplacian_ratio[index] <= visual_config.laplacian_ratio_max
        and trace.tenengrad_ratio[index] <= visual_config.tenengrad_ratio_max
        for index in indices
    ]
    near_quality_threshold = any(
        eligible
        and abs(trace.quality_drop[index] - visual_config.quality_drop_min)
        <= fallback_config.quality_drop_margin + 1e-12
        for index, eligible in zip(indices, sharpness_eligible)
    )
    source_frame_duration = max(
        trace.frame_ends_s[index] - trace.frame_starts_s[index]
        for index in indices
    )
    duration_margin_s = (
        fallback_config.minimum_duration_margin_frames * source_frame_duration
    )
    near_duration_threshold = (
        abs(
            result.longest_evidence_duration_s
            - visual_config.minimum_evidence_duration_s
        )
        <= duration_margin_s + 1e-12
    )
    reasons = []
    if near_quality_threshold:
        reasons.append("quality_drop_threshold_margin")
    if near_duration_threshold:
        reasons.append("minimum_evidence_duration_one_source_frame")
    return tuple(reasons)


def _merged_index_ranges(indices: Sequence[int]) -> tuple[tuple[int, int], ...]:
    if not indices:
        return ()
    ordered = sorted(set(int(index) for index in indices))
    ranges = []
    start = ordered[0]
    stop = start + 1
    for index in ordered[1:]:
        if index == stop:
            stop += 1
            continue
        ranges.append((start, stop))
        start = index
        stop = index + 1
    ranges.append((start, stop))
    return tuple(ranges)


def _context_indices(
    trace: FrameEvidenceTrace,
    candidates: Sequence[MotionBlurCandidate],
    *,
    baseline_window_s: float,
) -> tuple[int, ...]:
    padding_s = baseline_window_s / 2.0
    selected: set[int] = set()
    for candidate in candidates:
        context_start = max(0.0, candidate.start_s - padding_s)
        context_end = candidate.end_s + padding_s
        first = bisect.bisect_left(trace.frame_starts_s, context_start)
        stop = bisect.bisect_left(trace.frame_starts_s, context_end)
        selected.update(range(first, stop))
    return tuple(sorted(selected))


def _score_selected_indices(
    video_path: Path,
    selected_indices: Sequence[int],
    expected_timestamps_s: Sequence[float],
    scorer: ArniqaCsiqScorer,
) -> dict[int, float]:
    selected = set(selected_indices)
    pending_indices: list[int] = []
    pending_frames: list[object] = []
    scores: dict[int, float] = {}
    decoded_count = 0

    def flush() -> None:
        if not pending_frames:
            return
        values = scorer.score_frames(pending_frames)
        if len(values) != len(pending_indices):
            raise RuntimeError("CPU fallback scorer returned an invalid batch size")
        scores.update(zip(pending_indices, values))
        pending_indices.clear()
        pending_frames.clear()

    for batch in iter_timed_video_frame_batches(
        video_path, scorer.config.batch_size
    ):
        for item in batch:
            index = decoded_count
            if index >= len(expected_timestamps_s):
                raise RuntimeError(
                    f"decoded more frames than the score report for {video_path}"
                )
            if abs(item.timestamp_s - expected_timestamps_s[index]) > 1e-6:
                raise RuntimeError(
                    f"PTS mismatch at frame {index} for {video_path}: "
                    f"decoded={item.timestamp_s}, "
                    f"report={expected_timestamps_s[index]}"
                )
            if index in selected:
                pending_indices.append(index)
                pending_frames.append(item.rgb24)
                if len(pending_frames) == scorer.config.batch_size:
                    flush()
            decoded_count += 1
    flush()
    if decoded_count != len(expected_timestamps_s):
        raise RuntimeError(
            f"decoded {decoded_count} frames but report contains "
            f"{len(expected_timestamps_s)} for {video_path}"
        )
    missing = selected.difference(scores)
    if missing:
        raise RuntimeError(f"CPU fallback did not score {len(missing)} frames")
    return scores


def _video_path(
    score_record: Mapping[str, Any],
    relative_path: str,
    input_root: Path | None,
) -> Path:
    if input_root is not None:
        candidate = (input_root / relative_path).resolve()
        if not candidate.is_relative_to(input_root):
            raise ValueError(f"video path escapes input_root: {relative_path}")
        return candidate
    metadata = score_record.get("metadata")
    if isinstance(metadata, Mapping) and isinstance(metadata.get("path"), str):
        return Path(metadata["path"]).expanduser().resolve()
    raise ValueError("CV-CUDA CPU fallback needs input_root or metadata.path")


def _fallback_fps(record: Mapping[str, Any], trace: FrameEvidenceTrace) -> float:
    metadata = record.get("metadata")
    if isinstance(metadata, Mapping):
        source_fps = metadata.get("source_fps")
        if isinstance(source_fps, (int, float)) and source_fps > 0:
            return float(source_fps)
    return 1.0 / (trace.frame_ends_s[-1] - trace.frame_starts_s[-1])


def refine_borderline_cvcuda_scores(
    score_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    *,
    config: MotionBlurConfig,
    input_root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Confirm threshold-sensitive CV-CUDA intervals with CPU preprocessing."""

    started = time.monotonic()
    refined = copy.deepcopy(dict(score_report))
    fallback_config = config.cvcuda_cpu_fallback
    policy = {
        **asdict(fallback_config),
        "source_backend": CVCUDA_BACKEND_NAME,
        "confirmation_backend": "cpu_tensor",
        "context_padding": "quality_baseline_half_window_each_side",
    }
    scored_videos = score_report.get("videos")
    if not fallback_config.enabled:
        inactive_reason = "disabled"
    elif isinstance(scored_videos, list) and not scored_videos:
        inactive_reason = "no_evaluated_videos"
    elif not is_cvcuda_score_report(score_report):
        inactive_reason = "source_backend_is_not_cvcuda_pillow_cubic"
    else:
        inactive_reason = None
    if inactive_reason is not None:
        return refined, {
            "schema_version": 1,
            "applied": False,
            "reason": inactive_reason,
            "policy": policy,
            "scope": _empty_scope(),
            "videos": [],
            "runtime_s": time.monotonic() - started,
        }

    source_scores = ScoreReportIndex(score_report)
    refined_scores = ScoreReportIndex(refined)
    plans = []
    for candidate_video in parse_candidate_report(candidate_report):
        if not candidate_video.head_pose_available:
            continue
        score_record = source_scores.by_relative_path(candidate_video.relative_path)
        preliminary = detect_motion_blur(
            score_record, candidate_video.candidates, config
        )
        triggered = []
        for result in preliminary.results:
            reasons = borderline_reasons(
                preliminary.trace,
                result,
                config.visual_evidence,
                fallback_config,
            )
            if reasons:
                triggered.append((result, reasons))
        plans.append(
            (
                candidate_video.relative_path,
                score_record,
                refined_scores.by_relative_path(candidate_video.relative_path),
                candidate_video.candidates,
                preliminary,
                triggered,
            )
        )

    trigger_count = sum(len(plan[-1]) for plan in plans)
    if trigger_count == 0:
        return refined, {
            "schema_version": 1,
            "applied": False,
            "reason": "no_borderline_candidates",
            "policy": policy,
            "scope": _empty_scope(),
            "videos": [],
            "runtime_s": time.monotonic() - started,
        }

    cpu_quality = replace(config.quality, preprocessing_backend="cpu_tensor")
    cpu_config = replace(config, quality=cpu_quality)
    validate_motion_blur_config(cpu_config)
    scorer = ArniqaCsiqScorer(cpu_quality)
    scorer.load()
    resolved_root = (
        Path(input_root).expanduser().resolve()
        if input_root is not None
        else (
            Path(str(score_report["input_root"])).expanduser().resolve()
            if isinstance(score_report.get("input_root"), str)
            else None
        )
    )

    video_audits = []
    total_rescored_frames = 0
    changed_candidate_result_count = 0
    for (
        relative_path,
        source_record,
        refined_record,
        candidates,
        preliminary,
        triggered,
    ) in plans:
        if not triggered:
            continue
        selected = _context_indices(
            preliminary.trace,
            [result.candidate for result, _ in triggered],
            baseline_window_s=config.temporal.baseline_window_s,
        )
        path = _video_path(source_record, relative_path, resolved_root)
        if not path.is_file():
            raise FileNotFoundError(path)
        replacement_scores = _score_selected_indices(
            path,
            selected,
            preliminary.trace.frame_starts_s,
            scorer,
        )
        quality_scores = [float(value) for value in source_record["quality_scores"]]
        for index, value in replacement_scores.items():
            quality_scores[index] = value
        durations_s = [
            end - start
            for start, end in zip(
                preliminary.trace.frame_starts_s,
                preliminary.trace.frame_ends_s,
            )
        ]
        quality_trace = build_quality_trace(
            quality_scores,
            timestamps_s=preliminary.trace.frame_starts_s,
            durations_s=durations_s,
            fallback_fps=_fallback_fps(source_record, preliminary.trace),
            config=config.temporal,
        )
        if quality_trace.frame_end_timestamps_s != preliminary.trace.frame_ends_s:
            raise RuntimeError(f"CPU fallback changed the PTS timeline for {path}")
        if not isinstance(refined_record, dict):
            raise TypeError("refined score records must be mutable dictionaries")
        refined_record.update(quality_trace.as_record())
        final = detect_motion_blur(refined_record, candidates, config)
        changed_ids = [
            after.candidate.candidate_id
            for before, after in zip(preliminary.results, final.results)
            if before.segments != after.segments
            or abs(
                before.longest_evidence_duration_s
                - after.longest_evidence_duration_s
            )
            > 1e-9
        ]
        total_rescored_frames += len(selected)
        changed_candidate_result_count += len(changed_ids)
        video_audits.append(
            {
                "relative_path": relative_path,
                "triggered_candidates": [
                    {
                        "candidate_id": result.candidate.candidate_id,
                        "start_s": result.candidate.start_s,
                        "end_s": result.candidate.end_s,
                        "reasons": list(reasons),
                    }
                    for result, reasons in triggered
                ],
                "rescored_frame_count": len(selected),
                "rescored_frame_ranges": [
                    {
                        "start_frame": start,
                        "end_frame": stop,
                        "start_s": preliminary.trace.frame_starts_s[start],
                        "end_s": preliminary.trace.frame_ends_s[stop - 1],
                    }
                    for start, stop in _merged_index_ranges(selected)
                ],
                "changed_candidate_result_ids": changed_ids,
            }
        )

    audit = {
        "schema_version": 1,
        "applied": True,
        "policy": policy,
        "cpu_scorer": scorer.metadata,
        "scope": {
            "triggered_candidate_count": trigger_count,
            "rescored_video_count": len(video_audits),
            "rescored_frame_count": total_rescored_frames,
            "changed_candidate_result_count": changed_candidate_result_count,
        },
        "videos": video_audits,
        "runtime_s": time.monotonic() - started,
    }
    return refined, audit
