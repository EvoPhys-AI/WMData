from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..scoring_pipeline import iter_scored_video_batches
from ..video_io import probe_video
from .arniqa import ArniqaCsiqScorer
from .candidates import parse_candidate_report
from .config import MotionBlurConfig, validate_motion_blur_config
from .cvcuda_fallback import refine_borderline_cvcuda_scores
from .io import write_json
from .quality import build_quality_trace
from .report import build_motion_blur_report


def _video_path(input_root: Path, relative_path: str) -> Path:
    path = (input_root / relative_path).resolve()
    if not path.is_relative_to(input_root):
        raise ValueError(f"video path escapes input_root: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def score_candidate_videos(
    input_root: str | Path,
    candidate_report: Mapping[str, Any],
    config: MotionBlurConfig,
    *,
    scorer: ArniqaCsiqScorer | None = None,
) -> dict[str, Any]:
    """Score each candidate video once while overlapping CPU work and inference."""

    validate_motion_blur_config(config)
    root = Path(input_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    candidate_videos = parse_candidate_report(candidate_report)
    active_scorer = scorer
    videos = []
    for candidate_video in candidate_videos:
        if not candidate_video.head_pose_available:
            continue
        if active_scorer is None:
            active_scorer = ArniqaCsiqScorer(config.quality)
        path = _video_path(root, candidate_video.relative_path)
        metadata = probe_video(path, ffprobe=config.quality.ffprobe)
        started = time.monotonic()
        quality_scores: list[float] = []
        timestamps_s: list[float] = []
        durations_s: list[float | None] = []
        timestamp_sources: list[str] = []
        laplacian_variance: list[float] = []
        tenengrad: list[float] = []
        for batch in iter_scored_video_batches(
            str(path),
            active_scorer,
            batch_size=config.quality.batch_size,
            prefetch_batches=config.quality.prefetch_batches,
            sharpness_short_edge=config.visual_evidence.sharpness_resize_short_edge,
        ):
            if batch.sharpness is None:
                raise RuntimeError("motion-blur scoring requires sharpness features")
            quality_scores.extend(batch.quality_scores)
            timestamps_s.extend(batch.timestamps_s)
            durations_s.extend(batch.durations_s)
            timestamp_sources.extend(batch.timestamp_sources)
            laplacian_variance.extend(value[0] for value in batch.sharpness)
            tenengrad.extend(value[1] for value in batch.sharpness)
        quality_trace = build_quality_trace(
            quality_scores,
            timestamps_s=timestamps_s,
            durations_s=durations_s,
            fallback_fps=metadata.source_fps,
            config=config.temporal,
        )
        videos.append(
            {
                "relative_path": candidate_video.relative_path,
                "metadata": asdict(metadata),
                "frame_count": len(quality_scores),
                "timestamp_sources": dict(Counter(timestamp_sources)),
                **quality_trace.as_record(),
                "laplacian_variance": laplacian_variance,
                "tenengrad": tenengrad,
                "scoring_runtime_s": time.monotonic() - started,
            }
        )
    return {
        "schema_version": 2,
        "input_root": str(root),
        "scorer": active_scorer.metadata if active_scorer is not None else None,
        "videos": videos,
    }


def run_detection(
    input_root: str | Path,
    candidate_report: Mapping[str, Any],
    output_path: str | Path,
    config: MotionBlurConfig,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    output = Path(output_path).expanduser().resolve()
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    started = time.monotonic()
    score_started = time.monotonic()
    scores = score_candidate_videos(input_root, candidate_report, config)
    scoring_runtime_s = time.monotonic() - score_started

    refined_scores, fallback_audit = refine_borderline_cvcuda_scores(
        scores,
        candidate_report,
        config=config,
        input_root=input_root,
    )
    report = build_motion_blur_report(refined_scores, candidate_report, config)
    refinement_summary = {
        "applied": fallback_audit["applied"],
        "changed_candidate_count": fallback_audit["scope"][
            "changed_candidate_result_count"
        ],
    }
    report.update(
        {
            "input_root": scores["input_root"],
            "scorer": scores["scorer"],
            "score_refinement": refinement_summary,
            "runtime": {
                "initial_scoring_s": scoring_runtime_s,
                "cpu_fallback_s": fallback_audit["runtime_s"],
                "total_s": time.monotonic() - started,
            },
        }
    )
    write_json(output, report, overwrite=overwrite)
    return report
