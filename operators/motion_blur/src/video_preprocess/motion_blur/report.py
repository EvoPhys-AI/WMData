from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from .candidates import parse_candidate_report
from .config import MotionBlurConfig
from .detector import detect_motion_blur
from .models import MotionBlurEvaluation
from .score_report import ScoreReportIndex


def _merged_motion_blur_segments(
    evaluation: MotionBlurEvaluation,
) -> list[dict[str, Any]]:
    attributed = []
    for result in evaluation.results:
        candidate_id = result.candidate.candidate_id
        if candidate_id is None:
            raise RuntimeError("reported motion-blur candidate is missing candidate_id")
        attributed.extend(
            {
                "candidate_ids": [candidate_id],
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "start_frame": segment.start_frame,
                "stop_frame": segment.stop_frame,
            }
            for segment in result.segments
        )

    attributed.sort(
        key=lambda segment: (
            segment["start_s"],
            segment["end_s"],
            segment["candidate_ids"],
        )
    )
    merged: list[dict[str, Any]] = []
    for segment in attributed:
        if not merged or segment["start_s"] > merged[-1]["end_s"] + 1e-9:
            merged.append(segment)
            continue
        current = merged[-1]
        current["end_s"] = max(current["end_s"], segment["end_s"])
        current["start_frame"] = min(
            current["start_frame"], segment["start_frame"]
        )
        current["stop_frame"] = max(
            current["stop_frame"], segment["stop_frame"]
        )
        current["candidate_ids"] = list(
            dict.fromkeys(current["candidate_ids"] + segment["candidate_ids"])
        )

    return [
        {
            "candidate_ids": segment["candidate_ids"],
            "start_s": segment["start_s"],
            "end_s": segment["end_s"],
            "duration_s": segment["end_s"] - segment["start_s"],
            "frame_count": segment["stop_frame"] - segment["start_frame"],
        }
        for segment in merged
    ]


def build_motion_blur_report(
    score_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    config: MotionBlurConfig,
) -> dict[str, Any]:
    scores = ScoreReportIndex(score_report)
    videos = []
    motion_blur_video_count = 0
    no_motion_blur_video_count = 0
    unknown_video_count = 0
    for candidate_video in parse_candidate_report(candidate_report):
        relative_path = candidate_video.relative_path
        if not candidate_video.head_pose_available:
            unknown_video_count += 1
            videos.append(
                {
                    "relative_path": relative_path,
                    "has_motion_blur": None,
                    "metadata": None,
                    "motion_blur_segments": [],
                }
            )
            continue

        score_record = scores.by_relative_path(relative_path)
        evaluation = detect_motion_blur(
            score_record, candidate_video.candidates, config
        )
        motion_blur_segments = _merged_motion_blur_segments(evaluation)
        has_motion_blur = bool(motion_blur_segments)
        if has_motion_blur:
            motion_blur_video_count += 1
        else:
            no_motion_blur_video_count += 1
        videos.append(
            {
                "relative_path": relative_path,
                "has_motion_blur": has_motion_blur,
                "metadata": score_record.get("metadata"),
                "motion_blur_segments": motion_blur_segments,
            }
        )
    return {
        "schema_version": 6,
        "config": asdict(config),
        "summary": {
            "video_count": len(videos),
            "motion_blur_video_count": motion_blur_video_count,
            "no_motion_blur_video_count": no_motion_blur_video_count,
            "unknown_video_count": unknown_video_count,
        },
        "videos": videos,
    }
