from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from .models import MotionBlurCandidate


def normalize_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"video path must stay relative: {value!r}")
    normalized = path.as_posix()
    if normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized or normalized == ".":
        raise ValueError("video relative_path cannot be empty")
    return normalized


@dataclass(frozen=True)
class CandidateVideo:
    relative_path: str
    head_pose_available: bool
    candidates: tuple[MotionBlurCandidate, ...]


def parse_candidate_report(report: Mapping[str, Any]) -> tuple[CandidateVideo, ...]:
    raw_videos = report.get("videos")
    if not isinstance(raw_videos, list) or not raw_videos:
        raise ValueError("candidate report must contain a non-empty videos list")

    videos: list[CandidateVideo] = []
    seen_paths: set[str] = set()
    for video_index, source_video in enumerate(raw_videos, 1):
        if not isinstance(source_video, Mapping):
            raise ValueError("each candidate video record must be a mapping")
        raw_path = source_video.get("relative_path")
        if not isinstance(raw_path, str):
            raise ValueError("each candidate video record needs relative_path")
        relative_path = normalize_relative_path(raw_path)
        if relative_path in seen_paths:
            raise ValueError(f"duplicate candidate relative_path: {relative_path}")
        seen_paths.add(relative_path)

        head_pose_available = source_video.get("head_pose_available", True)
        if not isinstance(head_pose_available, bool):
            raise ValueError(
                f"head_pose_available must be a boolean for {relative_path}"
            )
        raw_candidates = source_video.get("candidates", [])
        if not isinstance(raw_candidates, list):
            raise ValueError(f"candidates must be a list for {relative_path}")
        if not head_pose_available and raw_candidates:
            raise ValueError(
                f"head-pose-missing video cannot contain candidates: {relative_path}"
            )
        if head_pose_available and not raw_candidates:
            raise ValueError(f"candidates must be a non-empty list for {relative_path}")
        candidates: list[MotionBlurCandidate] = []
        for interval_index, source in enumerate(raw_candidates, 1):
            if not isinstance(source, Mapping):
                raise ValueError(
                    f"candidate {interval_index} for {relative_path} is invalid"
                )
            candidates.append(
                MotionBlurCandidate(
                    start_s=float(source["start_s"]),
                    end_s=float(source["end_s"]),
                    candidate_id=str(
                        source.get("candidate_id")
                        or f"{video_index}:{interval_index}"
                    ),
                )
            )
        videos.append(
            CandidateVideo(
                relative_path=relative_path,
                head_pose_available=head_pose_available,
                candidates=tuple(candidates),
            )
        )
    return tuple(videos)
