from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class MotionBlurCandidate:
    """A half-open motion interval on the scored video timeline."""

    start_s: float
    end_s: float
    candidate_id: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_s) or not math.isfinite(self.end_s):
            raise ValueError("motion candidate timestamps must be finite")
        if self.start_s < 0:
            raise ValueError("motion candidate start_s cannot be negative")
        if self.end_s <= self.start_s:
            raise ValueError("motion candidate must have positive duration")
        if self.candidate_id is not None and (
            not isinstance(self.candidate_id, str) or not self.candidate_id.strip()
        ):
            raise ValueError("candidate_id must be a non-empty string")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class FrameEvidenceTrace:
    """Per-frame visual evidence aligned by source presentation timestamps."""

    frame_starts_s: tuple[float, ...]
    frame_ends_s: tuple[float, ...]
    quality_drop: tuple[float, ...]
    laplacian_ratio: tuple[float, ...]
    tenengrad_ratio: tuple[float, ...]

    @classmethod
    def from_sequences(
        cls,
        *,
        frame_starts_s: Sequence[float],
        frame_ends_s: Sequence[float],
        quality_drop: Sequence[float],
        laplacian_ratio: Sequence[float],
        tenengrad_ratio: Sequence[float],
    ) -> FrameEvidenceTrace:
        trace = cls(
            frame_starts_s=tuple(float(value) for value in frame_starts_s),
            frame_ends_s=tuple(float(value) for value in frame_ends_s),
            quality_drop=tuple(float(value) for value in quality_drop),
            laplacian_ratio=tuple(float(value) for value in laplacian_ratio),
            tenengrad_ratio=tuple(float(value) for value in tenengrad_ratio),
        )
        trace.validate()
        return trace

    def validate(self) -> None:
        arrays = (
            self.frame_starts_s,
            self.frame_ends_s,
            self.quality_drop,
            self.laplacian_ratio,
            self.tenengrad_ratio,
        )
        if len({len(values) for values in arrays}) != 1:
            raise ValueError("frame-evidence arrays must have equal lengths")
        if not self.frame_starts_s:
            raise ValueError("frame-evidence trace cannot be empty")
        if any(
            current <= previous
            for previous, current in zip(
                self.frame_starts_s, self.frame_starts_s[1:]
            )
        ):
            raise ValueError("frame start timestamps must be strictly increasing")
        if any(not math.isfinite(value) for values in arrays for value in values):
            raise ValueError("frame-evidence values must be finite")
        if any(
            frame_end <= frame_start
            for frame_start, frame_end in zip(
                self.frame_starts_s, self.frame_ends_s
            )
        ):
            raise ValueError("each frame end timestamp must follow its start")


@dataclass(frozen=True)
class MotionBlurSegment:
    """A qualifying half-open evidence interval on the source timeline."""

    start_s: float
    end_s: float
    start_frame: int
    stop_frame: int

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def frame_count(self) -> int:
        return self.stop_frame - self.start_frame


@dataclass(frozen=True)
class MotionBlurResult:
    candidate: MotionBlurCandidate
    segments: tuple[MotionBlurSegment, ...]
    longest_evidence_duration_s: float
    interval_frame_count: int
    max_quality_drop: float
    min_laplacian_ratio: float
    min_tenengrad_ratio: float

    @property
    def is_motion_blurred(self) -> bool:
        return bool(self.segments)


@dataclass(frozen=True)
class MotionBlurEvaluation:
    trace: FrameEvidenceTrace
    results: tuple[MotionBlurResult, ...]
