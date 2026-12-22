from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Iterator, Sequence

from .rgb24 import Rgb24Frame


@dataclass(frozen=True)
class SourceMetadata:
    path: str
    width: int
    height: int
    source_fps: float
    duration_s: float
    video_codec: str | None
    frame_count: int | None
    has_audio: bool
    audio_codec: str | None


@dataclass(frozen=True)
class TimedVideoFrame:
    rgb24: Rgb24Frame
    timestamp_s: float
    duration_s: float | None
    timestamp_source: str


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        rendered = " ".join(command)
        raise RuntimeError(
            f"command failed with exit code {result.returncode}: {rendered}\n"
            f"stderr:\n{result.stderr.strip()}"
        )
    return result


def _float_rate(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    return float(Fraction(value))


def _optional_int(value: object) -> int | None:
    if value in (None, "", "N/A"):
        return None
    return int(value)


def probe_video(path: str | Path, ffprobe: str = "ffprobe") -> SourceMetadata:
    source = Path(path).expanduser().resolve()
    result = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(source),
        ]
    )
    payload = json.loads(result.stdout)
    videos = [
        stream
        for stream in payload.get("streams", [])
        if stream.get("codec_type") == "video"
    ]
    if not videos:
        raise ValueError(f"no video stream found in {source}")
    video = videos[0]
    audios = [
        stream
        for stream in payload.get("streams", [])
        if stream.get("codec_type") == "audio"
    ]
    duration = video.get("duration") or payload.get("format", {}).get("duration")
    if duration in (None, "N/A"):
        raise ValueError(f"ffprobe did not report a duration for {source}")
    fps = _float_rate(video.get("avg_frame_rate")) or _float_rate(
        video.get("r_frame_rate")
    )
    if fps <= 0:
        raise ValueError(f"ffprobe did not report a usable frame rate for {source}")
    audio = audios[0] if audios else None
    return SourceMetadata(
        path=str(source),
        width=int(video["width"]),
        height=int(video["height"]),
        source_fps=fps,
        duration_s=float(duration),
        video_codec=video.get("codec_name"),
        frame_count=_optional_int(video.get("nb_frames")),
        has_audio=audio is not None,
        audio_codec=audio.get("codec_name") if audio else None,
    )


def resolve_frame_time_bounds(
    frame_count: int,
    *,
    fallback_fps: float | None = None,
    timestamps_s: Sequence[float] | None = None,
    durations_s: Sequence[float | None] | None = None,
) -> tuple[list[float], list[float]]:
    """Resolve half-open frame intervals from source PTS."""

    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if timestamps_s is None:
        if fallback_fps is None or fallback_fps <= 0:
            raise ValueError("fallback_fps must be positive when timestamps are absent")
        starts = [index / fallback_fps for index in range(frame_count)]
        return starts, [(index + 1) / fallback_fps for index in range(frame_count)]

    if len(timestamps_s) != frame_count:
        raise ValueError("timestamps_s must contain one value per frame")
    starts = [float(value) for value in timestamps_s]
    if not all(isfinite(value) for value in starts):
        raise ValueError("timestamps_s contains NaN or Inf")
    if any(right <= left for left, right in zip(starts, starts[1:])):
        raise ValueError("frame presentation timestamps must be strictly increasing")
    if durations_s is not None and len(durations_s) != frame_count:
        raise ValueError("durations_s must contain one value per frame")

    ends = starts[1:]
    last_duration = None
    if durations_s is not None and durations_s[-1] is not None:
        candidate = float(durations_s[-1])
        if isfinite(candidate) and candidate > 0:
            last_duration = candidate
    if last_duration is None and len(starts) > 1:
        last_duration = float(
            median(right - left for left, right in zip(starts, starts[1:]))
        )
    if last_duration is None:
        if fallback_fps is None or fallback_fps <= 0:
            raise ValueError(
                "a single timestamp requires a positive duration or fallback_fps"
            )
        last_duration = 1.0 / fallback_fps
    ends.append(starts[-1] + last_duration)
    return starts, ends


def iter_timed_video_frame_batches(
    path: str | Path,
    batch_size: int,
) -> Iterator[list[TimedVideoFrame]]:
    import av

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batch: list[TimedVideoFrame] = []
    with av.open(str(path)) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            raise ValueError(f"no video stream found in {path}")
        stream.thread_type = "AUTO"
        fallback_fps = float(stream.average_rate or 0) or float(stream.base_rate or 0)
        if fallback_fps <= 0:
            raise ValueError(f"video stream in {path} has no usable frame rate")

        first_pts_s: float | None = None
        previous_timestamp_s: float | None = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is not None and frame.time_base is not None:
                absolute_pts_s = float(frame.pts * frame.time_base)
                if first_pts_s is None:
                    first_pts_s = absolute_pts_s - index / fallback_fps
                timestamp_s = absolute_pts_s - first_pts_s
                timestamp_source = "pts"
            else:
                timestamp_s = index / fallback_fps
                timestamp_source = "frame_index_fallback"
            if not isfinite(timestamp_s):
                raise ValueError(f"frame {index} has an invalid timestamp")
            if previous_timestamp_s is not None and timestamp_s <= previous_timestamp_s:
                raise ValueError(
                    f"frame {index} has non-increasing PTS {timestamp_s}; "
                    f"previous PTS was {previous_timestamp_s}"
                )

            duration_s = None
            frame_duration = getattr(frame, "duration", None)
            if frame_duration is not None and frame.time_base is not None:
                candidate = float(frame_duration * frame.time_base)
                if isfinite(candidate) and candidate > 0:
                    duration_s = candidate
            batch.append(
                TimedVideoFrame(
                    rgb24=frame.to_ndarray(format="rgb24"),
                    timestamp_s=timestamp_s,
                    duration_s=duration_s,
                    timestamp_source=timestamp_source,
                )
            )
            previous_timestamp_s = timestamp_s
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch
