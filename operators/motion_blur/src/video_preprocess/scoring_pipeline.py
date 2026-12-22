from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from types import MethodType

from .motion_blur.arniqa import ArniqaCsiqScorer, PreparedArniqaBatch
from .motion_blur.features import (
    batch_frame_sharpness, _batch_frame_sharpness_cuda, _batch_tensor_sharpness_cuda,
)
from .rgb24 import stack_rgb24_frames
from .video_io import TimedVideoFrame, iter_timed_video_frame_batches


@dataclass(frozen=True)
class PreparedTimedBatch:
    quality_input: PreparedArniqaBatch
    timestamps_s: tuple[float, ...]
    durations_s: tuple[float | None, ...]
    timestamp_sources: tuple[str, ...]
    sharpness: tuple[tuple[float, float], ...] | None


@dataclass(frozen=True)
class ScoredTimedBatch:
    quality_scores: tuple[float, ...]
    timestamps_s: tuple[float, ...]
    durations_s: tuple[float | None, ...]
    timestamp_sources: tuple[str, ...]
    sharpness: tuple[tuple[float, float], ...] | None

    def __len__(self) -> int:
        return len(self.quality_scores)


def _prepare_batch(
    batch: Sequence[TimedVideoFrame],
    scorer: ArniqaCsiqScorer,
    sharpness_short_edge: int | None,
) -> PreparedTimedBatch:
    frames = [item.rgb24 for item in batch]
    sharpness = None
    config = getattr(scorer, "config", None)
    device = getattr(config, "device", "cpu")
    cuda_sharpness = isinstance(device, str) and device.startswith("cuda")
    native_cuda = (isinstance(scorer, ArniqaCsiqScorer) and cuda_sharpness
                   and scorer.config.preprocessing_backend == "cuda_tensor"
                   and isinstance(scorer.prepare_frames, MethodType)
                   and scorer.prepare_frames.__func__
                   is ArniqaCsiqScorer.prepare_frames)
    shared_prepare = getattr(scorer, "_prepare_stacked_rgb", None)
    shared_rgb = (sharpness_short_edge is not None
                  and cuda_sharpness and callable(shared_prepare)
                  and getattr(getattr(scorer, "prepare_frames", None), "__func__", None)
                  is ArniqaCsiqScorer.prepare_frames
                  and getattr(config, "preprocessing_backend", None) == "cpu_tensor")
    if native_cuda:
        quality_input, sharpness = scorer._prepare_cuda_stacked_rgb(
            stack_rgb24_frames(frames), sharpness_short_edge)
    elif shared_rgb:
        rgb = stack_rgb24_frames(frames)
        sharpness = tuple(_batch_tensor_sharpness_cuda(
            rgb, short_edge=sharpness_short_edge, device=device))
        quality_input = shared_prepare(rgb)
    elif sharpness_short_edge is not None:
        if cuda_sharpness:
            sharpness = tuple(_batch_frame_sharpness_cuda(
                frames, short_edge=sharpness_short_edge, device=device
            ))
        else:
            sharpness = tuple(
                batch_frame_sharpness(frames, short_edge=sharpness_short_edge)
            )
        quality_input = scorer.prepare_frames(frames)
    else:
        quality_input = scorer.prepare_frames(frames)
    return PreparedTimedBatch(
        quality_input=quality_input,
        timestamps_s=tuple(item.timestamp_s for item in batch),
        durations_s=tuple(item.duration_s for item in batch),
        timestamp_sources=tuple(item.timestamp_source for item in batch),
        sharpness=sharpness,
    )


def _score_batch(
    batch: PreparedTimedBatch,
    scorer: ArniqaCsiqScorer,
) -> ScoredTimedBatch:
    quality_scores = tuple(scorer.score_prepared(batch.quality_input))
    if len(quality_scores) != len(batch.timestamps_s):
        raise RuntimeError(
            f"scorer returned {len(quality_scores)} scores for "
            f"{len(batch.timestamps_s)} frames"
        )
    return ScoredTimedBatch(
        quality_scores=quality_scores,
        timestamps_s=batch.timestamps_s,
        durations_s=batch.durations_s,
        timestamp_sources=batch.timestamp_sources,
        sharpness=batch.sharpness,
    )


def iter_scored_frame_batches(
    frame_batches: Iterable[Sequence[TimedVideoFrame]],
    scorer: ArniqaCsiqScorer,
    *,
    prefetch_batches: int,
    sharpness_short_edge: int | None = None,
) -> Iterator[ScoredTimedBatch]:
    """Overlap ordered CPU preparation with device inference."""

    if prefetch_batches < 1:
        raise ValueError("prefetch_batches must be positive")
    scorer.load()
    iterator = iter(frame_batches)

    def prepare_next() -> PreparedTimedBatch | None:
        try:
            batch = next(iterator)
        except StopIteration:
            return None
        return _prepare_batch(batch, scorer, sharpness_short_edge)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="frame-preprocess") as pool:
        pending: deque[Future[PreparedTimedBatch | None]] = deque(
            pool.submit(prepare_next) for _ in range(prefetch_batches)
        )
        while pending:
            prepared = pending.popleft().result()
            if prepared is None:
                break
            pending.append(pool.submit(prepare_next))
            yield _score_batch(prepared, scorer)


def iter_scored_video_batches(
    path: str,
    scorer: ArniqaCsiqScorer,
    *,
    batch_size: int,
    prefetch_batches: int,
    sharpness_short_edge: int | None = None,
) -> Iterator[ScoredTimedBatch]:
    yield from iter_scored_frame_batches(
        iter_timed_video_frame_batches(path, batch_size),
        scorer,
        prefetch_batches=prefetch_batches,
        sharpness_short_edge=sharpness_short_edge,
    )
