"""Exact integer RGB differences on the frozen NumPy tile partition."""

from functools import lru_cache

import cupy as cp
import numpy as np

from .._shared.cuda.arithmetic import host_values


@lru_cache(maxsize=None)
def split_areas(width, height, grid):
    widths = np.full(min(grid, width), width // min(grid, width), dtype=np.int32)
    heights = np.full(min(grid, height), height // min(grid, height), dtype=np.int32)
    widths[:width % len(widths)] += 1
    heights[:height % len(heights)] += 1
    return cp.asarray((heights[:, None] * widths[None, :] * 3).astype(np.float32))


def temporal_scores(kernels, current, previous):
    height, width, _ = current.shape
    counts = kernels.temporal_counts(current, previous)
    areas = split_areas(width, height, 8)
    return host_values(dict(mean=counts.sum().astype(cp.float32) / np.float32(current.size),
                            local=(counts.astype(cp.float32) / areas).max()))


def thumbnail(image,kernels,c):
    height,width=image.shape[:2]
    scale=min(1.0,c['analysis_max_side']/max(width,height))
    return kernels.resize_many(image,[(max(3,round(width*scale)),max(3,round(height*scale)))])[0]
