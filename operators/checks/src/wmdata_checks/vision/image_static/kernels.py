from functools import lru_cache
import math
from pathlib import Path
import cupy as cp
import numpy as np

class Kernels:

    def __init__(self):
        module = cp.RawModule(code=Path(__file__).with_name('kernels.cu').read_text(), options=('--std=c++17', '--fmad=false'))
        self.temporal = module.get_function('temporal_tiles')

    def temporal_counts(self, current, previous, grid=8):
        assert current.shape == previous.shape and current.dtype == previous.dtype == cp.uint8
        assert current.flags.c_contiguous and previous.flags.c_contiguous
        height, width, _ = current.shape
        grid_x, grid_y = (min(grid, width), min(grid, height))
        counts = cp.empty((grid_y, grid_x), dtype=cp.uint32)
        self.temporal((grid_x, grid_y), (256,), (current, previous, counts, np.int32(width), np.int32(height), np.int32(grid_x), np.int32(grid_y)))
        return counts
