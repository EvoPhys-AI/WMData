from functools import lru_cache
import math
from pathlib import Path
import cupy as cp
import numpy as np

class Kernels:

    def __init__(self):
        module = cp.RawModule(code=Path(__file__).with_name('kernels.cu').read_text(), options=('--std=c++17', '--fmad=false'))
        self.exposure = module.get_function('exposure_tiles_partial')
        self.exposure_finish = module.get_function('exposure_tiles_finish')

    def exposure_counts(self, image, floor_value=250, grid=8):
        height, width, _ = image.shape
        grid_x, grid_y = (min(grid, width), min(grid, height))
        counts = cp.empty((grid_y, grid_x), dtype=cp.uint32)
        splits = 8
        partial = cp.empty((grid_y, grid_x, splits), dtype=cp.uint32)
        self.exposure((grid_x, grid_y, splits), (256,), (image, partial, np.int32(width), np.int32(height), np.int32(grid_x), np.int32(grid_y), np.int32(floor_value)))
        self.exposure_finish(((grid_x * grid_y + 127) // 128,), (128,), (partial, counts, np.int32(grid_x * grid_y), np.int32(splits)))
        return counts
