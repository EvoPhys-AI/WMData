from functools import lru_cache
import math
from pathlib import Path
import cupy as cp
import numpy as np

class Kernels:

    def __init__(self):
        module = cp.RawModule(code=Path(__file__).with_name('kernels.cu').read_text(), options=('--std=c++17', '--fmad=false'))
        self.scanlines = module.get_function('scanline_lines')
        self.scanline_reduce = module.get_function('scanline_finish')
        self.scanline_reduce8 = module.get_function('scanline_finish8')

    def scanline_score(self, image, axis, config):
        assert image.dtype == cp.uint8 and image.flags.c_contiguous
        height, width, _ = image.shape
        along, across = (height, width) if axis == 0 else (width, height)
        partial = cp.empty((along - 1, 3), dtype=cp.float64)
        output = cp.empty((), dtype=cp.float64)
        self.scanlines((along - 1,), (128,), (image, partial, np.int32(width), np.int32(height), np.int32(axis), np.float32(config['scanline_gradient_threshold']), np.float32(config['scanline_coherence_ratio'])))
        self.scanline_reduce((1,), (128,), (partial, output, np.int32(along), np.int32(across), np.float64(config['scanline_anisotropy_offset']), np.float64(config['scanline_anisotropy_scale']), np.float64(config['scanline_gradient_offset']), np.float64(config['scanline_gradient_scale']), np.float64(config['scanline_coherent_fraction_scale'])))
        return output

    def scanline_scores8(self, images, config):
        assert len(images) == 8
        partials, dimensions = ([], [])
        for index, image in enumerate(images):
            assert image.dtype == cp.uint8 and image.flags.c_contiguous
            height, width, _ = image.shape
            axis = index // 4
            along, across = (height, width) if axis == 0 else (width, height)
            partial = cp.empty((along - 1, 3), dtype=cp.float64)
            self.scanlines((along - 1,), (128,), (image, partial, np.int32(width), np.int32(height), np.int32(axis), np.float32(config['scanline_gradient_threshold']), np.float32(config['scanline_coherence_ratio'])))
            partials.append(partial)
            dimensions.extend((np.int32(along), np.int32(across)))
        output = cp.empty(8, dtype=cp.float64)
        self.scanline_reduce8((8,), (128,), (*partials, output, *dimensions, np.float64(config['scanline_anisotropy_offset']), np.float64(config['scanline_anisotropy_scale']), np.float64(config['scanline_gradient_offset']), np.float64(config['scanline_gradient_scale']), np.float64(config['scanline_coherent_fraction_scale'])))
        return output
