from functools import lru_cache
import math
from pathlib import Path
import cupy as cp
import numpy as np
from .sws_weights import bilinear_weights

@lru_cache(maxsize=None)
def sws_device_weights(source, target, source_position, bits, alignment):
    positions, coefficients = bilinear_weights(source, target, source_position, 128, bits, alignment)
    return (cp.asarray(positions), cp.asarray(coefficients))

@lru_cache(maxsize=None)
def area_weights(source, target):
    scale = source / target
    offsets = [0]
    indices, weights = ([], [])
    for index in range(target):
        left, right = (index * scale, (index + 1) * scale)
        for pixel in range(math.floor(left), min(source, math.ceil(right))):
            overlap = min(right, pixel + 1) - max(left, pixel)
            if overlap > 0.001:
                indices.append(pixel)
                weights.append(overlap / min(scale, source - left))
        offsets.append(len(indices))
    return (cp.asarray(offsets, dtype=cp.int32), cp.asarray(indices, dtype=cp.int32), cp.asarray(weights, dtype=cp.float32))

class ImageKernels:

    def __init__(self):
        module = cp.RawModule(code=Path(__file__).with_suffix('.cu').read_text(), options=('--std=c++17', '--fmad=false'))
        self.convert = module.get_function('nv12_rgb601')
        self.sws_horizontal = module.get_function('sws_horizontal')
        self.sws_vertical = module.get_function('sws_vertical_rgb601')
        self.horizontal = module.get_function('area_horizontal')
        self.integer = module.get_function('area_integer')
        self.vertical = module.get_function('area_vertical')
        self.vertical_u8 = module.get_function('area_vertical_u8')
        self.gray_hist = module.get_function('gray_histogram')
        self.tile_means = module.get_function('gray_tile_means')
        self.gather_scalars = module.get_function('gather_scalar_values')
        from ...rgb_stripe.kernels import Kernels as RgbStripe
        self.rgb_stripe = RgbStripe()
        from ...overexposure.kernels import Kernels as Overexposure
        self.overexposure = Overexposure()
        from ...image_static.kernels import Kernels as ImageStatic
        self.image_static = ImageStatic()

    def nv12_rgb(self, frame, width, height):
        assert frame.dtype == cp.uint8 and frame.ndim == 2
        assert frame.shape == (height * 3 // 2, width)
        output = cp.empty((height, width, 3), dtype=cp.uint8)
        size = width * height
        self.convert(((size + 255) // 256,), (256,), (frame, output, np.int32(width), np.int32(height), np.int64(frame.strides[0])))
        return output

    def nv12_screen(self, frame, width, height, maximum_side=192):
        assert frame.dtype == cp.uint8 and frame.shape == (height * 3 // 2, width)
        assert width % 2 == 0 and height % 2 == 0
        scale = min(1.0, maximum_side / max(width, height))
        if scale == 1.0:
            return self.nv12_rgb(frame, width, height)
        target_width = max(8, round(width * scale))
        target_height = max(8, round(height * scale))
        target_chroma_width = (target_width + 1) // 2
        buffers = []
        planes = [(frame[:height], width, height, target_width, 1, 128), (frame[height:, 0:], width // 2, height // 2, target_chroma_width, 2, 64), (frame[height:, 1:], width // 2, height // 2, target_chroma_width, 2, 64)]
        for plane, source_width, source_height, output_width, step, position in planes:
            positions, coefficients = sws_device_weights(source_width, output_width, position, 14, 4)
            buffer = cp.empty((source_height, output_width), dtype=cp.int16)
            self.sws_horizontal(((buffer.size + 255) // 256,), (256,), (plane, buffer, np.int64(frame.strides[0]), np.int32(source_height), np.int32(output_width), np.int32(step), positions, coefficients, np.int32(coefficients.shape[1])))
            buffers.append(buffer)
        y_positions, y_coefficients = sws_device_weights(height, target_height, 128, 12, 2)
        c_positions, c_coefficients = sws_device_weights(height // 2, target_height, 128, 12, 2)
        output = cp.empty((target_height, target_width, 3), dtype=cp.uint8)
        size = target_width * target_height
        self.sws_vertical(((size + 255) // 256,), (256,), (*buffers, output, np.int32(target_width), np.int32(target_height), y_positions, y_coefficients, np.int32(y_coefficients.shape[1]), c_positions, c_coefficients, np.int32(c_coefficients.shape[1])))
        return output

    def resize(self, image, width, height):
        return self.resize_many(image, [(width, height)])[0]

    def resize_many(self, image, sizes):
        source_height, source_width, channels = image.shape
        assert image.dtype == cp.uint8 and image.flags.c_contiguous and (channels == 3)
        horizontal = {}
        results = []
        for width, height in sizes:
            if (width, height) == (source_width, source_height):
                results.append(image)
                continue
            assert width <= source_width and height <= source_height
            if source_width % width == 0 and source_height % height == 0:
                output = cp.empty((height, width, 3), dtype=cp.uint8)
                self.integer(((output.size + 255) // 256,), (256,), (image, output, np.int32(source_width), np.int32(width), np.int32(height), np.int32(source_width // width), np.int32(source_height // height)))
                results.append(output)
                continue
            if width == source_width:
                output = cp.empty((height, width, 3), dtype=cp.uint8)
                weights = area_weights(source_height, height)
                self.vertical_u8(((output.size + 255) // 256,), (256,), (image, output, np.int32(width), np.int32(height), *weights))
                results.append(output)
                continue
            if width not in horizontal:
                buffer = cp.empty((source_height, width, 3), dtype=cp.float32)
                weights = area_weights(source_width, width)
                self.horizontal(((buffer.size + 255) // 256,), (256,), (image, buffer, np.int32(source_width), np.int32(source_height), np.int32(width), *weights))
                horizontal[width] = buffer
            output = cp.empty((height, width, 3), dtype=cp.uint8)
            weights = area_weights(source_height, height)
            self.vertical(((output.size + 255) // 256,), (256,), (horizontal[width], output, np.int32(width), np.int32(height), *weights))
            results.append(output)
        return results

    def gray_histogram(self, gray):
        assert gray.dtype == cp.float32 and gray.flags.c_contiguous
        counts = cp.zeros(256, dtype=cp.uint32)
        self.gray_hist(((gray.size + 255) // 256,), (256,), (gray, counts, np.int32(gray.size)))
        return counts

    def gray_tile_means(self, gray, grid=8):
        assert gray.dtype == cp.float32 and gray.flags.c_contiguous
        height, width = gray.shape
        grid_x, grid_y = (min(grid, width), min(grid, height))
        output = cp.empty((grid_y, grid_x), dtype=cp.float32)
        self.tile_means((grid_x, grid_y), (128,), (gray, output, np.int32(width), np.int32(height), np.int32(grid_x), np.int32(grid_y)))
        return output

    def scanline_score(self, *args, **kwargs):
        return self.rgb_stripe.scanline_score(*args, **kwargs)

    def scanline_scores8(self, *args, **kwargs):
        return self.rgb_stripe.scanline_scores8(*args, **kwargs)

    def exposure_counts(self, *args, **kwargs):
        return self.overexposure.exposure_counts(*args, **kwargs)

    def temporal_counts(self, *args, **kwargs):
        return self.image_static.temporal_counts(*args, **kwargs)
