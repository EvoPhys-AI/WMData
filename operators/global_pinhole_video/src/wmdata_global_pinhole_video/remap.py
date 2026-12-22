"""Optional CUDA uint8 remapping with OpenCV's fixed-point interpolation."""
from __future__ import annotations

import numpy as np

_KERNEL = r'''
extern "C" __global__ void remap_bgr(
    const unsigned char* src, const short* xy, const unsigned short* fraction,
    unsigned char* dst, int width, int height, int pixels) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= pixels) return;
    int x = xy[2*i], y = xy[2*i+1];
    int fx = fraction[i] & 31, fy = fraction[i] >> 5;
    for (int c = 0; c < 3; ++c) {
        int sum = 0;
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                int sx = x + dx, sy = y + dy;
                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    int weight = (dx ? fx : 32-fx) * (dy ? fy : 32-fy);
                    sum += src[(sy*width+sx)*3+c] * weight;
                }
            }
        }
        dst[3*i+c] = (unsigned char)((sum + 512) >> 10);
    }
}
'''


# OpenCV 5's accurate float-map path uses two horizontal FP32 FMA
# operations, one vertical FP32 FMA and nearest-even uint8 conversion.
# Reference: opencv/5.0.0/modules/imgproc/src/warp_common.vector.hpp.
_FLOAT_KERNEL = r'''
extern "C" __global__ void remap_float_bgr(
    const unsigned char* src, const float* mx, const float* my,
    unsigned char* dst, int width, int height, int pixels) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= pixels) return;
    float sx = mx[i], sy = my[i];
    if (!isfinite(sx) || !isfinite(sy) || sx < -1 || sy < -1 ||
        sx >= width || sy >= height) {
        dst[3*i] = dst[3*i+1] = dst[3*i+2] = 0;
        return;
    }
    int x = (int)floorf(sx), y = (int)floorf(sy);
    float fx = sx - x, fy = sy - y;
    for (int c = 0; c < 3; ++c) {
        float p[4] = {0, 0, 0, 0};
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx)
                if (x+dx >= 0 && x+dx < width && y+dy >= 0 && y+dy < height)
                    p[2*dy+dx] = src[((y+dy)*width+x+dx)*3+c];
        float v0 = fmaf(fx, p[1]-p[0], p[0]);
        float v1 = fmaf(fx, p[3]-p[2], p[2]);
        int value = __float2int_rn(fmaf(fy, v1-v0, v0));
        dst[3*i+c] = (unsigned char)max(0, min(255, value));
    }
}
'''


def cuda_module():
    """Fail explicitly before creating output; CPU installations need no CuPy."""
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("CUDA backend requires the gpu extra (cupy-cuda13x)") from exc
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA device")
        cp.cuda.runtime.free(0)
    except Exception as exc:
        raise RuntimeError("CUDA backend requires an accessible CUDA device") from exc
    return cp


class CudaRemapper:
    """Upload static OpenCV maps once, then remap each BGR frame on CUDA."""
    def __init__(self, rectification):
        import cv2

        self.cp = cuda_module()
        self.rectification = rectification
        self.identity = getattr(rectification, "is_identity", False)
        if self.identity:
            return
        # convertMaps implements the same nearest-even 1/32-pixel quantization
        # and signed-short saturation used by cv2.remap with float maps.
        map1, map2 = rectification.map1, rectification.map2
        major = int(cv2.__version__.split(".")[0])
        self.float_maps = major >= 5 and map1.dtype == np.float32
        if self.float_maps:
            if cv2.getDefaultAlgorithmHint() != cv2.ALGO_HINT_ACCURATE:
                raise RuntimeError("CUDA float remap requires OpenCV's accurate default algorithm")
            if map1.ndim == 3:
                map1, map2 = map1[:, :, 0], map1[:, :, 1]
            self.shape = map1.shape + (3,)
            self.xy = self.cp.asarray(np.ascontiguousarray(map1))
            self.fraction = self.cp.asarray(np.ascontiguousarray(map2))
            self.output = self.cp.empty(self.shape, dtype=self.cp.uint8)
            self.kernel = self.cp.RawKernel(_FLOAT_KERNEL, "remap_float_bgr")
            self.kernel.compile()
            return
        xy, fraction = cv2.convertMaps(map1, map2, cv2.CV_16SC2)
        self.shape = fraction.shape + (3,)
        self.xy = self.cp.asarray(np.ascontiguousarray(xy))
        self.fraction = self.cp.asarray(np.ascontiguousarray(fraction))
        self.output = self.cp.empty(self.shape, dtype=self.cp.uint8)
        self.kernel = self.cp.RawKernel(_KERNEL, "remap_bgr")
        self.kernel.compile()

    def apply(self, image_bgr):
        self.rectification.validate_source_image(image_bgr)
        if image_bgr.dtype != np.uint8:
            raise ValueError("CUDA remap requires uint8 BGR input")
        source = self.cp.asarray(np.ascontiguousarray(image_bgr))
        if self.identity:
            return self.cp.asnumpy(source)
        height, width = image_bgr.shape[:2]
        pixels = self.shape[0] * self.shape[1]
        self.kernel(((pixels + 255) // 256,), (256,),
                    (source, self.xy, self.fraction, self.output,
                     np.int32(width), np.int32(height), np.int32(pixels)))
        return self.cp.asnumpy(self.output)


def make_remapper(rectification, backend):
    if backend == "cpu":
        return rectification
    if backend == "cuda":
        return CudaRemapper(rectification)
    raise ValueError("backend must be cpu or cuda")
