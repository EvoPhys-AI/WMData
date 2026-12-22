#include <cuda_runtime.h>

__device__ __forceinline__ double norm3(double x, double y, double z) {
    return sqrt((x * x + y * y) + z * z);
}

extern "C" __global__ void wrist_distances(const double* positions, double* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double* p = positions + (long long)i * 6;
    bool valid = true;
    for (int j = 0; j < 6; ++j) valid &= isfinite(p[j]);
    output[i * 2] = valid;
    output[i * 2 + 1] = valid ? norm3(p[3] - p[0], p[4] - p[1], p[5] - p[2]) : nan("");
}
