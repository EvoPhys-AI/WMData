#include <cuda_runtime.h>
__device__ __forceinline__ float rgb_gray(const unsigned char* input, int offset) {
    const unsigned char* pixel = input + (long long)offset * 3;
    return pixel[0] * 0.2126f + pixel[1] * 0.7152f + pixel[2] * 0.0722f;
}

extern "C" __global__ void temporal_tiles(
    const unsigned char* current, const unsigned char* previous,
    unsigned int* counts, int width, int height, int grid_x, int grid_y) {
    __shared__ unsigned int partial[256];
    int tile_x = blockIdx.x, tile_y = blockIdx.y;
    int x0 = tile_x * (width / grid_x) + min(tile_x, width % grid_x);
    int x1 = (tile_x + 1) * (width / grid_x) + min(tile_x + 1, width % grid_x);
    int y0 = tile_y * (height / grid_y) + min(tile_y, height % grid_y);
    int y1 = (tile_y + 1) * (height / grid_y) + min(tile_y + 1, height % grid_y);
    int tile_width = (x1 - x0) * 3;
    unsigned int total = 0;
    for (int i = threadIdx.x; i < tile_width * (y1 - y0); i += blockDim.x) {
        int x = x0 * 3 + i % tile_width, y = y0 + i / tile_width;
        long long offset = (long long)y * width * 3 + x;
        total += abs((int)current[offset] - (int)previous[offset]);
    }
    partial[threadIdx.x] = total;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (threadIdx.x < step) partial[threadIdx.x] += partial[threadIdx.x + step];
        __syncthreads();
    }
    if (!threadIdx.x) counts[tile_y * grid_x + tile_x] = partial[0];
}

