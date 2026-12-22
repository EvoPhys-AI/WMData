#include <cuda_runtime.h>
__device__ __forceinline__ float rgb_gray(const unsigned char* input, int offset) {
    const unsigned char* pixel = input + (long long)offset * 3;
    return pixel[0] * 0.2126f + pixel[1] * 0.7152f + pixel[2] * 0.0722f;
}

extern "C" __global__ void exposure_tiles_partial(
    const unsigned char* input, unsigned int* counts, int width, int height,
    int grid_x, int grid_y, int floor_value) {
    __shared__ unsigned int partial[256];
    int tile_x = blockIdx.x, tile_y = blockIdx.y;
    int x0 = tile_x * width / grid_x, x1 = (tile_x + 1) * width / grid_x;
    int y0 = tile_y * height / grid_y, y1 = (tile_y + 1) * height / grid_y;
    int tile_width = x1 - x0;
    unsigned int count = 0;
    for (int i = blockIdx.z * blockDim.x + threadIdx.x;
         i < tile_width * (y1 - y0); i += blockDim.x * gridDim.z) {
        int x = x0 + i % tile_width, y = y0 + i / tile_width;
        const unsigned char* pixel = input + ((long long)y * width + x) * 3;
        count += pixel[0] >= floor_value && pixel[1] >= floor_value && pixel[2] >= floor_value;
    }
    partial[threadIdx.x] = count;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (threadIdx.x < step) partial[threadIdx.x] += partial[threadIdx.x + step];
        __syncthreads();
    }
    if (!threadIdx.x) counts[(tile_y * grid_x + tile_x) * gridDim.z + blockIdx.z] = partial[0];
}


extern "C" __global__ void exposure_tiles_finish(
    const unsigned int* partial, unsigned int* counts, int tiles, int splits) {
    int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= tiles) return;
    unsigned int total = 0;
    for (int split = 0; split < splits; ++split)
        total += partial[tile * splits + split];
    counts[tile] = total;
}

