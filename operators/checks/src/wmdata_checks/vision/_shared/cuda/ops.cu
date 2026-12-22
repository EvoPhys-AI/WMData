#include <cuda_runtime.h>
extern "C" __global__ void gather_scalar_values(
    const unsigned long long* addresses, double* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = *reinterpret_cast<const double*>(addresses[index]);
}


__device__ __forceinline__ float rgb_gray(const unsigned char* input, int offset) {
    const unsigned char* pixel = input + (long long)offset * 3;
    return pixel[0] * 0.2126f + pixel[1] * 0.7152f + pixel[2] * 0.0722f;
}


extern "C" __global__ void gray_tile_means(
    const float* input, float* output, int width, int height, int grid_x, int grid_y) {
    __shared__ double sums[128];
    int tx = blockIdx.x, ty = blockIdx.y;
    int x0 = tx * (width / grid_x) + min(tx, width % grid_x);
    int x1 = (tx + 1) * (width / grid_x) + min(tx + 1, width % grid_x);
    int y0 = ty * (height / grid_y) + min(ty, height % grid_y);
    int y1 = (ty + 1) * (height / grid_y) + min(ty + 1, height % grid_y);
    int tile_width = x1 - x0, size = tile_width * (y1 - y0);
    double sum = 0.0;
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        sum += input[(y0 + i / tile_width) * width + x0 + i % tile_width];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
        __syncthreads();
    }
    if (!threadIdx.x) output[ty * grid_x + tx] = __double2float_rn(sums[0] / size);
}


extern "C" __global__ void sws_horizontal(
    const unsigned char* input, short* output, long long pitch,
    int source_height, int target_width, int source_step,
    const int* positions, const short* coefficients, int taps) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= source_height * target_width) return;
    int x = index % target_width, y = index / target_width;
    int total = 0;
    for (int tap = 0; tap < taps; ++tap)
        total += input[(long long)y * pitch + (positions[x] + tap) * source_step]
                 * coefficients[x * taps + tap];
    output[index] = min(total >> 7, 32767);
}


extern "C" __global__ void sws_vertical_rgb601(
    const short* luma, const short* chroma_u, const short* chroma_v,
    unsigned char* output, int width, int height,
    const int* y_positions, const short* y_coefficients, int y_taps,
    const int* c_positions, const short* c_coefficients, int c_taps) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;
    int x = index % width, y = index / width;
    int Y = 1 << 18, U = 1 << 18, V = 1 << 18;
    for (int tap = 0; tap < y_taps; ++tap)
        Y += luma[(y_positions[y] + tap) * width + x] * y_coefficients[y * y_taps + tap];
    for (int tap = 0; tap < c_taps; ++tap) {
        int offset = (c_positions[y] + tap) * ((width + 1) / 2) + x / 2;
        int coefficient = c_coefficients[y * c_taps + tap];
        U += chroma_u[offset] * coefficient;
        V += chroma_v[offset] * coefficient;
    }
    Y >>= 19;
    U >>= 19;
    V >>= 19;
    constexpr int cy = 76309;
    constexpr int rv = 89830, bu = 113537, gu = -22049, gv = -45756;
    int offsets[3] = {(V * rv >> 16) - (rv >> 9),
                      (U * gu >> 16) - (gu >> 9) + (V * gv >> 16) - (gv >> 9),
                      (U * bu >> 16) - (bu >> 9)};
    constexpr int base = -384 * 65536 - 16 * 65536 + 326 * cy;
    for (int channel = 0; channel < 3; ++channel) {
        int value = ((Y + offsets[channel]) * cy + base + 32768) >> 16;
        output[index * 3 + channel] = min(255, max(0, value));
    }
}


extern "C" __global__ void nv12_rgb601(
    const unsigned char* input, unsigned char* output,
    int width, int height, long long pitch) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;
    int x = index % width, y = index / width;
    int luma = (((int)input[(long long)y * pitch + x] - 16) * 8 * 9539) >> 16;
    const unsigned char* chroma = input + (long long)(height + y / 2) * pitch + (x / 2) * 2;
    int u = ((int)chroma[0] - 128) * 8;
    int v = ((int)chroma[1] - 128) * 8;
    int r = luma + ((v * 13075) >> 16);
    int g = luma + ((u * -3209) >> 16) + ((v * -6660) >> 16);
    int b = luma + ((u * 16525) >> 16);
    output[index * 3] = min(255, max(0, r));
    output[index * 3 + 1] = min(255, max(0, g));
    output[index * 3 + 2] = min(255, max(0, b));
}


extern "C" __global__ void area_horizontal(
    const unsigned char* input, float* output, int source_width, int height,
    int target_width, const int* offsets, const int* indices, const float* weights) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= height * target_width * 3) return;
    int channel = index % 3;
    int x = (index / 3) % target_width;
    int y = index / (3 * target_width);
    float result = 0.0f;
    for (int i = offsets[x]; i < offsets[x + 1]; ++i)
        result += input[((long long)y * source_width + indices[i]) * 3 + channel] * weights[i];
    output[index] = result;
}


extern "C" __global__ void area_integer(
    const unsigned char* input, unsigned char* output, int source_width,
    int target_width, int target_height, int scale_x, int scale_y) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= target_width * target_height * 3) return;
    int channel = index % 3;
    int x0 = ((index / 3) % target_width) * scale_x;
    int y0 = (index / (3 * target_width)) * scale_y;
    int sum = 0;
    for (int y = 0; y < scale_y; ++y)
        for (int x = 0; x < scale_x; ++x)
            sum += input[((long long)(y0 + y) * source_width + x0 + x) * 3 + channel];
    int rounded = scale_x == 2 && scale_y == 2 ? (sum + 2) / 4
                  : __float2int_rn(sum * (1.0f / (scale_x * scale_y)));
    output[index] = min(255, max(0, rounded));
}


extern "C" __global__ void area_vertical(
    const float* input, unsigned char* output, int width, int target_height,
    const int* offsets, const int* indices, const float* weights) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= target_height * width * 3) return;
    int column = index % (width * 3);
    int y = index / (width * 3);
    float result = 0.0f;
    for (int i = offsets[y]; i < offsets[y + 1]; ++i)
        result += input[(long long)indices[i] * width * 3 + column] * weights[i];
    output[index] = min(255, max(0, __float2int_rn(result)));
}


extern "C" __global__ void area_vertical_u8(
    const unsigned char* input, unsigned char* output, int width, int target_height,
    const int* offsets, const int* indices, const float* weights) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= target_height * width * 3) return;
    int column = index % (width * 3);
    int y = index / (width * 3);
    float result = 0.0f;
    for (int i = offsets[y]; i < offsets[y + 1]; ++i)
        result += input[(long long)indices[i] * width * 3 + column] * weights[i];
    output[index] = min(255, max(0, __float2int_rn(result)));
}


extern "C" __global__ void gray_histogram(const float* input, unsigned int* counts, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;
    int value = min(255, max(0, __float2int_rn(input[index])));
    unsigned int peers = __match_any_sync(__activemask(), value);
    if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(counts + value, __popc(peers));
}

