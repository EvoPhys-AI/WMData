#include <cuda_runtime.h>
__device__ __forceinline__ float rgb_gray(const unsigned char* input, int offset) {
    const unsigned char* pixel = input + (long long)offset * 3;
    return pixel[0] * 0.2126f + pixel[1] * 0.7152f + pixel[2] * 0.0722f;
}

extern "C" __global__ void scanline_lines(
    const unsigned char* input, double* partial, int width, int height, int axis,
    float gradient_threshold, float coherence_ratio) {
    __shared__ double sums[3][128];
    int line = blockIdx.x;
    int along = axis == 0 ? height : width;
    int across = axis == 0 ? width : height;
    double gradient_sum = 0.0, square_sum = 0.0, orthogonal_sum = 0.0;
    for (int i = threadIdx.x; i < across; i += blockDim.x) {
        int index = axis == 0 ? line * width + i : i * width + line;
        float value = rgb_gray(input, index);
        float gradient = fabsf(rgb_gray(input, index + (axis == 0 ? width : 1)) - value);
        gradient_sum += gradient;
        square_sum += (double)gradient * gradient;
        if (i + 1 < across) {
            orthogonal_sum += fabsf(rgb_gray(input, index + (axis == 0 ? 1 : width)) - value);
            if (line == 0) {
                int last = axis == 0 ? (height - 1) * width + i : i * width + width - 1;
                orthogonal_sum += fabsf(rgb_gray(input, last + (axis == 0 ? 1 : width)) - rgb_gray(input, last));
            }
        }
    }
    sums[0][threadIdx.x] = gradient_sum;
    sums[1][threadIdx.x] = square_sum;
    sums[2][threadIdx.x] = orthogonal_sum;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (threadIdx.x < step)
            for (int field = 0; field < 3; ++field)
                sums[field][threadIdx.x] += sums[field][threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double mean = sums[0][0] / across;
        float line_mean = __double2float_rn(mean);
        float line_std = __double2float_rn(sqrt(fmax(0.0, sums[1][0] / across - mean * mean)));
        float ratio = __fdiv_rn(line_mean, fmaxf(line_std, 1.0f));
        partial[line * 3] = sums[0][0];
        partial[line * 3 + 1] = sums[2][0];
        partial[line * 3 + 2] = line_mean >= gradient_threshold && ratio >= coherence_ratio;
    }
}


extern "C" __global__ void scanline_finish(
    const double* partial, double* output, int along, int across,
    double anisotropy_offset, double anisotropy_scale,
    double gradient_offset, double gradient_scale, double fraction_scale) {
    __shared__ double sums[3][128];
    double primary = 0.0, orthogonal = 0.0, coherent = 0.0;
    for (int line = threadIdx.x; line < along - 1; line += blockDim.x) {
        primary += partial[line * 3];
        orthogonal += partial[line * 3 + 1];
        coherent += partial[line * 3 + 2];
    }
    sums[0][threadIdx.x] = primary;
    sums[1][threadIdx.x] = orthogonal;
    sums[2][threadIdx.x] = coherent;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (threadIdx.x < step)
            for (int field = 0; field < 3; ++field)
                sums[field][threadIdx.x] += sums[field][threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double p = __double2float_rn(sums[0][0] / ((along - 1) * across));
        double o = __double2float_rn(sums[1][0] / (along * (across - 1)));
        double a = fmin(1.0, fmax(0.0, (p / fmax(o, 1.0) - anisotropy_offset) / anisotropy_scale));
        double g = fmin(1.0, fmax(0.0, (p - gradient_offset) / gradient_scale));
        double f = fmin(1.0, fmax(0.0, (sums[2][0] / (along - 1)) / fraction_scale));
        output[0] = 0.40 * a + 0.25 * g + 0.35 * f;
    }
}


extern "C" __global__ void scanline_finish8(
    const double* partial0, const double* partial1, const double* partial2, const double* partial3,
    const double* partial4, const double* partial5, const double* partial6, const double* partial7,
    double* output,
    int along0, int across0, int along1, int across1, int along2, int across2, int along3, int across3,
    int along4, int across4, int along5, int across5, int along6, int across6, int along7, int across7,
    double anisotropy_offset, double anisotropy_scale,
    double gradient_offset, double gradient_scale, double fraction_scale) {
    const double* partial;
    int along, across;
    switch (blockIdx.x) {
        case 0: partial = partial0; along = along0; across = across0; break;
        case 1: partial = partial1; along = along1; across = across1; break;
        case 2: partial = partial2; along = along2; across = across2; break;
        case 3: partial = partial3; along = along3; across = across3; break;
        case 4: partial = partial4; along = along4; across = across4; break;
        case 5: partial = partial5; along = along5; across = across5; break;
        case 6: partial = partial6; along = along6; across = across6; break;
        default: partial = partial7; along = along7; across = across7; break;
    }
    output += blockIdx.x;
    __shared__ double sums[3][128];
    double primary = 0.0, orthogonal = 0.0, coherent = 0.0;
    for (int line = threadIdx.x; line < along - 1; line += blockDim.x) {
        primary += partial[line * 3];
        orthogonal += partial[line * 3 + 1];
        coherent += partial[line * 3 + 2];
    }
    sums[0][threadIdx.x] = primary;
    sums[1][threadIdx.x] = orthogonal;
    sums[2][threadIdx.x] = coherent;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (threadIdx.x < step)
            for (int field = 0; field < 3; ++field)
                sums[field][threadIdx.x] += sums[field][threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double p = __double2float_rn(sums[0][0] / ((along - 1) * across));
        double o = __double2float_rn(sums[1][0] / (along * (across - 1)));
        double a = fmin(1.0, fmax(0.0, (p / fmax(o, 1.0) - anisotropy_offset) / anisotropy_scale));
        double g = fmin(1.0, fmax(0.0, (p - gradient_offset) / gradient_scale));
        double f = fmin(1.0, fmax(0.0, (sums[2][0] / (along - 1)) / fraction_scale));
        output[0] = 0.40 * a + 0.25 * g + 0.35 * f;
    }
}

