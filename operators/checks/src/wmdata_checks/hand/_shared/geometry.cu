#include <cuda_runtime.h>

__device__ __forceinline__ double norm3(double x, double y, double z) {
    return sqrt((x * x + y * y) + z * z);
}

extern "C" __global__ void finite_payloads(
    const double* values, const long long* offsets, unsigned char* finite) {
    __shared__ unsigned int flags[128];
    int payload = blockIdx.x;
    unsigned int good = 1;
    for (long long i = offsets[payload] + threadIdx.x; i < offsets[payload + 1]; i += 128)
        good &= isfinite(values[i]);
    flags[threadIdx.x] = good;
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (threadIdx.x < step) flags[threadIdx.x] &= flags[threadIdx.x + step];
        __syncthreads();
    }
    if (!threadIdx.x) finite[payload] = flags[0];
}

extern "C" __global__ void skeleton_lengths(
    const double* points, const long long* groups, const int* edges,
    double* lengths, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count * 20) return;
    int sample = index / 20, bone = index % 20;
    if (groups[sample] < 0) {
        lengths[index] = nan("");
        return;
    }
    const double* a = points + (long long)sample * 63 + edges[bone * 2] * 3;
    const double* b = points + (long long)sample * 63 + edges[bone * 2 + 1] * 3;
    lengths[index] = norm3(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
}

extern "C" __global__ void quality_edges(
    const double* points, const long long* times, const long long* groups,
    const double* lengths, double* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double* row = output + (long long)i * 124;
    for (int j = 0; j < 124; ++j) row[j] = nan("");
    row[123] = 0;
    if (!i || groups[i] < 0 || groups[i] != groups[i - 1]) return;
    const double* before = points + (long long)(i - 1) * 63;
    const double* current = points + (long long)i * 63;
    double dt = (double)(times[i] - times[i - 1]) / 1e9;
    double displacement = norm3(current[0] - before[0], current[1] - before[1], current[2] - before[2]);
    row[0] = displacement;
    row[1] = displacement / dt;
    row[2] = dt;
    row[123] = isfinite(row[1]);
    const int palms[5] = {0, 5, 9, 13, 17};
    const int tips[5] = {4, 8, 12, 16, 20};
    for (int j = 0; j < 5; ++j) {
        for (int axis = 0; axis < 3; ++axis)
            row[3 + j * 3 + axis] = current[palms[j] * 3 + axis] - before[palms[j] * 3 + axis];
        int tip = tips[j] * 3;
        row[18 + j] = norm3(current[tip] - before[tip], current[tip + 1] - before[tip + 1],
                            current[tip + 2] - before[tip + 2]) / dt;
    }

    for (int bone = 0; bone < 20; ++bone) {
        double a = lengths[(long long)(i - 1) * 20 + bone];
        double b = lengths[(long long)i * 20 + bone];
        double delta = fabs(b - a), relative = delta / a;
        row[23 + bone * 4] = a;
        row[24 + bone * 4] = b;
        row[25 + bone * 4] = delta;
        row[26 + bone * 4] = relative;
    }

}

