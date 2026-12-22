#include <cuda_runtime.h>
__device__ void sift_down(double* values, long long root, long long count) {
    for (long long child = root * 2 + 1; child < count; child = root * 2 + 1) {
        if (child + 1 < count && values[child] < values[child + 1]) ++child;
        if (values[root] >= values[child]) return;
        double temporary = values[root];
        values[root] = values[child];
        values[child] = temporary;
        root = child;
    }
}

__device__ void heap_sort(double* values, long long count) {
    for (long long i = count / 2; i > 0; --i) sift_down(values, i - 1, count);
    for (long long end = count - 1; end > 0; --end) {
        double temporary = values[0];
        values[0] = values[end];
        values[end] = temporary;
        sift_down(values, 0, end);
    }
}

__device__ double median_sorted(const double* values, long long count) {
    return count & 1 ? values[count / 2] : (values[count / 2 - 1] + values[count / 2]) / 2.0;
}

extern "C" __global__ void motion_baselines(
    const double* edges, const long long* tested, const long long* offsets,
    const long long* neighbors, double* scratch, double* output,
    int count, double multiplier) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    long long begin = offsets[i], size = offsets[i + 1] - begin;
    double* values = scratch + begin;
    for (long long j = 0; j < size; ++j) values[j] = edges[neighbors[begin + j] * 124 + 1];
    heap_sort(values, size);
    double median = median_sorted(values, size);
    for (long long j = 0; j < size; ++j) values[j] = fabs(values[j] - median);
    heap_sort(values, size);
    double mad = median_sorted(values, size);
    double upper = median + multiplier * 1.4826 * mad;
    double speed = edges[tested[i] * 124 + 1];
    bool close = speed == upper || (isfinite(speed) && isfinite(upper)
                                && fabs(speed - upper) <= 1e-9 + 1e-7 * fabs(upper));
    output[i * 4] = median;
    output[i * 4 + 1] = mad;
    output[i * 4 + 2] = upper;
    output[i * 4 + 3] = speed > upper && !close;
}

