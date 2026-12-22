#include <cuda_runtime.h>

struct ChromaticResult {
    double score, coverage, amplitude, boundaries, peak, coherence;
};

__device__ __forceinline__ double upper_one(double value) {
    return value > 1.0 ? 1.0 : value;
}

__device__ __forceinline__ ChromaticResult chromatic_result(
    double amplitude, double within, double boundaries,
    double denominator, double peakmax, double coverage) {
    double peak = denominator > 1e-8
        ? peakmax / (denominator < 1e-300 ? 1e-300 : denominator) : 0.0;
    double coherence = amplitude / (within < 1.0 ? 1.0 : within);
    double score = 0.30 * upper_one(amplitude / 48.0)
                 + 0.25 * upper_one(boundaries / 0.18)
                 + 0.25 * upper_one(peak / 0.50)
                 + 0.20 * upper_one(coherence / 1.35);
    return {score, coverage, amplitude, boundaries, peak, coherence};
}

extern "C" __global__ void chromatic_finish(
    const double* amplitude0, const double* within0, const double* boundaries0,
    const double* denominator0, const double* peakmax0, const double* coverage0,
    const double* amplitude1, const double* within1, const double* boundaries1,
    const double* denominator1, const double* peakmax1, const double* coverage1,
    double* output) {
    if (threadIdx.x) return;
    ChromaticResult first = chromatic_result(
        *amplitude0, *within0, *boundaries0, *denominator0, *peakmax0, *coverage0);
    ChromaticResult second = chromatic_result(
        *amplitude1, *within1, *boundaries1, *denominator1, *peakmax1, *coverage1);
    bool axis_zero = first.score >= second.score;
    ChromaticResult selected = axis_zero ? first : second;
    output[0] = selected.score;
    output[1] = selected.coverage;
    output[2] = selected.amplitude;
    output[3] = selected.boundaries;
    output[4] = selected.peak;
    output[5] = selected.coherence;
    output[6] = axis_zero ? 0.0 : 1.0;
}
