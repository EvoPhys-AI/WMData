#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

union alignas(16) Bf16x8 { uint4 words; at::BFloat16 values[8]; };

template<bool SILU>
__global__ void norm_ring_kernel(const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ norm, const at::BFloat16* __restrict__ gamma,
    at::BFloat16* __restrict__ output, const at::BFloat16* __restrict__ table,
    int vectors, int channels, int spatial, int prefix_spatial, float scale) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vectors) return;
    int channel_vectors = channels / 8;
    int row = index / channel_vectors;
    int channel_vector = index % channel_vectors;
    int batch = row / spatial;
    Bf16x8 value, weight, result;
    value.words = reinterpret_cast<const uint4*>(x)[index];
    weight.words = reinterpret_cast<const uint4*>(gamma)[channel_vector];
    float denominator = float(norm[row]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const at::BFloat16 divided = __fdiv_rn(float(value.values[i]), denominator);
        const at::BFloat16 scaled = __fmul_rn(float(divided), scale);
        const at::BFloat16 weighted = __fmul_rn(float(scaled), float(weight.values[i]));
        const at::BFloat16 shifted = float(weighted) + 0.0f;
        result.values[i] = SILU ? table[shifted.x] : shifted;
    }
    reinterpret_cast<uint4*>(output)[index + batch * prefix_spatial * channel_vectors] = result.words;
}

std::vector<torch::Tensor> forward(torch::Tensor x, torch::Tensor norm,
    torch::Tensor gamma, torch::Tensor table, double scale, bool silu) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 5);
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast3d) && x.size(1) % 8 == 0);
    const c10::cuda::CUDAGuard guard(x.device());
    auto buffer = torch::empty({x.size(0), x.size(1), x.size(2) + 2, x.size(3), x.size(4)},
                              x.options().memory_format(at::MemoryFormat::ChannelsLast3d));
    auto view = buffer.narrow(2, 2, x.size(2));
    int vectors = x.numel() / 8;
    int spatial = x.size(2) * x.size(3) * x.size(4);
    int prefix = 2 * x.size(3) * x.size(4);
    auto stream = at::cuda::getCurrentCUDAStream();
    #define RUN(SI) norm_ring_kernel<SI><<<(vectors+255)/256,256,0,stream>>>( \
        x.data_ptr<at::BFloat16>(), norm.data_ptr<at::BFloat16>(), gamma.data_ptr<at::BFloat16>(), \
        view.data_ptr<at::BFloat16>(), table.data_ptr<at::BFloat16>(), \
        vectors, x.size(1), spatial, prefix, float(scale))
    if (silu) { RUN(true); } else { RUN(false); }
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {view, buffer};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
