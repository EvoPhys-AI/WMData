#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

__global__ void normalize_u8_kernel(const unsigned char* input,
                                   const __nv_bfloat16* table,
                                   __nv_bfloat16* output, int64_t count) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = table[input[index]];
}

torch::Tensor normalize_u8_cuda(torch::Tensor input, torch::Tensor table) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == at::kByte);
    TORCH_CHECK(table.device() == input.device() && table.is_contiguous()
                && table.scalar_type() == at::kBFloat16 && table.numel() == 256);
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty(input.sizes(), input.options().dtype(at::kBFloat16));
    auto count = input.numel();
    if (count == 0) return output;
    normalize_u8_kernel<<<(count + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<unsigned char>(), reinterpret_cast<const __nv_bfloat16*>(table.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
