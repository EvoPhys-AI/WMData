#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

__global__ void fill_table(at::BFloat16* table) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const at::BFloat16 shifted=__uint_as_float(i<<16)+0.0f;
    const float value=float(shifted);
    table[i]=at::BFloat16(value/(1.0f+expf(-value)));
}

template<bool CHANNELS_LAST, bool SILU>
__global__ void norm_lut_kernel(const at::BFloat16* x,
    const at::BFloat16* norm, const at::BFloat16* gamma, at::BFloat16* out,
    const at::BFloat16* table, int n, int channels, int spatial, float scale) {
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const int i=(blockIdx.x*blockDim.x*4)+threadIdx.x+j*blockDim.x;
        if (i>=n) continue;
        const int c=CHANNELS_LAST ? i%channels : (i/spatial)%channels;
        const int row=CHANNELS_LAST ? i/channels : (i/(channels*spatial))*spatial+i%spatial;
        const at::BFloat16 divided=__fdiv_rn(float(x[i]),float(norm[row]));
        const at::BFloat16 scaled=__fmul_rn(float(divided),scale);
        const at::BFloat16 weighted=__fmul_rn(float(scaled),float(gamma[c]));
        const at::BFloat16 shifted=float(weighted)+0.0f;
        out[i]=SILU ? table[shifted.x] : shifted;
    }
}

torch::Tensor make_table(torch::Tensor reference) {
    const c10::cuda::CUDAGuard guard(reference.device());
    auto table=torch::empty({65536},reference.options());
    fill_table<<<256,256,0,at::cuda::getCurrentCUDAStream()>>>(table.data_ptr<at::BFloat16>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return table;
}


union alignas(16) Bf16x8 {
    uint4 words;
    at::BFloat16 values[8];
};

template<int CHANNELS, bool SILU>
__global__ void norm_vector_lut_kernel(const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ norm, const at::BFloat16* __restrict__ gamma,
    at::BFloat16* __restrict__ out, const at::BFloat16* __restrict__ table,
    int nvec, int channels, float scale) {
    const int vec=blockIdx.x*blockDim.x+threadIdx.x;
    if (vec>=nvec) return;
    const int cv=(CHANNELS ? CHANNELS : channels)/8;
    const int row=vec/cv, channel_vec=vec%cv;
    Bf16x8 input, weight, result;
    input.words=reinterpret_cast<const uint4*>(x)[vec];
    weight.words=reinterpret_cast<const uint4*>(gamma)[channel_vec];
    const float denominator=float(norm[row]);
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const at::BFloat16 divided=__fdiv_rn(float(input.values[j]),denominator);
        const at::BFloat16 scaled=__fmul_rn(float(divided),scale);
        const at::BFloat16 weighted=__fmul_rn(float(scaled),float(weight.values[j]));
        const at::BFloat16 shifted=float(weighted)+0.0f;
        result.values[j]=SILU ? table[shifted.x] : shifted;
    }
    reinterpret_cast<uint4*>(out)[vec]=result.words;
}

torch::Tensor forward(torch::Tensor x, torch::Tensor norm, torch::Tensor gamma,
                      torch::Tensor table, double scale, bool silu) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type()==at::kBFloat16);
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(norm.is_cuda() && norm.scalar_type()==at::kBFloat16 && norm.is_contiguous());
    TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type()==at::kBFloat16 && gamma.is_contiguous());
    TORCH_CHECK(table.is_cuda() && table.scalar_type()==at::kBFloat16 && table.numel()==65536);
    const bool cl=(x.dim()==5 && x.is_contiguous(at::MemoryFormat::ChannelsLast3d)) ||
                  (x.dim()==4 && x.is_contiguous(at::MemoryFormat::ChannelsLast));
    TORCH_CHECK(cl || x.is_contiguous());
    TORCH_CHECK(x.numel()<=INT_MAX);
    const int n=x.numel(),channels=x.size(1),spatial=n/(x.size(0)*channels);
    TORCH_CHECK(gamma.numel()==channels && norm.numel()==x.size(0)*spatial);
    auto out=torch::empty_like(x);
    auto stream=at::cuda::getCurrentCUDAStream();
    const int blocks=(n+1023)/1024;
    #define LAUNCH(CL, SI) norm_lut_kernel<CL,SI><<<blocks,256,0,stream>>>( \
        x.data_ptr<at::BFloat16>(),norm.data_ptr<at::BFloat16>(),gamma.data_ptr<at::BFloat16>(), \
        out.data_ptr<at::BFloat16>(),table.data_ptr<at::BFloat16>(),n,channels,spatial,float(scale))
    const bool aligned=(reinterpret_cast<uintptr_t>(x.data_ptr())%16==0) &&
                       (reinterpret_cast<uintptr_t>(gamma.data_ptr())%16==0);
    if (cl && channels%8==0 && aligned) {
        #define VECTOR(C,SI) norm_vector_lut_kernel<C,SI><<<(n/8+255)/256,256,0,stream>>>( \
            x.data_ptr<at::BFloat16>(),norm.data_ptr<at::BFloat16>(),gamma.data_ptr<at::BFloat16>(), \
            out.data_ptr<at::BFloat16>(),table.data_ptr<at::BFloat16>(),n/8,channels,float(scale))
        #define DISPATCH(C) if(silu) {VECTOR(C,true);} else {VECTOR(C,false);}
        if(channels==256) {DISPATCH(256);}
        else if(channels==512) {DISPATCH(512);}
        else if(channels==1024) {DISPATCH(1024);}
        else {DISPATCH(0);}
        #undef VECTOR
        #undef DISPATCH
    }
    else if (cl) { if(silu) {LAUNCH(true,true);} else {LAUNCH(true,false);} }
    else { if(silu) {LAUNCH(false,true);} else {LAUNCH(false,false);} }
    #undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("forward",&forward);
    m.def("make_table",&make_table);
}
