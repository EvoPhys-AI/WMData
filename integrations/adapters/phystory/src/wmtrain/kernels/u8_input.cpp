#include <torch/extension.h>

torch::Tensor normalize_u8_cuda(torch::Tensor input, torch::Tensor table);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("normalize", &normalize_u8_cuda);
}
