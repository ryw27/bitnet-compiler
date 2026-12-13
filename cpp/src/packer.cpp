#include "packer.h"

#include <torch/library.h>

torch::Tensor pack_weights(const torch::Tensor& weight) {
    // Placeholder: own a contiguous copy. Real ternary packing lands here later.
    TORCH_CHECK(weight.defined(), "pack_weights: weight is undefined");
    TORCH_CHECK(weight.device().is_cpu(), "pack_weights: weight must be on CPU");
    TORCH_CHECK(weight.dim() == 2, "pack_weights: expected a 2D weight matrix");
    return weight.contiguous().clone();
}

TORCH_LIBRARY_FRAGMENT(bitnet_cpp, m) {
    m.def("pack_weights(Tensor weight) -> Tensor");
}
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) {
    m.impl("pack_weights", &pack_weights);
}
