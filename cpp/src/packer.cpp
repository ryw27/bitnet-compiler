#include "packer.h"

#include <torch/library.h>

torch::Tensor pack_weights(const torch::Tensor& weight) {
    // Placeholder: real ternary packing lands here later.
    return weight;
}

TORCH_LIBRARY_FRAGMENT(bitnet_cpp, m) {
    m.def("pack_weights(Tensor weight) -> Tensor");
}
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) {
    m.impl("pack_weights", &pack_weights);
}
