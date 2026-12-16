#include "ternary_kernel.h"
#include "avx_kernel.h"
#include "parallel_kernel.h"

#include <torch/extension.h>
#include <torch/library.h>
#include <vector>

// TODO: Very primitive combination
// TODO: More sophisticated concurrency design?
torch::Tensor combined_kernel(const torch::Tensor& input, const torch::Tensor& weights) {
    TORCH_CHECK(input.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(input.is_contiguous(), "Activations must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "Weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2, "Activations must have at least 2 dimensions");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kByte, "Weights must be uint8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    const int64_t packed_in_features = weights.size(1);
    TORCH_CHECK(packed_in_features * 4 == in_features, "in_features mismatch");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));

    const c10::BFloat16* x_ptr = input.data_ptr<c10::BFloat16>();
    const uint8_t* w_ptr = weights.data_ptr<uint8_t>();
    c10::BFloat16* out_ptr = out.data_ptr<c10::BFloat16>();

    at::parallel_for(0, num_rows, 1, [&](int64_t begin, int64_t end) {
        avx_kernel_rows(x_ptr, w_ptr, out_ptr, begin, end, in_features, out_features,
                        packed_in_features);
    });
    return out;
}

TORCH_LIBRARY(bitnet_cpp, m) {
    m.def("parallel_kernel(Tensor activations, Tensor weights) -> Tensor");
    m.def("avx_kernel(Tensor activations, Tensor weights) -> Tensor");
    m.def("combined_kernel(Tensor activations, Tensor weights) -> Tensor");
}

TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) {
    m.impl("parallel_kernel", &parallel_kernel);
    m.impl("avx_kernel", &avx_kernel);
    m.impl("combined_kernel", &combined_kernel);
}
