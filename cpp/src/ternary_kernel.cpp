#include "ternary_kernel.h"
#include "quantization.h"
#include <cmath>
#include <torch/extension.h>
#include <torch/library.h>

torch::Tensor kernel(const torch::Tensor& activations, const torch::Tensor& weights) {
    TORCH_CHECK(activations.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(activations.is_contiguous(), "Activations must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "Weights must be contiguous");
    TORCH_CHECK(activations.dim() >= 2, "Activations must have at least 2 dimensions");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");
    TORCH_CHECK(activations.scalar_type() == torch::kFloat &&
                    weights.scalar_type() == torch::kFloat,
                "float32 only");

    const int64_t cols = activations.size(-1);
    TORCH_CHECK(weights.size(1) == cols, "in_features mismatch");

    if (cols == 0 || activations.numel() == 0) {
        return at::matmul(activations, weights.transpose(0, 1));
    }

    const int64_t rows = activations.numel() / cols;
    auto quantized = torch::empty(activations.sizes(), activations.options().dtype(torch::kInt8));
    auto dequantized = torch::empty_like(activations);

    const float inverse_scale = quant::quantize_activations(
        activations.data_ptr<float>(), quantized.data_ptr<int8_t>(), 8, rows, cols);

    quant::dequantize_activations(quantized.data_ptr<int8_t>(), dequantized.data_ptr<float>(),
                                  1.0F / inverse_scale, rows, cols);

    return at::matmul(dequantized, weights.transpose(0, 1));
}

TORCH_LIBRARY(bitnet_cpp, m) { m.def("ternary_linear(Tensor x, Tensor w) -> Tensor"); }
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) { m.impl("ternary_linear", &kernel); }