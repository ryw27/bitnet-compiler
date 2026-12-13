#include "ternary_kernel.h"
#include "quantization.h"
#include <cmath>
#include <torch/extension.h>
#include <torch/library.h>

void projection(const int8_t* input, const int8_t* weights, int32_t* output, int64_t in_height,
                int64_t in_width, int64_t w_height, int64_t w_width) {
    int64_t out_width = w_width;
    int64_t out_height = in_height;
    at::parallel_for(0, out_width, bitnet::grain_size(out_width), [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            for (int64_t i = 0; i < out_height; ++i) {
                int32_t pvalue = 0;
                for (int64_t k = 0; k < in_width; ++k) {
                    int8_t weight_val = weights[j * in_width + k];
                    switch (weight_val) {
                    case 1:
                        pvalue += input[i * in_width + k];
                        break;
                    case -1:
                        pvalue -= input[i * in_width + k];
                        break;
                    case 0:
                        break;
                    }
                }
                output[i * out_width + j] = pvalue;
            }
        }
    });
}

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
    const int64_t out_cols = weights.size(0);

    // projection() only handles -1/0/1 and would silently skip anything else.
    const at::Tensor ternary_weights = weights.to(torch::kInt8);
    TORCH_CHECK(ternary_weights.abs().le(1).all().item<bool>() &&
                    ternary_weights.to(torch::kFloat).equal(weights),
                "Weights must be ternary (-1, 0, 1)");

    at::Tensor quantized = torch::empty({rows, cols}, torch::kInt8);
    at::Tensor inv_scale = torch::empty({rows}, torch::kFloat); // one scale per token
    at::Tensor product = torch::empty({rows, out_cols}, torch::kInt32);
    at::Tensor out = torch::empty({rows, out_cols}, torch::kFloat);

    quant::quantize_activations(activations.data_ptr<float>(), quantized.data_ptr<int8_t>(),
                                inv_scale.data_ptr<float>(), rows, cols);
    projection(quantized.data_ptr<int8_t>(), ternary_weights.data_ptr<int8_t>(),
               product.data_ptr<int32_t>(), rows, cols, cols, out_cols);
    // Row r of the product comes from token r, so it is scaled by that token's inv_scale.
    quant::dequantize_activations(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(),
                                  out.data_ptr<float>(), rows, out_cols);

    std::vector<int64_t> out_shape = activations.sizes().vec();
    out_shape.back() = out_cols;
    return out.view(out_shape);
}

TORCH_LIBRARY(bitnet_cpp, m) { m.def("ternary_linear(Tensor x, Tensor w) -> Tensor"); }
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) { m.impl("ternary_linear", &kernel); }