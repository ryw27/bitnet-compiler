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

/**TODO:
Implement ternary_linear(x, packed_weight, weight_scale):

Allocate 64-byte-aligned scratch buffer q_buf (std::aligned_alloc) for [M, K] int8 activations

Quantize all M rows via quantize_row_bf16_to_int8

Parallelize [M, N] output tiles with #pragma omp parallel for collapse(2)

Rescale float(dot) * act_scale[m] * weight_scale[n] in float32 and store as c10::BFloat16
 */
torch::Tensor kernel(const torch::Tensor& activations, const torch::Tensor& weights) {
    TORCH_CHECK(activations.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(activations.is_contiguous(), "Activations must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "Weights must be contiguous");
    TORCH_CHECK(activations.dim() >= 2, "Activations must have at least 2 dimensions");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");
    TORCH_CHECK(activations.scalar_type() == torch::kFloat ||
                    activations.scalar_type() == torch::kBFloat16,
                "Activations must be float32 or bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kInt8, "Weights must be int8");

    const int64_t cols = activations.size(-1);
    TORCH_CHECK(weights.size(1) == cols, "in_features mismatch");

    const int64_t out_cols = weights.size(0);
    std::vector<int64_t> out_shape = activations.sizes().vec();
    out_shape.back() = out_cols;

    if (activations.numel() == 0) {
        return torch::zeros(out_shape, activations.scalar_type());
    }

    const int64_t rows = activations.numel() / cols;

    const at::Tensor float_activations = activations.to(torch::kFloat);

    at::Tensor quantized = torch::empty({rows, cols}, torch::kInt8);
    at::Tensor inv_scale = torch::empty({rows}, torch::kFloat); // one scale per token
    at::Tensor product = torch::empty({rows, out_cols}, torch::kInt32);
    at::Tensor out = torch::empty({rows, out_cols}, torch::kFloat);

    quant::quantize_activations(float_activations.data_ptr<float>(), quantized.data_ptr<int8_t>(),
                                inv_scale.data_ptr<float>(), rows, cols);
    projection(quantized.data_ptr<int8_t>(), weights.data_ptr<int8_t>(),
               product.data_ptr<int32_t>(), rows, cols, cols, out_cols);
    // Row r of the product comes from token r, so it is scaled by that token's inv_scale.
    quant::dequantize_activations(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(),
                                  out.data_ptr<float>(), rows, out_cols);

    return out.view(out_shape).to(activations.scalar_type());
}

TORCH_LIBRARY(bitnet_cpp, m) { m.def("kernel(Tensor activations, Tensor weights) -> Tensor"); }
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) { m.impl("kernel", &kernel); }
