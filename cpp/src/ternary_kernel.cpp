#include "ternary_kernel.h"
#include "quantization.h"
#include <cmath>
#include <torch/extension.h>
#include <torch/library.h>

void projection(const int8_t* input, const uint8_t* packed_weights, int32_t* output, int64_t rows,
                int64_t in_features, int64_t out_features) {
    const int64_t bytes_per_row = in_features / 4;
    at::parallel_for(0, out_features, bitnet::grain_size(out_features), [&](int64_t begin,
                                                                           int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            const uint8_t* w_row = packed_weights + j * bytes_per_row;
            for (int64_t i = 0; i < rows; ++i) {
                const int8_t* x = input + i * in_features;
                int32_t pvalue = 0;
                for (int64_t b = 0; b < bytes_per_row; ++b) {
                    const uint8_t byte = w_row[b];
                    for (int t = 0; t < 4; ++t) {
                        const int32_t code = (byte >> (2 * t)) & 0b11;
                        pvalue += ((code & 1) - (code >> 1)) * x[4 * b + t];
                    }
                }
                output[i * out_features + j] = pvalue;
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
    TORCH_CHECK(weights.scalar_type() == torch::kUInt8,
                "Weights must be packed uint8 from pack_weights");

    const int64_t cols = activations.size(-1);
    TORCH_CHECK(cols % 4 == 0, "in_features must be a multiple of 4");
    TORCH_CHECK(weights.size(1) * 4 == cols, "in_features mismatch: packed weights hold ",
                weights.size(1) * 4, " inputs per row, activations have ", cols);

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
    projection(quantized.data_ptr<int8_t>(), weights.data_ptr<uint8_t>(),
               product.data_ptr<int32_t>(), rows, cols, out_cols);
    // Row r of the product comes from token r, so it is scaled by that token's inv_scale.
    quant::dequantize_activations(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(),
                                  out.data_ptr<float>(), rows, out_cols);

    return out.view(out_shape).to(activations.scalar_type());
}

TORCH_LIBRARY(bitnet_cpp, m) { m.def("kernel(Tensor activations, Tensor weights) -> Tensor"); }
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) { m.impl("kernel", &kernel); }
