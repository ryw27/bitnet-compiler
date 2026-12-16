#pragma once

#include <cstdlib>
#include <immintrin.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/torch.h>

namespace quant {
void dequantize_activations(const int32_t* in, const float* inv_scale, float* out, int64_t rows,
                            int64_t cols);

void quantize_activations(const float* in, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols);

} // namespace quant

// Convert 16 bfoat16 values to 16 float32 values by 16 bit left shift
// Necessary to run AVX-512 math (no native support for bfloat16)
__m512 bfloat16_to_float32(const c10::BFloat16* ptr);

// Quantize a row
float quantize_bfloat16_row_to_int8(const c10::BFloat16* x_row, int8_t* out_row, int64_t K);

// Quantization orchestration
std::tuple<torch::Tensor, torch::Tensor> quantize_activations_bf16(const torch::Tensor& x);
