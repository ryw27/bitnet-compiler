#pragma once

#include <cstdint>
#include <torch/headeronly/util/BFloat16.h>

// ----------------------- AVX-only kernel quant helpers -------------------------------

// Returns the row's inv_scale.
float quantize_row_bf16(const c10::BFloat16* x_row, int8_t* out_row, int64_t in_features);

// ----------------------- Parallel-only kernel quant helpers -------------------------------
void quantize_parallel(const float* in, int8_t* out, float* inv_scale, int64_t rows, int64_t cols);

void dequantize_parallel(const int32_t* in, const float* inv_scale, float* out, int64_t rows,
                         int64_t cols);
