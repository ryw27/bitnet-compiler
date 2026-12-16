#pragma once

#include <cstdint>
#include <torch/headeronly/util/BFloat16.h>

// ----------------------- AVX-only kernel quant helpers -------------------------------

// Returns the row's inv_scale.
float quantize_row_bf16(const c10::BFloat16* x_row, int8_t* out_row, int64_t in_features);

// ----------------------- Parallel-only kernel quant helpers -------------------------------

// Scalar ActQuant over bf16 rows (no AVX). Fills out + per-row inv_scale.
void quantize_parallel_bf16(const c10::BFloat16* in, int8_t* out, float* inv_scale, int64_t rows,
                            int64_t cols);
