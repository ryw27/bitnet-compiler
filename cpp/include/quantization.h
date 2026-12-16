#pragma once

#include <cstdlib>
#include <immintrin.h>
#include <omp.h>
#include <torch/torch.h>

namespace quant {

// Scale integer values back to floats, one scale per row: out[r, c] = in[r, c] / inv_scale[r].
//
//   in:        rows x cols int32, row-major. Either quantized activations (cols = K), or the
//              int32 product of projection() (cols = N): row r of the product comes from
//              token r, so the same per-token inv_scale applies.
//   inv_scale: rows floats, from quantize_activations
//   out:       rows x cols floats, row-major
//
// On quantized activations this equals ActQuant's output bit for bit.
void dequantize_activations(const int32_t* in, const float* inv_scale, float* out, int64_t rows,
                            int64_t cols);

} // namespace quant

// New quant (keep outside for now to separate)

// Convert 16 bfoat16 values to 16 float32 values by 16 bit left shift
// Necessary to run AVX-512 math (no native support for bfloat16)
__m512 bfloat16_to_float32(const c10::bfloat16* ptr);

// Quantize a row
__m512 quantize_bfloat16_row_to_int8(const c10::bfloat16* x_row);

// Per-token (per-row) symmetric int8 quantization, matching transformers' ActQuant:
//   inv_scale[r] = 127 / max(max_abs(row r), 1e-5)
//   out[r, c]    = clamp(round_half_to_even(in[r, c] * inv_scale[r]), -128, 127)
//
//   in:        rows x cols floats, row-major (one row per token)
//   out:       rows x cols int8, row-major
//   inv_scale: rows floats, one per token (written by this function)
void quantize_activations(const c10::bfloat16* x, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols);
