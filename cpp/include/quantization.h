#pragma once
#include <c10/util/BFloat16.h>
#include <cstdint>

namespace quant {

// Per-token (per-row) symmetric int8 quantization, matching transformers' ActQuant:
//   inv_scale[r] = 127 / max(max_abs(row r), 1e-5)
//   out[r, c]    = clamp(round_half_to_even(in[r, c] * inv_scale[r]), -128, 127)
//
//   in:        rows x cols float32 or bfloat16, row-major (one row per token).
//              bfloat16 uses AVX-512 when built with it, bit for bit equal to the scalar path.
//   out:       rows x cols int8, row-major
//   inv_scale: rows floats, one per token (written by this function)
void quantize_activations(const float* in, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols);
void quantize_activations(const c10::BFloat16* in, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols);

// The same quantization with plain loops only, no SIMD intrinsics, on any CPU. Same results as
// quantize_activations, bit for bit.
void quantize_activations_scalar(const float* in, int8_t* out, float* inv_scale, int64_t rows,
                                 int64_t cols);
void quantize_activations_scalar(const c10::BFloat16* in, int8_t* out, float* inv_scale,
                                 int64_t rows, int64_t cols);

} // namespace quant
