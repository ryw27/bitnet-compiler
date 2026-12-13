#pragma once
#include <cstdint>

namespace quant {

// Per-token (per-row) symmetric int8 quantization, matching transformers' ActQuant:
//   inv_scale[r] = 127 / max(max_abs(row r), 1e-5)
//   out[r, c]    = clamp(round_half_to_even(in[r, c] * inv_scale[r]), -128, 127)
//
//   in:        rows x cols floats, row-major (one row per token)
//   out:       rows x cols int8, row-major
//   inv_scale: rows floats, one per token (written by this function)
void quantize_activations(const float *in, int8_t *out, float *inv_scale, int64_t rows,
                          int64_t cols);

// Scale integer values back to floats, one scale per row: out[r, c] = in[r, c] / inv_scale[r].
//
//   in:        rows x cols int32, row-major. Either quantized activations (cols = K), or the
//              int32 product of projection() (cols = N): row r of the product comes from
//              token r, so the same per-token inv_scale applies.
//   inv_scale: rows floats, from quantize_activations
//   out:       rows x cols floats, row-major
//
// On quantized activations this equals ActQuant's output bit for bit.
void dequantize_activations(const int32_t *in, const float *inv_scale, float *out, int64_t rows,
                            int64_t cols);

} // namespace quant
