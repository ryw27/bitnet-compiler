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

// Undo quantize_activations: out[r, c] = in[r, c] / inv_scale[r].
// Equal to ActQuant's output bit for bit. Used for testing; the kernel instead applies
// the scale once to each accumulated output.
void dequantize_activations(const int8_t *in, const float *inv_scale, float *out, int64_t rows,
                            int64_t cols);

} // namespace quant
