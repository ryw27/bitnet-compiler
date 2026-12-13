#include "quantization.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>

namespace quant {
namespace {

constexpr float kMinAbs = 1e-5f; // ActQuant: .clamp_(min=1e-5), avoids dividing by zero
constexpr float kQMax = 127.0f;  // int8 range
constexpr float kQMin = -128.0f;

// Largest |x| in one row. Runs on a single thread, so there is no shared state.
float row_max_abs(const float *x, int64_t n) {
    float m = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(x[i]));
    }
    return m;
}

} // namespace

void quantize_activations(const float *in, int8_t *out, float *inv_scale, int64_t rows,
                          int64_t cols) {
    // Each task gets whole rows: every row is independent, so threads never share data.
    at::parallel_for(0, rows, /*grain_size=*/1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float *x = in + r * cols;
            int8_t *q = out + r * cols;
            // Written as 127 * (1 / max) rather than 127 / max: PyTorch evaluates ActQuant's
            // `127 / tensor` that way, and the two can differ in the last bit.
            const float s = kQMax * (1.0f / std::max(row_max_abs(x, cols), kMinAbs));
            for (int64_t c = 0; c < cols; ++c) {
                // nearbyint rounds halves to even (default rounding mode), like torch.round
                q[c] = static_cast<int8_t>(std::clamp(std::nearbyint(x[c] * s), kQMin, kQMax));
            }
            inv_scale[r] = s;
        }
    });
}

void dequantize_activations(const int32_t *in, const float *inv_scale, float *out, int64_t rows,
                            int64_t cols) {
    at::parallel_for(0, rows, /*grain_size=*/1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float s = inv_scale[r];
            for (int64_t c = 0; c < cols; ++c) {
                out[r * cols + c] = static_cast<float>(in[r * cols + c]) / s;
            }
        }
    });
}

} // namespace quant
