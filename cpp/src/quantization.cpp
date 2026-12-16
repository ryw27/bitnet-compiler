#include "quantization.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

constexpr float kMinAbs = 1e-5f; // ActQuant: .clamp_(min=1e-5)
constexpr float kQMax = 127.0f;
constexpr float kQMin = -128.0f;

// ----------------------- AVX-only kernel quant helpers -------------------------------
__m512 load_bf16_as_f32(const c10::BFloat16* ptr) {
    __m256i bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    __m512i f32i = _mm512_cvtepu16_epi32(bf16);
    return _mm512_castsi512_ps(_mm512_slli_epi32(f32i, 16));
}

float quantize_bfloat16_row_to_int8(const c10::BFloat16* x_row, int8_t* out_row, int64_t K) {
    __m512 max_vec = _mm512_setzero_ps();
    for (int64_t k = 0; k < K; k += 16) {
        max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(load_bf16_as_f32(x_row + k)));
    }

    const float inv_scale = kQMax * (1.0f / std::max(_mm512_reduce_max_ps(max_vec), kMinAbs));
    const __m512 inv_scale_vec = _mm512_set1_ps(inv_scale);
    const __m512 vec_min = _mm512_set1_ps(kQMin);
    const __m512 vec_max = _mm512_set1_ps(kQMax);

    for (int64_t k = 0; k < K; k += 16) {
        __m512 cur = _mm512_mul_ps(load_bf16_as_f32(x_row + k), inv_scale_vec);
        cur = _mm512_roundscale_ps(cur, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        cur = _mm512_min_ps(_mm512_max_ps(cur, vec_min), vec_max);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_row + k),
                         _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(cur)));
    }
    return inv_scale;
}

// ----------------------- Parallel-only kernel quant helpers -------------------------------
float row_max_abs(const float* x, int64_t n) {
    float m = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(static_cast<float>(x[i])));
    }
    const float s = inv_scale_of(m);
    for (int64_t i = 0; i < n; ++i) {
        q[i] = quantize_value(static_cast<float>(x[i]), s);
    }
    return s;
}

void quantize_parallel(const float* in, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols) {
    at::parallel_for(0, rows, /*grain_size=*/1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* x = in + r * cols;
            int8_t* q = out + r * cols;
            // 127 * (1 / max) matches PyTorch ActQuant bit-for-bit better than 127 / max.
            const float s = kQMax * (1.0f / std::max(row_max_abs(x, cols), kMinAbs));
            for (int64_t c = 0; c < cols; ++c) {
                q[c] = static_cast<int8_t>(std::clamp(std::nearbyint(x[c] * s), kQMin, kQMax));
            }
            inv_scale[r] = s;
        }
    });
}

void dequantize_parallel(const int32_t* in, const float* inv_scale, float* out, int64_t rows,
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

// TODO: Maybe this is a better idea than separating out into functions, figure it out
// Quantize every row with quantize_row(x, q, n), which returns the row's inv_scale.
template <typename T, typename RowFn>
void quantize_rows(const T* in, int8_t* out, float* inv_scale, int64_t rows, int64_t cols,
                   RowFn quantize_row) {
    // Each task gets whole rows: every row is independent, so threads never share data.
    at::parallel_for(0, rows, /*grain_size=*/1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            inv_scale[r] = quantize_row(in + r * cols, out + r * cols, cols);
        }
    });
}
