#include "quantization.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace quant {
namespace {

constexpr float kMinAbs = 1e-5f; // ActQuant: .clamp_(min=1e-5), avoids dividing by zero
constexpr float kQMax = 127.0f;  // int8 range
constexpr float kQMin = -128.0f;

// Written as 127 * (1 / max) rather than 127 / max: PyTorch evaluates ActQuant's
// `127 / tensor` that way, and the two can differ in the last bit.
float inv_scale_of(float max_abs) { return kQMax * (1.0f / std::max(max_abs, kMinAbs)); }

int8_t quantize_value(float x, float s) {
    // nearbyint rounds halves to even (default rounding mode), like torch.round
    return static_cast<int8_t>(std::clamp(std::nearbyint(x * s), kQMin, kQMax));
}

// Quantize one row of n values and return its inv_scale. T is float or c10::BFloat16.
// Plain loops, no SIMD intrinsics: runs on any CPU.
template <typename T> float quantize_row_scalar(const T* x, int8_t* q, int64_t n) {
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

#ifdef __AVX512F__
// A bfloat16 is the top 16 bits of a float32: widen 16 values to 32 bits and shift left 16.
__m512 load_bf16_as_f32(const c10::BFloat16* p) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

// AVX-512 version of quantize_row_scalar for bfloat16, 16 values at a time with a scalar tail.
// Bit for bit equal to quantize_row_scalar.
float quantize_row_avx512(const c10::BFloat16* x, int8_t* q, int64_t n) {
    const int64_t vec_end = n - n % 16;

    __m512 max_vec = _mm512_setzero_ps();
    for (int64_t i = 0; i < vec_end; i += 16) {
        max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(load_bf16_as_f32(x + i)));
    }
    float m = _mm512_reduce_max_ps(max_vec);
    for (int64_t i = vec_end; i < n; ++i) {
        m = std::max(m, std::abs(static_cast<float>(x[i])));
    }

    const float s = inv_scale_of(m);
    const __m512 s_vec = _mm512_set1_ps(s);
    for (int64_t i = 0; i < vec_end; i += 16) {
        const __m512i i32 = _mm512_cvt_roundps_epi32(_mm512_mul_ps(load_bf16_as_f32(x + i), s_vec),
                                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        // Saturating narrow to int8 is the clamp to [-128, 127]
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q + i), _mm512_cvtsepi32_epi8(i32));
    }
    for (int64_t i = vec_end; i < n; ++i) {
        q[i] = quantize_value(static_cast<float>(x[i]), s);
    }
    return s;
}
#endif

// The fastest row quantizer this build has for T.
template <typename T> float quantize_row_fastest(const T* x, int8_t* q, int64_t n) {
    return quantize_row_scalar(x, q, n);
}
#ifdef __AVX512F__
template <> float quantize_row_fastest(const c10::BFloat16* x, int8_t* q, int64_t n) {
    return quantize_row_avx512(x, q, n);
}
#endif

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

} // namespace

void quantize_activations(const float* in, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols) {
    quantize_rows(in, out, inv_scale, rows, cols, quantize_row_fastest<float>);
}

void quantize_activations(const c10::BFloat16* in, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols) {
    quantize_rows(in, out, inv_scale, rows, cols, quantize_row_fastest<c10::BFloat16>);
}

void quantize_activations_scalar(const float* in, int8_t* out, float* inv_scale, int64_t rows,
                                 int64_t cols) {
    quantize_rows(in, out, inv_scale, rows, cols, quantize_row_scalar<float>);
}

void quantize_activations_scalar(const c10::BFloat16* in, int8_t* out, float* inv_scale,
                                 int64_t rows, int64_t cols) {
    quantize_rows(in, out, inv_scale, rows, cols, quantize_row_scalar<c10::BFloat16>);
}

} // namespace quant
