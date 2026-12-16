#include "quantization.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <c10/core/ScalarType.h>
#include <cmath>
#include <immintrin.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/types.h>

namespace quant {
namespace {

constexpr float kMinAbs = 1e-5f; // ActQuant: .clamp_(min=1e-5), avoids dividing by zero
constexpr float kQMax = 127.0f;  // int8 range
constexpr float kQMin = -128.0f;

// Largest |x| in one row. Runs on a single thread, so there is no shared state.
float row_max_abs(const float* x, int64_t n) {
    float m = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(x[i]));
    }
    return m;
}

} // namespace

void quantize_activations(const float* in, int8_t* out, float* inv_scale, int64_t rows,
                          int64_t cols) {
    // Each task gets whole rows: every row is independent, so threads never share data.
    at::parallel_for(0, rows, /*grain_size=*/1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* x = in + r * cols;
            int8_t* q = out + r * cols;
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

void dequantize_activations(const int32_t* in, const float* inv_scale, float* out, int64_t rows,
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
  //

// AVX rewrite

// TODO: Put outside namespace for now to separate it
// TODO: For me the bfloat16 is not compiling for whatever reason
// TODO: IDK if quantize_bfloat16_row_to_inti8 works yet
// TODO: Check bitnet_compiler.py near line 126 for quant steps
// TODO:
__m512 load_bf16_as_f32(const c10::BFloat16* ptr) {
    // Load 256 bits max, 16 elements
    __m256i bf16_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    __m512i f32_512 = _mm512_cvtepu16_epi32(bf16_256);

    return _mm512_castsi512_ps(_mm512_slli_epi32(f32_512, 16));
}

// Quantize a row
float quantize_bfloat16_row_to_int8(const c10::BFloat16* x_row, int8_t* out_row, int64_t K) {
    __m512 max_vec = _mm512_setzero_ps();
    for (int k = 0; k < K; k += 16) {
        __m512 cur_vec = _mm512_abs_ps(load_bf16_as_f32(x_row + k));
        max_vec = _mm512_max_ps(max_vec, cur_vec);
    }

    // Get the absolute max for this row
    const float row_absmax = _mm512_reduce_max_ps(max_vec);
    // Match ActQuant: clamp max away from 0
    const float inv_scale = 127.0f * (1.0f / std::max(row_absmax, 1e-5f));

    // Multiply inv scale with the x_row
    // Initalize a vector with all values as inv_scale
    __m512 inv_scale_vec = _mm512_set1_ps(inv_scale);
    const __m512 vec_min = _mm512_set1_ps(-128.0f);
    const __m512 vec_max = _mm512_set1_ps(127.0f);

    for (int k = 0; k < K; k += 16) {
        __m512 cur_vec = load_bf16_as_f32(x_row + k);

        // Multiply
        cur_vec = _mm512_mul_ps(cur_vec, inv_scale_vec);
        // Round
        cur_vec = _mm512_roundscale_ps(cur_vec, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        // Clamp
        cur_vec = _mm512_min_ps(_mm512_max_ps(cur_vec, vec_min), vec_max);

        // Convert to INT8
        __m512i i32 = _mm512_cvtps_epi32(cur_vec);
        __m128i i8 = _mm512_cvtepi32_epi8(i32);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_row + k), i8);
    }

    return inv_scale;
}

std::tuple<torch::Tensor, torch::Tensor> quantize_activations_bf16(const torch::Tensor& x) {
    // TODO: I think we need to rewrite this to use AVX-512 first, parallelization after
    // TODO: Use the helper functions, go row by row
    // TODO: We can maybe paralellize over the rows

    TORCH_CHECK(x.defined(), "quantize_activations_bf16: input must be defined");
    TORCH_CHECK(x.device().is_cpu(), "quantize_activations_bf16: input must be on CPU");
    TORCH_CHECK(x.dtype() == torch::kBFloat16,
                "quantize_activations_bf16: expected BFloat16 input");
    TORCH_CHECK(x.dim() >= 2, "quantize_activations_bf16: expected at least 2 dimensions [..., K]");

    int64_t K = x.size(-1);
    int64_t M = x.numel() / K;
    TORCH_CHECK(M > 0, "quantize_activations_bf16: M must be positive");
    TORCH_CHECK(K % 256 == 0, "quantize_activations_bf16: K must be a multiple of 256");

    torch::Tensor quant_x = torch::empty(x.sizes(), x.options().dtype(torch::kInt8));
    torch::Tensor act_scales = torch::empty({M}, x.options().dtype(torch::kFloat32));

    const c10::BFloat16* x_ptr = x.data_ptr<c10::BFloat16>();
    auto* q_ptr = quant_x.data_ptr<int8_t>();
    auto* scale_ptr = act_scales.data_ptr<float>();

    for (int64_t i = 0; i < M; i++) {
        scale_ptr[i] = quantize_bfloat16_row_to_int8(x_ptr + i * K, q_ptr + i * K, K);
    }

    return {quant_x, act_scales};
}
