#include "avx_kernel.h"
#include "quantization.h"

#include <array>
#include <cstring>
#include <immintrin.h>
#include <torch/extension.h>
#include <vector>

// Dot one activation row against 4 packed weight columns (stored as rows in memory).
// result[t] = sum_k x[k] * w[t, k]  with w ternary {-1,0,+1} packed 2 bits/value.
static std::array<int32_t, 4> ternary_dot(const int8_t* x_row, const uint8_t* w_tile,
                                          int64_t weight_stride, int64_t in_features) {
    __m512i acc[4][4];
    for (int t = 0; t < 4; ++t) {
        acc[t][0] = _mm512_setzero_epi32();
        acc[t][1] = _mm512_setzero_epi32();
        acc[t][2] = _mm512_setzero_epi32();
        acc[t][3] = _mm512_setzero_epi32();
    }

    for (int64_t k = 0; k < in_features; k += 64) {
        const int8_t* x = x_row + k;
        __m512i x0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x)));
        __m512i x1 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16)));
        __m512i x2 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 32)));
        __m512i x3 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 48)));

        for (int t = 0; t < 4; ++t) {
            uint64_t w0, w1;
            const uint8_t* w = w_tile + t * weight_stride + (k / 4);
            std::memcpy(&w0, w, sizeof(uint64_t));
            std::memcpy(&w1, w + 8, sizeof(uint64_t));

            // 01 = +1 (odd bits), 10 = -1 (even bits); pext packs them into masks.
            const uint32_t pos_bits = static_cast<uint32_t>(_pext_u64(w0, 0x5555555555555555ULL));
            const uint32_t neg_bits = static_cast<uint32_t>(_pext_u64(w0, 0xAAAAAAAAAAAAAAAAULL));
            const uint32_t pos_bits_hi =
                static_cast<uint32_t>(_pext_u64(w1, 0x5555555555555555ULL));
            const uint32_t neg_bits_hi =
                static_cast<uint32_t>(_pext_u64(w1, 0xAAAAAAAAAAAAAAAAULL));

            const __mmask16 pos0 = static_cast<__mmask16>(pos_bits);
            const __mmask16 pos1 = static_cast<__mmask16>(pos_bits >> 16);
            const __mmask16 pos2 = static_cast<__mmask16>(pos_bits_hi);
            const __mmask16 pos3 = static_cast<__mmask16>(pos_bits_hi >> 16);
            const __mmask16 neg0 = static_cast<__mmask16>(neg_bits);
            const __mmask16 neg1 = static_cast<__mmask16>(neg_bits >> 16);
            const __mmask16 neg2 = static_cast<__mmask16>(neg_bits_hi);
            const __mmask16 neg3 = static_cast<__mmask16>(neg_bits_hi >> 16);

            acc[t][0] = _mm512_mask_add_epi32(acc[t][0], pos0, acc[t][0], x0);
            acc[t][0] = _mm512_mask_sub_epi32(acc[t][0], neg0, acc[t][0], x0);
            acc[t][1] = _mm512_mask_add_epi32(acc[t][1], pos1, acc[t][1], x1);
            acc[t][1] = _mm512_mask_sub_epi32(acc[t][1], neg1, acc[t][1], x1);
            acc[t][2] = _mm512_mask_add_epi32(acc[t][2], pos2, acc[t][2], x2);
            acc[t][2] = _mm512_mask_sub_epi32(acc[t][2], neg2, acc[t][2], x2);
            acc[t][3] = _mm512_mask_add_epi32(acc[t][3], pos3, acc[t][3], x3);
            acc[t][3] = _mm512_mask_sub_epi32(acc[t][3], neg3, acc[t][3], x3);
        }
    }

    std::array<int32_t, 4> out{};
    for (int t = 0; t < 4; ++t) {
        __m512i total = _mm512_add_epi32(_mm512_add_epi32(acc[t][0], acc[t][1]),
                                         _mm512_add_epi32(acc[t][2], acc[t][3]));
        out[t] = _mm512_reduce_add_epi32(total);
    }
    return out;
}

static void store_results(c10::BFloat16* dst, const float* src) {
    __m128 f32 = _mm_loadu_ps(src);
    __m128i bits = _mm_castps_si128(f32);
    // Round to nearest even, then take the high 16 bits as bf16.
    const __m128i round_bit = _mm_and_si128(_mm_srli_epi32(bits, 16), _mm_set1_epi32(1));
    bits = _mm_add_epi32(bits, _mm_add_epi32(_mm_set1_epi32(0x7fff), round_bit));
    bits = _mm_srli_epi32(bits, 16);
    const __m128i shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    bits = _mm_shuffle_epi8(bits, shuf);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), bits);
}

// Y = (X @ W^T) / act_scale * weight_scale
torch::Tensor avx_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                         const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(),
                "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kByte, "Weights must be packed uint8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    const int64_t packed_width = weights.size(1); // in_features / 4
    TORCH_CHECK(packed_width * 4 == in_features, "packed width must be in_features/4");
    TORCH_CHECK(out_features % 4 == 0, "out_features must be a multiple of 4");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));

    const float w_scale = scale.item<float>();
    const auto* x_ptr = input.data_ptr<c10::BFloat16>();
    const auto* w_ptr = weights.data_ptr<uint8_t>();
    auto* y_ptr = out.data_ptr<c10::BFloat16>();

    std::vector<int8_t> x_q(static_cast<size_t>(in_features));
    for (int64_t row = 0; row < num_rows; ++row) {
        const float act_scale =
            quantize_row_bf16(x_ptr + row * in_features, x_q.data(), in_features);

        for (int64_t n = 0; n < out_features; n += 4) {
            // Speculative prefetch, trying it out
            if (n + 8 <= out_features) {
                _mm_prefetch(w_ptr + (n + 4) * packed_width, _MM_HINT_T0);
            }
            float vals[4];
            auto dots =
                ternary_dot(x_q.data(), w_ptr + n * packed_width, packed_width, in_features);
            for (int t = 0; t < 4; ++t) {
                vals[t] = static_cast<float>(dots[t]) / act_scale * w_scale;
            }
            store_results(y_ptr + row * out_features + n, vals);
        }
    }
    return out;
}
