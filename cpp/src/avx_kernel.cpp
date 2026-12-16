#include "avx_kernel.h"
#include "quantization.h"

#include <cstring>
#include <immintrin.h>
#include <torch/extension.h>
#include <vector>

int32_t dot_ternary_avx512(const int8_t* xq_row, const uint8_t* w_row, int64_t in_features) {
    __m512i acc0 = _mm512_setzero_epi32();
    __m512i acc1 = _mm512_setzero_epi32();
    __m512i acc2 = _mm512_setzero_epi32();
    __m512i acc3 = _mm512_setzero_epi32();

    for (int64_t k = 0; k < in_features; k += 64) {
        uint64_t w0, w1;
        const uint8_t* cur_weights = w_row + (k / 4);
        std::memcpy(&w0, cur_weights + 0, sizeof(uint64_t));
        std::memcpy(&w1, cur_weights + 8, sizeof(uint64_t));

        const uint32_t pos_mask_o0 =
            static_cast<uint32_t>(_pext_u64(w0, 0x5555555555555555ULL));
        const uint32_t neg_mask_o0 =
            static_cast<uint32_t>(_pext_u64(w0, 0xAAAAAAAAAAAAAAAAULL));
        const uint32_t pos_mask_o1 =
            static_cast<uint32_t>(_pext_u64(w1, 0x5555555555555555ULL));
        const uint32_t neg_mask_o1 =
            static_cast<uint32_t>(_pext_u64(w1, 0xAAAAAAAAAAAAAAAAULL));

        const __mmask16 pos0 = static_cast<__mmask16>(pos_mask_o0);
        const __mmask16 pos1 = static_cast<__mmask16>(pos_mask_o0 >> 16);
        const __mmask16 pos2 = static_cast<__mmask16>(pos_mask_o1);
        const __mmask16 pos3 = static_cast<__mmask16>(pos_mask_o1 >> 16);
        const __mmask16 neg0 = static_cast<__mmask16>(neg_mask_o0);
        const __mmask16 neg1 = static_cast<__mmask16>(neg_mask_o0 >> 16);
        const __mmask16 neg2 = static_cast<__mmask16>(neg_mask_o1);
        const __mmask16 neg3 = static_cast<__mmask16>(neg_mask_o1 >> 16);

        const int8_t* cur_values = xq_row + k;
        __m512i x0 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 0)));
        __m512i x1 = _mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 16)));
        __m512i x2 = _mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 32)));
        __m512i x3 = _mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 48)));

        acc0 = _mm512_mask_add_epi32(acc0, pos0, acc0, x0);
        acc0 = _mm512_mask_sub_epi32(acc0, neg0, acc0, x0);
        acc1 = _mm512_mask_add_epi32(acc1, pos1, acc1, x1);
        acc1 = _mm512_mask_sub_epi32(acc1, neg1, acc1, x1);
        acc2 = _mm512_mask_add_epi32(acc2, pos2, acc2, x2);
        acc2 = _mm512_mask_sub_epi32(acc2, neg2, acc2, x2);
        acc3 = _mm512_mask_add_epi32(acc3, pos3, acc3, x3);
        acc3 = _mm512_mask_sub_epi32(acc3, neg3, acc3, x3);
    }

    __m512i total = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
    return _mm512_reduce_add_epi32(total);
}

// Same K-walk as dot_ternary_avx512, but reuse each activation load across 4 weight rows.
void dot_ternary_avx512_tile4(const int8_t* xq_row, const uint8_t* w_base,
                              int64_t packed_in_features, int64_t in_features, int32_t out[4]) {
    __m512i acc[4][4];
    for (int t = 0; t < 4; ++t) {
        acc[t][0] = _mm512_setzero_epi32();
        acc[t][1] = _mm512_setzero_epi32();
        acc[t][2] = _mm512_setzero_epi32();
        acc[t][3] = _mm512_setzero_epi32();
    }

    for (int64_t k = 0; k < in_features; k += 64) {
        const int8_t* cur_values = xq_row + k;
        __m512i x0 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 0)));
        __m512i x1 = _mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 16)));
        __m512i x2 = _mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 32)));
        __m512i x3 = _mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur_values + 48)));

        for (int t = 0; t < 4; ++t) {
            uint64_t w0, w1;
            const uint8_t* cur_weights = w_base + t * packed_in_features + (k / 4);
            std::memcpy(&w0, cur_weights + 0, sizeof(uint64_t));
            std::memcpy(&w1, cur_weights + 8, sizeof(uint64_t));

            const uint32_t pos_mask_o0 =
                static_cast<uint32_t>(_pext_u64(w0, 0x5555555555555555ULL));
            const uint32_t neg_mask_o0 =
                static_cast<uint32_t>(_pext_u64(w0, 0xAAAAAAAAAAAAAAAAULL));
            const uint32_t pos_mask_o1 =
                static_cast<uint32_t>(_pext_u64(w1, 0x5555555555555555ULL));
            const uint32_t neg_mask_o1 =
                static_cast<uint32_t>(_pext_u64(w1, 0xAAAAAAAAAAAAAAAAULL));

            const __mmask16 pos0 = static_cast<__mmask16>(pos_mask_o0);
            const __mmask16 pos1 = static_cast<__mmask16>(pos_mask_o0 >> 16);
            const __mmask16 pos2 = static_cast<__mmask16>(pos_mask_o1);
            const __mmask16 pos3 = static_cast<__mmask16>(pos_mask_o1 >> 16);
            const __mmask16 neg0 = static_cast<__mmask16>(neg_mask_o0);
            const __mmask16 neg1 = static_cast<__mmask16>(neg_mask_o0 >> 16);
            const __mmask16 neg2 = static_cast<__mmask16>(neg_mask_o1);
            const __mmask16 neg3 = static_cast<__mmask16>(neg_mask_o1 >> 16);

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

    for (int t = 0; t < 4; ++t) {
        __m512i total = _mm512_add_epi32(_mm512_add_epi32(acc[t][0], acc[t][1]),
                                         _mm512_add_epi32(acc[t][2], acc[t][3]));
        out[t] = _mm512_reduce_add_epi32(total);
    }
}

static inline void store4_bf16(c10::BFloat16* dst, const float* src) {
    __m128 f32 = _mm_loadu_ps(src);
    __m128i bits = _mm_castps_si128(f32);
    const __m128i round_bit = _mm_and_si128(_mm_srli_epi32(bits, 16), _mm_set1_epi32(1));
    bits = _mm_add_epi32(bits, _mm_add_epi32(_mm_set1_epi32(0x7fff), round_bit));
    bits = _mm_srli_epi32(bits, 16);
    const __m128i shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    bits = _mm_shuffle_epi8(bits, shuf);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), bits);
}

void avx_kernel_rows(const c10::BFloat16* x_ptr, const uint8_t* w_ptr, c10::BFloat16* out_ptr,
                     int64_t row_begin, int64_t row_end, int64_t in_features, int64_t out_features,
                     int64_t packed_in_features) {
    std::vector<int8_t> q_row(static_cast<size_t>(in_features));
    for (int64_t row = row_begin; row < row_end; ++row) {
        const float act_scale =
            quantize_bfloat16_row_to_int8(x_ptr + row * in_features, q_row.data(), in_features);
        int64_t n = 0;
        for (; n + 4 <= out_features; n += 4) {
            if (n + 8 <= out_features) {
                _mm_prefetch(reinterpret_cast<const char*>(w_ptr + (n + 4) * packed_in_features),
                             _MM_HINT_T0);
            }
            int32_t res[4];
            float rescaled[4];
            dot_ternary_avx512_tile4(q_row.data(), w_ptr + n * packed_in_features,
                                     packed_in_features, in_features, res);
            for (int t = 0; t < 4; ++t) {
                rescaled[t] = static_cast<float>(res[t]) / act_scale;
            }
            store4_bf16(out_ptr + row * out_features + n, rescaled);
        }
        for (; n < out_features; ++n) {
            const int32_t res =
                dot_ternary_avx512(q_row.data(), w_ptr + n * packed_in_features, in_features);
            out_ptr[row * out_features + n] =
                static_cast<c10::BFloat16>(static_cast<float>(res) / act_scale);
        }
    }
}

torch::Tensor avx_kernel(const torch::Tensor& input, const torch::Tensor& weights) {
    TORCH_CHECK(input.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(input.is_contiguous(), "Activations must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "Weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2, "Activations must have at least 2 dimensions");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kByte, "Weights must be uint8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    const int64_t packed_in_features = weights.size(1);
    TORCH_CHECK(packed_in_features * 4 == in_features, "in_features mismatch");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));

    avx_kernel_rows(input.data_ptr<c10::BFloat16>(), weights.data_ptr<uint8_t>(),
                    out.data_ptr<c10::BFloat16>(), 0, num_rows, in_features, out_features,
                    packed_in_features);
    return out;
}
