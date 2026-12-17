#include "ternary_math.h"
#include "quantization.h"

#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <vector>

// ----------------------- AVX helpers -------------------------------

// Dot one activation row against 4 packed weight columns (stored as rows in memory).
// We use 4 since anymore might oversaturate the avx registers
std::array<int32_t, 4> ternary_dot(const int8_t* x_row, const uint8_t* w_tile,
                                   int64_t weight_stride, int64_t in_features) {
    __m512i acc[4][4];
    for (int t = 0; t < 4; t++) {
        acc[t][0] = _mm512_setzero_epi32();
        acc[t][1] = _mm512_setzero_epi32();
        acc[t][2] = _mm512_setzero_epi32();
        acc[t][3] = _mm512_setzero_epi32();
    }

    for (int64_t k = 0; k < in_features; k += 64) {
        // Get the values for this 64-slice of the row
        const int8_t* x = x_row + k;
        __m512i x0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x)));
        __m512i x1 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16)));
        __m512i x2 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 32)));
        __m512i x3 =
            _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 48)));

        for (int t = 0; t < 4; ++t) {
            // We need 64 values, which comes in 16 bytes of packed weights
            // Two uint64's are enough to hold 16 bytes
            // t * weight_stride helps you get to the start of the next column
            const uint8_t* cur_weights = w_tile + t * weight_stride + (k / 4);
            uint64_t w0, w1;
            std::memcpy(&w0, cur_weights, sizeof(uint64_t));
            std::memcpy(&w1, cur_weights + 8, sizeof(uint64_t));

            // 01 = +1 (odd bits), 10 = -1 (even bits)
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

            // Add the 1 and -1 masks
            // dst[i] = (bit i of k == 1) ? (a[i] + b[i]) : src[i]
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

std::array<int32_t, 4> ternary_dot_unpacked(const int8_t* x_row, const int8_t* w_tile,
                                            int64_t weight_stride, int64_t in_features) {
    __m512i acc[4][4];
    for (int t = 0; t < 4; t++) {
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
            const int8_t* w = w_tile + t * weight_stride + k;
            __m512i w0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
            __m512i w1 =
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)));
            __m512i w2 =
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 32)));
            __m512i w3 =
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 48)));

            acc[t][0] = _mm512_add_epi32(acc[t][0], _mm512_mullo_epi32(x0, w0));
            acc[t][1] = _mm512_add_epi32(acc[t][1], _mm512_mullo_epi32(x1, w1));
            acc[t][2] = _mm512_add_epi32(acc[t][2], _mm512_mullo_epi32(x2, w2));
            acc[t][3] = _mm512_add_epi32(acc[t][3], _mm512_mullo_epi32(x3, w3));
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

void store_results(c10::BFloat16* dst, const float* src) {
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

// ----------------------- Parallel AVX GEMM -------------------------------

static int64_t n_tile_grain(int64_t n_tiles) {
    // Spread tiles across threads; keep chunks large enough to amortize dispatch.
    const int64_t threads = std::max<int64_t>(1, static_cast<int64_t>(at::get_num_threads()));
    return std::max<int64_t>(1, (n_tiles + threads * 4 - 1) / (threads * 4));
}

void ternary_gemm_avx_packed(const c10::BFloat16* x, const uint8_t* w, c10::BFloat16* out,
                             float weight_scale, int64_t rows, int64_t in_features,
                             int64_t out_features) {
    const int64_t packed_width = in_features / 4;
    const int64_t n_tiles = out_features / 4;

    std::vector<int8_t> x_q(static_cast<size_t>(rows * in_features));
    std::vector<float> act_inv(static_cast<size_t>(rows));

    at::parallel_for(0, rows, /*grain_size=*/1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            act_inv[static_cast<size_t>(r)] = quantize_row_bf16(
                x + r * in_features, x_q.data() + r * in_features, in_features);
        }
    });

    at::parallel_for(0, n_tiles, n_tile_grain(n_tiles), [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            const int64_t n = t * 4;
            if (t + 1 < t1) {
                _mm_prefetch(w + (n + 4) * packed_width, _MM_HINT_T0);
            }
            const uint8_t* w_tile = w + n * packed_width;
            for (int64_t r = 0; r < rows; ++r) {
                auto dots =
                    ternary_dot(x_q.data() + r * in_features, w_tile, packed_width, in_features);
                const float inv = act_inv[static_cast<size_t>(r)];
                float vals[4];
                for (int i = 0; i < 4; ++i) {
                    vals[i] = static_cast<float>(dots[static_cast<size_t>(i)]) / inv * weight_scale;
                }
                store_results(out + r * out_features + n, vals);
            }
        }
    });
}

void ternary_gemm_avx_unpacked(const c10::BFloat16* x, const int8_t* w, c10::BFloat16* out,
                               float weight_scale, int64_t rows, int64_t in_features,
                               int64_t out_features) {
    const int64_t n_tiles = out_features / 4;

    std::vector<int8_t> x_q(static_cast<size_t>(rows * in_features));
    std::vector<float> act_inv(static_cast<size_t>(rows));

    at::parallel_for(0, rows, /*grain_size=*/1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            act_inv[static_cast<size_t>(r)] = quantize_row_bf16(
                x + r * in_features, x_q.data() + r * in_features, in_features);
        }
    });

    at::parallel_for(0, n_tiles, n_tile_grain(n_tiles), [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            const int64_t n = t * 4;
            if (t + 1 < t1) {
                _mm_prefetch(w + (n + 4) * in_features, _MM_HINT_T0);
            }
            const int8_t* w_tile = w + n * in_features;
            for (int64_t r = 0; r < rows; ++r) {
                auto dots = ternary_dot_unpacked(x_q.data() + r * in_features, w_tile, in_features,
                                                 in_features);
                const float inv = act_inv[static_cast<size_t>(r)];
                float vals[4];
                for (int i = 0; i < 4; ++i) {
                    vals[i] = static_cast<float>(dots[static_cast<size_t>(i)]) / inv * weight_scale;
                }
                store_results(out + r * out_features + n, vals);
            }
        }
    });
}

// ----------------------- Scalar helpers -------------------------------

constexpr int64_t DEFAULT_GRAIN_SIZE = at::internal::GRAIN_SIZE; // 32768

static int64_t grain_size(int64_t n) { return std::max<int64_t>(1, DEFAULT_GRAIN_SIZE / n); }

// Decode one packed ternary code: 00=0, 01=+1, 10=-1.
int8_t unpack_ternary(uint8_t byte, int lane) {
    const uint8_t code = (byte >> (2 * lane)) & 0x3;
    if (code == 0b01) {
        return 1;
    }
    if (code == 0b10) {
        return -1;
    }
    return 0;
}

// Y = X @ W^T with packed ternary weights [out_features, in_features/4].
void ternary_matmul_packed(const int8_t* x, const uint8_t* w, int32_t* y, int64_t rows,
                           int64_t in_features, int64_t out_features) {
    const int64_t packed_width = in_features / 4;
    at::parallel_for(0, out_features, grain_size(out_features), [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; ++n) {
            const uint8_t* w_row = w + n * packed_width;
            for (int64_t row = 0; row < rows; ++row) {
                const int8_t* x_row = x + row * in_features;
                int32_t sum = 0;
                for (int64_t k = 0; k < in_features; ++k) {
                    const int8_t wk = unpack_ternary(w_row[k / 4], static_cast<int>(k % 4));
                    if (wk == 1) {
                        sum += x_row[k];
                    } else if (wk == -1) {
                        sum -= x_row[k];
                    }
                }
                y[row * out_features + n] = sum;
            }
        }
    });
}

// Y = X @ W^T with unpacked ternary int8 weights {-1,0,+1}.
void ternary_matmul_unpacked(const int8_t* x, const int8_t* w, int32_t* y, int64_t rows,
                             int64_t in_features, int64_t out_features) {
    at::parallel_for(0, out_features, grain_size(out_features), [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; ++n) {
            for (int64_t row = 0; row < rows; ++row) {
                int32_t sum = 0;
                for (int64_t k = 0; k < in_features; ++k) {
                    const int8_t wk = w[n * in_features + k];
                    if (wk == 1) {
                        sum += x[row * in_features + k];
                    } else if (wk == -1) {
                        sum -= x[row * in_features + k];
                    }
                }
                y[row * out_features + n] = sum;
            }
        }
    });
}
