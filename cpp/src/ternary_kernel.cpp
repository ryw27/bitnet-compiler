#include "ternary_kernel.h"
#include "quantization.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <torch/extension.h>
#include <torch/library.h>
#include <vector>

#if defined(__AVX512BW__) && defined(__BMI2__)
#include <immintrin.h>
#define BITNET_AVX512_PROJECTION 1

namespace {

constexpr int64_t kChunk = 64;     // int8 activations per zmm register
constexpr int64_t kChunkBytes = 16; // packed bytes holding one chunk's 64 weights
constexpr int kTileOut = 4;        // output features per tile
constexpr int kTileRows = 4;       // tokens per tile
// Per chunk an int16 lane changes by at most 2 * 128, so 64 chunks stay below 32767.
constexpr int64_t kChunksPerFlush = 64;

// One chunk's weights as bitmasks over its 64 activations: bit e of plus is set where
// weight e is +1 (code 0b01), bit e of minus where it is -1 (code 0b10).
struct ChunkMasks {
    __mmask64 plus;
    __mmask64 minus;
};

// Weight e of a chunk sits at bits 2e (+1 flag) and 2e+1 (-1 flag) of its 16 bytes.
ChunkMasks decode_chunk(const uint8_t* bytes) {
    uint64_t low, high;
    std::memcpy(&low, bytes, 8);
    std::memcpy(&high, bytes + 8, 8);
    constexpr uint64_t kEven = 0x5555555555555555ULL;
    constexpr uint64_t kOdd = kEven << 1;
    return {_pext_u64(low, kEven) | (_pext_u64(high, kEven) << 32),
            _pext_u64(low, kOdd) | (_pext_u64(high, kOdd) << 32)};
}

// output[row, out] for OUT output features starting at out0 and ROWS tokens starting at row0.
// masks holds OUT consecutive rows of decoded weights, chunks entries each.
template <int OUT, int ROWS>
void projection_tile(const int8_t* input, const ChunkMasks* masks, int32_t* output, int64_t row0,
                     int64_t out0, int64_t chunks, int64_t in_features, int64_t out_features) {
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i ones16 = _mm512_set1_epi16(1);
    __m512i acc32[OUT][ROWS];
    for (int o = 0; o < OUT; ++o) {
        for (int r = 0; r < ROWS; ++r) acc32[o][r] = _mm512_setzero_si512();
    }

    for (int64_t c0 = 0; c0 < chunks; c0 += kChunksPerFlush) {
        const int64_t c1 = std::min(chunks, c0 + kChunksPerFlush);
        __m512i acc16[OUT][ROWS];
        for (int o = 0; o < OUT; ++o) {
            for (int r = 0; r < ROWS; ++r) acc16[o][r] = _mm512_setzero_si512();
        }
        for (int64_t c = c0; c < c1; ++c) {
            __m512i x[ROWS];
            for (int r = 0; r < ROWS; ++r) {
                x[r] = _mm512_loadu_si512(input + (row0 + r) * in_features + c * kChunk);
            }
            for (int o = 0; o < OUT; ++o) {
                const ChunkMasks m = masks[o * chunks + c];
                for (int r = 0; r < ROWS; ++r) {
                    // maddubs sums adjacent pairs of (1 * x) into int16: the sum of the
                    // activations under +1 weights minus the sum under -1 weights.
                    const __m512i plus =
                        _mm512_maddubs_epi16(ones8, _mm512_maskz_mov_epi8(m.plus, x[r]));
                    const __m512i minus =
                        _mm512_maddubs_epi16(ones8, _mm512_maskz_mov_epi8(m.minus, x[r]));
                    acc16[o][r] = _mm512_add_epi16(acc16[o][r], _mm512_sub_epi16(plus, minus));
                }
            }
        }
        for (int o = 0; o < OUT; ++o) {
            for (int r = 0; r < ROWS; ++r) {
                acc32[o][r] = _mm512_add_epi32(acc32[o][r], _mm512_madd_epi16(acc16[o][r], ones16));
            }
        }
    }

    for (int o = 0; o < OUT; ++o) {
        for (int r = 0; r < ROWS; ++r) {
            output[(row0 + r) * out_features + out0 + o] = _mm512_reduce_add_epi32(acc32[o][r]);
        }
    }
}

// Each task takes tiles of kTileOut output features, decodes their weights to masks once, and
// reuses them for every token; within a tile each activation load serves kTileOut outputs.
void projection_avx512(const int8_t* input, const uint8_t* packed_weights, int32_t* output,
                       int64_t rows, int64_t in_features, int64_t out_features) {
    const int64_t bytes_per_row = in_features / 4;
    const int64_t chunks = in_features / kChunk;
    const int64_t tiles = (out_features + kTileOut - 1) / kTileOut;
    const int64_t work_per_tile = rows * in_features * kTileOut;
    at::parallel_for(0, tiles, bitnet::grain_size(work_per_tile), [&](int64_t t0, int64_t t1) {
        std::vector<ChunkMasks> masks(kTileOut * chunks);
        for (int64_t t = t0; t < t1; ++t) {
            const int64_t out0 = t * kTileOut;
            const int64_t outs = std::min<int64_t>(kTileOut, out_features - out0);
            for (int64_t o = 0; o < outs; ++o) {
                const uint8_t* w_row = packed_weights + (out0 + o) * bytes_per_row;
                for (int64_t c = 0; c < chunks; ++c) {
                    masks[o * chunks + c] = decode_chunk(w_row + c * kChunkBytes);
                }
            }
            if (outs == kTileOut) {
                int64_t row = 0;
                for (; row + kTileRows <= rows; row += kTileRows) {
                    projection_tile<kTileOut, kTileRows>(input, masks.data(), output, row, out0,
                                                         chunks, in_features, out_features);
                }
                for (; row < rows; ++row) {
                    projection_tile<kTileOut, 1>(input, masks.data(), output, row, out0, chunks,
                                                 in_features, out_features);
                }
            } else {
                for (int64_t o = 0; o < outs; ++o) {
                    for (int64_t row = 0; row < rows; ++row) {
                        projection_tile<1, 1>(input, masks.data() + o * chunks, output, row,
                                              out0 + o, chunks, in_features, out_features);
                    }
                }
            }
        }
    });
}

} // namespace
#endif

void projection(const int8_t* input, const uint8_t* packed_weights, int32_t* output, int64_t rows,
                int64_t in_features, int64_t out_features) {
#ifdef BITNET_AVX512_PROJECTION
    if (in_features % kChunk == 0) {
        projection_avx512(input, packed_weights, output, rows, in_features, out_features);
        return;
    }
#endif
    const int64_t bytes_per_row = in_features / 4;
    at::parallel_for(0, out_features, bitnet::grain_size(out_features), [&](int64_t begin,
                                                                           int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            const uint8_t* w_row = packed_weights + j * bytes_per_row;
            for (int64_t i = 0; i < rows; ++i) {
                const int8_t* x = input + i * in_features;
                int32_t pvalue = 0;
                for (int64_t b = 0; b < bytes_per_row; ++b) {
                    const uint8_t byte = w_row[b];
                    for (int t = 0; t < 4; ++t) {
                        const int32_t code = (byte >> (2 * t)) & 0b11;
                        pvalue += ((code & 1) - (code >> 1)) * x[4 * b + t];
                    }
                }
                output[i * out_features + j] = pvalue;
            }
        }
    });
}

namespace {

// out[r, n] = float(product[r, n]) / inv_scale[r] * weight_scale[n], stored as T.
// Row r of the product comes from token r, so it is scaled by that token's inv_scale.
template <typename T>
void rescale(const int32_t* product, const float* inv_scale, const float* weight_scale,
             int64_t scale_stride, T* out, int64_t rows, int64_t cols) {
    at::parallel_for(0, rows, bitnet::grain_size(cols), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float s = inv_scale[r];
            for (int64_t n = 0; n < cols; ++n) {
                out[r * cols + n] = static_cast<T>(static_cast<float>(product[r * cols + n]) / s *
                                                   weight_scale[n * scale_stride]);
            }
        }
    });
}

} // namespace

torch::Tensor ternary_linear(const torch::Tensor& activations, const torch::Tensor& weights,
                             const torch::Tensor& weight_scale) {
    TORCH_CHECK(activations.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(activations.is_contiguous(), "Activations must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "Weights must be contiguous");
    TORCH_CHECK(activations.dim() >= 2, "Activations must have at least 2 dimensions");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");
    TORCH_CHECK(activations.scalar_type() == torch::kFloat ||
                    activations.scalar_type() == torch::kBFloat16,
                "Activations must be float32 or bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kUInt8,
                "Weights must be packed uint8 from pack_weights");

    const int64_t cols = activations.size(-1);
    TORCH_CHECK(cols % 4 == 0, "in_features must be a multiple of 4");
    TORCH_CHECK(weights.size(1) * 4 == cols, "in_features mismatch: packed weights hold ",
                weights.size(1) * 4, " inputs per row, activations have ", cols);

    const int64_t out_cols = weights.size(0);
    TORCH_CHECK(weight_scale.numel() == 1 || weight_scale.numel() == out_cols,
                "weight_scale must hold 1 or out_features values");
    std::vector<int64_t> out_shape = activations.sizes().vec();
    out_shape.back() = out_cols;

    if (activations.numel() == 0) {
        return torch::zeros(out_shape, activations.scalar_type());
    }

    const int64_t rows = activations.numel() / cols;
    const at::Tensor scale = weight_scale.to(torch::kFloat).contiguous();

    // torch::empty buffers are already 64-byte aligned
    at::Tensor quantized = torch::empty({rows, cols}, torch::kInt8);
    at::Tensor inv_scale = torch::empty({rows}, torch::kFloat); // one scale per token
    at::Tensor product = torch::empty({rows, out_cols}, torch::kInt32);
    at::Tensor out = torch::empty(out_shape, activations.scalar_type());

    const int64_t scale_stride = scale.numel() == 1 ? 0 : 1;
    if (activations.scalar_type() == torch::kBFloat16) {
        quant::quantize_activations(activations.data_ptr<c10::BFloat16>(),
                                    quantized.data_ptr<int8_t>(), inv_scale.data_ptr<float>(),
                                    rows, cols);
    } else {
        quant::quantize_activations(activations.data_ptr<float>(), quantized.data_ptr<int8_t>(),
                                    inv_scale.data_ptr<float>(), rows, cols);
    }
    projection(quantized.data_ptr<int8_t>(), weights.data_ptr<uint8_t>(),
               product.data_ptr<int32_t>(), rows, cols, out_cols);
    if (activations.scalar_type() == torch::kBFloat16) {
        rescale(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(), scale.data_ptr<float>(),
                scale_stride, out.data_ptr<c10::BFloat16>(), rows, out_cols);
    } else {
        rescale(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(), scale.data_ptr<float>(),
                scale_stride, out.data_ptr<float>(), rows, out_cols);
    }
    return out;
}

// Unscaled ternary_linear, kept for bench/kernel.py
torch::Tensor kernel(const torch::Tensor& activations, const torch::Tensor& weights) {
    return ternary_linear(activations, weights, torch::ones({1}));
}

TORCH_LIBRARY(bitnet_cpp, m) {
    m.def("kernel(Tensor activations, Tensor weights) -> Tensor");
    m.def("ternary_linear(Tensor activations, Tensor weights, Tensor weight_scale) -> Tensor");
}
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) {
    m.impl("kernel", &kernel);
    m.impl("ternary_linear", &ternary_linear);
}
