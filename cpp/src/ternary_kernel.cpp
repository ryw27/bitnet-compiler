#include "ternary_kernel.h"
#include "quantization.h"
#include <c10/core/ScalarType.h>
#include <cmath>
#include <torch/extension.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/library.h>

// ----------- Parallelism -------------
void projection(const int8_t* input, const int8_t* weights, int32_t* output, int64_t in_height,
                int64_t in_width, int64_t w_height, int64_t w_width) {
    int64_t out_width = w_width;
    int64_t out_height = in_height;
    at::parallel_for(0, out_width, grain_size(out_width), [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            for (int64_t i = 0; i < out_height; ++i) {
                int32_t pvalue = 0;
                for (int64_t k = 0; k < in_width; ++k) {
                    int8_t weight_val = weights[j * in_width + k];
                    switch (weight_val) {
                    case 1:
                        pvalue += input[i * in_width + k];
                        break;
                    case -1:
                        pvalue -= input[i * in_width + k];
                        break;
                    case 0:
                        break;
                    }
                }
                output[i * out_width + j] = pvalue;
            }
        }
    });
}

torch::Tensor kernel(const torch::Tensor& activations, const torch::Tensor& weights) {
    TORCH_CHECK(activations.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(activations.is_contiguous(), "Activations must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "Weights must be contiguous");
    TORCH_CHECK(activations.dim() >= 2, "Activations must have at least 2 dimensions");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");
    TORCH_CHECK(activations.scalar_type() == torch::kFloat ||
                    activations.scalar_type() == torch::kBFloat16,
                "Activations must be float32 or bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kInt8, "Weights must be int8");

    const int64_t cols = activations.size(-1);
    TORCH_CHECK(weights.size(1) == cols, "in_features mismatch");

    const int64_t out_cols = weights.size(0);
    std::vector<int64_t> out_shape = activations.sizes().vec();
    out_shape.back() = out_cols;

    if (activations.numel() == 0) {
        return torch::zeros(out_shape, activations.scalar_type());
    }

    const int64_t rows = activations.numel() / cols;

    const at::Tensor float_activations = activations.to(torch::kFloat);

    at::Tensor quantized = torch::empty({rows, cols}, torch::kInt8);
    at::Tensor inv_scale = torch::empty({rows}, torch::kFloat); // one scale per token
    at::Tensor product = torch::empty({rows, out_cols}, torch::kInt32);
    at::Tensor out = torch::empty({rows, out_cols}, torch::kFloat);

    quant::quantize_activations(float_activations.data_ptr<float>(), quantized.data_ptr<int8_t>(),
                                inv_scale.data_ptr<float>(), rows, cols);
    projection(quantized.data_ptr<int8_t>(), weights.data_ptr<int8_t>(),
               product.data_ptr<int32_t>(), rows, cols, cols, out_cols);
    // Row r of the product comes from token r, so it is scaled by that token's inv_scale.
    quant::dequantize_activations(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(),
                                  out.data_ptr<float>(), rows, out_cols);

    return out.view(out_shape).to(activations.scalar_type());
}
// ----------- Parallelism -------------

// ----------- AVX -------------
/**TODO:
Implement ternary_linear(x, packed_weight, weight_scale):

Allocate 64-byte-aligned scratch buffer q_buf (std::aligned_alloc) for [M, K] int8 activations

Quantize all M rows via quantize_row_bf16_to_int8

Parallelize [M, N] output tiles with #pragma omp parallel for collapse(2)

Rescale float(dot) * act_scale[m] * weight_scale[n] in float32 and store as c10::BFloat16

Y = XW^T
 */

int32_t dot_ternary_avx512(const int8_t* xq_row, const uint8_t* w_row, int64_t COLS) {
    // One cache line has 64 bytes => 64 * 4 = 256 weights
    // Each element in the q_row is 8 bits so we can fit 64 steps in one run in AVX register
    // However, due to integer overflow limits, it is better to use int32_t
    // For bitnet specifically, int16_t should work based on the projection dimensions, but we'll
    // just use int32_t. We can run 16 steps at once
    // We use 4 accumulators, however, to make maximum use of vectorization ALUs
    // 01 -> 1
    // 10 -> -1
    // Thus, we can and the weights with 10101010.... to extract the negative numbers
    // And 01010101.... to extract positive numbers
    // Then, we have to compress down into 16 bits (16 steps per accumulator)
    // 01000100 -> 00001010

    __m512i acc0 = _mm512_setzero_epi32();
    __m512i acc1 = _mm512_setzero_epi32();
    __m512i acc2 = _mm512_setzero_epi32();
    __m512i acc3 = _mm512_setzero_epi32();

    for (int c = 0; c < COLS; c += 64) {
        // We need 64 weights, which takes 16 bytes, two uint64_t's
        uint64_t w0, w1;
        const uint8_t* cur_weights = w_row + (c / 4);
        std::memcpy(&w0, cur_weights + 0, sizeof(uint64_t));
        std::memcpy(&w1, cur_weights + 8, sizeof(uint64_t));

        // Get bitmasks
        uint32_t pos_mask_o0 = static_cast<uint32_t>(_pext_u64(w0, 0x5555555555555555ULL));
        uint32_t neg_mask_o0 = static_cast<uint32_t>(_pext_u64(w0, 0xAAAAAAAAAAAAAAAAULL));
        uint32_t pos_mask_o1 = static_cast<uint32_t>(_pext_u64(w1, 0x5555555555555555ULL));
        uint32_t neg_mask_o1 = static_cast<uint32_t>(_pext_u64(w1, 0xAAAAAAAAAAAAAAAAULL));
        __mmask16 pos0, pos1, pos2, pos3;
        __mmask16 neg0, neg1, neg2, neg3;
        pos0 = static_cast<__mmask16>(pos_mask_o0);
        pos1 = static_cast<__mmask16>(pos_mask_o0 >> 16);
        pos2 = static_cast<__mmask16>(pos_mask_o1);
        pos3 = static_cast<__mmask16>(pos_mask_o1 >> 16);
        neg0 = static_cast<__mmask16>(neg_mask_o0);
        neg1 = static_cast<__mmask16>(neg_mask_o0 >> 16);
        neg2 = static_cast<__mmask16>(neg_mask_o1);
        neg3 = static_cast<__mmask16>(neg_mask_o1 >> 16);
        // __m512i _mm512_mask_add_epi32(__m512i src, __mmask16 k, __m512i a, __m512i b)
        // dst[i] = (bit i of k == 1) ? (a[i] + b[i]) : src[i]

        // Load the actual values
        const int8_t* cur_values = xq_row + c;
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

    // Accumulate the accumulators and reduce to one number
    __m512i total = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
    return _mm512_reduce_add_epi32(total);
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

    // Get quantized vector, int8 values
    const auto& [quant_x, act_scales] = quantize_activations_bf16(input);

    const int64_t x_COLS = input.size(-1);
    const int64_t x_ROWS = input.numel() / x_COLS;
    const int64_t w_ROWS = weights.size(0);
    const int64_t w_COLS = weights.size(1);
    TORCH_CHECK(w_COLS * 4 == x_COLS, "in_features mismatch");
    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = w_ROWS;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));

    // Get ptrs
    const auto* w_ptr = weights.data_ptr<uint8_t>();
    const auto* ws_ptr = act_scales.data_ptr<float>();
    c10::BFloat16* out_ptr = out.data_ptr<c10::BFloat16>();

    for (int64_t r = 0; r < x_ROWS; r++) {
        int8_t* cur_row = quant_x.data_ptr<int8_t>() + x_COLS * r;
        const float act_scale = ws_ptr[r];
        for (int64_t c = 0; c < w_ROWS; c++) {
            auto* cur_col = w_ptr + c * w_COLS;
            const int32_t res = dot_ternary_avx512(cur_row, cur_col, x_COLS);
            const float rescaled = static_cast<float>(res) / act_scale;
            out_ptr[r * w_ROWS + c] = static_cast<c10::BFloat16>(rescaled);
        }
    }

    return out;
}

// ----------- AVX -------------

TORCH_LIBRARY(bitnet_cpp, m) { m.def("kernel(Tensor activations, Tensor weights) -> Tensor"); }
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) { m.impl("kernel", &kernel); }
