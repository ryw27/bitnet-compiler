#pragma once
// #include <immintrin.h>
// #include <arm_neon.h>

#include <cstddef>
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>
#include <torch/torch.h>

namespace bitnet{
constexpr int64_t DEFAULT_GRAIN_SIZE = at::internal::GRAIN_SIZE; // 32768
inline int64_t grain_size(int64_t operations) {
    return std::max<int64_t>(1, DEFAULT_GRAIN_SIZE/operations);
}

}

// Fused ternary linear: Y = quant(X) * W^T * weight_scale, returned in X's dtype.
//   input:        [..., K] float32 or bfloat16 activations, quantized per token to int8
//   weights:      [N, K/4] uint8, 2-bit packed by pack_weights
//   weight_scale: 1 or N floats
torch::Tensor ternary_linear(const torch::Tensor& input, const torch::Tensor& weights,
                             const torch::Tensor& weight_scale);
