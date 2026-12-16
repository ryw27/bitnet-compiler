#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <immintrin.h>
#include <omp.h>
#include <torch/torch.h>

constexpr int64_t DEFAULT_GRAIN_SIZE = at::internal::GRAIN_SIZE; // 32768

inline int64_t grain_size(int64_t operations) {
    return std::max<int64_t>(1, DEFAULT_GRAIN_SIZE / operations);
}

// Executes a fused ternary linear projection: Y = X*W^T + scale
// 1. INT8 quantization of bfloat16 activations X [..., K]
// 2. Branchless AVX-512 masked addition against 2-bit packed weights [N, K/4]
// 3. Float32 rescaling and store as bfloat16
torch::Tensor ternary_linear(const torch::Tensor& input, const torch::Tensor& weights,
                             const torch::Tensor& scale);

// Quant steps
