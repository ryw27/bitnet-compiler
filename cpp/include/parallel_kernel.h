#pragma once

#include <algorithm>
#include <cstdint>
#include <torch/torch.h>

constexpr int64_t DEFAULT_GRAIN_SIZE = at::internal::GRAIN_SIZE; // 32768

inline int64_t grain_size(int64_t operations) {
    return std::max<int64_t>(1, DEFAULT_GRAIN_SIZE / operations);
}

void projection(const int8_t* input, const int8_t* weights, int32_t* output, int64_t in_height,
                int64_t in_width, int64_t w_height, int64_t w_width);

// Parallel (at::parallel_for) ternary linear: int8 weights [N, K], float/bf16 activations.
torch::Tensor parallel_kernel(const torch::Tensor& activations, const torch::Tensor& weights);
