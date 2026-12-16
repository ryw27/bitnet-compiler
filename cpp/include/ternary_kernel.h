#pragma once

#include <torch/torch.h>

// AVX-512 + parallel_for over rows. Packed uint8 weights [N, K/4], bf16 activations.
torch::Tensor combined_kernel(const torch::Tensor& input, const torch::Tensor& weights);
