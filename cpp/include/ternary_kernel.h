#pragma once

#include <torch/torch.h>

// AVX-512 + parallel + packing over rows
torch::Tensor combined_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale);
