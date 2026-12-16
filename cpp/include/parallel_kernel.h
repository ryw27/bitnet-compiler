#pragma once

#include <torch/torch.h>

// Parallel + packing only kernel
torch::Tensor parallel_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale);
