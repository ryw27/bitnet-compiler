#pragma once

#include <torch/torch.h>

// AVX-512 + packing kernel
torch::Tensor avx_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                         const torch::Tensor& scale);
