#pragma once

#include <torch/torch.h>

// AVX-512 only (serial over rows). Packed uint8 weights [N, K/4], bf16 activations.
torch::Tensor avx_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                         const torch::Tensor& scale);

// AVX-512 only (serial over rows). Unpacked int8 weights [N, K] in {-1,0,+1}.
torch::Tensor avx_unpacked_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                  const torch::Tensor& scale);

// Parallel + scalar. Packed uint8 weights [N, K/4], bf16 activations.
torch::Tensor parallel_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale);

// Parallel + scalar. Unpacked int8 weights [N, K] in {-1,0,+1}, bf16 activations.
torch::Tensor parallel_unpacked_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                       const torch::Tensor& scale);

// AVX-512 + parallel_for over rows. Packed uint8 weights [N, K/4], bf16 activations.
torch::Tensor combined_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale);
