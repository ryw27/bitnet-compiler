#pragma once

#include <torch/torch.h>

// AVX-512 only (serial over rows). Packed uint8 weights [N, K/4], bf16 activations.
torch::Tensor avx_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                         const torch::Tensor& scale);

// AVX-512 only (serial over rows). Unpacked int8 weights [N, K] in {-1,0,+1}.
torch::Tensor avx_unpacked_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                  const torch::Tensor& scale);

// AVX-512 + parallel over output tiles (N/4). Packed uint8 weights [N, K/4].
torch::Tensor parallel_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale);

// AVX-512 + parallel over output tiles (N/4). Unpacked int8 weights [N, K].
torch::Tensor parallel_unpacked_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                       const torch::Tensor& scale);

// Parallelism only (no SIMD): scalar unpack + at::parallel_for over N.
torch::Tensor parallel_only_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                   const torch::Tensor& scale);

// Parallelism only (no SIMD), unpacked int8 weights.
torch::Tensor parallel_only_unpacked_kernel(const torch::Tensor& input,
                                            const torch::Tensor& weights,
                                            const torch::Tensor& scale);

// Flagship: same N-tile AVX parallel path as parallel_kernel.
torch::Tensor combined_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale);
