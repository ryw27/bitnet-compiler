#pragma once

#include <cstdint>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/torch.h>

// AVX-512 matmul for rows [row_begin, row_end). Shared by avx_kernel and combined_kernel.
void avx_kernel_rows(const c10::BFloat16* x_ptr, const uint8_t* w_ptr, c10::BFloat16* out_ptr,
                     int64_t row_begin, int64_t row_end, int64_t in_features, int64_t out_features,
                     int64_t packed_in_features);

// AVX-512 with packed uint8 weights [N, K/4], bf16 activations.
torch::Tensor avx_kernel(const torch::Tensor& input, const torch::Tensor& weights);
