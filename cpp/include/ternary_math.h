#pragma once

#include <array>
#include <cstdint>
#include <torch/headeronly/util/BFloat16.h>

// ----------------------- AVX helpers -------------------------------

// Dot one activation row against 4 packed weight columns (stored as rows in memory).
// We use 4 since anymore might oversaturate the avx registers.
std::array<int32_t, 4> ternary_dot(const int8_t* x_row, const uint8_t* w_tile,
                                   int64_t weight_stride, int64_t in_features);

// Same tile-4 dot with unpacked int8 weights {-1,0,+1}.
std::array<int32_t, 4> ternary_dot_unpacked(const int8_t* x_row, const int8_t* w_tile,
                                            int64_t weight_stride, int64_t in_features);

// Convert 4 float32 values to bf16 and store as one 64-bit write.
void store_results(c10::BFloat16* dst, const float* src);

// ----------------------- Parallel AVX GEMM -------------------------------
// Y = (X_bf16 @ W^T) / act_scale * weight_scale
// Parallelizes over output tiles (N/4), keeping each thread's weight slice hot
// while streaming activation rows — works for decode (M=1) and prefill.
// out_features must be a multiple of 4.

void ternary_gemm_avx_packed(const c10::BFloat16* x, const uint8_t* w, c10::BFloat16* out,
                             float weight_scale, int64_t rows, int64_t in_features,
                             int64_t out_features);

void ternary_gemm_avx_unpacked(const c10::BFloat16* x, const int8_t* w, c10::BFloat16* out,
                               float weight_scale, int64_t rows, int64_t in_features,
                               int64_t out_features);

// ----------------------- Scalar helpers -------------------------------

// Decode one packed ternary code: 00=0, 01=+1, 10=-1.
int8_t unpack_ternary(uint8_t byte, int lane);

// Y = X @ W^T. Parallel over output features (scalar; kept for reference).
// Packed W: [out_features, in_features/4] uint8.
void ternary_matmul_packed(const int8_t* x, const uint8_t* w, int32_t* y, int64_t rows,
                           int64_t in_features, int64_t out_features);

// Unpacked W: [out_features, in_features] int8 in {-1,0,+1}.
void ternary_matmul_unpacked(const int8_t* x, const int8_t* w, int32_t* y, int64_t rows,
                             int64_t in_features, int64_t out_features);
