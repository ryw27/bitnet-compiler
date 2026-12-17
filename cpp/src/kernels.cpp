#include "kernels.h"
#include "quantization.h"
#include "ternary_math.h"

#include <ATen/Parallel.h>
#include <immintrin.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <vector>

// ----------------------- avx_kernel -------------------------------
// Y = (X @ W^T) / act_scale * weight_scale
// AVX-512 only (serial over rows). Packed uint8 weights.
// Kept as a single-thread reference for microbenches.
torch::Tensor avx_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                         const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(),
                "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kByte, "Weights must be packed uint8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    const int64_t packed_width = weights.size(1); // in_features / 4
    TORCH_CHECK(packed_width * 4 == in_features, "packed width must be in_features/4");
    TORCH_CHECK(out_features % 4 == 0, "out_features must be a multiple of 4");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));

    const float w_scale = scale.item<float>();
    const auto* x_ptr = input.data_ptr<c10::BFloat16>();
    const auto* w_ptr = weights.data_ptr<uint8_t>();
    auto* out_ptr = out.data_ptr<c10::BFloat16>();

    std::vector<int8_t> x_q(static_cast<size_t>(in_features));
    for (int64_t row = 0; row < num_rows; ++row) {
        const float act_scale =
            quantize_row_bf16(x_ptr + row * in_features, x_q.data(), in_features);

        for (int64_t n = 0; n < out_features; n += 4) {
            if (n + 8 <= out_features) {
                _mm_prefetch(w_ptr + (n + 4) * packed_width, _MM_HINT_T0);
            }
            float vals[4];
            auto dots =
                ternary_dot(x_q.data(), w_ptr + n * packed_width, packed_width, in_features);
            for (int t = 0; t < 4; ++t) {
                vals[t] = static_cast<float>(dots[static_cast<size_t>(t)]) / act_scale * w_scale;
            }
            store_results(out_ptr + row * out_features + n, vals);
        }
    }
    return out;
}

// ----------------------- avx_unpacked_kernel -------------------------------
torch::Tensor avx_unpacked_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                  const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(),
                "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kInt8, "Weights must be int8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    TORCH_CHECK(weights.size(1) == in_features, "in_features mismatch");
    TORCH_CHECK(out_features % 4 == 0, "out_features must be a multiple of 4");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));

    const float w_scale = scale.item<float>();
    const auto* x_ptr = input.data_ptr<c10::BFloat16>();
    const auto* w_ptr = weights.data_ptr<int8_t>();
    auto* out_ptr = out.data_ptr<c10::BFloat16>();

    std::vector<int8_t> x_q(static_cast<size_t>(in_features));
    for (int64_t row = 0; row < num_rows; ++row) {
        const float act_scale =
            quantize_row_bf16(x_ptr + row * in_features, x_q.data(), in_features);

        for (int64_t n = 0; n < out_features; n += 4) {
            if (n + 8 <= out_features) {
                _mm_prefetch(w_ptr + (n + 4) * in_features, _MM_HINT_T0);
            }
            float vals[4];
            auto dots =
                ternary_dot_unpacked(x_q.data(), w_ptr + n * in_features, in_features, in_features);
            for (int t = 0; t < 4; ++t) {
                vals[t] = static_cast<float>(dots[static_cast<size_t>(t)]) / act_scale * w_scale;
            }
            store_results(out_ptr + row * out_features + n, vals);
        }
    }
    return out;
}

// ----------------------- parallel_kernel -------------------------------
// AVX-512 + parallel over output tiles (N/4). Same core as combined.
torch::Tensor parallel_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(),
                "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kByte, "Weights must be packed uint8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    const int64_t packed_width = weights.size(1);
    TORCH_CHECK(packed_width * 4 == in_features, "packed width must be in_features/4");
    TORCH_CHECK(out_features % 4 == 0, "out_features must be a multiple of 4");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));
    if (input.numel() == 0) {
        return out;
    }

    ternary_gemm_avx_packed(input.data_ptr<c10::BFloat16>(), weights.data_ptr<uint8_t>(),
                            out.data_ptr<c10::BFloat16>(), scale.item<float>(), num_rows,
                            in_features, out_features);
    return out;
}

// ----------------------- parallel_unpacked_kernel -------------------------------
torch::Tensor parallel_unpacked_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                       const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(),
                "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kInt8, "Weights must be int8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    TORCH_CHECK(weights.size(1) == in_features, "in_features mismatch");
    TORCH_CHECK(out_features % 4 == 0, "out_features must be a multiple of 4");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));
    if (input.numel() == 0) {
        return out;
    }

    ternary_gemm_avx_unpacked(input.data_ptr<c10::BFloat16>(), weights.data_ptr<int8_t>(),
                              out.data_ptr<c10::BFloat16>(), scale.item<float>(), num_rows,
                              in_features, out_features);
    return out;
}

// ----------------------- parallel_only_kernel -------------------------------
// No SIMD: scalar ternary unpack + parallel_for over output features.
torch::Tensor parallel_only_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                                   const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(),
                "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kByte, "Weights must be packed uint8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    const int64_t packed_width = weights.size(1);
    TORCH_CHECK(packed_width * 4 == in_features, "packed width must be in_features/4");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));
    if (input.numel() == 0) {
        return out;
    }

    const float w_scale = scale.item<float>();
    at::Tensor x_q = torch::empty({num_rows, in_features}, torch::kInt8);
    at::Tensor act_scale = torch::empty({num_rows}, torch::kFloat);
    at::Tensor product = torch::empty({num_rows, out_features}, torch::kInt32);

    quantize_parallel_bf16(input.data_ptr<c10::BFloat16>(), x_q.data_ptr<int8_t>(),
                           act_scale.data_ptr<float>(), num_rows, in_features);
    ternary_matmul_packed(x_q.data_ptr<int8_t>(), weights.data_ptr<uint8_t>(),
                          product.data_ptr<int32_t>(), num_rows, in_features, out_features);

    auto* out_ptr = out.data_ptr<c10::BFloat16>();
    const auto* dots = product.data_ptr<int32_t>();
    const auto* scales = act_scale.data_ptr<float>();
    at::parallel_for(0, num_rows, 1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float inv = scales[r];
            for (int64_t n = 0; n < out_features; ++n) {
                out_ptr[r * out_features + n] = static_cast<c10::BFloat16>(
                    static_cast<float>(dots[r * out_features + n]) / inv * w_scale);
            }
        }
    });
    return out;
}

torch::Tensor parallel_only_unpacked_kernel(const torch::Tensor& input,
                                            const torch::Tensor& weights,
                                            const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(),
                "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "Activations must be bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kInt8, "Weights must be int8");

    const int64_t in_features = input.size(-1);
    const int64_t num_rows = input.numel() / in_features;
    const int64_t out_features = weights.size(0);
    TORCH_CHECK(weights.size(1) == in_features, "in_features mismatch");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.back() = out_features;
    torch::Tensor out = torch::empty(out_sizes, input.options().dtype(torch::kBFloat16));
    if (input.numel() == 0) {
        return out;
    }

    const float w_scale = scale.item<float>();
    at::Tensor x_q = torch::empty({num_rows, in_features}, torch::kInt8);
    at::Tensor act_scale = torch::empty({num_rows}, torch::kFloat);
    at::Tensor product = torch::empty({num_rows, out_features}, torch::kInt32);

    quantize_parallel_bf16(input.data_ptr<c10::BFloat16>(), x_q.data_ptr<int8_t>(),
                           act_scale.data_ptr<float>(), num_rows, in_features);
    ternary_matmul_unpacked(x_q.data_ptr<int8_t>(), weights.data_ptr<int8_t>(),
                            product.data_ptr<int32_t>(), num_rows, in_features, out_features);

    auto* out_ptr = out.data_ptr<c10::BFloat16>();
    const auto* dots = product.data_ptr<int32_t>();
    const auto* scales = act_scale.data_ptr<float>();
    at::parallel_for(0, num_rows, 1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float inv = scales[r];
            for (int64_t n = 0; n < out_features; ++n) {
                out_ptr[r * out_features + n] = static_cast<c10::BFloat16>(
                    static_cast<float>(dots[r * out_features + n]) / inv * w_scale);
            }
        }
    });
    return out;
}

// ----------------------- combined_kernel -------------------------------
// Flagship: same N-tile AVX parallel path as parallel_kernel.
torch::Tensor combined_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale) {
    return parallel_kernel(input, weights, scale);
}

// ----------------------- registration -------------------------------

TORCH_LIBRARY(bitnet_cpp, m) {
    m.def("avx_kernel(Tensor activations, Tensor weights, Tensor scale) -> Tensor");
    m.def("avx_unpacked_kernel(Tensor activations, Tensor weights, Tensor scale) -> Tensor");
    m.def("parallel_kernel(Tensor activations, Tensor weights, Tensor scale) -> Tensor");
    m.def("parallel_unpacked_kernel(Tensor activations, Tensor weights, Tensor scale) -> Tensor");
    m.def("parallel_only_kernel(Tensor activations, Tensor weights, Tensor scale) -> Tensor");
    m.def("parallel_only_unpacked_kernel(Tensor activations, Tensor weights, Tensor scale) -> Tensor");
    m.def("combined_kernel(Tensor activations, Tensor weights, Tensor scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) {
    m.impl("avx_kernel", &avx_kernel);
    m.impl("avx_unpacked_kernel", &avx_unpacked_kernel);
    m.impl("parallel_kernel", &parallel_kernel);
    m.impl("parallel_unpacked_kernel", &parallel_unpacked_kernel);
    m.impl("parallel_only_kernel", &parallel_only_kernel);
    m.impl("parallel_only_unpacked_kernel", &parallel_only_unpacked_kernel);
    m.impl("combined_kernel", &combined_kernel);
}
