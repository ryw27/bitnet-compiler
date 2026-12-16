#include "parallel_kernel.h"
#include "quantization.h"

#include <algorithm>
#include <torch/extension.h>
#include <vector>

constexpr int64_t DEFAULT_GRAIN_SIZE = at::internal::GRAIN_SIZE; // 32768

int64_t grain_size(int64_t n) { return std::max<int64_t>(1, DEFAULT_GRAIN_SIZE / n); }

// Y = X @ W^T with ternary int8 weights {-1,0,+1}.
void ternary_matmul(const int8_t* x, const int8_t* w, int32_t* y, int64_t rows,
                    int64_t in_features, int64_t out_features) {
    at::parallel_for(0, out_features, grain_size(out_features), [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; ++n) {
            for (int64_t row = 0; row < rows; ++row) {
                int32_t sum = 0;
                for (int64_t k = 0; k < in_features; ++k) {
                    const int8_t wk = w[n * in_features + k];
                    if (wk == 1) {
                        sum += x[row * in_features + k];
                    } else if (wk == -1) {
                        sum -= x[row * in_features + k];
                    }
                }
                y[row * out_features + n] = sum;
            }
        }
    });
}

torch::Tensor parallel_kernel(const torch::Tensor& input, const torch::Tensor& weights,
                              const torch::Tensor& scale) {
    TORCH_CHECK(input.device().is_cpu() && weights.device().is_cpu() && scale.device().is_cpu(),
                "All tensors must be on CPU");
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous(), "input/weights must be contiguous");
    TORCH_CHECK(input.dim() >= 2 && weights.dim() == 2, "Bad ranks");
    TORCH_CHECK(input.scalar_type() == torch::kFloat || input.scalar_type() == torch::kBFloat16,
                "Activations must be float32 or bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kInt8, "Weights must be int8");

    const int64_t in_features = input.size(-1);
    const int64_t out_features = weights.size(0);
    TORCH_CHECK(weights.size(1) == in_features, "in_features mismatch");
    TORCH_CHECK(scale.numel() == 1, "scale must be a scalar");

    std::vector<int64_t> out_shape = input.sizes().vec();
    out_shape.back() = out_features;
    if (input.numel() == 0) {
        return torch::zeros(out_shape, input.scalar_type());
    }

    const int64_t rows = input.numel() / in_features;
    const at::Tensor x_f32 = input.to(torch::kFloat);
    at::Tensor x_q = torch::empty({rows, in_features}, torch::kInt8);
    at::Tensor act_scale = torch::empty({rows}, torch::kFloat);
    at::Tensor product = torch::empty({rows, out_features}, torch::kInt32);
    at::Tensor out = torch::empty({rows, out_features}, torch::kFloat);

    quantize_activations(x_f32.data_ptr<float>(), x_q.data_ptr<int8_t>(), act_scale.data_ptr<float>(),
                         rows, in_features);
    ternary_matmul(x_q.data_ptr<int8_t>(), weights.data_ptr<int8_t>(), product.data_ptr<int32_t>(),
                   rows, in_features, out_features);
    dequantize_activations(product.data_ptr<int32_t>(), act_scale.data_ptr<float>(),
                           out.data_ptr<float>(), rows, out_features);

    return (out.view(out_shape) * scale.to(torch::kFloat)).to(input.scalar_type());
}
