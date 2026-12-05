#include "ternary_kernel.h"
#include "quantization.h"
#include <cmath>
#include <torch/extension.h>

void projection(int8_t* input, int8_t* weights_t, int8_t* output, int64_t in_width,
                int64_t in_height, int64_t w_width, int64_t w_height) {
    int64_t out_width = w_width;
    int64_t out_height = in_height;
    at::parallel_for(
        0, out_width, bitnet::grain_size(out_width), [&](int64_t begin_i, int64_t end_i) {
            for (size_t i = begin_i; i < end_i; ++i) {
                at::parallel_for(
                    0, out_height, bitnet::grain_size(out_height),
                    [&](int64_t begin_j, int64_t end_j) {
                        for (size_t j = begin_j; j < end_j; ++j) {
                            int8_t pvalue = at::parallel_reduce(
                                0, in_width, bitnet::grain_size(in_width), 0,
                                [&](int64_t begin_k, int64_t end_k, int8_t init) -> float {
                                    int8_t intermediate = init;
                                    for (size_t k = begin_k; k < end_k; ++k) {
                                        int8_t weight_val = weights_t[k * w_width + j];
                                        switch (weight_val) {
                                        case 1:
                                            intermediate += input[i * in_width + k];
                                        case -1:
                                            intermediate -= input[i * in_width + k];
                                        }
                                    }
                                    return intermediate;
                                },
                                [](int8_t a, int8_t b) -> int8_t { return a + b; });
                            output[i * out_width + j] = pvalue;
                        }
                    });
            }
        });
}

torch::Tensor kernel(const torch::Tensor& activations, const torch::Tensor& weights) {
    TORCH_CHECK(activations.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(activations.is_contiguous());
    TORCH_CHECK(weights.is_contiguous());
    TORCH_CHECK(activations.dim() >= 2, "Activations must be 2D or 3D");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");

    const int64_t A_COLS = activations.size(-1);
    const int64_t A_ROWS = activations.numel() / A_COLS;

    const int64_t W_COLS = weights.size(0);
    const int64_t W_ROWS = weights.size(1);
    const int64_t OUT_COLS = W_COLS;

    const float* act_ptr = activations.data_ptr<float>();
    const int8_t* w_t_ptr = weights.t().data_ptr<int8_t>();

    at::Tensor qzd_act = torch::empty({A_ROWS, A_COLS});
    int8_t* qzd_act_ptr = qzd_act.data_ptr<int8_t>();

    at::Tensor out = torch::empty({A_ROWS, OUT_COLS});
    float* out_ptr = out.data_ptr<float>();

    float scale_factor = quant::quantize_activations(act_ptr, qzd_act_ptr, 8, A_ROWS, A_COLS);
    quant::dequantize_activations(qzd_act_ptr, out_ptr, scale_factor, A_ROWS, A_COLS);

    std::vector<int64_t> out_shape = activations.sizes().vec();
    out_shape.back() = OUT_COLS;
    return out.view(out_shape);
}
