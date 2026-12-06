#include "ternary_kernel.h"
#include "quantization.h"
#include <stdexcept>
#include <cmath>
#include <torch/extension.h>

void projection(const int8_t* input, const int8_t* weights, int32_t* output, int64_t in_height,
                int64_t in_width, int64_t w_height, int64_t w_width) {
    int64_t out_width = w_width;
    int64_t out_height = in_height;
    at::parallel_for(0, out_width, bitnet::grain_size(out_width), [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            for (int64_t i = 0; i < out_height; ++i) {
                int32_t pvalue = 0;
                for (int64_t k = 0; k < in_width; ++k) {
                    int8_t weight_val = weights[j * in_width + k];
                    switch (weight_val) {
                    case 1:
                        pvalue += input[i * in_width + k];
                        break;
                    case -1:
                        pvalue -= input[i * in_width + k];
                        break;
                    case 0:
                        break;
                    }
                }
                output[i * out_width + j] = pvalue;
            }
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
    const int8_t* w_ptr = weights.data_ptr<int8_t>();

    at::Tensor qzd_act = torch::empty({A_ROWS, A_COLS});
    int8_t* qzd_act_ptr = qzd_act.data_ptr<int8_t>();

    at::Tensor mat_product = torch::empty({A_ROWS, W_COLS});
    at::Tensor out = torch::empty({A_ROWS, OUT_COLS});
    float* out_ptr = out.data_ptr<float>();
    int32_t* mat_product_ptr = mat_product.data_ptr<int32_t>();

    float scale_factor = quant::quantize_activations(act_ptr, qzd_act_ptr, 8, A_ROWS, A_COLS);
    projection(qzd_act_ptr, w_ptr, mat_product_ptr, A_ROWS, A_COLS, W_ROWS, W_COLS);
    quant::dequantize_activations(, out_ptr, scale_factor, A_ROWS, A_COLS);

    std::vector<int64_t> out_shape = activations.sizes().vec();
    out_shape.back() = OUT_COLS;
    return out.view(out_shape);
}
