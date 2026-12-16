#include "ternary_kernel.h"
#include "quantization.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <torch/extension.h>
#include <torch/library.h>

void projection(const int8_t* input, const uint8_t* packed_weights, int32_t* output, int64_t rows,
                int64_t in_features, int64_t out_features) {
    const int64_t bytes_per_row = in_features / 4;
    at::parallel_for(0, out_features, bitnet::grain_size(out_features), [&](int64_t begin,
                                                                           int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            const uint8_t* w_row = packed_weights + j * bytes_per_row;
            for (int64_t i = 0; i < rows; ++i) {
                const int8_t* x = input + i * in_features;
                int32_t pvalue = 0;
                for (int64_t b = 0; b < bytes_per_row; ++b) {
                    const uint8_t byte = w_row[b];
                    for (int t = 0; t < 4; ++t) {
                        const int32_t code = (byte >> (2 * t)) & 0b11;
                        pvalue += ((code & 1) - (code >> 1)) * x[4 * b + t];
                    }
                }
                output[i * out_features + j] = pvalue;
            }
        }
    });
}

namespace {

// out[r, n] = float(product[r, n]) / inv_scale[r] * weight_scale[n], stored as T.
// Row r of the product comes from token r, so it is scaled by that token's inv_scale.
template <typename T>
void rescale(const int32_t* product, const float* inv_scale, const float* weight_scale,
             int64_t scale_stride, T* out, int64_t rows, int64_t cols) {
    at::parallel_for(0, rows, bitnet::grain_size(cols), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float s = inv_scale[r];
            for (int64_t n = 0; n < cols; ++n) {
                out[r * cols + n] = static_cast<T>(static_cast<float>(product[r * cols + n]) / s *
                                                   weight_scale[n * scale_stride]);
            }
        }
    });
}

// Time split of ternary_linear, for the benchmarks. Off by default: when off, a call only
// reads one atomic flag. Totals are in nanoseconds, summed over calls until read.
enum Phase { kSetup, kQuantize, kProjection, kRescale, kNumPhases };
std::atomic<bool> g_profiling{false};
std::atomic<int64_t> g_profile_calls{0};
std::atomic<int64_t> g_phase_ns[kNumPhases];

class PhaseTimer {
  public:
    PhaseTimer() : enabled_(g_profiling.load(std::memory_order_relaxed)) {
        if (enabled_) last_ = Clock::now();
    }
    // Charge the time since the previous mark to phase p.
    void mark(Phase p) {
        if (!enabled_) return;
        const auto now = Clock::now();
        g_phase_ns[p].fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count(),
            std::memory_order_relaxed);
        last_ = now;
    }
    ~PhaseTimer() {
        if (enabled_) g_profile_calls.fetch_add(1, std::memory_order_relaxed);
    }

  private:
    using Clock = std::chrono::steady_clock;
    bool enabled_;
    Clock::time_point last_;
};

} // namespace

void set_profiling(bool enabled) { g_profiling.store(enabled); }

// [calls, setup_ns, quantize_ns, projection_ns, rescale_ns] since the last read; resets them.
torch::Tensor profile_stats() {
    torch::Tensor stats = torch::empty({1 + kNumPhases}, torch::kInt64);
    int64_t* out = stats.data_ptr<int64_t>();
    out[0] = g_profile_calls.exchange(0);
    for (int p = 0; p < kNumPhases; ++p) out[1 + p] = g_phase_ns[p].exchange(0);
    return stats;
}

torch::Tensor ternary_linear(const torch::Tensor& activations, const torch::Tensor& weights,
                             const torch::Tensor& weight_scale) {
    TORCH_CHECK(activations.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(weights.device().is_cpu(), "Device must be CPU");
    TORCH_CHECK(activations.is_contiguous(), "Activations must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "Weights must be contiguous");
    TORCH_CHECK(activations.dim() >= 2, "Activations must have at least 2 dimensions");
    TORCH_CHECK(weights.dim() == 2, "Weights must be 2D");
    TORCH_CHECK(activations.scalar_type() == torch::kFloat ||
                    activations.scalar_type() == torch::kBFloat16,
                "Activations must be float32 or bfloat16");
    TORCH_CHECK(weights.scalar_type() == torch::kUInt8,
                "Weights must be packed uint8 from pack_weights");

    const int64_t cols = activations.size(-1);
    TORCH_CHECK(cols % 4 == 0, "in_features must be a multiple of 4");
    TORCH_CHECK(weights.size(1) * 4 == cols, "in_features mismatch: packed weights hold ",
                weights.size(1) * 4, " inputs per row, activations have ", cols);

    const int64_t out_cols = weights.size(0);
    TORCH_CHECK(weight_scale.numel() == 1 || weight_scale.numel() == out_cols,
                "weight_scale must hold 1 or out_features values");
    std::vector<int64_t> out_shape = activations.sizes().vec();
    out_shape.back() = out_cols;

    if (activations.numel() == 0) {
        return torch::zeros(out_shape, activations.scalar_type());
    }

    PhaseTimer timer;
    const int64_t rows = activations.numel() / cols;
    const at::Tensor scale = weight_scale.to(torch::kFloat).contiguous();

    // torch::empty buffers are already 64-byte aligned
    at::Tensor quantized = torch::empty({rows, cols}, torch::kInt8);
    at::Tensor inv_scale = torch::empty({rows}, torch::kFloat); // one scale per token
    at::Tensor product = torch::empty({rows, out_cols}, torch::kInt32);
    at::Tensor out = torch::empty(out_shape, activations.scalar_type());

    const int64_t scale_stride = scale.numel() == 1 ? 0 : 1;
    timer.mark(kSetup);
    if (activations.scalar_type() == torch::kBFloat16) {
        quant::quantize_activations(activations.data_ptr<c10::BFloat16>(),
                                    quantized.data_ptr<int8_t>(), inv_scale.data_ptr<float>(),
                                    rows, cols);
    } else {
        quant::quantize_activations(activations.data_ptr<float>(), quantized.data_ptr<int8_t>(),
                                    inv_scale.data_ptr<float>(), rows, cols);
    }
    timer.mark(kQuantize);
    projection(quantized.data_ptr<int8_t>(), weights.data_ptr<uint8_t>(),
               product.data_ptr<int32_t>(), rows, cols, out_cols);
    timer.mark(kProjection);
    if (activations.scalar_type() == torch::kBFloat16) {
        rescale(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(), scale.data_ptr<float>(),
                scale_stride, out.data_ptr<c10::BFloat16>(), rows, out_cols);
    } else {
        rescale(product.data_ptr<int32_t>(), inv_scale.data_ptr<float>(), scale.data_ptr<float>(),
                scale_stride, out.data_ptr<float>(), rows, out_cols);
    }
    timer.mark(kRescale);
    return out;
}

// Unscaled ternary_linear, kept for bench/kernel.py
torch::Tensor kernel(const torch::Tensor& activations, const torch::Tensor& weights) {
    return ternary_linear(activations, weights, torch::ones({1}));
}

TORCH_LIBRARY(bitnet_cpp, m) {
    m.def("kernel(Tensor activations, Tensor weights) -> Tensor");
    m.def("ternary_linear(Tensor activations, Tensor weights, Tensor weight_scale) -> Tensor");
    m.def("set_profiling(bool enabled) -> ()", &set_profiling);
    m.def("profile_stats() -> Tensor", &profile_stats);
}
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) {
    m.impl("kernel", &kernel);
    m.impl("ternary_linear", &ternary_linear);
}
