#include "packer.h"

#include <ATen/ops/from_blob.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/library.h>

#include <cstdint>
#include <iostream>
#include <torch/torch.h>

void print_tensor_info(const torch::Tensor& t, const std::string& name = "tensor") {
    auto ptr = reinterpret_cast<std::uintptr_t>(t.data_ptr());

    std::cout << "=== " << name << " ===\n"
              << "  defined:        " << (t.defined() ? "true" : "false") << "\n"
              << "  shape (sizes):  " << t.sizes() << "\n"
              << "  strides:        " << t.strides() << "\n"
              << "  dim / numel:    " << t.dim() << "D / " << t.numel() << " elements\n"
              << "  dtype:          " << t.dtype() << " (" << t.element_size() << " bytes/elem)\n"
              << "  total bytes:    " << t.nbytes() << " bytes\n"
              << "  device:         " << t.device() << "\n"
              << "  contiguous:     " << (t.is_contiguous() ? "true" : "false") << "\n"
              << "  storage_offset: " << t.storage_offset() << "\n"
              << "  requires_grad:  " << (t.requires_grad() ? "true" : "false") << "\n"
              << "  data_ptr:       0x" << std::hex << ptr << std::dec
              << " (64B aligned: " << ((ptr % 64 == 0) ? "yes" : "no") << ")\n"
              << "==================\n";
}

uint8_t return_weight_bits(int raw_val) {
    if (raw_val == 0) {
        return 0b00;
    } else if (raw_val == 1) {
        return 0b01;
    } else if (raw_val == -1) {
        return 0b10;
    }
    TORCH_CHECK(false, "pack_weights: expected ternary weight in {-1, 0, +1}, got ", raw_val);
}

torch::Tensor pack_weights(const torch::Tensor& weights) {
    // Placeholder: own a contiguous copy. Real ternary packing lands here later.
    TORCH_CHECK(weights.defined(), "pack_weights: weights is undefined");
    TORCH_CHECK(weights.device().is_cpu(), "pack_weights: weights must be on CPU");
    TORCH_CHECK(weights.dim() == 2, "pack_weights: expected a 2D weight matrix");

    const c10::BFloat16* matrix = weights.data_ptr<c10::BFloat16>();
    const int64_t N = weights.size(0);
    const int64_t K = weights.size(1);

    TORCH_CHECK(K % 256 == 0, "pack_weights: K must be a multiple of 256");
    const int64_t bytes_per_row = K / 4;
    const size_t total_bytes = bytes_per_row * N;

    uint8_t* out_ptr = static_cast<uint8_t*>(std::aligned_alloc(64, total_bytes));

    // Pack in row major
    for (int64_t row = 0; row < N; row++) {
        const c10::BFloat16* row_in = matrix + row * K;
        uint8_t* row_out = out_ptr + row * bytes_per_row;
        for (int64_t col = 0; col < K; col += 4) {
            // Pack 4 weights into one byte
            uint8_t res = 0;
            res |= return_weight_bits(static_cast<float>(row_in[col])) << 0;
            res |= return_weight_bits(static_cast<float>(row_in[col + 1])) << 2;
            res |= return_weight_bits(static_cast<float>(row_in[col + 2])) << 4;
            res |= return_weight_bits(static_cast<float>(row_in[col + 3])) << 6;
            row_out[col / 4] = res;
        }
    }

    const auto deleter = [](void* ptr) { std::free(ptr); };
    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);

    return torch::from_blob(out_ptr, {N, bytes_per_row}, deleter, options);
}

TORCH_LIBRARY_FRAGMENT(bitnet_cpp, m) { m.def("pack_weights(Tensor weight) -> Tensor"); }
TORCH_LIBRARY_IMPL(bitnet_cpp, CPU, m) { m.impl("pack_weights", &pack_weights); }
