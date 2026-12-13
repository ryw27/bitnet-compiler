#pragma once

#include <torch/extension.h>

torch::Tensor pack_weights(const torch::Tensor& weight);
