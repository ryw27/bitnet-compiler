from pathlib import Path
from transformers.integrations.bitnet import ActQuant

import torch.nn.functional as F
import statistics
import time
import torch


def load_kernel():
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError("The bitnet is an op and it is not found")
    if len(libraries) > 1:
        raise ImportError("Multiple Bitnet ops")
    torch.ops.load_library(str(libraries[0]))


def make_inputs(num_inputs, num_outputs):
    activations = torch.randn(1, num_inputs)
    weights = torch.randint(-1, 2, (num_outputs, num_inputs)).float()
    return activations, weights

def validate_correctness():
    activations, weights = make_inputs(2560, 2560)
    kernel_out = torch.ops.bitnet_cpp.ternary_linear(activations, weights)
    stock_out = stock(activations, weights)
    torch.testing.assert_close(kernel_out, stock_out, rtol=1e-4, atol=1e-3)

    zeros = torch.zeros_like(activations)
    torch.testing.assert_close(
        torch.ops.bitnet_cpp.ternary_linear(zeros, weights),
        torch.zeros(1, weights.size(0)),
        msg=lambda m: f"all-zero input: {m}",
    )

    try:
        torch.ops.bitnet_cpp.ternary_linear(activations, weights * 2)
    except RuntimeError:
        pass
    else:
        raise AssertionError("ternary_linear accepted non-ternary weights")

    print("Correctness: all checks passed")


def time_op(op, activations, weights, num_calls):
    times = []
    for _ in range(5):
        op(activations, weights)

    for _ in range(num_calls):
        begin = time.perf_counter()
        op(activations, weights)
        end = time.perf_counter()
        times.append(end - begin)

    return times


def stock(activations, weights):
    quantized_8bit = ActQuant.apply(activations)
    return F.linear(quantized_8bit, weights)

def bench_performance():
    num_iterations = 50
    torch.manual_seed(0)
    torch.set_num_threads(4)
    load_kernel()
    activations, weights = make_inputs(2560, 640)
    ternary_linear_timings = time_op(torch.ops.bitnet_cpp.ternary_linear, activations, weights, num_iterations)
    baseline_timings = time_op(
        stock, activations.to(torch.bfloat16), weights.to(torch.bfloat16), num_iterations
    )
    print("Ternary Linear: ", statistics.median(ternary_linear_timings) * 1000, "ms")
    print("Baseline: ", statistics.median(baseline_timings) * 1000, "ms")

@torch.inference_mode()
def main():
    validate_correctness()
    bench_performance()



def save():
    pass

if __name__ == "__main__":
    main()
