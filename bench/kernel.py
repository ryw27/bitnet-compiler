from datetime import datetime
from pathlib import Path
from transformers.integrations.bitnet import ActQuant

import torch.nn.functional as F
import csv
import statistics
import time
import torch


LAYER_SHAPES = {
    "q/o_proj": (2560, 2560),
    "k/v_proj": (2560, 640),
    "gate/up_proj": (2560, 6912),
    "down_proj": (6912, 2560),
}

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
    for name, (num_inputs, num_outputs) in LAYER_SHAPES.items():
        activations, weights = make_inputs(num_inputs, num_outputs)
        kernel_out = torch.ops.bitnet_cpp.ternary_linear(activations, weights)
        stock_out = stock(activations, weights)
        torch.testing.assert_close(
            kernel_out, stock_out, rtol=1e-4, atol=1e-3,
            msg=lambda m: f"{name} ({num_inputs} -> {num_outputs}): {m}",
        )

    activations, weights = make_inputs(*LAYER_SHAPES["k/v_proj"])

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
    results = []
    print(f"{'layer':<14}{'shape':>14}{'ternary ms':>12}{'fp32 ms':>10}{'bf16 ms':>10}")
    for name, (num_inputs, num_outputs) in LAYER_SHAPES.items():
        activations, weights = make_inputs(num_inputs, num_outputs)
        ternary_linear_timings = time_op(torch.ops.bitnet_cpp.ternary_linear, activations, weights, num_iterations)
        baseline_fp32_timings = time_op(stock, activations, weights, num_iterations)
        baseline_bf16_timings = time_op(
            stock, activations.to(torch.bfloat16), weights.to(torch.bfloat16), num_iterations
        )
        ternary_ms = statistics.median(ternary_linear_timings) * 1000
        fp32_ms = statistics.median(baseline_fp32_timings) * 1000
        bf16_ms = statistics.median(baseline_bf16_timings) * 1000
        shape = f"{num_inputs}->{num_outputs}"
        print(f"{name:<14}{shape:>14}{ternary_ms:>12.3f}{fp32_ms:>10.3f}{bf16_ms:>10.3f}")
        results.append({
            "layer": name,
            "in_features": num_inputs,
            "out_features": num_outputs,
            "rows": activations.size(0),
            "threads": torch.get_num_threads(),
            "iterations": num_iterations,
            "ternary_ms": ternary_ms,
            "fp32_ms": fp32_ms,
            "bf16_ms": bf16_ms,
        })
    return results

@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    load_kernel()
    validate_correctness()
    save(bench_performance())


def save(results):
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    path = results_dir / f"kernel_{datetime.now():%Y%m%d_%H%M%S}.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved results to {path}")
    return path

if __name__ == "__main__":
    main()
