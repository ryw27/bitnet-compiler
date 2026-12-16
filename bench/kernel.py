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
TOKEN_COUNTS = (1, 128)  # 1: decoding one token; 128: a prompt, as in bench/model.py

def load_kernel():
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError("The bitnet is an op and it is not found")
    if len(libraries) > 1:
        raise ImportError("Multiple Bitnet ops")
    torch.ops.load_library(str(libraries[0]))


def make_inputs(num_inputs, num_outputs, rows=1):
    activations = torch.randn(rows, num_inputs)
    weights = torch.randint(-1, 2, (num_outputs, num_inputs)).float()
    return activations, weights


def pack(weights):
    """Pack float ternary weights into the kernel's 2-bit uint8 format, as the compiler does."""
    return torch.ops.bitnet_cpp.pack_weights(weights.to(torch.bfloat16).contiguous())


def validate_correctness():
    # 7 tokens: not a multiple of the kernel's 4-token tile
    for rows in (1, 7, 128):
        for name, (num_inputs, num_outputs) in LAYER_SHAPES.items():
            activations, weights = make_inputs(num_inputs, num_outputs, rows)
            kernel_out = torch.ops.bitnet_cpp.kernel(activations, pack(weights))
            stock_out = stock(activations, weights)
            torch.testing.assert_close(
                kernel_out, stock_out, rtol=1e-4, atol=1e-3,
                msg=lambda m: f"{name} ({num_inputs} -> {num_outputs}, {rows} tokens): {m}",
            )

    activations, weights = make_inputs(*LAYER_SHAPES["k/v_proj"])

    zeros = torch.zeros_like(activations)
    torch.testing.assert_close(
        torch.ops.bitnet_cpp.kernel(zeros, pack(weights)),
        torch.zeros(1, weights.size(0)),
        msg=lambda m: f"all-zero input: {m}",
    )

    try:
        pack(weights * 2)
    except RuntimeError:
        pass
    else:
        raise AssertionError("pack_weights accepted non-ternary weights")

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

def summarize(times, activations, weights):
    """Latency percentiles and throughput for one op on one shape.

    Throughput divides one call's work by its median latency:
      tokens/s:    rows processed per second
      GOPS:        rows * in * out operations (one add per weight), the same count for every op
      weight GB/s: bytes of the weights the op is given, read once per call
    """
    rows, num_inputs = activations.shape
    num_outputs = weights.size(0)
    p50 = statistics.median(times)
    cuts = statistics.quantiles(times, n=100)  # 99 cut points: cuts[89] is p90, cuts[98] is p99
    return {
        "p50_ms": p50 * 1000,
        "p90_ms": cuts[89] * 1000,
        "p99_ms": cuts[98] * 1000,
        "min_ms": min(times) * 1000,
        "tokens_per_s": rows / p50,
        "gops": rows * num_inputs * num_outputs / p50 / 1e9,
        "weight_gbps": weights.numel() * weights.element_size() / p50 / 1e9,
    }


def bench_performance():
    num_iterations = 200  # p99 needs enough samples to mean more than "the slowest call"
    results = []
    print(f"{'layer':<14}{'tokens':>7} {'op':<10}{'p50 ms':>10}{'p99 ms':>10}{'GOPS':>9}"
          f"{'weight GB/s':>13}")
    for rows, (name, (num_inputs, num_outputs)) in (
        (r, shape) for r in TOKEN_COUNTS for shape in LAYER_SHAPES.items()
    ):
        activations, weights = make_inputs(num_inputs, num_outputs, rows)
        ops = {
            "ternary": (torch.ops.bitnet_cpp.kernel, activations, pack(weights)),
            "fp32": (stock, activations, weights),
            "bf16": (stock, activations.to(torch.bfloat16), weights.to(torch.bfloat16)),
        }
        for op_name, (op, op_activations, op_weights) in ops.items():
            times = time_op(op, op_activations, op_weights, num_iterations)
            stats = summarize(times, op_activations, op_weights)
            print(f"{name:<14}{rows:>7} {op_name:<10}{stats['p50_ms']:>10.3f}{stats['p99_ms']:>10.3f}"
                  f"{stats['gops']:>9.2f}{stats['weight_gbps']:>13.2f}")
            results.append({
                "layer": name,
                "in_features": num_inputs,
                "out_features": num_outputs,
                "rows": activations.size(0),
                "threads": torch.get_num_threads(),
                "iterations": num_iterations,
                "op": op_name,
                **stats,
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
