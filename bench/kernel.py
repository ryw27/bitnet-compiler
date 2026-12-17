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


def make_inputs(num_inputs, num_outputs, rows=1):
    activations = torch.randn(rows, num_inputs)
    weights = torch.randint(-1, 2, (num_outputs, num_inputs)).float()
    return activations, weights


def pack(weights):
    """Pack float ternary weights into the kernel's 2-bit uint8 format, as the compiler does."""
    return torch.ops.bitnet_cpp.pack_weights(weights.to(torch.bfloat16).contiguous())


# The C++ kernels, all registered in cpp/src/kernels.cpp. Each takes bf16 activations, ternary
# weights (2-bit packed uint8, or unpacked int8 in {-1, 0, +1}) and a one-element weight scale,
# and returns bf16.
KERNELS = {
    "avx": ("avx_kernel", "packed"),
    "combined": ("combined_kernel", "packed"),
    "parallel": ("parallel_kernel", "packed"),
    "avx_unpacked": ("avx_unpacked_kernel", "unpacked"),
    "parallel_unpacked": ("parallel_unpacked_kernel", "unpacked"),
}


def kernel_op(kernel_name, weights):
    """The kernel as op(activations, weights), plus the weights in the format it takes."""
    op_name, weight_format = KERNELS[kernel_name]
    op = getattr(torch.ops.bitnet_cpp, op_name)
    kernel_weights = pack(weights) if weight_format == "packed" else weights.to(torch.int8)
    scale = torch.ones(1)
    return (lambda activations, w: op(activations, w, scale)), kernel_weights


def validate_correctness():
    # The kernels quantize bf16 activations exactly as ActQuant does and return bf16, so compare
    # with the reference rounded to bf16: they may differ by the last bit of the rounding.
    for kernel_name in KERNELS:
        for name, (num_inputs, num_outputs) in LAYER_SHAPES.items():
            for rows in (1, 7):  # 7: not a multiple of any tile size
                activations, weights = make_inputs(num_inputs, num_outputs, rows)
                x = activations.to(torch.bfloat16)
                op, kernel_weights = kernel_op(kernel_name, weights)
                torch.testing.assert_close(
                    op(x, kernel_weights), stock(x.float(), weights).to(torch.bfloat16),
                    rtol=1.6e-2, atol=1e-2,
                    msg=lambda m: f"{kernel_name}: {name} ({num_inputs} -> {num_outputs}), "
                                  f"{rows} tokens: {m}",
                )

        activations, weights = make_inputs(*LAYER_SHAPES["k/v_proj"])
        op, kernel_weights = kernel_op(kernel_name, weights)
        torch.testing.assert_close(
            op(torch.zeros_like(activations).to(torch.bfloat16), kernel_weights),
            torch.zeros(1, weights.size(0), dtype=torch.bfloat16),
            msg=lambda m: f"{kernel_name}: all-zero input: {m}",
        )

    activations, weights = make_inputs(*LAYER_SHAPES["k/v_proj"])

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
    print(f"{'layer':<14}{'op':<19}{'p50 ms':>10}{'p99 ms':>10}{'GOPS':>9}{'weight GB/s':>13}")
    for name, (num_inputs, num_outputs) in LAYER_SHAPES.items():
        activations, weights = make_inputs(num_inputs, num_outputs)
        x = activations.to(torch.bfloat16)
        ops = {}
        for kernel_name in KERNELS:
            op, kernel_weights = kernel_op(kernel_name, weights)
            ops[kernel_name] = (op, x, kernel_weights)
        ops["fp32"] = (stock, activations, weights)
        ops["bf16"] = (stock, x, weights.to(torch.bfloat16))
        for op_name, (op, op_activations, op_weights) in ops.items():
            times = time_op(op, op_activations, op_weights, num_iterations)
            stats = summarize(times, op_activations, op_weights)
            print(f"{name:<14}{op_name:<19}{stats['p50_ms']:>10.3f}{stats['p99_ms']:>10.3f}"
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

PHASES = ("setup", "quantize", "projection", "rescale")


def bench_phases():
    """Where ternary_linear's time goes, per layer, at 1 token and 128 (bench/model.py's SEQ_LEN).

    Phases are timed inside the C++ op. setup is weight_scale conversion and buffer allocation;
    "other" is the rest of the wall time per call: argument checks and the Python to C++ call.
    bf16 is the model's dtype.
    """
    num_iterations = 200
    results = []
    print(f"{'layer':<14}{'tokens':>7} {'dtype':<6}{'total ms':>10}"
          + "".join(f"{p:>13}" for p in (*PHASES, "other")))
    for rows in (1, 128):
        for name, (num_inputs, num_outputs) in LAYER_SHAPES.items():
            activations, weights = make_inputs(num_inputs, num_outputs, rows)
            packed = pack(weights)
            scale = torch.rand(num_outputs)
            for dtype in (torch.bfloat16, torch.float32):
                x = activations.to(dtype)
                for _ in range(5):
                    torch.ops.bitnet_cpp.ternary_linear(x, packed, scale)
                torch.ops.bitnet_cpp.profile_stats()  # discard warm-up
                torch.ops.bitnet_cpp.set_profiling(True)
                begin = time.perf_counter()
                for _ in range(num_iterations):
                    torch.ops.bitnet_cpp.ternary_linear(x, packed, scale)
                wall_ms = (time.perf_counter() - begin) * 1000 / num_iterations
                torch.ops.bitnet_cpp.set_profiling(False)

                calls, *phase_ns = torch.ops.bitnet_cpp.profile_stats().tolist()
                phase_ms = {p: ns / calls / 1e6 for p, ns in zip(PHASES, phase_ns, strict=True)}
                phase_ms["other"] = max(0.0, wall_ms - sum(phase_ms.values()))
                dtype_name = str(dtype).removeprefix("torch.")
                print(f"{name:<14}{rows:>7} {dtype_name:<6}{wall_ms:>10.3f}"
                      + "".join(f"{ms:>8.3f} {ms / wall_ms:>4.0%}" for ms in phase_ms.values()))
                results.append({
                    "layer": name,
                    "in_features": num_inputs,
                    "out_features": num_outputs,
                    "rows": rows,
                    "dtype": dtype_name,
                    "threads": torch.get_num_threads(),
                    "iterations": num_iterations,
                    "total_ms": wall_ms,
                    **{f"{p}_ms": ms for p, ms in phase_ms.items()},
                })
    return results


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    load_kernel()
    validate_correctness()
    save(bench_performance())
    if hasattr(torch.ops.bitnet_cpp, "profile_stats"):
        save(bench_phases(), prefix="kernel_phases")
    else:
        print("Skipping the time split: the C++ library has no profiling ops (profile_stats)")


def save(results, prefix="kernel"):
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    path = results_dir / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved results to {path}")
    return path

if __name__ == "__main__":
    main()
