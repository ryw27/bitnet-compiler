"""Paper-oriented standalone kernel microbench (<1h suite companion).

Primary table (flagship KERNEL):
  M=1 (decode-bound) and M=128 (prefill-bound) × BitNet projection geometries
  vs bf16 F.linear and ActQuant+F.linear
  report p50/p95 ms, weight GB/s (M=1), tok/s + GOPS (M=128)

Secondary table (other kernels, light):
  avx / parallel — M=1 on q/o + down (parallel is now N-tile AVX too)
"""

from datetime import datetime
from pathlib import Path

import csv
import statistics
import time

import torch
import torch.nn.functional as F
from transformers.integrations.bitnet import ActQuant

from bitnet_compiler.compiler import KERNEL, UNPACKED_KERNELS

LAYER_SHAPES = {
    "q/o_proj": (2560, 2560),
    "k/v_proj": (2560, 640),
    "gate/up_proj": (2560, 6912),
    "down_proj": (6912, 2560),
}

FLAGSHIP_ROWS = (1, 128)
FLAGSHIP_ITERS = {1: 60, 128: 20}

# Minimal research compare (M=1 only) — keep wall under 2h with E2E + Inductor.
RESEARCH_KERNELS = (
    "avx_kernel",
    "parallel_kernel",
)
RESEARCH_ROWS = (1,)
RESEARCH_ITERS = {1: 30}
RESEARCH_SHAPES = ("q/o_proj", "down_proj")


def load_kernel():
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError("bitnet_ops*.so not found under build/")
    if len(libraries) > 1:
        raise ImportError(f"Multiple bitnet_ops libraries: {libraries}")
    torch.ops.load_library(str(libraries[0]))


def make_inputs(n_in, n_out, rows):
    x = torch.randn(rows, n_in, dtype=torch.bfloat16)
    w = torch.randint(-1, 2, (n_out, n_in), dtype=torch.float32)
    return x, w, torch.tensor(1.0)


def pack(weights):
    return torch.ops.bitnet_cpp.pack_weights(weights.to(torch.bfloat16).contiguous())


def to_unpacked(weights):
    return weights.round().to(torch.int8).contiguous()


def call_kernel(name, x, w_arg, scale):
    return getattr(torch.ops.bitnet_cpp, name)(x, w_arg, scale)


def bf16_linear(x, weights, scale):
    return F.linear(x, weights.to(torch.bfloat16)) * scale.to(x.dtype)


def actquant_linear(x, weights, scale):
    return F.linear(ActQuant.apply(x), weights.to(x.dtype)) * scale.to(x.dtype)


def time_op(fn, n, warmup=5):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def pct(times, p):
    return statistics.quantiles(times, n=100)[p - 1]


def summarize(times, rows, n_in, n_out, weight_bytes):
    p50 = statistics.median(times)
    return {
        "p50_ms": p50 * 1000,
        "p95_ms": pct(times, 95) * 1000,
        "tokens_per_s": rows / p50,
        "gops": rows * n_in * n_out / p50 / 1e9,
        "weight_gbps": weight_bytes / p50 / 1e9,
    }


def weight_for(kernel_name, w):
    if kernel_name in UNPACKED_KERNELS:
        arg = to_unpacked(w)
        return arg, arg.numel()  # int8 bytes
    arg = pack(w)
    return arg, arg.numel()  # packed uint8 bytes


def validate_smoke():
    x, w, s = make_inputs(2560, 640, 1)
    packed = pack(w)
    torch.testing.assert_close(
        torch.ops.bitnet_cpp.avx_kernel(x, packed, s),
        torch.ops.bitnet_cpp.combined_kernel(x, packed, s),
        rtol=0,
        atol=0,
    )
    bf16_bytes = w.numel() * 2
    packed_bytes = packed.numel()
    print(
        f"Smoke OK | packed {packed_bytes} B vs bf16 {bf16_bytes} B "
        f"({bf16_bytes / packed_bytes:.1f}x denser) | flagship={KERNEL}"
    )


def bench_flagship():
    results = []
    print(
        f"\n== Table: flagship {KERNEL} ==\n"
        f"{'layer':<14}{'M':>4}{'op':<16}{'p50':>8}{'p95':>8}{'tok/s':>9}{'GOPS':>8}{'GB/s':>7}"
    )
    for rows in FLAGSHIP_ROWS:
        n_iter = FLAGSHIP_ITERS[rows]
        for layer, (n_in, n_out) in LAYER_SHAPES.items():
            x, w, scale = make_inputs(n_in, n_out, rows)
            w_arg, w_bytes = weight_for(KERNEL, w)
            ops = {
                "ternary": (
                    lambda x=x, w_arg=w_arg, scale=scale: call_kernel(KERNEL, x, w_arg, scale),
                    w_bytes,
                    KERNEL,
                ),
                "bf16_linear": (
                    lambda x=x, w=w, scale=scale: bf16_linear(x, w, scale),
                    w.numel() * 2,
                    "bf16_linear",
                ),
                "actquant_linear": (
                    lambda x=x, w=w, scale=scale: actquant_linear(x, w, scale),
                    w.numel() * 2,
                    "actquant_linear",
                ),
            }
            for op_name, (fn, nbytes, klabel) in ops.items():
                stats = summarize(time_op(fn, n_iter), rows, n_in, n_out, nbytes)
                print(
                    f"{layer:<14}{rows:>4}{op_name:<16}{stats['p50_ms']:>8.3f}"
                    f"{stats['p95_ms']:>8.3f}{stats['tokens_per_s']:>9.1f}"
                    f"{stats['gops']:>8.2f}{stats['weight_gbps']:>7.2f}"
                )
                results.append(
                    {
                        "table": "flagship",
                        "layer": layer,
                        "rows": rows,
                        "op": op_name,
                        "kernel": klabel,
                        "in_features": n_in,
                        "out_features": n_out,
                        "weight_bytes": nbytes,
                        "bf16_weight_bytes": w.numel() * 2,
                        "threads": torch.get_num_threads(),
                        "iterations": n_iter,
                        **stats,
                    }
                )
    return results


def bench_research_others():
    results = []
    others = [k for k in RESEARCH_KERNELS if k != KERNEL]
    print(
        f"\n== Table: other kernels (light) ==\n"
        f"{'kernel':<24}{'layer':<12}{'M':>4}{'p50':>8}{'p95':>8}{'GB/s':>7}"
    )
    for kname in others:
        for rows in RESEARCH_ROWS:
            n_iter = RESEARCH_ITERS[rows]
            for layer in RESEARCH_SHAPES:
                n_in, n_out = LAYER_SHAPES[layer]
                x, w, scale = make_inputs(n_in, n_out, rows)
                w_arg, w_bytes = weight_for(kname, w)
                fn = lambda x=x, w_arg=w_arg, scale=scale, kname=kname: call_kernel(
                    kname, x, w_arg, scale
                )
                stats = summarize(time_op(fn, n_iter, warmup=3), rows, n_in, n_out, w_bytes)
                print(
                    f"{kname:<24}{layer:<12}{rows:>4}{stats['p50_ms']:>8.3f}"
                    f"{stats['p95_ms']:>8.3f}{stats['weight_gbps']:>7.2f}"
                )
                results.append(
                    {
                        "table": "research",
                        "layer": layer,
                        "rows": rows,
                        "op": "ternary",
                        "kernel": kname,
                        "in_features": n_in,
                        "out_features": n_out,
                        "weight_bytes": w_bytes,
                        "bf16_weight_bytes": w.numel() * 2,
                        "threads": torch.get_num_threads(),
                        "iterations": n_iter,
                        **stats,
                    }
                )
    return results


def save(results, prefix="kernel"):
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    print(f"Saved {path}")
    return path


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    print(
        f"""
=== Kernel microbench (paper) ===
Host threads={torch.get_num_threads()}  flagship={KERNEL}
Primary: M=1 decode-bound + M=128 prefill-bound vs bf16 / ActQuant baselines
Secondary: other kernels, light (no baselines)
""".strip()
    )
    load_kernel()
    validate_smoke()
    rows = bench_flagship()
    rows.extend(bench_research_others())
    save(rows)


if __name__ == "__main__":
    main()
