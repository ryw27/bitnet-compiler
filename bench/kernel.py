"""Kernel microbench: flagship vs baselines + full kernel ablation.

Ablation covers every registered packed/unpacked kernel. Scalar parallel_only
is capped: a probe call over SLOW_CALL_S skips that (kernel, M) config, and the
whole ablation aborts if it burns ABLATION_BUDGET_S.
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

# All kernels we ship (ternary-only ablation; no bf16 baselines here).
ABLATION_KERNELS = (
    "avx_kernel",
    "avx_unpacked_kernel",
    "parallel_kernel",
    "parallel_unpacked_kernel",
    "parallel_only_kernel",
    "parallel_only_unpacked_kernel",
    "combined_kernel",
)
ABLATION_ROWS = (1, 128)
ABLATION_ITERS = {1: 40, 128: 15}
# Scalar parallel_only at M=128 can be multi-second/call — bail early.
SLOW_CALL_S = 2.0
ABLATION_BUDGET_S = 10 * 60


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
        return arg, arg.numel()
    arg = pack(w)
    return arg, arg.numel()


def validate_smoke():
    x, w, s = make_inputs(2560, 640, 1)
    packed = pack(w)
    torch.testing.assert_close(
        torch.ops.bitnet_cpp.avx_kernel(x, packed, s),
        torch.ops.bitnet_cpp.combined_kernel(x, packed, s),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.ops.bitnet_cpp.parallel_kernel(x, packed, s),
        torch.ops.bitnet_cpp.combined_kernel(x, packed, s),
        rtol=0,
        atol=0,
    )
    print(
        f"Smoke OK | flagship={KERNEL} | "
        f"avx==combined==parallel (packed k/v M=1)"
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


def bench_ablation():
    """Every kernel × every shape × M=1,128 — with slow-call / budget guards."""
    results = []
    t0 = time.perf_counter()
    print(
        f"\n== Table: ablation (all kernels) ==\n"
        f"{'kernel':<32}{'layer':<14}{'M':>4}{'p50':>8}{'p95':>8}{'GB/s':>7}  note"
    )
    skipped = []
    for kname in ABLATION_KERNELS:
        for rows in ABLATION_ROWS:
            if time.perf_counter() - t0 > ABLATION_BUDGET_S:
                skipped.append(f"budget>{ABLATION_BUDGET_S:.0f}s remaining={kname}/M>={rows}")
                print(f"ABORT ablation: exceeded {ABLATION_BUDGET_S:.0f}s wall budget")
                return results, skipped

            n_iter = ABLATION_ITERS[rows]
            for layer, (n_in, n_out) in LAYER_SHAPES.items():
                if time.perf_counter() - t0 > ABLATION_BUDGET_S:
                    skipped.append(f"budget at {kname} {layer} M={rows}")
                    print(f"ABORT ablation: exceeded {ABLATION_BUDGET_S:.0f}s wall budget")
                    return results, skipped

                x, w, scale = make_inputs(n_in, n_out, rows)
                w_arg, w_bytes = weight_for(kname, w)
                fn = lambda x=x, w_arg=w_arg, scale=scale, kname=kname: call_kernel(
                    kname, x, w_arg, scale
                )

                # Probe: skip configs where a single call is already unreasonable.
                tp = time.perf_counter()
                fn()
                probe = time.perf_counter() - tp
                if probe > SLOW_CALL_S:
                    note = f"SKIP probe={probe:.2f}s>{SLOW_CALL_S}s"
                    print(
                        f"{kname:<32}{layer:<14}{rows:>4}{'—':>8}{'—':>8}{'—':>7}  {note}"
                    )
                    skipped.append(f"{kname} {layer} M={rows} {note}")
                    results.append(
                        {
                            "table": "ablation",
                            "layer": layer,
                            "rows": rows,
                            "op": "ternary",
                            "kernel": kname,
                            "in_features": n_in,
                            "out_features": n_out,
                            "weight_bytes": w_bytes,
                            "bf16_weight_bytes": w.numel() * 2,
                            "threads": torch.get_num_threads(),
                            "iterations": 0,
                            "p50_ms": float("nan"),
                            "p95_ms": float("nan"),
                            "tokens_per_s": float("nan"),
                            "gops": float("nan"),
                            "weight_gbps": float("nan"),
                            "skipped": note,
                        }
                    )
                    # If M=1 is already too slow, don't bother M=128 for this kernel.
                    if rows == 1:
                        for layer2, (n_in2, n_out2) in LAYER_SHAPES.items():
                            if layer2 == layer:
                                continue
                            skipped.append(f"{kname} {layer2} M=1 skipped-after-slow-sibling")
                        # break inner layer loop and also skip M=128 for this kernel
                        # by marking and using a flag
                        break
                    continue

                # Fewer iters if probe is sluggish but under the hard cap.
                iters = n_iter
                warmup = 3
                if probe > 0.25:
                    iters = max(5, n_iter // 4)
                    warmup = 1

                stats = summarize(time_op(fn, iters, warmup=warmup), rows, n_in, n_out, w_bytes)
                print(
                    f"{kname:<32}{layer:<14}{rows:>4}{stats['p50_ms']:>8.3f}"
                    f"{stats['p95_ms']:>8.3f}{stats['weight_gbps']:>7.2f}"
                )
                results.append(
                    {
                        "table": "ablation",
                        "layer": layer,
                        "rows": rows,
                        "op": "ternary",
                        "kernel": kname,
                        "in_features": n_in,
                        "out_features": n_out,
                        "weight_bytes": w_bytes,
                        "bf16_weight_bytes": w.numel() * 2,
                        "threads": torch.get_num_threads(),
                        "iterations": iters,
                        "skipped": "",
                        **stats,
                    }
                )
            else:
                continue
            # broke from layer loop due to slow M=1 — skip remaining rows for kernel
            break

    return results, skipped


def save(results, prefix="kernel"):
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    keys = []
    for row in results:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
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
=== Kernel microbench ===
threads={torch.get_num_threads()}  flagship={KERNEL}
Flagship: vs bf16 / ActQuant | Ablation: all kernels (slow-call>{SLOW_CALL_S}s skipped,
budget={ABLATION_BUDGET_S:.0f}s)
""".strip()
    )
    load_kernel()
    validate_smoke()
    rows = bench_flagship()
    abl, skipped = bench_ablation()
    rows.extend(abl)
    save(rows)
    if skipped:
        print(f"\nSkipped {len(skipped)} configs:")
        for s in skipped:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
