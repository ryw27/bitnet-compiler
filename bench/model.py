"""Paper end-to-end: Eager vs Ternary vs Inductor (KV-cache decode).

Order is intentional: eager → ternary → inductor last, with CSV flushed after
each system so a late Inductor overrun still leaves presentable numbers.
Inductor is skipped if wall time already exceeds BUDGET_SKIP_INDUCTOR_S.
"""

from datetime import datetime
from pathlib import Path

import csv
import statistics
import time
import traceback

import torch
from transformers import AutoModelForCausalLM

from bitnet_compiler import MODEL_DIR
from bitnet_compiler.compiler import KERNEL, VOCAB_SIZE, install_kernels

# 2h paper target: primary prefill only; short decode; Inductor optional by budget.
PREFILL_LENS = (128,)
PREFILL_ITERS = {128: 3}
DECODE_CONTEXT = 128
DECODE_NEW_TOKENS = 8
DECODE_ITERS = 2
# Soft gate: if we already burned this much before Inductor, skip it.
BUDGET_SKIP_INDUCTOR_S = 75 * 60


def load_kernel():
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError("bitnet_ops*.so not found under build/")
    if len(libraries) > 1:
        raise ImportError(f"Multiple bitnet_ops libraries: {libraries}")
    torch.ops.load_library(str(libraries[0]))


def make_ids(seq_len):
    return torch.randint(0, VOCAB_SIZE, (1, seq_len), dtype=torch.long)


def pct(times, p):
    if len(times) < 2:
        return times[0]
    return statistics.quantiles(times, n=100)[p - 1]


def time_prefill(model, seq_len, iters):
    for _ in range(2):
        model(make_ids(seq_len), use_cache=False)
    times = []
    for _ in range(iters):
        ids = make_ids(seq_len)
        t0 = time.perf_counter()
        model(ids, use_cache=False)
        times.append(time.perf_counter() - t0)
    p50 = statistics.median(times)
    return {
        "phase": "prefill",
        "context": seq_len,
        "new_tokens": seq_len,
        "p50_ms": p50 * 1000,
        "p95_ms": pct(times, 95) * 1000,
        "ttft_ms": p50 * 1000,
        "ms_per_token": p50 * 1000 / seq_len,
        "tokens_per_s": seq_len / p50,
    }


def time_decode(model, context_len, new_tokens, iters):
    out = model(make_ids(context_len), use_cache=True)
    past = out.past_key_values
    for _ in range(min(4, new_tokens)):
        out = model(make_ids(1), past_key_values=past, use_cache=True)
        past = out.past_key_values

    step_medians = []
    for _ in range(iters):
        out = model(make_ids(context_len), use_cache=True)
        past = out.past_key_values
        steps = []
        for _ in range(new_tokens):
            t0 = time.perf_counter()
            out = model(make_ids(1), past_key_values=past, use_cache=True)
            steps.append(time.perf_counter() - t0)
            past = out.past_key_values
        step_medians.append(statistics.median(steps))

    step_p50 = statistics.median(step_medians)
    return {
        "phase": "decode",
        "context": context_len,
        "new_tokens": new_tokens,
        "p50_ms": step_p50 * 1000,
        "p95_ms": pct(step_medians, 95) * 1000,
        "ms_per_token": step_p50 * 1000,
        "tokens_per_s": 1.0 / step_p50,
    }


def run_suite(label, model, *, compile_s=None):
    rows = []
    print(f"\n== E2E {label} ==")
    print(f"{'phase':<8}{'ctx':>6}{'p50 ms':>10}{'ms/tok':>10}{'tok/s':>10}")
    for seq in PREFILL_LENS:
        iters = PREFILL_ITERS[seq]
        s = time_prefill(model, seq, iters)
        print(
            f"{'prefill':<8}{seq:>6}{s['p50_ms']:>10.1f}{s['ms_per_token']:>10.3f}{s['tokens_per_s']:>10.2f}"
        )
        rows.append(
            {
                "table": "e2e",
                "system": label,
                "kernel": KERNEL if label == "ternary" else label,
                "threads": torch.get_num_threads(),
                "iterations": iters,
                "inductor_compile_s": compile_s,
                **s,
            }
        )

    s = time_decode(model, DECODE_CONTEXT, DECODE_NEW_TOKENS, DECODE_ITERS)
    print(
        f"{'decode':<8}{DECODE_CONTEXT:>6}{s['p50_ms']:>10.3f}{s['ms_per_token']:>10.3f}{s['tokens_per_s']:>10.2f}"
    )
    rows.append(
        {
            "table": "e2e",
            "system": label,
            "kernel": KERNEL if label == "ternary" else label,
            "threads": torch.get_num_threads(),
            "iterations": DECODE_ITERS,
            "inductor_compile_s": compile_s,
            **s,
        }
    )
    return rows


def compile_inductor(model):
    """Cold-compile with Inductor; return (compiled_module, compile_seconds)."""
    print("torch.compile backend=inductor (cold)...")
    t0 = time.perf_counter()
    compiled = torch.compile(model, backend="inductor", fullgraph=False)
    out = compiled(make_ids(PREFILL_LENS[0]), use_cache=False)
    del out
    out = compiled(make_ids(DECODE_CONTEXT), use_cache=True)
    out = compiled(make_ids(1), past_key_values=out.past_key_values, use_cache=True)
    del out
    compile_s = time.perf_counter() - t0
    print(f"Inductor cold compile + warmup: {compile_s:.1f}s")
    return compiled, compile_s


def save(results, prefix="model"):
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
    t_job = time.perf_counter()
    print(
        f"""
=== End-to-end (paper): Eager | Ternary ({KERNEL}) | Inductor ===
Prefill S={','.join(map(str, PREFILL_LENS))} | Decode ctx={DECODE_CONTEXT} +{DECODE_NEW_TOKENS}
Threads={torch.get_num_threads()} | skip Inductor after {BUDGET_SKIP_INDUCTOR_S / 60:.0f}m wall
""".strip()
    )
    load_kernel()
    print("Loading CausalLM...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, device_map="cpu").eval()

    results = []

    results.extend(run_suite("eager", model))
    save(results)

    n = install_kernels(model)
    print(f"Installed {n} KernelBitLinear modules -> {KERNEL}")
    results.extend(run_suite("ternary", model))
    save(results)

    elapsed = time.perf_counter() - t_job
    if elapsed > BUDGET_SKIP_INDUCTOR_S:
        print(
            f"WARNING: skipping Inductor ({elapsed / 60:.1f}m already used; "
            f"budget gate={BUDGET_SKIP_INDUCTOR_S / 60:.0f}m)"
        )
        results.append(
            {
                "table": "e2e",
                "system": "inductor",
                "kernel": "inductor",
                "phase": "skipped_budget",
                "context": 0,
                "new_tokens": 0,
                "p50_ms": float("nan"),
                "p95_ms": float("nan"),
                "ttft_ms": float("nan"),
                "ms_per_token": float("nan"),
                "tokens_per_s": float("nan"),
                "threads": torch.get_num_threads(),
                "iterations": 0,
                "inductor_compile_s": float("nan"),
                "error": f"skipped after {elapsed:.0f}s",
            }
        )
        save(results)
        return

    try:
        # Fresh eager load — `model` already has KernelBitLinear installed.
        print("Loading clean CausalLM for Inductor...")
        ind_src = AutoModelForCausalLM.from_pretrained(MODEL_DIR, device_map="cpu").eval()
        ind_model, compile_s = compile_inductor(ind_src)
        results.extend(run_suite("inductor", ind_model, compile_s=compile_s))
        del ind_model, ind_src
    except Exception as exc:
        print(f"WARNING: Inductor path failed: {exc!r}")
        traceback.print_exc()
        results.append(
            {
                "table": "e2e",
                "system": "inductor",
                "kernel": "inductor",
                "phase": "error",
                "context": 0,
                "new_tokens": 0,
                "p50_ms": float("nan"),
                "p95_ms": float("nan"),
                "ttft_ms": float("nan"),
                "ms_per_token": float("nan"),
                "tokens_per_s": float("nan"),
                "threads": torch.get_num_threads(),
                "iterations": 0,
                "inductor_compile_s": float("nan"),
                "error": repr(exc),
            }
        )

    save(results)


if __name__ == "__main__":
    main()
