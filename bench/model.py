"""End-to-end benchmark: one 128-token prompt (prefill) through BitNet b1.58 2B-4T, for:

  eager/<kernel>   our compiler pass with each of our kernels in bitnet_cpp
  inductor/stock   the stock model (Transformers' AutoBitLinear) through torch.compile: the
                   PyTorch baseline. bitnet.cpp, the other baseline, is in bench/bitnetcpp.py

Stock eager is not a configuration: each run uses it only as the correctness reference.

  python bench/model.py                    every configuration, each in a fresh process
  python bench/model.py --config NAME      one configuration (see CONFIGS)

Per configuration: time to first token (the prompt's forward pass plus picking the first token
from the last position's logits), tokens/s, latency percentiles, CPU utilization, peak memory,
load/prepare/compile time, and agreement with stock eager's top-1 token at every position.
Hardware counters come from bench/perf.py, in separate runs.
"""

from datetime import datetime
from pathlib import Path
from transformers import AutoModel, AutoTokenizer

from bitnet_compiler import MODEL_DIR
import bitnet_compiler.compiler as compiler
from bitnet_compiler.compiler import graph_transform

import argparse
import csv
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import torch


SEQ_LEN = 128
THREADS = 4
NUM_ITERATIONS = 10  # timed passes, unless TIME_BUDGET_S runs out first
MIN_ITERATIONS = 3
TIME_BUDGET_S = 60  # the scalar kernels take minutes per pass
AGREEMENT_GATE = 0.99  # top-1 agreement with stock eager (notes/benchmark-spec.md section 7)

# Our kernels, by the name of their op in bitnet_cpp
KERNELS = ("avx", "combined", "parallel", "avx_unpacked", "parallel_unpacked")
CONFIGS = ["inductor/stock", *(f"eager/{kernel}" for kernel in KERNELS)]

def load_kernel():
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError("The bitnet is an op and it is not found")
    if len(libraries) > 1:
        raise ImportError("Multiple Bitnet ops")
    torch.ops.load_library(str(libraries[0]))


# The prompt: real text, so the top-1 agreement check means something. On random token ids the
# model's top two predictions are often nearly tied and rounding alone flips them (inductor on the
# stock model agreed with eager on only 93% of positions). Timing doesn't depend on the tokens.
PROMPT = (
    "The history of computing is a story of abstraction. Early machines were programmed by "
    "rewiring panels and flipping switches, and every program was tied to the hardware it ran on. "
    "Assembly languages gave names to instructions, and compilers later translated whole "
    "languages into machine code, letting programmers think about problems instead of registers. "
    "Each layer hid the details beneath it, but performance never stopped mattering: compiler "
    "writers learned to schedule instructions, allocate registers, and transform loops so that "
    "high-level code could run nearly as fast as code written by hand. Today the same ideas are "
    "being applied to neural networks. A model is described as a graph of tensor operations, and "
    "a compiler rewrites that graph, fusing operations, choosing memory layouts, and replacing "
    "general routines with kernels specialized for the data types and hardware at hand. Low-bit "
    "models push this further, because their weights can be stored in a few bits and multiplied "
    "with additions alone."
)


def make_inputs():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids[:, :SEQ_LEN]
    assert input_ids.size(1) == SEQ_LEN, f"PROMPT is only {input_ids.size(1)} tokens"
    return input_ids


def compile_model(model):
    """Run the compiler pass and bind the lifted parameters, so the result takes only input_ids."""
    gm = graph_transform(model)
    state = {f"p_{name.replace('.', '_')}": p for name, p in model.named_parameters()}
    state |= {f"b_{name.replace('.', '_')}": b for name, b in model.named_buffers()}
    placeholders = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
    lifted = [state[name] for name in placeholders[:-2]]

    def compiled(input_ids):
        return gm(*lifted, input_ids, False)[0]

    return compiled


def stock(model):
    def run(input_ids):
        return model(input_ids, use_cache=False).last_hidden_state

    return run


def first_token(op, embed_weight):
    """The prompt's forward pass, then the first generated token: the last position's logits
    (the model ties lm_head to the embedding matrix) and greedy argmax."""

    def run(input_ids):
        hidden = op(input_ids)
        return (hidden[:, -1] @ embed_weight.T).argmax(-1)

    return run


def compare(hidden, reference, embed_weight):
    """Agreement with stock eager: top-1 token at every position, and the hidden states."""
    logits = hidden.float()[0] @ embed_weight.float().T
    reference_logits = reference.float()[0] @ embed_weight.float().T
    agreement = (logits.argmax(-1) == reference_logits.argmax(-1)).float().mean().item()
    return {
        "top1_agreement": agreement,
        "cosine": torch.nn.functional.cosine_similarity(
            hidden.double().flatten(), reference.double().flatten(), dim=0).item(),
        "max_abs_diff": (hidden.float() - reference.float()).abs().max().item(),
        "passed": agreement >= AGREEMENT_GATE,
    }


def perf_control(command):
    """Turn bench/perf.py's counters on or off, when it runs this process under perf stat."""
    ctl = os.environ.get("BENCH_PERF_CTL")
    if not ctl:
        return
    with open(ctl, "w") as f:
        f.write(command + "\n")
    with open(os.environ["BENCH_PERF_ACK"]) as f:
        f.read(4)


def time_op(op, input_ids, num_calls, budget_s=TIME_BUDGET_S, min_calls=MIN_ITERATIONS):
    """Per-call wall times and the CPU time all threads used over them. Stops early once budget_s
    has passed and min_calls are done. The caller warms op up first."""
    times = []
    perf_control("enable")
    cpu_begin = time.process_time()
    start = time.perf_counter()
    for _ in range(num_calls):
        begin = time.perf_counter()
        op(input_ids)
        end = time.perf_counter()
        times.append(end - begin)
        if len(times) >= min_calls and end - start > budget_s:
            break
    cpu_s = time.process_time() - cpu_begin
    perf_control("disable")
    return times, cpu_s


def summarize(times, input_ids):
    """Latency percentiles and throughput for one full forward pass over SEQ_LEN tokens."""
    p50 = statistics.median(times)
    cuts = statistics.quantiles(times, n=100)
    return {
        "p50_ms": p50 * 1000,
        "p90_ms": cuts[89] * 1000,
        "p99_ms": cuts[98] * 1000,
        "min_ms": min(times) * 1000,
        "max_ms": max(times) * 1000,
        "tokens_per_s": input_ids.numel() / p50,
    }


def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, else KiB


def run_config(config, num_iterations=NUM_ITERATIONS, budget_s=TIME_BUDGET_S):
    """Benchmark one configuration in this process; returns its result row."""
    backend, linear = config.split("/")
    torch.manual_seed(0)
    torch.set_num_threads(THREADS)

    begin = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_DIR, device_map="cpu").eval()
    load_s = time.perf_counter() - begin
    embed_weight = model.get_input_embeddings().weight
    input_ids = make_inputs()
    reference = stock(model)(input_ids)

    begin = time.perf_counter()
    if linear == "stock":
        op = stock(model)
    else:
        load_kernel()
        compiler.KERNEL = f"{linear}_kernel"  # read by the pass and by bitlinear at each call
        op = compile_model(model)
    prepare_s = time.perf_counter() - begin  # export and weight packing
    if backend == "inductor":
        op = torch.compile(op)

    begin = time.perf_counter()
    hidden = op(input_ids)  # also compiles, for inductor
    first_call_s = time.perf_counter() - begin
    correctness = compare(hidden, reference, embed_weight)

    timed = first_token(op, embed_weight)
    timed(input_ids)  # warm-up
    times, cpu_s = time_op(timed, input_ids, num_iterations, budget_s)
    stats = summarize(times, input_ids)
    return {
        "config": config,
        "backend": backend,
        "linear": linear,
        "seq_len": SEQ_LEN,
        "threads": torch.get_num_threads(),
        "iterations": len(times),
        "ttft_ms": stats["p50_ms"],
        **stats,
        "timed_s": sum(times),
        "cpu_utilization": cpu_s / sum(times),  # average busy cores over the timed passes
        "peak_rss_mb": peak_rss_mb(),
        "load_s": load_s,
        "prepare_s": prepare_s,
        "first_call_s": first_call_s,
        **correctness,
    }


def run_in_subprocess(config, extra_args=(), wrapper=(), env=None):
    """Run one configuration in a fresh process (optionally under wrapper, e.g. perf stat), so
    configurations don't share memory, caches of compiled code, or the global kernel choice."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        command = [*wrapper, sys.executable, __file__, "--config", config, "--out", str(out),
                   *extra_args]
        completed = subprocess.run(command, env=env)
        if completed.returncode != 0 or not out.exists():
            print(f"{config}: failed (exit {completed.returncode})")
            return None
        return json.loads(out.read_text())


def bench_performance(configs=CONFIGS):
    results = []
    header = (f"{'config':<28}{'TTFT ms':>10}{'p99 ms':>10}{'tokens/s':>10}{'CPU util':>10}"
              f"{'peak GB':>9}{'top-1':>8}")
    for config in configs:
        row = run_in_subprocess(config)
        if row is None:
            continue
        results.append(row)
        print(header)  # again: each child's log comes in between
        print(f"{config:<28}{row['ttft_ms']:>10.1f}{row['p99_ms']:>10.1f}"
              f"{row['tokens_per_s']:>10.1f}{row['cpu_utilization']:>10.2f}"
              f"{row['peak_rss_mb'] / 1024:>9.1f}{row['top1_agreement']:>8.1%}"
              f"{'' if row['passed'] else '  FAILS GATE'}", flush=True)
    return results

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", choices=CONFIGS, help="run one configuration in this process")
    parser.add_argument("--out", help="with --config: write its result here as JSON")
    parser.add_argument("--iterations", type=int, default=NUM_ITERATIONS)
    parser.add_argument("--budget", type=float, default=TIME_BUDGET_S)
    parser.add_argument("--only", nargs="+", metavar="CONFIG", help="run only these configs")
    args = parser.parse_args()

    if args.config:
        row = run_config(args.config, args.iterations, args.budget)
        if args.out:
            Path(args.out).write_text(json.dumps(row))
        else:
            print(json.dumps(row, indent=2))
        return

    results = bench_performance(args.only or CONFIGS)
    if results:
        save(results)


def save(results, prefix="model"):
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
