"""Generation benchmark: prefill and decode with a static KV cache, so time to first token and
decode speed are measured the way real generation runs (notes/testing-spec.md section 4).

  python bench/generate.py                     the default configurations, each in a fresh process
  python bench/generate.py --only eager/avx    some of CONFIGS
  python bench/generate.py --config NAME       one, in this process, prints JSON

Configurations:
  inductor/stock   the stock model through torch.compile: the PyTorch baseline
  eager/<kernel>   the stock model with each of its 210 projections (AutoBitLinear) pointed at one
                   of our kernels through the bitnet::bitlinear op, packed once at load time
bitnet.cpp, the other baseline, is in bench/bitnetcpp.py.

This is plan A from notes/benchmark-spec.md: our kernels run inside Transformers' own model so
that Transformers manages the cache. It tests our kernels, not the compiler pass, which exports a
fixed-length graph without a cache (bench/model.py).

Every configuration uses the same cache: Transformers' StaticCache, sized for prompt + generated
tokens. Its shapes never change, so Inductor compiles once per shape (prefill, decode) during the
warm-up generation, and recompiling inside the timed region is an error.

Per context length (prompt of 128 and of 1024 tokens, 128 generated tokens, greedy, end-of-text
ignored): time to first token, prefill tokens/s, decode ms per token (p50/p95/max), decode
tokens/s, total time, CPU utilization while decoding, peak memory, projection weight bytes,
load/prepare/warm-up time. Correctness at the 128-token context: the configuration is fed stock
eager's generated tokens and must predict the same next token (top-1 agreement).
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

import bitnet_compiler.compiler as compiler  # registers the bitnet::bitlinear op
from bitnet_compiler import MODEL_DIR

import model as model_bench  # PROMPT, load_kernel, peak_rss_mb, KERNELS, THREADS

CONTEXTS = (128, 1024)  # prompt tokens
GEN_TOKENS = 128
MIN_RUNS = 3  # timed generations per context
MAX_RUNS = 10
TIME_BUDGET_S = 60  # stop adding runs past this, once MIN_RUNS are done
AGREEMENT_CONTEXT = 128
AGREEMENT_MARGIN = 0.02  # pass: within 2 points of inductor/stock's agreement (testing-spec 2)

CONFIGS = ["inductor/stock", *(f"eager/{kernel}" for kernel in model_bench.KERNELS)]
# The scalar kernels take seconds per decoded token and minutes per long prefill: run them only
# when asked for (--only)
DEFAULT_CONFIGS = [c for c in CONFIGS if c not in ("eager/parallel", "eager/parallel_unpacked")]


def make_prompt(tokens):
    """A real-text prompt of exactly `tokens` tokens: bench/model.py's passage, repeated as needed
    (repeated text is easy to predict, but timing doesn't depend on it)."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    passage = tokenizer(model_bench.PROMPT, return_tensors="pt").input_ids
    body = passage[:, 1:]  # without the beginning-of-text token, to repeat
    repeats = -(-tokens // body.size(1)) + 1
    return torch.cat([passage[:, :1], body.repeat(1, repeats)], dim=1)[:, :tokens]


def swap_in_kernel(model, kernel):
    """Point every ternary projection at our kernel, with its weights prepared once now, and free
    the bf16 weights. Returns the prepared weights' total bytes."""
    compiler.KERNEL = f"{kernel}_kernel"  # read by prepare_weight and by bitlinear at each call
    total = 0
    for name, module in model.named_modules():
        if type(module).__name__ != "AutoBitLinear" or name.split(".")[-1] not in compiler.OP_TARGETS:
            continue
        assert module.rms_norm is None and module.bias is None and not module.online_quant
        kernel_weight = compiler.prepare_weight(module.weight.data.contiguous())
        module.register_buffer("kernel_weight", kernel_weight)
        module.weight = torch.nn.Parameter(torch.empty(0, dtype=module.weight.dtype),
                                           requires_grad=False)
        module.forward = (lambda m: lambda x: torch.ops.bitnet.bitlinear(
            x, m.kernel_weight, m.weight_scale))(module)
        total += kernel_weight.nbytes
    return total


def projection_bytes(model):
    return sum(m.weight.nbytes for name, m in model.named_modules()
               if type(m).__name__ == "AutoBitLinear" and name.split(".")[-1] in compiler.OP_TARGETS)


def generate(forward, input_ids, cache, gen_tokens=None, forced=None):
    """Greedy generation with a static cache. Returns the predicted tokens [1, gen_tokens], the
    time to first token (prefill + argmax), and each decode step's time. With `forced`, step i is
    fed forced[:, i] instead of the token just predicted (teacher forcing)."""
    gen_tokens = gen_tokens or GEN_TOKENS
    cache.reset()
    prompt = input_ids.size(1)
    begin = time.perf_counter()
    logits = forward(input_ids, past_key_values=cache, cache_position=torch.arange(prompt),
                     use_cache=True, logits_to_keep=1).logits
    token = logits[:, -1].argmax(-1)
    ttft = time.perf_counter() - begin
    predictions, steps = [token], []
    for i in range(gen_tokens - 1):
        feed = forced[:, i : i + 1] if forced is not None else token[:, None]
        begin = time.perf_counter()
        logits = forward(feed, past_key_values=cache, cache_position=torch.tensor([prompt + i]),
                         use_cache=True, logits_to_keep=1).logits
        token = logits[:, -1].argmax(-1)
        steps.append(time.perf_counter() - begin)
        predictions.append(token)
    return torch.stack(predictions, dim=1), ttft, steps


def percentile(values, pct):
    return statistics.quantiles(values, n=100)[pct - 1] if len(values) > 1 else values[0]


def run_config(config):
    backend, linear = config.split("/")
    torch.manual_seed(0)
    torch.set_num_threads(model_bench.THREADS)

    begin = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, device_map="cpu").eval()
    load_s = time.perf_counter() - begin

    # Stock eager's tokens: the correctness reference, before anything changes the model
    prompts = {tokens: make_prompt(tokens) for tokens in CONTEXTS}
    caches = {tokens: StaticCache(config=model.config, max_cache_len=tokens + GEN_TOKENS)
              for tokens in CONTEXTS}
    reference, _, _ = generate(model, prompts[AGREEMENT_CONTEXT], caches[AGREEMENT_CONTEXT])

    begin = time.perf_counter()
    if linear == "stock":
        weight_bytes = projection_bytes(model)
    else:
        model_bench.load_kernel()
        weight_bytes = swap_in_kernel(model, linear)
    forward = torch.compile(model, dynamic=False) if backend == "inductor" else model
    prepare_s = time.perf_counter() - begin

    rows = []
    for tokens in CONTEXTS:
        input_ids, cache = prompts[tokens], caches[tokens]
        # Warm-up. Inductor compiles prefill and decode in the first, and a fresh cache compiles
        # once more on its second use (a guard on whether it has been initialized), so 2 for it
        begin = time.perf_counter()
        for _ in range(2 if backend == "inductor" else 1):
            generate(forward, input_ids, cache)
        warmup_s = time.perf_counter() - begin

        agreement = ""
        if tokens == AGREEMENT_CONTEXT:
            predicted, _, _ = generate(forward, input_ids, cache, forced=reference)
            agreement = (predicted == reference).float().mean().item()

        if backend == "inductor":
            torch.compiler.set_stance("fail_on_recompile")
        ttfts, decode_s, steps_all, totals = [], [], [], []
        cpu_s, start = 0.0, time.perf_counter()
        while len(ttfts) < MAX_RUNS:
            cpu_begin = time.process_time()
            _, ttft, steps = generate(forward, input_ids, cache)
            cpu_s += time.process_time() - cpu_begin
            ttfts.append(ttft)
            decode_s.append(sum(steps))
            steps_all += steps
            totals.append(ttft + sum(steps))
            if len(ttfts) >= MIN_RUNS and time.perf_counter() - start > TIME_BUDGET_S:
                break
        if backend == "inductor":
            torch.compiler.set_stance("default")

        ttft = statistics.median(ttfts)
        rows.append({
            "config": config,
            "backend": backend,
            "linear": linear,
            "prompt_tokens": tokens,
            "gen_tokens": GEN_TOKENS,
            "threads": torch.get_num_threads(),
            "runs": len(ttfts),
            "ttft_ms": ttft * 1000,
            "ttft_p95_ms": percentile(ttfts, 95) * 1000,
            "prefill_tokens_per_s": tokens / ttft,
            "decode_ms_p50": statistics.median(steps_all) * 1000,
            "decode_ms_p95": percentile(steps_all, 95) * 1000,
            "decode_ms_max": max(steps_all) * 1000,
            # tokens after the first, divided by the time to generate them
            "decode_tokens_per_s": (GEN_TOKENS - 1) / statistics.median(decode_s),
            "total_s": statistics.median(totals),
            "cpu_utilization": cpu_s / sum(totals),  # busy cores, out of THREADS
            "peak_rss_mb": model_bench.peak_rss_mb(),
            "projection_weight_mb": weight_bytes / 2**20,
            "load_s": load_s,
            "prepare_s": prepare_s,
            "warmup_s": warmup_s,  # includes inductor's compiling
            "top1_agreement": agreement,
        })
    return rows


def run_in_subprocess(config):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        completed = subprocess.run(
            [sys.executable, __file__, "--config", config, "--out", str(out)])
        if completed.returncode != 0 or not out.exists():
            print(f"{config}: failed (exit {completed.returncode})")
            return []
        return json.loads(out.read_text())


def gate(rows):
    """testing-spec section 2: pass if within AGREEMENT_MARGIN of inductor/stock's agreement."""
    baseline = [r["top1_agreement"] for r in rows
                if r["config"] == "inductor/stock" and r["top1_agreement"] != ""]
    for row in rows:
        if row["top1_agreement"] == "" or not baseline:
            row["passed"] = ""
        else:
            row["passed"] = row["top1_agreement"] >= baseline[0] - AGREEMENT_MARGIN


def show(rows):
    print(f"{'config':<24}{'prompt':>7}{'TTFT ms':>10}{'prefill t/s':>12}{'decode ms':>10}"
          f"{'p95':>8}{'decode t/s':>11}{'total s':>9}{'CPU':>6}{'top-1':>8}")
    for r in rows:
        agreement = f"{r['top1_agreement']:.1%}" if r["top1_agreement"] != "" else ""
        print(f"{r['config']:<24}{r['prompt_tokens']:>7}{r['ttft_ms']:>10.1f}"
              f"{r['prefill_tokens_per_s']:>12.1f}{r['decode_ms_p50']:>10.1f}"
              f"{r['decode_ms_p95']:>8.1f}{r['decode_tokens_per_s']:>11.1f}{r['total_s']:>9.1f}"
              f"{r['cpu_utilization']:>6.2f}{agreement:>8}", flush=True)


def save(rows, prefix="generate", path=None):
    """Write rows as CSV, to a new timestamped file unless path is given. Returns the path."""
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    path = path or results_dir / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results to {path}")
    return path


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", choices=CONFIGS, help="run one configuration in this process")
    parser.add_argument("--out", help="with --config: write its rows here as JSON")
    parser.add_argument("--only", nargs="+", metavar="CONFIG", choices=CONFIGS)
    args = parser.parse_args()

    if args.config:
        rows = run_config(args.config)
        if args.out:
            Path(args.out).write_text(json.dumps(rows))
        else:
            show(rows)
        return

    rows, path = [], None
    for config in args.only or DEFAULT_CONFIGS:
        new_rows = run_in_subprocess(config)
        if new_rows:
            show(new_rows)
        rows += new_rows
        if rows:  # after every configuration, so a job that runs out of time keeps its results
            gate(rows)
            path = save(rows, path=path)
    if rows:
        show(rows)


if __name__ == "__main__":
    main()
