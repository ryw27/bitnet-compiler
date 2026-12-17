"""Benchmark bitnet.cpp (github.com/microsoft/BitNet) the same way bench/model.py benchmarks our
configurations, as a baseline. Writes bench/results/model_bitnetcpp_<time>.csv, with
bench/model.py's columns.

  python bench/bitnetcpp.py [BITNET_DIR]      default: $BITNET_CPP_DIR, else ~/BitNet

Two rows:
  bitnet.cpp/prefill  the 128-token prompt as one batch, like bench/model.py's passes. Its p50 is
                      the time to first token, less sampling the token (negligible)
  bitnet.cpp/decode   generating 128 tokens one at a time with a KV cache; latencies are per
                      token. Ours can't decode yet (no KV cache), so nothing compares with it

Kept consistent with bench/model.py: same prompt length, threads, number of timed passes, and
summarize(). llama-bench times each pass without model loading and does an untimed warm-up first.

Not the same: bitnet.cpp is its own C++ runtime (llama.cpp) with its own ternary kernels and
activation quantization, and stores its embedding/output matrix at its own precision.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

import model

GEN_TOKENS = 128
GGUF = "models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"


def llama_bench_command(bitnet_dir, prompt, gen, repetitions=model.NUM_ITERATIONS):
    return [
        str(bitnet_dir / "build" / "bin" / "llama-bench"),
        "-m", str(bitnet_dir / GGUF),
        "-p", str(prompt),
        "-n", str(gen),
        "-t", str(model.THREADS),
        "-r", str(repetitions),
        "-o", "json",
    ]


def main():
    bitnet_dir = Path(sys.argv[1] if len(sys.argv) > 1
                      else os.environ.get("BITNET_CPP_DIR", Path.home() / "BitNet"))
    command = llama_bench_command(bitnet_dir, model.SEQ_LEN, GEN_TOKENS)
    results = json.loads(subprocess.run(command, check=True, capture_output=True,
                                        text=True).stdout)
    raw = results[0]
    print(f"bitnet.cpp {raw['build_commit']} ({raw['model_type']}), {raw['cpu_info']}")

    rows = []
    for result in results:
        prefill = result["n_prompt"] > 0
        if prefill:
            config, tokens = "bitnet.cpp/prefill", result["n_prompt"]
            times = [ns / 1e9 for ns in result["samples_ns"]]  # per pass
        else:
            config, tokens = "bitnet.cpp/decode", result["n_gen"]
            times = [ns / 1e9 / tokens for ns in result["samples_ns"]]  # per token
        # summarize() only uses its second argument's size: the tokens in one timed unit
        stats = model.summarize(times, torch.empty(tokens if prefill else 1))
        rows.append({
            "config": config,
            "backend": "bitnet.cpp",
            "linear": "i2_s",
            "seq_len": tokens,
            "threads": result["n_threads"],
            "iterations": len(times),
            "ttft_ms": stats["p50_ms"] if prefill else "",
            **stats,
        })
        print(f"{config:<20}p50 {stats['p50_ms']:>8.1f} ms  p99 {stats['p99_ms']:>8.1f} ms  "
              f"{stats['tokens_per_s']:>7.1f} tokens/s")
    model.save(rows, prefix="model_bitnetcpp")


if __name__ == "__main__":
    main()
