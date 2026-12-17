"""Benchmark bitnet.cpp (github.com/microsoft/BitNet) the same way bench/generate.py benchmarks
our configurations, as a baseline. Writes bench/results/generate_bitnetcpp_<time>.csv, with
bench/generate.py's columns.

  python bench/bitnetcpp.py [BITNET_DIR]      default: $BITNET_CPP_DIR, else ~/BitNet

For each context length in bench/generate.py's CONTEXTS (128 and 1024 prompt tokens), with 4
threads and 10 timed runs after llama-bench's own untimed warm-up:
  prefill: the prompt in one batch (llama-bench -p <prompt>). Its time is the time to first
           token, less sampling that token (negligible)
  decode:  128 tokens generated one at a time after a prompt of that length is already in the
           KV cache (-n 128 -d <prompt>). llama-bench reports each run's total, so the decode
           percentiles are over runs' average ms per token, not over single steps

Not the same as ours: bitnet.cpp is its own C++ runtime (llama.cpp) with its own ternary kernels,
activation quantization and KV cache, and stores its embedding/output matrix at its own precision.
"""

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import generate
import model

GGUF = "models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"
RUNS = 10


def llama_bench_command(bitnet_dir, prompt, gen, depth=0, repetitions=RUNS):
    return [
        str(bitnet_dir / "build" / "bin" / "llama-bench"),
        "-m", str(bitnet_dir / GGUF),
        "-p", str(prompt),
        "-n", str(gen),
        "-d", str(depth),
        "-t", str(model.THREADS),
        "-r", str(repetitions),
        "-o", "json",
    ]


def llama_bench(bitnet_dir, prompt, gen, depth=0):
    command = llama_bench_command(bitnet_dir, prompt, gen, depth)
    (result,) = json.loads(subprocess.run(command, check=True, capture_output=True,
                                          text=True).stdout)
    return result


def main():
    bitnet_dir = Path(sys.argv[1] if len(sys.argv) > 1
                      else os.environ.get("BITNET_CPP_DIR", Path.home() / "BitNet"))
    rows = []
    for tokens in generate.CONTEXTS:
        prefill = llama_bench(bitnet_dir, tokens, 0)
        decode = llama_bench(bitnet_dir, 0, generate.GEN_TOKENS, depth=tokens)
        ttfts = [ns / 1e9 for ns in prefill["samples_ns"]]
        per_token = [ns / 1e9 / generate.GEN_TOKENS for ns in decode["samples_ns"]]
        ttft, step = statistics.median(ttfts), statistics.median(per_token)
        rows.append({
            "config": "bitnet.cpp",
            "backend": "bitnet.cpp",
            "linear": "i2_s",
            "prompt_tokens": tokens,
            "gen_tokens": generate.GEN_TOKENS,
            "threads": decode["n_threads"],
            "runs": len(ttfts),
            "ttft_ms": ttft * 1000,
            "ttft_p95_ms": generate.percentile(ttfts, 95) * 1000,
            "prefill_tokens_per_s": tokens / ttft,
            "decode_ms_p50": step * 1000,
            "decode_ms_p95": generate.percentile(per_token, 95) * 1000,
            "decode_ms_max": max(per_token) * 1000,
            "decode_tokens_per_s": 1 / step,
            "total_s": ttft + (generate.GEN_TOKENS - 1) * step,
            "projection_weight_mb": "",
            "top1_agreement": "",
        })
    print(f"bitnet.cpp {decode['build_commit']} ({decode['model_type']}), {decode['cpu_info']}")
    print(f"{'prompt':>7}{'TTFT ms':>10}{'prefill t/s':>12}{'decode ms':>10}{'decode t/s':>11}"
          f"{'total s':>9}")
    for r in rows:
        print(f"{r['prompt_tokens']:>7}{r['ttft_ms']:>10.1f}{r['prefill_tokens_per_s']:>12.1f}"
              f"{r['decode_ms_p50']:>10.1f}{r['decode_tokens_per_s']:>11.1f}{r['total_s']:>9.1f}")
    generate.save(rows, prefix="generate_bitnetcpp")


if __name__ == "__main__":
    main()
