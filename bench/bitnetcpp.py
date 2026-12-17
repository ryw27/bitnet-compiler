"""Benchmark bitnet.cpp (github.com/microsoft/BitNet) the same way bench/model.py benchmarks our
compiled model, as a baseline. Writes bench/results/model_bitnetcpp_<time>.csv, with the same
columns as model_*.csv and op "bitnet.cpp".

  python bench/bitnetcpp.py [BITNET_DIR]      default: $BITNET_CPP_DIR, else ~/BitNet

Kept consistent with bench/model.py: same prompt length (SEQ_LEN), threads, number of timed
passes, and summarize() for the statistics. llama-bench processes the 128-token prompt as one
batch and times each pass without model loading, like our forward-pass timing, and does one
untimed warm-up pass first.

Not the same: bitnet.cpp is its own C++ runtime (llama.cpp) with its own ternary kernels and
activation quantization, and its forward pass includes the output layer, which ours stops before.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

import model

NUM_ITERATIONS = 10  # as in bench/model.py's bench_performance
THREADS = 4  # as in bench/model.py's main
GGUF = "models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"


def run_llama_bench(bitnet_dir):
    """Seconds per 128-token forward pass, one entry per timed pass."""
    command = [
        str(bitnet_dir / "build" / "bin" / "llama-bench"),
        "-m", str(bitnet_dir / GGUF),
        "-p", str(model.SEQ_LEN),  # prompt processing only: one 128-token forward pass
        "-n", "0",  # no token generation
        "-t", str(THREADS),
        "-r", str(NUM_ITERATIONS),
        "-o", "json",
    ]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    (result,) = json.loads(output)
    return [ns / 1e9 for ns in result["samples_ns"]], result


def main():
    bitnet_dir = Path(sys.argv[1] if len(sys.argv) > 1
                      else os.environ.get("BITNET_CPP_DIR", Path.home() / "BitNet"))
    times, raw = run_llama_bench(bitnet_dir)
    # summarize() only uses input_ids for its token count
    stats = model.summarize(times, torch.empty(1, model.SEQ_LEN))

    print(f"bitnet.cpp {raw['build_commit']} ({raw['model_type']}), {raw['cpu_info']}")
    print(f"{'op':<10}{'p50 ms':>10}{'p90 ms':>10}{'tokens/s':>10}")
    print(f"{'bitnet.cpp':<10}{stats['p50_ms']:>10.1f}{stats['p90_ms']:>10.1f}"
          f"{stats['tokens_per_s']:>10.1f}")
    model.save([{
        "seq_len": model.SEQ_LEN,
        "threads": raw["n_threads"],
        "iterations": len(times),
        "op": "bitnet.cpp",
        **stats,
    }], prefix="model_bitnetcpp")


if __name__ == "__main__":
    main()
