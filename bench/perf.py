"""Hardware counters (Linux perf) for every bench/model.py configuration and for bitnet.cpp, in
runs separate from the timing runs. Writes bench/results/model_perf_<time>.csv.

  python bench/perf.py [--only CONFIG ...] [--bitnet-dir DIR] [--no-bitnetcpp]

Our configurations: each runs in its own process under `perf stat`, with the counters off until
bench/model.py's timed loop starts and off again when it ends (perf's --control fifo), so loading,
packing, compiling and the correctness check aren't counted.

bitnet.cpp: llama-bench can't switch the counters itself, so it runs twice, with 1 and with 1 + N
timed passes; the difference, divided by N, is N passes without loading or warm-up. Its decode is
counted from an empty context (depth 0): with a prompt in the cache, llama-bench would also run
that prompt's prefill inside every pass.

Counts are user space only (:u): Great Lakes allows nothing more (perf_event_paranoid 2), so time
in the kernel (page faults, system calls) is left out. There are more events than hardware
counters, so perf takes turns between them and scales each count up; "counted_pct" is the
smallest share of the time any event was counted.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bitnetcpp
import generate
import model

EVENTS = [
    "task-clock", "context-switches", "cpu-migrations", "page-faults",
    "cycles:u", "instructions:u",
    "branches:u", "branch-misses:u",
    "cache-references:u", "cache-misses:u",  # last-level cache, on Intel
    "L1-dcache-loads:u", "L1-dcache-load-misses:u",
    "LLC-loads:u", "LLC-load-misses:u",
    "dTLB-load-misses:u",
]
PERF_ITERATIONS = 3  # timed passes per configuration: enough for steady counts
BITNETCPP_EXTRA_PASSES = 10


def perf_command(out):
    return ["perf", "stat", "-x", ",", "-o", str(out), "-e", ",".join(EVENTS)]


def parse(path):
    """perf stat -x, output: {event: count}, and the smallest share of time any event ran."""
    counts, counted_pct = {}, 100.0
    for line in Path(path).read_text().splitlines():
        fields = line.split(",")
        if len(fields) < 5 or line.startswith("#"):
            continue
        value, _unit, event, _run_time, pct = fields[:5]
        event = event.removesuffix(":u")
        try:
            counts[event] = float(value)
            counted_pct = min(counted_pct, float(pct))
        except ValueError:  # <not supported> or <not counted>
            counts[event] = None
    return counts, counted_pct


def derive(counts, passes, tokens_per_pass, wall_s):
    """Per pass, per token, and the usual ratios."""

    def get(event):
        value = counts.get(event)
        return None if value is None else value / passes

    def ratio(a, b):
        return None if a is None or not b else a / b

    per_pass = {event.replace("-", "_"): get(event) for event in counts}
    tokens = tokens_per_pass
    return {
        "passes": passes,
        "cpu_utilization": ratio(get("task-clock"), wall_s / passes * 1000),  # task-clock is ms
        "ipc": ratio(get("instructions"), get("cycles")),
        "branch_miss_pct": 100 * (ratio(get("branch-misses"), get("branches")) or 0),
        "cache_miss_pct": 100 * (ratio(get("cache-misses"), get("cache-references")) or 0),
        "l1d_miss_pct": 100 * (ratio(get("L1-dcache-load-misses"), get("L1-dcache-loads")) or 0),
        "llc_miss_pct": 100 * (ratio(get("LLC-load-misses"), get("LLC-loads")) or 0),
        "instructions_per_token": ratio(get("instructions"), tokens),
        "cycles_per_token": ratio(get("cycles"), tokens),
        "llc_misses_per_token": ratio(get("LLC-load-misses"), tokens),
        "cache_misses_per_token": ratio(get("cache-misses"), tokens),
        "branch_misses_per_token": ratio(get("branch-misses"), tokens),
        **{f"{name}_per_pass": value for name, value in per_pass.items()},
    }


def perf_config(config):
    """Counters over one configuration's timed passes."""
    with tempfile.TemporaryDirectory() as tmp:
        ctl, ack, out = Path(tmp) / "ctl", Path(tmp) / "ack", Path(tmp) / "perf.csv"
        os.mkfifo(ctl)
        os.mkfifo(ack)
        wrapper = [*perf_command(out), "-D", "-1", "--control", f"fifo:{ctl},{ack}", "--"]
        env = os.environ | {"BENCH_PERF_CTL": str(ctl), "BENCH_PERF_ACK": str(ack)}
        row = model.run_in_subprocess(
            config, ["--iterations", str(PERF_ITERATIONS), "--budget", "0"], wrapper, env)
        if row is None:
            return None
        counts, counted_pct = parse(out)
    return {
        "config": config,
        "seq_len": model.SEQ_LEN,
        "threads": row["threads"],
        **derive(counts, row["iterations"], model.SEQ_LEN, row["timed_s"]),
        "counted_pct": counted_pct,
    }


def perf_bitnetcpp(bitnet_dir, config, prompt, gen):
    """Counters for llama-bench passes, from the difference of a short and a long run."""
    measured = []
    for repetitions in (1, 1 + BITNETCPP_EXTRA_PASSES):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "perf.csv"
            command = [*perf_command(out), "--",
                       *bitnetcpp.llama_bench_command(bitnet_dir, prompt, gen,
                                                       repetitions=repetitions)]
            begin = time.perf_counter()
            subprocess.run(command, check=True, capture_output=True)
            wall_s = time.perf_counter() - begin
            measured.append((*parse(out), wall_s))
    (short, short_pct, short_s), (long, long_pct, long_s) = measured
    counts = {event: None if long[event] is None or short.get(event) is None
              else long[event] - short[event] for event in long}
    tokens = prompt or gen
    return {
        "config": config,
        "seq_len": tokens,
        "threads": model.THREADS,
        **derive(counts, BITNETCPP_EXTRA_PASSES, tokens, long_s - short_s),
        "counted_pct": min(short_pct, long_pct),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", metavar="CONFIG", choices=model.CONFIGS)
    parser.add_argument("--bitnet-dir", type=Path,
                        default=Path(os.environ.get("BITNET_CPP_DIR", Path.home() / "BitNet")))
    parser.add_argument("--no-bitnetcpp", action="store_true")
    args = parser.parse_args()

    rows = []
    header = (f"{'config':<28}{'IPC':>6}{'CPU util':>9}{'LLC miss/tok':>14}{'LLC miss%':>10}"
              f"{'L1d miss%':>10}{'br miss%':>9}{'counted%':>9}")

    def show(row):
        rows.append(row)
        print(header)
        fmt = lambda v, spec: format(v, spec) if v is not None else "n/a".rjust(len(format(0, spec)))
        print(f"{row['config']:<28}{fmt(row['ipc'], '6.2f')}{fmt(row['cpu_utilization'], '9.2f')}"
              f"{fmt(row['llc_misses_per_token'], '14,.0f')}{row['llc_miss_pct']:>10.1f}"
              f"{row['l1d_miss_pct']:>10.1f}{row['branch_miss_pct']:>9.2f}"
              f"{row['counted_pct']:>9.0f}", flush=True)

    if not args.no_bitnetcpp and (args.bitnet_dir / "build/bin/llama-bench").exists():
        show(perf_bitnetcpp(args.bitnet_dir, "bitnet.cpp/prefill", model.SEQ_LEN, 0))
        show(perf_bitnetcpp(args.bitnet_dir, "bitnet.cpp/decode", 0, generate.GEN_TOKENS))
    for config in args.only or model.CONFIGS:
        row = perf_config(config)
        if row is not None:
            show(row)
    if rows:
        # Rows differ in which events exist: write the union of their columns
        columns = list(dict.fromkeys(key for row in rows for key in row))
        model.save([{key: row.get(key, "") for key in columns} for row in rows],
                   prefix="model_perf")


if __name__ == "__main__":
    sys.exit(main())
