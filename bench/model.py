from datetime import datetime
from pathlib import Path
from transformers import AutoModel

from bitnet_compiler import MODEL_DIR
from bitnet_compiler.compiler import VOCAB_SIZE, graph_transform

import csv
import statistics
import time
import torch


SEQ_LEN = 128

def load_kernel():
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError("The bitnet is an op and it is not found")
    if len(libraries) > 1:
        raise ImportError("Multiple Bitnet ops")
    torch.ops.load_library(str(libraries[0]))


def make_inputs():
    return torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN), dtype=torch.long)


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


def validate_correctness(stock_op, compiled_op):
    input_ids = make_inputs()
    stock_out = stock_op(input_ids).float()
    compiled_out = compiled_op(input_ids).float()
    torch.testing.assert_close(compiled_out, stock_out, rtol=1e-4, atol=1e-3)
    print("Correctness: all checks passed")


def time_op(op, input_ids, num_calls):
    times = []
    for _ in range(2):
        op(input_ids)

    for _ in range(num_calls):
        begin = time.perf_counter()
        op(input_ids)
        end = time.perf_counter()
        times.append(end - begin)

    return times


def summarize(times, input_ids):
    """Latency percentiles and throughput for one full forward pass over SEQ_LEN tokens."""
    p50 = statistics.median(times)
    cuts = statistics.quantiles(times, n=100)
    return {
        "p50_ms": p50 * 1000,
        "p90_ms": cuts[89] * 1000,
        "min_ms": min(times) * 1000,
        "tokens_per_s": input_ids.numel() / p50,
    }


def bench_performance(ops):
    num_iterations = 10  # each call is a full model forward pass
    results = []
    input_ids = make_inputs()
    print(f"{'op':<10}{'p50 ms':>10}{'p90 ms':>10}{'tokens/s':>10}")
    for op_name, op in ops.items():
        times = time_op(op, input_ids, num_iterations)
        stats = summarize(times, input_ids)
        print(f"{op_name:<10}{stats['p50_ms']:>10.1f}{stats['p90_ms']:>10.1f}"
              f"{stats['tokens_per_s']:>10.1f}")
        results.append({
            "seq_len": SEQ_LEN,
            "threads": torch.get_num_threads(),
            "iterations": num_iterations,
            "op": op_name,
            **stats,
        })
    return results

PHASES = ("setup", "quantize", "projection", "rescale")


def bench_phases(compiled_op, num_iterations=5):
    """Where one compiled forward pass's time goes: the ternary_linear phases, summed over all of
    the pass's projection calls, and the rest of the model (attention, norms, embeddings, and
    calling each custom op from Python)."""
    input_ids = make_inputs()
    compiled_op(input_ids)  # warm-up
    torch.ops.bitnet_cpp.profile_stats()  # discard warm-up
    torch.ops.bitnet_cpp.set_profiling(True)
    begin = time.perf_counter()
    for _ in range(num_iterations):
        compiled_op(input_ids)
    pass_ms = (time.perf_counter() - begin) * 1000 / num_iterations
    torch.ops.bitnet_cpp.set_profiling(False)

    calls, *phase_ns = torch.ops.bitnet_cpp.profile_stats().tolist()
    phase_ms = {p: ns / num_iterations / 1e6 for p, ns in zip(PHASES, phase_ns, strict=True)}
    phase_ms["rest_of_model"] = max(0.0, pass_ms - sum(phase_ms.values()))
    print(f"compiled forward pass: {pass_ms:.1f} ms, {calls // num_iterations} ternary_linear calls")
    for phase, ms in phase_ms.items():
        print(f"  {phase:<15}{ms:>10.1f} ms {ms / pass_ms:>5.0%}")
    return [{
        "seq_len": SEQ_LEN,
        "threads": torch.get_num_threads(),
        "iterations": num_iterations,
        "ternary_linear_calls": calls // num_iterations,
        "total_ms": pass_ms,
        **{f"{p}_ms": ms for p, ms in phase_ms.items()},
    }]


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    load_kernel()
    model = AutoModel.from_pretrained(MODEL_DIR, device_map="cpu").eval()
    ops = {"stock": stock(model), "compiled": compile_model(model)}
    validate_correctness(ops["stock"], ops["compiled"])
    save(bench_performance(ops))
    if hasattr(torch.ops.bitnet_cpp, "profile_stats"):
        save(bench_phases(ops["compiled"]), prefix="model_phases")
    else:
        print("Skipping the time split: the C++ library has no profiling ops (profile_stats)")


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
