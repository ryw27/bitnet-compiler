"""Plot benchmark results from bench/results/ into bench/results/plots/.

Uses the newest kernel_*.csv and model_*.csv, plus every kernel run for the history plot.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Fixed order: an op keeps its color in every figure.
COLORS = {"ternary": "#257de0", "fp32": "#f47230", "bf16": "#00b894",
          "stock": "#f47230", "compiled": "#257de0"}
LAYER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
})


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def latest(pattern):
    paths = sorted(RESULTS_DIR.glob(pattern))
    return paths[-1] if paths else None


def grouped_bars(ax, rows, metric, ylabel, err_metric=None):
    """One group per layer, one bar per op."""
    layers = list(dict.fromkeys(r["layer"] for r in rows))
    ops = list(dict.fromkeys(r["op"] for r in rows))
    width = 0.8 / len(ops)
    for i, op in enumerate(ops):
        by_layer = {r["layer"]: r for r in rows if r["op"] == op}
        xs = [j + (i - (len(ops) - 1) / 2) * width for j in range(len(layers))]
        ys = [float(by_layer[layer][metric]) for layer in layers]
        yerr = None
        if err_metric:
            # Upper whisker only: p50 bar up to the tail percentile.
            yerr = [[0] * len(ys), [float(by_layer[layer][err_metric]) - y
                                    for layer, y in zip(layers, ys, strict=True)]]
        ax.bar(xs, ys, width * 0.92, yerr=yerr, label=op, color=COLORS.get(op),
               error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3})
    ax.set_xticks(range(len(layers)), layers)
    ax.set_ylabel(ylabel)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.15)  # headroom so the legend clears the bars
    ax.legend(ncols=len(ops), loc="upper left")


def save(fig, name):
    path = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_kernel(path):
    rows = read_csv(path)
    if "op" not in rows[0]:
        print(f"Skipping {path.name}: old CSV format")
        return
    threads = rows[0]["threads"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped_bars(ax, rows, "p50_ms", "latency (ms)", err_metric="p99_ms")
    ax.set_title(f"Kernel latency per layer — p50, whisker to p99 ({threads} threads)",
                 loc="left")
    save(fig, "kernel_latency.png")

    # Two measures with different units: two charts, never a shared/dual axis.
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    grouped_bars(top, rows, "gops", "GOPS")
    top.set_title("Kernel compute throughput", loc="left")
    grouped_bars(bottom, rows, "weight_gbps", "weight GB/s")
    bottom.set_title("Kernel weight bandwidth (bytes of weights read per call)", loc="left")
    bottom.get_legend().remove()
    save(fig, "kernel_throughput.png")


def plot_kernel_history(paths):
    """Ternary p50 latency per layer across every kernel run."""
    runs = []
    for path in paths:
        rows = read_csv(path)
        if "op" in rows[0]:
            values = {r["layer"]: float(r["p50_ms"]) for r in rows if r["op"] == "ternary"}
        else:  # old format: one ternary_ms column
            values = {r["layer"]: float(r["ternary_ms"]) for r in rows}
        runs.append((path.stem.removeprefix("kernel_"), values))
    if len(runs) < 2:
        return

    labels = [run for run, _ in runs]
    layers = list(dict.fromkeys(layer for _, values in runs for layer in values))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, layer in enumerate(layers):
        ys = [values.get(layer) for _, values in runs]
        color = LAYER_COLORS[i] if i < len(LAYER_COLORS) else None
        ax.plot(labels, ys, marker="o", markersize=6, linewidth=2, label=layer, color=color)
    ax.set_yscale("log")
    ax.set_ylabel("ternary p50 latency (ms, log)")
    ax.set_title("Ternary kernel latency across runs", loc="left")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(loc="upper right")
    save(fig, "kernel_history.png")


def plot_model(path):
    rows = read_csv(path)
    ops = [r["op"] for r in rows]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
    tps = [float(r["tokens_per_s"]) for r in rows]
    bars = left.bar(ops, tps, 0.6, color=[COLORS.get(op) for op in ops])
    left.bar_label(bars, fmt="%.1f", color=TEXT, padding=3)
    left.set_ylabel("tokens/s")
    left.set_title("End-to-end throughput", loc="left")

    p50 = [float(r["p50_ms"]) for r in rows]
    p90 = [float(r["p90_ms"]) for r in rows]
    bars = right.bar(ops, p50, 0.6, color=[COLORS.get(op) for op in ops],
                     yerr=[[0] * len(p50), [b - a for a, b in zip(p50, p90, strict=True)]],
                     error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3})
    right.bar_label(bars, fmt="%.0f", color=TEXT, padding=3, label_type="center")
    right.set_ylabel("forward pass latency (ms)")
    right.set_title("Latency — p50, whisker to p90", loc="left")

    fig.suptitle(f"Full model, seq_len {rows[0]['seq_len']}, {rows[0]['threads']} threads",
                 x=0.01, ha="left", color=TEXT_SECONDARY, fontsize=10)
    save(fig, "model.png")


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    kernel_paths = sorted(RESULTS_DIR.glob("kernel_*.csv"))
    if kernel_paths:
        plot_kernel(kernel_paths[-1])
        plot_kernel_history(kernel_paths)
    model_path = latest("model_*.csv")
    if model_path:
        plot_model(model_path)


if __name__ == "__main__":
    main()
