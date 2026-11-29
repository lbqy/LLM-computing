"""Plot measured benchmark JSON files without inventing missing observations.

Default:
    python benchmarks/plot_results.py

This writes results/performance.png from results/event.json and, when present,
results/performance_cudagraph.png from results/cudagraph.json. The figures use
separate timing modes: event and CUDA-graph results are never combined.

Custom input:
    python benchmarks/plot_results.py --input results/event.json \
        --output results/performance.png --no-cudagraph
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator


BACKEND_STYLES = {
    "torch_eager": {"label": "Torch eager", "color": "#7A7F87", "marker": "o", "linestyle": "--"},
    "triton_baseline": {"label": "Triton baseline", "color": "#E49B24", "marker": "s", "linestyle": "--"},
    "triton": {"label": "Triton optimized", "color": "#1769AA", "marker": "o", "linestyle": "-"},
    "torch_sdpa": {"label": "Torch SDPA (decode: incl. concat)", "color": "#18866B", "marker": "^", "linestyle": "-"},
    "torch_sdpa_precat": {"label": "Torch SDPA (decode: precat)", "color": "#9651A4", "marker": "D", "linestyle": ":"},
}


def read_results(path):
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty 'results' list")
    for index, row in enumerate(rows):
        for key in ("stage", "backend", "batch", "heads", "length", "head_dim", "dtype", "median_ms", "tflops"):
            if key not in row:
                raise ValueError(f"{path}: result {index} is missing {key!r}")
        if not math.isfinite(row["median_ms"]) or row["median_ms"] <= 0:
            raise ValueError(f"{path}: result {index} has an invalid median_ms")
        if not math.isfinite(row["tflops"]) or row["tflops"] < 0:
            raise ValueError(f"{path}: result {index} has an invalid tflops")
    return payload.get("metadata", {}), rows


def format_length(value, _position=None):
    return f"{int(value):,}"


def draw_panel(axis, rows, stage, batch_heads, metric, title, use_log_y=False):
    selected = [row for row in rows
                if row["stage"] == stage and row["batch"] * row["heads"] == batch_heads]
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    axis.set_xlabel("Sequence length L" if stage == "prefill" else "History length T")
    axis.set_ylabel("Latency (microseconds)" if metric == "median_ms" else "Throughput (TFLOPS)")
    axis.grid(axis="y", which="major", color="#E0E4E9", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    if not selected:
        axis.text(0.5, 0.5, "No matching measurements", transform=axis.transAxes,
                  ha="center", va="center", color="#6B7280")
        axis.set_xticks([])
        axis.set_yticks([])
        return []
    lengths = sorted({row["length"] for row in selected})
    if all(length > 0 for length in lengths):
        axis.set_xscale("log", base=2)
        axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xticks(lengths)
    axis.xaxis.set_major_formatter(FuncFormatter(format_length))
    if use_log_y:
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    handles = []
    backend_order = list(BACKEND_STYLES) + sorted({row["backend"] for row in selected} - set(BACKEND_STYLES))
    for backend in backend_order:
        observations = sorted((row for row in selected if row["backend"] == backend),
                              key=lambda row: row["length"])
        if not observations:
            continue
        # Duplicate observations are plotted individually, never silently
        # averaged or replaced by values from another workload/timing mode.
        style = BACKEND_STYLES.get(backend, {"label": backend, "marker": "o"})
        values = [row[metric] * (1000 if metric == "median_ms" else 1) for row in observations]
        line, = axis.plot([row["length"] for row in observations], values,
                          linewidth=2.2 if backend == "triton" else 1.5,
                          markersize=5.5, **style)
        handles.append(line)
    axis.margins(x=0.07, y=0.12)
    if not use_log_y:
        axis.set_ylim(bottom=0)
    return handles


def plot_file(input_path, output_path, dtype="float16", head_dim=64, dpi=180):
    metadata, all_rows = read_results(input_path)
    rows = [row for row in all_rows if row["dtype"] == dtype and row["head_dim"] == head_dim]
    if not rows:
        raise ValueError(f"{input_path}: no measurements for dtype={dtype}, D={head_dim}")
    timers = {row.get("timer", metadata.get("arguments", {}).get("timer", "unknown")) for row in rows}
    if len(timers) != 1:
        raise ValueError(f"{input_path}: mixed timers {timers}; provide separate files")
    timer = timers.pop()
    timer_title = {"event": "CUDA event timing", "cudagraph": "CUDA graph replay timing"}.get(timer, timer)
    gpu = metadata.get("environment", {}).get("gpu", "GPU")
    figure, axes = plt.subplots(2, 2, figsize=(13.4, 8.6))
    specifications = [
        (axes[0, 0], "prefill", 128, "median_ms", "Prefill latency | B x H = 128", True),
        (axes[0, 1], "decode", 128, "median_ms", "Decode latency | B x H = 128", True),
        (axes[1, 0], "decode", 1, "median_ms", "Decode latency | B x H = 1", False),
        (axes[1, 1], "prefill", 128, "tflops", "Prefill throughput | B x H = 128", False),
    ]
    legend_handles = {}
    for axis, stage, batch_heads, metric, title, log_y in specifications:
        for handle in draw_panel(axis, rows, stage, batch_heads, metric, title, log_y):
            legend_handles.setdefault(handle.get_label(), handle)
    figure.suptitle(f"Attention performance - {timer_title}", x=0.065, y=0.982,
                   ha="left", fontsize=18, fontweight="bold")
    figure.text(0.065, 0.945, f"{gpu}  |  {dtype.upper()}  |  head dimension D = {head_dim}",
                ha="left", fontsize=10.5, color="#505866")
    figure.legend(legend_handles.values(), legend_handles.keys(), loc="upper left",
                  bbox_to_anchor=(0.06, 0.925), ncol=3, frameon=False,
                  fontsize=9, handlelength=2.8, columnspacing=1.6)
    figure.text(0.065, 0.031,
                "Points are measured medians; lines connect measurements. Top-row latency axes are logarithmic.\n"
                "TFLOPS = 4 x B x H x Lq x Lkv x D / time (QK and PV only). "
                "Decode precat excludes KV concatenation.",
                ha="left", va="bottom", fontsize=9, color="#505866", linespacing=1.5)
    figure.subplots_adjust(left=0.075, right=0.975, bottom=0.135, top=0.805, hspace=0.48, wspace=0.23)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=dpi, facecolor="white")
    plt.close(figure)
    print(f"Saved {destination} from {input_path} ({len(rows)} matching measured rows)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--event", dest="input", default="results/event.json")
    parser.add_argument("--cudagraph", default="results/cudagraph.json",
                        help="optional second file; skipped when missing")
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--output", default="results/performance.png")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args(argv)
    if args.dpi <= 0 or args.head_dim <= 0:
        parser.error("dpi and head-dim must be positive")
    plot_file(args.input, args.output, args.dtype, args.head_dim, args.dpi)
    if not args.no_cudagraph:
        if Path(args.cudagraph).is_file():
            output = Path(args.output)
            graph_output = output.with_name(output.stem + "_cudagraph" + output.suffix)
            plot_file(args.cudagraph, graph_output, args.dtype, args.head_dim, args.dpi)
        else:
            print(f"Skipped optional CUDA graph figure: {args.cudagraph} does not exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
