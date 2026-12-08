#!/usr/bin/env python3
"""Plot one metric from a kvbench summary CSV.

    python tools/plot.py results/baseline/summary.csv --x max_seq_len --y mean_frag \
        --series label --out results/baseline/fragmentation.png

Each distinct value of --series becomes one line (max 3: more is unreadable; facet instead).
Columns are whatever kvbench writes in its summary row (see bench/kvbench.cpp).
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots 1-3 of the validated reference palette (light mode). Fixed order: the
# series keep their colour across every figure because series are sorted by name.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

LABELS = {
    "max_seq_len": "Contiguous slot size (tokens)",
    "block_size": "Block size (tokens)",
    "mean_frag": "Mean internal fragmentation",
    "peak_frag": "Peak internal fragmentation",
    "mean_util": "Mean pool utilization",
    "peak_running": "Peak concurrent requests",
    "tokens_per_s": "Throughput (tokens/s)",
    "decode_p50_us": "Decode latency p50 (µs/token)",
    "decode_p99_us": "Decode latency p99 (µs/token)",
    "budget_mib": "K/V budget (MiB)",
    "requests": "Requests",
}
PERCENT = {"mean_frag", "peak_frag", "mean_util"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--series", default="label")
    ap.add_argument("--filter", action="append", default=[], help="col=value, repeatable")
    ap.add_argument("--title", default=None)
    ap.add_argument("--logx", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for f in args.filter:
        col, val = f.split("=", 1)
        df = df[df[col].astype(str) == val]
    if df.empty:
        print("plot.py: no rows left after filtering", file=sys.stderr)
        return 1

    groups = sorted(df[args.series].astype(str).unique())
    if len(groups) > len(SERIES_COLORS):
        print(f"plot.py: {len(groups)} series; at most {len(SERIES_COLORS)} per chart. "
              "Use --filter to split into several charts.", file=sys.stderr)
        return 1

    plt.rcParams.update({"font.size": 10, "text.color": TEXT_PRIMARY,
                         "axes.labelcolor": TEXT_SECONDARY, "xtick.color": TEXT_SECONDARY,
                         "ytick.color": TEXT_SECONDARY})
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    scale = 100.0 if args.y in PERCENT else 1.0

    for color, name in zip(SERIES_COLORS, groups):
        g = df[df[args.series].astype(str) == name].sort_values(args.x)
        ax.plot(g[args.x], g[args.y] * scale, color=color, linewidth=2, marker="o",
                markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=name)

    ax.set_xlabel(LABELS.get(args.x, args.x))
    ax.set_ylabel(LABELS.get(args.y, args.y) + (" (%)" if args.y in PERCENT else ""))
    if args.logx:
        ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(df[args.x].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(bottom=0)
    if args.y in PERCENT:
        ax.set_ylim(top=100)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    if len(groups) > 1:
        ax.legend(frameon=False, labelcolor=TEXT_PRIMARY)
    ax.set_title(args.title or f"{LABELS.get(args.y, args.y)} vs {LABELS.get(args.x, args.x)}",
                 loc="left", fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
