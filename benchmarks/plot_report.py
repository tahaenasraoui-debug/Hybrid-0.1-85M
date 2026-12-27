#!/usr/bin/env python3
"""
Draw the figures of docs/technical-report.md from the CSV files in benchmarks/results.
Needs matplotlib, which is not in requirements.txt:

    pip install matplotlib
    python benchmarks/plot_report.py
"""

import csv
import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "benchmarks", "results")
FIGURES = os.path.join(ROOT, "docs", "figures")

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "ytick.left": False,
    "legend.frameon": False,
    "svg.hashsalt": "hybrid",
})  # fmt: skip


def read(name: str) -> List[Dict[str, str]]:
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def save(fig: Any, name: str) -> None:
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    fig.savefig(path, facecolor="white", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    print(f"Wrote {path}")


def pass_times() -> None:
    rows = read("gtx1050_pass_times.csv")
    points = sorted((int(r["tokens"]), float(r["ms"])) for r in rows if r["what"] == "target pass")
    unpacked = sorted((int(r["tokens"]), float(r["ms"])) for r in rows if r["what"] == "target pass, unpacked")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"wspace": 0.18})
    for ax, first in ((left, 1), (right, 8)):
        shown = [p for p in points if p[0] >= first]
        ax.plot(*zip(*shown, strict=True), color=BLUE, linewidth=2, marker="o", markersize=5.5,
                markeredgecolor="white", markeredgewidth=1, label="bitsandbytes")  # fmt: skip
        ax.set_xlabel("Tokens in the pass")
        ax.set_xticks([1, 8, 16, 32, 48, 64] if first == 1 else [8, 16, 32, 48, 64])
    short = [p for p in unpacked if p[0] < 8]
    left.plot(*zip(*short, strict=True), color=ORANGE, linewidth=2, marker="o", markersize=5.5,
              markeredgecolor="white", markeredgewidth=1, label="weights always unpacked")  # fmt: skip
    left.legend(loc="upper right")
    left.set_ylim(0)
    left.set_title("All widths")
    left.set_ylabel("Milliseconds")
    right.set_title("8 tokens and up (axis does not start at 0)")
    right.axvspan(17, 32, color=BLUE, alpha=0.1, linewidth=0)
    low, high = right.get_ylim()
    right.set_ylim(low - 0.12 * (high - low), high)
    right.text(24.5, low - 0.06 * (high - low), "17 to 32", ha="center", va="center", color=MUTED)
    save(fig, "pass-times.svg")


def draft_ranks() -> None:
    ranks = [int(r["rank"]) for r in read("gtx1050_draft_ranks.csv")]
    x = list(range(1, 32))
    y = [100 * sum(r <= n for r in ranks) / len(ranks) for n in x]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(x, y, color=BLUE, linewidth=2)
    for n in (1, 8, 31):
        ax.plot(n, y[n - 1], "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{y[n - 1]:.0f}%", (n, y[n - 1]), textcoords="offset points",
                    xytext=(12, -4) if n == 1 else (0, 9), ha="left" if n == 1 else "center")  # fmt: skip
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 8, 16, 24, 31])
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.set_xlabel("Number of draft guesses considered")
    ax.set_ylabel("Right token is among them")
    save(fig, "draft-ranks.svg")


def tree_speedup(name: str, baseline: str) -> Dict[int, float]:
    """Tree speed over baseline speed for each prompt."""
    speed: Dict[str, Dict[int, float]] = {}
    for r in read(name):
        speed.setdefault(r["mode"], {})[int(r["prompt"])] = int(r["tokens"]) / float(r["seconds"])
    return {p: speed["speculative, tree"][p] / speed[baseline][p] for p in speed[baseline]}


def speedups() -> None:
    padded = tree_speedup("gtx1050_qwen2.5-1.5b_tree_greedy.csv", "plain")
    unpacked = tree_speedup("gtx1050_qwen2.5-1.5b_tree_unpacked.csv", "plain, unpacked weights")
    order = sorted(padded, key=lambda p: padded[p])
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.axhline(1, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(0.5, 1.02, "same speed, 1.00x", va="bottom", color=MUTED)
    for values, color, label in ((padded, BLUE, "Over padded plain decoding"),
                                 (unpacked, ORANGE, "Over plain decoding with unpacked weights")):  # fmt: skip
        x, y = zip(*[(i + 1, values[p]) for i, p in enumerate(order) if p in values], strict=True)
        ax.plot(x, y, "o", color=color, markersize=8, markeredgecolor="white",
                markeredgewidth=1.5, label=label)  # fmt: skip
    ax.set_ylim(0.5, 2.5)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_xlim(0, len(order) + 1)
    ax.set_xticks([])
    ax.yaxis.set_major_formatter("{x:.1f}x")
    ax.set_xlabel("The 40 prompts, sorted by speedup over padded plain decoding")
    ax.set_ylabel("Speedup of the tree")
    ax.legend(loc="upper left")
    save(fig, "speedup-per-prompt.svg")


if __name__ == "__main__":
    pass_times()
    draft_ranks()
    speedups()
