#!/usr/bin/env python3
"""
graph_weights.py - plot the weight distribution of a weighted edge list (.elw).

Input lines:  source destination weight

Writes two pictures (next to the input file, in a folder called "analysis", unless --out is given):
    weight_histogram.png   how many edges have each weight
    edge_survival.png      what percent of edges survive at each threshold (weight >= threshold)
and prints the survival numbers for the thresholds you ask for.

The file is read in chunks, so it can be much bigger than your memory.

Example:
    python3 graph_weights.py --input graph.elw --thresholds 0.5 1 2 3 --logy --xmax 6
"""
import argparse
from itertools import islice
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw straight to files, no display needed (works in WSL)
import matplotlib.pyplot as plt
import numpy as np

CHUNK_LINES = 1_000_000


def weight_chunks(path):
    """Yield the weight column (the 3rd column) of the file, one chunk of lines at a time."""
    with open(path) as f:
        while True:
            lines = list(islice(f, CHUNK_LINES))
            if not lines:
                return
            w = np.loadtxt(lines, usecols=2, ndmin=1)     # skips blank lines and '#' comments
            if w.size:
                yield w


def scan(path, thresholds, bins, xmax=None):
    """Read the file twice: once for the weight range, once to count."""
    lo, hi = np.inf, -np.inf
    for w in weight_chunks(path):
        lo, hi = min(lo, w.min()), max(hi, w.max())
    hi = hi if hi > lo else lo + 1.0

    edges = np.linspace(lo, hi, bins + 1)                                  # histogram bins
    grid = np.union1d(np.linspace(lo, xmax or hi, 300), thresholds)        # survival curve points

    counts = np.zeros(bins, dtype=np.int64)               # edges per histogram bin
    survived = np.zeros(len(grid), dtype=np.int64)        # edges with weight >= each grid value
    for w in weight_chunks(path):
        counts += np.histogram(w, bins=edges)[0]
        survived += len(w) - np.searchsorted(np.sort(w), grid, side="left")
    return edges, counts, grid, survived


def main():
    ap = argparse.ArgumentParser(description="Plot the weight distribution of an .elw file")
    ap.add_argument("--input", type=Path, required=True, help="the .elw file")
    ap.add_argument("--out", type=Path, help="output folder (default: <input folder>/analysis)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5])
    ap.add_argument("--bins", type=int, default=200, help="histogram bins")
    ap.add_argument("--logy", action="store_true", help="log scale on the histogram's y axis (shows heavy tails)")
    ap.add_argument("--xmax", type=float, help="zoom the survival picture to weights up to this value")
    args = ap.parse_args()

    out = args.out or args.input.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    thresholds = np.array(sorted(set(args.thresholds)))

    edges, counts, grid, survived = scan(args.input, thresholds, args.bins, args.xmax)
    total = counts.sum()
    if total == 0:
        raise SystemExit("No edges found in " + str(args.input))
    percent = 100 * survived / total
    chosen = np.searchsorted(grid, thresholds)            # where the requested thresholds sit in the grid

    # Picture 1: histogram of the weights
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.stairs(counts, edges, fill=True, alpha=0.65)
    if args.logy:
        ax.set_yscale("log")
    ax.set(xlabel="Edge weight", ylabel="Number of edges", title=f"Edge weight distribution (N={total:,})")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "weight_histogram.png", dpi=160)
    plt.close(fig)

    # Picture 2: percent of edges kept at each threshold
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(grid, percent, label="all thresholds")
    ax.scatter(thresholds, percent[chosen], s=24, zorder=3, label="requested thresholds")
    ax.set(xlabel="Threshold", ylabel="Edges retained (%)", title="Edges surviving by threshold", ylim=(-2, 102))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "edge_survival.png", dpi=160)
    plt.close(fig)

    print(f"Analyzed {total:,} edges; weight range [{edges[0]:.6g}, {edges[-1]:.6g}]")
    print("Threshold     Edges retained     % retained")
    for t, n, pct in zip(thresholds, survived[chosen], percent[chosen]):
        print(f"{t:9g}     {n:>14,}     {pct:>9.4f}%")
    print(f"Saved pictures to {out.resolve()}")


if __name__ == "__main__":
    main()