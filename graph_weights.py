#!/usr/bin/env python3
"""Analyze weighted edge-list (.elw) files without loading them into memory.

Input rows: source_node destination_node weight
Survival condition: weight >= threshold (or abs(weight) >= threshold with --absolute).

Examples (PowerShell):
  python graph_weights.py --input "data/weighted_normalized/Qwen__Qwen3.5-0.8B-Base/block00/graph.elw"
  python graph_weights.py --input "path/to/graph.elw" --thresholds 0 0.5 1 1.5 2 3 --bins 150

Outputs: weight_histogram.png, edge_survival.png, thresholds.csv, summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from itertools import islice

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_weight_chunks(path: Path, lines_per_chunk: int, absolute: bool):
    """Stream the file, parsing rows in bounded-size chunks."""
    with path.open("r", encoding="utf-8") as handle:
        while True:
            lines = list(islice(handle, lines_per_chunk))
            if not lines:
                break
            rows = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
            if not rows:
                continue
            # One value per line avoids retaining large arrays of node IDs.
            weights = np.empty(len(rows), dtype=np.float64)
            for i, line in enumerate(rows):
                fields = line.split()
                if len(fields) != 3:
                    raise ValueError(f"Expected 3 columns, got {len(fields)} in row: {line[:120]}")
                try:
                    weights[i] = float(fields[2])
                except ValueError as exc:
                    raise ValueError(f"Invalid weight in row: {line[:120]}") from exc
            if not np.all(np.isfinite(weights)):
                raise ValueError("The input includes a non-finite weight (NaN or infinity)")
            yield np.abs(weights) if absolute else weights


def analyze(path: Path, out: Path, thresholds: list[float], bins: int,
            chunk_lines: int, absolute: bool):
    out.mkdir(parents=True, exist_ok=True)
    thresholds = sorted(set(thresholds))
    cuts = np.asarray(thresholds, dtype=np.float64)

    total = 0
    minimum, maximum = float("inf"), float("-inf")
    # Count weights >= each threshold exactly in one streaming pass.
    survived = np.zeros(len(cuts), dtype=np.int64)
    sum_weights = 0.0
    sum_squared = 0.0
    for weights in read_weight_chunks(path, chunk_lines, absolute):
        total += len(weights)
        minimum = min(minimum, float(weights.min()))
        maximum = max(maximum, float(weights.max()))
        sum_weights += float(np.sum(weights))
        sum_squared += float(np.dot(weights, weights))
        # Sorted weight values make exact counts efficient for many thresholds.
        ordered = np.sort(weights)
        survived += len(weights) - np.searchsorted(ordered, cuts, side="left")

    if total == 0:
        raise ValueError("No edges found in input file")

    # A second pass yields an exact histogram over the entire file.
    left = minimum
    right = maximum if maximum > minimum else minimum + 1.0
    bin_edges = np.linspace(left, right, bins + 1)
    counts = np.zeros(bins, dtype=np.int64)
    for weights in read_weight_chunks(path, chunk_lines, absolute):
        counts += np.histogram(weights, bins=bin_edges)[0]

    summary_rows = []
    for t, n in zip(thresholds, survived):
        summary_rows.append({
            "threshold": float(t),
            "edges_surviving": int(n),
            "total_edges": int(total),
            "percentage_surviving": float(100.0 * n / total),
        })

    with (out / "thresholds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    mean = sum_weights / total
    variance = max(0.0, sum_squared / total - mean ** 2)
    summary = {
        "input": str(path.resolve()),
        "interpretation": "abs(weight) >= threshold" if absolute else "weight >= threshold",
        "total_edges": int(total),
        "minimum": minimum,
        "maximum": maximum,
        "mean": mean,
        "population_std": variance ** 0.5,
        "histogram_bins": bins,
        "thresholds": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.stairs(counts, bin_edges, fill=True, alpha=0.65)
    ax.set(xlabel="Absolute edge weight" if absolute else "Edge weight",
           ylabel="Number of edges", title=f"Edge weight distribution (N={total:,})")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "weight_histogram.png", dpi=160)
    plt.close(fig)

    # Survival curve from the full histogram: accurate to the bin width.
    # Selected thresholds are exact, independently counted above.
    cumulative_from_right = np.cumsum(counts[::-1])[::-1]
    xs = bin_edges[:-1]
    ys = 100 * cumulative_from_right / total
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step(xs, ys, where="post", label="Histogram-based curve (approx.)")
    ax.scatter(thresholds, 100 * survived / total, s=24,
               label="Requested thresholds (exact)", zorder=3)
    ax.set(xlabel="Threshold", ylabel="Edges retained (%)",
           title="Edges surviving by threshold", ylim=(-2, 102))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "edge_survival.png", dpi=160)
    plt.close(fig)

    print(f"Analyzed {total:,} edges; weight range [{minimum:.6g}, {maximum:.6g}]")
    print("Threshold     Edges retained     % retained")
    for row in summary_rows:
        print(f"{row['threshold']:9g}     {row['edges_surviving']:>14,}     {row['percentage_surviving']:>9.4f}%")
    print(f"Saved outputs to {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Input .elw file")
    parser.add_argument("--out", type=Path, help="Output directory (default: sibling analysis folder)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5])
    parser.add_argument("--bins", type=int, default=200)
    parser.add_argument("--chunk-lines", type=int, default=50_000)
    parser.add_argument("--absolute", action="store_true", help="Use magnitude of signed weights")
    args = parser.parse_args()
    if args.bins < 1 or args.chunk_lines < 1:
        parser.error("--bins and --chunk-lines must be positive")
    if not args.input.is_file():
        parser.error(f"File does not exist: {args.input}")
    if not args.thresholds or not all(np.isfinite(args.thresholds)):
        parser.error("Supply finite threshold values")
    out = args.out or args.input.parent / "analysis"
    analyze(args.input, out, args.thresholds, args.bins, args.chunk_lines, args.absolute)


if __name__ == "__main__":
    main()
