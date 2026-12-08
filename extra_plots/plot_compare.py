#!/usr/bin/env python3
"""
plot_compare.py - bar chart of trained vs random graphlet concentrations, one panel per threshold p.

  python extra_plots/plot_compare.py data/Qwen3.5-4B-Base/graphs/blant_results.csv
  python extra_plots/plot_compare.py a.csv b.csv --block 12 --top 8

Writes compare_<run>_k<K>_<block>.png.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # plot_common.py lives one folder up
from plot_common import base_parser, block_label, col, pick_block, prepare, top_ids


def fig_compare(d, run, k, block, out, top, thresh):
    ids = top_ids(d, top, thresh)
    if not ids:
        return
    ps = sorted(d.p.unique())
    fig, axes = plt.subplots(1, len(ps), figsize=(2.6 * len(ps) + 1, 3.6), sharey=True, squeeze=False)
    x, w = np.arange(len(ids)), 0.38
    for ax, p in zip(axes[0], ps):
        t = d[d.p == p].pivot_table(index="graphlet_id", columns="kind", values="concentration").reindex(ids).fillna(0)
        ax.bar(x - w / 2, col(t, "trained", ids), w, label="trained")
        ax.bar(x + w / 2, col(t, "random", ids), w, label="random")
        ax.set_xticks(x)
        ax.set_xticklabels(ids, fontsize=8)
        ax.set_title(f"p = {p:g}%", fontsize=10)
        ax.set_xlabel("graphlet type")
    axes[0][0].set_ylabel("concentration")
    axes[0][0].legend()
    fig.suptitle(f"{run}  |  k={k}, {block_label(block)}  (top {len(ids)} types by max concentration)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"compare_{run}_k{k}_{block_label(block)}.png", dpi=150)
    plt.close(fig)


def make_all(df, out, ks, block=None, top=6, thresh=1e-3):
    for k in ks:
        for run, dr in df[df.k == k].groupby("run"):
            b = pick_block(dr, block)
            if b is not None:
                fig_compare(dr[dr.block == b], run, k, b, out, top, thresh)


def main(argv=None) -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--block", type=int, help="block to plot (default: first block in each run)")
    ap.add_argument("--top", type=int, default=6, help="how many graphlet types to show (default 6)")
    ap.add_argument("--min-conc", type=float, default=1e-3, help="hide types that never exceed this (default 0.001)")
    ap.set_defaults(out="plots/extras")
    args = ap.parse_args(argv)
    df, out, ks = prepare(args)
    make_all(df, out, ks, args.block, args.top, args.min_conc)
    print(f"Figures written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())