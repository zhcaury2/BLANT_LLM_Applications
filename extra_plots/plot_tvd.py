#!/usr/bin/env python3
"""
plot_tvd.py - one number per graph: how different the trained graphlet distribution is from the random control.

TVD (total variation distance) = 0.5 * sum |trained - random|.  0 = identical, 1 = completely different.
That collapses a whole distribution into one value, so different runs and models can sit on one plot.
Needs the random-init control rows (build_graph.py --control).

  python extra_plots/plot_tvd.py mine.csv calvin.csv ben.csv --p 0.5

Writes tvd_vs_p_k<K>.png, tvd_vs_depth_k<K>_p<P>.png (needs 2+ blocks) and summary_tvd.csv.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # plot_common.py lives one folder up
from plot_common import base_parser, nearest_p, prepare, tvd_table


def fig_tvd_vs_p(s, k, out):
    s = s[s.k == k]
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for run, g in s.groupby("run"):
        a = g.groupby("p").tvd.agg(["mean", "min", "max"])
        ax.plot(a.index, a["mean"], marker="o", label=run)
        if g.block.nunique() > 1:
            ax.fill_between(a.index, a["min"], a["max"], alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("threshold p (% of weights kept)")
    ax.set_ylabel("TVD, trained vs random")
    ax.set_title(f"k={k}  (line = mean over blocks, band = min to max)", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"tvd_vs_p_k{k}.png", dpi=150)
    plt.close(fig)


def fig_tvd_vs_depth(s, k, p, out):
    s = s[(s.k == k) & (s.block >= 0) & np.isclose(s.p, p)]
    if s.empty or s.groupby("run").block.nunique().max() < 2:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for run, g in s.groupby("run"):
        g = g.sort_values("block")
        ax.plot(g.block / max(g.block.max(), 1), g.tvd, marker="o", label=run)
    ax.set_xlabel("relative depth (0 = first block, 1 = last block)")
    ax.set_ylabel("TVD, trained vs random")
    ax.set_title(f"k={k}, p={p:g}%", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"tvd_vs_depth_k{k}_p{p:g}.png", dpi=150)
    plt.close(fig)


def make_all(df, out, ks, p=0.5):
    summary = tvd_table(df)
    summary.to_csv(out / "summary_tvd.csv", index=False)
    if summary.empty:
        print("Note: no random-init rows found, so TVD figures are skipped (run build_graph.py with --control).")
        return
    print("\nMean TVD (trained vs random) by run, k and threshold:")
    print(summary.groupby(["run", "k", "p"]).tvd.mean().round(4).to_string())
    for k in ks:
        fig_tvd_vs_p(summary, k, out)
        fig_tvd_vs_depth(summary, k, nearest_p(df[df.k == k], p), out)


def main(argv=None) -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--p", type=float, default=0.5, help="threshold (%%) for the depth figure; nearest available is used")
    ap.set_defaults(out="plots/extras")
    args = ap.parse_args(argv)
    df, out, ks = prepare(args)
    make_all(df, out, ks, args.p)
    print(f"\nFigures written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())