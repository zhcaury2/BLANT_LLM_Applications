#!/usr/bin/env python3
"""
plot_depth.py - the top graphlet types across blocks (early to late), trained solid vs random dashed.
Needs a run with 2+ blocks. One figure per run and k, at one threshold p.

  python extra_plots/plot_depth.py data/Qwen3.5-4B-Base/graphs/blant_results.csv --p 0.5

Writes depth_<run>_k<K>_p<P>.png.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # plot_common.py lives one folder up
from plot_common import base_parser, nearest_p, prepare, top_ids


def fig_depth(d, run, k, p, out, top, thresh):
    d = d[(d.block >= 0) & np.isclose(d.p, p)]
    if d.block.nunique() < 2:
        return
    ids = top_ids(d, top, thresh)
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, gid in enumerate(ids):
        for kind, style in (("trained", "-"), ("random", "--")):
            s = d[(d.graphlet_id == gid) & (d.kind == kind)].sort_values("block")
            if s.empty:
                continue
            ax.plot(s.block, s.concentration, style, color=cmap(i % 10),
                    label=f"type {gid}" if kind == "trained" else None)
    ax.set_xlabel("block")
    ax.set_ylabel("concentration")
    ax.set_title(f"{run}  |  k={k}, p={p:g}%   (solid = trained, dashed = random)", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"depth_{run}_k{k}_p{p:g}.png", dpi=150)
    plt.close(fig)


def make_all(df, out, ks, p=0.5, top=6, thresh=1e-3):
    for k in ks:
        dk = df[df.k == k]
        pk = nearest_p(dk, p)
        for run, dr in dk.groupby("run"):
            fig_depth(dr, run, k, pk, out, top, thresh)


def main(argv=None) -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--p", type=float, default=0.5, help="threshold (%%); nearest available is used (default 0.5)")
    ap.add_argument("--top", type=int, default=6, help="how many graphlet types to show (default 6)")
    ap.add_argument("--min-conc", type=float, default=1e-3, help="hide types that never exceed this (default 0.001)")
    ap.set_defaults(out="plots/extras")
    args = ap.parse_args(argv)
    df, out, ks = prepare(args)
    make_all(df, out, ks, args.p, args.top, args.min_conc)
    print(f"Figures written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())