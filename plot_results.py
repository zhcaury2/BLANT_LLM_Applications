#!/usr/bin/env python3
"""
plot_results.py - MAIN plot: graphlet type on x, one curve per threshold p, y = concentration.
This is the plot from the whiteboard. It reads the blant_results.csv that run_blant.py writes.

  python plot_results.py data/Qwen3.5-4B-Base/graphs/blant_results.csv
  python plot_results.py data/Qwen3.5-4B-Base/graphs/blant_results.csv --ps 0.05 0.1 --log --with-control
  python plot_results.py mine.csv calvin.csv ben.csv --extras      # also run the other plots below

Writes board_<run>_k<K>_<block>.png.  p is a PERCENT (p=0.1 means the strongest 0.1% of weights).

The other plots live in the extra_plots/ folder (their figures go to plots/extras/), and each can also be run alone:
  extra_plots/plot_compare.py   trained vs random bars, one panel per p
  extra_plots/plot_depth.py     top graphlet types across blocks
  extra_plots/plot_tvd.py       one trained-vs-random distance number per graph (compares runs/models)
  tidy_csv.py                   compact, rounded table of the results (not a plot)
All of them share plot_common.py, which sits next to this file.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_common import base_parser, block_label, pick_block, prepare


def fig_board(d, run, k, block, out, thresh, y, n, log, with_control, rank, ps):
    d = d[d.kind.isin(["trained", "random"] if with_control else ["trained"])]
    if ps:
        d = d[np.isin(d.p.round(6), [round(p, 6) for p in ps])]
    if d.empty:
        print(f"Skipping board plot for {run} k={k}: none of the requested p values are present")
        return
    top = d.groupby("graphlet_id").concentration.max()
    ids = sorted(int(i) for i in top[top > thresh].index)
    if not ids:
        return
    scale = n if y == "count" else 1
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, p in enumerate(sorted(d.p.unique())):
        for kind, style in (("trained", "-"), ("random", "--")):
            s = d[(d.p == p) & (d.kind == kind)].set_index("graphlet_id").concentration
            s = s.reindex(ids) * scale
            if s.isna().all():
                continue
            s = s.where(s > 0)  # zeros become gaps, so a log axis works
            label = f"p={p:g}%" + (f" {kind}" if with_control else "")
            if rank:
                v = s.dropna().sort_values(ascending=False).to_numpy()
                ax.plot(range(1, len(v) + 1), v, style, marker="o", ms=4, color=cmap(i % 10), label=label)
            else:
                ax.plot(range(len(ids)), s.to_numpy(), style, marker="o", ms=4, color=cmap(i % 10), label=label)
    if rank:
        ax.set_xlabel("rank (types sorted by frequency, separately for each curve)")
    else:
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels(ids, fontsize=8)
        ax.set_xlabel("graphlet type")
    ax.set_ylabel("concentration" if y == "concentration" else f"approx. count (concentration x {n:,})")
    if log:
        ax.set_yscale("log")
    ax.set_title(f"{run}  |  k={k}, {block_label(block)}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"board_{run}_k{k}_{block_label(block)}.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--ps", type=float, nargs="+", help="only these p values (percent), e.g. --ps 0.05 0.1")
    ap.add_argument("--y", choices=("concentration", "count"), default="concentration",
                    help="y axis. 'count' = concentration x --n, an APPROXIMATE count (MCMC is bias-corrected)")
    ap.add_argument("--n", type=int, default=1_000_000, help="samples per run, used for --y count")
    ap.add_argument("--log", action="store_true", help="log y axis")
    ap.add_argument("--with-control", action="store_true", help="also draw the random-init curves (dashed)")
    ap.add_argument("--rank", action="store_true", help="x = rank by frequency instead of graphlet id")
    ap.add_argument("--min-conc", type=float, default=1e-3, help="hide types that never exceed this (default 0.001)")
    ap.add_argument("--block", type=int, help="block to plot (default: first block in each run)")
    ap.add_argument("--extras", action="store_true", help="also run the compare, depth and tvd plots")
    ap.add_argument("--top", type=int, default=6, help="(extras) graphlet types to show in compare/depth plots")
    ap.add_argument("--p", type=float, default=0.5, help="(extras) threshold for the depth plots; nearest is used")
    args = ap.parse_args(argv)
    df, out, ks = prepare(args)

    for k in ks:
        for run, dr in df[df.k == k].groupby("run"):
            b = pick_block(dr, args.block)
            if b is not None:
                fig_board(dr[dr.block == b], run, k, b, out, args.min_conc, args.y, args.n,
                          args.log, args.with_control, args.rank, args.ps)

    if args.extras:
        from extra_plots import plot_compare, plot_depth, plot_tvd  # imported only when asked for
        extras = out / "extras"
        extras.mkdir(parents=True, exist_ok=True)
        plot_compare.make_all(df, extras, ks, args.block, args.top, args.min_conc)
        plot_depth.make_all(df, extras, ks, args.p, args.top, args.min_conc)
        plot_tvd.make_all(df, extras, ks, args.p)

    print(f"\nFigures written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())