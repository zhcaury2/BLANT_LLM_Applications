#!/usr/bin/env python3
"""
threshold_sensitivity.py - do the graphlet results depend on the threshold p?

build_graph.py keeps the strongest p% of each weight matrix, so every result is conditional on p.
This reads the blant_results.csv that run_blant.py writes and, for every (run, block) that was
built at two or more thresholds, asks three questions per graphlet size k:

  A. concentration vs p     do the most common graphlets stay on top as p changes?
                            (trained solid, random-init control dashed, same colour per graphlet)
  B. rank agreement         Spearman correlation of the trained graphlet concentrations between
                            every pair of thresholds (1 = same ordering of graphlet types)
  C. distances vs p         TVD(trained, random) at each p - is the trained-vs-random gap stable? -
                            and TVD(trained at p, trained at --ref-p) - how far the distribution drifts

It also reads each graph's stats.json and plots hub dominance (max degree / mean degree) and
isolated nodes vs p, trained vs random, because the graphlet mix follows the degree structure.

  python threshold_sensitivity.py data/Qwen3.5-4B-Base/graphs/blant_results.csv
  python threshold_sensitivity.py data/Qwen3.5-4B-Base/graphs/blant_results.csv --ref-p 0.5 --top 6

Writes to --out (default data/<model>/threshold_sensitivity/, next to the CSV's graphs/ folder):
  <run>__<block>.png       panels A-C, one row per k
  graph_stats_vs_p.png     hub dominance and isolated nodes vs p
  summary.csv              run, block, k, p, spearman_vs_ref, tvd_vs_random, tvd_vs_ref,
                           top_overlap_vs_ref (shared top-N graphlet types), top1 graphlet
Only numpy, scipy and matplotlib are needed (no pandas).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

# Reference categorical palette, fixed order; text in neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f2f8ff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "font.size": 9, "legend.frameon": False,
})


def load(path: Path):
    """{(run, graph, k): {control: {p: {graphlet_id: concentration}}}}"""
    data = defaultdict(lambda: {False: defaultdict(dict), True: defaultdict(dict)})
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["run"], r["graph"], int(r["k"]))
            data[key][r["control"].lower() == "true"][float(r["p"])][int(r["graphlet_id"])] = float(r["concentration"])
    return data


def vector(d: dict[int, float], ids: list[int]) -> np.ndarray:
    v = np.array([d.get(i, 0.0) for i in ids])
    s = v.sum()
    return v / s if s > 0 else v


def tvd(a: dict, b: dict) -> float:
    ids = sorted(set(a) | set(b))
    return 0.5 * float(np.abs(vector(a, ids) - vector(b, ids)).sum())


def top_n(d: dict, n: int) -> list[int]:
    return [g for g, c in sorted(d.items(), key=lambda x: -x[1])[:n] if c > 0]


def p_label(p: float) -> str:
    return f"{p:g}%"


def fig_run_block(run, graph, per_k, ref_p, top, out: Path, rows: list[dict]):
    ks = sorted(per_k)
    fig, axes = plt.subplots(len(ks), 3, figsize=(14, 3.6 * len(ks)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.3, 1, 1]})
    for row, k in zip(axes, ks):
        trained, random = per_k[k][False], per_k[k][True]
        ps = sorted(trained)
        ref = ref_p if ref_p in trained else ps[len(ps) // 2]

        # A. top graphlets' concentration vs p. "Top" = highest concentration at any p, trained.
        best = defaultdict(float)
        for p in ps:
            for g, c in trained[p].items():
                best[g] = max(best[g], c)
        ids = [g for g, _ in sorted(best.items(), key=lambda x: -x[1])[:top]]
        ax = row[0]
        for i, g in enumerate(ids):
            color = SERIES[i % len(SERIES)]
            y = np.array([trained[p].get(g, 0.0) for p in ps])
            ax.plot(ps, np.where(y > 0, y, np.nan), "-", marker="o", ms=5, color=color, label=f"ID {g}")
            yr = np.array([random.get(p, {}).get(g, 0.0) for p in ps])
            if (yr > 0).any():
                ax.plot(ps, np.where(yr > 0, yr, np.nan), "--", color=color, alpha=0.7, lw=1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ps, [p_label(p) for p in ps])
        ax.minorticks_off()
        ax.set_xlabel("threshold p (strongest % of weights kept)")
        ax.set_ylabel("concentration")
        ax.set_title(f"k={k}: top {len(ids)} graphlets (solid trained, dashed random)", loc="left", fontsize=10)
        ax.legend(fontsize=8, ncol=2, loc="best")

        # B. Spearman rank correlation of trained concentrations between thresholds.
        union = sorted({g for p in ps for g, c in trained[p].items() if c > 0})
        M = np.ones((len(ps), len(ps)))
        for i, a in enumerate(ps):
            for j, b in enumerate(ps):
                if i < j:
                    rho = spearmanr(vector(trained[a], union), vector(trained[b], union)).statistic
                    M[i, j] = M[j, i] = rho
        ax = row[1]
        ax.grid(False)
        lo = min(0.0, float(np.nanmin(M)))
        im = ax.imshow(M, cmap=BLUES, vmin=lo, vmax=1)
        ax.set_xticks(range(len(ps)), [p_label(p) for p in ps])
        ax.set_yticks(range(len(ps)), [p_label(p) for p in ps])
        for i in range(len(ps)):
            for j in range(len(ps)):
                frac = (M[i, j] - lo) / (1 - lo) if 1 > lo else 1
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if frac > 0.55 else INK)
        ax.set_title(f"Spearman ρ between thresholds ({len(union)} graphlet types)", loc="left", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # C. distances vs p.
        ax = row[2]
        t_r = [tvd(trained[p], random[p]) if p in random else np.nan for p in ps]
        t_ref = [tvd(trained[p], trained[ref]) for p in ps]
        ax.plot(ps, t_r, "-", marker="o", ms=5, color=SERIES[0], label="trained vs random (same p)")
        ax.plot(ps, t_ref, "-", marker="s", ms=5, color=SERIES[1], label=f"trained vs trained at p={p_label(ref)}")
        ax.set_xscale("log")
        ax.set_xticks(ps, [p_label(p) for p in ps])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_xlabel("threshold p")
        ax.set_ylabel("total variation distance")
        ax.set_title("distribution distances (0 = identical, 1 = disjoint)", loc="left", fontsize=10)
        ax.legend(fontsize=8, loc="best")

        ref_top = set(top_n(trained[ref], top))
        for i, p in enumerate(ps):
            tp = top_n(trained[p], top)
            rows.append({
                "run": run, "block": graph, "k": k, "p": p,
                "spearman_vs_ref": round(float(M[i, ps.index(ref)]), 4),
                "tvd_vs_random": round(t_r[i], 4) if not np.isnan(t_r[i]) else "",
                "tvd_vs_ref": round(t_ref[i], 4),
                "top_overlap_vs_ref": f"{len(ref_top & set(tp))}/{len(ref_top)}",
                "top1": tp[0] if tp else "",
                "top1_concentration": round(trained[p].get(tp[0], 0.0), 6) if tp else "",
            })

    fig.suptitle(f"Threshold sensitivity: {run}, {graph}", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path = out / f"{run}__{graph}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def fig_graph_stats(graphs_root: Path, runs: dict[str, set[str]], out: Path):
    """Hub dominance and isolated nodes vs p from build_graph.py's stats.json files."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    i, ticks = 0, []
    for run in sorted(runs):
        for graph in sorted(runs[run]):
            color = SERIES[i % len(SERIES)]
            i += 1
            for control, style in ((False, "-"), (True, "--")):
                root = graphs_root / (run + ("__random-init" if control else ""))
                gdir = root / "blocks" / graph if graph.startswith("block") else root / graph
                pts = []
                for sj in gdir.glob("p*/stats.json"):
                    s = json.loads(sj.read_text())
                    pts.append((float(sj.parent.name[1:]), s["max_degree"] / s["mean_degree"], s["isolated_nodes"]))
                if not pts:
                    continue
                pts.sort()
                p, hub, iso = map(np.array, zip(*pts))
                label = f"{run.split('__')[1]} {graph}" + (" random" if control else " trained")
                mk = dict(marker="o", ms=5, color=color, label=label,
                          markerfacecolor="white" if control else color)
                a1.plot(p, hub, style, **mk)
                a2.plot(p, np.where(iso > 0, iso, np.nan), style, **mk)
                ticks = p
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ticks, [p_label(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("threshold p (strongest % of weights kept)")
        ax.legend(fontsize=8)
    a1.set_ylabel("max degree / mean degree")
    a1.set_title("hub dominance (solid trained, hollow/dashed random)", loc="left", fontsize=10)
    a2.set_ylabel("isolated nodes (0 not shown)")
    a2.set_title("isolated nodes (solid trained, hollow/dashed random)", loc="left", fontsize=10)
    fig.tight_layout()
    path = out / "graph_stats_vs_p.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="blant_results.csv from run_blant.py")
    ap.add_argument("--graphs", type=Path, help="build_graph.py output root, for stats.json (default: the CSV's folder)")
    ap.add_argument("--out", type=Path, help="default data/<model>/threshold_sensitivity")
    ap.add_argument("--ref-p", type=float, default=0.5, help="reference threshold (default 0.5, the one used elsewhere)")
    ap.add_argument("--top", type=int, default=6, help="graphlets per panel A and for top-N overlap (max 8 colours)")
    args = ap.parse_args()
    args.top = min(args.top, len(SERIES))
    args.graphs = args.graphs or args.csv.parent
    if args.out is None:
        base = args.csv.parent.parent if args.csv.parent.name == "graphs" else Path("data")
        args.out = base / "threshold_sensitivity"
    args.out.mkdir(parents=True, exist_ok=True)

    data = load(args.csv)
    swept = defaultdict(dict)  # (run, graph) -> {k: {control: {p: counts}}}
    for (run, graph, k), d in data.items():
        if len(d[False]) >= 2:
            swept[(run, graph)][k] = d
    if not swept:
        raise SystemExit("No (run, block) has two or more thresholds in the CSV; build with several --p values.")

    rows: list[dict] = []
    for (run, graph), per_k in sorted(swept.items()):
        fig_run_block(run, graph, per_k, args.ref_p, args.top, args.out, rows)

    runs = defaultdict(set)
    for run, graph in swept:
        runs[run].add(graph)
    fig_graph_stats(args.graphs, runs, args.out)

    path = args.out / "summary.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
