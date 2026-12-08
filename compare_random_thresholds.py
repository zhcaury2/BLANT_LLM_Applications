#!/usr/bin/env python3
"""
compare_random_thresholds.py - how well does each random-graph model fit the LLM block as the
threshold p changes?

compare_random.py fits ER-DD / GEO / GEO-GD (or whichever --models) to ONE threshold. Run it once
per threshold into the same --work folder, then this script lines the runs up:

  for p in 0.1 0.25 0.5 1 2 5; do
    python compare_random.py --graphs data/Qwen3.5-4B-Base/graphs/Qwen__Qwen3.5-4B-Base__gate-combined \
        --blant <wsl path to blant> --wsl-distro Ubuntu --p $p --blocks 0 --show 0 \
        --work data/Qwen3.5-4B-Base/random_threshold_sweep
  done
  python compare_random_thresholds.py data/Qwen3.5-4B-Base/random_threshold_sweep/Qwen__Qwen3.5-4B-Base__gate-combined

(Use a separate --work folder: compare_random.py rewrites <layer>_p<P>/ for the blocks it is given,
so a --blocks 0 run into data/<model>/random_compare would replace your all-block results.)

Figures (in the run folder, under thresholds_<layer>_block<B>/):
  measures_vs_p.png       GK and RGFD for each graphlet size k>=5 present (computed here from
                          graphlets.csv, so k=6 is included), plus GDDA and GCD from measures.csv,
                          against p; mean +- std over the model samples
  ratios_vs_p_k345.png    one heatmap per model: rows = directed graphlets (k=3,4,5), columns = p,
                          colour = mean log10(model / LLM) relative frequency within its size k
                          (0 = the model matches the LLM; blue = model has too few, orange = too many)
  ratios_vs_p_k6.png      the same for directed k=6 (only with compare_random.py --ratio-k ... 6)
  --prec P reads the compare_random.py --precision P runs and writes to thresholds_..._prec<P>/
  best_model.csv          per p and measure, the closest model and its score
  ratios.csv              the numbers behind ratios_vs_p.png
Only numpy and matplotlib are needed.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Reference palette: categorical slots in fixed order; text in neutral inks; diverging blue <-> orange.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#1757ac", "#519ced", "#cce3fd", "#efefef", "#fdd9c4", "#f6905c", "#c4521a"])

plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "font.size": 9, "legend.frameon": False,
})

HIGHER_IS_CLOSER = {"GK": True, "RGFD": False, "GDDA": True, "GCD": False}
NOTES = {"GK": "cosine of graphlet counts, higher = closer", "RGFD": "lower = closer",
         "GDDA": "k≤4 orbits, higher = closer", "GCD": "k≤4 orbits, lower = closer"}


def p_label(p: float) -> str:
    return f"{p:g}%"


def find_runs(run_dir: Path, layer: str, prec: str | None) -> dict[float, Path]:
    runs = {}
    suffix = f"_prec{re.escape(prec)}" if prec else ""
    for d in run_dir.iterdir():
        m = re.fullmatch(rf"{layer}_p([0-9.]+){suffix}", d.name)  # exact: -n runs and _prec runs stay apart
        if m and (d / "measures.csv").exists() and (d / "graphlets.csv").exists():
            runs[float(m.group(1))] = d
    return dict(sorted(runs.items()))


def load_measures(path: Path, block: int):
    """{measure: {model: [values over samples]}}"""
    out = defaultdict(lambda: defaultdict(list))
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["block"]) == block:
                out[r["measure"]][r["model"]].append(float(r["value"]))
    return out


def load_graphlets(path: Path, block: int):
    """{model: array (samples x keys)}, key order"""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    keys = [c for c in rows[0] if c not in ("block", "model", "sample")]
    out = defaultdict(list)
    for r in rows:
        if int(r["block"]) == block:
            out[r["model"]].append([float(r[k]) if r[k] else 0.0 for k in keys])
    return {m: np.array(v) for m, v in out.items()}, keys


def load_key(run: Path) -> dict[str, tuple[int, str]]:
    """graphlets.csv column -> (k, readable name) from compare_random.py's graphlet_ids.csv"""
    key = {}
    with (run / "graphlet_ids.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key[r["key"]] = (int(r["k"]), r["graphlet"])
    return key


def rel_within_k(counts: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """each graphlet's share among graphlets of its own size, row by row"""
    out = np.zeros_like(counts, dtype=float)
    for k in np.unique(ks):
        cols = ks == k
        tot = counts[:, cols].sum(1, keepdims=True)
        out[:, cols] = np.divide(counts[:, cols], tot, out=np.zeros_like(counts[:, cols]), where=tot > 0)
    return out


def gk(x: np.ndarray, y: np.ndarray) -> float:
    """compare_random.py's GK: cosine similarity of the count vectors"""
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def rgfd(x: np.ndarray, y: np.ndarray) -> float:
    """compare_random.py's RGFD: counts floored at 1, then sum |log10 F(G) - log10 F(H)|"""
    fa, fb = np.maximum(x, 1), np.maximum(y, 1)
    return float(np.abs(np.log10(fa / fa.sum()) - np.log10(fb / fb.sum())).sum())


def add_size_measures(ps, M, G, key_info, models, sizes):
    """GK and RGFD per graphlet size, from graphlets.csv (measures.csv has them only for --k)."""
    names = []
    for k in sizes:
        for name, fn in (("GK", gk), ("RGFD", rgfd)):
            label = f"{name} k={k}"
            names.append(label)
            for p in ps:
                graphs, keys = G[p]
                cols = [j for j, key in enumerate(keys) if key_info[key][0] == k]
                llm = graphs["LLM"][0, cols]
                M[p][label] = {m: [fn(llm, row[cols]) for row in graphs[m]] for m in models if m in graphs}
    return names


def fig_measures(ps, M, models, out: Path, title: str, best_rows: list[dict], names: list[str]):
    ncols = 2
    nrows = -(-len(names) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.9 * nrows), squeeze=False)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    for ax, name in zip(axes.ravel(), names):
        base = name.split()[0]
        for i, m in enumerate(models):
            vals = [np.array(M[p][name].get(m, [np.nan])) for p in ps]
            mean = np.array([v.mean() for v in vals])
            std = np.array([v.std() for v in vals])
            c = SERIES[i]
            ax.plot(ps, mean, "-", marker="o", ms=6, color=c, label=m)
            ax.fill_between(ps, mean - std, mean + std, color=c, alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(ps, [p_label(p) for p in ps])
        ax.minorticks_off()
        ax.set_xlabel("threshold p (strongest % of weights kept)")
        ax.set_ylabel(name)
        note = NOTES[base] if base in ("GDDA", "GCD") else ("higher = closer" if HIGHER_IS_CLOSER[base] else "lower = closer")
        ax.set_title(f"{name} ({note})", loc="left", fontsize=10)
        ax.legend(fontsize=8)
        for p in ps:
            scores = {m: float(np.mean(M[p][name][m])) for m in models if m in M[p][name]}
            if scores:
                pick = (max if HIGHER_IS_CLOSER[base] else min)(scores, key=scores.get)
                best_rows.append({"p": p, "measure": name, "best_model": pick, "score": round(scores[pick], 4),
                                  **{f"{m}": round(v, 4) for m, v in scores.items()}})
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def fig_ratios(ps, G, keys, key_info, models, out: Path, title: str, ratio_rows: list[dict], clip: float,
               sizes: tuple[int, ...]):
    ks = np.array([key_info[k][0] for k in keys])
    order = [j for j in np.argsort(ks, kind="stable") if ks[j] in sizes]

    def label(j):
        k, g = key_info[keys[j]]
        return f"k={k}  {g}" if k <= 5 else f"k=6 ID {keys[j][3:]}  ({g})"
    names = [label(j) for j in order]
    R = {}  # model -> (graphlets x ps) mean log10 ratio
    for m in models:
        mat = np.full((len(keys), len(ps)), np.nan)
        for c, p in enumerate(ps):
            graphs, _ = G[p]
            if m not in graphs or "LLM" not in graphs:
                continue
            llm = rel_within_k(graphs["LLM"], ks)[0]
            mod = rel_within_k(graphs[m], ks)
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log10(mod / llm)          # samples x keys; +-inf where one side is 0
            lr = np.clip(lr, -clip, clip)         # a missing graphlet shows as the end of the scale
            lr[:, llm == 0] = np.nan              # no ratio for graphlets the LLM lacks
            mat[:, c] = np.nanmean(lr, 0)
            for j in order:
                ratio_rows.append({"p": p, "model": m, "k": int(ks[j]), "graphlet": key_info[keys[j]][1],
                                   "llm_rel_freq": float(llm[j]), "model_rel_freq": float(mod[:, j].mean()),
                                   "log10_ratio": round(float(mat[j, c]), 4) if not np.isnan(mat[j, c]) else ""})
        R[m] = mat[order]

    wide = max(map(len, names)) > 30
    fig, axes = plt.subplots(1, len(models), figsize=((5 if wide else 3.2) + 1.0 * len(ps) * len(models),
                                                      0.36 * len(order) + 2),
                             squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        ax.grid(False)
        im = ax.imshow(R[m], cmap=DIVERGING, vmin=-clip, vmax=clip, aspect="auto")
        ax.set_xticks(range(len(ps)), [p_label(p) for p in ps])
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("threshold p")
        ax.set_title(m, loc="left", fontsize=11)
        for i in range(R[m].shape[0]):
            for j in range(R[m].shape[1]):
                v = R[m][i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if abs(v) > 0.6 * clip else INK)
        for b in np.flatnonzero(np.diff(ks[order])) + 0.5:  # separators between sizes
            ax.axhline(b, color="#ffffff", lw=2)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label(f"log10(model / LLM) relative frequency (clipped at ±{clip:g})")
    fig.suptitle(title + "\nblue = model has too few of this graphlet, orange = too many, grey = matches",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="compare_random.py output for one model, e.g. "
                                           "data/Qwen3.5-4B-Base/random_threshold_sweep/Qwen__Qwen3.5-4B-Base__gate-combined")
    ap.add_argument("--layer", choices=("read", "write"), default="read")
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--clip", type=float, default=3.0, help="colour scale limit for log10 ratios (default 3)")
    ap.add_argument("--prec", help="use the compare_random.py --precision P runs (<layer>_p<X>_prec<P>/)")
    args = ap.parse_args()

    runs = find_runs(args.run, args.layer, args.prec)
    if len(runs) < 2:
        raise SystemExit(f"Need {args.layer}_p<P>/ results for 2+ thresholds in {args.run}; found {list(runs)}")
    M = {p: load_measures(d / "measures.csv", args.block) for p, d in runs.items()}
    G = {p: load_graphlets(d / "graphlets.csv", args.block) for p, d in runs.items()}
    ps = [p for p in runs if M[p] and G[p][0]]
    if len(ps) < 2:
        raise SystemExit(f"Block {args.block} is present at fewer than 2 thresholds.")
    keys = G[ps[0]][1]
    key_info = load_key(runs[ps[0]])
    keys = [k for k in keys if k in key_info]
    G = {p: ({m: a[:, [G[p][1].index(k) for k in keys]] for m, a in G[p][0].items()}, keys) for p in ps}
    models = [m for m in dict.fromkeys(m for p in ps for m in G[p][0]) if m != "LLM"]

    out = args.run / (f"thresholds_{args.layer}_block{args.block:02d}" + (f"_prec{args.prec}" if args.prec else ""))
    out.mkdir(parents=True, exist_ok=True)
    name = args.run.name.split("__")[1] if "__" in args.run.name else args.run.name
    title = f"{name}, block {args.block} {args.layer} layer: random models vs LLM across thresholds"

    if args.prec:
        title += f" (BLANT -p {args.prec})"
    all_sizes = sorted({key_info[k][0] for k in keys})
    big = [k for k in all_sizes if k >= 5]
    names = add_size_measures(ps, M, G, key_info, models, big) + ["GDDA", "GCD"]
    best, ratios = [], []
    fig_measures(ps, M, models, out / "measures_vs_p.png", title, best, names)
    groups = [tuple(k for k in all_sizes if k <= 5)] + [(k,) for k in all_sizes if k > 5]
    for sz in groups:
        tag = "".join(map(str, sz))
        fig_ratios(ps, G, keys, key_info, models, out / f"ratios_vs_p_k{tag}.png", title, ratios, args.clip, sz)
    write_csv(out / "best_model.csv", best)
    write_csv(out / "ratios.csv", ratios)


if __name__ == "__main__":
    main()
