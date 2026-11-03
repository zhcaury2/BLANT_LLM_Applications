"""Shared helpers for the plot_*.py scripts (not run directly).

Every script reads the blant_results.csv that run_blant.py writes. Expected columns:
  run, control, block, p, k, graphlet_id, concentration
p is a PERCENT everywhere (p=0.1 means the strongest 0.1% of weights, same as build_graph.py --p).
control=True rows are the random-weight control; control=False rows are the trained model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["run", "control", "block", "p", "k", "graphlet_id", "concentration"]
KEY = ["run", "control", "block", "p", "k", "graphlet_id"]


def load(paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            sys.exit(f"{path}: missing columns {missing}. Expected the output of run_blant.py.")
        frames.append(df[REQUIRED])
    df = pd.concat(frames, ignore_index=True)
    df["control"] = df.control.astype(str).str.lower().eq("true")
    df["kind"] = np.where(df.control, "random", "trained")
    df["block"] = df.block.fillna(-1).astype(int)  # -1 = stacked graph (no block number)
    df["p"] = df.p.astype(float)
    # if CSVs overlap (e.g. a file was merged twice), keep one row per key
    return df.drop_duplicates(subset=KEY, keep="last").reset_index(drop=True)


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="one or more blant_results.csv files (merged if several)")
    ap.add_argument("--out", default="plots", help="output folder (default plots/)")
    ap.add_argument("--k", type=int, help="only this graphlet size (default: every k in the file)")
    return ap


def prepare(args):
    df = load(args.csv)
    if args.k and args.k not in set(df.k):
        sys.exit(f"k={args.k} not in the file. Available: {sorted(int(k) for k in df.k.unique())}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ks = [args.k] if args.k else sorted(int(k) for k in df.k.unique())
    return df, out, ks


def block_label(block: int) -> str:
    return "stacked" if block < 0 else f"block{block:02d}"


def pick_block(dr: pd.DataFrame, requested: int | None):
    """The block to plot for one run: the requested one, else the first. None = requested block is missing."""
    blocks = sorted(b for b in dr.block.unique() if b >= 0)
    if requested is None:
        return blocks[0] if blocks else -1
    if requested not in blocks:
        print(f"Skipping a run: block {requested} not present" + (f" (have {blocks[0]}-{blocks[-1]})" if blocks else ""))
        return None
    return requested


def top_ids(d: pd.DataFrame, n: int, thresh: float) -> list[int]:
    m = d.groupby("graphlet_id").concentration.max().sort_values(ascending=False)
    return [int(i) for i in m[m > thresh].index[:n]]


def nearest_p(df: pd.DataFrame, target: float) -> float:
    return min(sorted(df.p.unique()), key=lambda p: abs(p - target))


def col(t: pd.DataFrame, name: str, ids: list[int]) -> pd.Series:
    return t[name] if name in t.columns else pd.Series(0.0, index=ids)


def tvd_table(df: pd.DataFrame) -> pd.DataFrame:
    """Total variation distance between trained and random, per run/k/block/p:
    0.5 * sum |trained - random|.  0 = identical distributions, 1 = completely different."""
    rows = []
    for (run, k, block, p), g in df.groupby(["run", "k", "block", "p"]):
        t = g.pivot_table(index="graphlet_id", columns="kind", values="concentration", aggfunc="mean")
        if not {"trained", "random"} <= set(t.columns):
            continue
        t = t.fillna(0)
        rows.append({"run": run, "k": k, "block": block, "p": p,
                     "tvd": 0.5 * float((t["trained"] - t["random"]).abs().sum())})
    return pd.DataFrame(rows, columns=["run", "k", "block", "p", "tvd"])