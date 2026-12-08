#!/usr/bin/env python3
"""
compare_read_edges.py - compare the graphlets of each block's R_in -> hidden ("read") layer.

For every block made by build_graph.py, keep only the read edges (R_in -- H; the H -- R_out
write edges are dropped) and run
    blant -k K -mf -F a -s MCMC -n N -r SEED read.el      (estimated graphlet counts)
Then draw one figure:
    left   block i vs block j similarity, 1 - TVD of the graphlet concentrations
           (concentration = count / total count of the block)
    right  estimated count of each graphlet type, per block

BLANT runs directly on Linux / macOS. On Windows it runs inside WSL (--wsl-distro).

Examples:
  python3 compare_read_edges.py --graphs data/Qwen3.5-4B-Base/graphs/Qwen__Qwen3.5-4B-Base__gate-combined \
      --blant ~/BLANT/blant --p 0.5

  # Windows, BLANT built inside WSL (give the blant path as WSL sees it)
  python compare_read_edges.py --graphs data/Qwen3.5-4B-Base/graphs/Qwen__Qwen3.5-4B-Base__gate-combined \
      --blant /home/<you>/BLANT/blant --wsl-distro Ubuntu
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path, PurePosixPath, PureWindowsPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import layout


def residual_width(block_dir: Path) -> int:
    rows = (block_dir / "nodes.tsv").read_text().splitlines()[1:]
    return sum("\tresidual_in\t" in r for r in rows)


def extract_read(graph_el: Path, d: int, out: Path) -> None:
    """Keep only edges with one end in R_in (ids 0..d-1)."""
    e = np.loadtxt(graph_el, dtype=np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, e[e.min(1) < d], fmt="%d")


def wsl_path(p: Path) -> str:
    w = PureWindowsPath(p.resolve())
    return f"/mnt/{w.drive[0].lower()}/" + "/".join(w.parts[1:])


def run_blant(args, graph: Path, out: Path) -> None:
    if out.exists() and not args.force:
        return
    blant_dir = str(PurePosixPath(args.blant).parent)
    opts = ["-k", str(args.k), "-mf", "-F", "a", "-s", "MCMC", "-n", str(args.n), "-r", str(args.seed)]
    if args.wsl_distro:
        cmd = ["wsl", "-d", args.wsl_distro, "--", "env", f"BLANT_DIR={blant_dir}", args.blant, *opts, wsl_path(graph)]
        env = None
    else:
        cmd = [args.blant, *opts, str(graph)]
        env = {**os.environ, "BLANT_DIR": blant_dir}
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit(f"BLANT failed on {graph}:\n{r.stderr[-2000:]}")
    out.write_bytes(r.stdout.encode())  # keep '\n' line endings on Windows too


def load_counts(path: Path) -> dict[int, float]:
    """BLANT -mf output: '<count> <graphlet id>' per line."""
    return {int(g): float(c) for c, g in (l.split() for l in path.read_text().splitlines() if len(l.split()) == 2)}


def plot(blocks: list[int], ids: list[int], counts: np.ndarray, out: Path, title: str, top: int) -> None:
    conc = counts / counts.sum(1, keepdims=True)
    sim = 1 - 0.5 * np.abs(conc[:, None, :] - conc[None, :, :]).sum(2)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(22, 7), gridspec_kw={"width_ratios": [1, 2]})
    im = a1.imshow(sim, cmap="viridis", vmin=sim.min(), vmax=1)
    fig.colorbar(im, ax=a1, label="graphlet similarity (1 - TVD)", fraction=0.046)
    a1.set(title="R_in -> hidden graphlets: block i vs block j", xlabel="block j", ylabel="block i")

    # Bars: only the `top` most common graphlet types (the heatmap above uses all of them).
    shown = np.argsort(counts.sum(0))[::-1][:top]
    x = np.arange(len(blocks))
    w = 0.8 / len(shown)
    for s, g in enumerate(shown):
        a2.bar(x + (s - (len(shown) - 1) / 2) * w, counts[:, g], w, label=f"graphlet {ids[g]}")
    which = f"top {len(shown)} of {len(ids)} graphlet types" if len(shown) < len(ids) else f"all {len(ids)} graphlet types"
    a2.set(yscale="log", xticks=x, xticklabels=blocks, xlim=(-0.6, len(blocks) - 0.4), xlabel="block",
           ylabel="estimated count (BLANT -F a)", title=f"Graphlet counts per block ({which})")
    a2.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graphs", type=Path, required=True, help="one build_graph.py run folder (contains blocks/)")
    ap.add_argument("--blant", default="external/BLANT/blant", help="path to blant (inside WSL if --wsl-distro)")
    ap.add_argument("--wsl-distro", help="Windows only: run BLANT inside this WSL distro, e.g. Ubuntu")
    ap.add_argument("--p", type=float, default=0.5, help="which threshold folder to use (default 0.5)")
    ap.add_argument("-k", type=int, default=5, help="graphlet size (default 5)")
    ap.add_argument("-n", type=int, default=5_000_000, help="BLANT samples per block (default 5,000,000)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--work", type=Path,
                    help="where read subgraphs and BLANT outputs go (default data/<model>/read_compare/read_graphs)")
    ap.add_argument("--out", type=Path,
                    help="figure path (default data/<model>/read_compare/<run>__graphlet_counts_k<K>.png)")
    ap.add_argument("--top", type=int, default=10, help="bar chart shows this many most common graphlet types (default 10)")
    ap.add_argument("--force", action="store_true", help="rerun BLANT even if its output exists")
    args = ap.parse_args()
    results = layout.model_dir_for_graphs(args.graphs) / "read_compare"
    args.work = args.work or results / "read_graphs"
    if args.wsl_distro is None and not Path(args.blant).expanduser().is_file():
        raise SystemExit(f"Can't find blant at {args.blant}. Pass --blant (and --wsl-distro on Windows).")
    if args.wsl_distro is None:
        args.blant = str(Path(args.blant).expanduser().resolve())

    block_dirs = sorted((args.graphs / "blocks").glob("block*"))
    if not block_dirs:
        raise SystemExit(f"No blocks/blockNN folders in {args.graphs}")
    d = residual_width(block_dirs[0])
    work = args.work / args.graphs.name

    blocks, per_block = [], []
    for b in block_dirs:
        read_el = work / b.name / "read.el"
        if args.force or not read_el.exists():
            extract_read(b / f"p{args.p:g}" / "graph.el", d, read_el)
        out = read_el.parent / f"count_k{args.k}.txt"
        run_blant(args, read_el, out)
        blocks.append(int(b.name[5:]))
        per_block.append(load_counts(out))
        print(f"  {b.name} done", flush=True)

    ids = sorted(g for g in set().union(*per_block) if any(c.get(g, 0) > 0 for c in per_block))
    counts = np.array([[c.get(g, 0.0) for g in ids] for c in per_block])
    out = args.out or results / f"{args.graphs.name}__graphlet_counts_k{args.k}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(blocks, ids, counts, out, f"{args.graphs.name}  p={args.p:g}%  k={args.k}", args.top)
    print(f"Saved {out.resolve()}")


if __name__ == "__main__":
    main()
