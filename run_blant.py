#!/usr/bin/env python3
"""
run_blant.py - run BLANT on every graph that build_graph.py made, and collect the results.

Runs on Linux, macOS or WSL (BLANT itself doesn't run on plain Windows). Uses only the Python
standard library, so no venv is needed here.

For every  .../<run>/blocks/blockNN/p<P>/graph.el  (and stacked_*/p<P>/graph.el) under --graphs:
    blant -k K -s MCMC -F c -n N -r SEED graph.el   >  blant_k<K>.txt     (next to graph.el)
Then all results go into one table, <graphs>/blant_results.csv (one model's graphs/ folder, see layout.py):
    run, control, graph, block, p, k, graphlet_id, concentration

Examples:
  # every block, trained + control, graphlet sizes 5, 6 and 7
  python3 run_blant.py --graphs data/Qwen3.5-4B-Base/graphs --blant external/BLANT/blant -k 5 6 7

  # just the threshold sweep on block 0
  python3 run_blant.py --graphs data/Qwen3.5-4B-Base/graphs --only block00 -k 5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

GRAPH_PATH = re.compile(r"(?:blocks/block(?P<block>\d+)|(?P<stacked>stacked_[^/]+))/p(?P<p>[\d.]+)/graph\.el$")


def unlimited_stack() -> None:
    """BLANT's README says to run with 'ulimit -s unlimited'. This does that for the child process."""
    try:
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_STACK)
        resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
    except (ImportError, ValueError, OSError):
        pass  # not fatal; BLANT usually works without it on small graphs


def blant_commit(blant: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(blant.parent), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def run_one(blant: Path, graph: Path, k: int, args) -> Path:
    out = graph.parent / f"blant_k{k}.txt"
    if out.exists() and not args.force:
        return out
    cmd = [str(blant), "-k", str(k), "-s", args.method, "-F", "c", "-n", str(args.n), "-r", str(args.seed), str(graph)]
    start = time.time()
    # BLANT looks for its lookup tables (canon_maps/) in the current folder unless BLANT_DIR says
    # where they are, so set it; that way BLANT works no matter where you run this script from.
    env = {**os.environ, "BLANT_DIR": str(blant.parent)}
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, preexec_fn=unlimited_stack)
    if result.returncode != 0:
        raise SystemExit(f"BLANT failed on {graph} (k={k}):\n{result.stderr.strip()[-2000:]}")
    out.write_text(result.stdout)
    (graph.parent / f"blant_k{k}.cmd.json").write_text(json.dumps({
        "command": cmd, "seconds": round(time.time() - start, 2), "blant_commit": args.commit,
    }, indent=2))
    print(f"  k={k}  {time.time() - start:6.1f}s  {graph}", flush=True)
    return out


def parse_output(path: Path) -> list[tuple[int, float]]:
    """BLANT -mf output: one line per graphlet type, '<concentration> <graphlet id>'."""
    rows = []
    for line in path.read_text().split("\n"):
        parts = line.split()
        if len(parts) == 2:
            rows.append((int(parts[1]), float(parts[0])))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graphs", required=True,
                    help="one model's graphs folder, e.g. data/Qwen3.5-4B-Base/graphs")
    ap.add_argument("--blant", default="external/BLANT/blant", help="path to the blant program")
    ap.add_argument("-k", type=int, nargs="+", default=[5], help="graphlet sizes, 3-7 (8 needs the k=8 tables)")
    ap.add_argument("-n", type=int, default=1_000_000, help="number of samples per run (default 1,000,000)")
    ap.add_argument("--method", default="MCMC", help="sampling method (default MCMC; keep it the same everywhere)")
    ap.add_argument("--seed", type=int, default=1, help="BLANT random seed, so reruns give identical results")
    ap.add_argument("--only", help="only graphs whose path contains this text, e.g. block00 or p0.5")
    ap.add_argument("--force", action="store_true", help="rerun even if a result file already exists")
    args = ap.parse_args(argv)

    blant = Path(args.blant).expanduser().resolve()
    if not blant.is_file():
        raise SystemExit(f"Can't find blant at {blant}. Build it first, or pass --blant /path/to/blant")
    if not (blant.parent / "canon_maps").is_dir():
        raise SystemExit(f"{blant.parent}/canon_maps is missing. Finish the BLANT build (PAUSE=0 NO8=1 make base)")
    args.commit = blant_commit(blant)

    root = Path(args.graphs)
    graphs = sorted(g for g in root.rglob("graph.el") if not args.only or args.only in str(g))
    if not graphs:
        raise SystemExit(f"No graph.el files under {root}" + (f" matching '{args.only}'" if args.only else ""))
    print(f"{len(graphs)} graphs x k={args.k}, n={args.n:,}, method={args.method}, BLANT {args.commit or '(unknown commit)'}")

    table = []
    for graph in graphs:
        m = GRAPH_PATH.search(graph.as_posix())
        if not m:
            print(f"  skipping (unexpected folder layout): {graph}")
            continue
        # <run>/blocks/blockNN/pP/graph.el  or  <run>/stacked_bAA-BB/pP/graph.el
        run_dir = graph.parents[3] if m["block"] else graph.parents[2]
        for k in args.k:
            out = run_one(blant, graph, k, args)
            for graphlet_id, conc in parse_output(out):
                table.append({
                    "run": run_dir.name.replace("__random-init", ""),
                    "control": "random-init" in run_dir.name,
                    "graph": m["stacked"] or f"block{int(m['block']):02d}",
                    "block": int(m["block"]) if m["block"] else "",
                    "p": float(m["p"]),
                    "k": k,
                    "graphlet_id": graphlet_id,
                    "concentration": conc,
                })

    csv_path = root / "blant_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"\nWrote {len(table):,} rows to {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())