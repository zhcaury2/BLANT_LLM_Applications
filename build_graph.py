#!/usr/bin/env python3
"""
build_graph.py - turn a Qwen model's MLP weights into binary edge lists for BLANT.

Built for Qwen3.5 (e.g. Qwen/Qwen3.5-4B-Base). Also works on Qwen2.5 / Qwen3 dense models,
which use the same gated MLP. Each block's MLP becomes a 3-layer graph:

    residual in (d)  --gate_proj + up_proj-->  MLP hidden (ff)  --down_proj-->  residual out (d)

Every weight is a possible edge. For each matrix we keep the strongest top-p% and write them
as undirected, unweighted edges ("id id" per line), which is what BLANT reads.

Examples:
  # 1. Look before you build: number of blocks, shapes, config check
  python build_graph.py --list

  # 2. Threshold sweep on one block, plus the random-init control
  python build_graph.py --blocks 0 --p 0.1 0.25 0.5 1 2 5 --control

  # 3. Every block at the chosen threshold
  python build_graph.py --p 0.5 --control

  # 4. Five blocks spread evenly through the model (relative depth 0 to 1)
  python build_graph.py --depths 0 0.25 0.5 0.75 1 --p 0.5

  # 5. The whole model chained into one graph (residual out of block L = residual in of L+1)
  python build_graph.py --mode stacked --p 0.5

  # A different Qwen size, or a local folder of weights
  python build_graph.py --model Qwen/Qwen3.5-0.8B-Base --list
  python build_graph.py --model ~/models/qwen3.5-4b --list

Output (under --out, default data/<model>/graphs, e.g. data/Qwen3.5-4B-Base/graphs; see layout.py):
  <model>__gate-<rule>[__random-init]/
      meta.json
      blocks/block07/nodes.tsv          integer id -> readable name (e.g. "H.512")
      blocks/block07/p0.5/graph.el      the edge list to give BLANT
      blocks/block07/p0.5/stats.json    edges, mean degree, isolated nodes, largest component
      stacked_b00-35/...                same files for --mode stacked
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import layout

SCRIPT_VERSION = "0.2.0-qwen"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B-Base"

# Qwen's MLP weight names. Qwen3.5 (multimodal) uses "model.language_model.layers.N.mlp.";
# Qwen2.5 / Qwen3 use "model.layers.N.mlp.". The pattern accepts either.
MLP_PATTERN = re.compile(r"^(?P<prefix>(?:.*\.)?layers\.(?P<block>\d+)\.mlp\.)up_proj\.weight$")
GATE, UP, DOWN = "gate_proj.weight", "up_proj.weight", "down_proj.weight"

# Skip anything that isn't the language model's main stack: the vision encoder, and the
# multi-token-prediction head ("mtp.layers.0.mlp..."), which would otherwise collide with block 0.
EXCLUDE_SUBSTRINGS = ("visual", "vision", "mtp")


# ----------------------------------------------------------------------------------------
# Getting the weights
# ----------------------------------------------------------------------------------------
def resolve_model(model: str, revision: str) -> Path:
    """Return a local folder holding the model's files, downloading from Hugging Face if needed."""
    local = Path(model).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download  # only needed for downloads

    print(f"Downloading {model}@{revision} (configs + safetensors only)...")
    return Path(snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.safetensors"]))


class Weights:
    """Reads one tensor at a time, so the full model never has to fit in RAM."""

    def __init__(self, model_dir: Path):
        files = sorted(model_dir.glob("*.safetensors"))
        if not files:
            raise SystemExit(f"No .safetensors files in {model_dir}")
        self.key_to_file: dict[str, Path] = {}
        for f in files:
            with safe_open(f, framework="pt") as st:
                for k in st.keys():
                    self.key_to_file[k] = f

    def keys(self) -> list[str]:
        return list(self.key_to_file)

    def shape(self, key: str) -> tuple[int, ...]:
        with safe_open(self.key_to_file[key], framework="pt") as st:
            return tuple(st.get_slice(key).get_shape())

    def get(self, key: str) -> torch.Tensor:
        with safe_open(self.key_to_file[key], framework="pt") as st:
            t = st.get_tensor(key)
        if not t.is_floating_point() or t.element_size() == 1:
            raise SystemExit(
                f"{key} is stored as {t.dtype}, which looks quantized (FP8/INT8/4-bit). "
                "Quantization rounds the weights and changes which edges survive the threshold. "
                "Use the original Qwen repo (BF16) instead."
            )
        return t.float()


def read_config(model_dir: Path) -> dict:
    """The language-model part of config.json (Qwen3.5 nests it under text_config)."""
    path = model_dir / "config.json"
    if not path.exists():
        return {}
    cfg = json.loads(path.read_text())
    text = cfg.get("text_config", {})
    return {**cfg, **text, "model_type": text.get("model_type") or cfg.get("model_type")}


# ----------------------------------------------------------------------------------------
# Finding the MLP blocks
# ----------------------------------------------------------------------------------------
def find_blocks(keys: list[str]) -> tuple[dict[int, str], int]:
    """Map block number -> the name prefix of that block's MLP weights."""
    lm_keys = [k for k in keys if not any(s in k for s in EXCLUDE_SUBSTRINGS)]
    skipped = len(keys) - len(lm_keys)

    if any(".mlp.experts." in k for k in lm_keys):
        raise SystemExit(
            "This is a mixture-of-experts Qwen (e.g. a ...-A3B model): each block has many expert "
            "MLPs, which this script doesn't handle. Use a dense model like Qwen3.5-4B-Base."
        )

    prefixes: dict[int, str] = {}
    for k in lm_keys:
        m = MLP_PATTERN.match(k)
        if not m:
            continue
        block = int(m["block"])
        if block in prefixes:
            raise SystemExit(
                f"Two MLPs claim block {block}:\n  {prefixes[block]}\n  {m['prefix']}\n"
                "Add the extra one's distinguishing word to EXCLUDE_SUBSTRINGS."
            )
        prefixes[block] = m["prefix"]

    if not prefixes:
        found = "\n  ".join(k for k in lm_keys if "mlp" in k)[:1500] or "(none)"
        raise SystemExit(f"No Qwen MLP weights (…layers.N.mlp.up_proj.weight) found. MLP-like names:\n  {found}")
    return dict(sorted(prefixes.items())), skipped


def select_blocks(available: list[int], blocks_spec: str, depths: list[float] | None) -> list[int]:
    if depths:
        if any(not 0.0 <= r <= 1.0 for r in depths):
            raise SystemExit("--depths values must be between 0 and 1")
        n = len(available)
        return sorted({available[round(r * (n - 1))] for r in depths})
    if blocks_spec == "all":
        return list(available)

    wanted: set[int] = set()
    for part in blocks_spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            wanted.update(range(int(lo), int(hi) + 1))
        elif part:
            wanted.add(int(part))
    missing = sorted(wanted - set(available))
    if missing:
        raise SystemExit(f"Blocks {missing} don't exist. Available: {available[0]}-{available[-1]}")
    return sorted(wanted)


# ----------------------------------------------------------------------------------------
# Weights -> scores -> edges
# ----------------------------------------------------------------------------------------
def load_block(w: Weights, prefix: str):
    """Load one block's MLP. Qwen stores them like torch.nn.Linear, as (out, in), so we
    transpose: gate/up become (d, ff) = residual -> hidden, down becomes (ff, d)."""
    gate, up, down = (w.get(prefix + name).T for name in (GATE, UP, DOWN))
    d, ff = up.shape
    if gate.shape != (d, ff) or down.shape != (ff, d):
        raise SystemExit(
            f"{prefix}: unexpected shapes gate={tuple(gate.shape)} up={tuple(up.shape)} down={tuple(down.shape)}"
        )
    return gate, up, down


def randomize_like(t: torch.Tensor, seed: int, block: int, name: str) -> torch.Tensor:
    """Random-init control: Gaussian noise with the same shape and spread as the real matrix.
    Seeded per (seed, block, matrix), so every run gives the identical control."""
    gen = torch.Generator().manual_seed(zlib.crc32(f"{seed}:{block}:{name}".encode()))
    return torch.randn(t.shape, generator=gen) * t.std()


def read_score(gate: torch.Tensor, up: torch.Tensor, rule: str) -> torch.Tensor:
    """How strongly each residual dim (row) feeds each hidden neuron (column)."""
    if rule == "up":
        return up.abs()
    if rule == "gate":
        return gate.abs()
    # "combined": an edge should matter for BOTH whether the neuron fires (gate) and what it
    # passes on (up). Divide each by its spread so neither dominates, then take the geometric mean.
    return torch.sqrt((gate.abs() / gate.std()) * (up.abs() / up.std()))


def edges_for_percents(score: torch.Tensor, percents: list[float]) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Top-p% entries of `score` for each p, as (row, col) index arrays.
    One sorted topk at the largest p covers every smaller p (they're prefixes of it)."""
    flat = score.reshape(-1)
    k_for = {p: max(1, round(flat.numel() * p / 100.0)) for p in percents}
    idx = torch.topk(flat, max(k_for.values()), sorted=True).indices.numpy()
    rows, cols = np.divmod(idx, score.shape[1])
    return {p: (rows[:k], cols[:k]) for p, k in k_for.items()}


def to_edge_array(read_rc, write_rc, off_in: int, off_h: int, off_out: int) -> np.ndarray:
    """Shift local (row, col) indices into global node ids; return an (E, 2) array."""
    r_rows, r_cols = read_rc   # residual-in dim, hidden neuron
    w_rows, w_cols = write_rc  # hidden neuron, residual-out dim
    reads = np.stack([off_in + r_rows, off_h + r_cols], axis=1)
    writes = np.stack([off_h + w_rows, off_out + w_cols], axis=1)
    return np.concatenate([reads, writes]).astype(np.int64)


# ----------------------------------------------------------------------------------------
# Checks and output
# ----------------------------------------------------------------------------------------
def check_and_stats(edges: np.ndarray, n_nodes: int) -> dict:
    """Sanity-check the graph, then report the numbers the threshold sweep needs."""
    a, b = edges[:, 0], edges[:, 1]
    if (a == b).any():
        raise RuntimeError("self-loop found - node id offsets overlap")
    if edges.min() < 0 or edges.max() >= n_nodes:
        raise RuntimeError("node id out of range")
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    if np.unique(lo * n_nodes + hi).size != len(edges):
        raise RuntimeError("duplicate edge found")

    degree = np.bincount(edges.ravel(), minlength=n_nodes)
    stats = {
        "nodes": int(n_nodes),
        "edges": int(len(edges)),
        "mean_degree": round(2 * len(edges) / n_nodes, 4),
        "max_degree": int(degree.max()),
        "isolated_nodes": int((degree == 0).sum()),
    }
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        adj = coo_matrix((np.ones(len(edges), dtype=np.int8), (a, b)), shape=(n_nodes, n_nodes))
        n_comp, labels = connected_components(adj, directed=False)
        stats["components_excluding_isolated"] = int(n_comp - stats["isolated_nodes"])
        stats["largest_component_fraction"] = round(float(np.bincount(labels).max() / n_nodes), 4)
    except ImportError:
        stats["largest_component_fraction"] = None  # pip install scipy for this
    return stats


def write_nodes(path: Path, layout: list[tuple[int, int, str, str, int]]) -> None:
    """nodes.tsv maps BLANT's integer ids back to names. Rows: (first id, count, prefix, role, block)."""
    with path.open("w") as f:
        f.write("id\tname\trole\tblock\tindex\n")
        for start, count, prefix, role, block in layout:
            for i in range(count):
                f.write(f"{start + i}\t{prefix}.{i}\t{role}\t{block}\t{i}\n")


def write_graph(dir_: Path, edges: np.ndarray, n_nodes: int) -> dict:
    dir_.mkdir(parents=True, exist_ok=True)
    stats = check_and_stats(edges, n_nodes)
    np.savetxt(dir_ / "graph.el", edges, fmt="%d", delimiter=" ")
    (dir_ / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def run_name(model: str, revision: str, rule: str) -> str:
    local = Path(model).expanduser()
    slug = local.resolve().name if local.is_dir() else model.rstrip("/").replace("/", "__")
    if revision != "main":
        slug += f"@{revision}"
    return f"{slug}__gate-{rule}"


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def build_variant(w: Weights, prefixes, blocks, args, control: bool, out_dir: Path) -> list[dict]:
    """Build every requested graph, for either the trained weights or the random-init control."""
    ps = sorted(set(args.p))
    want_blocks = args.mode in ("blocks", "both")
    want_stacked = args.mode in ("stacked", "both")
    label = "random-init control" if control else "trained weights"
    rows: list[dict] = []
    stacked_edges: dict[float, list[np.ndarray]] = {p: [] for p in ps}
    dims = None

    for t, block in enumerate(blocks):
        gate, up, down = load_block(w, prefixes[block])
        if control:
            gate = randomize_like(gate, args.seed, block, GATE)
            up = randomize_like(up, args.seed, block, UP)
            down = randomize_like(down, args.seed, block, DOWN)
        d, ff = up.shape
        if dims is None:
            dims = (d, ff)
        elif dims != (d, ff):
            raise SystemExit(f"block {block} has width {(d, ff)}, others have {dims}")

        read_e = edges_for_percents(read_score(gate, up, args.gate_rule), ps)
        write_e = edges_for_percents(down.abs(), ps)

        if want_blocks:
            bdir = out_dir / "blocks" / f"block{block:02d}"
            bdir.mkdir(parents=True, exist_ok=True)
            write_nodes(bdir / "nodes.tsv", [
                (0, d, "R_in", "residual_in", block),
                (d, ff, "H", "mlp_hidden", block),
                (d + ff, d, "R_out", "residual_out", block),
            ])
            for p in ps:
                edges = to_edge_array(read_e[p], write_e[p], off_in=0, off_h=d, off_out=d + ff)
                stats = write_graph(bdir / f"p{p:g}", edges, n_nodes=2 * d + ff)
                rows.append({"graph": f"block {block:2d}", "p": p, **stats})

        if want_stacked:
            # Residual layer t sits before block t; block t writes residual layer t+1, which is
            # also block t+1's input. Sharing that id range is what chains the blocks together.
            base = t * (d + ff)
            for p in ps:
                stacked_edges[p].append(
                    to_edge_array(read_e[p], write_e[p], off_in=base, off_h=base + d, off_out=base + d + ff)
                )
        print(f"  [{label}] block {block} done", flush=True)

    if want_stacked:
        d, ff = dims
        n = len(blocks)
        n_nodes = n * (d + ff) + d
        sdir = out_dir / f"stacked_b{blocks[0]:02d}-{blocks[-1]:02d}"
        sdir.mkdir(parents=True, exist_ok=True)
        layout = []
        for t, block in enumerate(blocks):
            layout.append((t * (d + ff), d, f"R{block}", "residual", block))
            layout.append((t * (d + ff) + d, ff, f"B{block}.H", "mlp_hidden", block))
        layout.append((n * (d + ff), d, f"R{blocks[-1] + 1}", "residual", blocks[-1] + 1))
        write_nodes(sdir / "nodes.tsv", layout)
        for p in ps:
            stats = write_graph(sdir / f"p{p:g}", np.concatenate(stacked_edges[p]), n_nodes)
            rows.append({"graph": "stacked", "p": p, **stats})
    return rows


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print(f"{'graph':>10} {'p%':>6} {'nodes':>9} {'edges':>11} {'mean deg':>9} {'isolated':>9} {'largest comp':>13}")
    for r in rows:
        lcc = r.get("largest_component_fraction")
        print(f"{r['graph']:>10} {r['p']:>6g} {r['nodes']:>9,} {r['edges']:>11,} {r['mean_degree']:>9.2f} "
              f"{r['isolated_nodes']:>9,} {'n/a' if lcc is None else f'{lcc:.1%}':>13}")


def list_model(w: Weights, prefixes, skipped: int, cfg: dict) -> None:
    blocks = list(prefixes)
    first = prefixes[blocks[0]]
    print(f"Model type (config.json): {cfg.get('model_type') or 'unknown'}")
    print(f"Blocks: {len(blocks)} (numbered {blocks[0]}-{blocks[-1]})")
    print(f"Block {blocks[0]} MLP weights as stored (out, in):")
    for name in (GATE, UP, DOWN):
        print(f"  {first + name}  {w.shape(first + name)}")
    ff, d = w.shape(first + UP)
    print(f"Residual d={d}, MLP hidden ff={ff}")
    print(f"Per-block graph: {2 * d + ff:,} nodes; stacked graph: {len(blocks) * (d + ff) + d:,} nodes")
    for key, value in (("hidden_size", d), ("intermediate_size", ff), ("num_hidden_layers", len(blocks))):
        if key in cfg:
            print(f"config {key}={cfg[key]} " + ("(matches)" if cfg[key] == value else "(MISMATCH - check!)"))
    print(f"Ignored {skipped} vision / MTP tensors")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Qwen repo id or local folder (default {DEFAULT_MODEL})")
    ap.add_argument("--revision", default="main", help="Hugging Face branch / tag / commit")
    ap.add_argument("--blocks", default="all", help="'all', or e.g. '0', '0,5,10', '0-3'")
    ap.add_argument("--depths", type=float, nargs="+", help="pick blocks by relative depth 0..1 instead of --blocks")
    ap.add_argument("--p", type=float, nargs="+", default=[0.5], help="keep top p%% of each matrix (several allowed)")
    ap.add_argument("--gate-rule", choices=("combined", "up", "gate"), default="combined",
                    help="how gate_proj and up_proj become read edges (default: combined)")
    ap.add_argument("--mode", choices=("blocks", "stacked", "both"), default="blocks")
    ap.add_argument("--control", action="store_true", help="also build the random-init control")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random-init control")
    ap.add_argument("--out", help="output root folder (default data/<model>/graphs, see layout.py)")
    ap.add_argument("--list", action="store_true", help="print the model's MLP layout and exit")
    args = ap.parse_args(argv)
    if any(not 0 < p <= 100 for p in args.p):
        ap.error("--p values must be in (0, 100]")
    if args.out is None:
        args.out = str(layout.model_dir(args.model) / "graphs")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    model_dir = resolve_model(args.model, args.revision)
    w = Weights(model_dir)
    prefixes, skipped = find_blocks(w.keys())
    cfg = read_config(model_dir)
    if cfg.get("model_type") and not str(cfg["model_type"]).startswith("qwen"):
        print(f"Warning: config says model_type={cfg['model_type']!r}; this script is written for Qwen.")

    if args.list:
        list_model(w, prefixes, skipped, cfg)
        return 0

    blocks = select_blocks(list(prefixes), args.blocks, args.depths)
    if args.mode in ("stacked", "both") and blocks != list(range(blocks[0], blocks[-1] + 1)):
        raise SystemExit("--mode stacked needs consecutive blocks (e.g. --blocks 0-11)")

    name = run_name(args.model, args.revision, args.gate_rule)
    for control in ([False, True] if args.control else [False]):
        out_dir = Path(args.out) / (name + ("__random-init" if control else ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nBuilding {'random-init control' if control else 'trained weights'} -> {out_dir}")
        rows = build_variant(w, prefixes, blocks, args, control, out_dir)
        meta = {
            "script": "build_graph.py",
            "script_version": SCRIPT_VERSION,
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "model": args.model,
            "revision": args.revision,
            "model_type": cfg.get("model_type"),
            "gate_rule": args.gate_rule,
            "blocks": blocks,
            "mode": args.mode,
            "p_percent": sorted(set(args.p)),
            "threshold": "per matrix: keep exactly round(numel * p/100) largest |score| entries",
            "edges": "undirected, unweighted; sign and direction dropped",
            "control": control,
            "seed": args.seed if control else None,
            "norm_weights_folded": False,
            "graphs": rows,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print_table("Random-init control" if control else "Trained weights", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())