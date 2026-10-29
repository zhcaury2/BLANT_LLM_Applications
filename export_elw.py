#!/usr/bin/env python3
"""
export_elw.py - write a model's MLP weights as a weighted edge list (.elw).

Each transformer block's MLP is a 3-layer graph:

    residual in (d nodes) --[gate, up]--> MLP hidden (ff nodes) --[down]--> residual out (d nodes)

Every weight becomes one edge, written as a line:  source destination weight
Blocks are chained: the residual out of block N is the residual in of block N+1,
so choosing a single block gives just that block's own graph.

Weights are divided by their matrix's standard deviation so matrices are comparable:
    gate + up edge = geometric mean of |gate|/std and |up|/std   (a single matrix: just |w|/std)
    down edge      = |down|/std

Examples:
    python3 export_elw.py --model Qwen/Qwen3.5-0.8B --blocks 0
    python3 export_elw.py --model ~/qwen35_08b --blocks all --keep 0.01
    python3 export_elw.py --model ~/pythia-1b --read dense_h_to_4h --write dense_4h_to_h

Other model families only need different tensor-name keywords (--read / --write).
Run with --blocks 0 first: if the names don't match, the error lists the real tensor names.
"""
import argparse
import json
import os
import re

import numpy as np
from safetensors import safe_open

SKIP = ("visual", "vision", "mtp")   # tensors that are not the language model's main layers


# ---------------------------------------------------------------- reading the model
def get_model_dir(model):
    """Use a local folder if it exists, otherwise download from Hugging Face."""
    local = os.path.expanduser(model)
    if os.path.isdir(local):
        return local
    from huggingface_hub import snapshot_download
    return snapshot_download(model, allow_patterns=["*.json", "*.safetensors"])


def index_tensors(model_dir):
    """Map every tensor name to the .safetensors file that holds it."""
    index = {}
    for fname in sorted(os.listdir(model_dir)):
        if fname.endswith(".safetensors"):
            path = os.path.join(model_dir, fname)
            with safe_open(path, "pt") as f:
                for name in f.keys():
                    index[name] = path
    if not index:
        raise SystemExit(f"No .safetensors files found in {model_dir}")
    return index


def load(index, name):
    """Read one tensor as a float32 numpy array. Refuses quantized weights."""
    with safe_open(index[name], "pt") as f:
        t = f.get_tensor(name)
    if not t.is_floating_point() or t.element_size() == 1:
        raise SystemExit(f"{name} is stored as {t.dtype} (quantized). Use the full-precision model.")
    return t.float().numpy()


def find_blocks(index, keywords):
    """Return {block number: {keyword: tensor name}} for blocks that have every keyword."""
    found = {}
    for name in index:
        if any(s in name for s in SKIP):
            continue
        for kw in keywords:
            m = re.search(rf"layers\.(\d+)\.(?:.*\.)?{re.escape(kw)}\.weight$", name)
            if m:
                slot = found.setdefault(int(m[1]), {})
                if kw in slot:   # e.g. mixture-of-experts models have many matches per block
                    raise SystemExit(f"Block {m[1]} has two '{kw}' tensors:\n  {slot[kw]}\n  {name}")
                slot[kw] = name
    complete = {b: s for b, s in sorted(found.items()) if len(s) == len(keywords)}
    if not complete:
        examples = [n for n in index if ".layers.0." in n][:15]
        raise SystemExit(f"No blocks with tensors {keywords} found. Tensors in layer 0:\n  " + "\n  ".join(examples))
    return complete


def parse_blocks(spec, available):
    """'all', '5', or '0-11' -> list of consecutive block numbers."""
    if spec == "all":
        chosen = list(available)
    else:
        lo, _, hi = spec.partition("-")
        chosen = list(range(int(lo), int(hi or lo) + 1))
    missing = [b for b in chosen if b not in available]
    if missing or chosen != list(range(chosen[0], chosen[-1] + 1)):
        raise SystemExit(f"Blocks {missing or chosen} not usable. Available: {list(available)}")
    return chosen


# ---------------------------------------------------------------- writing the graph
def write_edges(fh, scores, src_start, dst_start, keep):
    """Write score-matrix entries as edges: entry [i, j] -> 'src_start+i dst_start+j score'."""
    k = max(1, round(keep * scores.size))
    cut = -np.inf if keep >= 1 else np.partition(scores.ravel(), scores.size - k)[scores.size - k]
    rows, cols = np.nonzero(scores >= cut)
    np.savetxt(fh, np.column_stack([rows + src_start, cols + dst_start, scores[rows, cols]]), fmt="%d %d %.6g")
    return len(rows)


def write_nodes(fh, start, count, label):
    """nodes.tsv rows that map node ids back to readable names, e.g. '1024<TAB>H0.0'."""
    fh.writelines(f"{start + i}\t{label}.{i}\n" for i in range(count))


def main():
    ap = argparse.ArgumentParser(description="Export MLP weights as a weighted .elw edge list")
    ap.add_argument("--model", required=True, help="Hugging Face id or local folder")
    ap.add_argument("--blocks", default="0", help="'all', one block ('5'), or a range ('0-11')")
    ap.add_argument("--read", nargs="+", default=["gate_proj", "up_proj"], help="names of the matrices that feed the hidden layer")
    ap.add_argument("--write", default="down_proj", help="name of the matrix that writes back to the residual stream")
    ap.add_argument("--keep", type=float, default=1.0, help="fraction of strongest edges to keep per matrix (default 1 = all)")
    ap.add_argument("--out", default="elw_out")
    args = ap.parse_args()

    index = index_tensors(get_model_dir(args.model))
    available = find_blocks(index, args.read + [args.write])
    blocks = parse_blocks(args.blocks, available)

    ff, d = load(index, available[blocks[0]][args.read[0]]).shape    # torch layout is (out, in)
    n_nodes = len(blocks) * (d + ff) + d
    n_edges = round(2 * d * ff * len(blocks) * min(args.keep, 1.0))
    print(f"d={d}  ff={ff}  blocks={blocks[0]}-{blocks[-1]}  ->  {n_nodes:,} nodes, about {n_edges:,} edges")
    if n_edges > 50_000_000:
        print(f"WARNING: that is roughly {n_edges * 22 / 1e9:.0f} GB of text. Consider --keep 0.01")

    tag = os.path.basename(os.path.normpath(os.path.expanduser(args.model))) if os.path.isdir(os.path.expanduser(args.model)) \
        else args.model.replace("/", "__")
    out = os.path.join(args.out, f"{tag}_b{blocks[0]:02d}-{blocks[-1]:02d}")
    os.makedirs(out, exist_ok=True)

    total = 0
    with open(os.path.join(out, "graph.elw"), "w") as elw, open(os.path.join(out, "nodes.tsv"), "w") as nodes:
        nodes.write("id\tname\n")
        for i, block in enumerate(blocks):
            names = available[block]
            reads = [load(index, names[kw]) for kw in args.read]
            down = load(index, names[args.write])
            if any(r.shape != (ff, d) for r in reads) or down.shape != (d, ff):
                raise SystemExit(f"Block {block}: unexpected shapes {[r.shape for r in reads]} / {down.shape}")

            scale = lambda m: np.abs(m) / m.std()
            read = np.prod([scale(r) for r in reads], axis=0) ** (1 / len(reads))   # (ff, d)
            write = scale(down)                                                      # (d, ff)

            base = i * (d + ff)               # layout: residual in | hidden | next block's residual in
            total += write_edges(elw, read.T, base, base + d, args.keep)             # residual -> hidden
            total += write_edges(elw, write.T, base + d, base + d + ff, args.keep)   # hidden -> residual out
            write_nodes(nodes, base, d, f"R{block}")
            write_nodes(nodes, base + d, ff, f"H{block}")
            print(f"block {block} done", flush=True)
        write_nodes(nodes, len(blocks) * (d + ff), d, f"R{blocks[-1] + 1}")

    meta = {"model": args.model, "blocks": blocks, "read": args.read, "write": args.write,
            "keep": args.keep, "nodes": n_nodes, "edges": total,
            "weights": "|w| / std per matrix; gate+up combined by geometric mean"}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {n_nodes:,} nodes, {total:,} edges -> {out}/graph.elw")


if __name__ == "__main__":
    main()