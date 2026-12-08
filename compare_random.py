#!/usr/bin/env python3
"""
compare_random.py - fit random-graph models to the LLM's bipartite MLP graphs, in the style of
"Modeling the Structure of BioGRID PPI Networks" (Maharaj, Silva, Ohiba, Hayes), with the
blocks of the LLM in place of the species.

Graph: one block's read layer, R_in (inputs, d nodes) -> H (hidden neurons, ff nodes), at
threshold p (or --layer write: H -> R_out). Edges point from the lower layer to the higher one.

Random models. All are bipartite with the same two node sets and the same edge count m:
    ER      uniform random edges (G(n1, n2, m)). Same model as build_graph.py --control.
    ER-DD   every node keeps its exact degree, edges shuffled (configuration model)
    Sticky  P(edge i-j) ~ deg(i) * deg(j): expected degrees match (Chung-Lu)
    SF      preferential attachment: edges added one by one, ends chosen ~ (degree + 1)
    GEO     nodes are random points in the unit cube, the m closest input-hidden pairs are edges
    GEO-GD  geometric gene duplication: start from 5 random points; every new node copies a
            random existing node (either layer) and is placed near it (Gaussian step,
            --gd-spread); then the m closest input-hidden pairs are edges, as in GEO
    S1      degree-corrected geometric ("popularity x similarity", bipartite S1 model): every node
            gets a random angle on a circle and a hidden degree; P(edge i-j) = 1 / (1 + dtheta^beta /
            (x_i y_j)), with x, y fitted so each node's expected degree is its LLM degree. Hubs from
            the degrees, 4-cycles from shared neighbourhoods; --s1-beta sets how geometric (>1)
    RDPG    low-rank random dot-product graph from the LLM block itself: P = the rank --rdpg-rank
            SVD of its adjacency matrix, clipped to [0, 1]. Tests whether the structure is a few
            "feature" directions; fitted per block, so a good fit is partly by construction
S1 and RDPG draw each edge independently with its probability, then add or drop a few at random
(added ones weighted by probability) so the graph has exactly m edges like the others.
Which models run is set by --models (default ER-DD,GEO,GEO-GD).

Graphlets (directed). Every edge points from the lower layer to the higher one, so every node is
a pure source or a pure sink and only bipartite graphlets occur; a directed graphlet is an
undirected one plus which of its two node classes are the sources.
    k=3  P3 fan-in (2 -> 1), P3 fan-out (1 -> 2)
    k=4  P4 (one form), S3 fan-in (3 -> 1), S3 fan-out (1 -> 3), C4 (one form)
    k=5  P5, fork, banner (C4 + pendant), K2,3: each as 2 -> 3 and 3 -> 2 sources -> sinks;
         S4 as 1 -> 4 and 4 -> 1
k <= 4 counts are computed EXACTLY here (closed forms, no sampling); k=5 counts come from BLANT's
directed mode:
    blant -D -k 5 -mf -F a -s MCMC -n N -r SEED graph.el      (edge "u v" means u -> v)
which needs BLANT's directed k=5 canon maps; build them once in the BLANT folder with
    make canon_maps/directed/canon_list5.txt canon_maps/directed/canon_map5.bin canon_maps/directed/orbit_map5.txt
Node orbits 0,1,2,4,5,6,7,8 are also exact; split by layer they are the directed orbits (a
node's side fixes the direction of every edge in its graphlets).

Figures (in data/<model>/random_compare/<run>/<layer>_p<P>/; see layout.py):
    freq_ratios.png   log10(model / LLM) relative graphlet frequency, per graphlet, per model; the
                      x-axis is BLANT's directed graphlet ID (canon_maps/directed/canon_list<k>.txt
                      ordinal), grouped by k because BLANT numbers each k from 0 and sorted within
                      each k by the block's LLM frequency; only the sizes in --k (default 5), with
                      frequencies relative to those sizes
    freq_ratios_k<sizes>.png  the same for each size set in --ratio-k (default 3,4,5 ->
                      freq_ratios_k345.png); e.g. --ratio-k 3 4 3,5 adds _k3, _k4 and _k35
    freq_ratios_all_blocks[_k<sizes>].png  each of the above for every block, 8 panels per row
                      (4 when several sizes are combined)
    tsne_all_blocks.png         tsne.png for every block, 8 panels per row
    tsne_all_blocks_k345.png    the same with k=3,4,5 together
    graphlet_ids.csv  the key: k, BLANT ID, graphlet name (sorted by k, then ID)
    freq_ratios_und_k<sizes>.png  (only with --und-k) the same for UNDIRECTED graphlets (BLANT
                      canon_maps/canon_list<k>.txt IDs, only the bipartite ones), k=5..8, from
                      blant -k K -mf -F c -s MCMC (concentrations: each graphlet's share among its own
                      size k, even when sizes are combined; 6 printed decimals, so model graphlets
                      under ~5e-7 are floored there). [_all_blocks] versions as above
    graphlet_ids_undirected.csv   the key for those: k, BLANT ID, edge list
    measures.png      GK, RGFD, GDDA, GCD between the LLM block and each model, per block
    tsne.png          t-SNE of every sample graph's graphlet frequencies; the LLM block is the X
    graphlets.csv     every graph's graphlet counts

Measures (LLM block G vs model graph H):
  (GK, RGFD and the t-SNE use the directed graphlets of the sizes in --k, default k=5 only)
    GK     cosine similarity of the directed graphlet count vectors        (1 = same)
    RGFD   sum_i |log10 F_i(G) - log10 F_i(H)|, F_i = count_i / total        (0 = same)
    GDDA   graphlet degree distribution agreement over the 16 directed      (1 = same)
           orbits (8 orbits x 2 layers), orbit values binned by powers of 2: raw values
           reach the millions, so exact values would never coincide between two graphs
    GCD    distance between the Spearman correlation matrices of orbits     (0 = same)
           0,1,2,4,5,6,7,8, one matrix per layer (GCD-11 minus the orbits a bipartite
           graph can't have)

Example (Windows, BLANT inside WSL; from Git Bash prefix with MSYS_NO_PATHCONV=1):
  python compare_random.py --graphs data/Qwen3.5-4B-Base/graphs/Qwen__Qwen3.5-4B-Base__gate-combined \
      --blant /home/<you>/BLANT/blant --wsl-distro Ubuntu
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath

import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

import layout

# Append new models at the end: a model's index seeds its random graphs.
ALL_MODELS = ["ER", "ER-DD", "Sticky", "SF", "GEO", "GEO-GD", "S1", "RDPG"]  # append only: index seeds the RNG
COLORS = {"ER": "tab:orange", "ER-DD": "tab:green", "Sticky": "tab:red", "SF": "tab:purple", "GEO": "tab:brown",
          "GEO-GD": "tab:blue", "S1": "tab:pink", "RDPG": "tab:olive"}
ORBITS = [0, 1, 2, 4, 5, 6, 7, 8]
# Directed graphlet features: (key, label). k=5 keys are <shape>_<sources>to<sinks>.
K5_FORMS = [("P5", "P5", (2, 3)), ("fork", "fork", (2, 3)), ("S4", "S4", (1, 4)), ("banner", "banner", (2, 3)),
            ("K23", "K2,3", (2, 3))]
FEATURES = [("P3_in", "P3 fan-in"), ("P3_out", "P3 fan-out"), ("P4", "P4"), ("S3_in", "S3 fan-in"),
            ("S3_out", "S3 fan-out"), ("C4", "C4")]
for _key, _label, (_a, _b) in K5_FORMS:
    FEATURES += [(f"{_key}_{_a}to{_b}", f"{_label} {_a}\u2192{_b}"), (f"{_key}_{_b}to{_a}", f"{_label} {_b}\u2192{_a}")]
FEAT_TAG = "dir"  # in cache file names; change it whenever the features change
K5_BY_DEGREES = {(2, 2, 2, 1, 1): "P5", (3, 2, 1, 1, 1): "fork", (4, 1, 1, 1, 1): "S4",
                 (3, 2, 2, 2, 1): "banner", (3, 3, 2, 2, 2): "K23"}


# ----------------------------------------------------------------------------------------
# Graphs. A graph is (src, dst) local indices: src in [0, ns), dst in [0, nt).
# ----------------------------------------------------------------------------------------
def load_bipartite(graph_el: Path, d: int, ff: int, layer: str):
    e = np.sort(np.loadtxt(graph_el, dtype=np.int64), axis=1)
    if layer == "read":
        e = e[e[:, 0] < d]
        return e[:, 0], e[:, 1] - d, d, ff
    e = e[e[:, 0] >= d]
    return e[:, 0] - d, e[:, 1] - d - ff, ff, d


def unique_pairs(draw, m: int, nt: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Call draw(size) -> (s, t) until m distinct pairs exist; keep a random m of them."""
    keys = np.empty(0, dtype=np.int64)
    while len(keys) < m:
        s, t = draw(int((m - len(keys)) * 1.3) + 100)
        keys = np.unique(np.concatenate([keys, s * nt + t]))
    keys = rng.choice(keys, m, replace=False)
    return keys // nt, keys % nt


def closest_pairs(xs, xt, m: int):
    """The m closest (source, target) pairs of points."""
    nt = len(xt)
    dist = ((xs[:, None, :] - xt[None, :, :]) ** 2).sum(2).ravel()
    keep = np.argpartition(dist, m)[:m]
    return keep // nt, keep % nt


def sample_exact(P: np.ndarray, m: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Bernoulli(P) per pair, then exactly m edges: drop random extras, or add missing ones weighted by
    P without replacement (Efraimidis-Spirakis keys)."""
    nt = P.shape[1]
    flat = P.ravel()
    hit = np.flatnonzero(rng.random(flat.size, dtype=np.float32) < flat)
    if len(hit) > m:
        hit = rng.choice(hit, m, replace=False)
    elif len(hit) < m:
        free = np.ones(flat.size, bool)
        free[hit] = False
        cand = np.flatnonzero(free & (flat > 0))
        keys = np.log(rng.random(len(cand))) / flat[cand]
        hit = np.concatenate([hit, cand[np.argpartition(-keys, m - len(hit) - 1)[:m - len(hit)]]])
    return hit // nt, hit % nt


def s1_probs(src, dst, ns: int, nt: int, rng, beta: float, iters: int = 60) -> np.ndarray:
    """Bipartite S1: P_ij = 1 / (1 + dtheta_ij^beta / (x_i y_j)), angles uniform on the circle, x and y
    rescaled until every node's expected degree matches its LLM degree (degree-0 nodes stay isolated)."""
    ds = np.bincount(src, minlength=ns).astype(np.float64)
    dt = np.bincount(dst, minlength=nt).astype(np.float64)
    th_s, th_t = rng.random(ns) * 2 * np.pi, rng.random(nt) * 2 * np.pi
    dth = np.abs(th_s[:, None] - th_t[None, :])
    D = (np.minimum(dth, 2 * np.pi - dth) ** beta).astype(np.float32)
    del dth
    x, y = ds.copy(), dt / max(dt.sum(), 1)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for _ in range(iters):
            P = 1 / (1 + D / np.outer(x, y).astype(np.float32))
            x *= np.divide(ds, P.sum(1), out=np.zeros(ns), where=P.sum(1) > 0)
            P = 1 / (1 + D / np.outer(x, y).astype(np.float32))
            y *= np.divide(dt, P.sum(0), out=np.zeros(nt), where=P.sum(0) > 0)
        P = 1 / (1 + D / np.outer(x, y).astype(np.float32))
    return np.nan_to_num(P, nan=0.0)


def rdpg_probs(src, dst, ns: int, nt: int, rank: int) -> np.ndarray:
    """Rank-`rank` SVD of the LLM block's adjacency matrix as edge probabilities (clipped to [0, 1],
    rescaled so the expected edge count is m)."""
    from scipy.sparse.linalg import svds
    A = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(ns, nt))
    u, sv, vt = svds(A, k=rank, v0=np.ones(min(ns, nt)) / np.sqrt(min(ns, nt)))
    P = np.clip(((u * sv) @ vt).astype(np.float32), 0, 1)
    for _ in range(20):  # clipping changes the total; rescale (and re-clip) until it is m again
        P = np.clip(P * (len(src) / P.sum()), 0, 1)
    return P


def model_graph(kind: str, src, dst, ns: int, nt: int, rng, spread: float = 0.05,
                s1_beta: float = 2.0, rdpg_rank: int = 32):
    m = len(src)
    if kind == "ER":
        return unique_pairs(lambda n: (rng.integers(0, ns, n), rng.integers(0, nt, n)), m, nt, rng)
    if kind == "Sticky":
        ps = np.bincount(src, minlength=ns) / m
        pt = np.bincount(dst, minlength=nt) / m
        return unique_pairs(lambda n: (rng.choice(ns, n, p=ps), rng.choice(nt, n, p=pt)), m, nt, rng)
    if kind == "ER-DD":
        s, t = src.copy(), rng.permutation(dst)  # any permutation of t keeps both degree sequences
        for _ in range(1000):
            _, first = np.unique(s * nt + t, return_index=True)
            dup = np.setdiff1d(np.arange(m), first)
            if not len(dup):
                return s, t
            other = rng.choice(np.setdiff1d(np.arange(m), dup), len(dup), replace=False)
            t[dup], t[other] = t[other], t[dup].copy()
        raise RuntimeError("ER-DD: could not remove duplicate edges")
    if kind == "SF":
        # Polya urn: each end is a uniform node with prob n/(n + edges so far), otherwise the
        # same-side end of a uniform earlier edge, i.e. P(node) ~ degree + 1.
        s, t = np.empty(m, np.int64), np.empty(m, np.int64)
        seen = set()
        i = 0
        while i < m:
            u = rng.random(4)
            a = int(u[1] * ns) if u[0] * (ns + i) < ns else s[int(u[1] * i)]
            b = int(u[3] * nt) if u[2] * (nt + i) < nt else t[int(u[3] * i)]
            if (a, b) not in seen:
                seen.add((a, b))
                s[i], t[i] = a, b
                i += 1
        return s, t
    if kind == "GEO":
        return closest_pairs(rng.random((ns, 3), dtype=np.float32), rng.random((nt, 3), dtype=np.float32), m)
    if kind == "GEO-GD":
        # Nodes are born in a random order (ns sources, nt targets). The first few land uniformly
        # in the unit cube; each later one duplicates a uniform earlier node of EITHER layer and
        # lands at the parent's position plus a Gaussian step, so it inherits the parent's
        # neighbourhood. The layers share one space, so duplication creates input-hidden clusters.
        is_src = rng.permutation(np.r_[np.ones(ns, bool), np.zeros(nt, bool)])
        n, k = ns + nt, 5
        x = np.empty((n, 3), np.float32)
        x[:k] = rng.random((k, 3))
        parent = (rng.random(n) * np.arange(n)).astype(np.int64)  # uniform in [0, i)
        step = rng.normal(0, spread, (n, 3)).astype(np.float32)
        for i in range(k, n):
            x[i] = x[parent[i]] + step[i]
        return closest_pairs(x[is_src], x[~is_src], m)
    if kind == "S1":
        return sample_exact(s1_probs(src, dst, ns, nt, rng, s1_beta), m, rng)
    if kind == "RDPG":
        return sample_exact(rdpg_probs(src, dst, ns, nt, rdpg_rank), m, rng)
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------
# Exact orbits and k<=4 graphlets of a bipartite graph
# ----------------------------------------------------------------------------------------
def c2(x):
    return x * (x - 1) / 2


def c3(x):
    return x * (x - 1) * (x - 2) / 6


def exact_orbits(src, dst, ns: int, nt: int):
    """Orbit counts per node (rows: all source nodes, then all target nodes), columns ORBITS.
    0 degree; 1 P3 end; 2 P3 middle; 4 P4 end; 5 P4 middle; 6 S3 leaf; 7 S3 centre; 8 C4.
    Induced counts: a P4 whose ends are adjacent is a C4, and each C4 contains 2 P4s per node."""
    A = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(ns, nt))
    AT = A.T.tocsr()
    ds, dt = np.asarray(A.sum(1)).ravel(), np.asarray(A.sum(0)).ravel()
    o1s, o1t = A @ (dt - 1), AT @ (ds - 1)
    C = (A @ AT).toarray()                      # common neighbours of two source nodes
    np.fill_diagonal(C, 0)
    c4s = c2(C).sum(1)
    c4t = np.asarray(AT.multiply(AT @ C).sum(1)).ravel() / 2 - c2(dt)
    o4s, o4t = A @ o1t - ds * (ds - 1) - 2 * c4s, AT @ o1s - dt * (dt - 1) - 2 * c4t
    o5s, o5t = (ds - 1) * o1s - 2 * c4s, (dt - 1) * o1t - 2 * c4t
    o6s, o6t = A @ c2(dt - 1), AT @ c2(ds - 1)
    side = lambda deg, o1, o4, o5, o6, c4: np.stack([deg, o1, c2(deg), o4, o5, o6, c3(deg), c4], 1)
    orb = np.concatenate([side(ds, o1s, o4s, o5s, o6s, c4s), side(dt, o1t, o4t, o5t, o6t, c4t)])
    # Self-checks: each C4 has 2 nodes per side; each P4 has exactly one end on each side.
    for a, b, what in ((c4s.sum(), c4t.sum(), "C4"), (o4s.sum(), o4t.sum(), "P4")):
        assert abs(a - b) <= 1e-6 * max(1, a), f"{what} count mismatch between sides"
    counts = {"P3_out": c2(ds).sum(), "P3_in": c2(dt).sum(), "P4": o4s.sum(),
              "S3_out": c3(ds).sum(), "S3_in": c3(dt).sum(), "C4": c4s.sum() / 2}
    return orb, counts


def gdd(orb: np.ndarray) -> list[dict[int, float]]:
    """Per orbit: log2 bin -> number of nodes (bin b holds values in [2^b, 2^(b+1)))."""
    out = []
    for j in range(orb.shape[1]):
        v = orb[:, j][orb[:, j] >= 1]
        b, n = np.unique(np.floor(np.log2(v)).astype(int), return_counts=True)
        out.append(dict(zip(b.tolist(), n.tolist())))
    return out


def gcm(orb: np.ndarray) -> np.ndarray:
    r = spearmanr(orb).statistic
    r = np.nan_to_num(np.atleast_2d(r))
    return r[np.triu_indices(orb.shape[1], 1)]


# ----------------------------------------------------------------------------------------
# BLANT (k=5)
# ----------------------------------------------------------------------------------------
K_BY_DEGREES = {3: {(2, 1, 1): "P3"}, 4: {(2, 2, 1, 1): "P4", (3, 1, 1, 1): "S3", (2, 2, 2, 2): "C4"},
                5: K5_BY_DEGREES}


def feature_key(name: str, k: int, sources: int) -> str:
    """Our FEATURES key for a layered graphlet of this shape with this many source nodes."""
    if k == 5:
        return f"{name}_{sources}to{5 - sources}"
    if name in ("P3", "S3"):  # fan-in = one sink fed by several sources
        return f"{name}_{'out' if sources == 1 else 'in'}"
    return name  # P4 and C4 have a single layered form


def canon_list(blant: str, wsl: str | None, rel: str) -> dict[int, np.ndarray]:
    """BLANT canon_maps/<rel>: graphlet ordinal (BLANT's graphlet ID) -> edge array, connected ones only."""
    path = str(PurePosixPath(blant).parent / "canon_maps" / rel)
    text = (subprocess.run(["wsl", "-d", wsl, "--", "cat", path], capture_output=True, text=True).stdout
            if wsl else Path(path).read_text())
    if not text.strip():
        raise SystemExit(f"Missing {path}: build BLANT's canon maps (see the top of this file)")
    out = {}
    for ordinal, line in enumerate(text.splitlines()[1:]):
        f = line.split("\t")
        if len(f) < 3 or f[1].split()[0] != "1" or not f[2].strip():  # not connected
            continue
        out[ordinal] = np.array([tuple(map(int, e.split(","))) for e in f[2].split()])
    return out


def bipartite(edges: np.ndarray, k: int) -> bool:
    """Is this connected graphlet 2-colourable?"""
    adj = [[] for _ in range(k)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    colour, stack = {0: 0}, [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in colour:
                colour[v] = 1 - colour[u]
                stack.append(v)
            elif colour[v] == colour[u]:
                return False
    return True


def undirected_ids(blant: str, wsl: str | None, k: int) -> dict[int, str]:
    """BLANT's undirected k-graphlet IDs that a bipartite graph can contain -> their edge list as text."""
    return {o: " ".join(f"{a}-{b}" for a, b in e) for o, e in canon_list(blant, wsl, f"canon_list{k}.txt").items()
            if bipartite(e, k)}


def directed_ids(blant: str, wsl: str | None, k: int) -> dict[int, str]:
    """BLANT's directed k-graphlet ordinal (its graphlet ID) -> our feature key, from
    canon_maps/directed/canon_list<k>.txt. Edge "a,b" there means a -> b. We keep the graphlets in
    which every node is a pure source or a pure sink (the only ones a layered graph has); the
    undirected shape comes from the degree sequence, the form from the number of sources."""
    names = {}
    for ordinal, edges in canon_list(blant, wsl, f"directed/canon_list{k}.txt").items():
        sources, sinks = set(edges[:, 0].tolist()), set(edges[:, 1].tolist())
        if sources & sinks:  # a node with edges both in and out: impossible in a layered graph
            continue
        deg = np.bincount(edges.ravel(), minlength=k)
        name = K_BY_DEGREES[k].get(tuple(sorted(deg, reverse=True)))
        if name:  # sources/sinks are a 2-colouring, so this is the bipartite shape of that name
            names[ordinal] = feature_key(name, k, len(sources))
    want = {key for key, _ in FEATURES if feature_size(key) == k}
    if set(names.values()) != want or len(names) != len(want):
        raise SystemExit(f"Could not identify the {len(want)} layered k={k} graphlets in {path}: {names}")
    return names


def feature_size(key: str) -> int:
    return 3 if key.startswith("P3") else 4 if key.split("_")[0] in ("P4", "S3", "C4") else 5


def k5_names(blant: str, wsl: str | None) -> dict[int, str]:
    return directed_ids(blant, wsl, 5)


def layered_ids(blant: str, wsl: str | None, k: int) -> dict[int, tuple[str, str]]:
    """Generic version of directed_ids for sizes without hand-written names (k=6): every connected
    directed k-graphlet in which each node is a pure source or a pure sink -> (feature key
    'd<k>_<ID>', its edge list 'a>b ...' as a label)."""
    out = {}
    for ordinal, edges in canon_list(blant, wsl, f"directed/canon_list{k}.txt").items():
        if set(edges[:, 0].tolist()) & set(edges[:, 1].tolist()):
            continue
        out[ordinal] = (f"d{k}_{ordinal}", " ".join(f"{a}>{b}" for a, b in edges))
    if not out:
        raise SystemExit(f"No layered k={k} graphlets found in BLANT's directed/canon_list{k}.txt")
    return out


def blant_ids(blant: str, wsl: str | None) -> dict[str, tuple[int, int]]:
    """Feature key -> (k, BLANT directed graphlet ID), for labelling plots."""
    return {key: (k, o) for k in (3, 4, 5) for o, key in directed_ids(blant, wsl, k).items()}


def wsl_path(p: Path) -> str:
    w = PureWindowsPath(p.resolve())
    return f"/mnt/{w.drive[0].lower()}/" + "/".join(w.parts[1:])


def sampling_opts(cfg, n: int) -> list[str]:
    """BLANT's stopping rule: a fixed sample count (-n), or with --precision, sample until the mean
    graphlet frequency reaches that precision (-p; e.g. 2 = 2 digits, 99.9% confidence)."""
    return ["-p", cfg["prec"]] if cfg.get("prec") else ["-n", str(n)]


def run_blant(cfg, src, dst, ns: int, tmpdir: Path, opts: list[str], blant: str | None = None) -> list[tuple[float, int]]:
    """Run BLANT in frequency mode on the graph; returns (value, graphlet ID) lines."""
    blant = blant or cfg["blant"]
    with tempfile.NamedTemporaryFile("w", suffix=".el", dir=tmpdir, delete=False, newline="\n") as f:
        np.savetxt(f, np.stack([src, ns + dst], 1), fmt="%d")
        el = Path(f.name)
    blant_dir = str(PurePosixPath(blant).parent)
    if cfg["wsl"]:
        cmd = ["wsl", "-d", cfg["wsl"], "--", "env", f"BLANT_DIR={blant_dir}", blant, *opts, wsl_path(el)]
        env = None
    else:
        cmd, env = [blant, *opts, str(el)], {**os.environ, "BLANT_DIR": blant_dir}
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    finally:
        el.unlink(missing_ok=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"BLANT failed:\n{r.stderr[-2000:]}")
    return [(float(f[0]), int(f[1])) for f in map(str.split, r.stdout.splitlines()) if len(f) == 2]


def blant_k5(cfg, src, dst, ns: int, tmpdir: Path) -> dict[str, float]:
    opts = ["-D", "-k", "5", "-mf", "-F", "a", "-s", "MCMC", *sampling_opts(cfg, cfg["n"]), "-r", str(cfg["seed"])]
    out = dict.fromkeys(cfg["k5"].values(), 0.0)
    for v, g in run_blant(cfg, src, dst, ns, tmpdir, opts):
        if g in cfg["k5"]:
            out[cfg["k5"][g]] = v
        elif v > 0:  # a layered (bipartite, source -> sink) graph can't contain it
            raise RuntimeError(f"BLANT found graphlet {g} ({v}x), which is not a layered bipartite one")
    return out


def blant_k6(cfg, src, dst, ns: int, tmpdir: Path) -> dict[str, float]:
    """Directed k=6 counts (BLANT -D -k 6, same sampling options as k=5) of the layered graphlets."""
    opts = ["-D", "-k", "6", "-mf", "-F", "a", "-s", "MCMC", *sampling_opts(cfg, cfg["n"]), "-r", str(cfg["seed"])]
    ids = cfg["ids6"]
    out = {key: 0.0 for key, _ in ids.values()}
    for v, g in run_blant(cfg, src, dst, ns, tmpdir, opts, cfg["blant6"]):
        if g in ids:
            out[ids[g][0]] = v
        elif v > 0:
            raise RuntimeError(f"BLANT found directed k=6 graphlet {g} ({v}x), which is not a layered bipartite one")
    return out


def blant_und(cfg, src, dst, ns: int, k: int, tmpdir: Path) -> dict[int, float]:
    """Undirected k-graphlet concentrations (shares of all sampled k-graphlets) of the bipartite graphlets.
    Concentrations, not absolute counts: BLANT's absolute k=8 estimates overflow 64 bits. BLANT prints them
    with 6 decimals, so a graphlet rarer than ~5e-7 reads as 0."""
    opts = ["-k", str(k), "-mf", "-F", "c", "-s", "MCMC", "-n", str(cfg["und_n"]), "-r", str(cfg["seed"])]
    ids = cfg["und_ids"][k]
    out = dict.fromkeys(ids, 0.0)
    for v, g in run_blant(cfg, src, dst, ns, tmpdir, opts):
        if g in ids:
            out[g] = v
        elif v > 0:
            raise RuntimeError(f"BLANT found undirected k={k} graphlet {g} ({v}), which is not bipartite")
    return out


# ----------------------------------------------------------------------------------------
# One graph -> features (runs in a worker process, cached on disk)
# ----------------------------------------------------------------------------------------
def make_graph(cfg, block: int, model: str, sample: int):
    src, dst, ns, nt = load_bipartite(Path(cfg["graph_el"][block]), cfg["d"], cfg["ff"], cfg["layer"])
    if model != "LLM":
        rng = np.random.default_rng([cfg["seed"], block, sample, ALL_MODELS.index(model)])
        src, dst = model_graph(model, src, dst, ns, nt, rng, cfg["gd_spread"],
                               cfg.get("s1_beta", 2.0), cfg.get("rdpg_rank", 32))
    return src, dst, ns, nt


def und_features(job) -> dict[int, Path]:
    """Undirected k-graphlet concentrations for every k in `outs` (k -> cache file), one file per k."""
    cfg, block, model, sample, outs = job
    todo = [k for k, p in outs.items() if cfg["force"] or not p.exists()]
    if todo:
        src, dst, ns, _ = make_graph(cfg, block, model, sample)
        for k in todo:
            outs[k].parent.mkdir(parents=True, exist_ok=True)
            outs[k].write_bytes(pickle.dumps(blant_und(cfg, src, dst, ns, k, outs[k].parent)))
    return outs


def features6(job) -> Path:
    """Directed k=6 layered graphlet counts, cached in their own file (so k<=5 caches are reused)."""
    cfg, block, model, sample, out = job
    if out.exists() and not cfg["force"]:
        return out
    src, dst, ns, _ = make_graph(cfg, block, model, sample)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(blant_k6(cfg, src, dst, ns, out.parent)))
    return out


def features(job) -> Path:
    cfg, block, model, sample, out = job
    if out.exists() and not cfg["force"]:
        return out
    src, dst, ns, nt = make_graph(cfg, block, model, sample)
    orb, counts = exact_orbits(src, dst, ns, nt)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts.update(blant_k5(cfg, src, dst, ns, out.parent))
    # directed orbits = orbit x layer: one GDD and one correlation matrix per layer
    out.write_bytes(pickle.dumps({"counts": counts, "gdd": gdd(orb[:ns]) + gdd(orb[ns:]),
                                  "gcm": np.concatenate([gcm(orb[:ns]), gcm(orb[ns:])])}))
    return out


# ----------------------------------------------------------------------------------------
# Measures
# ----------------------------------------------------------------------------------------
ALL_SIZES = (3, 4, 5)
UND_SIZES = (5, 6, 7, 8)  # undirected graphlet sizes BLANT has canon maps for here


def vec(c: dict, sizes=ALL_SIZES) -> np.ndarray:
    """Counts of the FEATURES whose graphlet size is in `sizes`, in FEATURES order."""
    return np.array([c[k] for k, _ in FEATURES if feature_size(k) in sizes], float)


def rel_freq(c: dict, sizes=ALL_SIZES) -> np.ndarray:
    """Relative frequency of each directed graphlet among the graphlets of the given sizes."""
    v = vec(c, sizes)
    return v / v.sum()


def gk(a: dict, b: dict, sizes=ALL_SIZES) -> float:
    x, y = vec(a, sizes), vec(b, sizes)
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def rgfd(a: dict, b: dict, sizes=ALL_SIZES) -> float:
    fa, fb = (np.maximum(vec(c, sizes), 1) for c in (a, b))
    return float(np.abs(np.log10(fa / fa.sum()) - np.log10(fb / fb.sum())).sum())


def gdda(a: list[dict], b: list[dict]) -> float:
    agree = []
    for ga, gb in zip(a, b):
        if not ga and not gb:
            continue
        bins = sorted(set(ga) | set(gb))
        na = np.array([ga.get(k, 0) / 2.0 ** k for k in bins])
        nb = np.array([gb.get(k, 0) / 2.0 ** k for k in bins])
        na, nb = (x / x.sum() if x.sum() else x for x in (na, nb))
        agree.append(1 - np.linalg.norm(na - nb) / np.sqrt(2))
    return float(np.mean(agree))


def gcd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# ----------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------
def directed_shares(F, ids: dict[str, tuple[int, int]], sizes) -> tuple[dict, list[tuple[int, int]]]:
    """Per (block, model): samples x graphlets array of each directed graphlet's share among the
    graphlets of the given sizes, columns = (k, BLANT ID) sorted."""
    keys = sorted((key for key in ids if ids[key][0] in sizes), key=lambda key: ids[key])
    S = {}
    for bm, fs in F.items():
        v = np.array([[f["counts"][key] for key in keys] for f in fs], float)
        S[bm] = v / v.sum(1, keepdims=True)
    return S, [ids[key] for key in keys]


def undirected_shares(U, und_ids: dict[int, dict[int, str]], sizes) -> tuple[dict, list[tuple[int, int]]]:
    """Like directed_shares for the undirected bipartite graphlets, but each graphlet's share is among
    the graphlets of its OWN size (BLANT gives per-k concentrations, not counts comparable across k)."""
    cols = [(k, g) for k in sizes for g in sorted(und_ids[k])]
    S = {}
    for key, us in U.items():
        rows = []
        for u in us:
            parts = [np.array([u[k][g] for g in sorted(und_ids[k])]) for k in sizes]
            rows.append(np.concatenate([p / p.sum() for p in parts]))
        S[key] = np.array(rows)
    return S, cols


def plot_ratios(S, models, show, cols: list[tuple[int, int]], out: Path, title: str, ncols: int | None = None,
                kind: str = "directed", floor: float = 1e-300):
    """x-axis = BLANT graphlet IDs (`cols`, (k, ID) pairs), grouped by size k and sorted within each k
    by the block's LLM relative frequency, most common first (so each panel has its own order; BLANT
    numbers each k from 0, so the same ID can appear under two sizes). S[(block, model)] holds each
    sample's relative frequencies in `cols` order. Graphlets the LLM block lacks are left out of that
    block's panel; model frequencies below `floor` are raised to it. One panel per block in `show`,
    `ncols` per row (default: all in one row)."""
    import matplotlib.pyplot as plt
    ks_all = [k for k, _ in cols]
    n = len(cols)
    ncols = ncols or (1 if n > 30 else len(show))  # many graphlets: stack the panels instead
    nrows = -(-len(show) // ncols)
    grid = nrows > 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(min(max(4, 0.45 * n), 28) * ncols, (3.6 if grid else 5) * nrows),
                             sharey=True, squeeze=False)
    for ax in axes.ravel()[len(show):]:
        ax.set_visible(False)
    for ax, b in zip(axes.ravel(), show):
        llm = S[(b, "LLM")][0]
        # Within each size k, order this block's graphlets by LLM relative frequency, most common first.
        perm = sorted((j for j in range(n) if llm[j] > 0), key=lambda j: (ks_all[j], -llm[j]))
        ks = [ks_all[j] for j in perm]
        x = np.arange(len(perm))
        for m in models:
            lr = np.log10(np.maximum(S[(b, m)][:, perm], floor) / llm[perm])
            ax.errorbar(x, lr.mean(0), yerr=lr.std(0), color=COLORS[m], label=m, marker="o",
                        ms=3 if n <= 80 else 1.5, lw=1 if n <= 80 else 0.6, capsize=2 if n <= 80 else 0)
        ax.axhline(0, color="k", lw=0.8)
        one = len(set(ks)) == 1
        ax.set(xticks=x, xlim=(-0.7, len(perm) - 0.3),
               xlabel=f"BLANT {kind} graphlet ID{f' (k={ks[0]})' if one else ''}, by LLM frequency")
        ax.set_title(f"Block {b}" if grid else f"Block {b} frequency ratios", pad=6 if one else 16)
        ax.set_xticklabels([str(cols[j][1]) for j in perm], fontsize=8 if n <= 80 else 5, rotation=90)
        for k in ([] if one else sorted(set(ks))):
            pos = [i for i, kk in enumerate(ks) if kk == k]
            ax.text((pos[0] + pos[-1]) / 2, 1.01, f"k={k}", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=8, color="0.4")
            if pos[0] > 0:
                ax.axvline(pos[0] - 0.5, color="0.8", lw=0.8, ls=":")
    for row in axes:
        row[0].set_ylabel("log10(model / LLM) relative frequency", fontsize=8 if grid else None)
    lo, hi = axes[0][0].get_ylim()  # a graphlet the LLM barely has can reach +-40 and flatten the rest
    axes[0][0].set_ylim(max(lo, -8), min(hi, 8))
    axes[0][-1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()) if grid else None)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_measures(F, models, blocks, sizes, out: Path, title: str):
    """GK and RGFD use the graphlets of the given sizes; GDDA and GCD always use the exact
    orbits of the k <= 4 graphlets (BLANT's k=5 counts here are per graph, not per node)."""
    import matplotlib.pyplot as plt
    ks = ",".join(map(str, sizes))
    specs = [("GK", lambda a, b: gk(a["counts"], b["counts"], sizes), f"k={ks}, higher = closer"),
             ("RGFD", lambda a, b: rgfd(a["counts"], b["counts"], sizes), f"k={ks}, lower = closer"),
             ("GDDA", lambda a, b: gdda(a["gdd"], b["gdd"]), "k<=4 orbits, higher = closer"),
             ("GCD", lambda a, b: gcd(a["gcm"], b["gcm"]), "k<=4 orbits, lower = closer")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    rows = []
    for ax, (name, fn, note) in zip(axes.ravel(), specs):
        for m in models:
            vals = [np.array([fn(F[(b, "LLM")][0], f) for f in F[(b, m)]]) for b in blocks]  # sample counts vary
            ax.errorbar(blocks, [v.mean() for v in vals], yerr=[v.std() for v in vals], color=COLORS[m], label=m,
                        marker="o", ms=3, capsize=2)
            rows += [(name, b, m, v) for b, vs in zip(blocks, vals) for v in vs]
        ax.set(title=f"{name} ({note})", xlabel="block", ylabel=name)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return rows


def plot_tsne(F, models, show, sizes, out: Path, title: str, ncols: int = 1):
    """One t-SNE per block in `show` (each block on its own), `ncols` panels per row."""
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    nrows = -(-len(show) // ncols)
    grid = ncols > 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows) if grid else (7, 5 * nrows),
                             squeeze=False)
    for ax in axes.ravel()[len(show):]:
        ax.set_visible(False)
    for i, (ax, b) in enumerate(zip(axes.ravel(), show)):
        X, lab = [], []
        for m in ["LLM"] + models:
            for f in F[(b, m)]:
                X.append(np.log10(np.maximum(rel_freq(f["counts"], sizes), 1e-12)))
                lab.append(m)
        X = np.array(X)
        X = (X - X.mean(0)) / (X.std(0) + 1e-12)
        Y = TSNE(perplexity=min(15, len(X) // 4), random_state=0, init="pca").fit_transform(X)
        lab = np.array(lab)
        for m in models:
            ax.scatter(*Y[lab == m].T, s=8 if grid else 14, color=COLORS[m], label=m, alpha=0.8)
        ax.scatter(*Y[lab == "LLM"].T, s=90 if grid else 180, marker="X", color="tab:red", edgecolor="k",
                   label="LLM", zorder=5)
        ax.set(title=f"Block {b}" if grid else f"t-SNE for block {b}", xticks=[], yticks=[])
        if not grid or i == 0:
            ax.legend(fontsize=7 if grid else 8, loc="best")
    fig.suptitle(title, fontsize=11 if grid else 9)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def model_tag(m: str, args) -> str:
    """Model parameters in cache file names, so changing one never reuses the other's graphs."""
    return {"GEO-GD": f"_g{args.gd_spread:g}", "S1": f"_b{args.s1_beta:g}", "RDPG": f"_r{args.rdpg_rank}"}.get(m, "")


def und_run(args, cfg, work: Path, blocks, show, models) -> dict[tuple[int, str], list[dict[int, dict[int, float]]]]:
    """Undirected graphlet concentrations of every graph, same graphs (and seeds) as the directed run.
    Returns (block, model) -> per sample {k: {BLANT ID: concentration}}."""
    ks = sorted(cfg["und_ids"])
    jobs = []
    for b in blocks:
        bdir = work / "features" / f"block{b:02d}"
        tail = f"_n{cfg['und_n']}_r{args.seed}.pkl"
        jobs.append((cfg, b, "LLM", 0, {k: bdir / f"LLM_und_k{k}{tail}" for k in ks}))
        for m in models:
            tag = model_tag(m, args)
            for s in range(args.show_samples if b in show else args.samples):
                jobs.append((cfg, b, m, s, {k: bdir / f"{m}{tag}_und_k{k}_s{s:02d}{tail}" for k in ks}))
    print(f"undirected k={','.join(map(str, ks))}: {len(jobs)} graphs, {args.jobs} at a time")
    U: dict[tuple[int, str], list[dict]] = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, (job, outs) in enumerate(zip(jobs, pool.map(und_features, jobs)), 1):
            U.setdefault((job[1], job[2]), []).append({k: pickle.loads(p.read_bytes()) for k, p in outs.items()})
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} graphs", flush=True)
    return U


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graphs", type=Path, required=True, help="one build_graph.py run folder")
    ap.add_argument("--blant", default="external/BLANT/blant", help="path to blant (inside WSL if --wsl-distro)")
    ap.add_argument("--wsl-distro", help="Windows only: run BLANT inside this WSL distro, e.g. Ubuntu")
    ap.add_argument("--models", default="ER-DD,GEO,GEO-GD",
                    help=f"comma-separated, or 'all' (default ER-DD,GEO,GEO-GD); from {','.join(ALL_MODELS)}")
    ap.add_argument("--gd-spread", type=float, default=0.05,
                    help="GEO-GD: std of a duplicate's offset from its parent, unit-cube units (default 0.05)")
    ap.add_argument("--s1-beta", type=float, default=2.0,
                    help="S1: how strongly distance on the circle matters, > 1 (default 2; larger = more clustered)")
    ap.add_argument("--rdpg-rank", type=int, default=32, help="RDPG: SVD rank (default 32)")
    ap.add_argument("--k", default="5",
                    help="graphlet sizes used by freq_ratios.png, GK, RGFD and the t-SNE, e.g. 5 or 3,4,5 "
                         "(default 5). GDDA and GCD always use the k<=4 orbits.")
    ap.add_argument("--ratio-k", nargs="+", metavar="SIZES",
                    help="extra graphlet-size sets for the frequency-ratio figures, one figure set per "
                         "argument, e.g. --ratio-k 3 4 3,4,5 -> freq_ratios_k3.png, freq_ratios_k4.png, "
                         "freq_ratios_k345.png (+ _all_blocks versions). Default 3,4,5. Features are cached, "
                         "so rerunning with new sets only redraws.")
    ap.add_argument("--und-k", nargs="+", metavar="SIZES",
                    help=f"also plot UNDIRECTED graphlet frequency ratios, one figure set per argument, sizes "
                         f"from {UND_SIZES}, e.g. --und-k 5 6 7 8 5,6,7,8 -> freq_ratios_und_k5.png ... "
                         f"freq_ratios_und_k5678.png (+ _all_blocks). Off by default.")
    ap.add_argument("--und-n", type=int, help="BLANT samples per graph and k for --und-k (default: -n)")
    ap.add_argument("--layer", choices=("read", "write"), default="read", help="read = input -> hidden (default)")
    ap.add_argument("--p", type=float, default=0.5, help="threshold folder (default 0.5)")
    ap.add_argument("--blocks", default="all", help="'all' or e.g. '0,8,16' / '0-5'")
    ap.add_argument("--show", default="0,16,31", help="blocks for the ratio and t-SNE panels (default 0,16,31)")
    ap.add_argument("--samples", type=int, default=5, help="graphs per model per block (default 5)")
    ap.add_argument("--show-samples", type=int, default=20, help="graphs per model for --show blocks (default 20)")
    ap.add_argument("-n", type=int, default=1_000_000, help="BLANT k=5 samples per graph (default 1,000,000)")
    ap.add_argument("--precision", metavar="P",
                    help="instead of -n samples, run BLANT's directed k=5 (and k=6) counts with -p P: sample until "
                         "the mean graphlet frequency has P digits of precision (e.g. 2). Much slower. Results go "
                         "to <layer>_p<P>_prec<P>/ so the -n results are kept.")
    ap.add_argument("--blant6", help="blant binary for directed k=6 (--ratio-k with 6); default --blant. Needs "
                                     "canon_maps/directed/canon_list6.txt etc. next to it")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=8, help="graphs processed in parallel (default 8)")
    ap.add_argument("--work", type=Path, help="output root (default data/<model>/random_compare, see layout.py)")
    ap.add_argument("--force", action="store_true", help="recompute cached features")
    args = ap.parse_args()
    args.work = args.work or layout.model_dir_for_graphs(args.graphs) / "random_compare"
    models = ALL_MODELS if args.models == "all" else args.models.split(",")
    if bad := set(models) - set(ALL_MODELS):
        ap.error(f"unknown models {sorted(bad)}; choose from {ALL_MODELS}")
    sizes = tuple(sorted({int(k) for k in args.k.split(",")}))
    if not set(sizes) <= set(ALL_SIZES):
        ap.error(f"--k must be among {ALL_SIZES}")
    ratio_sizes = [sizes]  # freq_ratios.png always uses --k
    for s in args.ratio_k or ["3,4,5"]:
        sz = tuple(sorted({int(k) for k in s.split(",")}))
        if not sz or not set(sz) <= set(ALL_SIZES) | {6}:
            ap.error(f"--ratio-k sizes must be among {ALL_SIZES + (6,)}, got {s!r}")
        if sz not in ratio_sizes:
            ratio_sizes.append(sz)
    und_sizes = []
    for s in args.und_k or []:
        sz = tuple(sorted({int(k) for k in s.split(",")}))
        if not sz or not set(sz) <= set(UND_SIZES):
            ap.error(f"--und-k sizes must be among {UND_SIZES}, got {s!r}")
        if sz not in und_sizes:
            und_sizes.append(sz)
    args.blant6 = args.blant6 or args.blant
    if args.wsl_distro is None:
        args.blant = str(Path(args.blant).expanduser().resolve())
        args.blant6 = str(Path(args.blant6).expanduser().resolve())
    dir6 = any(6 in sz for sz in ratio_sizes)

    block_dirs = {int(b.name[5:]): b for b in sorted((args.graphs / "blocks").glob("block*"))}
    want = set()
    for part in ([str(b) for b in block_dirs] if args.blocks == "all" else args.blocks.split(",")):
        lo, _, hi = part.partition("-")
        want.update(range(int(lo), int(hi or lo) + 1))
    blocks = sorted(want & set(block_dirs))
    show = [b for b in map(int, args.show.split(",")) if b in blocks]
    rows = (block_dirs[blocks[0]] / "nodes.tsv").read_text().splitlines()[1:]
    d = sum("\tresidual_in\t" in r for r in rows)
    ff = sum("\tmlp_hidden\t" in r for r in rows)

    work = args.work / args.graphs.name / (f"{args.layer}_p{args.p:g}" + (f"_prec{args.precision}" if args.precision else ""))
    samp = f"p{args.precision}" if args.precision else f"n{args.n}"  # BLANT stopping rule, in cache file names
    cfg = {"blant": args.blant, "wsl": args.wsl_distro, "n": args.n, "seed": args.seed, "force": args.force, "gd_spread": args.gd_spread,
           "s1_beta": args.s1_beta, "rdpg_rank": args.rdpg_rank,
           "prec": args.precision, "blant6": args.blant6,
           "ids6": layered_ids(args.blant6, args.wsl_distro, 6) if dir6 else {},
           "layer": args.layer, "d": d, "ff": ff, "k5": k5_names(args.blant, args.wsl_distro),
           "ids": blant_ids(args.blant, args.wsl_distro), "und_n": args.und_n or args.n,
           "und_ids": {k: undirected_ids(args.blant, args.wsl_distro, k) for k in sorted({k for s in und_sizes for k in s})},
           "graph_el": {b: str(block_dirs[b] / f"p{args.p:g}" / "graph.el") for b in blocks}}
    jobs = []
    for b in blocks:
        bdir = work / "features" / f"block{b:02d}"
        jobs.append((cfg, b, "LLM", 0, bdir / f"LLM_{FEAT_TAG}_{samp}_r{args.seed}.pkl"))
        for m in models:
            tag = model_tag(m, args)
            for s in range(args.show_samples if b in show else args.samples):
                jobs.append((cfg, b, m, s, bdir / f"{m}{tag}_{FEAT_TAG}_s{s:02d}_{samp}_r{args.seed}.pkl"))
    print(f"{len(blocks)} blocks, {len(jobs)} graphs ({d} inputs x {ff} hidden), {args.jobs} at a time")

    F: dict[tuple[int, str], list[dict]] = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, (job, path) in enumerate(zip(jobs, pool.map(features, jobs)), 1):
            F.setdefault((job[1], job[2]), []).append(pickle.loads(path.read_bytes()))
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} graphs", flush=True)

    ids = dict(cfg["ids"])  # feature key -> (k, BLANT ID), for every directed graphlet we have counts of
    labels = dict(FEATURES)
    if dir6:
        jobs6 = [(*job[:4], job[4].with_name(job[4].name.replace(f"_{FEAT_TAG}_", "_dir6_"))) for job in jobs]
        print(f"directed k=6: {len(jobs6)} graphs, {args.jobs} at a time")
        seen: dict[tuple[int, str], int] = {}
        with ProcessPoolExecutor(args.jobs) as pool:
            for i, (job, path) in enumerate(zip(jobs6, pool.map(features6, jobs6)), 1):
                j = seen[job[1], job[2]] = seen.get((job[1], job[2]), -1) + 1
                F[(job[1], job[2])][j]["counts"].update(pickle.loads(path.read_bytes()))
                if i % 25 == 0 or i == len(jobs6):
                    print(f"  {i}/{len(jobs6)} graphs", flush=True)
        for g, (key, edges) in cfg["ids6"].items():
            ids[key], labels[key] = (6, g), edges
    feat_keys = sorted(ids, key=lambda key: ids[key])

    with (work / "graphlets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "model", "sample"] + feat_keys)
        for (b, m), fs in sorted(F.items()):
            for s, x in enumerate(fs):
                w.writerow([b, m, s] + [f"{x['counts'][k]:.6g}" for k in feat_keys])

    name = f"{args.graphs.name}  {'input -> hidden' if args.layer == 'read' else 'hidden -> output'}  p={args.p:g}%"
    ks = ",".join(map(str, sizes))
    samples_note = f"{args.samples} graphs per model; {args.show_samples} for blocks {args.show}"
    samp_note = f"; BLANT -p {args.precision}" if args.precision else ""
    # one figure pair per size set: --k -> freq_ratios.png, every other set -> freq_ratios_k<sizes>.png
    for i, sz in enumerate(ratio_sizes):
        suffix = "" if i == 0 else "_k" + "".join(map(str, sz))
        kk = ",".join(map(str, sz))
        S, cols = directed_shares(F, ids, sz)
        plot_ratios(S, models, show, cols, work / f"freq_ratios{suffix}.png",
                    f"{name}: k={kk} graphlet frequency ratios (mean +- std over samples){samp_note}")
        plot_ratios(S, models, blocks, cols, work / f"freq_ratios_all_blocks{suffix}.png",
                    f"{name}: k={kk} graphlet frequency ratios, every block (mean +- std; {samples_note}){samp_note}",
                    ncols=8 if len(cols) <= 20 else 4 if len(cols) <= 60 else 2)
    if und_sizes:
        U = und_run(args, cfg, work, blocks, show, models)
        for sz in und_sizes:
            suffix = "_und_k" + "".join(map(str, sz))
            kk = ",".join(map(str, sz))
            within = " (shares within each k)" if len(sz) > 1 else ""
            S, cols = undirected_shares(U, cfg["und_ids"], sz)
            plot_ratios(S, models, show, cols, work / f"freq_ratios{suffix}.png",
                        f"{name}: undirected k={kk} graphlet frequency ratios{within} (mean +- std over samples)",
                        kind="undirected", floor=5e-7)
            plot_ratios(S, models, blocks, cols, work / f"freq_ratios_all_blocks{suffix}.png",
                        f"{name}: undirected k={kk} graphlet frequency ratios{within}, every block "
                        f"(mean +- std; {samples_note})",
                        ncols=8 if len(cols) <= 20 else 4 if len(cols) <= 60 else 2, kind="undirected", floor=5e-7)
        with (work / "graphlet_ids_undirected.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", "blant_id", "edges"])
            for k in sorted(cfg["und_ids"]):
                for g, e in sorted(cfg["und_ids"][k].items()):
                    w.writerow([k, g, e])
    for sz, suffix in ((sizes, ""), (ALL_SIZES, "_k345")):
        kk = ",".join(map(str, sz))
        plot_tsne(F, models, blocks, sz, work / f"tsne_all_blocks{suffix}.png",
                  f"{name}: t-SNE of log relative k={kk} graphlet frequencies, every block ({samples_note})", ncols=8)
    # the ratio plots' x-axis shows BLANT's graphlet IDs; this is the key, sorted by k then ID
    with (work / "graphlet_ids.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "blant_id", "key", "graphlet"])
        for key in feat_keys:
            w.writerow([*ids[key], key, labels[key]])
    rows = plot_measures(F, models, blocks, sizes, work / "measures.png", f"{name}: LLM block vs random models")
    with (work / "measures.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("measure", "block", "model", "value"), *rows])
    plot_tsne(F, models, show, sizes, work / "tsne.png", f"{name}\nt-SNE of log relative k={ks} graphlet frequencies ({args.show_samples} graphs per model)")
    print(f"Wrote figures and CSVs to {work.resolve()}")


if __name__ == "__main__":
    main()
