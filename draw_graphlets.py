
#!/usr/bin/env python3
"""
Draw BLANT graphlets from hardcoded IDs using bipartite layouts.

Reads BLANT's canon_list files and generates:
  1. An individual PNG for each graphlet
  2. A combined PNG for each graphlet size (k)

Graphlets are displayed in the order specified in GRAPHLETS

Requires:
    pip install networkx matplotlib
    canon_list_7.txt and canon_list_8.txt to be already built

Run:
    python draw_graphlets.py
"""

from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx


BLANT_DIR = Path.home() / "BLANT"

OUTPUT_DIR = Path("data/graphlet_images")

# Change graphlets drawn here
GRAPHLETS = {
    5: [10,14,4,16,18],
    6: [24,48,14,56,23,5,26,57,30,75],
    7: [135,96,80,34,98,18,224,44,33,6],
    8: [215,1276,251,210,120,418,1267,146,22,62],
}

COLUMNS = 3

LEFT_COLOR = "blue"
RIGHT_COLOR = "orange"
EDGE_COLOR = "gray"


def load_canonical_graphlets(k):
    candidates = [
        BLANT_DIR / "canon_maps" / f"canon_list{k}.txt",
        BLANT_DIR / "canon_maps" / f"canon_list_{k}.txt",
    ]

    path = next(
        (p for p in candidates if p.exists()),
        None
    )

    if path is None:
        raise FileNotFoundError(
            f"Cannot find canon_list for k={k}. "
            f"Checked: {candidates}"
        )

    lines = path.read_text().splitlines()

    entries = [
        line.strip()
        for line in lines[1:]
        if line.strip()
    ]

    graphs = {}

    for graphlet_id, line in enumerate(entries):
        parts = line.split()

        if len(parts) < 3:
            raise ValueError(
                f"Invalid canonical entry: {line}"
            )
        edge_count = int(parts[2])

        graph = nx.Graph()
        graph.add_nodes_from(range(k))

        for edge in parts[3:]:
            u, v = map(int, edge.split(","))
            graph.add_edge(u, v)

        if graph.number_of_edges() != edge_count:
            raise ValueError(
                f"Graphlet {graphlet_id} has an "
                f"unexpected edge count"
            )

        graphs[graphlet_id] = graph

    return graphs


def bipartite_positions(graph):
    """
    Arrange bipartite graph nodes in two vertical columns.

    Left partition: x = 0
    Right partition: x = 1

    Returns None if the graph is not bipartite.
    """

    if not nx.is_bipartite(graph):
        return None

    colors = nx.bipartite.color(graph)

    left = sorted(
        node for node, color in colors.items()
        if color == 0
    )

    right = sorted(
        node for node, color in colors.items()
        if color == 1
    )

    def y_positions(nodes):
        n = len(nodes)

        if n == 0:
            return []

        if n == 1:
            return [0.5]

        return [
            1.0 - i / (n - 1)
            for i in range(n)
        ]

    pos = {}

    for node, y in zip(left, y_positions(left)):
        pos[node] = (0.0, y)

    for node, y in zip(right, y_positions(right)):
        pos[node] = (1.0, y)

    return pos


def draw_graph(
    graph,
    ax,
    graphlet_id,
    k,
    rank=None,
    total=None
):
    """Draw one graphlet with bipartite layout and ranking."""

    pos = bipartite_positions(graph)

    if pos is None:
        pos = nx.spring_layout(
            graph,
            seed=42,
            iterations=150
        )

        node_colors = LEFT_COLOR
        layout_label = "Non-bipartite"

    else:
        colors = nx.bipartite.color(graph)

        node_colors = [
            LEFT_COLOR if colors[node] == 0
            else RIGHT_COLOR
            for node in graph.nodes()
        ]

        layout_label = "Bipartite"

    nx.draw_networkx(
        graph,
        pos=pos,
        ax=ax,
        node_size=450,
        node_color=node_colors,
        edge_color=EDGE_COLOR,
        width=2,
        font_size=10,
        font_color="white",
        with_labels=True
    )

    if rank is not None and total is not None:
        ranking = f"Rank #{rank}"

        title = (
            f"#{rank}: Graphlet {graphlet_id}\n"
            f"{ranking} | {graph.number_of_edges()} edges"
        )

    else:
        title = (
            f"Graphlet {graphlet_id}\n"
            f"{graph.number_of_edges()} edges"
        )

    ax.set_title(title, fontsize=11)

    ax.axis("off")



def save_individual(
    graph,
    graphlet_id,
    k,
    folder,
    rank,
    total
):
    """Save one graphlet as an individual PNG."""

    fig, ax = plt.subplots(figsize=(4, 4))

    draw_graph(
        graph,
        ax,
        graphlet_id,
        k,
        rank=rank,
        total=total
    )

    fig.suptitle(
        f"BLANT k={k}",
        fontsize=13
    )

    fig.tight_layout()

    path = folder / f"k{k}_id{graphlet_id}.png"

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return path



def save_montage(graphs, ids, k, folder):
    """
    Combine graphlets into a ranked montage.
    """

    cols = min(COLUMNS, len(ids))
    rows = math.ceil(len(ids) / cols)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4 * cols, 4 * rows),
        squeeze=False
    )

    for index, graphlet_id in enumerate(ids):

        row = index // cols
        col = index % cols

        draw_graph(
            graphs[graphlet_id],
            axes[row][col],
            graphlet_id,
            k,
            rank=index + 1,
            total=len(ids)
        )

    for index in range(len(ids), rows * cols):

        row = index // cols
        col = index % cols

        axes[row][col].axis("off")

    fig.suptitle(
        f"BLANT Graphlets (k={k})",
        fontsize=17
    )

    fig.tight_layout()

    path = folder / f"graphlets_k{k}_combined.png"

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return path



def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for k, ids in GRAPHLETS.items():

        if not ids:
            continue

        print(f"\nProcessing k={k}...")

        graphs = load_canonical_graphlets(k)

        folder = OUTPUT_DIR / f"k{k}"

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        for graphlet_id in ids:
            if graphlet_id not in graphs:
                raise ValueError(
                    f"Invalid graphlet ID {graphlet_id} "
                    f"for k={k}"
                )

        for index, graphlet_id in enumerate(ids):

            graph = graphs[graphlet_id]

            path = save_individual(
                graph,
                graphlet_id,
                k,
                folder,
                rank=index + 1,
                total=len(ids)
            )

            print(f"Saved {path}")

        combined = save_montage(
            graphs,
            ids,
            k,
            folder
        )

        print(f"Combined image: {combined}")


if __name__ == "__main__":
    main()
