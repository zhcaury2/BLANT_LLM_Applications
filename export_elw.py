
#!/usr/bin/env python3
"""Export a full, STD-normalized Qwen MLP graph as ONE weighted edge list per block.

Uses build_graph.py to discover the model, load tensors, and write node IDs.
No sparsification: all 2*d*ff unique edges are exported.

Input -> hidden: sqrt((abs(gate)/std(gate)) * (abs(up)/std(up)))
Hidden -> output: abs(down)/std(down)

This is a nonnegative connection-strength graph, NOT a signed raw-weight graph.
Gate and up have the same endpoints, so their two weights are combined.
Matrix std uses torch.std's default (sample standard deviation), matching
build_graph.py. All operations occur after loading weights as float32.

PowerShell:
  python export_elw.py --model Qwen/Qwen3.5-0.8B-Base --blocks 0
  python export_elw.py --model Qwen/Qwen3.5-0.8B-Base --blocks 0-2 --out data/weighted_normalized

Outputs:
  data/weighted_normalized/<model>/block00/graph.elw
  data/weighted_normalized/<model>/block00/nodes.tsv
  data/weighted_normalized/<model>/block00/stats.json

Format: source_node destination_node normalized_connection_strength
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from build_graph import (
    DEFAULT_MODEL, Weights, find_blocks, load_block, resolve_model,
    select_blocks, write_nodes,
)


def safe_std(tensor: torch.Tensor, name: str) -> torch.Tensor:
    std = tensor.float().std()
    if not torch.isfinite(std) or std <= 0:
        raise ValueError(f'{name} standard deviation is zero or nonfinite')
    return std


def export_normalized_graph(path: Path, gate: torch.Tensor, up: torch.Tensor,
                            down: torch.Tensor, chunk_rows: int = 64) -> dict:
    """Write the complete graph in chunks to avoid a huge edge array in memory.

    Matrices are transposed already by load_block(): gate/up are (d, ff),
    down is (ff, d). Node IDs match build_graph.py's individual-block graphs.
    """
    d, ff = up.shape
    if gate.shape != (d, ff) or down.shape != (ff, d):
        raise ValueError('Unexpected MLP matrix dimensions')

    sg, su, sd = (safe_std(x, n) for x, n in
                  [(gate, 'gate'), (up, 'up'), (down, 'down')])

    stats = {
        'normalization_std': {
            'gate': float(sg), 'up': float(su), 'down': float(sd)
        },
        'connection_score': 'sqrt((abs(gate)/std_gate)*(abs(up)/std_up))',
        'down_score': 'abs(down)/std_down',
        'read_edges': int(d * ff),
        'write_edges': int(ff * d),
        'total_edges': int(2 * d * ff),
    }

    with path.open('w', encoding='utf-8', newline='\n') as f:
        # Input nodes: 0..d-1 ; hidden nodes: d..d+ff-1
        for start in range(0, d, chunk_rows):
            end = min(start + chunk_rows, d)

            scores = torch.sqrt(
                (gate[start:end].float().abs() / sg) *
                (up[start:end].float().abs() / su)
            ).numpy()

            for i, row in enumerate(scores):
                src = start + i
                f.writelines(
                    f'{src} {d + j} {float(value):.9g}\n'
                    for j, value in enumerate(row)
                )

        # Hidden nodes: d..d+ff-1 ; output nodes: d+ff..2*d+ff-1
        for start in range(0, ff, chunk_rows):
            end = min(start + chunk_rows, ff)

            scores = (down[start:end].float().abs() / sd).numpy()

            for i, row in enumerate(scores):
                src = d + start + i
                f.writelines(
                    f'{src} {d + ff + j} {float(value):.9g}\n'
                    for j, value in enumerate(row)
                )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--model',
        default=DEFAULT_MODEL,
        help='Hugging Face model ID or local folder'
    )
    parser.add_argument('--revision', default='main')
    parser.add_argument(
        '--blocks',
        default='0',
        help='Examples: 0, 0,2,4, 0-3, all'
    )
    parser.add_argument(
        '--out',
        type=Path,
        default=Path('data/weighted_normalized')
    )
    parser.add_argument('--chunk-rows', type=int, default=64)

    args = parser.parse_args()

    if args.chunk_rows < 1:
        parser.error('--chunk-rows must be positive')

    model_dir = resolve_model(args.model, args.revision)
    weights = Weights(model_dir)
    prefixes, skipped = find_blocks(weights.keys())
    blocks = select_blocks(list(prefixes), args.blocks, None)

    model_tag = (
        Path(args.model).name if Path(args.model).is_dir()
        else args.model.replace('/', '__')
    )

    if args.revision != 'main':
        model_tag += '@' + args.revision.replace('/', '_')

    root = args.out / model_tag

    print(
        f'Found {len(prefixes)} MLP blocks; '
        f'exporting {blocks}; '
        f'skipped {skipped} unrelated tensors.'
    )

    for block in blocks:
        gate, up, down = load_block(weights, prefixes[block])
        d, ff = up.shape

        dest = root / f'block{block:02d}'
        dest.mkdir(parents=True, exist_ok=True)

        write_nodes(dest / 'nodes.tsv', [
            (0, d, 'Rin', 'residual_in', block),
            (d, ff, 'H', 'mlp_hidden', block),
            (d + ff, d, 'Rout', 'residual_out', block),
        ])

        print(
            f'Block {block}: writing {2*d*ff:,} weighted edges...',
            flush=True
        )

        details = export_normalized_graph(
            dest / 'graph.elw',
            gate, up, down,
            args.chunk_rows
        )

        meta = {
            'model': args.model,
            'revision': args.revision,
            'block': block,
            'residual_width': int(d),
            'mlp_width': int(ff),
            'node_count': int(2*d + ff),
            'weight_format': 'nonnegative, std-normalized scores; no threshold',
            'std_definition': 'torch.std default (sample std, correction=1)',
            **details,
        }

        (dest / 'stats.json').write_text(
            json.dumps(meta, indent=2),
            encoding='utf-8'
        )

        print(f'Saved {dest.resolve()}')


if __name__ == '__main__':
    main()
