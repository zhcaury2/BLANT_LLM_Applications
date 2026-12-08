#!/usr/bin/env python3
"""
tidy_csv.py - turn blant_results.csv into a compact, rounded table that is easy to read.

The raw file has one row per (graph, graphlet type), including many all-zero types. This makes one row
per graph and one column per graphlet type, rounded, with types that are zero everywhere dropped.
Your original CSV is never modified. Rounding is for reading only: rows may no longer sum to exactly 1.

  python tidy_csv.py data/Qwen3.5-4B-Base/graphs/blant_results.csv
  python tidy_csv.py a.csv b.csv --decimals 3 --keep-zero

Writes tables/tidy_results.csv (for spreadsheets) and tables/tidy_results.txt (aligned columns, for reading).
"""
from __future__ import annotations

from plot_common import base_parser, block_label, prepare


def main(argv=None) -> int:
    ap = base_parser(__doc__)
    ap.set_defaults(out="tables")
    ap.add_argument("--decimals", type=int, default=4, help="decimal places to round to (default 4)")
    ap.add_argument("--keep-zero", action="store_true", help="keep graphlet types that are zero in every graph")
    args = ap.parse_args(argv)
    df, out, _ = prepare(args)

    d = df[df.k == args.k] if args.k else df
    wide = d.pivot_table(index=["run", "k", "block", "p", "kind"], columns="graphlet_id",
                         values="concentration", aggfunc="mean")
    if not args.keep_zero:
        wide = wide.loc[:, (wide > 0).any()]
    wide.columns = [f"type_{int(c)}" for c in wide.columns]
    wide = wide.round(args.decimals).reset_index()
    wide["block"] = wide.block.map(block_label)
    wide = wide.rename(columns={"kind": "graph"}).sort_values(["run", "k", "block", "p", "graph"], ascending=[True, True, True, True, False])

    wide.to_csv(out / "tidy_results.csv", index=False)
    (out / "tidy_results.txt").write_text(wide.to_string(index=False) + "\n")
    print(wide.to_string(index=False))
    print(f"\nWrote {out}/tidy_results.csv and {out}/tidy_results.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())