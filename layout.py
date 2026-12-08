"""Where each model's outputs live (imported by the other scripts; not run directly).

Everything for one model sits under data/<model>/, e.g. data/Qwen3.5-4B-Base/:

    graphs/                   build_graph.py output: <run>/ and <run>__random-init/, plus
                              run_blant.py's blant_results.csv
    stacked_control/          stacked whole-model graphs and their controls
    random_compare/           compare_random.py           (<run>/<layer>_p<P>/)
    random_threshold_sweep/   compare_random.py per threshold + compare_random_thresholds.py
    read_compare/             compare_read_edges.py
    write_compare/            compare_write_edges.py
    threshold_sensitivity/    threshold_sensitivity.py

<model> is the model's name without its owner: "Qwen/Qwen3.5-4B-Base" -> "Qwen3.5-4B-Base",
"unsloth/Llama-3.2-3B" -> "Llama-3.2-3B". <run> is build_graph.py's run name
("<owner>__<model>__gate-<rule>"), kept inside the model folder because the scripts tell a run
and its __random-init control apart by that name.
"""
from __future__ import annotations

from pathlib import Path

DATA = Path("data")


def model_name(model_or_run: str) -> str:
    """'Qwen/Qwen3.5-4B-Base', 'Qwen__Qwen3.5-4B-Base__gate-combined[__random-init]' or a local
    folder -> 'Qwen3.5-4B-Base'."""
    s = str(model_or_run).rstrip("/\\")
    if "__" in s and "/" not in s and "\\" not in s:
        parts = s.split("__")
        return parts[1] if len(parts) > 1 else parts[0]
    return Path(s).name.split("@")[0]


def model_dir(model_or_run: str) -> Path:
    return DATA / model_name(model_or_run)


def model_dir_for_graphs(graphs: Path) -> Path:
    """The model folder for a build_graph.py run folder (data/<model>/graphs/<run>), falling back to
    data/<model from the run name> when the run sits somewhere else."""
    graphs = Path(graphs)
    if graphs.parent.name == "graphs":
        return graphs.parent.parent
    return model_dir(graphs.name)
