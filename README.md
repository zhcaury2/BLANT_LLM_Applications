# BLANT_LLM_Applications

Authors: Calvin Zhang, Benjamin Thai, Shawn Lee

This project focused on analyzing the graph structure of large language models (LLMs) using [BLANT](https://github.com/waynebhayes/BLANT). It converts transformer MLP weight matrices from models such as Qwen and Llama into thresholded, unweighted graphs, then analyzes their graphlet distributions across blocks, sparsity thresholds, and random graph baselines. The project investigates local connectivity patterns and structural similarities within and between language models.

## Scripts

### Graph Generation

- **`build_graph.py`** — Converts transformer MLP weights into thresholded binary edge lists (`.el`), with optional random-weight controls.
- **`export_elw.py`** — Exports MLP weights as weighted edge lists (`.elw`).
- **`graph_weights.py`** — Visualizes weight distributions and edge survival across different thresholds.

### BLANT Analysis

- **`run_blant.py`** — Runs BLANT on generated graphs and collects graphlet concentrations into a CSV file.
- **`compare_read_edges.py`** — Compares read-layer graphlet distributions across transformer blocks using similarity heatmaps and count plots.
- **`compare_write_edges.py`** — Performs the same analysis for write-layer connections.
- **`compare_random.py`** — Evaluates how well different random graph models reproduce the structural properties of LLM graphs.
- **`compare_random_thresholds.py`** — Compares random graph model performance across multiple sparsity thresholds.
- **`threshold_sensitivity.py`** — Analyzes how graphlet frequencies, rankings, and similarities change with threshold selection.

### Visualization

- **`draw_graphlets.py`** — Draws canonical BLANT graphlet structures using bipartite layouts.
- **`plot_results.py`** — Plots graphlet concentrations across thresholds and transformer blocks.
- **`tidy_csv.py`** — Converts BLANT results into compact, readable CSV and text tables.

### Additional Plots (`extra_plots/`)

- **`plot_compare.py`** — Compares trained-model and random-control graphlet concentrations.
- **`plot_depth.py`** — Visualizes graphlet concentrations across transformer depth.
- **`plot_tvd.py`** — Measures total variation distance between trained and random-control graphlet distributions.
- **`__init__.py`** — Marks the directory as a Python package.

### Utility Modules

- **`layout.py`** — Defines common output directory conventions for model experiments.
- **`plot_common.py`** — Provides shared data-loading and plotting utilities.

## Requirements

Install the Python dependencies using:

```bash
pip install -r requirements.txt
```

Graphlet analysis additionally requires a working installation of [BLANT](https://github.com/waynebhayes/BLANT).

## Results

The `results/` directory contains selected visualizations, including graphlet comparisons and neuron degree distributions for Qwen and Llama transformer blocks.