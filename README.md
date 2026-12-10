# Dynamic Influence Maximization using GNNs (GLIE) and Graph Transformers

**DTU/CSE/BTP/GP067** | Guide: Dr. Sanjay Kumar

Influence Maximization (IM) selects a small set of *seed* nodes so that information spreads to as many nodes as possible under a diffusion model. This project implements and benchmarks:

- **GLIE** — the base-paper GNN estimator (Panagopoulos et al., ASONAM 2023) that parameterizes a tight upper bound of Independent Cascade (IC) spread and replaces Monte Carlo simulation.
- **GLIE-GT (Proposed)** — a Graph Transformer extension: sparse, edge-probability-conditioned multi-head attention fused with GLIE's diffusion stream via a learned gate, plus temporal seed-history context for dynamic graphs.
- **Classical baselines** — Random, Degree, PageRank, and CELF (Cost-Effective Lazy Forward) greedy selection.
- **Fair evaluation** — all methods scored with 200-trial IC Monte Carlo verification on 4 real SNAP datasets (2 static, 2 temporal), with runtime, spread, and seed-retention (Jaccard) metrics.

## Project Structure

- `src/data_loader.py` — Downloads & caches SNAP static (`ego-Facebook`, `Wiki-Vote`) and temporal (`CollegeMsg`, `email-Eu-core-temporal`) datasets, builds dynamic snapshots, and generates small synthetic graphs for inductive training.
- `src/ic_simulator.py` — Fast CSR-based Independent Cascade Monte Carlo simulator.
- `src/baselines.py` — Random, Degree, PageRank, and Cost-Effective Lazy Forward (CELF) greedy selection.
- `src/models.py` — PyTorch implementations of `GLIEEstimator` (Base Paper), `GLIEGraphTransformer` (`GLIE-GT`, Proposed), and batched neural CELF selection.
- `src/train.py` — Inductive training on synthetic graphs with Monte Carlo IC labels.
- `src/evaluate.py` — End-to-end static & dynamic evaluation + plot generation.
- `app.py` — Interactive Streamlit live demo dashboard.

## Setup & Execution

```bash
# Python 3.10+ with PyTorch (CPU is fine; GPU accelerates training)
pip install -r requirements.txt

# 1. Train GLIE and GLIE-GT on synthetic graphs (checkpoints -> checkpoints/)
python -m src.train

# 2. Evaluate all 6 methods on static + dynamic SNAP datasets (results -> results/)
python -m src.evaluate

# 3. Interactive dashboard
streamlit run app.py
```

Datasets are downloaded automatically from SNAP on first run into `data/`.

## Results (summary)

- **Neural speedup:** on ego-Facebook (k=20), GLIE selects seeds in 2.77s and GLIE-GT in 16.26s vs CELF's 85.65s — up to 30.9x faster, with spread matching or exceeding CELF.
- **GLIE-GT gains are conditional:** better spread on directed Wiki-Vote at mid-budgets and lower selection variance on dense Facebook; vanilla GLIE excels on dense hub-dominated graphs.
- **Dynamic IM:** seed sets must turn over across snapshots (Jaccard retention ~0.2 for most methods), motivating GLIE-GT's temporal carry-over features.

Full numbers in `results/static_results.json`, `results/dynamic_results.json`, and plots in `results/plots/`.

## References

1. D. Kempe, J. Kleinberg, and E. Tardos, "Maximizing the spread of influence through a social network," KDD 2003.
2. J. Leskovec et al., "Cost-effective outbreak detection in networks," KDD 2007.
3. G. Panagopoulos, N. Tziortziotis, M. Vazirgiannis, and F. D. Malliaros, "Maximizing influence with graph neural networks," ASONAM 2023.
4. J. Leskovec and A. Krevl, "SNAP Datasets: Stanford Large Network Dataset Collection," 2014.
