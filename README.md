# Dynamic Influence Maximization using GNNs (GLIE) and Graph Transformers

**DTU/CSE/BTP/GP067** | Guide: Dr. Sanjay Kumar

Influence Maximization (IM) selects a small set of *seed* nodes so that information spreads to as many nodes as possible under a diffusion model. Exact IM is NP-hard (Kempe et al., 2003); classical greedy solutions rely on thousands of Monte Carlo (MC) simulations and scale poorly. This project replaces MC simulation with learned neural estimators:

- **GLIE** — the base-paper GNN estimator (Panagopoulos et al., ASONAM 2023) that parameterizes a tight upper bound of Independent Cascade (IC) spread and is trained inductively on small synthetic graphs.
- **GLIE-GT (Proposed)** — a Graph Transformer extension: sparse, edge-probability-conditioned multi-head attention fused with GLIE's diffusion stream via a learned gate, plus temporal seed-history context for dynamic graphs.
- **Classical baselines** — Random, Degree, PageRank, and CELF (Cost-Effective Lazy Forward) greedy selection.
- **Fair evaluation** — all methods scored with 200-trial IC MC verification on 4 real SNAP datasets (2 static, 2 temporal), reporting spread, runtime, and seed-retention (Jaccard) metrics.

## Approach

### 1. Inductive training on synthetic graphs

Both models are trained **inductively** — on small synthetic graphs, deployed zero-shot on real networks up to 40x larger (following the GLIE paper):

- 40 synthetic directed graphs (60-180 nodes) from 3 families: Barabasi-Albert (scale-free), Powerlaw-Cluster (community), Erdos-Renyi (random); 32 train / 8 validation.
- Ground-truth labels: expected IC spread from 200 MC simulations per seed set (`FastICGraph`), with seed sets sampled biased toward high weighted out-degree for informative training.
- 16 samples per graph; 45 epochs; AdamW (lr 2e-3) + cosine annealing; SmoothL1 loss (beta=2.0); gradient clipping; best-val-MAE checkpointing.

### 2. Node features (6-dim input)

| # | Feature | Meaning |
|---|---------|---------|
| 0 | seed bit | 1 if node is in the seed set |
| 1 | weighted out-degree | sum of p(u,v) over outgoing edges |
| 2 | out-degree | raw outgoing edge count |
| 3 | in-degree | raw incoming edge count |
| 4 | 2-hop weighted reachability | weighted out-degree + p-weighted neighbor reach |
| 5 | temporal context | previous-snapshot seed indicator + out-degree delta (0 for static) |

### 3. Models

**GLIE** (`GLIEEstimator`, 33.5K params) — 3-layer message-passing GNN:
`H^(l+1) = ReLU([H^(l), A_in * H^(l)] W^(l))`, where `A_in` propagates along directed edges weighted by p(u,v). Spread = seeds + sum of per-node activation probabilities (sigmoid readout).

**GLIE-GT** (`GLIEGraphTransformer`, 118K params) — 3 sparse multi-head graph-transformer layers (4 heads, hidden 64) where:
- attention runs only over existing directed edges + self-loops (O(E), not O(N^2)),
- keys/values are offset by a learned embedding of the edge's cascade probability p(u,v) — the model can down-weight redundant paths and prioritize key bridges,
- each layer is fused with GLIE's probability-weighted diffusion aggregation through a learned sigmoid gate,
- temporal features (previous seeds, degree delta) are consumed via the feature vector, enabling dynamic-snapshot carry-over.

### 4. Seed selection: neural CELF

`neural_celf_select` runs the CELF lazy-greedy loop with the trained model as the spread oracle instead of MC simulation: batch-evaluate 1-seed spreads for a candidate pool (top ~120 by 2-hop reachability), then greedily add the node with max marginal gain, re-evaluating only stale heap tops. No MC calls at selection time.

### 5. Evaluation protocol

- **Static**: ego-Facebook (4,039N, undirected) and Wiki-Vote (7,115N, directed), budgets k = 5/10/15/20.
- **Dynamic**: CollegeMsg and email-Eu-core-temporal split into 5 chronological snapshots (equal edge-count windows), k = 15; GLIE-GT additionally receives previous-snapshot seed masks and out-degrees.
- All methods share identical Weighted Cascade probabilities p(u,v) = clip(1/in_degree(v), 0.01, 0.5) and are scored with 200-trial IC verification (mean + std). CELF uses 50 MC sims internally with a 100-candidate limit.

## Project Structure

```
├── app.py                    # Streamlit interactive demo dashboard
├── finalize_deliverables.py  # Adds page/slide numbers to report + presentation
├── requirements.txt
├── src/
│   ├── data_loader.py        # SNAP download/cache, WC probabilities, snapshots, synthetic graphs
│   ├── ic_simulator.py       # Fast CSR-based Independent Cascade MC simulator
│   ├── baselines.py          # Random, Degree, PageRank, CELF
│   ├── models.py             # GLIEEstimator, GLIEGraphTransformer, neural CELF selection
│   ├── train.py              # Inductive training on synthetic graphs
│   ├── evaluate.py           # Static + dynamic benchmarks, plots
│   ├── build_report.py       # Generates BTP report (.docx)
│   ├── build_ppt.py          # Generates BTP presentation (.pptx)
│   └── diagrams.py           # Pipeline/architecture diagrams
├── checkpoints/              # Trained glie.pt + glie_gt.pt
├── results/                  # Benchmark JSONs + plots
└── data/                     # SNAP datasets (auto-downloaded, gitignored)
```

## Setup & Execution

```bash
# Python 3.10+ with PyTorch (CPU works; GPU accelerates training)
pip install -r requirements.txt

# 1. Train GLIE and GLIE-GT on synthetic graphs (checkpoints -> checkpoints/)
python -m src.train

# 2. Evaluate all 6 methods on static + dynamic SNAP datasets (results -> results/)
python -m src.evaluate

# 3. Interactive dashboard
streamlit run app.py
```

Datasets download automatically from SNAP on first run into `data/`. On macOS, if Streamlit crashes with a PyTorch file-watcher error, run with `--server.fileWatcherType none`.

## Results (summary)

**Neural speedup over CELF** (ego-Facebook, k=20):

| Method | Spread | Selection time | vs CELF |
|--------|--------|----------------|---------|
| CELF | 1101.21 | 85.65s | 1x |
| GLIE | 1196.35 | 2.77s | 30.9x faster |
| GLIE-GT | 1177.73 | 16.26s | 5.3x faster |

- Both neural estimators match or exceed CELF's spread on dense Facebook while being orders of magnitude faster, with zero MC calls at selection.
- **GLIE-GT gains are conditional**: better spread on directed Wiki-Vote at mid-budgets (k=15: 324.98 vs 298.30) and lower selection variance on Facebook (std 95 vs 116 at k=20); vanilla GLIE excels on dense hub-dominated graphs. On small/mid-scale graphs the IC objective saturates — hub-based selection captures most of the spread, so added transformer capacity yields structure-dependent, not universal, gains.
- **Dynamic IM**: seed sets must turn over across snapshots (Jaccard retention ~0.2 for most methods), motivating GLIE-GT's temporal carry-over features.

Full numbers in `results/static_results.json`, `results/dynamic_results.json`, `results/training_history.json`; plots in `results/plots/`.

## References

1. D. Kempe, J. Kleinberg, and E. Tardos, "Maximizing the spread of influence through a social network," KDD 2003.
2. J. Leskovec et al., "Cost-effective outbreak detection in networks," KDD 2007.
3. G. Panagopoulos, N. Tziortziotis, M. Vazirgiannis, and F. D. Malliaros, "Maximizing influence with graph neural networks," ASONAM 2023, doi:10.1145/3625007.3627293.
4. J. Leskovec and A. Krevl, "SNAP Datasets: Stanford Large Network Dataset Collection," 2014.
