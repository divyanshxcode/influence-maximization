# Dynamic Influence Maximization in Social Networks
## Phase 1 — Baseline Prototype with Independent Cascade Simulation

A complete, reproducible demonstration of classical **Influence Maximization (IM)**
under the **Independent Cascade (IC)** diffusion model, on two real-world
Stanford SNAP networks. Phase 1 implements four seed-selection baselines only:

| Algorithm | Idea |
|---|---|
| **Random** | k nodes drawn uniformly at random. |
| **Degree Centrality** | top-k nodes by in/out/total degree. |
| **PageRank** | top-k nodes by PageRank score (damping configurable). |
| **Greedy (Kempe-Kleinberg-Tardos)** | hill climbing on Monte Carlo estimated influence spread. |

> **Scope note.** CELF, GLIE (GNN-based estimation) and the proposed Graph
> Transformer approach are **later phases**. The code is deliberately modular
> (`src/seed_selection.py` registry) so those slot in without restructuring.

---

## 1. Project Overview

Influence Maximization selects a small set of *seed* users so that information
spreads to as many nodes as possible. This project:

1. downloads and caches two SNAP datasets (directed + undirected),
2. runs the **Independent Cascade** model from scratch (NumPy/NetworkX only),
3. compares four seed-selection strategies with **1,000-simulation Monte Carlo**
   evaluation per seed set,
4. produces publication-quality figures, CSV/JSON results, unit tests and an
   interactive **Streamlit** dashboard.

No deep-learning or GPU dependencies (PyTorch/TensorFlow/PyG are **not** used).

## 2. Research Problem

Given a graph $G=(V,E)$ and a seed budget $k$, find
$$S^* = \arg\max_{S \subseteq V, |S|=k} \; \sigma(S),$$
where $\sigma(S)$ is the expected number of nodes activated by an IC process
seeded at $S$. Exact optimization is NP-hard (Kempe et al., 2003); classical
approaches use greedy hill climbing, heuristics (degree, PageRank) or, in later
phases of this project, learned estimators (GLIE / Graph Transformers).

The eventual research pipeline augments this baseline with **dynamic** IM using
GNNs and Graph Transformers — this repository is its reproducible Phase 1 core.

## 3. Independent Cascade Model

1. All seeds are active at round 0.
2. In each round, every node activated in the *previous* round gets **one**
   chance to activate each still-inactive out-neighbor.
3. Each attempt succeeds independently with probability $p$.
4. Nodes activate at most once; the process stops when no new nodes activate.

For **directed** graphs propagation follows edge direction; **undirected**
datasets are stored with arcs in both directions, so one direction-aware
simulator handles both cases.

## 4. Mathematical Formulation

* Expected spread: $\sigma(S) = \mathbb{E}[\ |Activated(S)|\ ] = \frac{1}{R}\sum_{r=1}^{R} |A_r(S)|$,
  estimated with $R$ Monte Carlo runs (`mc_simulations`).
* Greedy marginal gain: $MG(v \mid S) = \sigma(S \cup \{v\}) - \sigma(S)$.
* PageRank: $PR(u) = \frac{1-\alpha}{n} + \alpha \sum_{v \in N^-(u)} \frac{PR(v)}{\deg^+(v)}$,
  with damping $\alpha = 0.85$ default, solved by NetworkX power iteration.
* Degree: $\deg^+(u)$ (out, default for Wiki-Vote), $\deg^-(u)$ (in), or
  $\deg^+(u)+\deg^-(u)$ (total) — configurable.

## 5. Datasets (Stanford SNAP)

| Dataset | Download | Nodes | Edges | Type |
|---|---|---|---|---|
| **Wiki-Vote** | https://snap.stanford.edu/data/wiki-Vote.txt.gz | 7,115 | 103,689 | directed voting network (Wikipedia users) |
| **ca-HepTh** | https://snap.stanford.edu/data/ca-HepTh.txt.gz | 9,875 | 25,973 | undirected co-authorship network (hep-th) |

Parsing: comment lines (`#`) skipped, malformed lines counted, self-loops
dropped and reported, duplicate edges collapse, directedness preserved.
Downloads are cached in `data/raw/`, parsed edge lists in `data/processed/`
so nothing is fetched twice. Network failures raise a clear `DownloadError`
with manual-download instructions.

## 6. Algorithm Explanations

* **Random** — baseline floor; reproducible via the master random seed.
* **Degree** — why a good baseline: high-degree nodes can activate many
  neighbors in one hop and the score is free to compute; but it ignores the
  network beyond one hop and never beats structure-aware methods in general.
* **PageRank** — global structural importance, cheap, respects directionality.
* **Greedy** — near-optimal (approx. $(1-1/e)$ guarantee) but expensive:
  $k$ iterations × $O(n)$ candidates × `greedy_mc_simulations` MC runs. It is
  therefore executed on a **sampled subgraph** (default 400 nodes) drawn via a
  seeded random walk with teleportation (keeps connectivity; see
  `src/preprocessing.py`). *CELF (Phase 2) removes the redundant evaluations.*

## 7. Installation

```bash
# macOS / Windows, Python 3.10+
pip install -r requirements.txt
```

The project has no GPU or deep-learning dependencies and runs comfortably on a
16 GB laptop. (Developed on Python 3.13 — works on 3.10+.)

## 8. Run Experiments

```bash
# Defaults: wiki-vote, p=0.1, k=5..30, 1000 eval MC, 100 greedy MC, 400-node subgraph
python main.py

# Other datasets / parameters
python main.py --dataset ca-hepth --p 0.05
python main.py --k 5 10 15 --mc-simulations 200 --greedy-mc 50
python main.py --full-graph --k 5 10        # scalable algos on the FULL dataset
```

Outputs: `output/results/<tag>.csv|json`, figures in `output/figures/`.

## 9. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

Sidebar controls: dataset, activation probability $p$, seed budget $k$, MC
counts, subgraph size, random seed, degree metric, PageRank damping. Main
sections: dataset overview, four-algorithm comparison (single $k$), visual
analytics ($k$-sweep), and round-by-round IC propagation for one algorithm.
Heavy computations are cached by their full parameter fingerprint.

## 10. Generate Plots and Results (CLI)

`python main.py` writes all five figures to `output/figures/`:

1. `01_spread_vs_k.png` — spread vs seed budget (the primary result).
2. `02_spread_bar.png` — comparison bar chart at the middle budget.
3. `03_execution_time.png` — wall-clock time (greedy visibly dominates).
4. `04_propagation.png` — round-by-round IC propagation on a small sample.
5. `05_greedy_marginal_gain.png` — marginal gain per greedy iteration.

Results land in `output/results/` as CSV + JSON. **No number is hardcoded** —
all values come from actual IC simulations.

## 11. Configuration Parameters (`config.py` / CLI / dashboard)

| Parameter | Default | Meaning |
|---|---|---|
| `dataset` | `wiki-vote` | `wiki-vote` or `ca-hepth` |
| `activation_prob` | `0.1` | IC edge activation probability $p$ |
| `seed_budgets` | `[5,10,15,20,25,30]` | evaluated $k$ values |
| `mc_simulations` | `1000` | MC runs for final evaluation |
| `greedy_mc_simulations` | `100` | MC runs inside greedy selection |
| `subgraph_size` | `400` | sampled subgraph size (greedy tractability) |
| `use_subgraph` | `True` | all algorithms share the same sampled subgraph |
| `random_seed` | `42` | master reproducibility seed |
| `degree_metric` | `out` | `in` / `out` / `total` |
| `pagerank_damping` | `0.85` | PageRank damping factor |

**Fairness guarantees in experiments**: the same working graph, same $p$, same
MC count, and a common random number stream per $k$ are used for every
algorithm. Sweep mode (`run_sweep`) computes greedy **once** at the largest $k$
and slices prefixes — identical seed sets and gains to per-$k$ runs, verified by
test.

## 12. Known Limitations

* Greedy is run on a sampled subgraph; subgraph results are **labeled** and are
  not comparable to full-dataset numbers (the dashboard/CSV state this).
* Independent Cascade assumes pairwise, equal-probability activations — a
  simplification (no time decay, no repeated exposure, no echo chambers).
* Monte Carlo estimates have variance; standard deviation is reported.
* `ca-HepTh` is a collaboration network — the IC interpretation is illustrative.

## 13. Current Scope and Future Work

**Phase 1 (this repo):** IC simulator, Random/Degree/PageRank/Greedy baselines,
experiment runner, five figures, results export, dashboard, 49 unit tests.

**Phase 2+:** CELF lazy-evaluation; **GLIE** (GNN-based influence estimation)
as the base paper; **Graph Transformer** attention for *dynamic* networks
(structural/temporal changes); model comparison vs these baselines on the same
benchmarks.

---

## Example: Quick Configuration

```bash
python main.py --dataset ca-hepth --p 0.05 --k 5 10 15 20 --mc-simulations 500 --greedy-mc 50 --subgraph-size 300
```

## Sample Results (full default run — wiki-vote, p=0.1, MC=1000, 400-node subgraph)

Average influence spread (MC mean, 1000 simulations):

| k | Random | Degree | PageRank | Greedy |
|---:|---:|---:|---:|---:|
| 5 | 36.7 | 83.5 | 16.6 | 79.7 |
| 10 | 43.8 | 97.9 | 39.7 | 97.2 |
| 15 | 30.9 | 105.0 | 64.9 | 106.8 |
| 20 | 77.7 | 110.3 | 74.4 | 116.5 |
| 25 | 92.0 | 120.9 | 81.9 | 123.9 |
| 30 | 91.7 | 126.0 | 87.6 | 131.8 |

Selection time (all k): greedy **728s**, everything else `≤ 0.1s`.
Greedy's k=30 seeds (original SNAP ids): `[1427, 724, 5921, 2283, 3870, 2080, 4122, 3144, 2367, 290, ...]`.

File: `output/results/wiki-vote_k5-30_p0.1_mc1000_sub400.csv|json`. Reproduce with
`python main.py` (same seed → identical numbers). Run `python main.py --dataset ca-hepth`
for the second network.

## Repository Layout

```
influence-maximization/
├── config.py               # all parameters + dataset registry
├── main.py                 # CLI entry point
├── src/
│   ├── data_loader.py      # SNAP download/parse/cache/stats
│   ├── preprocessing.py    # connected subgraph sampling (random walk)
│   ├── ic_model.py         # Independent Cascade + Monte Carlo
│   ├── seed_selection.py   # Random, Degree, PageRank, Greedy
│   ├── experiment.py       # fair experiment runner (run_experiment / run_sweep)
│   ├── metrics.py          # spread evaluation
│   └── visualization.py    # five publication figures
├── dashboard/app.py        # Streamlit interface
├── notebooks/demo.ipynb    # walkthrough notebook
├── tests/                  # pytest suite (49 tests)
├── data/{raw,processed}/   # cached download + parsed edge lists
└── output/{figures,results}/
```

## Testing

```bash
pytest -q            # 49 tests, no network/GPU needed
```

Covers: direction-aware activation, undirected propagation, empty/single-node
graphs, multiple seeds, p=0 / p=1, all-activated termination, reproducibility,
invariant checks (activation-once, spread bounds, termination), valid seed sets
for every algorithm, SNAP parsing, caching, failed downloads, and
experiment-level sweep equivalence.
