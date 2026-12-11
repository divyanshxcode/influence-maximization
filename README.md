# Dynamic Influence Maximization in Social Networks using GNNs (`GLIE`) and Sparse Graph Transformers (`GLIE-GT`)

**DTU/CSE/BTP/GP067** — Divyansh Singh, Garvit Gandhi, Kartikey Jindal  
**Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, Delhi Technological University (DTU)

This repository implements an end-to-end **inductive Graph Neural Network (`GLIE`) and Sparse Edge-Conditioned Graph Transformer (`GLIE-GT`)** framework for **Static and Dynamic Influence Maximization (IM)** under **Weighted Cascade (WC)**, **Constant-Probability Independent Cascade (`p = 0.10`)**, **Linear Threshold (`LT`)**, **Frequency-Weighted Dynamic Snapshots**, and **Continuous Time-Respecting Cascades**, accompanied by a conference paper (`paper/main.tex`), pretrained checkpoints, verified CPU/CUDA benchmark logs, and a Streamlit interactive demo (`app.py`).

---

## Key Contributions & Architecture (`src/models.py`)

- **Scale-Invariant 6D Structural Node Features:** Normalized seed indicator, log weighted out-degree, log out/in-degrees, log 2-hop reachability proxy, and dynamic node continuity indicator (`compute_node_structural_features`), preventing activation collapse between small synthetic training graphs ($60\text{--}300$ nodes) and large SNAP networks ($4\text{K--}76\text{K}$ nodes).
- **Analytical 4-Hop IC Union Upper-Bound Masking:** Log-space iterative reachability upper bound (`_compute_union_upper_bound`) guaranteeing zero phantom readout contribution beyond $4$ hops from the seed set (exact on directed trees), using a PyTorch 2.14+ safe straight-through clamp.
- **Sparse Edge-Conditioned Graph Transformer (`GLIE-GT`, 129,929 params):** $3$-layer $\mathcal{O}(|E|)$ directed Graph Transformer (`hidden_dim=64`, `num_heads=4`) with edge-feature attention biases & sigmoid value gates, parallel diffusion gating, and cross-snapshot temporal state carry-over ($H_{t-1} \to H_t$) via `global_id` alignment.
- **Block-Greedy Gradient-Guided Seed Selection (`neural_adaptive_select`):** Runs $\lceil k / b \rceil$ passes using gradient sensitivity $\nabla_{\mathbf{s}} \hat{\sigma}(\mathbf{s})$ with batched marginal verification over top-$\max(M, b)$ candidates (`b = 1` standard; `b = 2, 4` block-greedy speedup).
- **Multi-Regime & Baseline Suite:** Includes `Random`, `Degree`, `PageRank`, `CELF`, martingale `IMM`, `Static-Freeze`, `UBI`, `GNNRanker`, `GLIEEstimator`, and external PyTorch Geometric RL baselines (`S2V-DQN`, pretrained `ToupleGDD`, and WC fine-tuned `ToupleGDD-FT`).

---

## Highlight Benchmark Results (`results/*.json`)

### 1. Static Weighted Cascade ($k = 20$, 5-seed mean spread; Tesla T4 GPU & Apple M4 CPU timings)

| Dataset | $\|V\|$ / $\|E\|$ | `IMM` (CPU) | `GLIE-GT` ($b=1$) | `GLIE-GT` ($b=4$) | `ToupleGDD-FT` | `S2V-DQN` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ego-Facebook` | 4,039 / 176,468 | 1199.93 (11.25s) | 1186.55 (3.51s T4 / 13.45s CPU) | **1186.24 (1.66s T4 / 3.42s CPU)** | 1183.48 | 1155.36 |
| `Wiki-Vote` | 7,115 / 103,689 | 453.37 (0.91s) | 455.31 (2.53s T4 / 8.77s CPU) | **456.23 (0.97s T4 / 2.22s CPU)** | 444.01 | 126.37 |
| `CA-HepTh` | 9,877 / 51,946 | 488.05 (0.77s) | 476.81 (1.85s T4 / 7.47s CPU) | **475.50 (0.68s T4 / 1.92s CPU)** | 409.95 | — |
| `CA-GrQc` | 5,242 / 28,968 | 361.45 (0.78s) | 354.54 (1.10s T4 / 3.75s CPU) | **348.50 (0.43s T4 / 0.91s CPU)** | 346.85 | — |
| `Email-Enron` | 36,692 / 367,662 | 11023.99 (244.72s) | 10567.29 (12.95s T4) | **10575.38 (4.38s T4, $55.9\times$ faster)** | — | — |
| `soc-Epinions1` | 75,879 / 508,837 | 8591.86 (55.99s) | 8521.65 (23.31s T4) | **8477.17 (5.59s T4, $10.0\times$ faster)** | — | — |

### 2. Cross-Regime, Dynamic Snapshots, Statistical Stability & Interpretability
- **Selector Isolation & 10,000-MC Paired Wilcoxon Tests:** Separating `GLIE (CELF)` (`495.45` on `CA-HepTh`, `362.76` on `CA-GrQc`) from `GLIE (Adaptive)` shows gradient-guided adaptive search cuts decoding latency by $2.4\times\text{--}4.5\times$ while $3$-seed training stability confirms low initialization variance (`val_mae = 0.7394 ± 0.0111`, `ego-Facebook = 1196.58 ± 2.88`).
- **Linear Threshold (`CollegeMsg-T1`, `LT`):** `GLIE-GT` ranks **#1 overall** with `394.06 ± 1.09` spread in `0.60s` (beating CRN `CELF-LT` at `370.44`).
- **Constant-IC (`p = 0.10`, `CA-GrQc`):** `GLIE-GT` achieves `458.87 ± 1.14`, avoiding the ranking collapse of single-pass `GNNRanker` (`134.49`) and outperforming CRN `CELF` (`395.86`).
- **High-Budget (`k = 50`, `CA-GrQc`):** Fine-tuning on $k \le 55$ (`GLIE-GT-HighK`, `checkpoints/glie_gt_k50.pt`) raises spread from `599.80` to **`615.59 ± 2.72`** (`+15.8` nodes).
- **Dynamic 5-Snapshot Sequences ($k = 15$, 5-seed WC):** On `CollegeMsg`, `GLIE-GT` reaches **`323.80 ± 1.34`** in `0.43s` T4 (beating `IMM` `321.85`); on `sx-mathoverflow`, `1973.47 ± 14.18` in `1.53s` vs. `IMM` `7.52s` (and `2339.7` vs. `Static-Freeze` `1484.04` at $T_5$). Under repeat-interaction **frequency weighting**, `GLIE-GT` runs $8.1\times$ faster than `IMM` on `CollegeMsg` (`0.47s` vs `3.79s`) and $25.0\times$ faster on `sx-mathoverflow` (`1.43s` vs `35.83s`).
- **Continuous `TimeRespectingICGraph`:** Validates topology-dependent freshness—`Static-T1` leads bursty `CollegeMsg` (`p=0.08`: `835.74` vs `803.61–810.09`), while dynamic re-seeding outperforms `Static-T1` and `IMM (Dyn)` on hub-shifting `email-Eu-core-temporal` (`p=0.02`: `GLIE-GT` **`615.34 ± 1.01`** and `GLIE` **`616.59 ± 0.90`** vs `IMM` `611.81` and `Static-T1` `610.73`).
- **Controlled Attention Interpretability (`RQ4` + Untrained Null):** Under equal-probability `Constant-IC (p=0.10)` on `CA-HepTh`, an untrained Transformer stays flat (`0.975` bridges vs `0.980` triangles), whereas trained `GLIE-GT` reaches **`4.05x` median** (`1.032` vs `0.255`) and **`2.23x` mean** (`1.873` vs `0.840`) bridge selectivity. *(On `ego-Facebook`, hub-spoke amplification raises even untrained bridge means to `5.690`, explaining the `25.001` raw mean.)*

---

## Repository Structure

```text
├── app.py                               # Interactive Streamlit dashboard
├── colab_cuda_runner.ipynb              # Tesla T4 CUDA benchmark & baseline runner notebook
├── HANDOVER.md                          # Detailed technical handover & reproduction guide
├── requirements.txt                     # Python dependencies
├── checkpoints/
│   ├── glie.pt                          # Trained GLIE baseline
│   ├── glie_gt.pt                       # Primary trained GLIE-GT model
│   ├── glie_gt_k50.pt                   # High-budget (k <= 55) fine-tuned GLIE-GT
│   └── gnn_rank.pt                      # Single-pass GNNRanker baseline
├── src/
│   ├── data_loader.py                   # Auto-downloads/caches 9 SNAP datasets + synthetic generators
│   ├── ic_simulator.py                  # FastICGraph, FastLTGraph, and TimeRespectingICGraph
│   ├── baselines.py                     # Random, Degree, PageRank, CELF, IMM, Static-Freeze, UBI
│   ├── models.py                        # GLIEEstimator, GLIEGraphTransformer, GNNRanker, selection algorithms
│   ├── train.py                         # Offline inductive training -> checkpoints/
│   ├── evaluate.py                      # Static, dynamic, and Constant-IC benchmarks + plots
│   ├── ablations.py                     # Architecture ablations + confounder-controlled attention study
│   ├── extra_benchmarks.py              # Seed diversity, k=50, LT model, M-sensitivity, cascade case study
│   ├── extensions.py                    # GLIE-GT-HighK, Enron/Epinions1, block-greedy Pareto, 5-seed dynamic, freq/time-respecting IC
│   ├── diagrams.py                      # Generates vector architecture & pipeline diagrams
│   ├── build_report.py / build_ppt.py   # BTP report (.docx) and slides (.pptx) generators
├── external_baselines/
│   ├── eval_touplegdd.py                # Evaluates pretrained S2V-DQN and ToupleGDD sequentially
│   └── finetune_touplegdd.py            # Fine-tunes ToupleGDD on Weighted-Cascade RL episodes
├── results/                             # All JSON benchmark logs and plots/
└── paper/
    ├── main.tex                         # IEEEtran conference paper source (8 pages compiled)
    ├── references.bib                   # 32 BibTeX references
    └── figures/                         # Vector PDF and PNG figures
```

---

## Setup & Reproduction

### 1. Environment Installation
Use Python 3.9+ in a virtual environment (for CUDA GPU runs, install a CUDA-enabled PyTorch wheel matching your driver):

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

*(SNAP datasets are automatically downloaded and cached to `data/` on first run by `src/data_loader.py`.)*

### 2. Run Experiments & Interactive Demo
```bash
# Train GLIE, GLIE-GT, and GNNRanker inductively on synthetic graphs
python -m src.train

# Run core static, dynamic (5 snapshots), and Constant-IC evaluations
python -m src.evaluate

# Run architectural ablations and bridge-vs-triangle interpretability
python -m src.ablations

# Run seed diversity, k=50, Linear Threshold (LT), M-sensitivity, and case study
python -m src.extra_benchmarks
python -m src.extra_benchmarks --sensitivity-and-case

# Run conference extensions (High-K fine-tuning, Enron/Epinions1, block-greedy b={1,2,4}, frequency & time-respecting IC)
python -m src.extensions --all

# Launch interactive Streamlit app
streamlit run app.py
```

### 3. External Baselines (`S2V-DQN` & `ToupleGDD`, Optional)
Clone [`Dtrycode/ToupleGDD`](https://github.com/Dtrycode/ToupleGDD) into `external_baselines/ToupleGDD/` (with `torch_geometric` installed; see `colab_cuda_runner.ipynb` for automated setup):
```bash
python external_baselines/eval_touplegdd.py
python external_baselines/finetune_touplegdd.py
```

### 4. Compile Conference Paper (`paper/main.tex`)
Compile locally using Tectonic or standard `pdflatex` + `bibtex`, or upload `paper/` to Overleaf:
```bash
tectonic -X compile paper/main.tex
```

For full implementation details, troubleshooting notes, and pre-submission checklists, see [`HANDOVER.md`](HANDOVER.md).
