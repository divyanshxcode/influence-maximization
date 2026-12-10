# Dynamic Influence Maximization using GNNs (GLIE) and Graph Transformers

**DTU/CSE/BTP/GP067** | Guide: Dr. Sanjay Kumar

## Project Structure
- `src/data_loader.py` — Downloads & caches SNAP static (`ego-Facebook`, `Wiki-Vote`, `CA-HepTh`, `CA-GrQc`) and temporal (`CollegeMsg`, `email-Eu-core-temporal`, `sx-mathoverflow`) datasets, builds dynamic snapshots, and generates static/evolving synthetic graphs for inductive training.
- `src/ic_simulator.py` — Fast CSR-based Independent Cascade Monte Carlo simulator.
- `src/baselines.py` — Random, Degree, PageRank, CELF, IMM (martingale RR sampling), Static-Freeze, and UBI interchange selection.
- `src/models.py` — PyTorch implementations of `GLIEEstimator` (Base Paper), `GLIEGraphTransformer` (`GLIE-GT`, Proposed, with 4-hop IC union upper-bound masking + cross-snapshot state $H_{t-1} \to H_t$), batched neural CELF, and gradient-guided `neural_adaptive_select`.
- `src/train.py` — Inductive training on static & evolving synthetic graphs with SmoothL1 + pairwise ranking loss.
- `src/evaluate.py` — End-to-end static & dynamic evaluation + PNG/PDF plot generation.
- `src/ablations.py` — Architectural ablations (`No-Gate`, `No-EdgeFeat`, `Memoryless` vs `Temporal`, `CELF` vs `Adaptive`) and bridge-vs-triangle edge attention interpretability.
- `src/diagrams.py` — Pipeline & architecture diagram generator (PNG/PDF).
- `app.py` — Interactive Streamlit live demo dashboard.
- `paper/` — Complete IEEEtran conference paper (`main.tex`, `references.bib`, vector `figures/`, and Overleaf-ready `GLIE_GT_Conference_Paper.zip`).

## Setup & Execution (macOS)
```bash
.venv_mac/bin/python -m src.train
.venv_mac/bin/python -m src.evaluate
.venv_mac/bin/python -m src.ablations
.venv_mac/bin/streamlit run app.py
```
