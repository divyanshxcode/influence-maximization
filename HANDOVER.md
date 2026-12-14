# GLIE-GT Project & Conference Paper Handover Guide

> **Living Document Rule:** Keep this file (`HANDOVER.md`) updated every time code, checkpoints, benchmarks, figures, or `paper/main.tex` are modified.

- **Project:** Dynamic Influence Maximization in Social Networks using Graph Neural Networks (`GLIE`) and Sparse Graph Transformers (`GLIE-GT`)
- **Team / Origin:** DTU/CSE/BTP/GP067 — Divyansh Singh, Garvit Gandhi, Kartikey Jindal (Supervisor: Dr. Sanjay Kumar), Delhi Technological University
- **Last Updated:** 2026-12-14
- **Active Immutable Paper Run (`results/PAPER_RUN_ID.txt`):** `20261214_111257Z_master_conference_revision` (**`"dirty": false`** verified, explicit `artifact_provenance` tracking fresh vs. reused files)
- **Current Milestone:** Final Submission & Scientific Polish (`v1.1-paper`): (1) promoted **`Adaptive Structural-RR V1/V2`** (`660`-run matched benchmark) + **Unified Practitioner Decision Matrix (`tab_decision_matrix.tex`)** into Page 8 & unified `Fig. 5`; (2) added `\newif\ifwithappendix` toggle in `paper/main.tex` producing BOTH `paper/main_8page_submission.pdf` (**exact 8-page conference PDF**) and `paper/main.pdf` (`15 pages` with Appendices A–C, zero `Overfull \hbox`); (3) executed **`src/askubuntu_recall_diagnostic.py`** (`results/askubuntu_recall_diagnostic.json`) discovering that **`20/20` (`100%`)** of `IMM`'s seeds already lie inside `V1`'s `300`-node pool on `AskUbuntu` & `Email-EuAll`—the gap stems from earlier martingale stopping via smaller $\log\binom{300}{20}$ at $R\le 40\text{K}$, with `2K/80K` closing `Email-EuAll` (`+15.6` above `IMM`) and halving `AskUbuntu`'s gap (`-125.2 -> -47.5`); (4) updated `src/quick_reproduce.py` (`55.5s` end-to-end incl. `V1`/`V2`/`4Hop-RR`) and added the Decision Matrix expander inside `app.py`.

---

## 1. Quick Start for Anyone Taking Over

### Environments Configured on This Mac (`Apple M4, 16 GB RAM`)
- **Python Virtual Environment:** `.venv_mac/` (Python `3.9.6`, `torch 2.8.0`, `torch_geometric 2.6.1`, `networkx 3.2.1`, `scipy 1.13.1`, `matplotlib 3.9.4`, `pandas 2.3.3`, `streamlit 1.50.0`, `tectonic 0.17.0`). *(Note: `.venv/` is the original Windows venv—leave untouched or exclude via `.gitignore`.)*
- **Local LaTeX Compiler:** `.venv_mac/bin/tectonic -X compile paper/main.tex` compiles `paper/main.pdf` locally with zero Overfull `\hbox` warnings.
- **Google Colab CLI & MCP (`Option 2`):**
  - `uv` (`0.13.13`), `colab` (`google-colab-cli 0.8.1`), and `colab-mcp` (`1.0.1`) live in `/Users/kartikey/.local/bin/`.
  - Registered in `~/.gemini/config/mcp_config.json` (`colab-mcp`) and installed as plugin `~/.gemini/config/plugins/google-colab/`.
  - **CRITICAL Colab rule:** Always run `colab stop -s <session>` when done and verify zero lingering VMs via `colab sessions`.

### Common Commands
```bash
# 1. Run all unit tests (diffusion + strict prospective temporal causality + manifest invariants)
.venv_mac/bin/python -m unittest discover -s tests -v

# 2. Quick (<2 min) smoke benchmark without touching PAPER_RUN_ID.txt
.venv_mac/bin/python -m src.quick_reproduce

# 3. Regenerate ALL LaTeX tables, vector PDF/PNG figures, Word report, PPTX slides & demo_summary.json
.venv_mac/bin/python -m src.build_all_artifacts

# 4. Run full end-to-end immutable conference suite (creates results/runs/<run_id>/)
.venv_mac/bin/python -m src.run_full_benchmark

# 5. Launch interactive Streamlit demo (displays live vs historical provenance, WC/Const-IC/LT, block size b in {1,2,4})
.venv_mac/bin/streamlit run app.py

# 6. Compile conference PDF cleanly via Tectonic
cd paper && ../.venv_mac/bin/tectonic -X compile main.tex
```

---

## 2. How the System Works (Architecture & Core Algorithms)

### Problem Settings
Given a directed weighted graph $G = (V, E, p)$:
1. **Weighted Cascade (WC):** $p(u,v) = \operatorname{clip}(1/\deg_{\mathrm{in}}(v), 0.01, 0.50)$.
2. **Constant-Probability IC:** Uniform $p(u,v) = 0.10$.
3. **Linear Threshold (LT):** Uniform thresholds $\theta_v \sim \mathcal{U}(0,1)$, incoming weights normalized $\le 1$.
4. **Dynamic Snapshots ($G_1, \dots, G_5$):** Equal-edge chronological windows over persistent `global_id` node indices, tested both unweighted WC and repeat-interaction frequency-weighted ($p_{\mathrm{freq}}(u,v) = \operatorname{clip}(1 - (1 - p_{\mathrm{WC}})^{c_{uv}}, 0.01, 0.50)$), plus continuous timestamped streams (`TimeRespectingICGraph`).

### Model Architecture (`src/models.py`)
- **Scale-Invariant 6D Node Features (`compute_node_structural_features`):**
  $$x_v = \Big[s_v,\; \tfrac{\log(1+w_v^+)}{5},\; \tfrac{\log(1+d_v^+)}{8},\; \tfrac{\log(1+d_v^-)}{8},\; \tfrac{\log(1+r_v^{(2)})}{6},\; c_v^{\mathrm{temp}}\Big]$$
  prevents feature collapse between 60–300 node training graphs and 36K–76K node SNAP graphs.
- **Analytical $4$-Hop IC Reachability Mask (`_compute_union_upper_bound`):**
  Iteratively computes $u_v^{(\ell)} = 1 - (1 - u_v^{(\ell-1)}) \prod_{w \in \mathcal{N}_{\mathrm{in}}(v)} (1 - p(w,v) u_w^{(\ell-1)})$ in log-space (`log1p` + `scatter_add_`).
  - Guarantees $u_v^{(L)} = 0$ whenever $d_G(S, v) > L=4$ (zero phantom readout bias regardless of $|V|$) and is exact on directed trees (**Proposition 1**).
  - **PyTorch 2.14+ Compatibility Fix:** Line 167 uses straight-through clamping `u = seed_masks + (seed_masks.clamp(0.0, 1.0) - seed_masks).detach()`. On PyTorch `2.14.1` (Colab), standard `.clamp(0.0, 1.0)` returns `0.0` subgradient at `seed_masks == 0.0`; STE preserves identical forward clipping while keeping gradients identical to PyTorch `2.8.0`.
- **Sparse Edge-Conditioned Graph Transformer (`GLIEGraphTransformer`, 129,929 params):**
  - 3 `SparseGraphTransformerLayer` blocks (`hidden_dim=64`, `num_heads=4`, `dropout=0.1`) operating strictly on directed edges + self-loops ($\mathcal{O}(|E|)$).
  - Edge features `[p(w,v), log(1+p(w,v))]` precompute per-graph attention biases $b_{wv}^{(h)}$ and sigmoid value gates $g_{wv}^{(h)}$ once per graph (`precompute_graph_cache`).
  - Parallel probability-weighted neighbor sum $\mathbf{A}_{\mathrm{in}}\mathbf{H}^{(\ell-1)}$ fused via learned gate `diff_gate`.
  - Cross-snapshot temporal carry-over $H_{t-1} \to H_t$ aligned onto active nodes by `global_id` via `align_prev_node_states` (auto-inherits `prev_states.device`).
- **Block-Greedy Gradient-Guided Selection (`neural_adaptive_select`):**
  - Runs $\lceil k / b \rceil$ iterations: computes $\mathbf{g} = \nabla_{\mathbf{s}} \hat{\sigma}(\mathbf{s})$ across all $N$ nodes in 1 forward+backward pass, batch-verifies top-$\max(M, b)$ candidates (`M=8`), and commits the top-$b$ nodes ($b=1$ standard; $b \in \{2, 4\}$ block-greedy Pareto speedup).
- **Baselines Included:** `Random`, `Degree`, `PageRank`, `CELF`, `IMM` (martingale RR), `Static-Freeze`, `UBI`, `GNNRanker` (single-pass GNN, 33,281 params), `GLIEEstimator` (33,537 params), plus external PyG `S2V-DQN` and `ToupleGDD` (both pretrained & WC-finetuned).

---

## 3. Repository Structure & File Inventory

### Core Source (`src/`)
| File | Purpose |
| :--- | :--- |
| `src/data_loader.py` | Downloads & caches 9 SNAP datasets (`ego-Facebook`, `Wiki-Vote`, `CA-HepTh`, `CA-GrQc`, `Email-Enron`, `soc-Epinions1`, `CollegeMsg`, `email-Eu-core-temporal`, `sx-mathoverflow`), creates unweighted/frequency-weighted snapshots, edge streams (`load_temporal_edge_stream`), and synthetic training graphs/sequences. |
| `src/ic_simulator.py` | `FastICGraph` (CSR IC), `FastLTGraph` (Linear Threshold), and `TimeRespectingICGraph` (chronological timestamp-ordered continuous IC). |
| `src/baselines.py` | `random_seeds`, `degree_seeds`, `pagerank_seeds`, `celf_seeds`, `imm_seeds`, `static_freeze_seeds`, `ubi_seeds`. |
| `src/models.py` | `GNNRanker`, `GLIEEstimator`, `GLIEGraphTransformer`, `align_prev_node_states`, `gnn_rank_select`, `neural_celf_select`, `neural_adaptive_select`. |
| `src/train.py` | Inductive offline training (72 static synthetic graphs + 12 evolving temporal sequences; SmoothL1 + pairwise ranking loss) -> `checkpoints/{glie,glie_gt,gnn_rank}.pt`. |
| `src/evaluate.py` | Core static, dynamic, and Constant-IC (`p=0.10`) evaluation + plots. Supports `--update-neural-and-constant`. |
| `src/ablations.py` | Retrains/evaluates `No-Gate`, `No-EdgeFeat`, `Memoryless` vs `Temporal`, `CELF` vs `Adaptive`, and confounder-controlled attention (WC vs Constant-IC). |
| `src/extra_benchmarks.py` | Seed-set rich-club diversity, high-budget $k=50$, Linear Threshold (`LT`), $M \in \{1,4,8\}$ sensitivity, and `CollegeMsg-T1` cascade case study. |
| `src/extensions.py` | Conference extensions: `GLIE-GT-HighK` ($k \le 55$ fine-tuning), large-scale `Email-Enron`/`soc-Epinions1`, block-greedy $b \in \{1,2,4\}$ Pareto, 5-seed dynamic CIs, frequency-weighted dynamic, `TimeRespectingICGraph`, and `--plot`. |
| `src/diagrams.py` | Generates architecture & pipeline diagrams into `paper/figures/`. |
| `src/build_report.py`, `src/build_ppt.py`, `finalize_deliverables.py` | Build BTP Word report (`BTP_Phase1_Report_GP067.docx`) and slides (`BTP_Phase1_Presentation_GP067.pptx`). |

### External Baselines (`external_baselines/`)
- `external_baselines/ToupleGDD/` — Shallow clone of `Dtrycode/ToupleGDD` with `torch_scatter.py` pure-PyTorch shim (`scatter_add`, `scatter_mean`, `scatter_max`, `scatter_softmax`).
- `external_baselines/eval_touplegdd.py` — Evaluates pretrained `s2vdqn.ckpt` & `tripling.ckpt` sequentially ($k=20$, 5-seed WC) -> `results/touplegdd_results.json`.
- `external_baselines/finetune_touplegdd.py` — Fine-tunes `tripling.ckpt` over 100 Weighted-Cascade RL episodes on CUDA -> `results/touplegdd_finetuned_results.json`.

### Checkpoints, Results, Bundles & Paper
- **Checkpoints (`checkpoints/`):** `glie_gt_lite.pt` (`24,665` params), `glie_gt_lite_distilled.pt` (`24,665` params, diverse CELF-distilled), `glie_gt_lite_rr.pt` (`24,665` params, 7-family composite `0.4/0.4/0.2` loss), `glie_gt_mem_f.pt` (`129,996` params with `decay_gate`), `glie_gt_lite_s{42,123,456,789,999}.pt`, and `glie_gt_mem_f_s{42,123,456,789,999}.pt` alongside `glie`, `glie_orig`, `glie_gt`, `gnn_rank`, `s42/123/999`, and `h2/h4/h6`.
- **Single-Source Immutable Run (`results/runs/20261214_111257Z_master_conference_revision/`):** Clean-commit run (`"dirty": false`) linking all JSON artifacts (incl. `askubuntu_recall_diagnostic.json`, `adaptive_v1_v2_benchmark.json`, `residual_and_regime_check.json`, `cuda_gpu_timings_v2.json`, tie-safe `prospective_dynamic.json`, and 10-seed 5-network `large_network_rr_benchmark.json`) under one ID (`PAPER_RUN_ID.txt`).
- **Paper (`paper/`):**
  - `paper/main.tex`, `paper/generated_tables.tex`, `paper/tables/*.tex` (incl. `tab_adaptive_rr_v1_v2.tex`, `tab_decision_matrix.tex`, `tab_residual_and_regime.tex`), `paper/references.bib`, vector `.pdf`/`.png` figures in `paper/figures/`.
  - `paper/main_8page_submission.pdf` (**8 pages** standalone conference PDF via `\withappendixfalse`) and `paper/main.pdf` (**15 pages**: 8 pp Main+Refs + 7 pp Appendices A–C via `\withappendixtrue`; compiled cleanly via Tectonic, zero `Overfull \hbox`, zero undefined refs), packaged in `paper/GLIE_GT_Conference_Paper.zip`.

---

## 4. Key Experimental Results Snapshot (Verified from `results/*.json`)

- **Static WC ($k=20$, 5-seed, Apple M4 CPU vs. Tesla T4 GPU):**
  - `ego-Facebook`: `IMM` `1199.93 ± 5.79` (`11.25s` CPU); `GLIE (Adaptive)` `1192.07 ± 1.62` (`3.41s` CPU / `1.15s` T4); `GLIE (CELF)` `1192.07 ± 1.62` (`15.44s` CPU); `GLIE-GT (b=1)` `1186.55 ± 3.44` (`13.45s` CPU / `3.51s` T4); `GLIE-GT (b=4)` **`1186.24 ± 5.68`** (`3.42s` CPU / `1.66s` T4); `ToupleGDD` `1167.44`; `ToupleGDD-FT` `1183.48` (`3.54s` CPU); `S2V-DQN` `1155.36`.
  - `Wiki-Vote`: `GNN-Rank` `457.18 ± 3.70`; `GLIE-GT (b=4)` **`456.23 ± 3.10`** (`2.22s` CPU / `0.97s` T4); `GLIE-GT (b=1)` `455.31 ± 2.43` (`8.77s` CPU / `2.53s` T4); `IMM` `453.37 ± 2.91` (`0.91s`); `ToupleGDD-FT` `444.01`; `S2V-DQN` `126.37`.
  - `CA-HepTh`: `GLIE (CELF)` **`493.13 ± 3.91`** (`4.85s` CPU); `IMM` `488.05 ± 3.50` (`0.77s`); `GLIE (Adaptive)` `484.36` (`1.73s` CPU); `GLIE-GT (b=1)` `476.81 ± 4.08` (`7.47s` CPU / `1.85s` T4); `GLIE-GT (b=4)` `475.50` (`1.92s` CPU / `0.68s` T4).
  - `CA-GrQc`: `GLIE (CELF)` **`361.61 ± 1.50`** (`2.11s` CPU); `IMM` `361.45 ± 1.28` (`0.78s`); `GLIE-GT (b=1)` `354.54 ± 1.49` (`3.75s` CPU / `1.10s` T4); `GLIE-GT (b=4)` `348.50` (`0.91s` CPU / `0.43s` T4); `GNN-Rank` `284.26`; `ToupleGDD-FT` `346.85`.
- **10,000-MC Paired Wilcoxon & 3-Seed Training Stability:**
  - `seeds={42, 123, 999}`: `val_mae = 0.7394 ± 0.0111`, `ego-Facebook = 1196.58 ± 2.88`, `CA-GrQc = 357.34 ± 0.85`.
  - `10,000-MC`: `GLIE-GT` significantly beats `Degree` & CRN `CELF` on all 4 graphs ($p \le 0.0273$); ties `b=4` statistically on `ego-Facebook` ($p=0.1934$) and `Wiki-Vote` ($p=0.0645$); and `GLIE (CELF)` leads `CA-HepTh` (`495.45`) and `CA-GrQc` (`362.76`).
- **Large-Scale SNAP (`Tesla T4`, $k=20$, 5x150 MC):**
  - `Email-Enron` (`36.7K N / 367.7K E`): `GLIE-GT (b=4)` **`10575.38 ± 46.87`** in **`4.38s`** ($55.9\times$ faster than Python `IMM 12K RR` at `244.72s`, `11023.99`; `Degree` `10626.43` in `0.26s`).
  - `soc-Epinions1` (`75.9K N / 508.8K E`): `GLIE-GT (b=4)` **`8477.17 ± 41.71`** in **`5.59s`** ($10.0\times$ faster than Python `IMM 12K RR` at `55.99s`, `8591.86`; `GNN-Rank` `8686.34`, `Degree` `8571.78`).
- **Cross-Regime (`Constant-IC p=0.10`, `LT`, `k=50`):**
  - `CA-GrQc (Const p=0.10)`: `GLIE-GT` `458.87 ± 1.14` (vs CRN `CELF` `395.86`, `GNN-Rank` collapse `134.49`).
  - `CollegeMsg-T1 (LT)`: `GLIE-GT` **`394.06 ± 1.09`** (**#1 overall** in `0.60s`, vs CRN `CELF-LT` `370.44`).
  - `CA-GrQc (k=50)`: base `GLIE-GT` `599.80` -> `GLIE-GT-HighK` **`615.59 ± 2.72`** (`+15.8` nodes, vs `GLIE` `641.42`).
- **Dynamic Temporal ($T_1$--$T_5$, $k=15$):**
  - **5-seed WC CI:** `CollegeMsg` `GLIE-GT` **`323.80 ± 1.34`** (`0.43s` T4) > `IMM` (`321.85`); `sx-mathoverflow` `1973.47 ± 14.18` (`1.53s` vs `IMM` `7.52s`, $T_5$ `2339.7` > `IMM` `2322.3` vs `Static-Freeze` `1484.04`).
  - **Frequency-Weighted:** `GLIE-GT` runs $8.1\times$ faster than `IMM` on `CollegeMsg` (`0.47s` vs `3.79s`) and $25.0\times$ faster on `sx-mathoverflow` (`1.43s` vs `35.83s`).
  - **Time-Respecting Continuous IC:** `Static-T1` leads bursty `CollegeMsg` (`p=0.08`: `835.74` vs `803.61`–`810.09`), while dynamic seeding beats `Static-T1` & `IMM (Dyn)` on hub-shifting `email-Eu-core-temporal` (`p=0.02`: `GLIE-GT` **`615.34 ± 1.01`** and `GLIE` **`616.59 ± 0.90`** vs `IMM` `611.81` and `Static-T1` `610.73`).
- **Interpretability (`RQ4` + Untrained Null):** Under uniform `Constant-IC (p=0.10)` on `CA-HepTh`, untrained random weights stay flat (`0.975` vs `0.980`), while trained `GLIE-GT` reaches **`4.05x` median** (`1.032` vs `0.255`) and **`2.23x` mean** (`1.873` vs `0.840`). On `ego-Facebook`, untrained hub-spokes reach `5.690` (`25.001` trained; median `1.000` vs `0.000`).

---

## 5. Pending Human / Pre-Submission Steps (Where We Left Off)
1. **Author Emails & Supervisor Approval:** Replace institutional email handles `{divyanshsingh, garvitgandhi, kartikeyjindal, sanjaykumar}@dtu.ac.in` in `paper/main.tex` (line 28) if exact handles differ, confirm author order, and get sign-off from Dr. Sanjay Kumar.
2. **Blindness Mode & Similarity Check:** Set `\anonymoustrue` in `paper/main.tex` (line 15) for double-blind venues, verify exact venue page limit (`paper/main.pdf` is already trimmed cleanly to **8 pages**), and run `paper/main.pdf` through DTU Turnitin/iThenticate before uploading `paper/GLIE_GT_Conference_Paper.zip` to Overleaf/submission portal.

---

## 6. Change Log
- **2026-12-14 (Final Submission Polish: V1/V2 Page-8 Promotion, `AskUbuntu` Recall Root Cause, Decision Matrix, Dual 8p/15p PDFs -> `20261214_111257Z_master_conference_revision`):**
  - **Candidate Shortlist Recall & Stopping-Bound Audit (`src/askubuntu_recall_diagnostic.py`):** Measured `IMM-8T` seed recall across `300..2000`-node structural pools on `AskUbuntu` & `Email-EuAll` (`10` seeds), proving `20/20` (`100%`) recall inside `300` already; shortfall comes from smaller $\log\binom{300}{20} \ll \log\binom{N}{20}$ triggering earlier stopping at $R\le 40\text{K}$ (`2K/80K` lifts `Email-EuAll` `+15.6` over `IMM` and halves `AskUbuntu`'s gap `-125.2 -> -47.5`).
  - **Unified Presentation & Dual PDFs (`paper/main.tex`, `src/build_all_artifacts.py`, `src/quick_reproduce.py`, `app.py`):** Promoted `tab_adaptive_rr_v1_v2.tex` + `tab_decision_matrix.tex` onto Page 8, plotted all 660 matched V1/V2/4Hop/GT runs in `large_network_rr_comparison.pdf`, added `\newif\ifwithappendix` producing exact 8-page `main_8page_submission.pdf` alongside 15-page `main.pdf`, added Regime Decision Matrix in `app.py` & `quick_reproduce.py`, and pushed tagged release `v1.1-paper` (`"dirty": false`).
- **2026-12-14 (`Adaptive Structural-RR V1/V2`, Unclamped Residual Check, Multi-Graph Cross-Regime, Live UI Compare, & 8-Page Paper -> `20261213_205325Z_master_conference_revision`):**
  - **C++/Python V1/V2 Integration (`src/cpp_imm/refine.hpp`, `src/cpp_imm/rr_solver.cpp`, `src/rr_native.py`, `src/models.py`, `app.py`, `tests/test_temporal_correctness.py`):** Added `refine.hpp` zero-MC in-memory swap solver (`adaptive_rr_solve`, V1) and adaptive pool/early-stopping/96-trial paired check (`stable_rr_solve`, V2), wired both plus Side-by-Side Live Comparison into `app.py`, imported verified 660-run + 60-followup metrics (`results/adaptive_v1_v2_benchmark.json`), and passed `19/19` unit tests.
  - **Unclamped Residual & Multi-Graph Cross-Regime (`src/residual_and_regime_check.py`, `results/residual_and_regime_check.json`):** Tested `unclamped_beta in {1.0, 3.0}` logits on `MathOverflow`/`AskUbuntu` (`0.0` spread diff, `8–10/10` ties vs `4Hop-RR`) and `Constant-IC p=0.10` / `LT` across 3 graphs (`V1/V2` beating `IMM` at `3.2x–5.0x` speedup on Const-IC; `4Hop+Swap` winning LT transfer).
  - **8-Page Main Paper & Release (`paper/main.tex`, `src/build_all_artifacts.py`, `README.md`, `HANDOVER.md`):** Added `tab_adaptive_rr_v1_v2.tex` + `tab_residual_and_regime.tex`, moved `fig:pareto` cleanly to Appendix C so Main Text + Limitations + Conclusion + References fit cleanly on **Pages 1–8** (exact conference 8-page limit, Appendices A–C on Pages 9–15, `0 Overfull \hbox`), rebuilt `.docx`/`.pptx`/`GLIE_GT_Conference_Paper.zip`, stamped clean `"dirty": false` commit, and pushed tag `v1.0-paper`.
- **2026-12-14 (Option B Paper Reframe, Training-Free `Structural-RR+4-Hop (+Swap)`, 10-Seed YouTube & Student-$t$ CIs -> `20261213_195412Z_master_conference_revision`):**
  - **Training-Free Four-Hop Reverse Reachability (`src/models.py`, `app.py`, `tests/test_temporal_correctness.py`):** Refactored `_propagate_lhop_gate_marginal` shared helper, documented `glie_gt_fast_marginal_rank` honestly as an approximate fixed-readout $L$-hop marginal gradient (holding `readout_r` fixed at `S`), added `four_hop_marginal_rank` (`constant readout=1.0`, zero PyTorch calls) and `structural_four_hop_rr_select`, wired `"Structural-RR + 4-Hop (Training-Free)"` into `app.py`, and added `test_training_free_four_hop_rr_and_cached_equivalence` (`18/18` tests passing).
  - **10-Seed Benchmark Across All 5 Large Networks (`src/large_network_rr_benchmark.py`):** Added `Structural-RR+4Hop` & `Structural-RR+4Hop+Swap` to the symmetric Uncached (Cold) vs Cached (Warm) benchmark, expanded `YouTube` to `10` selection seeds (`42..51`), added `4Hop` arms to `MathOverflow` $k$-sweep/`Constant-IC`/LT checks, and computed Student-$t$ 95% paired CIs vs `IMM-8T` and `4Hop+Swap`. Observed `50/50` unswapped (`10/10` per graph) and `48/50` swapped seed-set ties (`40/40` on first 4 graphs; `8/10` on `YouTube`, diff `+2.88`, CI `[-1.72,+7.47]`), `Structural-RR` (`271,377.5`, `6.93s` warm / `7.65s` cold vs `IMM 8T` `19.10s`), and `WikiTalk` `+81.46` CI `[-6.36,+169.28]` (crossing zero -> reported as parity).
  - **Option B Manuscript & Single-Source Rebuild (`paper/main.tex`, `src/build_all_artifacts.py`, `src/build_report.py`, `src/build_ppt.py`):** Retitled around *"Does Learning Improve Influence Maximization? An Empirical Study of Neural Ranking and Scalable Reverse Reachability"*, updated `tab_large_network_rr.tex` and `large_network_rr_comparison.pdf` with `4Hop-RR (+Swap)` & 10-seed `YouTube` cold/warm timings, compiled `paper/main.pdf` (`16 pages`, 9 pp Main+Refs + 7 pp Appendices A–C, `0 Overfull \hbox`), rebuilt `.docx`/`.pptx`/`GLIE_GT_Conference_Paper.zip`, and pushed clean commit (`"dirty": false`).
- **2026-12-13 (Cache Fix, Seed-Conditioned Neural Marginal Ranker, 6-Arm 10-Seed Audit & Multi-Scale 5-Seed Retraining -> `20261213_154500Z_master_conference_revision`):**
  - **Cache Bug & Exact Seed-Conditioned Marginal Ranker (`src/models.py`, `tests/test_temporal_correctness.py`):** Fixed partial-cache starvation where `TwoHop`-only caching caused cached `Structural-RR` to drop `deg`/`pr` candidates (`150` vs `300`), replaced strided `_rr_cache_key` with full array + model hashes, implemented `@torch.no_grad()` `glie_gt_fast_marginal_rank` (`corr=0.99996` vs autograd on non-empty $S$) powering `GLIE-GT-RR+Swap` & two-stage seed-conditioned pooling, and added `test_partial_cache_regression_and_seed_conditioned_marginal_rank` (`17/17` tests passing).
  - **Multi-Scale `100–3,800` Node 5-Seed Training & 6-Arm Controlled Large-Network Benchmark (`src/data_loader.py`, `src/train.py`, `src/large_network_rr_benchmark.py`):** Retrained all 5 seeds `{42,123,456,789,999}` of `glie_gt_lite_rr` across `100–480`, `500–1,800`, and `2,000–3,800` node graphs (`~102s`/seed); executed 6-arm controls (`Structural-RR`, `Structural+Swap`, `RandomInit-RR`, `RandomInit+Swap`, `GLIE-GT-RR`, `GLIE-GT-RR+Swap`) across 10 seeds (`MathOverflow`..`Email-EuAll`), 5 seeds (`YouTube`), thread scaling `{1,2,4,8}`, pool `{100..1000}`, `k={5..100}`, `Constant-IC p={0.01,0.05,0.10}`, `LT`, and 5 training seeds while preserving ALL per-run selected seed sets in JSON. Verified clean `0.8s` cached/uncached separation, `WikiTalk-tail1M` `+209.3` gate-swap lift (`77,540.9`), and candidly reported `10/10` Trained vs RandomInit ties (`"dirty": false`).
- **2026-12-13 (Engineering Hardening, Matched 8T Large-Network & Overlap-Swap Benchmark -> `20261213_114608Z_master_conference_revision`):**
  - **Eligibility, Tie-Safe Temporal Splits & Shared Demo Config (`src/models.py`, `app.py`, `src/data_loader.py`, `src/prospective_dynamic.py`):** Eliminated silent `range(min(k, n))` fallback on empty/out-of-range/sparse `eligible_nodes` and disabled-scoring states; synchronized `app.py` onto CPU `glie_gt_lite_rr.pt` via shared `RR_DEFAULT_CONFIG` (`100/150/25/25`, selectable 1T/8T threads); snapped `equal_events` cuts at tied-timestamp boundaries (`_compute_window_bins`) and re-ran `email-Eu-core-temporal` (`equal_events`: `GLIE-GT (Mem)` `247.64`, `IMM` `246.77`, `CELF` `243.42`).
  - **Streaming Candidate-Only C++ CSR RR, Retraining & Matched 8T Ablations (`src/cpp_imm/rr_solver.cpp`, `src/rr_native.py`, `src/train.py`, `src/large_network_rr_benchmark.py`):** Implemented candidate-only RR storage (`CandidateRRStore`), sample-ID deterministic `splitmix64` PRNG (`1T == 8T`), `fixed_rr` mode, keyed score cache, and 2-stage overlap-swap refinement; retrained `glie_gt_lite_rr.pt` (`124.16s` -> `glie_gt_lite_rr_meta.json`) across 7 topologies + 200–400 node overlap traps with downstream selection validation (`Swap` `93.39` vs `Structural` `93.11` on held-out traps); executed matched `1T`/`8T` benchmarks across 5 large networks (`YouTube` `271,039.8` in `10.54s` uncached / `6.58s` cached vs `IMM 8T` `19.22s`), `RandomInit` controls, `Swap` gains (`+26.0` `MathOverflow`, `+42.2` `AskUbuntu`, `+360.5` `WikiTalk`, `+65.1` `Email-EuAll`), 5 seeds, `MathOverflow` pool/budget/fixed-RR sweeps, and `Constant-IC` (`CA-GrQc` `461.1` vs `IMM8` `458.2`). Expanded unit tests to `16/16` passing and tracked `artifact_provenance` in `manifest.json` (`"dirty": false`).
- **2026-12-13 (`GLIE-GT-RR`, Matched Colab Tesla T4 GPU, 5-Seed Generalization, & Clean-Commit Proof -> `20261213_102555Z_master_conference_revision`):**
  - **`GLIE-GT-RR` (`src/cpp_imm/rr_solver.cpp`, `src/rr_native.py`, `src/large_network_rr_benchmark.py`):** Replaced CELF verification with zero-copy multi-threaded C++ CSR RR coverage over a quota-unique `300`-node pool (`100 Lite-RR + 150 2-hop + 25 Deg + 25 PR`) plus chunked `@torch.no_grad()` zero-mask ranking (`glie_gt_fast_empty_mask_rank`) and `glie_gt_lite_rr.pt` (trained on 7 topologies under `0.4*L_spread + 0.4*L_rank + 0.2*L_marginal`, `4.8%` val MAPE). On `1.13M`-node `YouTube`, `GLIE-GT-RR (8T)` reached `271,230.7` in `11.72s` (`5.83x` faster than `CELF-300`, `1.67x` faster than `IMM 8T`); included explicit `Structural-RR (NoNeural)` ablation (`271,058.5`).
  - **Two-Stage Hybrid Constant-IC Fix, Matched T4 GPU, & Pagination:** Fixed single-pass Hybrid Constant-IC collapse (`462.4` in `0.53s` on `CA-GrQc p=0.10`), added `IMM (C++)` & `UBI` to `prospective_dynamic`, completed `sx-mathoverflow Best L_hist` (`L=1: 1930.0`), ran matched same-VM Tesla T4 GPU benchmarks (`Email-Enron Lite 1.61s` vs `C++ IMM 11.28s`), fixed `129,996` `Mem-F` parameter count, separated main paper + references (`Pages 1–9`) cleanly from Appendices A–C (`Pages 10–15`), verified `15/15` unit tests, and logged `"dirty": false` in `manifest.json`.
- **2026-12-12 (Full Peer-Review Revision, Adaptive Block-Greedy Novelty, OS Peak RSS, & Unseen Evaluation -> `20261212_085103Z_master_conference_revision`):**
  - **Statistical & Terminological Fixes (`src/factorial_verdict.py`):** Separated exact paired `b=1`, `b=4`, interaction, and `2x2` average contrasts with 95% CIs, Holm-Bonferroni correction (`p_holm`), separated `se_mc`/`se_window`, full min–max (`85.8%–101.7%` on `CollegeMsg`) and `>5%` loss retention reporting, and renamed retrospective final periods honestly (eliminating false "untouched" claims).
  - **7 Algorithmic & Speed Improvements (`src/models.py`, `src/train.py`, `src/convincing_benchmarks.py`):** Replaced `scatter_add_` with cached CSR `torch.sparse.mm` (`7.24x` op speedup on `ego-Facebook`) + split `static_proj`; implemented overlap-aware `adaptive_block=True` (`CollegeMsg W2` `84.8% -> 93.4%`, `wiki-talk-temporal` `+87.34` over `b=1` at `2.65x` speedup), `glie_gt_hybrid_select` (`0.42–1.14s`, `+90.6` over `Deg-100+CELF`), `build_glie_gt_lite` (`24,665` params, `2.52x–3.95x` faster, `-31%` Peak RSS) + CELF distillation, Memory `A–F` decomposition (`Config F` `decay_gate` `+10.78` on `CollegeMsg`), `L_hist in {1,2,3,5}`, controlled 5-seed objective study (`{42,123,456,789,999}`), `k/p/hop` sweeps, and isolated subprocess OS Peak RSS (`ru_maxrss`).
  - **Pre-Registered Unseen Evaluation (`src/master_revision_suite.py`):** Locked hypotheses (`results/preregistered_unseen_hypotheses.json`) and evaluated frozen SHA-256 checkpoints once on `p2p-Gnutella08` (`Hybrid 735.83 > IMM 734.71`), signed `soc-sign-bitcoinotc`, and `wiki-talk-temporal` (`110.3K N, 250K` tail events).
  - **Single-Source Publication Package & Verification:** Updated `src/build_all_artifacts.py` for 100% single-source `run_dir` reads, rewrote `paper/main.tex` around Adaptive Block-Greedy Graph Transformers with 8 explicit Limitations and Appendices A–C (Fairness, Prospective, Sweeps/GPU), compiled cleanly with Tectonic (0 `Overfull \hbox`), expanded tests to `13/13` passing, updated `app.py`, `README.md`, `.docx`/`.pptx`/`GLIE_GT_Conference_Paper.zip`, and pushed to GitHub.
- **2026-12-12 (Controlled $2\times 2$ Factorial Verdict & Paper Reframing):** Implemented `src/factorial_verdict.py` separating temporal memory (`NoMem` vs `Mem`) and block size (`b=1` vs `b=4`) against `CELF (Fixed-World)` and `Degree` on idle 1-thread CPU (`reps=3` median) across SocioPatterns High School 2013 (`k=5` + untouched Day `4->5`), SNAP Ask Ubuntu (`2015` + untouched `2016`), and SNAP `CollegeMsg`, `email-Eu-core-temporal`, `sx-mathoverflow` (`k=15` + untouched `W5`). Verdict (`BLOCK_SELECTION`): detached memory adds latency with $+0.00$ to negative untouched gains (`-4.78` `CollegeMsg` $W_5$, `-3.65` `email-Eu-core` $W_5$), whereas `b=4` cuts latency `2.33x–3.63x` across all datasets (`results/factorial_2x2_verdict.json`). Added `tab_factorial_2x2.tex` + `factorial_2x2_verdict.pdf` to `src/build_all_artifacts.py`, reframed `paper/main.tex` Title/Abstract/Intro/Results/Conclusion around memoryless block selection & component attribution, updated `README.md`, recompiled PDF/zip, verified `11/11` unit tests, and pushed to GitHub.
- **2026-12-12 (Three Sequential Refinements — `b=2`, Tomorrow Targets `G_t -> G_{t+1}`, & Class-A/B Marginal Contrast):** Added `block_size` support into `src/prospective_dynamic.py`, implemented `build_prospective_tomorrow_dataset` and `build_marginal_contrastive_dataset` + `_marginal_contrastive_loss` in `src/train.py`, created `src/three_changes_experiment.py` (training `checkpoints/glie_gt_tomorrow.pt` and `checkpoints/glie_gt_tomorrow_marginal.pt`, saved run `results/runs/20261211_185146Z_three_changes_experiment/` and `results/three_changes_results.json`), wired `tab_three_changes.tex` + `three_changes_comparison.pdf` into `src/build_all_artifacts.py` and `paper/main.tex`, expanded unit tests to `11/11` passing (`tests/test_temporal_correctness.py`), rebuilt PDF/zip/report/slides, and pushed to GitHub.
- **2026-12-12 (Full 25-Item Conference Upgrade & Immutable Run `20261211_170637Z_full_conference_suite`):** Implemented and executed all 25 improvements across 5 groups: (1) Strictly causal prospective evaluation (`src/prospective_dynamic.py`) under both `equal_events` and `equal_duration` windows, Regimes A & B, known-node eligibility, inactivity % tracking, and `H_{t-1}` memory reset ablation; (2) Matched 1-thread M4 CPU comparisons against fixed-world CELF, compiled `C++17 (-O3)` IMM (`src/cpp_imm/imm_solver.cpp`), `GLIE-Orig` (27,073 params), 3-seed training variance (`{42,123,999}`: `0.42–1.42` std < `1.76–3.05` within-MC std), prep/sel/peak memory breakdown, and $k\in\{5,20,50\}\times b\in\{1,2,4\}$ Pareto matrix; (3) Empirical beyond-4-hop IC mass + 2/4/6-hop gate comparison, `b=4` intra-block rescoring (`1188.32 -> 1191.08` on `ego-Facebook`), true `nx.bridges` degree-matched causal muting, `CA-GrQc Const-0.10` / `CollegeMsg-T1 LT` dissection, and `email-Eu-core` department `Fair-Maximin` extension (`least_served=0.3297`, `disparity=0.0349`); (4) Single-source `src/build_all_artifacts.py` generating `paper/generated_tables.tex`, `paper/tables/*.tex`, refreshed plots/report (`129,929` params verified)/slides/`results/demo_summary.json`, Streamlit provenance badges, `<2 min` `src/quick_reproduce.py`, and `8/8` passing `unittest` checks; (5) Updated `paper/main.tex` (10 pages, zero `Overfull \hbox`), rebuilt `paper/GLIE_GT_Conference_Paper.zip`, updated `README.md` & `HANDOVER.md`, and pushed to GitHub.
- **2026-12-11 (Panel Audit Resolution & 8-Page Paper):** Fixed every methodological, statistical, and code flaw identified in peer review: added CRN in `CELF`/`UBI`, clean `No-EdgeFeat` bias/gate bypass in `src/models.py`, deduplicated seed state carry-over in `TimeRespectingICGraph` (`613.59 -> 615.34 ± 1.01`), separated `GLIE (CELF)` vs `GLIE (Adaptive)` and pure Apple M4 CPU vs Tesla T4 GPU tables, unified `M=8` + 5-seed dynamic CI + untrained null control in `src/ablations.py`, ran 250-episode `ToupleGDD-FT`, 3-seed training stability (`0.7394 ± 0.0111`), and `10,000`-MC paired Wilcoxon tests, completed DOIs/pages in `paper/references.bib`, rewrote `paper/main.tex` with candid framing, and compiled cleanly to **8 pages** (`zero Overfull \hbox`).
- **2026-12-11 (README Overhaul):** Rewrote `README.md` with team/supervisor metadata, `GLIE-GT` architecture highlights, headline static/large-scale/cross-regime/dynamic/interpretability results, complete repository structure tree, and cross-platform reproduction & LaTeX build commands, then pushed to `https://github.com/divyanshxcode/influence-maximization` (`main`).
- **2026-12-11 (GitHub Sync):** Initialized Git repository on top of remote commit `9f933db`, updated `.gitignore` to ignore `external_baselines/ToupleGDD/` (tracking `external_baselines/eval_touplegdd.py` and `external_baselines/finetune_touplegdd.py`), and pushed commit `7529a83` to `https://github.com/divyanshxcode/influence-maximization` (`main`).
- **2026-12-11:** Completed all 5 research extensions (`Email-Enron`, `soc-Epinions1`, block-greedy $b \in \{1,2,4\}$, `GLIE-GT-HighK`, 5-seed dynamic CIs, frequency-weighted dynamic, `TimeRespectingICGraph`, and `ToupleGDD-FT` RL fine-tuning on Colab T4); fixed PyTorch `2.14+` STE `clamp(0.0, 1.0)` boundary gradient in `src/models.py`; generated `extensions_scaling_pareto.pdf`; updated `paper/main.tex`, compiled 9-page `paper/main.pdf` (zero Overfull `\hbox`), rebuilt `paper/GLIE_GT_Conference_Paper.zip`, and created `HANDOVER.md` + `.agents/rules/keep-handover-updated.md`.
- **2026-12-10:** Configured Colab CLI/MCP (`uv`, `google-colab-cli`, `colab-mcp`), captured Tesla T4 GPU timings (`cuda_gpu_timings.json`), added pretrained `S2V-DQN`/`ToupleGDD` baselines (`touplegdd_results.json`), installed local `tectonic` PDF build, fixed initial margin overflows, and added `.gitignore` + `BTP_Colab_Bundle.zip`.
- **2026-12-09–10 (Initial Upgrade):** Upgraded base BTP zip into full conference pipeline (`GLIEGraphTransformer`, `GNNRanker`, `FastLTGraph`, `src/ablations.py`, `src/extra_benchmarks.py`, `paper/main.tex`, `references.bib`, Word report, PPT, and Streamlit app).
