<div align="center">

# Does Learning Improve Influence Maximization?

### An Empirical & Systems Study of Graph Transformers (`GLIE-GT`, `Mem-F`, `Lite`) vs. Analytical Finite-Hop Propagation & Parallel C++ Reverse Reachability (`Structural-RR+4-Hop`, `Adaptive V1/V2`)

[![Release](https://img.shields.io/badge/Release-v2.3--paper-2563eb?style=for-the-badge)](https://github.com/divyanshxcode/influence-maximization/releases/tag/v2.3-paper)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](src/models.py)
[![C++17](https://img.shields.io/badge/C%2B%2B17--O3-Pthreads-00599c?style=for-the-badge&logo=cplusplus&logoColor=white)](src/cpp_imm/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-26%20%2F%2026%20Passing-16a34a?style=for-the-badge)](tests/)
[![Paper](https://img.shields.io/badge/IEEEtran-8p%20Sub%20%2B%2018p%20%2B%208p%20App-b91c1c?style=for-the-badge)](paper/main.pdf)

**Delhi Technological University (DTU) — B.Tech Major Project (`DTU/CSE/BTP/GP067`)**  
**Divyansh Singh** · **Garvit Gandhi** · **Kartikey Jindal**  
*Supervised by **Dr. Sanjay Kumar**, Department of Computer Science & Engineering, DTU*

[Full Monograph (18 pp)](paper/main.pdf) · [Conference Submission PDF (8 pp)](paper/main_8page_submission.pdf) · [Supplementary Appendix (8 pp)](paper/supplementary_appendix.pdf) · [Overleaf Source (.zip)](paper/GLIE_GT_Conference_Paper.zip) · [Presentation (13 Slides)](BTP_Phase1_Presentation_GP067.pptx) · [Project Report (.docx)](BTP_Phase1_Report_GP067.docx) · [Ripple Live Web UI](ripple_live/) · [Standalone Adaptive V1/V2](standalone_adaptive_rr/)

</div>

---

> **100% Single-Source Reproducibility (`PAPER_RUN_ID`):** Every LaTeX table ([`paper/tables/*.tex`](paper/tables/)), macro ([`paper/generated_tables.tex`](paper/generated_tables.tex)), vector figure ([`paper/figures/`](paper/figures/)), Word report, PowerPoint slide deck, and Streamlit provenance card ([`results/demo_summary.json`](results/demo_summary.json)) is generated deterministically from the clean-commit immutable archive [`results/runs/20261214_150500Z_master_conference_revision`](results/runs/20261214_150500Z_master_conference_revision) (`"dirty": false`) pointed to by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Table of Contents

1. [Project Overview & Core Insight](#1-project-overview--core-insight)
2. [System Architecture & Model Family](#2-system-architecture--model-family)
3. [Headline Benchmark Results](#3-headline-benchmark-results)
   - [Million-Node SNAP Benchmarks (`YouTube 1.13M`, `OPIM-C`, Unclipped WC, `k=5..200`)](#31-million-node-snap-benchmarks-youtube-113m-opim-c-unclipped-wc-k5200)
   - [Controlled `5 × 3` Learning-vs-Structure Attribution](#32-controlled-5--3-learning-vs-structure-attribution)
   - [Matched Tesla T4 GPU vs. CPU & OS Peak RSS Memory](#33-matched-tesla-t4-gpu-vs-cpu--os-peak-rss-memory)
   - [Dynamic Streams, 7 Non-Neural Recency Baselines, & `Config F` Decay Gate](#34-dynamic-streams-7-non-neural-recency-baselines--config-f-decay-gate)
   - [Pre-Registered One-Shot Generalization on Unseen SNAP Networks](#35-pre-registered-one-shot-generalization-on-unseen-snap-networks)
4. [Datasets & Evaluated Regimes](#4-datasets--evaluated-regimes)
5. [Complete Repository Structure](#5-complete-repository-structure)
6. [Quick Start & Full Reproduction](#6-quick-start--full-reproduction)
7. [Interactive Apps (`Streamlit` Studio & `Ripple Live`)](#7-interactive-apps-streamlit-studio--ripple-live)
8. [Pre-Trained Checkpoints & Provenance](#8-pre-trained-checkpoints--provenance)
9. [Contributors & Citation](#9-contributors--citation)

---

## 1. Project Overview & Core Insight

Influence Maximization (IM) selects $k$ seed nodes in a diffusion network $G=(V,E,p)$ to maximize expected cascade spread $\sigma(S)$. Neural IM architectures promise sub-linear seed selection via learned graph embeddings, yet rarely separate **how much gain comes from neural weights versus analytical graph propagation, shortlist filtering, and Reverse Reachable (RR) sampling**.

This repository conducts a rigorous, end-to-end investigation across **17+ real-world networks** (up to **1.13M nodes**, plus real observed **`SNAP Higgs Twitter`** retweet cascades, unmodified official **`tangj90/OPIM`** C++, and **`DeepWalkNeg`** ablations), **26 automated unit/causality/hygiene tests**, **C++17 (`-O3`) multithreaded RR solvers**, and **Holm-Bonferroni corrected statistical audits**, yielding four central scientific findings (`RQ1–RQ4`):

1. **Where Training-Free Structure, Upstream `OPIM-C`, & C++ RR Dominate (Clipped vs. Unclipped WC):** Replacing neural inference + CELF with analytical finite-hop propagation + parallel C++ RR + instant in-store `refine.hpp` swaps (**`Adaptive Structural-RR V1`**) achieves **`271,292.2`** spread on **`YouTube (1.13M N)`** in **`8.52 s`** (8T) — non-inferior to `IMM` (`271,212.4`, `95% CI [-286.4, +446.1]`) at **`2.40×` faster wall-clock time**, beating local `OPIM-C` (`269,554.5`), weighted `Degree Discount` (`269,159.2`), and Tang et al.'s unmodified official **`tangj90/OPIM` (`SIGMOD'18` `1T`: `269,530.9` in `6.13 s` vs local `OPIM-C (1T)` `269,544.6` in `6.72 s`)**. Exact exhaustive `N=14, k=3` verification (`364` subsets, `4,000` worlds) shows `q_C = 0.9901` and `V1-NoSwap` / `Adaptive-V1` / `Confidence-RR` hitting **`0.9868`** (`99.66%` of pool-opt, `OPIM`/`Conf-RR` certified bound coverage `6/6`), while `V2` verified swaps yield clear gains on million-edge graphs (`MathOverflow`: `9,929.36` vs no-swap `9,904.49`). Under **unclipped Weighted Cascade ($1/d_{\mathrm{in}}$)** and large budgets (**`k = 200`**, Proposition 2), full-graph `IMM` / official `OPIM-C` remain sub-second (`0.172 s` / `0.062 s`) and avoid shortlist saturation ($1 - q_C$).
2. **When Learned `GLIE-GT` Weights Help vs. Unrestricted CELF & Analytical Priors:** Across our strictly controlled **`5 × 3` Learning-vs-Structure factorial matrix (`fixed_rr=24000`)**, **Unrestricted `1,000`-MC `CELF`** leads all 4 graphs (`324.62` / `361.95` / `466.65` / `1,206.64`), while `Trained-GLIE-GT::AdaptiveBlock` recovers `14/15` identical seeds to `Unrestricted CELF` on **`CollegeMsg-W2`** (`324.49` vs `324.62` in `0.67 s` PyTorch vs `0.10 s` C++ `CELF`), outperforms pure `FourHop` under `CandidateRR+Swap` on **`CA-GrQc WC`** (`358.84` vs `354.42`), and improves **`CA-GrQc Constant-IC (p=0.10)`** `Sequential` (`459.67` vs `458.41`), while diagnostic shortlist auditing explains why one-shot `s=0` `CandidateRR` drops to `422.75` (`8/20` CELF recall, `518` 1-hop union reach vs `TwoHop` `16/20`, `642`). Meanwhile, pure analytical **`FourHop::CandidateRR+Swap`** achieves **`1,207.23`** (`0.22 s`) on **`ego-Facebook WC`** (`> CELF 1,206.64`), and training `ToupleGDD` `DeepWalkNeg` for 10 epochs (`36–111 s`) shifts `Tripling` by only `[-1.58, +2.31]`. On `Email-Enron` (`T4 GPU`), `GLIE-GT-Lite` trades `-4.31%` spread for `1.83 s` batch latency (`6.4×` faster than file-IMM `11.76 s`).
3. **Temporal Memory (`A–F`), Strict Calendars, & Real Observed Cascades (`SNAP Higgs Twitter`):** Under strictly fixed consecutive calendar intervals (`max = 30.0 d / 89.9 d / 365.0 d`) and genuine non-cumulative dormancy features (`46.0%` negative $c_{\mathrm{temp}}$), **`Config F`** outperforms **all 7 non-neural recency heuristics** on **`email-Eu-core`** (`247.52` vs `244.39`, $\rho(c_{\mathrm{temp}}, \lambda) = +0.374$), whereas `Recent-Deg` wins high-churn `CollegeMsg` (`237.25`) and `sx-mathoverflow` (`1,920.27`). On **real chronological Twitter retweet cascades (`SNAP Higgs`, `354,930` `RT` events, `60%/40%` tie-safe cut)**, zero-MC held-out rollout and empirical future IC both favor simple heuristics (**`DegreeDiscount`**: **`14,376`** real reach in `0.076 s`; **`Recent-Deg`**: **`14,172`** in `0.002 s`) over RR solvers (`13,835`) and `GLIE-GT` (`13,842` in `68.94 s`, though `4Hop`/`GLIE-GT` lead $\ge 2$-hop depth `2,452`).
4. **Honest Exploratory Frozen Checks + Genuinely Untouched Holdout V2:** Locking SHA-256 checkpoints **before** running a single pass shows `H2–H4` pass (`H1` fails transparently on exploratory `Bitcoin OTC` `1.44×` and chronological `wiki-talk-temporal` `1.57×`), while on newly downloaded untouched **Holdout V2** (`p2p-Gnutella09` & `soc-sign-bitcoinalpha`), `Adaptive V1` (`888.58` > `IMM 881.47`, **`H_hold_A: PASS`**), `GLIE-GT Hybrid` matches `CELF-Unrest` spread (`900.00` vs `901.94`) at tied latency (`0.8901 s` vs `0.8895 s`, **`H_hold_B: FAIL`**), and `Degree` (`30.63`) edges `GLIE-GT` (`30.25`) on sparse `bitcoinalpha` (**`H_hold_C: FAIL`**).

<p align="center">
  <img src="paper/figures/system_pipeline_diagram.png" width="48%" alt="System Pipeline Architecture" />
  <img src="paper/figures/large_network_rr_comparison.png" width="48%" alt="Million-Node Benchmark Comparison" />
</p>

---

## 2. System Architecture & Model Family

| Variant / Solver | Parameters | Execution Mode | Key Mechanism | Primary Strength |
| :--- | :---: | :--- | :--- | :--- |
| **`GLIE-GT`** ([`models.py`](src/models.py)) | `129,929` | GPU / CPU | CSR 4-hop analytical surrogate + Graph Transformer (`d=64, 3L, 4H`) + Adaptive Block ($b_t \in \{1,2,4\}$) | Strongest zero-shot `Constant-IC` & `CollegeMsg-W2` block-selection accuracy |
| **`GLIE-GT-Lite`** ([`models.py`](src/models.py)) | `24,665` | GPU / CPU | Distilled lightweight Transformer (`d=32, 2L, 2H`) | `5.27×` fewer parameters; fast T4 GPU batch throughput (`1.83 s` on `Email-Enron`) |
| **`GLIE-GT Mem-F`** ([`models.py`](src/models.py)) | `129,996` | Temporal | Dual-stream `A–F` memory with learned decay gate $\lambda_t \in (0,1)$ | Beats all 7 recency heuristics on moderated temporal streams (`email-Eu-core`) |
| **`GLIE-GT Hybrid` / `Lite-Hybrid`** | `129K` / `24.6K` | CPU + CELF | Neural shortlist ($M=100$) + restricted CELF verification | Matches/beats full CELF spread at `1.4×–3.8×` speedup on unseen static/signed graphs |
| **`Structural-RR+4-Hop`** ([`models.py`](src/models.py)) | `0` (Training-Free) | C++17 (`8T`) | Weighted Deg + PR + 2-Hop shortlist -> parallel C++ RR + 4-hop swap | Zero training, identical spread to `GLIE-GT-RR` (`50/50` unswapped seed ties) |
| **`Adaptive Structural-RR V1`** ([`refine.hpp`](src/cpp_imm/refine.hpp)) | `0` (Training-Free) | C++17 (`8T`) | Zero-MC in-store RR greedy swaps (`<1 ms`) + feasible pool scaling (`k <= N`) | Fastest overall on `1.13M` `YouTube` clipped WC (`7.49 s`, matches `IMM` spread) |
| **`Adaptive Structural-RR V2`** ([`rr_solver.cpp`](src/cpp_imm/rr_solver.cpp)) | `0` (Training-Free) | C++17 (`8T`) | Auto pool `{100,300,600}` + stability stop + 96-trial swap filter | Highest `MathOverflow` spread (`9,900.58`); avoids harmful swaps (`24/24` validated) |
| **`Confidence-RR`** ([`rr_solver.cpp`](src/cpp_imm/rr_solver.cpp)) | `0` (Training-Free) | C++17 (`8T`) | Independent two-bank Chernoff stopping + `bank2` zero-MC swap check | Statistical guarantee (`OPIM-C`-style) with `2.02 s` runtime on `YouTube` |
| **Classical & External Baselines** | — | C++17 / Python | `IMM`, `OPIM-C` (SIGMOD'18), `CELF`, `CELF++`, `Degree Discount`, `ToupleGDD` | Unbiased rigorous reference baselines across static, unclipped, & temporal regimes |

---

## 3. Headline Benchmark Results

### 3.1 Million-Node SNAP Benchmarks (`YouTube 1.13M`, `OPIM-C`, Unclipped WC, `k=5..200`)

Matched 8-thread macOS M4 benchmarks comparing `Adaptive V1`, `Confidence-RR`, `IMM`, `OPIM-C`, weighted `Degree Discount`, and `4Hop-RR` across both **clipped WC** (`[0.01, 0.50]`) and **standard unclipped WC** (`p(u,v) = 1/d_in(v)`) ([`results/unclipped_and_multibudget_rr.json`](results/unclipped_and_multibudget_rr.json)):

| Dataset | Mode (`k`) | `IMM (C++ -O3)` | `OPIM-C (SIGMOD'18)` | `Confidence-RR` | `Degree Discount` | `Adaptive V1 (ours)` | `V1 vs IMM (95% CI)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Clipped WC (`k=20`) | `271,212.4` (`20.46 s`) | `269,554.5` (`1.99 s`) | `270,316.2` (`2.24 s`) | `269,159.2` (`1.45 s`) | **`271,292.2`** (`8.52 s`) | `+79.8` `[-286.4, +446.1]` (`2.40×` faster) |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Unclipped WC (`1/d_in`, `k=20`) | **`105,751.0`** (`0.172 s`) | `102,670.1` (`0.061 s`) | — | `104,083.6` (`1.33 s`) | `105,548.5` (`0.979 s`) | `-202.5` (`Official tangj90`: `103,029.1` in `0.062 s`) |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Clipped WC **Large Budget (`k=200`)** | **`283,350.0`** (`35.44 s`) | `275,152.1` (`7.47 s`) | `274,322.6` (`9.74 s`) | — | `275,203.4` (`13.45 s`) | `-8,146.6` (shortlist ceiling $1-q_C$, Prop. 1) |
| **`WikiTalk-tail1M`** (`220K N`, Chron.) | Clipped WC (`k=20`) | **`90,151.2`** (`0.027 s`) | `88,704.1` (`0.007 s`) | `88,734.4` (`0.079 s`) | `89,645.1` (`0.278 s`) | `90,006.2` (`0.084 s`) | `-145.0` |

> **660-Run Matched Suite (`results/adaptive_v1_v2_benchmark.json`):** Across 20 fresh `YouTube` seeds, **`Adaptive V1`** (`271,249.74` in `8.125 s`) beats `IMM` (`271,128.14` in `19.586 s`) by `2.41×`, while **`Adaptive V2`** (`271,233.46` in `8.762 s`) is faster on `20/20` runs (`2.32×` median speedup) and leads `MathOverflow` overall (`9,900.58` vs `IMM 9,882`, `CI [+8.49, +28.33]`).

<p align="center">
  <img src="paper/figures/pareto_latency_vs_spread.png" width="48%" alt="Pareto Latency vs Spread" />
  <img src="paper/figures/adaptive_hybrid_lite.png" width="48%" alt="Adaptive Hybrid Lite Comparison" />
</p>

---

### 3.2 Controlled `5 × 3` Pure-Ranker Matrix, Unrestricted CELF, Exact Opt, & `V2` Ablation

Crossing **5 Pure Single-Rankers** (`Degree`, `TwoHop`, `FourHop`, 5-init `RandomInit-GT`, `Trained-GLIE-GT`) $\times$ **3 Selection Decoders** (`Sequential`, `AdaptiveBlock` [`97.38%–100.0%` retention], pure `300`-node `CandidateRR+Swap`, `fixed_rr=24000`) alongside **`Unrestricted CELF (1,000 MC)`** and **`MultiSource-RR (100/150/25/25)`** ([`results/learning_vs_structure_5x3.json`](results/learning_vs_structure_5x3.json)):

| Dataset & Regime | `CELF (250)` / **`Unrestricted (1k)`** | `FourHop` (Pure) | `RandomInit-GT` (5-Init) | **`Trained-GLIE-GT`** | `MultiSource-RR` / Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`CollegeMsg-W2`** (`k=15`, `AdaptiveBlock`) | `324.02` / **`324.62`** (`0.10 s` C++) | `323.18` (`0.04 s`) | `323.18±0.00` (`0.68 s`) | **`324.49`** (`0.67 s`) | Matches `Unrest-Py` (`324.49`, `14/15` overlap) **`10.4×`** faster (`7.04 s`); `CandRR` ties `324.13` |
| **`CA-GrQc Const-IC (p=0.10)`** (`k=20`, `AdaptiveBlock`) | `452.83` / **`466.65`** (`1.92 s`) | `458.41` (`0.15 s`) | `458.17±0.52` (`5.05 s`) | **`459.67`** (`4.65 s`) | `Trained-GLIE-GT` leads `Adp`; **`TwoHop`** (`458.59`) > `MultiSource` (`454.62`) on `CandRR` |
| **`CA-GrQc WC`** (`k=20`, `CandidateRR` vs `Adapt`) | `359.21` / **`361.95`** (`0.73 s`) | `354.42` (`347.86` Adp) | `354.42±0.00` (`347.86` Adp) | **`358.84`** (`352.65` Adp) | `Trained-GLIE-GT` (`99.23%` Adp) beats pure `4Hop` (`97.38%` Adp) & `CandRR` |
| **`ego-Facebook WC`** (`k=20`, `CandidateRR+Swap`) | `1201.32` / **`1206.64`** (`2.51 s`) | **`1207.23`** (`0.22 s`) | `1207.20±0.07` (`0.64 s`) | `1200.05` (`1182.50` Adp) | Pure **`4Hop::CandRR+Swap`** exceeds `CELF-Unrest` & `MultiSource` (`1201.17`) |

> **Exact `N=14` Opt & Isolated `V2` Component Ablations ([`results/exact_and_v2_ablations.json`](results/exact_and_v2_ablations.json)):** Over 6 diverse `14`-node graphs (`k=3`, `364` exhaustive subsets, `4,000` worlds), `mean q_C = 0.9901` (`V1-NoSwap = Adaptive-V1 = Confidence-RR = 0.9868`, `99.66%` of pool-opt `S*_C`), with `OPIM-C`/`Confidence-RR` achieving **`6/6` certified bound coverage** and reporting `certified=False` honestly on cap exhaustion. Across `k=20` V2 ablations, **`V2-Full-VerifiedSwap`** leads all three large graphs (`MathOverflow`: `9,929.36` vs no-swap `9,904.49`; `AskUbuntu`: `42,555.24`; `Email-EuAll`: `11,977.52`).

---

### 3.3 Matched Tesla T4 GPU vs. CPU & OS Peak RSS Memory

- **Same-VM Google Colab Tesla T4 GPU vs. 2-vCPU C++ ([`results/cuda_gpu_timings_v2.json`](results/cuda_gpu_timings_v2.json)):**
  - **`Email-Enron`** (`36.7K N`, `367.7K E`): GPU **`GLIE-GT-Lite (Adapt)`** trades `-4.31%` spread (`10,687.7`) for **`1.83 s`** throughput vs file-based `C++ IMM` (`11.76 s`, `11,169.0`), while 2-thread **`Adaptive V2`** leads spread (`11,190.2` in `4.10 s`; note historical `CELF` T4 runs shared `seed=42`, now separated to `seed=9100` in [`colab_gpu_benchmark.py`](src/colab_gpu_benchmark.py)).
  - **`soc-Epinions1`** (`75.9K N`, `508.8K E`): 2-thread **`Adaptive V2`** finishes in **`0.79 s`** (`8,689.3` spread) vs T4 GPU `Lite` (`4.10 s`, `3,562 MB` VRAM).
- **Isolated Subprocess OS Peak RSS (`ru_maxrss`, [`results/sweeps_and_rss.json`](results/runs/20261214_150500Z_master_conference_revision/sweeps_and_rss.json)):** Full `GLIE-GT` uses `1.81–2.61 GB` on `Wiki-Vote` / `ego-Facebook`, vs `1.28–1.79 GB` (`Lite`), `468–639 MB` (`Lite-Hybrid`), and `85–213 MB` (`C++ IMM` / `CELF`).

---

### 3.4 Dynamic Streams, 7 Non-Neural Recency Baselines, & `Config F` Decay Gate

Evaluating `Config F` (`129,996` params) against **7 non-neural temporal recency heuristics**, **strictly non-clamped consecutive calendar windows (`max = 30.0 d / 89.9 d / 365.0 d`)**, and **3-seed isolation with genuine dormancy features (`46.0%` negative $c_{\mathrm{temp}}$)** ([`results/temporal_rigor_config_f.json`](results/temporal_rigor_config_f.json)):

| Stream | Best Non-Neural Recency Heuristic | **`Config F` (`Learned Decay`)** | Key Structural Finding |
| :--- | :---: | :---: | :--- |
| **`email-Eu-core-temporal`** | `Sliding-StructRR`: `244.39` (`Recent-Deg`: `242.81`) | **`247.52`** | Beats all 7 recency baselines; $\rho(c_{\mathrm{temp}}, \lambda) = +0.374$ |
| **`CollegeMsg`** | **`Recent-Deg`**: **`237.25`** | `230.14` (3-seed: **`233.28±0.82`** > `Fixed`/`HandExp` `232.91±1.14`) | High-churn bursts favor raw recency; learned decay improves over fixed memory |
| **`sx-mathoverflow`** | **`Recent-Deg`**: **`1920.27`** | `1862.68` (`Config F` flips `B:-13.48 -> +8.14` vs prefix `NoMem`) | Extreme newcomer churn favors recency weighting |
| **Strict Rolling (`30.0 d` / `89.9 d` / `365.0 d`)** | `IMM`: `119.41` / `236.32` / `1,322.74` (`Deg 1,463.36`) | **`GLIE-GT (Adapt)`**: **`121.33`** / **`240.30`** / `1,434.60` | Persists across 5 full non-clamped calendar windows |

<p align="center">
  <img src="paper/figures/factorial_2x2_verdict.png" width="48%" alt="Corrected 2x2 Factorial Audit" />
  <img src="paper/figures/memory_af_and_unseen.png" width="48%" alt="Memory A-F & Pre-Registered Unseen" />
</p>

---

### 3.5 Exploratory Frozen Tests & Genuinely Untouched Holdout V2

Checkpoints (`sha256` locked) were evaluated in **exploratory frozen tests** ([`results/unseen_frozen_eval.json`](results/unseen_frozen_eval.json); `H2` `Adapt 732.24 > b=8 704.93`, `H3`, `H4` passed; `H1` failed on `Bitcoin OTC` `1.44×` and `WikiTalk` `1.57×`) plus a **genuinely untouched Holdout V2** protocol locked *before* downloading `p2p-Gnutella09` (`8.1K N`) and `soc-sign-bitcoinalpha` (`3.7K N`) ([`results/unseen_untouched_holdout_v2.json`](results/unseen_untouched_holdout_v2.json), `1,000` shared worlds, `H_hold_A: PASS`, `H_hold_B: FAIL` [`0.8901 s` vs `0.8895 s`], `H_hold_C: FAIL`):

| Dataset (`Status`) | Setting | `Degree` | `CELF (FW / Unrest)` | `IMM (C++ -O3)` | `Adaptive V1` | `GLIE-GT (b=1)` | `GLIE-GT (Adapt)` | `Lite (Adapt)` | `GLIE-GT Hybrid` | `Mem-F` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p2p-Gnutella08`** (`Exploratory`) | Static WC (`k=20`) | `591.00` (`0.01s`) | `735.54` (`0.77s`) | `734.71` (`0.03s`) | — | `728.97` (`6.17s`) | `732.24` (`1.59s`) | `729.38` (`0.57s`) | **`735.54`** (`0.66s`) | — |
| **`soc-sign-bitcoinotc`** (`Exploratory`) | Signed Trust (`k=15`) | **`37.75`** (`0.01s`) | `36.62` (`0.21s`) | `37.66` (`0.02s`) | — | `37.58` (`2.78s`) | `37.58` (`1.92s`) | `36.73` (`0.66s`) | `37.30` (`0.22s`) | `37.43` (`2.09s`) |
| **`wiki-talk-temporal`** (`Exploratory`) | Chron. 250K (`k=15`) | `6287.89` (`0.07s`) | **`6439.35`** (`1.42s`) | `6417.02` (`0.05s`) | — | `6401.06` (`34.34s`) | `6404.35` (`21.94s`) | `6434.66` (`5.67s`) | `6429.09` (`2.06s`) | `6420.63` (`21.38s`) |
| **`p2p-Gnutella09`** (**`Untouched V2`**) | Static WC (`k=20`) | `772.51` (`0.01s`) | **`901.94`** (`0.89s` Unr) | `881.47` (`0.010s`) | `888.58` (`0.009s`) | `891.59` (`7.75s` Seq) | `860.45` (`2.43s`) | — | `900.00` (`0.89s`) | — |
| **`soc-sign-bitcoinalpha`** (**`Untouched V2`**) | Signed Trust (`k=15`) | **`30.63`** (`0.004s`) | — | `28.36` (`0.006s`) | `28.36` (`0.007s`) | — | `30.25` (`1.32s`) | — | — | — |

---

## 4. Datasets & Evaluated Regimes

All SNAP and SocioPatterns datasets are downloaded/cached automatically into `data/` (`gitignored` due to GitHub's 100 MB limit on `wiki-talk-temporal.txt`) on first execution by [`src/data_loader.py`](src/data_loader.py):

| Category | Dataset | Scale (`|V|`, `|E|`) | Diffusion / Protocol |
| :--- | :--- | :---: | :--- |
| **Static Mid-Scale** | `ego-Facebook`, `Wiki-Vote`, `CA-HepTh`, `CA-GrQc` | `4.0K–9.9K N`, `27K–176K E` | Clipped WC, Constant-IC (`p=0.10`), Linear Threshold (`LT`) |
| **Massive Million-Scale** | `sx-mathoverflow`, `sx-askubuntu`, `email-EuAll`, `WikiTalk-tail1M`, `com-youtube` | `24.8K–1.13M N`, up to `5.98M E` | Clipped WC, Unclipped WC (`1/d_in`), `k in {5, 10, 20, 50, 100, 200}`, `LT` |
| **Colab GPU Dense Mid** | `Email-Enron`, `soc-Epinions1` | `36.7K–75.9K N`, `368K–509K E` | Matched same-VM Tesla T4 GPU vs 2-vCPU C++ IMM |
| **Dynamic Streams** | `CollegeMsg`, `email-Eu-core-temporal`, `sx-mathoverflow`, `HighSchool2013` | `327–24.8K N` | Prospective prefix->next windows (`equal_events` & `30d/90d/365d` calendar) |
| **Frozen & Untouched Holdout** | `p2p-Gnutella08`, `soc-sign-bitcoinotc`, `wiki-talk-temporal`, **`p2p-Gnutella09`**, **`soc-sign-bitcoinalpha`** | `3.7K–96.6K N` | Strictly zero tuning; SHA-256 locked checkpoints (`v2` untouched) |
| **Synthetic Training Family** | 7-Family Diverse Generator (BA, ER, SBM overlap, Hier. Bridges, Core-Periphery, Tree, LFR) | `100–10K N` | Offline diffusion target generation (never leaks SNAP test graphs) |

---

## 5. Complete Repository Structure

```text
influence-maximization/
├── README.md                           # Project overview, full benchmarks, & reproduction guide
├── HANDOVER.md                         # Engineering changelog & architecture handover manual
├── requirements.txt                    # Python dependencies (PyTorch, SciPy, NumPy, Streamlit, python-docx/pptx)
├── app.py                              # Interactive Streamlit Diffusion Studio (V1/V2, 4Hop-RR, GLIE-GT, Live Compare)
├── colab_cuda_runner.ipynb             # Self-contained Google Colab T4 GPU reproduction notebook
├── BTP_Phase1_Report_GP067.docx        # Auto-built Microsoft Word project thesis report
├── BTP_Phase1_Presentation_GP067.pptx  # Auto-built 13-slide defense presentation deck
├── docs/
│   └── Project_Report_BTP_Phase1_GP067.pdf # Phase-1 DTU B.Tech report archive
├── paper/
│   ├── main.tex / main.pdf             # 18-page complete IEEEtran monograph (Main + Refs + Appendices A–B)
│   ├── main_8page_submission.tex/.pdf  # Exact 8-page standalone anonymized conference submission PDF
│   ├── supplementary_appendix.tex/.pdf # 8-page standalone Supplementary Appendices A–B
│   ├── generated_tables.tex / tables/  # Single-source LaTeX tables generated from PAPER_RUN_ID
│   ├── figures/                        # High-DPI vector PDF & PNG plots rendered throughout paper & README
│   └── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source & PDF submission archive
├── src/
│   ├── cpp_imm/                        # C++17 (-O3) native solvers: imm_solver.cpp, rr_solver.cpp, refine.hpp
│   ├── rr_native.py                    # Zero-copy ctypes wrapper (IMM, OPIM-C, Confidence-RR, V1/V2, paired MC)
│   ├── models.py                       # GLIE-GT, GLIE-GT-Lite, Mem-F, Structural-RR+4-Hop, Adaptive V1/V2, CSR ops
│   ├── baselines.py                    # CELF (FW & legacy), CELF++, Weighted Degree Discount, PageRank, IMM/OPIM-C
│   ├── ic_simulator.py / live_edges.py # Live-edge & tie-safe TimeRespectingICGraph paired evaluators
│   ├── data_loader.py                  # 14+ SNAP datasets (global-chron WikiTalk, unclipped WC) & 7-family generators
│   ├── train.py / ablations.py         # Supervised, Tomorrow-Marginal, Lite distillation & No-DiffGate / Hop ablations
│   ├── large_network_rr_benchmark.py   # 5 massive graphs (up to YouTube 1.13M, 10 seeds, Student-t CIs)
│   ├── peer_review_experiments.py      # 5x3 Attribution, OPIM-C/Unclipped/Multi-Budget & Recency/Config-F suites
│   ├── prospective_dynamic.py          # Temporal prefix->future evaluation, Memory A–F & rolling calendar windows
│   ├── factorial_verdict.py            # Per-cell 2x2 contrasts, 95% CIs, Holm-Bonferroni & min..max retention
│   ├── convincing_benchmarks.py        # 10-rep median/IQR CPU timings & isolated subprocess OS Peak RSS (`ru_maxrss`)
│   ├── colab_gpu_benchmark.py          # Matched Tesla T4 GPU vs CPU IMM / CELF runner
│   ├── master_revision_suite.py        # Clean-commit (`"dirty": false`) master benchmark orchestrator
│   ├── build_all_artifacts.py          # Single-source builder for tables, figures, Word report, PPTX & demo JSON
│   ├── build_ppt.py / build_report.py  # Automated 13-slide PPTX & DOCX generators
│   └── quick_reproduce.py              # <1 min smoke verification script
├── tests/
│   ├── test_diffusion.py               # Live-edge, LT, & fixed-world greedy invariants
│   └── test_temporal_correctness.py    # 23 causality, eligibility, dormancy, Confidence-RR, fixed_rr & hygiene tests (26/26 total)
├── checkpoints/                        # 32 SHA-256 locked checkpoints (GLIE, GLIE-GT, Lite, RR, Mem-F, 5-seed sets)
├── external_baselines/                 # ToupleGDD evaluation & fine-tuning wrappers (`eval_touplegdd.py`, etc.)
├── results/
│   ├── PAPER_RUN_ID.txt                # Pinned immutable run: 20261214_150500Z_master_conference_revision
│   ├── demo_summary.json               # Precomputed provenance payload powering Streamlit Studio
│   └── runs/<run_id>/                  # Complete stamped JSONs + manifest.json (32 ckpts + 30 datasets + 31 artifacts SHA-256)
├── standalone_adaptive_rr/             # Standalone training-free Adaptive Structural-RR V1 & V2 packages + 660-run CSVs
└── ripple_live/                        # Standalone interactive HTML5/JS + Python Live Cascade Visualizer & benchmarks
```

---

## 6. Quick Start & Full Reproduction

```bash
# 1. Clone & set up Python environment
git clone https://github.com/divyanshxcode/influence-maximization.git
cd influence-maximization
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify all 26 unit, causality, dormancy, Confidence-RR, fixed_rr, chron-WikiTalk, OPIM-C & LaTeX hygiene tests
python -m unittest discover -s tests -v

# Or run the one-command end-to-end artifact reproducer (`C++ compile -> tests -> smoke -> build_all_artifacts`)
./reproduce.sh

# 3. Compile native C++17 (-O3) RR/IMM/OPIM-C/V1/V2 shared libraries (macOS / Linux)
#    (Note: src.rr_native also auto-compiles cleanly on first import.)
c++ -O3 -std=c++17 -shared -fPIC src/cpp_imm/rr_solver.cpp -o src/cpp_imm/rr_solver.so -pthread
c++ -O3 -std=c++17 src/cpp_imm/imm_solver.cpp -o src/cpp_imm/imm_solver -pthread

# 4. Run quick (<1 min) end-to-end smoke check (V1/V2, 4Hop-RR, GLIE-GT, Decision Matrix)
python -m src.quick_reproduce

# 5. Reproduce key benchmark suites (optional — results already saved & verified)
python -m src.peer_review_experiments --part all
python -m src.large_network_rr_benchmark
python -m src.master_revision_suite

# 6. Rebuild all LaTeX tables, vector PDF/PNG figures, DOCX report, 13-slide PPTX & demo JSON
python -m src.build_all_artifacts

# 7. Compile all 3 PDFs cleanly via Tectonic (0 broken refs, 0 Overfull \hbox)
cd paper && tectonic -X compile main.tex && tectonic -X compile main_8page_submission.tex && tectonic -X compile supplementary_appendix.tex
```

---

## 7. Interactive Apps (`Streamlit` Studio & `Ripple Live`)

- **Streamlit Full Benchmark Studio ([`app.py`](app.py)):** Run live seed selection across `Adaptive Structural-RR V1/V2`, `GLIE-GT`, `GLIE-GT-Lite`, `OPIM-C`, `IMM`, and `CELF`, compare spreads side-by-side, inspect `PAPER_RUN_ID` provenance cards, and explore synthetic overlapping communities:
  ```bash
  streamlit run app.py
  ```
- **Ripple Live Web Visualizer ([`ripple_live/`](ripple_live/)):** Standalone interactive HTML5/JS + Python diffusion explorer for watching cascade ripples propagate hop-by-hop across real networks:
  ```bash
  cd ripple_live && python3 server.py   # or open ripple_live/index.html directly
  ```

---

## 8. Pre-Trained Checkpoints & Provenance

All **32 neural checkpoints** (`checkpoints/`) and **30 datasets / cached CSR files** (`data/`) alongside **31 saved result JSONs** are version-locked via SHA-256 in [`manifest.json`](results/runs/20261214_150500Z_master_conference_revision/manifest.json):

- **Core Architectures:** `glie.pt` (`33,537` params), `glie_orig.pt` (authentic 2-layer readout GLIE baseline), `glie_gt.pt` (`129,929` params), `glie_gt_k50.pt`, `glie_gt_lite.pt` (`24,665` params), `glie_gt_lite_distilled.pt`, `glie_gt_lite_rr.pt`, `gnn_rank.pt`.
- **Ablation & Objective Variants:** `glie_gt_h2.pt`, `glie_gt_h4.pt`, `glie_gt_h6.pt` (hop-depth gate sweeps), `glie_gt_tomorrow.pt`, `glie_gt_tomorrow_marginal.pt` (`G_{t+1}` contrastive marginal training), `glie_gt_mem_f.pt` (`129,996` params, learned decay gate).
- **Controlled Multi-Seed Sets:** 5 independent training seeds `{42, 123, 456, 789, 999}` for `glie_gt_s*.pt` (`42, 123, 999`), `glie_gt_lite_s*.pt`, `glie_gt_lite_rr_s*.pt`, and `glie_gt_mem_f_s*.pt`.

---

## 9. Contributors & Citation

- **Authors:** Divyansh Singh, Garvit Gandhi, Kartikey Jindal — Department of Computer Science & Engineering, Delhi Technological University (DTU)
- **Faculty Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, DTU
- **Further Technical Notes:** See [`HANDOVER.md`](HANDOVER.md) and [`standalone_adaptive_rr/v2/FINDINGS.md`](standalone_adaptive_rr/v2/FINDINGS.md).

```bibtex
@misc{singh2026gliegt,
  title         = {Does Learning Improve Influence Maximization? An Empirical Study of Graph Transformers, Adaptive Block Selection, and Scalable Reverse Reachability},
  author        = {Singh, Divyansh and Gandhi, Garvit and Jindal, Kartikey and Kumar, Sanjay},
  year          = {2026},
  howpublished  = {Delhi Technological University (DTU) B.Tech Project GP067},
  url           = {https://github.com/divyanshxcode/influence-maximization}
}
```
