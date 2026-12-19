<div align="center">

# When Does Learning Help Influence Maximization?

### A Controlled Study of Graph Transformers (`GLIE-GT`, `Mem-F`, `Lite`), Analytical Propagation, and Adaptive Reverse Reachable Sampling (`4Hop-RR`, `Adaptive V1`, `Confidence-RR`)

[![Release](https://img.shields.io/badge/Release-v2.8--paper-2563eb?style=for-the-badge)](https://github.com/divyanshxcode/influence-maximization/releases/tag/v2.8-paper)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](src/models.py)
[![C++17](https://img.shields.io/badge/C%2B%2B17--O3-Pthreads-00599c?style=for-the-badge&logo=cplusplus&logoColor=white)](src/cpp_imm/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-32%20%2F%2032%20Passing-16a34a?style=for-the-badge)](tests/)
[![Paper](https://img.shields.io/badge/IEEEtran-8p%20Sub%20%2B%2017p%20%2B%2010p%20App-b91c1c?style=for-the-badge)](paper/main.pdf)

**Delhi Technological University (DTU) — B.Tech Major Project (`DTU/CSE/BTP/GP067`)**  
**Divyansh Singh** · **Garvit Gandhi** · **Kartikey Jindal**  
*Supervised by **Dr. Sanjay Kumar**, Department of Computer Science & Engineering, DTU*

[Full Monograph (17 pp)](paper/main.pdf) · [Conference Submission PDF (8 pp)](paper/main_8page_submission.pdf) · [Supplementary Appendix (10 pp)](paper/supplementary_appendix.pdf) · [Overleaf Source (.zip)](paper/GLIE_GT_Conference_Paper.zip) · [Double-Blind Source (.zip)](paper/GLIE_GT_DoubleBlind_Submission.zip) · [Presentation (13 Slides)](BTP_Phase1_Presentation_GP067.pptx) · [Project Report (.docx)](BTP_Phase1_Report_GP067.docx) · [Ripple Live Web UI](ripple_live/) · [Standalone Adaptive V1/V2](standalone_adaptive_rr/)

</div>

---

> **100% Single-Source Reproducibility (`PAPER_RUN_ID`):** Every LaTeX table ([`paper/tables/*.tex`](paper/tables/)), macro ([`paper/generated_tables.tex`](paper/generated_tables.tex)), vector figure ([`paper/figures/`](paper/figures/)), Word report, PowerPoint slide deck, and Streamlit provenance card ([`results/demo_summary.json`](results/demo_summary.json)) is generated deterministically from the clean-commit immutable archive [`results/runs/20261218_151030Z_v26_final_submission`](results/runs/20261218_151030Z_v26_final_submission) (`"dirty": false`) pointed to by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Table of Contents

1. [Project Overview & Core Insight](#1-project-overview--core-insight)
2. [System Architecture & Model Family](#2-system-architecture--model-family)
3. [Headline Benchmark Results](#3-headline-benchmark-results)
   - [Million-Node SNAP Benchmarks (`YouTube 1.13M`, `OPIM-C`, Unclipped WC, `k=5..200`)](#31-million-node-snap-benchmarks-youtube-113m-opim-c-unclipped-wc-k5200)
   - [Controlled `5 × 4` Learning-vs-Structure Attribution](#32-controlled-5--4-learning-vs-structure-attribution-unrestricted-celf-exact-2e-opt--v2-ablation)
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

This repository conducts a rigorous, end-to-end investigation across **18+ real-world networks** (up to **1.13M nodes**, plus 5-split **`SNAP Higgs Twitter`** temporal reachability replay, unmodified official **`tangj90/OPIM`** C++ Pareto sweep, and 3-seed **`DeepWalkNeg`** ablations), **32 automated unit/causality/certification/hygiene tests**, **C++17 (`-O3`) multithreaded RR solvers**, and **Holm-Bonferroni corrected statistical audits**, yielding four central scientific findings (`RQ1–RQ4`):

1. **Where Training-Free Structure, Upstream `OPIM-C`, & C++ RR Dominate (Clipped vs. Unclipped WC):** Replacing neural inference + CELF with analytical finite-hop propagation + parallel C++ RR + instant in-store `refine.hpp` swaps (**`Adaptive Structural-RR V1`**) achieves **`271,292.2`** spread on **`YouTube (1.13M N)`** in **`7.60 s`** (8T; and **`270,892.6`** in **`2.38 s`** at `4K` cap) — no statistically clear difference in spread vs.\ `IMM` (`271,212.4`, `95% CI [-286.4, +446.1]`) at **`2.39×` lower latency**, beating local `OPIM-C` (`269,554.5`), weighted `Degree Discount` (`269,159.2`), and Tang et al.'s unmodified official **`tangj90/OPIM` (`SIGMOD'18` Pareto sweep $\varepsilon \in \{0.35, 0.25, 0.15\}$: `269,355.4` in `5.71 s` vs `V1 (8T, 40K)` `271,153.6` in `8.30 s`)**. Exact $2^{|E|}$ live-edge enumeration across `7` topologies (including nontrivial `q_C < 1` `CorePackTrap` `0.7351`, `0` MC error) confirms `q_C in [0.7351, 1.0000]` (mean `0.9264`), `OPIM-C` `7/7`, and pool-scoped 3-bank `Confidence-RR` covering **`7/7` pool bounds vs.\ `5/7` global bounds** (`cap=50` uncertified `7/7`, independent `bank3` per-stage $\alpha=0.05$ swap check). In exploratory unified `2×2×2` V2 ablations, verified swaps lift `MathOverflow` (`9,929.36` vs `9,904.49`). Under **unclipped Weighted Cascade ($1/d_{\mathrm{in}}$)** and large budgets (**`k = 200`**, Prop. 1), full-graph `IMM` / official `OPIM-C` remain sub-second (`0.147 s` / `0.063 s`).
2. **When Learned `GLIE-GT` Weights Help vs. Unrestricted CELF & Analytical Priors:** Across our de-confounded **`5 × 4` Learning-vs-Structure factorial matrix (`fixed_rr=24000`, `NoSwap` & `CommonSwap` with zero shortlist exits)**, **Unrestricted `1,000`-MC `CELF`** leads 3 of 4 graphs (`324.62` / `361.95` / `466.65` / `1,206.64`), while `Trained-GLIE-GT::AdaptiveBlock` recovers `14/15` identical seeds to `Unrestricted CELF` on **`CollegeMsg-W2`** (`324.49` vs `324.62` in `0.69 s` PyTorch vs `0.08 s` C++ `CELF`), outperforms controls under `Candidate-RR` on **`CA-GrQc WC`** (`358.84` vs `354.42`, `CommonSwap`), and leads `Sequential`/`Adaptive` on **`CA-GrQc Const-0.10`** (`459.67` vs `458.41`), whereas Candidate Diversity controls (`Rand300-1.2K` `445.20`; training-free `TwoHop-MMR` **`461.34`** & `FourHop-MMR` `461.07` vs `GLIE-GT-MMR` `460.95`, diff `-0.39` `[-1.04, +0.26]`) demonstrate under the evaluated conditions that diversification itself—not learned weights alone—rescues core-packed `Cand-RR` (`418.19`). Pure analytical **`4Hop::Cand-RR (CommonSwap)`** achieves **`1,207.23`** (`0.21 s`) on **`ego-Facebook WC`** (`> CELF 1,206.64`), and a `3`-seed `ToupleGDD` `DeepWalkNeg` sensitivity check (`+34–113 s`; upstream `random_walk` uses unseeded `random.Random()`) shifts `Tripling` by only `Δ in [-0.21, +4.04]`. On `Email-Enron` (`T4 GPU`), `GLIE-GT-Lite` trades `-4.49%` spread for `1.83 s` latency (`6.4×` faster than file-IMM `11.76 s`).
3. **Temporal Memory (`A–F`), Strict Calendars, & Multi-Split `SNAP Higgs` Replay:** Across fixed calendar intervals (`30.0 d / 89.9 d / 365.0 d`, **all `5/5` eligible steps evaluated, `0` skipped**) and aligned `3`-seed `Config F` features (using positive net-degree proxy `max(0, d^+_t - d^+_{t-1})`, leaving `30.0%` of node-step observations with newly added outgoing edges at `0` net change and producing `39.2%–52.8%` negative $c_{\mathrm{temp}}$ vertices), `Config F` beats all 7 recency heuristics on `email-Eu-core` (`247.52` vs `244.39`) while aligned `3`-seed CIs cross zero (`CollegeMsg` `233.50±0.22` vs `232.68±0.61`, `Δ=+0.82` `[-1.01, +2.66]`; `email-Eu-core` `Δ=+0.19` `[-0.41, +0.80]`). On **5-split `SNAP Higgs Twitter` temporal reachability replay (`40%..80%`, multiplicity weight $1-0.85^c$, overlapping non-causal cuts)**, `GLIE-GT-Lite` wins `40%` (`25,826`), while cheap heuristics win 4 of 5 splits (`Recent-Event-Deg` `50%` `20,243` & `70%` `8,221`; `DegreeDiscount` `60%` `14,376`; `Degree` `80%` `4,998`).
4. **Honest Exploratory Checks + Restored Holdout V2 (`5`-Rep Static & `1`-Pass Temporal):** Preserving verbatim commit `79ff0bf` protocol `60bafb00...` (+ timing/rerun amendments in `preregistered_holdout_v2_amendments.json`, with `5`-rep timings on static `p2p-Gnutella09` vs `1` timing pass/step on chronological `soc-sign-bitcoinalpha`): `Adaptive V1` (`888.58`, `0.0083 s` > `IMM 881.47`, **`H_hold_A: PASS`**); `GLIE-GT Hybrid` matches `CELF-Unrest` (`900.00` vs `901.94`, `0.901 s` IQR `0.003 s` vs `0.925 s` IQR `0.018 s` archived, passing **`H_hold_B`** in archive yet failing the strict speed criterion on independent rerun [`0.891 s` vs `0.887 s`]); sparse **`soc-sign-bitcoinalpha`**: `Degree` (`30.63`) > `GLIE-GT` (`30.25`, **`H_hold_C: FAIL`**).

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
| **`Adaptive Structural-RR V1`** ([`refine.hpp`](src/cpp_imm/refine.hpp)) | `0` (Training-Free) | C++17 (`8T`) | Zero-MC in-store RR greedy swaps (`<1 ms`) + feasible pool scaling (`k <= N`) | Fastest high-spread solver on `1.13M` `YouTube` clipped WC (`7.60 s` at `40K`; `2.38 s` at `4K`) |
| **`Adaptive Structural-RR V2`** (Exploratory) | `0` (Training-Free) | C++17 (`8T`) | Auto pool `{100,300,600}` + stability stop + 96-trial swap filter | Exploratory policy; `MathOverflow` (`9,929.36`), picks `Fixed300` on `8/9` real settings |
| **`Confidence-RR`** ([`rr_solver.cpp`](src/cpp_imm/rr_solver.cpp)) | `0` (Training-Free) | C++17 (`8T`) | Independent 3-bank Chernoff stopping (`bank1/2`) + `bank3` paired swap test (combined sample total `rr_bank1+2+3`) | Pool-scoped statistical guarantee (`2.59 s`, `6,300` total RR on `YouTube`) |
| **Classical & External Baselines** | — | C++17 / Python | `IMM`, `OPIM-C` (SIGMOD'18), `CELF`, `CELF++`, `Degree Discount`, `ToupleGDD` | Unbiased rigorous reference baselines across static, unclipped, & temporal regimes |

---

## 3. Headline Benchmark Results

### 3.1 Million-Node SNAP Benchmarks (`YouTube 1.13M`, `OPIM-C`, Unclipped WC, `k=5..200`)

Matched 8-thread macOS M4 benchmarks comparing `Adaptive V1`, `Confidence-RR`, `IMM`, `OPIM-C`, weighted `Degree Discount`, and `4Hop-RR` across both **clipped WC** (`[0.01, 0.50]`) and **standard unclipped WC** (`p(u,v) = 1/d_in(v)`) ([`results/unclipped_and_multibudget_rr.json`](results/unclipped_and_multibudget_rr.json)):

| Dataset | Mode (`k`) | `IMM (C++ -O3)` | `OPIM-C (SIGMOD'18)` | `Confidence-RR` | `Degree Discount` | `Adaptive V1 (ours)` | `V1 vs IMM (95% CI)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Clipped WC (`k=20`) | `271,212.4` (`18.18 s`) | `269,554.5` (`1.70 s`) | `270,316.2` (`2.59 s`, `6.3k` tot RR) | `269,159.2` (`1.36 s`) | **`271,292.2`** (`7.60 s`) | `+79.8` `[-286.4, +446.1]` (`2.39×` faster; `4K`: `270,892.6` in `2.38 s`) |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Unclipped WC (`1/d_in`, `k=20`) | **`105,751.0`** (`0.147 s`) | `102,670.1` (`0.057 s`) | `103,648.0` (`0.909 s`) | `104,083.6` (`1.32 s`) | `105,548.5` (`0.922 s`) | `-202.5` (`Official tangj90`: `102,184.3` in `0.063 s`) |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Clipped WC **Large Budget (`k=200`)** | **`283,350.0`** (`35.44 s`) | `275,152.1` (`7.47 s`) | `274,322.6` (`9.74 s`) | — | `275,203.4` (`13.45 s`) | `-8,146.6` (shortlist ceiling $1-q_C$, Prop. 1) |
| **`WikiTalk-tail1M`** (`220K N`, Chron.) | Clipped WC (`k=20`) | **`90,151.2`** (`0.027 s`) | `88,704.1` (`0.007 s`) | `88,734.4` (`0.079 s`) | `89,645.1` (`0.278 s`) | `90,006.2` (`0.084 s`) | `-145.0` |

> **660-Run Matched Suite (`results/adaptive_v1_v2_benchmark.json`):** Across 20 fresh `YouTube` seeds, **`Adaptive V1`** (`271,249.74` in `8.125 s`) beats `IMM` (`271,128.14` in `19.586 s`) by `2.41×`, while **`Adaptive V2`** (`271,233.46` in `8.762 s`) is faster on `20/20` runs (`2.32×` median speedup) and leads `MathOverflow` overall (`9,900.58` vs `IMM 9,882`, `CI [+8.49, +28.33]`).

<p align="center">
  <img src="paper/figures/pareto_latency_vs_spread.png" width="48%" alt="Pareto Latency vs Spread" />
  <img src="paper/figures/adaptive_hybrid_lite.png" width="48%" alt="Adaptive Hybrid Lite Comparison" />
</p>

---

### 3.2 Controlled `5 × 4` Learning-vs-Structure Attribution, Unrestricted CELF, Exact $2^{|E|}$ Opt, & `V2` Ablation

Crossing **5 Pure Single-Rankers** (`Degree`, `TwoHop`, `FourHop`, 5-init `RandomInit-GT`, `Trained-GLIE-GT`) $\times$ **4 Decoders** (`Sequential`, `AdaptiveBlock`, de-confounded `CandidateRR (NoSwap)`, and `CandidateRR (CommonSwap)` with `restrict_swap_to_shortlist=True` & zero shortlist exits, `fixed_rr=24000`) alongside **`Unrestricted CELF (1,000 MC)`** and **`MultiSource-RR (100/150/25/25)`** ([`results/learning_vs_structure_5x3.json`](results/learning_vs_structure_5x3.json)):

| Dataset & Regime | `CELF (250)` / **`Unrestricted (1k)`** | `FourHop` (Pure) | `RandomInit-GT` (5-Init) | **`Trained-GLIE-GT`** | `MultiSource-RR` / Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`CollegeMsg-W2`** (`k=15`, `AdaptiveBlock`) | `324.02` / **`324.62`** (`0.08 s` C++) | `323.18` (`0.04 s`) | `323.18±0.00` (`0.69 s`) | **`324.49`** (`0.69 s`) | Matches `Unrest-Py` (`324.49`, `14/15` overlap) **`10.2×`** faster (`7.04 s`); `CommonSwap` ties `324.13` |
| **`CA-GrQc Const-IC (p=0.10)`** (`k=20`, `AdaptiveBlock`) | `452.83` / **`466.65`** (`1.88 s`) | `458.41` (`0.15 s`) | `458.17±0.52` (`5.12 s`) | **`459.67`** (`4.83 s`) | `Trained` leads `Adp`; `Raw-300` `418.19`, **training-free `2Hop-MMR`** hits **`461.34`** (vs `GLIE-GT-MMR` `460.95`) |
| **`CA-GrQc WC`** (`k=20`, `CandRR CommonSwap` vs `Adp`) | `359.21` / **`361.95`** (`0.78 s`) | `354.42` (`347.86` Adp) | `354.42±0.00` (`347.86` Adp) | **`358.84`** (`352.65` Adp) | `Trained-GLIE-GT` (`99.2%` Adp) beats controls in `NoSwap` (`356.91` vs `351.67`) & `CommonSwap` |
| **`ego-Facebook WC`** (`k=20`, `CandRR CommonSwap`) | `1201.32` / **`1206.64`** (`2.65 s`) | **`1207.23`** (`0.21 s`) | `1207.20±0.07` (`0.38 s`) | `1204.67` (`1182.50` Adp) | Pure **`4Hop::CandRR (CommonSwap)`** exceeds `CELF-Unrest` & `MultiSource` (`1201.17`) |

> **Exact $2^{|E|}$ Enumeration & Exploratory `2×2×2` `V2` Ablations ([`results/exact_and_v2_ablations.json`](results/exact_and_v2_ablations.json)):** Over 7 diverse topologies (`k=2`, `0` MC error via true live-edge enumeration, including `CorePackTrap` `q_C = 0.7351` and `DenseCycleTrap`), `q_C in [0.7351, 1.0000]` (mean `0.9264`), `OPIM-C` covers `7/7`, and candidate-pool 3-bank `Confidence-RR` covers **`7/7` pool bounds vs.\ `5/7` global bounds** (`cap=50` uncertified `7/7`). In unified `k=20` `V2` ablations (`adaptive_structural_rr_v2_seeds`), verified swaps lift `MathOverflow` (`9,929.36` vs no-swap `9,904.49`) and `AskUbuntu` (`42,555.24`).

---

### 3.3 Matched Tesla T4 GPU vs. CPU & Process-Wide OS Peak RSS Memory

- **Same-VM Google Colab Tesla T4 GPU vs. 2-vCPU C++ ([`results/cuda_gpu_timings_v2.json`](results/cuda_gpu_timings_v2.json)):**
  - **`Email-Enron`** (`36.7K N`, `367.7K E`): GPU **`GLIE-GT-Lite (Adapt)`** trades `-4.49%` spread (`10,687.7`) for **`1.83 s`** throughput vs file-based `C++ IMM` (`11.76 s`, `11,169.0`), while 2-thread **`Adaptive V2`** leads spread (`11,190.2` in `4.10 s`; note historical `CELF` T4 runs shared `seed=42`, now separated to `seed=9100` in [`colab_gpu_benchmark.py`](src/colab_gpu_benchmark.py)).
  - **`soc-Epinions1`** (`75.9K N`, `508.8K E`): 2-thread **`Adaptive V2`** finishes in **`0.79 s`** (`8,689.3` spread) vs T4 GPU `Lite` (`4.10 s`, `3,562 MB` VRAM).
- **Process-Wide Subprocess OS Peak RSS (`ru_maxrss`, [`results/runs/20261218_151030Z_v26_final_submission/sweeps_and_rss.json`](results/runs/20261218_151030Z_v26_final_submission/sweeps_and_rss.json)):** Full `GLIE-GT` process RSS reaches `1.81–2.61 GB` on `Wiki-Vote` / `ego-Facebook`, vs `1.28–1.79 GB` (`Lite`), `468–639 MB` (`Lite-Hybrid`), and `85–213 MB` (`C++ IMM` / `CELF`).

---

### 3.4 Dynamic Streams, 7 Non-Neural Recency Baselines, & `Config F` Decay Gate

Evaluating `Config F` (`129,996` params) against **7 non-neural temporal recency heuristics**, **fixed consecutive calendar windows (`max = 30.0 d / 89.9 d / 365.0 d`, `5/5` eligible steps evaluated, `0` skipped)**, and **aligned 3-seed isolation (`39.2%–52.8%` negative $c_{\mathrm{temp}}$)** ([`results/temporal_rigor_config_f.json`](results/temporal_rigor_config_f.json)):

| Stream | Best Non-Neural Recency Heuristic | **`Config F` (`Learned Decay`)** | Key Structural Finding |
| :--- | :---: | :---: | :--- |
| **`email-Eu-core-temporal`** | `Sliding-StructRR`: `244.39` (`Recent-Deg`: `242.81`) | **`247.52`** | Beats all 7 recency baselines; $\rho(c_{\mathrm{temp}}, \lambda) = +0.374$ |
| **`CollegeMsg`** | **`Recent-Deg`**: **`237.25`** | `230.14` (3-seed: `233.50±0.22` vs `Fixed`/`HandExp` `232.68±0.61`, `Δ=+0.82`) | High-churn bursts favor raw recency (`95% CI [-1.01, +2.66]`) |
| **`sx-mathoverflow`** | **`Recent-Deg`**: **`1920.27`** | `1862.68` (`Config F` flips `B:-13.48 -> +8.14` vs prefix `NoMem`) | Extreme newcomer churn favors recency weighting |
| **Strict Rolling (`30.0 d` / `89.9 d` / `365.0 d`)** | `IMM`: `119.41` / `236.32` / `1,322.74` (`Deg 1,463.36`) | **`GLIE-GT (Adapt)`**: **`121.33`** / **`240.30`** / `1,434.60` | Persists across 5 full non-clamped calendar windows |

<p align="center">
  <img src="paper/figures/factorial_2x2_verdict.png" width="48%" alt="Corrected 2x2 Factorial Audit" />
  <img src="paper/figures/memory_af_and_unseen.png" width="48%" alt="Memory A-F & Pre-Registered Unseen" />
</p>

---

### 3.5 Exploratory Frozen Tests & Restored Holdout V2

Checkpoints (`sha256` locked) were evaluated in **exploratory frozen tests** ([`results/unseen_frozen_eval.json`](results/unseen_frozen_eval.json); `H2` `Adapt 732.24 > b=8 704.93`, `H3`, `H4` passed; `H1` failed on `Bitcoin OTC` `1.44×` and `WikiTalk` `1.57×`) plus **Holdout V2** (verbatim commit `79ff0bf` protocol [`preregistered_holdout_v2_protocol.json`](results/preregistered_holdout_v2_protocol.json) + separate [`preregistered_holdout_v2_amendments.json`](results/preregistered_holdout_v2_amendments.json)) on `p2p-Gnutella09` (`8.1K N`) and `soc-sign-bitcoinalpha` (`3.7K N`) ([`results/unseen_untouched_holdout_v2.json`](results/unseen_untouched_holdout_v2.json), `5`-rep median/IQR, `1,000` shared worlds, `H_hold_A: PASS`, `H_hold_B: PASS` [`0.901 s` vs `0.925 s`], `H_hold_C: FAIL`):

| Dataset (`Status`) | Setting | `Degree` | `CELF (FW / Unrest)` | `IMM (C++ -O3)` | `Adaptive V1` | `GLIE-GT (b=1)` | `GLIE-GT (Adapt)` | `Lite (Adapt)` | `GLIE-GT Hybrid` | `Mem-F` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p2p-Gnutella08`** (`Exploratory`) | Static WC (`k=20`) | `591.00` (`0.01s`) | `735.54` (`0.77s`) | `734.71` (`0.03s`) | — | `728.97` (`6.17s`) | `732.24` (`1.59s`) | `729.38` (`0.57s`) | **`735.54`** (`0.66s`) | — |
| **`soc-sign-bitcoinotc`** (`Exploratory`) | Signed Trust (`k=15`) | **`37.75`** (`0.01s`) | `36.62` (`0.21s`) | `37.66` (`0.02s`) | — | `37.58` (`2.78s`) | `37.58` (`1.92s`) | `36.73` (`0.66s`) | `37.30` (`0.22s`) | `37.43` (`2.09s`) |
| **`wiki-talk-temporal`** (`Exploratory`) | Chron. 250K (`k=15`) | `6287.89` (`0.07s`) | **`6439.35`** (`1.42s`) | `6417.02` (`0.05s`) | — | `6401.06` (`34.34s`) | `6404.35` (`21.94s`) | `6434.66` (`5.67s`) | `6429.09` (`2.06s`) | `6420.63` (`21.38s`) |
| **`p2p-Gnutella09`** (**`Untouched V2`**) | Static WC (`k=20`) | `772.51` (`0.01s`) | **`901.94`** (`0.925s` Unr) | `881.47` (`0.010s`) | `888.58` (`0.0083s`) | `891.59` (`7.96s` Seq) | `860.45` (`2.42s`) | — | `900.00` (`0.901s`) | — |
| **`soc-sign-bitcoinalpha`** (**`Untouched V2`**) | Signed Trust (`k=15`) | **`30.63`** (`0.004s`) | — | `28.36` (`0.006s`) | `28.36` (`0.0071s`) | — | `30.25` (`1.35s`) | — | — | — |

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
│   ├── main.tex / main.pdf             # 17-page complete IEEEtran monograph (Main + Refs + Appendices A–B)
│   ├── main_8page_submission.tex/.pdf  # Exact 8-page standalone anonymized conference submission PDF
│   ├── supplementary_appendix.tex/.pdf # 10-page standalone Supplementary Appendices A–B
│   ├── generated_tables.tex / tables/  # Single-source LaTeX tables generated from PAPER_RUN_ID
│   ├── figures/                        # High-DPI vector PDF & PNG plots rendered throughout paper & README
│   ├── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source & PDF submission archive
│   └── GLIE_GT_DoubleBlind_Submission.zip # PII-stripped double-blind submission archive (0 author/DTU strings)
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
│   └── test_temporal_correctness.py    # 29 causality, dormancy, Confidence-RR, exact 2^|E|, & manifest/PII tests (32/32 total)
├── checkpoints/                        # 32 SHA-256 locked checkpoints (GLIE, GLIE-GT, Lite, RR, Mem-F, 5-seed sets)
├── external_baselines/                 # ToupleGDD evaluation & fine-tuning wrappers (`eval_touplegdd.py`, etc.)
├── results/
│   ├── PAPER_RUN_ID.txt                # Pinned immutable run: 20261218_151030Z_v26_final_submission
│   ├── demo_summary.json               # Precomputed provenance payload powering Streamlit Studio
│   └── runs/<run_id>/                  # Complete stamped JSONs + manifest.json + environment + tables + figures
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

# 2. Verify all 32 unit, causality, dormancy, Confidence-RR, exact 2^|E|, chron-WikiTalk, OPIM-C, double-blind PII & LaTeX hygiene tests
python -m unittest discover -s tests -v

# Or run the one-command end-to-end artifact reproducer (`--quick` for CI/tests+smoke; `--full` runs all suites into one RUN_DIR, compiles PDFs + ZIPs, and publishes PAPER_RUN_ID at the end; `--benchmarks-only` omits PDF recompilation)
./reproduce.sh --quick

# Optional: pinned third-party external baselines (gitignored directories under external_baselines/)
# 1. Official SIGMOD 2018 OPIM-C:
#    git clone https://github.com/tangj90/OPIM external_baselines/OPIM1.1
#    (cd external_baselines/OPIM1.1 && c++ -std=c++14 -O3 OPIM.cpp -o OPIM1.1_bin -lm)
# 2. Official ToupleGDD (pinned commit 8ee2620c7c938ce7740698ef3247bcc43428e4fb):
#    git clone https://github.com/Dtrycode/ToupleGDD external_baselines/ToupleGDD
#    git -C external_baselines/ToupleGDD checkout 8ee2620c7c938ce7740698ef3247bcc43428e4fb
#    Place upstream `tripling.ckpt` & `s2vdqn.ckpt` inside `external_baselines/ToupleGDD/` before running `--parts deepwalk`.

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

# 6. Rebuild LaTeX tables, vector PDF/PNG figures, DOCX report, 13-slide PPTX, & demo JSON (packages current paper/*.pdf)
python -m src.build_all_artifacts

# 7. Compile all 3 PDFs via Tectonic (required BEFORE re-packaging ZIPs after table/text changes; 0 broken refs, 0 Overfull \hbox)
cd paper && tectonic -X compile main.tex && tectonic -X compile main_8page_submission.tex && tectonic -X compile supplementary_appendix.tex && cd ..
python -c "from src.build_all_artifacts import build_submission_zips; build_submission_zips()"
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

All **32 neural checkpoints** (`checkpoints/`) and **31 datasets / cached CSR files** (`data/`) alongside **33 canonical paper JSONs** are version-locked via SHA-256 in [`manifest.json`](results/runs/20261218_151030Z_v26_final_submission/manifest.json):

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
