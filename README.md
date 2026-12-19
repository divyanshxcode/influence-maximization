<div align="center">

# When Does Learning Help Influence Maximization?

### A Controlled Study of Graph Transformers (`GLIE-GT`, `Mem-F`, `Lite`), Analytical Propagation, and Adaptive Reverse Reachable Sampling (`4Hop-RR`, `Adaptive V1`, `Confidence-RR`)

[![Release](https://img.shields.io/badge/Release-v2.8--paper-2563eb?style=for-the-badge)](https://github.com/divyanshxcode/influence-maximization/releases/tag/v2.8-paper)
[![Run ID](https://img.shields.io/badge/PAPER__RUN__ID-20261218__151030Z__v26-0f766e?style=for-the-badge)](results/PAPER_RUN_ID.txt)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](src/models.py)
[![C++17](https://img.shields.io/badge/C%2B%2B17--O3-Pthreads-00599c?style=for-the-badge&logo=cplusplus&logoColor=white)](src/cpp_imm/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-32%20%2B%209%20Standalone-16a34a?style=for-the-badge)](tests/)
[![Paper](https://img.shields.io/badge/IEEEtran-8p%20Sub%20%2B%2017p%20%2B%2010p%20App-b91c1c?style=for-the-badge)](paper/main_8page_submission.pdf)

**Delhi Technological University (DTU) — B.Tech Major Project (`DTU/CSE/BTP/GP067`)**  
**Divyansh Singh** · **Garvit Gandhi** · **Kartikey Jindal**  
*Supervised by **Dr. Sanjay Kumar**, Department of Computer Science & Engineering, DTU*

[Conference PDF (8 pp)](paper/main_8page_submission.pdf) · [Full Monograph (17 pp)](paper/main.pdf) · [Supplementary Appendix (10 pp)](paper/supplementary_appendix.pdf) · [Double-Blind Source (.zip)](paper/GLIE_GT_DoubleBlind_Submission.zip) · [Overleaf Source (.zip)](paper/GLIE_GT_Conference_Paper.zip) · [Presentation (13 Slides)](BTP_Phase1_Presentation_GP067.pptx) · [Project Report (.docx)](BTP_Phase1_Report_GP067.docx) · [Streamlit App](app.py) · [Ripple Live Web UI](ripple_live/) · [Standalone V1/V2](standalone_adaptive_rr/)

</div>

---

> **Single-Source Immutable Reproducibility (`PAPER_RUN_ID`):** Every LaTeX table ([`paper/tables/*.tex`](paper/tables/)), macro ([`paper/generated_tables.tex`](paper/generated_tables.tex)), vector figure ([`paper/figures/`](paper/figures/)), Word report, PowerPoint deck, submission ZIP, and Streamlit provenance summary ([`results/demo_summary.json`](results/demo_summary.json)) is generated deterministically from the clean-commit archive [`results/runs/20261218_151030Z_v26_final_submission`](results/runs/20261218_151030Z_v26_final_submission) (`"dirty": false`) pinned in [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Table of Contents

1. [Executive Summary & Core Scientific Findings (`RQ1–RQ4`)](#1-executive-summary--core-scientific-findings-rq1rq4)
2. [System Architecture, Solvers, & Mathematical Framework](#2-system-architecture-solvers--mathematical-framework)
3. [Complete Verified Benchmark Results](#3-complete-verified-benchmark-results)
   - [3.1 Million-Node Scaling (`YouTube 1.13M`), Official `tangj90/OPIM` Pareto Sweep, & Unclipped WC](#31-million-node-scaling-youtube-113m-official-tangj90opim-pareto-sweep--unclipped-wc)
   - [3.2 Controlled `5 × 4` Attribution, Unrestricted CELF, & Candidate Diversity (`CA-GrQc MMR`)](#32-controlled-5--4-attribution-unrestricted-celf--candidate-diversity-ca-grqc-mmr)
   - [3.3 Exact $2^{|E|}$ Live-Edge Optimality & Pool-Scoped Three-Bank `Confidence-RR`](#33-exact-2e-live-edge-optimality--pool-scoped-three-bank-confidence-rr)
   - [3.4 Matched Tesla T4 GPU vs. CPU & Subprocess OS Peak RSS (`ru_maxrss`)](#34-matched-tesla-t4-gpu-vs-cpu--subprocess-os-peak-rss-ru_maxrss)
   - [3.5 Dynamic Streams, 7 Recency Baselines, `Config F`, & 5-Split `SNAP Higgs` Replay](#35-dynamic-streams-7-recency-baselines-config-f--5-split-snap-higgs-replay)
   - [3.6 Exploratory Frozen Tests & Restored Holdout V2](#36-exploratory-frozen-tests--restored-holdout-v2)
4. [Regime Decision Guide & Explicit Scientific Limitations](#4-regime-decision-guide--explicit-scientific-limitations)
5. [Datasets, Checkpoints, & External Provenance](#5-datasets-checkpoints--external-provenance)
6. [Repository Layout](#6-repository-layout)
7. [Quick Start, Testing, & End-to-End Reproduction](#7-quick-start-testing--end-to-end-reproduction)
8. [Interactive Visualizers (`Streamlit` Studio & `Ripple Live`)](#8-interactive-visualizers-streamlit-studio--ripple-live)
9. [Manuscript Compilation, Double-Blind Checklist, & Citation](#9-manuscript-compilation-double-blind-checklist--citation)

---

## 1. Executive Summary & Core Scientific Findings (`RQ1–RQ4`)

**Influence Maximization (IM)** asks for a seed set $S \subseteq V$ of size $|S| = k$ maximizing expected cascade spread $\sigma(S)$ under a diffusion model (NP-hard; exact evaluation of $\sigma(S)$ is \#P-hard). Recent neural IM methods promise fast generalization via graph representation learning, yet routinely bundle **learned weights** together with **structural propagation**, **finite-hop gating**, **adaptive batching**, **candidate shortlisting**, and **C++ Reverse Reachable (RR) solvers**—making it unclear when learning itself is responsible for observed gains.

This repository isolates every architectural, algorithmic, and systems component across **18+ real-world SNAP & SocioPatterns networks** (from `327` to **`1,134,890` nodes** and **`5.98M` edges**, plus a `354,930`-retweet `SNAP Higgs Twitter` stream), **`32` main automated tests + `9` standalone V1/V2 unit tests**, **C++17 (`-O3`) multithreaded RR/IMM/OPIM-C solvers**, and **Holm-Bonferroni / Student-$t$ paired confidence audits**:

| Research Question | Headline Verified Answer | Key Evidence |
| :--- | :--- | :--- |
| **`RQ1` Adaptive Block & Lite** | Overlap-aware adaptive batching ($b_t \le 8$) recovers fixed-block collapse ($99.0\%\text{--}100.0\%$ spread parity at $1.16\times\text{--}2.83\times$ CPU speedup), and distilled `GLIE-GT-Lite` cuts parameters $5.27\times$ (`129,929` $\to$ `24,665`) and Hybrid RSS from `2,610 MB` to `327–639 MB`. | [`tab_matched_static.tex`](paper/tables/tab_matched_static.tex), [`adaptive_hybrid_lite_distill.json`](results/adaptive_hybrid_lite_distill.json) |
| **`RQ2` Weight vs. Structure** | Under matched `R = 24,000` RR sets, $5$-init random Transformer weights collapse to analytical `4Hop` ($\pm 0.00$ std on WC), and dense-core rescue on `CA-GrQc Const-0.10` (`418.19 -> 460.95`, `+42.76` $[+41.48,+44.05]$) is matched by training-free `2Hop-MMR` (`461.34`). Learned weights still yield targeted lifts under iterative sequential conditioning (`CollegeMsg-W2` `324.49`, matching `14/15` seeds of Unrestricted CELF), `CA-GrQc WC` Cand-RR (`+4.42`), and `Const-0.10` sequential decoding (`459.67`). | [`tab_learning_vs_structure_5x3.tex`](paper/tables/tab_learning_vs_structure_5x3.tex), [`external_and_real_cascade.json`](results/external_and_real_cascade.json) |
| **`RQ3` Temporal Memory & Holdout** | Learned `Config F` decay beats all $7$ recency heuristics on `email-Eu-core` (`247.52` vs `244.39`), yet $3$-seed aligned CIs cross zero (`+0.82` $[-1.01, +2.66]$, `+0.19` $[-0.41, +0.80]$), `Recent-Deg` wins bursty `CollegeMsg`/`sx-mathoverflow` and $2/5$ `Higgs` cuts (`4/5` by cheap heuristics), and Holdout V2 yields `H_hold_A: PASS`, `H_hold_B: archived PASS / rerun tie FAIL`, `H_hold_C: FAIL`. | [`tab_temporal_recency_config_f.tex`](paper/tables/tab_temporal_recency_config_f.tex), [`unseen_untouched_holdout_v2.json`](results/unseen_untouched_holdout_v2.json) |
| **`RQ4` Million-Node RR & Certificates** | On clipped `YouTube (1.13M)`, training-free C++ `Adaptive V1` hits `271,292.2` in `7.60 s` (`2.39×` faster than `IMM`, `CI [-286.4, +446.1]`) and spans a `2.38 s` (`4K`) to `8.30 s` (`40K`) Pareto frontier vs upstream `tangj90/OPIM` (`269,355.4` in `5.71 s`). Conversely, unclipped $1/d_{\mathrm{in}}$ restores `OPIM-C`/`IMM` sub-second speed (`0.063 s` / `0.147 s`). Exact $2^{|E|}$ enumeration validates Proposition 1 ($q_C \in [0.7351, 1.0000]$) and pool-scoped 3-bank `Confidence-RR` (`7/7` pool bounds vs `5/7` global). | [`tab_opim_unclipped_wc.tex`](paper/tables/tab_opim_unclipped_wc.tex), [`tab_official_opim_higgs_dw.tex`](paper/tables/tab_official_opim_higgs_dw.tex), [`exact_and_v2_ablations.json`](results/exact_and_v2_ablations.json) |

<p align="center">
  <img src="paper/figures/system_pipeline_diagram.png" width="49%" alt="GLIE-GT & Adaptive Structural-RR System Pipeline" />
  <img src="paper/figures/large_network_rr_comparison.png" width="49%" alt="660-Run Large-Network 8T RR Comparison" />
</p>

---

## 2. System Architecture, Solvers, & Mathematical Framework

### Neural Surrogates & Analytical Components (`src/models.py`)

Each node $v \in V$ receives a **6-D scale-invariant feature vector** ensuring zero-shot transfer from $60\text{--}300$-node synthetic training graphs to million-edge SNAP networks:
$$\mathbf{x}_v = \Big[s_v,\;\; \frac{\log(1 + w_v^+)}{5},\;\; \frac{\log(1 + d_v^+)}{8},\;\; \frac{\log(1 + d_v^-)}{8},\;\; \frac{\log(1 + r_v^{(2)})}{6},\;\; c_v^{\mathrm{temp}}\Big]$$
Passing straight-through clamped seed indicators $u_v^{(0)} = s_v + (\operatorname{clip}(s_v, 0, 1) - s_v)_{\mathrm{sg}}$ through an **$L = 4$-hop finite analytical surrogate** in log-space yields exact zero support beyond shortest-path distance $4$:
$$u_v^{(\ell)} = 1 - \bigl(1 - u_v^{(\ell-1)}\bigr) \prod_{w \in \mathcal{N}_{\mathrm{in}}(v)} \bigl(1 - p(w, v)\, u_w^{(\ell-1)}\bigr), \qquad \hat{\sigma}(S) = |S| + \sum_{v \notin S} u_v^{(L)} \cdot r_v$$

### Model & Solver Inventory

| Family / Variant | Parameters | Execution Backend | Core Mechanism | Best Use Case |
| :--- | :---: | :--- | :--- | :--- |
| **`GLIE-GT`** ([`models.py`](src/models.py)) | `129,929` | GPU / PyTorch CPU | Cached CSR 4-hop analytical surrogate + 3-layer edge-conditioned Transformer ($d=64, H=4$) + Adaptive Block ($b_t \le 8$) | Iterative sequential conditioning (`CollegeMsg-W2`, `CA-GrQc Const-0.10` sequential) |
| **`GLIE-GT-Lite`** ([`models.py`](src/models.py)) | `24,665` | GPU / PyTorch CPU | Distilled lightweight Transformer ($d=32, 2\text{L}, 2\text{H}$); `5.27×` capacity reduction | Low-latency Tesla T4 GPU batch scoring (`1.83 s` on `Email-Enron`) |
| **`GLIE-GT Mem-F`** ([`models.py`](src/models.py)) | `129,996` | Temporal Stream | Dual-stream `A–F` memory with learned gate $\lambda_v = \sigma(\mathbf{W}_d[\mathbf{h}_{\mathrm{prev},v} \parallel \log d^+_{t,v} \parallel c_v^{\mathrm{temp}}])$ | Persistent moderated interaction graphs (`email-Eu-core`: `247.52`) |
| **`GLIE-GT Hybrid` / `Lite-Hybrid`** | `129K` / `24.6K` | CPU + Fixed-World CELF | Two-pass neural shortlist ($M=100$) + cached-CSR Fixed-World CELF refinement | Near-unrestricted CELF quality at `1.4×–3.8×` CPU speedup & `327–639 MB` RSS (`Lite`) |
| **`4Hop-RR`** ([`models.py`](src/models.py)) | `0` (Training-Free) | C++17 (`8T`) | Analytical 4-hop surrogate ($\mathbf{r}=\mathbf{1}$) shortlist + parallel C++ Candidate-RR (`CommonSwap`) | Beats Unrestricted CELF on `ego-Facebook WC` (`1,207.23` in `0.21 s`) with `0` training |
| **`Adaptive Structural-RR V1`** ([`refine.hpp`](src/cpp_imm/refine.hpp)) | `0` (Training-Free) | C++17 (`8T`) | Quota-balanced structural pool (`2Hop + Deg + Rev-PR`, feasible scaling for any $k \le N$) + zero-MC $O(R + H + k|C|)$ 2-round `1`-for-`1` RR swaps (`< 1 ms`) | Fastest high-spread solver on `1.13M` `YouTube` clipped WC (`2.38 s` @ `4K`, `7.60–8.30 s` @ `40K`) |
| **`Adaptive Structural-RR V2`** *(Exploratory)* | `0` (Training-Free) | C++17 (`8T`) | Adaptive pool $\{100, 300, 600\}$ + stability stop + `96`-trial paired MC swap filter | `MathOverflow` peak spread (`9,929.36`); selects `Fixed300` on `8/9` real settings |
| **`Confidence-RR` (3-Bank)** ([`rr_solver.cpp`](src/cpp_imm/rr_solver.cpp)) | `0` (Training-Free) | C++17 (`8T`) | Three disjoint RR stores: `bank1` selection + `bank2` Chernoff $\sigma_L/\sigma_U$ check + `bank3` independent swap test (`alpha=0.05/stage`), reporting combined total `rr_bank1+2+3` | Pool-scoped certified confidence bounds (`certificate_scope="candidate_pool"`) in `2.59 s` on `YouTube` |
| **Classical & External Baselines** | — | C++17 / C++14 / PyG | `IMM` (`C++`), Local & Official **`tangj90/OPIM` (`SIGMOD'18`)**, `CELF` (`FW` & `Unrest-1k`), `CELF++`, `DegreeDiscount`, `ToupleGDD`, `S2V-DQN` | Matched-hardware scientific controls across all regimes |

### Candidate-Restriction Identity & Pool-Scoped Bounds (Proposition 1)

For any shortlist $C \subseteq V$ with pool optimum $S_C^*$ and global optimum $S^*$, define restriction efficiency $q_C = \sigma(S_C^*)/\sigma(S^*) \in (0, 1]$:
$$\frac{\sigma(S)}{\sigma(S^*)} = q_C \cdot \frac{\sigma(S)}{\sigma(S_C^*)}$$
In `Confidence-RR`, Martingale Chernoff bounds certify $\sigma(S)/\sigma(S_C^*) \ge 1 - 1/e - \varepsilon$ within $C$ (`certified_within_pool`), **not** globally (`certified_globally=False` unless $q_C = 1$). On any store $\mathcal{R}_C$ with $R$ samples and $H = \sum_r |\mathcal{R}_r \cap C|$ incidences, [`refine.hpp`](src/cpp_imm/refine.hpp) evaluates swap gain $\Delta(i,j) = F_j - L_i + P_{ij}$ in $O(R + H + k|C|)$ time and $O(R + H + k + |C|)$ RAM.

<p align="center">
  <img src="paper/figures/architecture_comparison.png" width="49%" alt="GLIE vs GLIE-GT Edge-Conditioned Architecture" />
  <img src="paper/figures/pareto_latency_vs_spread.png" width="49%" alt="Pareto Latency vs Spread" />
</p>

---

## 3. Complete Verified Benchmark Results

### 3.1 Million-Node Scaling (`YouTube 1.13M`), Official `tangj90/OPIM` Pareto Sweep, & Unclipped WC

Matched `8`-thread Apple M4 CPU benchmarks from [`results/unclipped_and_multibudget_rr.json`](results/unclipped_and_multibudget_rr.json) (`WC [0.01, 0.50]` vs standard unclipped `1/d_in`) and [`results/external_and_real_cascade.json`](results/external_and_real_cascade.json) (unmodified official `tangj90/OPIM` C++ binary on weighted graph exports):

| Benchmark | Regime (`k`) | `IMM (C++ -O3)` | `OPIM-C` (Local / Official `tangj90`) | `Confidence-RR` (3-Bank) | `Degree Discount` | `Adaptive V1 (ours)` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Clipped WC (`k=20`, PR-2) | `271,212.4` (`18.18 s`) | `269,554.5` (`1.70 s` Local) | `270,316.2` (`2.59 s`, `6.3k` tot RR) | `269,159.2` (`1.36 s`) | **`271,292.2`** (`7.60 s`) | `2.39×` faster than `IMM` (`CI [-286.4, +446.1]`) |
| **`YouTube`** (`1.13M N`, Pareto Sweep) | Clipped WC (`k=20`, Off-OPIM) | — | **`269,355.4`** (`5.71 s` Official `1T,.15`) / `269,544.6` (`1.74 s` Local `8T`) | — | — | `270,892.6` (`2.38 s`, `4K` `8T`) / **`271,153.6`** (`8.30 s`, `40K` `8T`; `29.79 s` `1T`) | `4K` retains `99.90%` of `40K` spread at `3.49×` speedup (`+1,798.2` over Official `OPIM-C`) |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Unclipped WC (`1/d_in`, `k=20`) | **`105,751.0`** (`0.147 s`) | `102,670.1` (`0.057 s` Loc) / `102,184.3` (`0.063 s` Off `1T`) | `103,648.0` (`0.909 s`) | `104,083.6` (`1.32 s`) | `105,548.5` (`0.922 s`) | Classical `IMM`/`OPIM-C` lead sub-second unclipped |
| **`YouTube`** (`1.13M N`, `5.98M E`) | Clipped WC (`k=200`, Large) | **`283,350.0`** (`35.44 s`) | `275,152.1` (`7.47 s`) | `274,322.6` (`9.74 s`) | — | `275,203.4` (`13.45 s`) | `-8,146.6` ceiling (`1 - q_C` saturation at `C=300`) |
| **`WikiTalk-tail1M`** (`220K N`, Chron.) | Clipped WC (`k=20`) | **`90,151.2`** (`0.027 s`) | `88,704.1` (`0.007 s`) | `88,734.4` (`0.079 s`) | `89,645.1` (`0.278 s`) | `90,006.2` (`0.084 s`) | Global chronological tail; `IMM` leads |

<details>
<summary><b>660-Run Matched V1 vs. V2 Suite & AskUbuntu Pool-Recall Diagnostic</b></summary>

- **660-Run Matched Suite ([`results/adaptive_v1_v2_benchmark.json`](results/adaptive_v1_v2_benchmark.json)):** Across `20` fresh `YouTube` seeds, **`Adaptive V1`** (`271,249.74` in `8.125 s`) beats `IMM` (`271,128.14` in `19.586 s`) by `2.41×`, while exploratory **`Adaptive V2`** (`271,233.46` in `8.762 s`) wins latency on `20/20` runs (`2.32×` median speedup) and leads `MathOverflow` overall (`9,900.58` vs `IMM 9,882`, `95% CI [+8.49, +28.33]`).
- **Why Pool-300 Trails IMM on `AskUbuntu` & `Email-EuAll` ([`results/askubuntu_recall_diagnostic.json`](results/askubuntu_recall_diagnostic.json)):** Diagnostic pool-recall checks show `20/20` (`100%`) of `IMM`'s seeds are already inside the `300`-node structural shortlist; early stopping at smaller $\log\binom{300}{20}$ stops below `40K` RR sets, whereas `2,000`-pool / `80K`-cap lifts `Email-EuAll` `+15.6` nodes over `IMM` and halves the `AskUbuntu` gap (`-125.2 -> -47.5`).

</details>

---

### 3.2 Controlled `5 × 4` Attribution, Unrestricted CELF, & Candidate Diversity (`CA-GrQc MMR`)

Crossing **5 Pure Single-Rankers** (`Degree`, `TwoHop`, `FourHop`, 5-init `RandomInit-GT`, `Trained-GLIE-GT`) $\times$ **4 Decoders** (`Sequential`, `AdaptiveBlock`, `CandidateRR NoSwap`, and `CandidateRR CommonSwap` with `restrict_swap_to_shortlist=True` & zero out-of-pool swaps at exact `fixed_rr=24000`) alongside **`Unrestricted CELF (1,000 MC)`** ([`results/learning_vs_structure_5x3.json`](results/learning_vs_structure_5x3.json)):

| Dataset & Regime | `CELF (250)` / **`Unrestricted (1k)`** | `FourHop` (Pure) | `RandomInit-GT` (5-Init) | **`Trained-GLIE-GT`** | Controlled Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`CollegeMsg-W2`** (`k=15`, `AdaptiveBlock`) | `324.02` / **`324.62`** (`0.08 s` C++) | `323.18` (`0.04 s`) | `323.18 ± 0.00` (`0.69 s`) | **`324.49`** (`0.69 s`) | `Trained` recovers `14/15` seeds of `Unrest CELF` (`10.2×` faster than Python `7.04 s`); `CommonSwap` ties `324.13` |
| **`CA-GrQc Const-IC (p=0.10)`** (`k=20`, `AdaptiveBlock`) | `452.83` / **`466.65`** (`1.88 s`) | `458.41` (`0.15 s`) | `458.17 ± 0.52` (`5.12 s`) | **`459.67`** (`4.83 s`) | `Trained` leads `AdaptiveBlock`; `Cand-RR (Raw-300)` drops to `418.19` due to dense-core crowding (see below) |
| **`CA-GrQc WC`** (`k=20`, `CandRR CommonSwap`) | `359.21` / **`361.95`** (`0.78 s`) | `354.42` (`347.86` Adp) | `354.42 ± 0.00` (`347.86` Adp) | **`358.84`** (`352.65` Adp) | `Trained-GLIE-GT` beats controls under both `NoSwap` (`356.91` vs `351.67`) and `CommonSwap` (`+4.42`) |
| **`ego-Facebook WC`** (`k=20`, `CandRR CommonSwap`) | `1201.32` / **`1206.64`** (`2.65 s`) | **`1207.23`** (`0.21 s`) | `1207.20 ± 0.07` (`0.38 s`) | `1204.67` (`1182.50` Adp) | Zero-parameter **`4Hop::Cand-RR (CommonSwap)`** exceeds `CELF-Unrest` & `MultiSource-RR` (`1201.17`) |

#### Candidate Diversity Dissection on `CA-GrQc Const-0.10` (`2,000` Shared Worlds, `NoSwap`)

Why did one-shot `Trained-GLIE-GT (Raw-300)` drop to `418.19`? Its empty-mask gradients pack all `300` shortlist nodes inside a tightly interconnected co-authorship core (`7,796` induced shortlist edges, `1`-hop union `508`, CELF recall `8/20`). Expanding & diversifying the candidate pool via MMR ([`results/external_and_real_cascade.json`](results/external_and_real_cascade.json)) clarifies why:

| Ranker / Candidate Pool (`k=20`) | `CELF-Unrest` Recall | Induced Pool Edges | `1`-Hop Union | Spread (`2,000` MC) | Paired / Attribution Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Trained-GLIE-GT (Raw-300)` | `8/20` | `7,796` | `508` | `418.19` | Core-packed baseline (`s = 0` gradients) |
| `Trained-GLIE-GT (Rand300-from-1200)` | `3/20` | `1,353` | `667` | `445.20` | Pool expansion alone without MMR selection |
| `Degree (MMR-Diverse-300)` | `17/20` | `1,636` | `664` | `459.22` | Training-free MMR baseline |
| `Trained-GLIE-GT (MMR-Diverse-300)` | `16/20` | `3,530` | `665` | `460.95` | `+42.76` (`+10.23%`, `95% CI [+41.48, +44.05]`) over `Raw-300` |
| `FourHop (MMR-Diverse-300)` | `19/20` | `3,727` | `677` | `461.07` | Training-free MMR baseline |
| **`TwoHop (MMR-Diverse-300)`** | **`19/20`** | `2,996` | **`680`** | **`461.34`** | Difference vs `GLIE-GT-MMR`: `-0.39` `[-1.04, +0.26]` |
| `Unrestricted CELF (Reference)` | `20/20` | — | — | `466.16` | Full-graph greedy reference |

**Takeaway:** Under the evaluated conditions, candidate diversification itself—rather than learned Transformer representations alone—drives one-shot shortlist recovery on dense uniform-probability graphs. *(Also evaluated across `ToupleGDD Tripling` in a $3$-seed DeepWalk sensitivity check: `+34–113 s` Walk runtime changes `ep=0` by only $\Delta \in [-0.21, +4.04]$ across all 4 graphs.)*

<p align="center">
  <img src="paper/figures/adaptive_hybrid_lite.png" width="49%" alt="Adaptive Block Recovery & Lite Compression" />
  <img src="paper/figures/static_spread_comparison.png" width="49%" alt="Matched 10K Static Spread Comparison" />
</p>

---

### 3.3 Exact $2^{|E|}$ Live-Edge Optimality & Pool-Scoped Three-Bank `Confidence-RR`

Using exhaustive enumeration over all $2^{|E|}$ live-edge worlds ($0$ MC variance, [`results/exact_and_v2_ablations.json`](results/exact_and_v2_ablations.json)) across `7` canonical & adversarial topologies (`k = 2`), including dense-core traps where optimal seeds lie *outside* structural shortlists ($q_C < 1$):

| Topology (`|V|, |E|`, Worlds) | Exact Global Opt | Pool Opt ($S_C^*$) | Restriction Factor $q_C$ | `Adaptive-V1` | `OPIM-C` | `Confidence-RR` (`[sigma_L, sigma_U]`) | Global Cert Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Star+Bridge`** (`8, 7`, `128`) | `4.2500` | `4.2500` | `1.0000` | `4.2500` | `4.2500` | `4.2500` `[3.6503, 4.7822]` | True inside `[L, U]` (`pool: 7/7`) |
| **`Disconnected-2Comp`** (`8, 7`, `128`) | `3.8450` | `3.8450` | `1.0000` | `3.8450` | `3.8450` | `3.8450` `[3.3938, 4.1228]` | True |
| **`CorePackTrap (qC<1)`** (`10, 14`, `16,384`) | `4.7129` | `3.4643` | **`0.7351`** | `3.4643` | `4.7129` | `3.4643` `[3.0568, 4.5514]` | **Outside `sigma_U` (`5/7` global)** |
| **`DenseCycleTrap (qC<1)`** (`10, 14`, `16,384`) | `5.0342` | `3.7726` | **`0.7494`** | `3.7726` | `4.9842` | `3.7726` `[3.2619, 4.7216]` | **Outside `sigma_U` (`5/7` global)** |
| **`BridgeBottleneck`** (`8, 8`, `256`) | `4.1969` | `4.1969` | `1.0000` | `4.1969` | `4.1969` | `4.1969` `[3.6201, 4.8103]` | True |
| **`AsymFunnelDAG`** (`9, 9`, `512`) | `4.0876` | `4.0876` | `1.0000` | `4.0876` | `4.0876` | `4.0876` `[3.4852, 4.8419]` | True |
| **`CoreTwinSpokes`** (`8, 8`, `256`) | `4.1180` | `4.1180` | `1.0000` | `4.1180` | `4.1180` | `4.1180` `[3.7511, 5.4951]` | True |

`Confidence-RR` covers **`7/7` candidate-pool optima** and explicitly reports `certificate_scope="candidate_pool"` (`certified_globally=False`), while flagging `7/7` cases as uncertified under `cap_per_bank=50`.

---

### 3.4 Matched Tesla T4 GPU vs. CPU & Subprocess OS Peak RSS (`ru_maxrss`)

- **Same-VM Google Colab Tesla T4 GPU vs. 2-vCPU C++ ([`results/cuda_gpu_timings_v2.json`](results/cuda_gpu_timings_v2.json)):**
  - **`Email-Enron`** (`36.7K N`, `367.7K E`): T4 GPU **`GLIE-GT-Lite (Adapt)`** trades `-4.49%` spread (`10,687.7`) for **`1.83 s`** throughput vs file-based `C++ IMM` (`11.76 s`, `11,169.0`), while same-VM 2-thread **`Adaptive V2`** leads spread (`11,190.2` in `4.10 s`; historical `CELF` T4 seed collision resolved to `seed=9100` in [`colab_gpu_benchmark.py`](src/colab_gpu_benchmark.py)).
  - **`soc-Epinions1`** (`75.9K N`, `508.8K E`): 2-thread **`Adaptive V2`** solves the entire graph on CPU in **`0.79 s`** (`8,689.3` spread) vs T4 GPU `Lite` (`4.10 s`, `3,562 MB` VRAM).
- **Process-Wide Isolated OS Peak RSS (`ru_maxrss`, [`sweeps_and_rss.json`](results/runs/20261218_151030Z_v26_final_submission/sweeps_and_rss.json)):** Full `GLIE-GT` process RSS reaches `1.81–2.61 GB` on `Wiki-Vote` / `ego-Facebook`, vs `1.28–1.79 GB` (`Lite`), **`468–639 MB` (`Lite-Hybrid`)**, and `85–213 MB` (`C++ IMM` / `CELF`).

---

### 3.5 Dynamic Streams, 7 Recency Baselines, `Config F`, & 5-Split `SNAP Higgs` Replay

Evaluating **`Config F`** (`129,996` params) against **7 non-neural temporal recency heuristics**, **strict chronological calendar windows (`30.0 d / 89.9 d / 365.0 d`, all `5/5` eligible steps evaluated, `0` skipped)**, and **aligned 3-seed isolation (`39.2%–52.8%` negative $c_{\mathrm{temp}}$ vertices)** ([`results/temporal_rigor_config_f.json`](results/temporal_rigor_config_f.json)):

| Stream / Benchmark | Best Non-Neural Heuristic | **`Config F` / `GLIE-GT`** | Key Dynamic Finding |
| :--- | :---: | :---: | :--- |
| **`email-Eu-core-temporal`** | `Sliding-StructRR`: `244.39` (`Recent-Deg`: `242.81`) | **`247.52`** | Beats all 7 recency baselines; gate correlation $\rho(c_{\mathrm{temp}}, \lambda) = +0.374$; 3-seed isolated diff vs un-gated `+0.19` `[-0.41, +0.80]` |
| **`CollegeMsg`** | **`Recent-Deg`**: **`237.25`** | `230.14` (`3`-seed: `233.50 ± 0.22` vs `232.68 ± 0.61`) | High-churn bursts favor raw recency; isolated 3-seed diff `+0.82` `[-1.01, +2.66]` crosses zero |
| **`sx-mathoverflow`** | **`Recent-Deg`**: **`1,920.27`** | `1,862.68` | Heavy newcomer churn favors raw recent activity |
| **Strict Rolling Calendar** (`30.0 d / 89.9 d / 365.0 d`) | `IMM`: `119.41 / 236.32 / 1,322.74` (`Deg 1,463.36`) | **`121.33 / 240.30 / 1,434.60`** | Learned model leads shorter persistent windows (`5/5` active, `0` skipped) |
| **`SNAP Higgs Twitter`** (`354,930` RT events, 5 cuts) | `50%` **`Recent-Event-Deg`** (`20,243`, `0.002s`) · `60%` **`DegreeDiscount`** (`14,376`, `0.075s`) · `70%` **`Recent-Event-Deg`** (`8,221`) · `80%` **`Degree`** (`4,998`) | `40%` **`GLIE-GT-Lite`** (`25,826`, `9.41 s` vs `V1 24,918`) | Cheap recency/degree heuristics win **4 of 5** overlapping cuts (`1 - 0.85^c` temporal reachability replay) |

<p align="center">
  <img src="paper/figures/factorial_2x2_verdict.png" width="49%" alt="Corrected 2x2 Factorial Verdict" />
  <img src="paper/figures/memory_af_and_unseen.png" width="49%" alt="Memory A-F & Pre-Registered Evaluation" />
</p>

---

### 3.6 Exploratory Frozen Tests & Restored Holdout V2

SHA-256-locked checkpoints were tested on **exploratory frozen graphs** ([`results/unseen_frozen_eval.json`](results/unseen_frozen_eval.json)) and **restored Holdout V2** (verbatim commit `79ff0bf` protocol [`preregistered_holdout_v2_protocol.json`](results/preregistered_holdout_v2_protocol.json) + separate [`preregistered_holdout_v2_amendments.json`](results/preregistered_holdout_v2_amendments.json); `5`-rep median/IQR on static `p2p-Gnutella09` vs `1` timing pass per chronological step on `soc-sign-bitcoinalpha`, [`results/unseen_untouched_holdout_v2.json`](results/unseen_untouched_holdout_v2.json)):

| Dataset (`Status`) | Setting | `Degree` | `CELF (FW / Unrest)` | `IMM (C++ -O3)` | `Adaptive V1` | `GLIE-GT (b=1)` | `GLIE-GT (Adapt)` | `Lite (Adapt)` | `GLIE-GT Hybrid` | `Mem-F` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p2p-Gnutella08`** (`Exploratory`) | Static WC (`k=20`) | `591.00` (`0.01s`) | `735.54` (`0.77s`) | `734.71` (`0.03s`) | — | `728.97` (`6.17s`) | `732.24` (`1.59s`) | `729.38` (`0.57s`) | **`735.54`** (`0.66s`) | — |
| **`soc-sign-bitcoinotc`** (`Exploratory`) | Signed Trust (`k=15`) | **`37.75`** (`0.01s`) | `36.62` (`0.21s`) | `37.66` (`0.02s`) | — | `37.58` (`2.78s`) | `37.58` (`1.92s`) | `36.73` (`0.66s`) | `37.30` (`0.22s`) | `37.43` (`2.09s`) |
| **`wiki-talk-temporal`** (`Exploratory`) | Chron. 250K (`k=15`) | `6,287.89` (`0.07s`) | **`6,439.35`** (`1.42s`) | `6,417.02` (`0.05s`) | — | `6,401.06` (`34.34s`) | `6,404.35` (`21.94s`) | `6,434.66` (`5.67s`) | `6,429.09` (`2.06s`) | `6,420.63` (`21.38s`) |
| **`p2p-Gnutella09`** (**`Holdout V2`**) | Static WC (`k=20`, 5-rep) | `772.51` (`0.01s`) | **`901.94`** (`0.925s` Unr) | `881.47` (`0.010s`) | `888.58` (`0.0083s`) | `891.59` (`7.96s` Seq) | `860.45` (`2.42s`) | — | `900.00` (`0.901s`) | — |
| **`soc-sign-bitcoinalpha`** (**`Holdout V2`**) | Signed Trust (`k=15`, 1-pass/step) | **`30.63`** (`0.004s`) | — | `28.36` (`0.006s`) | `28.36` (`0.0071s`) | — | `30.25` (`1.35s`) | — | — | — |

- **Hypothesis Ledger:** Exploratory `H2–H4` pass while `H1` fails (`1.44×`/`1.57×` `< 2×` on `Bitcoin OTC`/`WikiTalk`). On Holdout V2: **`H_hold_A: PASS`** (`Adaptive V1 888.58 > IMM 881.47`), **`H_hold_B: Archived PASS / Independent Rerun FAIL`** (`0.901 s` vs `0.925 s` archived, vs `0.891 s` vs `0.887 s` independent rerun failing the strict speed criterion), and **`H_hold_C: FAIL`** (`Degree 30.63 > GLIE-GT 30.25`).

---

## 4. Regime Decision Guide & Explicit Scientific Limitations

| Network & Diffusion Regime | Recommended Solver | Why |
| :--- | :--- | :--- |
| **Unclipped WC ($1/d_{\mathrm{in}}$) or Very Large Budget ($k \ge 100$)** | **Official `OPIM-C` / `C++ IMM`** | Full-graph RR stops sub-second unclipped (`0.063–0.147 s`) with global guarantees and no $1 - q_C$ shortlist ceiling |
| **Large Clipped WC ($[0.01, 0.50]$, $k \le 50$, High Throughput)** | **Training-Free `Adaptive V1 (8T)` (`4K` / `40K`)** | Smooth `2.38 s` (`4K`) to `8.30 s` (`40K`) Pareto frontier; `270.9K–271.3K` spread on `YouTube 1.13M` |
| **Restricted Candidate Pool Requiring Statistical Certificate** | **Three-Bank `Confidence-RR`** | Disjoint `bank1/bank2/bank3` Chernoff + paired swap validation (`certificate_scope="candidate_pool"`) |
| **Static Mid-Scale Graphs (`≤ 100K` edges, Max Spread)** | **`Unrestricted CELF` / `4Hop-RR`** | Exact/near-exact greedy or pure `4Hop::CommonSwap` (`1,207.23` on `ego-Facebook`) without training cost |
| **Dense Uniform `Constant-IC` (`p = 0.10`)** | **Training-Free `2Hop-MMR + RR` or Sequential `GLIE-GT`** | `MMR` breaks dense-core crowding (`461.34` training-free); `Sequential GLIE-GT` achieves `459.67` |
| **Moderated Persistent Dynamic vs. Bursty Churn Streams** | **`Config F` (Moderated) / `Recent-Deg` (Bursty)** | `Config F` leads moderated `email-Eu-core` (`247.52`); `Recent-Deg` wins high-churn `CollegeMsg`, `sx-mathoverflow`, & `Higgs 50%/70%` |
| **Low-Memory / Batch GPU Deployment** | **`GLIE-GT-Lite` / `Lite-Hybrid`** | `327–639 MB` Peak RSS (`Lite-Hybrid`) and `1.83 s` T4 GPU latency (`Email-Enron`) |

### Key Scientific Boundaries (Reported Candidly in Paper §VI)
1. **Offline Training Break-Even:** Neural training (`124–223 s`) has no CPU break-even on static Weighted Cascade against `4Hop-RR`, `Adaptive V1`, or `IMM`.
2. **Candidate Diversification vs. Learned Representations:** Without iterative sequential conditioning, `GLIE-GT-RR` ties `4Hop-RR` on `50/50` unswapped WC runs, and `TwoHop-MMR` matches `GLIE-GT-MMR` (`461.34` vs `460.95`) on `CA-GrQc Const-0.10`.
3. **`Config F` Training Proxy & CIs:** Training `recent_act` uses the positive net-degree-change proxy $\max(0, d^+_t - d^+_{t-1})$, leaving `30.0%` (`421/1,403`) of synthetic node-step observations with newly added outgoing edges at `0` net change; aligned 3-seed isolated CIs cross zero (`+0.82` $[-1.01, +2.66]$, `+0.19` $[-0.41, +0.80]$).
4. **`ToupleGDD DeepWalk` RNG:** Upstream `random_walk` initializes an unseeded `random.Random()` instance; DeepWalk results represent a 3-seed embedding sensitivity check rather than end-to-end retraining.
5. **Exploratory & Holdout Failures:** Retained transparently (`H1` speed failure, `H_hold_C` `Bitcoin Alpha`, `H_hold_B` independent rerun tie failure). No dataset expansion or cherry-picking was applied after locking Holdout V2.

---

## 5. Datasets, Checkpoints, & External Provenance

- **31 Datasets / Cached CSR Files (`data/`, gitignored auto-fetch via [`src/data_loader.py`](src/data_loader.py)):**
  - *Static Mid-Scale:* `ego-Facebook`, `Wiki-Vote`, `CA-HepTh`, `CA-GrQc`
  - *Massive Million-Scale:* `sx-mathoverflow`, `sx-askubuntu`, `email-EuAll`, `WikiTalk-tail1M`, `com-youtube` (`1.13M N`, `5.98M E`)
  - *Colab GPU Dense Mid:* `Email-Enron` (`36.7K N`), `soc-Epinions1` (`75.9K N`)
  - *Dynamic Streams & Replay:* `CollegeMsg`, `email-Eu-core-temporal` (`+ department-labels`), `sx-mathoverflow`, `HighSchool2013`, `higgs-activity_time` (`354,930` RT events)
  - *Frozen & Holdout V2:* `p2p-Gnutella08`, `soc-sign-bitcoinotc`, `wiki-talk-temporal`, `p2p-Gnutella09`, `soc-sign-bitcoinalpha`
- **32 SHA-256 Locked Neural Checkpoints ([`checkpoints/`](checkpoints/)):**
  - *Core Architectures:* `glie.pt` (`33,537`), `glie_orig.pt` (`27,073`), `glie_gt.pt` (`129,929`), `glie_gt_k50.pt`, `glie_gt_lite.pt` (`24,665`), `glie_gt_lite_distilled.pt`, `glie_gt_lite_rr.pt`, `gnn_rank.pt` (`33,473`)
  - *Ablation & Objective Variants:* `glie_gt_h{2,4,6}.pt`, `glie_gt_tomorrow.pt`, `glie_gt_tomorrow_marginal.pt`, `glie_gt_mem_f.pt` (`129,996`)
  - *Multi-Seed Suites:* `glie_gt_s{42,123,999}.pt`, `glie_gt_lite_s{42,123,456,789,999}.pt`, `glie_gt_lite_rr_s{42,123,456,789,999}.pt`, `glie_gt_mem_f_s{42,123,456,789,999}.pt`
- **Manifest & Upstream Provenance ([`manifest.json`](results/runs/20261218_151030Z_v26_final_submission/manifest.json)):**
  - Tracks combined `OPIM.cpp + alg.cpp` hash, `OPIM1.1_bin` hash, `ToupleGDD` commit `8ee2620c7c938ce7740698ef3247bcc43428e4fb` & `tripling.ckpt` hash, `preregistered_holdout_v2_protocol.json` commit `79ff0bf73da4b544b01e60925fde0a9dea23bbfe` hash, per-block `external_and_real_cascade.json` provenance (`block_provenance`), and separate experiment `environment.json` vs rendering `render_environment.json`.

---

## 6. Repository Layout

```text
influence-maximization/
├── README.md                                 # Complete benchmark guide, architecture, & reproduction docs
├── HANDOVER.md                               # Detailed engineering changelog & viva/paper handover manual
├── requirements.txt                          # Python dependencies (PyTorch, PyG, SciPy, NumPy, Streamlit, python-docx/pptx)
├── reproduce.sh                              # Unified pipeline runner (--quick | --full | --benchmarks-only)
├── app.py                                    # Interactive Streamlit Diffusion Studio
├── colab_cuda_runner.ipynb                   # Google Colab Tesla T4 GPU benchmark notebook
├── BTP_Phase1_Report_GP067.docx              # Auto-generated Word thesis report (takes explicit run_dir)
├── BTP_Phase1_Presentation_GP067.pptx        # Auto-generated 13-slide defense deck (takes explicit run_dir)
├── paper/
│   ├── main.tex / main.pdf                   # 17-page IEEEtran complete monograph (Main + Refs + Appendices A–B)
│   ├── main_8page_submission.tex/.pdf        # Exact 8-page anonymized conference submission PDF
│   ├── supplementary_appendix.tex/.pdf       # 10-page standalone Supplementary Appendices A–B
│   ├── generated_tables.tex / tables/        # Single-source LaTeX macros & 27 generated tables
│   ├── figures/                              # 21 high-DPI vector PDF & PNG plots
│   ├── GLIE_GT_Conference_Paper.zip          # Full Overleaf project archive (with PDFs)
│   └── GLIE_GT_DoubleBlind_Submission.zip    # PII-stripped, independently compilable double-blind archive
├── src/
│   ├── cpp_imm/                              # C++17 (-O3) native solvers: imm_solver.cpp, rr_solver.cpp, refine.hpp
│   ├── rr_native.py                          # ctypes interface (IMM, OPIM-C, 3-bank Confidence-RR, V1/V2, paired MC)
│   ├── models.py                             # GLIE-GT, Lite, Mem-F, Structural-RR+4Hop, Adaptive V1/V2, CSR helpers
│   ├── baselines.py                          # CELF (FW & legacy), CELF++, Weighted Degree Discount, PageRank, IMM/OPIM-C
│   ├── ic_simulator.py / live_edges.py       # Paired IC, LT, & tie-safe TimeRespectingICGraph evaluators
│   ├── data_loader.py                        # 18+ SNAP/SocioPatterns loaders & 7-family synthetic generator
│   ├── train.py / ablations.py               # Inductive, Tomorrow-Marginal, Lite distillation & component ablations
│   ├── run_manifest.py                       # Immutable SHA-256 manifest builder & atomic strict publisher
│   ├── build_all_artifacts.py                # Deterministic generator for tables, figures, docs, zips & demo JSON
│   ├── build_report.py / build_ppt.py        # Explicit run_dir-aware DOCX & PPTX builders
│   ├── master_revision_suite.py              # Master orchestrator (--run-dir, --skip-manifest, sidecar provenance)
│   ├── large_network_rr_benchmark.py         # 5 massive graphs + 10-seed CIs (--run-dir)
│   ├── peer_review_experiments.py            # PR0–PR5: 5x4 attribution, OPIM-C/Unclipped, Config F, Exact 2^|E|, Holdout V2
│   ├── top_venue_additions.py                # Official OPIM Pareto, 5-split Higgs replay, 3-seed DeepWalk, MMR
│   ├── prospective_dynamic.py / factorial_verdict.py / convincing_benchmarks.py / colab_gpu_benchmark.py
│   ├── residual_and_regime_check.py / askubuntu_recall_diagnostic.py / quick_reproduce.py
├── tests/
│   ├── test_diffusion.py                     # Diffusion, LT, & Fixed-World greedy invariants (3 tests)
│   └── test_temporal_correctness.py          # Causality, 3-bank Confidence-RR, manifest CLI, & double-blind TeX checks (29 tests)
├── checkpoints/                              # 32 SHA-256 locked model checkpoints
├── external_baselines/                       # ToupleGDD wrappers (cloned OPIM1.1 & ToupleGDD dirs are gitignored)
├── results/
│   ├── PAPER_RUN_ID.txt                      # Pinned clean-commit run: 20261218_151030Z_v26_final_submission
│   ├── demo_summary.json                     # Precomputed provenance summary for Streamlit
│   └── runs/<run_id>/                        # Immutable JSON artifacts, manifest.json, environment + render_environment, tables, figures
├── standalone_adaptive_rr/                   # Standalone V1 (4 tests) & V2 (5 tests) packages + 660-run CSVs
└── ripple_live/                              # Interactive HTML5/JS + Python Live Cascade Visualizer
```

---

## 7. Quick Start, Testing, & End-to-End Reproduction

```bash
# 1. Clone & install dependencies
git clone https://github.com/divyanshxcode/influence-maximization.git
cd influence-maximization
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run all 41 automated tests (32 main + 4 standalone V1 + 5 standalone V2)
python -m unittest discover -s tests -v
(cd standalone_adaptive_rr && python -m unittest discover -v)
(cd standalone_adaptive_rr/v2 && python -m unittest discover -v)

# 3. Quick smoke reproduction (<1 min: compiles C++, runs 32 main tests, quick_reproduce, & artifact rebuild)
./reproduce.sh --quick

# 4. Full clean-room end-to-end reproduction (runs all suites into one RUN_DIR, preliminary manifest,
#    tables/figures/DOCX/PPTX, compiles all 3 PDFs via Tectonic, builds ZIPs, validates hashes, & atomically publishes)
./reproduce.sh --full

# Or regenerate benchmarks, tables, figures, DOCX/PPTX & publish without requiring Tectonic PDF recompilation:
./reproduce.sh --benchmarks-only
```

### Optional Pinned External Baselines (Gitignored Under `external_baselines/`)

```bash
# 1. Official SIGMOD 2018 OPIM-C (tangj90/OPIM)
git clone https://github.com/tangj90/OPIM external_baselines/OPIM1.1
(cd external_baselines/OPIM1.1 && c++ -std=c++14 -O3 OPIM.cpp -o OPIM1.1_bin -lm)

# 2. Official ToupleGDD (Dtrycode/ToupleGDD @ 8ee2620c7c938ce7740698ef3247bcc43428e4fb)
git clone https://github.com/Dtrycode/ToupleGDD external_baselines/ToupleGDD
git -C external_baselines/ToupleGDD checkout 8ee2620c7c938ce7740698ef3247bcc43428e4fb
# Place upstream `tripling.ckpt` & `s2vdqn.ckpt` inside `external_baselines/ToupleGDD/` before running `--parts deepwalk`.
```

---

## 8. Interactive Visualizers (`Streamlit` Studio & `Ripple Live`)

- **Streamlit Full Benchmark Studio ([`app.py`](app.py)):** Interactively run `Adaptive Structural-RR V1/V2`, `GLIE-GT`, `GLIE-GT-Lite`, `OPIM-C`, `IMM`, and `CELF` side-by-side, inspect `PAPER_RUN_ID` provenance cards, and test overlapping community traps:
  ```bash
  streamlit run app.py
  ```
- **Ripple Live Cascade Explorer ([`ripple_live/`](ripple_live/)):** Standalone HTML5/JS + Python diffusion visualizer for watching cascade ripples propagate hop-by-hop:
  ```bash
  cd ripple_live && python3 server.py
  ```

---

## 9. Manuscript Compilation, Double-Blind Checklist, & Citation

### Rebuilding Paper Tables, PDFs, & ZIP Archives

```bash
# 1. Rebuild tables, figures, DOCX, PPTX, & demo JSON from PAPER_RUN_ID
python -m src.build_all_artifacts

# 2. Compile all 3 PDFs cleanly via Tectonic BEFORE updating submission ZIPs
cd paper
tectonic -X compile main.tex
tectonic -X compile main_8page_submission.tex
tectonic -X compile supplementary_appendix.tex
cd ..

# 3. Repackage Overleaf + PII-free Double-Blind ZIPs (requires PDFs compiled above)
python -c "from src.build_all_artifacts import build_submission_zips; build_submission_zips()"
```

### Submission Checklist Before Uploading
- **Double-Blind Review:** Upload [`paper/main_8page_submission.pdf`](paper/main_8page_submission.pdf) (`8 pp`) + [`paper/supplementary_appendix.pdf`](paper/supplementary_appendix.pdf) (`10 pp`), or upload source [`paper/GLIE_GT_DoubleBlind_Submission.zip`](paper/GLIE_GT_DoubleBlind_Submission.zip) (stripped of author names/emails/DTU branches and independently verified to compile all 3 `.tex` documents cleanly).
- **Camera-Ready Acceptance:** Switch `\anonymoustrue` $\to$ `\anonymousfalse` in `paper/main.tex` & `paper/supplementary_appendix.tex`, confirm author order and official emails with Dr. Sanjay Kumar, and recompile using [`paper/GLIE_GT_Conference_Paper.zip`](paper/GLIE_GT_Conference_Paper.zip).

### Citation

```bibtex
@misc{singh2026gliegt,
  title         = {When Does Learning Help Influence Maximization? A Controlled Study of Graph Transformers, Analytical Propagation, and Adaptive Reverse Reachability},
  author        = {Singh, Divyansh and Gandhi, Garvit and Jindal, Kartikey and Kumar, Sanjay},
  year          = {2026},
  howpublished  = {Delhi Technological University (DTU) B.Tech Project GP067},
  url           = {https://github.com/divyanshxcode/influence-maximization}
}
```
