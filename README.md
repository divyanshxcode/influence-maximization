# Does Learning Improve Influence Maximization? An Empirical Study of Neural Ranking & Scalable Reverse Reachability (`GLIE-GT` & `Structural-RR+4-Hop`)

**DTU/CSE/BTP/GP067** — Divyansh Singh, Garvit Gandhi, Kartikey Jindal  
**Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, Delhi Technological University (DTU)

This repository investigates **when neural Graph Transformers (`GLIE-GT`, `GLIE-GT-Lite`, `GLIE-GT-RR`) genuinely improve influence maximization over analytical finite-hop propagation and parallel C++ Reverse Reachability (`Structural-RR+4-Hop`)**, backed by a **Holm-Bonferroni corrected $2\times 2$ factorial audit**, **CSR-accelerated neural inference (`7.24x` sparse op speedup)**, **`GLIE-GT Hybrid` neural-CELF filtering**, **`GLIE-GT-Lite` (`24,665` params) distillation**, **Temporal Memory `A–F` decomposition (`Config F` decay gate)**, **isolated subprocess OS Peak RSS (`ru_maxrss`) telemetry**, and a **pre-registered one-shot evaluation** on three unseen SNAP networks.

> **100% Single-Source Reproducibility (`PAPER_RUN_ID`):** Every reported LaTeX table (`paper/tables/*.tex`), macro (`paper/generated_tables.tex`), figure (`paper/figures/`), Word report, PowerPoint deck, and Streamlit provenance summary (`results/demo_summary.json`) derives deterministically from the single clean-commit immutable directory [`results/runs/20261214_150500Z_master_conference_revision`](results/runs/20261214_150500Z_master_conference_revision) (`"dirty": false`, tag `v2.0-paper`) referenced by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Key Verified Findings (`20261214_150500Z_master_conference_revision`)

### 1. Training-Free `4Hop-RR`, Zero-MC `Adaptive Structural-RR V1/V2`, & Neural `GLIE-GT-RR`
- **Adaptive Structural-RR V1 & V2 (`660` Matched Runs + `60` Follow-up Runs, `results/adaptive_v1_v2_benchmark.json`):** Integrating `refine.hpp` instant in-memory RR-store swaps (**`V1`**, zero extra MC sims, `<1 ms` refinement) and score-decay pool sizing `{100,300,600}` + early batch stopping + 96-trial paired normal swap verification (**`V2`**):
  - **YouTube (`1.13M N`, `20` Fresh Matched Rounds, 8T):** **`Adaptive Structural-RR V1`** reaches **`271,249.74` mean spread in `8.125s`** median (incl. prep), outperforming all 10 competitors (`IMM` `271,128.14` in `19.586s` — **`2.41x` faster**; `Structural+Swap` `271,163.51` in `21.426s`; `GLIE-GT-RR+Swap` `271,063.68` in `33.312s`). **`V2`** reaches `271,233.46` in `8.762s` (`2.32x` faster than `IMM` across `20/20` runs, $+105.33$, 95% CI `[-17.94, +228.60]`), leads `MathOverflow` overall (**`9,900.58`**, $+18.41$ vs `IMM` CI `[+8.49, +28.33]`), accepts `24/24` true-positive verified swaps across 60 runs, and recovers $+108.44$ nodes on `Email-EuAll` when raising RR cap from `22K -> 40K` (`11,878.70 -> 11,987.14`, CI `[+53.72, +163.16]`).
- **Exact `50/50` Unswapped, `48/50` Swapped, Unclamped Residual Check, & `20/20` IMM Recall Root Cause (`results/residual_and_regime_check.json`, `results/askubuntu_recall_diagnostic.json`):** Across 10 selection seeds on ALL five massive graphs (`results/large_network_rr_benchmark.json`), `Structural-RR+4Hop` produces `50/50` unswapped and `48/50` swapped seed ties with `GLIE-GT-RR` (`YouTube`: `6.98s` warm vs `12.49s`). Removing `[0, 1.05]` sigmoid clamping via `exp(clip(beta * (z - mean(z)), -2.5, 2.5))` at `beta in {1.0, 3.0}` still produces **`0.0` spread diff** vs `4Hop-RR` (`9–10/10` ties on `MathOverflow`/`AskUbuntu`). On `AskUbuntu` & `Email-EuAll` WC, **`20/20` (`100%`)** of `IMM`'s seeds already lie inside `V1`'s 300-node shortlist: `V1-300` lags due to earlier stopping from smaller $\log\binom{300}{20} \ll \log\binom{N}{20}$ at $R\le 40\text{K}$; expanding to `2K/80K` closes `Email-EuAll` (`+15.6` over `IMM`) and halves `AskUbuntu`'s gap (`-125.2 -> -47.5`). Under `Constant-IC (p=0.10)`, `Adaptive V1/V2` beat `IMM` on `AskUbuntu` and `Email-EuAll` at **`3.2x–5.0x` speedup**, whereas `4Hop+Swap`/`GLIE-GT-RR+Swap` transfer stronger to `Linear Threshold` (`AskUbuntu` `27,315.4` vs `V1 24,828.3`).
  - **Same-VM Tesla T4 GPU + $2$-vCPU Comparison & Where Learning Truly Helps (`results/cuda_gpu_timings_v2.json`):** Learned weights are critical for **adaptive batch stopping** (`CollegeMsg W2`: `84.8% -> 100.0%` at `1.17x`; `CA-GrQc` `3.84x`), **staged Constant-IC Hybrid** (`462.4` vs CELF `417.0` on `CA-GrQc p=0.10`), **`Config F` decay gating** (`sx-mathoverflow` `-13.48 -> +8.14`), and **GPU batch throughput** on dense mid-scale graphs (`Email-Enron`: `GLIE-GT-Lite (Adapt)` **`1.83s`** vs same-VM `C++ IMM` `11.76s` — **`6.4x` speedup**, `IMM-CSR` `6.52s`), whereas on `soc-Epinions1` (`75.9K N`), $2$-thread CPU **`Adaptive V2`** solves in **`0.79s`** (`8,689.3` spread) vs T4 GPU `Lite` (`4.11s`, `3,562 MB` VRAM) and also leads `Email-Enron` spread (`11,190.2`). All 5 independently trained `glie_gt_lite_rr` checkpoints yield identical `9,930.52` on `MathOverflow`.
- **Controlled `5 × 3` Learning-vs-Structure Matrix (`results/learning_vs_structure_5x3.json`):** Crossing `5` base scorers (`Degree`, `TwoHop`, `FourHop`, `RandomInit-GT`, `Trained-GLIE-GT`) $\times$ `3` decoders (`Sequential`, `AdaptiveBlock`, `CandidateRR+Swap`) confirms `RandomInit-GT == FourHop` across all four graphs, and `Trained-GLIE-GT::AdaptiveBlock` provides real lift on `CollegeMsg-W2` (**`324.49`** in `0.68s` vs `FourHop 323.18`, `CELF 324.02`) and `CA-GrQc Const-IC` (**`459.67`** vs `FourHop 458.41`, `CELF 452.83`), while `FourHop::CandidateRR+Swap` wins `ego-Facebook` (**`1197.18`** vs `GT-RR 1196.85`).
- **`OPIM-C`, `Degree Discount`, Zero-MC `Confidence-RR`, Standard Unclipped WC, & Multi-Budget Scaling (`results/unclipped_and_multibudget_rr.json`):** Comparing `V1` against C++ `OPIM-C` (SIGMOD 2018), weighted `Degree Discount`, and zero-MC two-bank `Confidence-RR` on `YouTube` (`k=20`, clipped WC) gives `Adaptive-V1 = 271,292.2 (7.49s)` vs `IMM-8T = 271,212.4 (17.73s)` (`[-286.4, +446.1]`), `Confidence-RR = 270,316.2 (2.02s)`, `OPIM-C-8T = 269,610.8 (1.67s)` (`+1,681.4` CI `[+1,375.1, +1,987.7]`), and `DegreeDiscount = 269,159.2 (1.35s)`. Under standard **unclipped WC (`1/d_in`)**, `IMM` (`105,751.0` in `0.144s`) and `OPIM-C` (`103,142.6` in `0.042s`) remain sub-second fastest while `V1/4Hop-RR` hit `105,548.5`. Proposition 2 establishes exact `bank1`/`bank2` swap guarantees and `q_C = sigma(S_C*)/sigma(S*)` shortlist quality loss at large budgets (`YouTube k=200`: `IMM 283,350.0` vs `V1 275,203.4`), while `V1` (`k <= N`) cleanly solves `k=325`.

### 2. Pre-Registered One-Shot Frozen Generalization on Unseen SNAP Networks
Checkpoints (`sha256` locked) and hypotheses (`results/preregistered_unseen_hypotheses.json`) were frozen **before** evaluation (`H2`, `H3`, `H4` **passed**; **`H1` failed honestly** on `soc-sign-bitcoinotc` at `1.45x < 2.0x` and chronological `wiki-talk-temporal` at `1.57x < 2.0x`, while passing on `p2p-Gnutella08` at `3.89x`; `H2` holds explicitly with `Gnutella Adapt = 732.24` vs `b=8 = 704.93`):

| Dataset | Setting | `Degree` | `CELF (FW)` | `IMM (C++ -O3)` | `GLIE-GT (b=1)` | `GLIE-GT (Adapt)` | `Lite (Adapt)` | `GLIE-GT Hybrid` | `Lite-Hybrid` | `Mem-F` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`p2p-Gnutella08`** (`6.3K N`) | Static WC (`k=20`) | 591.00 (`0.01s`) | 735.54 (`0.77s`) | 734.71 (`0.03s`) | 728.97 (`6.17s`) | 732.24 (`1.59s`) | 729.38 (`0.57s`) | 735.54 (`0.66s`) | **736.38** (`1.00s`) | -- |
| **`soc-sign-bitcoinotc`** (`5.6K N`) | Signed Trust (`k=15`) | **37.75** (`0.01s`) | 36.62 (`0.21s`) | 37.66 (`0.02s`) | 37.58 (`2.78s`) | 37.58 (`1.92s`) | 36.73 (`0.66s`) | 37.30 (`0.22s`) | 37.31 (`0.31s`) | 37.43 (`2.09s`) |
| **`wiki-talk-temporal`** (`96.6K N`) | 250K Chron. Tail (`k=15`) | 6287.89 (`0.07s`) | **6439.35** (`1.42s`) | 6417.02 (`0.05s`) | 6401.06 (`34.34s`) | 6404.35 (`21.94s`) | 6434.66 (`5.67s`) | 6429.09 (`2.06s`) | 6410.68 (`2.70s`) | 6420.63 (`21.38s`) |

### 3. Corrected $2\times 2$ Factorial, Temporal Memory `A–F`, & Controlled 5-Seed Study
- **Corrected $2\times 2$ Contrasts (`src/factorial_verdict.py`):** Per-cell tests with 95% CIs and Holm-Bonferroni correction (`p_holm`) show strong memory-block interactions on retrospective windows (`CollegeMsg W5`: `Mem(b=1)=-13.23`, `Mem(b=4)=+3.67`, interaction `+16.91`; `email-Eu-core W5`: `b=1:+2.26`, `b=4:-9.55`), and zero difference (`+0.00`) on retrospective High School Day `4->5` and Ask Ubuntu `2016 tail`.
- **Memory Decomposition `A–F`, 7 Non-Neural Recency Baselines, & Controlled 3-Seed `Config F` Isolation (`results/temporal_rigor_config_f.json`):** Comparing `Config F` against 7 recency baselines (`Recent-Deg`, `Sliding-PR`, `ExpDecay-Deg`, `ExpDecay-IMM`, `Sliding-IMM`, `Sliding-StructRR`, `FreqWeighted-RR`) shows `Config F` beats every recency heuristic on `email-Eu-core` (**`247.52`** vs `Sliding-StructRR 244.39`; $\rho(c_{\mathrm{temp}},\lambda)=+0.374$), whereas `Recent-Deg` wins high-churn `CollegeMsg` (**`237.25`** vs `Config F 230.14`) and `sx-mathoverflow` (**`1920.27`**). Controlled 3-seed isolation (`FixedDecay1.0` vs `HandExpDecay` vs `LearnedConfigF`) confirms learned decay adds `+0.72` on `CollegeMsg` (`233.63 ± 1.24` vs `232.91 ± 1.14`), while Rolling Calendar splits (`30d`/`90d`) preserve `GLIE-GT`'s edge over `IMM` (`148.68`/`248.74` vs `146.11`/`245.08`).
- **Controlled 5-Seed Objective Study:** Training with identical datasets/epochs (`35`) across 5 seeds (`{42,123,456,789,999}`) halves static MAE seed variance (`0.0252 -> 0.0105`), while synthetic held-out future MAE stays narrow (`1.937` vs `1.995`).
- **True OS Peak RSS (`ru_maxrss`) & Classical Baselines:** Isolated subprocess Peak RSS reveals PyTorch transformer attention uses `1.81–2.61 GB` on `Wiki-Vote`/`ego-Facebook`, vs `1.28–1.79 GB` (`Lite`), `468–639 MB` (`Lite-Hybrid`), and `85–213 MB` (`C++ IMM`/`CELF`). Compiled `C++ IMM` leads on small single-thread CPU WC graphs, whereas `GLIE-GT (b=1)` & `Lite-Hybrid (2-Stage)` excel under zero-shot `Constant-IC (p=0.10)` (`458.73` / `462.4` vs CELF `416.43`–`417.0` on `CA-GrQc`).

---

## Repository Structure

```text
├── app.py                              # Interactive Streamlit UI (V1/V2, 4Hop-RR, Adaptive-Block, Side-by-Side Live Compare)
├── requirements.txt                    # Python dependencies
├── tests/
│   ├── test_diffusion.py               # Live-edge world & fixed-world greedy invariants
│   └── test_temporal_correctness.py    # 21 causality, eligibility, cache regression, chron-WikiTalk, OPIM-C & k>300 tests (24/24 total)
├── checkpoints/                        # glie, glie_gt, glie_orig, glie_gt_lite, glie_gt_lite_rr, distilled, mem_f, 5-seed Lite/MemF
├── src/
│   ├── cpp_imm/{imm_solver.cpp,rr_solver.cpp,refine.hpp} # C++17 (-O3) IMM, OPIM-C, Confidence-RR, V1/V2 solvers
│   ├── rr_native.py                    # Zero-copy ctypes bridge for IMM, OPIM-C, Confidence-RR, V1/V2 & paired IC eval
│   ├── large_network_rr_benchmark.py   # 5 massive graphs (MathOverflow..YouTube 1.13M, 10 seeds, Student-t CIs, Cold/Warm)
│   ├── peer_review_experiments.py      # 5x3 Learning-vs-Structure, OPIM-C/Unclipped/Multi-Budget & Temporal Recency/ConfigF
│   ├── residual_and_regime_check.py    # Unclamped residual neural check & 3-graph Constant-IC / LT cross-regime audit
│   ├── askubuntu_recall_diagnostic.py  # 10-seed AskUbuntu/Email-EuAll IMM shortlist recall & stopping-bound diagnostic
│   ├── colab_gpu_benchmark.py          # Same-VM Colab Tesla T4 GPU vs Linux CPU C++ IMM / CELF runner
│   ├── models.py                       # CSR propagation, four_hop_marginal_rank, Adaptive V1/V2, GLIE-GT/Lite/RR
│   ├── data_loader.py                  # 13+ SNAP datasets (incl. global-chron WikiTalk & unclipped WC) & synthetic generators
│   ├── factorial_verdict.py            # Per-cell, interaction, CI95, Holm-Bonferroni & min..max retention evaluator
│   ├── convincing_benchmarks.py        # 10-rep median/IQR + isolated subprocess OS Peak RSS (`ru_maxrss`)
│   ├── master_revision_suite.py        # Clean-commit (`"dirty": false`) master benchmark suite runner
│   ├── build_all_artifacts.py          # Single-source LaTeX, figures, report, slides & demo_summary generator
│   └── quick_reproduce.py              # <1 min smoke check (V1/V2, 4Hop-RR, GLIE-GT, Decision Matrix)
├── results/
│   ├── PAPER_RUN_ID.txt                # Active single-source run (20261214_150500Z_master_conference_revision)
│   ├── learning_vs_structure_5x3.json  # Controlled 5x3 Learning-vs-Structure factorial matrix (4 regimes)
│   ├── unclipped_and_multibudget_rr.json # OPIM-C, Degree Discount, Confidence-RR, Unclipped WC & k in {5..200}
│   ├── temporal_rigor_config_f.json    # 7 non-neural recency baselines, 30d/90d/365d rolling windows & 3-seed Config F
│   ├── cuda_gpu_timings_v2.json        # Matched same-VM Tesla T4 GPU vs CPU IMM/CELF results
│   ├── large_network_rr_benchmark.json # 5 massive networks (10 seeds across ALL 5, training-free 4Hop-RR, Student-t CIs)
│   ├── adaptive_v1_v2_benchmark.json   # 660 matched runs (Adaptive Structural-RR V1/V2 vs 9 baselines) + 60 follow-up runs
│   ├── residual_and_regime_check.json  # Unclamped residual + Constant-IC / LT transfer verification
│   ├── askubuntu_recall_diagnostic.json# 20/20 (100%) IMM seed recall@300 & combinatorial stopping audit
│   ├── preregistered_unseen_hypotheses.json
│   └── runs/20261214_150500Z_master_conference_revision/
└── paper/
    ├── main.tex / main.pdf             # 19-page full report (`\withappendixtrue`: Main + Refs + Appendices A–C)
    ├── main_8page_submission.pdf       # Exact 8-page standalone conference submission PDF
    ├── supplementary_appendix.pdf      # Exact 10-page standalone Supplementary Appendices A–C
    ├── generated_tables.tex / tables/  # Stamped single-source macros & LaTeX tables
    ├── figures/                        # Vector PDF & PNG plots (incl. unified 660-run large_network_rr_comparison, pareto)
    └── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source archive (incl. 19-page, 8-page & 10-page PDFs)
```

---

## Quick Reproduction & Verification

```bash
# 1. Run full automated unit test suite (24 tests covering diffusion, causality, chron-WikiTalk, OPIM-C, k>300, V1/V2)
python -m unittest discover -s tests -v

# 2. Quick (<2 min) smoke check & environment verification
python -m src.quick_reproduce

# 3. Rebuild ALL LaTeX tables, vector PDF/PNG figures, Word report, PPTX slides & demo_summary.json from PAPER_RUN_ID
python -m src.build_all_artifacts

# 4. Run full 5-large-network YouTube (1.13M) GLIE-GT-RR vs Structural-RR / IMM / CELF benchmark
python -m src.large_network_rr_benchmark

# 5. Run master revision benchmark suite (creates new immutable results/runs/<id>/)
python -m src.master_revision_suite

# 5. Launch interactive Streamlit dashboard
streamlit run app.py

# 6. Compile IEEEtran conference PDF cleanly via Tectonic
cd paper && tectonic -X compile main.tex
```

For full architecture details and change log, see [`HANDOVER.md`](HANDOVER.md).
