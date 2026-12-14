# Does Learning Improve Influence Maximization? An Empirical Study of Neural Ranking & Scalable Reverse Reachability (`GLIE-GT` & `Structural-RR+4-Hop`)

**DTU/CSE/BTP/GP067** — Divyansh Singh, Garvit Gandhi, Kartikey Jindal  
**Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, Delhi Technological University (DTU)

This repository investigates **when neural Graph Transformers (`GLIE-GT`, `GLIE-GT-Lite`, `GLIE-GT-RR`) genuinely improve influence maximization over analytical finite-hop propagation and parallel C++ Reverse Reachability (`Structural-RR+4-Hop`)**, backed by a **Holm-Bonferroni corrected $2\times 2$ factorial audit**, **CSR-accelerated neural inference (`7.24x` sparse op speedup)**, **`GLIE-GT Hybrid` neural-CELF filtering**, **`GLIE-GT-Lite` (`24,665` params) distillation**, **Temporal Memory `A–F` decomposition (`Config F` decay gate)**, **isolated subprocess OS Peak RSS (`ru_maxrss`) telemetry**, and a **pre-registered one-shot evaluation** on three unseen SNAP networks.

> **100% Single-Source Reproducibility (`PAPER_RUN_ID`):** Every reported LaTeX table (`paper/tables/*.tex`), macro (`paper/generated_tables.tex`), figure (`paper/figures/`), Word report, PowerPoint deck, and Streamlit provenance summary (`results/demo_summary.json`) derives deterministically from the single clean-commit immutable directory [`results/runs/20261214_131800Z_master_conference_revision`](results/runs/20261214_131800Z_master_conference_revision) (`"dirty": false`) referenced by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Key Verified Findings (`20261214_131800Z_master_conference_revision`)

### 1. Training-Free `4Hop-RR`, Zero-MC `Adaptive Structural-RR V1/V2`, & Neural `GLIE-GT-RR`
- **Adaptive Structural-RR V1 & V2 (`660` Matched Runs + `60` Follow-up Runs, `results/adaptive_v1_v2_benchmark.json`):** Integrating `refine.hpp` instant in-memory RR-store swaps (**`V1`**, zero extra MC sims, `<1 ms` refinement) and score-decay pool sizing `{100,300,600}` + early batch stopping + 96-trial paired normal swap verification (**`V2`**):
  - **YouTube (`1.13M N`, `20` Fresh Matched Rounds, 8T):** **`Adaptive Structural-RR V1`** reaches **`271,249.74` mean spread in `8.125s`** median (incl. prep), outperforming all 10 competitors (`IMM` `271,128.14` in `19.586s` — **`2.41x` faster**; `Structural+Swap` `271,163.51` in `21.426s`; `GLIE-GT-RR+Swap` `271,063.68` in `33.312s`). **`V2`** reaches `271,233.46` in `8.762s` (`2.32x` faster than `IMM` across `20/20` runs, $+105.33$, 95% CI `[-17.94, +228.60]`), leads `MathOverflow` overall (**`9,900.58`**, $+18.41$ vs `IMM` CI `[+8.49, +28.33]`), accepts `24/24` true-positive verified swaps across 60 runs, and recovers $+108.44$ nodes on `Email-EuAll` when raising RR cap from `22K -> 40K` (`11,878.70 -> 11,987.14`, CI `[+53.72, +163.16]`).
- **Exact `50/50` Unswapped, `48/50` Swapped, Unclamped Residual Check, & `20/20` IMM Recall Root Cause (`results/residual_and_regime_check.json`, `results/askubuntu_recall_diagnostic.json`):** Across 10 selection seeds on ALL five massive graphs (`results/large_network_rr_benchmark.json`), `Structural-RR+4Hop` produces `50/50` unswapped and `48/50` swapped seed ties with `GLIE-GT-RR` (`YouTube`: `6.98s` warm vs `12.49s`). Removing `[0, 1.05]` sigmoid clamping via `exp(clip(beta * (z - mean(z)), -2.5, 2.5))` at `beta in {1.0, 3.0}` still produces **`0.0` spread diff** vs `4Hop-RR` (`9–10/10` ties on `MathOverflow`/`AskUbuntu`). On `AskUbuntu` & `Email-EuAll` WC, **`20/20` (`100%`)** of `IMM`'s seeds already lie inside `V1`'s 300-node shortlist: `V1-300` lags due to earlier stopping from smaller $\log\binom{300}{20} \ll \log\binom{N}{20}$ at $R\le 40\text{K}$; expanding to `2K/80K` closes `Email-EuAll` (`+15.6` over `IMM`) and halves `AskUbuntu`'s gap (`-125.2 -> -47.5`). Under `Constant-IC (p=0.10)`, `Adaptive V1/V2` beat `IMM` on `AskUbuntu` and `Email-EuAll` at **`3.2x–5.0x` speedup**, whereas `4Hop+Swap`/`GLIE-GT-RR+Swap` transfer stronger to `Linear Threshold` (`AskUbuntu` `27,315.4` vs `V1 24,828.3`).
  - **Same-VM Tesla T4 GPU + $2$-vCPU Comparison & Where Learning Truly Helps (`results/cuda_gpu_timings_v2.json`):** Learned weights are critical for **adaptive batch stopping** (`CollegeMsg W2`: `84.8% -> 100.0%` at `1.17x`; `CA-GrQc` `3.84x`; unseen `wiki-talk-temporal` `2.12x`), **staged Constant-IC Hybrid** (`462.4` vs CELF `417.0` on `CA-GrQc p=0.10`), **`Config F` decay gating** (`sx-mathoverflow` `-13.48 -> +8.14`), and **GPU batch throughput** on dense mid-scale graphs (`Email-Enron`: `GLIE-GT-Lite (Adapt)` **`1.83s`** vs same-VM `C++ IMM` `11.76s` — **`6.4x` speedup**, `IMM-CSR` `6.52s`), whereas on `soc-Epinions1` (`75.9K N`), $2$-thread CPU **`Adaptive V2`** solves in **`0.79s`** (`8,689.3` spread) vs T4 GPU `Lite` (`4.11s`, `3,562 MB` VRAM) and also leads `Email-Enron` spread (`11,190.2`). All 5 independently trained `glie_gt_lite_rr` checkpoints yield identical `9,930.52` on `MathOverflow`.

### 2. Pre-Registered One-Shot Frozen Generalization on Unseen SNAP Networks
Checkpoints (`sha256` locked) and hypotheses (`results/preregistered_unseen_hypotheses.json`) were frozen **before** running a single pass on three unseen networks:

| Dataset | Setting | `Degree` | `CELF (FW)` | `IMM (C++ -O3)` | `GLIE-GT (b=1)` | `GLIE-GT (Adapt)` | `Lite (Adapt)` | `GLIE-GT Hybrid` | `Lite-Hybrid` | `Mem-F` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`p2p-Gnutella08`** (`6.3K N`) | Static WC (`k=20`) | 591.00 (`0.01s`) | 735.54 (`0.78s`) | 734.71 (`0.04s`) | 728.97 (`6.06s`) | 727.19 (`1.29s`) | 714.20 (`0.49s`) | 735.54 (`0.64s`) | **736.38** (`1.04s`) | -- |
| **`soc-sign-bitcoinotc`** (`5.6K N`) | Signed Trust (`k=15`) | 38.07 (`0.01s`) | 37.27 (`0.21s`) | 38.16 (`0.02s`) | 37.88 (`2.70s`) | 37.88 (`1.82s`) | 36.80 (`0.58s`) | 37.63 (`0.22s`) | **38.25** (`0.29s`) | 37.76 (`2.03s`) |
| **`wiki-talk-temporal`** (`110.3K N`) | 250K Tail (`k=15`) | 3382.41 (`0.07s`) | 4064.85 (`1.08s`) | **4126.69** (`0.05s`) | 3970.99 (`40.14s`) | 3970.99 (`18.91s`) | 3832.59 (`3.96s`) | 4094.72 (`2.02s`) | 4084.81 (`2.34s`) | 3934.71 (`18.96s`) |

### 3. Corrected $2\times 2$ Factorial, Temporal Memory `A–F`, & Controlled 5-Seed Study
- **Corrected $2\times 2$ Contrasts (`src/factorial_verdict.py`):** Per-cell tests with 95% CIs and Holm-Bonferroni correction (`p_holm`) show strong memory-block interactions on retrospective windows (`CollegeMsg W5`: `Mem(b=1)=-13.23`, `Mem(b=4)=+3.67`, interaction `+16.91`; `email-Eu-core W5`: `b=1:+2.26`, `b=4:-9.55`), and zero difference (`+0.00`) on retrospective High School Day `4->5` and Ask Ubuntu `2016 tail`.
- **Memory Decomposition `A–F` & `Config F` Decay Gate (`129,996` params):** Isolating `GraphOnly (A)`, `+PrevDeg (B)`, `+PrevSeeds (C)`, `+PrevHidden (D)`, `AllFixed (E)`, and `LearnedDecayGate (F)` shows `Config F` flips `sx-mathoverflow` from `-13.48` (`B`) to **`+8.14`** and lifts `CollegeMsg` (`+1.94`, `5`-seed mean `236.29 ± 2.70`), while `L_hist=1..2` maximizes future reach across all three SNAP streams (`sx-mathoverflow`: `1,930.0` at `L=1`).
- **Controlled 5-Seed Objective Study:** Training with identical datasets/epochs (`35`) across 5 seeds (`{42,123,456,789,999}`) halves static MAE seed variance (`0.0252 -> 0.0105`), while synthetic held-out future MAE stays narrow (`1.937` vs `1.995`).
- **True OS Peak RSS (`ru_maxrss`) & Classical Baselines:** Isolated subprocess Peak RSS reveals PyTorch transformer attention uses `1.81–2.61 GB` on `Wiki-Vote`/`ego-Facebook`, vs `1.28–1.79 GB` (`Lite`), `468–639 MB` (`Lite-Hybrid`), and `85–213 MB` (`C++ IMM`/`CELF`). Compiled `C++ IMM` leads on small single-thread CPU WC graphs, whereas `GLIE-GT (b=1)` & `Lite-Hybrid (2-Stage)` excel under zero-shot `Constant-IC (p=0.10)` (`458.73` / `462.4` vs CELF `416.43`–`417.0` on `CA-GrQc`).

---

## Repository Structure

```text
├── app.py                              # Interactive Streamlit UI (V1/V2, 4Hop-RR, Adaptive-Block, Side-by-Side Live Compare)
├── requirements.txt                    # Python dependencies
├── tests/
│   ├── test_diffusion.py               # Live-edge world & fixed-world greedy invariants
│   └── test_temporal_correctness.py    # 16 causality, eligibility, cache regression, 4Hop-RR, V1/V2 & trust tests (19/19 total)
├── checkpoints/                        # glie, glie_gt, glie_orig, glie_gt_lite, glie_gt_lite_rr, distilled, mem_f, 5-seed Lite/MemF
├── src/
│   ├── cpp_imm/{imm_solver.cpp,rr_solver.cpp,refine.hpp} # C++17 (-O3) IMM, parallel CSR RR, V1 refine & V2 stable solvers
│   ├── rr_native.py                    # Zero-copy ctypes bridge for IMM, CELF, V1/V2 Adaptive RR & paired IC eval
│   ├── large_network_rr_benchmark.py   # 5 massive graphs (MathOverflow..YouTube 1.13M, 10 seeds, Student-t CIs, Cold/Warm)
│   ├── residual_and_regime_check.py    # Unclamped residual neural check & 3-graph Constant-IC / LT cross-regime audit
│   ├── askubuntu_recall_diagnostic.py  # 10-seed AskUbuntu/Email-EuAll IMM shortlist recall & stopping-bound diagnostic
│   ├── colab_gpu_benchmark.py          # Same-VM Colab Tesla T4 GPU vs Linux CPU C++ IMM / CELF runner
│   ├── models.py                       # CSR propagation, four_hop_marginal_rank, Adaptive V1/V2, GLIE-GT/Lite/RR
│   ├── data_loader.py                  # 13+ SNAP datasets & 7-family diverse synthetic graph generators
│   ├── factorial_verdict.py            # Per-cell, interaction, CI95, Holm-Bonferroni & min..max retention evaluator
│   ├── convincing_benchmarks.py        # 10-rep median/IQR + isolated subprocess OS Peak RSS (`ru_maxrss`)
│   ├── master_revision_suite.py        # Clean-commit (`"dirty": false`) master benchmark suite runner
│   ├── build_all_artifacts.py          # Single-source LaTeX, figures, report, slides & demo_summary generator
│   └── quick_reproduce.py              # <1 min smoke check (V1/V2, 4Hop-RR, GLIE-GT, Decision Matrix)
├── results/
│   ├── PAPER_RUN_ID.txt                # Active single-source run (20261214_111257Z_master_conference_revision)
│   ├── cuda_gpu_timings_v2.json        # Matched same-VM Tesla T4 GPU vs CPU IMM/CELF results
│   ├── large_network_rr_benchmark.json # 5 massive networks (10 seeds across ALL 5, training-free 4Hop-RR, Student-t CIs)
│   ├── adaptive_v1_v2_benchmark.json   # 660 matched runs (Adaptive Structural-RR V1/V2 vs 9 baselines) + 60 follow-up runs
│   ├── residual_and_regime_check.json  # Unclamped residual + Constant-IC / LT transfer verification
│   ├── askubuntu_recall_diagnostic.json# 20/20 (100%) IMM seed recall@300 & combinatorial stopping audit
│   ├── preregistered_unseen_hypotheses.json
│   └── runs/20261214_111257Z_master_conference_revision/
└── paper/
    ├── main.tex / main.pdf             # 15-page IEEEtran PDF (`\withappendixtrue`: 8 pp Main+Refs + 7 pp Appendices)
    ├── main_8page_submission.pdf       # Exact 8-page standalone conference submission PDF (`\withappendixfalse`)
    ├── generated_tables.tex / tables/  # Stamped single-source macros & LaTeX tables (incl. tab_adaptive_rr_v1_v2, tab_decision_matrix)
    ├── figures/                        # Vector PDF & PNG plots (incl. unified 660-run large_network_rr_comparison, pareto)
    └── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source archive (incl. both 15-page & 8-page PDFs)
```

---

## Quick Reproduction & Verification

```bash
# 1. Run full automated unit test suite (19 tests covering diffusion, causality, Adaptive/Hybrid/RR, 4Hop-RR, V1/V2)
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
