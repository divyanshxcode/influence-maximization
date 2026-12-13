# Does Learning Improve Influence Maximization? An Empirical Study of Neural Ranking & Scalable Reverse Reachability (`GLIE-GT` & `Structural-RR+4-Hop`)

**DTU/CSE/BTP/GP067** — Divyansh Singh, Garvit Gandhi, Kartikey Jindal  
**Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, Delhi Technological University (DTU)

This repository investigates **when neural Graph Transformers (`GLIE-GT`, `GLIE-GT-Lite`, `GLIE-GT-RR`) genuinely improve influence maximization over analytical finite-hop propagation and parallel C++ Reverse Reachability (`Structural-RR+4-Hop`)**, backed by a **Holm-Bonferroni corrected $2\times 2$ factorial audit**, **CSR-accelerated neural inference (`7.24x` sparse op speedup)**, **`GLIE-GT Hybrid` neural-CELF filtering**, **`GLIE-GT-Lite` (`24,665` params) distillation**, **Temporal Memory `A–F` decomposition (`Config F` decay gate)**, **isolated subprocess OS Peak RSS (`ru_maxrss`) telemetry**, and a **pre-registered one-shot evaluation** on three unseen SNAP networks.

> **100% Single-Source Reproducibility (`PAPER_RUN_ID`):** Every reported LaTeX table (`paper/tables/*.tex`), macro (`paper/generated_tables.tex`), figure (`paper/figures/`), Word report, PowerPoint deck, and Streamlit provenance summary (`results/demo_summary.json`) derives deterministically from the single clean-commit immutable directory [`results/runs/20261213_195412Z_master_conference_revision`](results/runs/20261213_195412Z_master_conference_revision) (`"dirty": false`) referenced by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Key Verified Findings (`20261213_195412Z_master_conference_revision`)

### 1. Training-Free `Structural-RR+4-Hop` vs. Neural `GLIE-GT-RR` (`10` Seeds Across All 5 Large Graphs)
- **Exact `50/50` Unswapped & `48/50` Swapped Parity Without PyTorch (`YouTube` 1.13M N):** Comparing our new training-free `Structural-RR+4-Hop (+Swap)` (`constant unit readout = 1.0`, zero PyTorch calls, zero offline training) against `GLIE-GT-RR (+Swap)`, `RandomInit-RR (+Swap)`, `Structural-RR`, and `IMM (8T)` across **10 selection seeds on ALL five massive graphs** (`results/large_network_rr_benchmark.json`, saving every per-run seed list) with symmetric cold (uncached) vs. warm (cached) timing shows:
  - **50/50 Unswapped Ties & Lower Latency:** `Structural-RR+4-Hop (8T)` produces **exact `10/10` identical seed sets** with trained `GLIE-GT-RR (8T)` on all five networks (`50/50` total; e.g. `271,310.0` mean spread on `YouTube`) while running faster (`YouTube`: `7.60s` cold / `6.98s` warm vs `GLIE-GT-RR` `10.89s` cold / `12.49s` cached median and `IMM 8T` `19.10s`). Pure `Structural-RR (8T)` reaches **`271,377.5 ± 271.6`** on `YouTube` in **`6.93s`** warm / **`7.65s`** cold (`2.76x` faster than `IMM 8T`, statistically indistinguishable spread `+35.4`, 95% CI `[-146.1, +216.9]`).
  - **48/50 Swapped Ties & Honest Student-$t$ CIs:** `Structural-RR+4-Hop+Swap` matches `GLIE-GT-RR+Swap` on **`10/10` runs** across `MathOverflow` (`9,875.9`), `AskUbuntu` (`42,558.7`), `WikiTalk-tail1M` (`77,540.9`), and `Email-EuAll` (`12,085.0`), plus **`8/10` on `YouTube`** (`271,308.0` vs `271,310.8`, diff `+2.88`, 95% CI `[-1.72, +7.47]`, `p > 0.05`). Swap closes a statistically significant `-19.77` base deficit on `MathOverflow` (`[-29.81, -9.73]`) to `-1.12` (`[-10.29, +8.04]`); on `WikiTalk-tail1M`, the observed `+81.46` mean above `IMM` (`77,540.9` vs `77,459.4`) has a 95% CI `[-6.36, +169.28]` crossing zero and is reported honestly as parity.
  - **Same-VM Tesla T4 GPU & Where Learning Truly Helps (`results/cuda_gpu_timings_v2.json`):** Learned weights are critical for **adaptive batch stopping** (`CollegeMsg W2`: `84.8% -> 100.0%` at `1.17x`; `CA-GrQc` `3.84x`; unseen `wiki-talk-temporal` `2.12x`), **staged Constant-IC Hybrid** (`462.4` vs CELF `417.0` on `CA-GrQc p=0.10`), **`Config F` decay gating** (`sx-mathoverflow` `-13.48 -> +8.14`), and **GPU batch throughput** (`Email-Enron`: `GLIE-GT-Lite (Adapt)` **`1.61s`** vs same-VM `C++ IMM` `11.28s`, **`7.0x` speedup**; `soc-Epinions1`: `3.89s` vs `7.03s`). All 5 independently trained `glie_gt_lite_rr` checkpoints yield identical `9,930.52` on `MathOverflow`.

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
├── app.py                              # Interactive Streamlit UI (Structural-RR+4-Hop, Adaptive-Block, Hybrid, Lite)
├── requirements.txt                    # Python dependencies
├── tests/
│   ├── test_diffusion.py               # Live-edge world & fixed-world greedy invariants
│   └── test_temporal_correctness.py    # 15 causality, eligibility, cache regression, 4Hop-RR & trust tests (18/18 total)
├── checkpoints/                        # glie, glie_gt, glie_orig, glie_gt_lite, glie_gt_lite_rr, distilled, mem_f, 5-seed Lite/MemF
├── src/
│   ├── cpp_imm/{imm_solver.cpp,rr_solver.cpp} # Native C++17 (-O3) IMM & zero-copy parallel CSR RR coverage solver
│   ├── rr_native.py                    # Zero-copy ctypes bridge for parallel C++ CSR RR, IMM, CELF, & paired IC eval
│   ├── large_network_rr_benchmark.py   # 5 massive graphs (MathOverflow..YouTube 1.13M, 10 seeds, Student-t CIs, Cold/Warm)
│   ├── colab_gpu_benchmark.py          # Same-VM Colab Tesla T4 GPU vs Linux CPU C++ IMM / CELF runner
│   ├── models.py                       # CSR propagation, four_hop_marginal_rank, structural_four_hop_rr_select, GLIE-GT/Lite/RR
│   ├── data_loader.py                  # 13+ SNAP datasets & 7-family diverse synthetic graph generators
│   ├── factorial_verdict.py            # Per-cell, interaction, CI95, Holm-Bonferroni & min..max retention evaluator
│   ├── convincing_benchmarks.py        # 10-rep median/IQR + isolated subprocess OS Peak RSS (`ru_maxrss`)
│   ├── master_revision_suite.py        # Clean-commit (`"dirty": false`) master benchmark suite runner
│   ├── build_all_artifacts.py          # Single-source LaTeX, figures, report, slides & demo_summary generator
│   └── quick_reproduce.py              # <2 min smoke check, unit tests & sample results table
├── results/
│   ├── PAPER_RUN_ID.txt                # Active single-source run (20261213_195412Z_master_conference_revision)
│   ├── cuda_gpu_timings_v2.json        # Matched same-VM Tesla T4 GPU vs CPU IMM/CELF results
│   ├── large_network_rr_benchmark.json # 5 massive networks (10 seeds across ALL 5, training-free 4Hop-RR, Student-t CIs)
│   ├── preregistered_unseen_hypotheses.json
│   └── runs/20261213_195412Z_master_conference_revision/
└── paper/
    ├── main.tex / main.pdf             # 16-page IEEEtran PDF (9 pp main+Refs + 7 pp Appendices A–C, 0 Overfull hbox)
    ├── generated_tables.tex / tables/  # Stamped single-source macros & LaTeX tables (incl. tab_large_network_rr, tab_external_and_gpu)
    ├── figures/                        # Vector PDF & PNG plots (incl. large_network_rr_comparison, adaptive_hybrid_lite, pareto)
    └── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source archive
```

---

## Quick Reproduction & Verification

```bash
# 1. Run full automated unit test suite (18 tests covering diffusion, causality, Adaptive/Hybrid/RR, 4Hop-RR)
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
