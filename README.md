# Adaptive Block-Greedy Graph Transformers for Dynamic Influence Maximization (`GLIE-GT`)

**DTU/CSE/BTP/GP067** — Divyansh Singh, Garvit Gandhi, Kartikey Jindal  
**Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, Delhi Technological University (DTU)

This repository implements **Adaptive Block-Greedy Sparse Edge-Conditioned Graph Transformers (`GLIE-GT`)** for static and dynamic influence maximization, backed by a **Holm-Bonferroni corrected $2\times 2$ factorial audit**, **CSR-accelerated neural inference (`7.24x` sparse op speedup)**, **`GLIE-GT Hybrid` neural-CELF filtering**, **`GLIE-GT-Lite` (`24,665` params) distillation**, **Temporal Memory `A–F` decomposition (`Config F` decay gate)**, **isolated subprocess OS Peak RSS (`ru_maxrss`) telemetry**, and a **pre-registered one-shot evaluation** on three newly acquired unseen SNAP networks.

> **100% Single-Source Reproducibility (`PAPER_RUN_ID`):** Every reported LaTeX table (`paper/tables/*.tex`), macro (`paper/generated_tables.tex`), figure (`paper/figures/`), Word report, PowerPoint deck, and Streamlit provenance summary (`results/demo_summary.json`) derives deterministically from the single clean-commit immutable directory [`results/runs/20261213_154500Z_master_conference_revision`](results/runs/20261213_154500Z_master_conference_revision) (`"dirty": false`) referenced by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Key Verified Findings (`20261213_154500Z_master_conference_revision`)

### 1. Adaptive Block Decoding, Staged `Hybrid`, `GLIE-GT-Lite`, & Million-Node `GLIE-GT-RR`
- **Curing Worst-Case Fixed-Block Spread Collapse:** While fixed `b=4` achieves `2.23x–3.57x` speedups, individual clustered windows fail (`CollegeMsg W2`: `84.8%` at `b=4`, `77.7%` at `b=8`). Our **Adaptive Block Decoder (`adaptive_block=True`, overlap threshold `0.25`, confidence `0.85`)** shrinks step block size $b_t \in \{1..8\}$ dynamically when candidate neighborhoods overlap—restoring **`CollegeMsg W2` to `100.0%` parity (`276.34` at `1.17x`)**, holding `100.0%` parity on `ego-Facebook` (`1,184.14` at `1.45x`), reaching **`3.84x` speedup** on `CA-GrQc`, and cutting unseen `110.3K`-node `wiki-talk-temporal` latency `2.12x` (`18.91s` vs `40.14s`).
- **`GLIE-GT Hybrid` & `GLIE-GT-Lite (Hybrid)` (`24,665` params):** Staged two-pass gradient filtering with overlap pruning (`rho <= 0.65`) and local swap refinement beats `Deg-100+CELF` by `+116.2` nodes on `ego-Facebook` (`1,207.83` vs `1,091.63`), cures earlier `Constant-IC (p=0.10)` single-pass collapse (`462.4` in `0.53s` vs CELF `417.0`), and cuts single-thread CPU latency `2.46x–3.67x` + OS Peak RSS by `31%` (`1,794 MB` vs `2,607 MB` on `ego-Facebook`). Across `5` random checkpoints (`{42,123,456,789,999}`), `Lite-Hybrid` holds `1,205.56 ± 3.11` (`ego-Facebook`) and `359.12 ± 2.02` (`CA-GrQc`).
- **Six-Arm Million-Node `GLIE-GT-RR` Evaluation (`10` Seeds / `5` Seeds, Seed-Conditioned Marginal Swap, & Cache Fix):** Across 5 massive graphs (`results/large_network_rr_benchmark.json`, preserving every per-run selected seed set), fixing partial structural score caching and comparing `Structural-RR`, `Structural-RR+Swap`, `RandomInit-RR`, `RandomInit-RR+Swap`, `GLIE-GT-RR`, and seed-conditioned `GLIE-GT-RR+Swap` across 10 selection seeds (`MathOverflow`–`Email-EuAll`), 5 seeds (`YouTube`), and 5 training seeds (`{42,123,456,789,999}` on `100–3,800` node graphs) isolates every mechanism:
  - **C++ CSR RR Speedup (`YouTube` 1.13M N):** `Structural-RR (8T)` (`7.73s` uncached / `7.24s` cached) reaches `271,278.7` vs `IMM (8T)` (`271,280.8` in `18.28s`), and `GLIE-GT-RR (8T)` reaches `271,213.2` in `10.95s` uncached / `7.01s` cached (`2.61x` faster than `IMM 8T`), whereas single-heuristic `TwoHop-300 RR` drops `-504` to `-660` nodes.
  - **Seed-Conditioned 4-Hop Gate Swap (`+Swap`):** Conditioning `glie_gt_fast_marginal_rank` (`corr=0.99996` vs autograd) on `S \ {w}` raises `WikiTalk-tail1M` 10-seed mean by `+209.3` to **`77,540.9`** (exceeding `IMM 8T` `77,459.4` and `Structural+Swap` `77,401.4`), `Email-EuAll` `+79.6` to `12,085.0`, and `MathOverflow` `+18.7` to `9,875.9`.
  - **Trained vs. Untrained Parity Audit:** `Trained+Swap` and `RandomInit+Swap` select identical seeds in `10/10` runs across `MathOverflow`–`Email-EuAll` (and identical `9,930.52` across all 5 training seeds on `MathOverflow`; `271,213.2` vs `271,209.4` on `YouTube`), honestly demonstrating that Eq. (1)'s 4-hop reachability gate and multi-source RR pool drive static WC large-graph quality rather than trained readout weights, whereas trained weights remain key for Adaptive batch stopping, staged Constant-IC Hybrid (`462.4` vs `417.0` CELF), `Config F` decay, and T4 GPU batch throughput.
- **Same-VM Tesla T4 GPU Crossover (`results/cuda_gpu_timings_v2.json`):** On Colab Tesla T4 alongside Linux `C++ IMM` & `CELF`, `GLIE-GT-Lite (Adapt)` finishes in **`1.61s`** (`Email-Enron`) vs `C++ IMM` `11.28s` (**`7.0x` speedup**) and **`3.89s`** (`soc-Epinions1`) vs `IMM` `7.03s` (`1.81x`).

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
├── app.py                              # Interactive Streamlit UI (Adaptive-Block, Hybrid, Lite, live vs historical provenance)
├── requirements.txt                    # Python dependencies
├── tests/
│   ├── test_diffusion.py               # Live-edge world & fixed-world greedy invariants
│   └── test_temporal_correctness.py    # 14 causality, eligibility, tie-safe split, cache regression, seed-cond marginal & trust tests (17/17)
├── checkpoints/                        # glie, glie_gt, glie_orig, glie_gt_lite, glie_gt_lite_rr, distilled, mem_f, 5-seed Lite/MemF
├── src/
│   ├── cpp_imm/{imm_solver.cpp,rr_solver.cpp} # Native C++17 (-O3) IMM & zero-copy parallel CSR RR coverage solver
│   ├── rr_native.py                    # Zero-copy ctypes bridge for parallel C++ CSR RR, IMM, CELF, & paired IC eval
│   ├── large_network_rr_benchmark.py   # 5 massive graphs (MathOverflow..YouTube 1.13M) GLIE-GT-RR vs Structural-RR suite
│   ├── colab_gpu_benchmark.py          # Same-VM Colab Tesla T4 GPU vs Linux CPU C++ IMM / CELF runner
│   ├── models.py                       # CSR propagation, GLIE-GT, GLIE-GT-Lite, zero-mask ranking, Config F, Adaptive/Hybrid/RR
│   ├── data_loader.py                  # 13+ SNAP datasets & 7-family diverse synthetic graph generators
│   ├── factorial_verdict.py            # Per-cell, interaction, CI95, Holm-Bonferroni & min..max retention evaluator
│   ├── convincing_benchmarks.py        # 10-rep median/IQR + isolated subprocess OS Peak RSS (`ru_maxrss`)
│   ├── master_revision_suite.py        # Clean-commit (`"dirty": false`) master benchmark suite runner
│   ├── build_all_artifacts.py          # Single-source LaTeX, figures, report, slides & demo_summary generator
│   └── quick_reproduce.py              # <2 min smoke check, unit tests & sample results table
├── results/
│   ├── PAPER_RUN_ID.txt                # Active single-source run (20261213_154500Z_master_conference_revision)
│   ├── cuda_gpu_timings_v2.json        # Matched same-VM Tesla T4 GPU vs CPU IMM/CELF results
│   ├── large_network_rr_benchmark.json # 5 massive networks (10/5 seeds, 6-arm controls, all per-run seeds preserved)
│   ├── preregistered_unseen_hypotheses.json
│   └── runs/20261213_154500Z_master_conference_revision/
└── paper/
    ├── main.tex / main.pdf             # 15-page IEEEtran PDF (9 pp main + 6 pp Appendices A–C, 0 Overfull hbox)
    ├── generated_tables.tex / tables/  # Stamped single-source macros & LaTeX tables (incl. tab_large_network_rr, tab_external_and_gpu)
    ├── figures/                        # Vector PDF & PNG plots (incl. large_network_rr_comparison, adaptive_hybrid_lite, pareto)
    └── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source archive
```

---

## Quick Reproduction & Verification

```bash
# 1. Run full automated unit test suite (15 tests covering diffusion, causality, Adaptive/Hybrid/RR, Zero-Mask)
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
