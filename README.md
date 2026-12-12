# Adaptive Block-Greedy Graph Transformers for Dynamic Influence Maximization (`GLIE-GT`)

**DTU/CSE/BTP/GP067** — Divyansh Singh, Garvit Gandhi, Kartikey Jindal  
**Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, Delhi Technological University (DTU)

This repository implements **Adaptive Block-Greedy Sparse Edge-Conditioned Graph Transformers (`GLIE-GT`)** for static and dynamic influence maximization, backed by a **Holm-Bonferroni corrected $2\times 2$ factorial audit**, **CSR-accelerated neural inference (`7.24x` sparse op speedup)**, **`GLIE-GT Hybrid` neural-CELF filtering**, **`GLIE-GT-Lite` (`24,665` params) distillation**, **Temporal Memory `A–F` decomposition (`Config F` decay gate)**, **isolated subprocess OS Peak RSS (`ru_maxrss`) telemetry**, and a **pre-registered one-shot evaluation** on three newly acquired unseen SNAP networks.

> **100% Single-Source Reproducibility (`PAPER_RUN_ID`):** Every reported LaTeX table (`paper/tables/*.tex`), macro (`paper/generated_tables.tex`), figure (`paper/figures/`), Word report, PowerPoint deck, and Streamlit provenance summary (`results/demo_summary.json`) derives deterministically from the single immutable directory [`results/runs/20261212_085103Z_master_conference_revision`](results/runs/20261212_085103Z_master_conference_revision) referenced by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt).

---

## Key Verified Findings (`20261212_085103Z_master_conference_revision`)

### 1. Overlap-Aware Adaptive Block Selection, `GLIE-GT Hybrid`, & `GLIE-GT-Lite`
- **Curing Worst-Case Fixed-Block Spread Collapse:** While fixed `b=4` achieves `2.26x–3.94x` speedups, individual clustered windows fail (`CollegeMsg W2`: `84.8%` at `b=4`, `77.7%` at `b=8`). Our **Adaptive Block Decoder (`adaptive_block=True`, overlap threshold `0.25`, confidence `0.85`)** shrinks step block size $b_t \in \{1..8\}$ dynamically when candidate neighborhoods overlap—recovering **`CollegeMsg W2` to `93.4%`** (`[2,5,7,1]`), hitting **`100.0%–101.8%`** on `CollegeMsg W3` and `email-Eu-core`, holding exact `100.0%` parity on `ego-Facebook` (`1186.28` in `11.73s` vs `b=1 24.16s`), and achieving **`+87.34` higher reach than `b=1`** (`4058.33` vs `3970.99`) at **`2.65x` speedup** on unseen `110.3K`-node `wiki-talk-temporal`.
- **`GLIE-GT Hybrid` Beats Naive Degree Filtering:** Selecting top-`100` vertices via one sparse GLIE-GT gradient pass before Fixed-World CELF avoids cluster collapse (`1181.63–1182.28` vs `Deg-100+CELF 1091.63` on `ego-Facebook`; `357.57–359.12` vs `285.73` on `CA-GrQc`) in **`0.42s–1.14s`** on 1-thread M4 CPU (faster than standalone CELF on `ego-Facebook`, `CA-HepTh`, and `CA-GrQc`).
- **`GLIE-GT-Lite` (`24,665` params) & Distillation:** Cuts parameters `5.3x`, runs **`2.52x–3.95x` faster** than full `Adaptive` (`0.41s–4.44s`), retains `97.8%–103.6%` spread (`1193.65` on `ego-Facebook`), and trims OS Peak RSS by `31%` (`1,790.5 MB` vs `2,613.8 MB`).

### 2. Pre-Registered One-Shot Frozen Generalization on Unseen SNAP Networks
Checkpoints (`sha256` locked) and hypotheses (`results/preregistered_unseen_hypotheses.json`) were frozen **before** running a single pass on three unseen networks:

| Dataset | Setting | `Degree` | `CELF (FW)` | `IMM (C++ -O3)` | `GLIE-GT (b=1)` | `GLIE-GT (Adapt)` | `Lite (Adapt)` | `GLIE-GT Hybrid` | `Mem-F` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`p2p-Gnutella08`** (`6.3K N`) | Static WC (`k=20`) | 591.00 (`0.01s`) | 735.54 (`0.76s`) | 734.71 (`0.04s`) | 728.97 (`6.12s`) | 727.19 (`1.27s`) | 714.20 (`0.49s`) | **735.83** (`0.59s`) | -- |
| **`soc-sign-bitcoinotc`** (`5.6K N`) | Signed Trust (`k=15`) | 38.07 (`0.01s`) | 37.27 (`0.21s`) | **38.16** (`0.02s`) | 37.88 (`2.73s`) | 36.57 (`0.84s`) | 37.20 (`0.36s`) | 37.63 (`0.18s`) | 37.72 (`0.99s`) |
| **`wiki-talk-temporal`** (`110.3K N`) | 250K Tail (`k=15`) | 3382.41 (`0.06s`) | 4064.85 (`1.08s`) | **4126.69** (`0.05s`) | 3970.99 (`39.26s`) | 4058.33 (`14.82s`) | 3908.08 (`4.27s`) | 4097.47 (`1.39s`) | 4043.74 (`14.64s`) |

### 3. Corrected $2\times 2$ Factorial, Temporal Memory `A–F`, & Controlled 5-Seed Study
- **Corrected $2\times 2$ Contrasts (`src/factorial_verdict.py`):** Per-cell tests with 95% CIs and Holm-Bonferroni correction (`p_holm`) show strong memory-block interactions on retrospective windows (`CollegeMsg W5`: `Mem(b=1)=-13.23`, `Mem(b=4)=+3.67`, interaction `+16.91`; `email-Eu-core W5`: `b=1:+2.26`, `b=4:-9.55`), and zero difference (`+0.00`) on retrospective High School Day `4->5` and Ask Ubuntu `2016 tail`.
- **Memory Decomposition `A–F` & `Config F` Decay Gate (`130,314` params):** Isolating `GraphOnly (A)`, `+PrevDeg (B)`, `+PrevSeeds (C)`, `+PrevHidden (D)`, `AllFixed (E)`, and `LearnedDecayGate (F)` shows `Config F` lifts `CollegeMsg` by **`+10.78`** over `A` and flips `sx-mathoverflow` from `-6.37` (`E`) to `+1.41`.
- **Controlled 5-Seed Objective Study:** Training with identical datasets/epochs (`35`) across 5 seeds (`{42,123,456,789,999}`) halves static MAE seed variance (`0.0252 -> 0.0105`), while synthetic held-out future MAE remains similar (`1.937` vs `1.995`).
- **True OS Peak RSS (`ru_maxrss`) & Classical Baselines:** Isolated subprocess Peak RSS reveals PyTorch transformer attention uses `1.80–2.61 GB` on `Wiki-Vote`/`ego-Facebook`, vs `1.27–1.79 GB` (`Lite`), `472–1,077 MB` (`Hybrid`), and `85–213 MB` (`C++ IMM`/`CELF`). Compiled `C++ IMM` remains fastest on single-thread Weighted Cascade (`0.02s–0.40s`), whereas `GLIE-GT (b=1)` excels under zero-shot `Constant-IC (p=0.10)` (`458.73` vs CELF `416.43` on `CA-GrQc`).

---

## Repository Structure

```text
├── app.py                              # Interactive Streamlit UI (Adaptive-Block, Hybrid, Lite, live vs historical provenance)
├── requirements.txt                    # Python dependencies
├── tests/
│   ├── test_diffusion.py               # Live-edge world & fixed-world greedy invariants
│   └── test_temporal_correctness.py    # 10+ causality, Holm-Bonferroni, Adaptive/Hybrid/Lite, Memory A-F, & trust-exclusion tests (13/13)
├── checkpoints/                        # Frozen weights: glie, glie_gt, glie_orig, glie_gt_lite, glie_gt_lite_distilled, glie_gt_mem_f, s42/123/999, h2/h4/h6
├── src/
│   ├── cpp_imm/imm_solver.cpp          # Native C++17 (-O3) martingale IMM solver
│   ├── models.py                       # CSR sparse propagation (7.24x), GLIE-GT, GLIE-GT-Lite, Config F decay_gate, Adaptive-Block & Hybrid decoders
│   ├── data_loader.py                  # 13 SNAP & empirical datasets (incl. Gnutella08, Bitcoin OTC, wiki-talk-temporal)
│   ├── factorial_verdict.py            # Per-cell, interaction, CI95, Holm-Bonferroni & min..max retention evaluator
│   ├── convincing_benchmarks.py        # 10-rep median/IQR + isolated subprocess OS Peak RSS (`ru_maxrss`)
│   ├── master_revision_suite.py        # Single-source master benchmark & pre-registered unseen suite runner
│   ├── build_all_artifacts.py          # Single-source LaTeX, figures, report, slides & demo_summary generator
│   └── quick_reproduce.py              # <2 min smoke check, unit tests & sample results table
├── results/
│   ├── PAPER_RUN_ID.txt                # Active single-source run (20261212_085103Z_master_conference_revision)
│   ├── preregistered_unseen_hypotheses.json
│   └── runs/20261212_085103Z_master_conference_revision/
└── paper/
    ├── main.tex / main.pdf             # Focused Adaptive Block-Greedy IEEEtran manuscript + Supplementary Appendix (14 pages, 0 Overfull hbox)
    ├── generated_tables.tex / tables/  # Stamped single-source macros & LaTeX tables
    ├── figures/                        # Vector PDF & PNG plots (incl. adaptive_hybrid_lite, memory_af_and_unseen, pareto)
    └── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source archive
```

---

## Quick Reproduction & Verification

```bash
# 1. Run full automated unit test suite (13 tests covering diffusion, causality, Adaptive/Hybrid/Lite, Holm, Memory A-F, Bitcoin OTC)
python -m unittest discover -s tests -v

# 2. Quick (<2 min) smoke check & environment verification
python -m src.quick_reproduce

# 3. Rebuild ALL LaTeX tables, vector PDF/PNG figures, Word report, PPTX slides & demo_summary.json from PAPER_RUN_ID
python -m src.build_all_artifacts

# 4. Run full master revision benchmark suite (creates new immutable results/runs/<id>/)
python -m src.master_revision_suite

# 5. Launch interactive Streamlit dashboard
streamlit run app.py

# 6. Compile IEEEtran conference PDF cleanly via Tectonic
cd paper && tectonic -X compile main.tex
```

For full architecture details and change log, see [`HANDOVER.md`](HANDOVER.md).
