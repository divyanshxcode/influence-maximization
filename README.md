# Dynamic Influence Maximization in Social Networks using GNNs (`GLIE`) and Sparse Graph Transformers (`GLIE-GT`)

**DTU/CSE/BTP/GP067** — Divyansh Singh, Garvit Gandhi, Kartikey Jindal  
**Supervisor:** Dr. Sanjay Kumar, Department of Computer Science & Engineering, Delhi Technological University (DTU)

This repository implements **Block-Greedy Sparse Edge-Conditioned Graph Transformers (`GLIE-GT`)** for static and prospective influence maximization, anchored by a **controlled $2 \times 2$ factorial evaluation (`NoMem` vs. `Mem` $\times$ `b=1` vs. `b=4`)**, matched idle 1-thread CPU & native `C++17 (-O3)` IMM baselines, fixed-world CELF verification, mechanistic hop/bridge diagnostics, and a group-fair outreach extension on SNAP department labels.

> **Single-Source Reproducibility (`PAPER_RUN_ID`):** Every reported number, LaTeX table (`paper/tables/*.tex`), macro (`paper/generated_tables.tex`), figure (`paper/figures/`), Word report, PowerPoint deck, and Streamlit provenance summary (`results/demo_summary.json`) is generated automatically from immutable run artifacts pointed to by [`results/PAPER_RUN_ID.txt`](results/PAPER_RUN_ID.txt) plus [`results/factorial_2x2_verdict.json`](results/factorial_2x2_verdict.json) and [`results/three_changes_results.json`](results/three_changes_results.json).

---

## Key Verified Findings

### 1. Controlled $2\times 2$ Verdict: Memoryless Block Selection vs. Temporal Memory (`python -m src.factorial_verdict`)
Using frozen `glie_gt.pt` on idle single-thread Apple M4 CPU (`reps=3` median timings) with identical past windows, future simulations, and **untouched final evaluation periods**:
- **Detached Temporal Memory ($H_{t-1}$) Gives Unreliable Gains & Extra Cost:** Adds `5%–15%` runtime while yielding insignificant or zero effect on SocioPatterns High School (`+0.61, p=0.314` across 4 days; **`+0.00`** on untouched Day `4->5`) and Ask Ubuntu (`+1.06, p=0.844` in `2015`; **`+0.00`** in untouched `2016`), and negative effects on untouched `CollegeMsg W5` (`-4.78`) and `email-Eu-core W5` (`-3.65`), despite `+35.58` on isolated `sx-mathoverflow W5` (`-2.40` overall).
- **Block Selection (`NoMem, b=4`) Drives Consistent `2.3x–3.6x` Speedups:** Cuts idle 1-thread latency across all 5 temporal datasets (`2.33x–2.47x` at `k=5`, `3.59x–3.63x` at `k=15`) and ties or exceeds `b=1` reach on untouched High School (`239.51` in `0.10s` vs `CELF 0.34s`), untouched Ask Ubuntu `2016` (`200.20`, `+16.39` over `Degree`), untouched `CollegeMsg W5` (`186.27`), and untouched `email-Eu-core W5` (`249.25 vs 239.91`).
- **Candid Classical Baselines:** `CELF (Fixed-World)` runs faster on 1-thread Ask Ubuntu (`0.38s` vs `0.64s`) and leads 4-day High School (`255.44 vs 250.69`), while prefix `Degree` leads `CollegeMsg` (`234.30`/`197.15`), `email-Eu-core W5` (`251.43`), and `sx-mathoverflow` (`1861.71`).

### 2. Strictly Causal Prospective Dynamic IM (`20261211_170637Z_full_conference_suite`, `k = 15`/window)
All dynamic policies observe **only** prefix history $W_1 \dots W_t$ and vertices seen by cutoff $t_{\mathrm{cut}}$, and are scored **strictly** on future events ($> t_{\mathrm{cut}}$) under both `equal_events` and `equal_duration` windows:

| Windowing | Dataset | `Static-Freeze` (Inact %) | `Degree` | `CELF` (Fixed-World) | `GLIE` (Adapted) | `GLIE-GT` (Reset $H_{t-1}$) | `GLIE-GT` (Mem $H_{t-1}$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Equal Events | `CollegeMsg` | 192.73 (11.7%) | 229.21 (8.3%) | **233.74** (6.7%) | 231.90 (8.3%) | 228.47 (8.3%) | 228.28 (8.3%) |
| Equal Events | `email-Eu-core` | 239.35 (0.0%) | 244.24 (0.0%) | 243.86 (0.0%) | 247.09 (0.0%) | 246.68 (0.0%) | **247.93** (0.0%) |
| Equal Events | `sx-mathoverflow` | 1388.18 (10.0%) | **1873.53** (0.0%) | 1744.84 (3.3%) | 1849.62 (0.0%) | 1843.64 (0.0%) | 1846.85 (0.0%) |
| Equal Duration | `CollegeMsg` | 119.83 (33.3%) | 138.91 (23.3%) | 135.03 (21.7%) | 139.48 (25.0%) | **140.51** (25.0%) | 137.29 (25.0%) |
| Equal Duration | `email-Eu-core` | **224.08** (1.7%) | 218.01 (1.7%) | 220.44 (1.7%) | 221.72 (1.7%) | 220.41 (3.3%) | 218.99 (3.3%) |
| Equal Duration | `sx-mathoverflow` | 1496.73 (13.3%) | **1780.81** (3.3%) | 1614.87 (5.0%) | 1738.73 (1.7%) | 1739.15 (1.7%) | 1740.42 (1.7%) |

### 2. Matched Single-Thread M4 CPU Static Benchmarks (`k = 20`, 10,000 Shared Live-Edge Worlds)
- **Pareto Trade-Off (`b = 1 -> b = 4`):** On `ego-Facebook`, moving from block size $b=1$ to $b=4$ cuts 1-thread CPU selection time from **31.30s -> 8.00s** (total 31.66s -> 8.36s; multi-thread historical 13.45s -> 3.42s) while preserving `10K`-world spread (`1186.28` vs `1186.01`).
- **Fixed-World CELF & C++ IMM:** Vectorized `CELF (Fixed-World)` (`1204.41`, `454.97`, `488.15`, `357.57` across the 4 static WC graphs in `1.31s–3.69s`) and compiled `IMM (C++ -O3)` (`0.10s–0.63s`, `1205.17` on `ego-Facebook`) beat single-thread `GLIE-GT` on 3 of 4 WC graphs, while `GLIE-Adapted (CELF)` tops `CA-HepTh` (`494.85`) and `CA-GrQc` (`362.13`) and `GLIE-Orig (CELF)` reaches `1203.68` on `ego-Facebook`.
- **Cross-Regime (`2,000` Shared Worlds):** `GLIE-GT (b=1)` leads `CA-GrQc (Constant-IC p=0.10)` by **+42.30 nodes** (`458.73` vs Fixed-World `CELF` `416.43`), whereas `CELF (Fixed-World)` wins both Linear Threshold tasks (`470.46` vs `454.60` on `CA-GrQc`; `406.84` vs `394.40` on `CollegeMsg-T1`).
- **Diagnostics & Fairness (`email-Eu-core` Departments):**
  - **Hop Radius:** `30.7%` (`ego-Facebook` WC) and `19.2%` (`CA-GrQc` Const-`0.10`) of real IC activations happen at hop $>4$; a 6-hop gate lifts `ego-Facebook` to `1204.41`, while a 2-hop gate drops `CA-GrQc Const-0.10` by `-28.29` nodes.
  - **Cut-Bridge Validation (`nx.bridges`):** Degree-matched non-leaf cut bridges earn higher attention on `CA-HepTh` (`2.171` vs `1.651`) and `CA-GrQc` (`2.820` vs `1.464`), while `ego-Facebook` has `0` non-leaf cut bridges; muting bridge attention flips `0–1` seeds.
  - **Group Fairness (`email-Eu-core-department-labels`):** `Fair-Maximin` lifts the least-served department activation fraction to **`0.3297`** (halving disparity to **`0.0349`** from `GLIE-GT`'s `0.0639`, total reach `335.06` vs `349.88`).
  - **Three Sequential Refinements (`results/three_changes_results.json`, `python -m src.three_changes_experiment`):**
    1. **Block Size $b=2$ at $k=5$ (Zero Retraining):** Cuts rounds $5\to 3$ (`1.59x–1.66x` faster), matching `b=1` spread across static graphs (`934.12` on `ego-Facebook`) and boosting `CollegeMsg` prospective spread (`121.74` vs `114.78`).
    2. **Tomorrow-Target Training (`G_t -> G_{t+1}`):** Lower held-out next-period MAE (`2.325 -> 2.217`) and prospective `b=2, k=15` gains on `CollegeMsg` (`+5.06` eq-events, `+4.46` eq-duration, `+13.49` at `k=5` eq-duration) and `sx-mathoverflow` (`+8.53` eq-events).
    3. **Offline Class-A vs Class-B Marginal Contrast:** Lifts held-out cross-cluster preference accuracy (`97.3% -> 98.7%`) and lifts `equal_duration k=15, b=2` prospective reach across all 3 SNAP streams (`+3.36` `CollegeMsg`, `+2.52` `email-Eu-core`, `+2.90` `sx-mathoverflow`) with zero inference simulation overhead.

---

## Repository Structure

```text
├── app.py                              # Interactive Streamlit UI (live vs historical provenance, WC/Const-IC/LT, b in {1,2,4})
├── requirements.txt                    # Python dependencies
├── tests/
│   ├── test_diffusion.py               # Live-edge world & fixed-world greedy invariants
│   └── test_temporal_correctness.py    # Strict prospective causality, global_id alignment, rescoring & manifest checks
├── checkpoints/                        # Verified weights: glie.pt (33,537), glie_gt.pt (129,929), glie_orig.pt (27,073), s42/123/999, h2/h4/h6
├── src/
│   ├── cpp_imm/imm_solver.cpp          # Native C++17 (-O3) martingale IMM solver (auto-compiled by src/baselines.py)
│   ├── live_edges.py                   # Common random live-edge worlds for IC and LT
│   ├── prospective_dynamic.py          # Strictly causal prospective Regime A & Regime B evaluator
│   ├── convincing_benchmarks.py        # Matched 1-thread CPU, GLIE-Orig, 3-seed variance & k x b Pareto matrix
│   ├── model_diagnostics.py            # Hop cutoff/gate comparison, block overlap rescoring, causal bridges, win/loss, fairness
│   ├── run_manifest.py                 # Immutable run directories + SHA-256 + live param counter + PAPER_RUN_ID
│   ├── run_full_benchmark.py           # Full reproducible conference suite orchestrator
│   ├── build_all_artifacts.py          # Single-source generator -> paper/tables/, paper/figures/, report, slides, demo_summary
│   └── quick_reproduce.py              # <2 min smoke check, unit tests & sample results table
├── results/
│   ├── PAPER_RUN_ID.txt                # Active immutable run ID (20261211_170637Z_full_conference_suite)
│   └── runs/20261211_170637Z_full_conference_suite/  # All verified JSONs + manifest.json
└── paper/
    ├── main.tex / generated_tables.tex # 10-page IEEEtran source compiled cleanly via Tectonic
    ├── tables/                         # Auto-generated LaTeX tables
    ├── figures/                        # Vector PDF & PNG plots (pareto_latency_vs_spread, prospective, fairness, ...)
    └── GLIE_GT_Conference_Paper.zip    # Overleaf-ready source archive
```

---

## Quick Reproduction & Verification

```bash
# 1. Verify diffusion, temporal causality & manifest invariants (~0.4s)
python -m unittest discover -s tests -v

# 2. Run quick (<2 min) environment check + CA-GrQc & CollegeMsg smoke benchmark
python -m src.quick_reproduce

# 3. Rebuild all LaTeX tables, vector PDF/PNG figures, report, slides & demo summary from saved run
python -m src.build_all_artifacts

# 4. Run full end-to-end immutable conference benchmark suite (creates new results/runs/<id>/)
python -m src.run_full_benchmark

# 5. Launch interactive Streamlit dashboard (with live vs historical provenance banner)
streamlit run app.py

# 6. Compile IEEEtran conference PDF locally via Tectonic
cd paper && tectonic -X compile main.tex
```

For full architecture notes and handover history, see [`HANDOVER.md`](HANDOVER.md).
