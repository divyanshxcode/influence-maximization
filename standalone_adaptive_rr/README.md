# Adaptive Structural-RR

This standalone extension uses the project's weighted-cascade CSR data. It requires no training, PyTorch model or network access. The original paper run, code, and demo are unchanged.

## How it works

1. Build the same shortlist as Structural-RR. Take 150 two-hop candidates, then 75 additional weighted-degree candidates and 75 additional reverse PageRank candidates, subject to availability.
2. Select 20 seeds with the existing candidate-restricted greedy RR algorithm (epsilon 0.25, max 40,000 samples). An RR sample represents a possible destination and the users who could reach it in a random diffusion outcome.
3. Reuse the existing sample lists. For each selected user, count the samples only that user covers. For each replacement, count its new destinations and how many of the old user's unique destinations it preserves. The exact change in sample coverage is new minus lost plus preserved.
4. Exchange the best pair only if the gain is at least two samples. Recompute coverage after each exchange and stop at two exchanges or when no pair qualifies. These are design defaults, not tuned values. The decision adapts to estimated coverage. There is no extra graph simulation during selection.
5. Evaluate with independent random worlds. Improving the selection sample does not guarantee better expected reach. Overlapping audiences, a restricted shortlist and noise can all affect results.

The native implementation lives in cpp_imm/refine.hpp and cpp_imm/rr_solver.cpp. The latter and rr_native.py are local versions of the project's solver and bindings. A C++17 compiler, Python, SciPy, NetworkX and NumPy are needed.

## Run

From this folder in Terminal, using the existing project environment on the Mac

```sh
PY="../BTP_Phase1_Package/.venv_mac/bin/python"
"$PY" -m unittest -v test_adaptive
g++ -O2 -std=c++17 -pthread test_refine.cpp -o check_refine && ./check_refine
"$PY" benchmark.py
"$PY" retime.py
"$PY" summarize.py
```

These commands regenerate the outputs in results/. Pass one or more graph names to benchmark.py and retime.py for a subset. The summary requires all five. When moving computers, delete any compiled rr_solver.so before running. The source zip omits binaries.

For a custom square SciPy CSR matrix with dense integer node IDs and activation probabilities as values, use the following from Python.

```python
from adaptive import adaptive_structural_rr
chosen, details = adaptive_structural_rr(fwd, k=20, threads=8, seed=42)
```

Set eligible to a list of allowed dense IDs if needed. For repeated calls, build the reverse CSR and shortlist once and use select as in benchmark.py. Rebuild both whenever weights, edges, node indexing or eligibility change.

## Reading the results

- results/comparison.csv gives all methods. results/runs.csv gives individual experiments. JSON files hold seed IDs, candidate lists, timings and diagnostics. Each .npy file holds the 1,000 paired reach values per row with alternating plain and adaptive rows for each seed. Timings in the network JSON files are first pass. The comparison uses the second timed pass, which checks identical selections and measures refinement separately.
- Data and references come from the adjacent BTP_Phase1_Package/data/cache_csr and results/runs/20261213_154500Z_master_conference_revision/large_network_rr_benchmark.json inside that package. Eight threads, k=20, selection seeds 42–51 (42–46 on YouTube), shared IC evaluation seed 31000. The five data sets use the project's clipped weighted-cascade probabilities.
- Plain Structural-RR and Adaptive Structural-RR were both evaluated again. The code checks the plain seed sets and spreads against the paper run. Other methods and their times come from that run. Timings vary with machine load. Adaptive times exclude one-time shortlist construction, graph loading, compilation and evaluation. The cached trained methods and structural methods reuse scores in the paper run. Random initialization used uncached scores. Do not infer speed differences due to training from these times.
- The approximate 95% paired t intervals describe variation over selection seeds on the same evaluation worlds. They are exploratory, unadjusted for multiple comparisons, and particularly uncertain with only five YouTube runs. A zero-width interval for unchanged selections only describes these runs. The results are simulated reach, not real message counts.
