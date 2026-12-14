# Adaptive Structural-RR v2

The training-free selector is in policy.py and stable.cpp. It uses the parent directory's C++ graph traversal and swap code, plus the local src/rr_native.py. It does not need neural weights. The comparison also runs the project's trained, random and analytical baselines and needs PyTorch and the saved Lite-RR checkpoint.

## Use in Python

From the v2 folder, use a SciPy CSR matrix with dense integer node IDs and edge activation probabilities. Pass an optional list of allowed IDs as eligible. For repeated calls supply the matching reverse matrix as the second argument.

```python
from policy import choose
nodes, seconds, diagnostics = choose(fwd, k=20, seed=101, threads=8)
```

The first call can include native compilation. Call policy.prepare() before measuring performance. A C++17 compiler and the Python environment from the main project are required. Use the original ID mapping when reporting results from a relabeled graph.

## Decision rules fixed before evaluation

1. Compute the weighted two-hop scores and compare the score near rank 5k (at least 100) with rank k. Below a ratio of 0.25 use 100 candidates, below 0.70 use 300, otherwise use 600. A flat ranking leaves more plausible candidates. Clip to available users and allow at least k when feasible. Fill half by two-hop score, a quarter by weighted degree and the remainder by reverse PageRank, without duplicates.
2. Start at 6,000 reverse reachability samples. Add batches of 4,000 up to 22,000. At each checkpoint score both the previous and new selection on the expanded bank. Stop after two consecutive checks retaining at least 65% of the selected IDs and changing covered sample count by at most 0.3% relative to current coverage. This is a speed heuristic, with no approximation guarantee. The history records sample count, current coverage, previous set coverage, overlap and consecutive passes.
3. Search up to two improving one-for-one exchanges on those same samples. Each needs at least two additional covered samples. If an exchange is proposed, compare the final proposal to the initial set in 96 fresh paired IC simulations, using selection seed plus 9,000,007. Keep it only if mean extra reach minus 1.645 standard errors is positive. Otherwise return the initial set. This is a screening rule, not a guarantee of true improvement.
4. Report generalization on 1,000 other IC worlds, seed 735123, shared across methods. The bit-parallel evaluator uses exactly the existing edge coin function. Check its outputs with evaluate.py. Evaluation time is excluded from selection.

## Reproduce

Extract the complete Adaptive Structural-RR folder beside BTP_Phase1_Package. From v2 use the following in a fresh copy with an empty results directory for new timings. Existing decisions are reused for resuming, so never mix settings in one results directory.

```sh
PY="../../BTP_Phase1_Package/.venv_mac/bin/python"
"$PY" -m unittest -v test_policy
"$PY" evaluate.py
"$PY" compare.py YouTube MathOverflow AskUbuntu WikiTalk-tail1M Email-EuAll
"$PY" report.py
"$PY" paired_times.py
```

The setup uses the project's cached weighted-cascade graphs, k=20, eight CPU threads for sampling and one PyTorch thread. Every method is timed separately. Each timed selection includes score and candidate preparation, with graph loading, compilation, checkpoint loading and final evaluation excluded. This differs from the older prepared-shortlist benchmark. Method order rotates by three per round. YouTube uses selection seeds 101–120, other graphs use 101–110. The neural baseline uses glie_gt_lite_rr.pt, and the untrained baseline uses one fixed initialization (777). The 4Hop methods are the project's current training-free analytical versions. The swap baselines use two rounds and 60 simulations per comparison. The new policy needs no training. V1 refers to the preceding Adaptive Structural-RR model, Structural to the original 300-candidate RR method.

## Data files

- comparison.csv reports median and quartile timing and paired 95% t intervals for V2 minus each method over selection seeds. Intervals condition on a common evaluation bank. They are exploratory and unadjusted for multiple comparisons.
- paired_times.csv uses individual within-round time ratios. A value above one favors V2. First and second halves are separate because workload changed.
- runs.csv records per-selection reach and timing. diagnostics.json separates initial, proposed and verified mean reach. Each graph's run files include dense and original IDs and exact sampling details. Each row of worlds.npy corresponds to a sorted seed set in order.json and each column to one simulation world.
- Switching between candidate counts depends on the graph and k, so a graph normally retains one pool size across selection seeds. The sample budget and swap decision can vary per selection. Evidence on one network should not be generalized without further tests.

## Follow-up and export tools

Run paired_times.py and tables.py after report.py. Running check_pools.py measures pool decisions at budgets 5, 10, 20, 50, 100 without evaluating spread at those other budgets. Running followup.py repeats the separate Email-EuAll experiment with fresh selection seeds 301–320, a different evaluation seed of 935187, and the same 1,000-trial protocol. The 40,000 limit is an optional setting, not part of the main V2 benchmark. Use choose(fwd, cap=40000) to enable it. The C++ sampler still stops after two stable checks. This follow-up was chosen after inspecting the main results.

The training-free policy uses the installed project's dependencies and parent directory sources. The archive includes source and outputs, not cached graphs, the Python environment or the trained checkpoint. For this experiment the local src snapshot includes the project's four-hop code. Recreating the trained comparison requires the same checkpoint from the original package.
