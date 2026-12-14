Large network comparison | GP067

Open Large-Networks.html in a browser to switch networks and sort by time or mean spread. All charts are offline. comparison.csv has all methods with source node IDs. Each main paired.csv contains raw counts in the indicated method order for 1,000 independent evaluation trials. One row is one shared random graph.

Network construction
Use every row of sx-mathoverflow.txt and sx-askubuntu.txt.gz, and the final one million rows in file order of wiki-talk-temporal.txt. This is a slice of Wiki Talk, not the full graph and not necessarily its most recent events. Aggregate all times, drop self-loops, deduplicate ordered pairs, and keep all endpoints of those edges. No ranking or top-degree subsampling is used. Edges follow file order from the first column to the second. This is simulated influence under a chosen edge model, not observed message delivery. No temporal memory, training or future prediction is used here.

Selection
Budget 20. Random uses seed 42. Degree is weighted out-degree, PageRank is computed on the reversed graph. CELF uses the top 300 candidates ranked by weighted two-hop reach and 100 fixed worlds. Hybrid50 and Hybrid100 use a single distilled Lite gradient ranking followed by CELF on those shortlists with the same 100 selection worlds. IMM and IMMcpp use the Python and compiled C++ implementations, respectively, with epsilon 0.25 and a 10,000 RR sample limit. The cap may truncate theoretical sampling requirements. C++ includes graph serialization and process launch. All method-specific preprocessing is timed. The two IMM generators differ.
GLIE-GT uses glie_gt.pt with block size 1 and eight candidates verified each round. On Ask Ubuntu and Wiki Talk those eight are processed in groups of two for memory. Lite4 uses glie_gt_lite_distilled.pt, block 4 and four verified candidates. Checkpoint SHA-256 values appear in run logs.

Evaluation
Each method returns exactly 20 unique seeds. Independent Cascade probabilities are 1/target indegree clipped to [0.01,0.50]. The held-out evaluation RNG seed is 23319. Per graph, all methods see the same 1,000 worlds. The interval is the paired mean reach difference vs CELF plus or minus 1.96 times the sample standard deviation of differences divided by sqrt(1000). It measures simulation error conditional on these seed sets. It does not measure training, selection, dataset or timing variability. No multiple-comparison adjustment. Speedup is CELF time divided by method time. These are exploratory runs on previously used network sources, not unseen-network validation.

Execution
One selection measurement per method on CPU, one PyTorch thread. Parallel jobs overlapped, so times reflect load. Overlap and execution order vary. Dataset parsing, shared graph construction, weight loading and evaluation are excluded. Logs include cumulative process peak RSS on macOS, not per-algorithm memory. For publication use isolated repeated timings, additional budgets, multiple selection seeds, and uncapped or sensitivity-checked comparators when practical.

To repeat sequentially, leave this directory under Ripple Live/Benchmark tests and run bash reproduce.sh from this directory. It uses the installed project environment, data, checkpoint files, compiled solver and src. Results go to a new repeat directory. Allow substantial time and several GB of memory.

Additional public data
Email EU-All https://snap.stanford.edu/data/email-EuAll.html
Downloaded https://snap.stanford.edu/data/email-EuAll.txt.gz . Use all 265,214 IDs, including endpoints that become isolated. Drop self-links and deduplicate. This is separate from the email-Eu-core-temporal dataset. On the first four graphs verification batches of eight were split into groups of two on all graphs except MathOverflow.

YouTube https://snap.stanford.edu/data/com-Youtube.html
Downloaded https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz . Every edge in the published connected component is included. Store both directions, each with its own activation chance, in compressed sparse row (CSR) form.

YouTube methods and timing
Full iterative GLIE-GT and Lite4 were not run on YouTube. They would require large intermediates at this scale. Instead both checkpoints rank the entire graph once at the empty seed mask. FullRank and LiteRank pick the top 20 directly. Hybrid50 and Hybrid100 take those shortlist sizes from the Lite model. FullHybrid100 uses the full checkpoint. Reported hybrid time includes ranking plus the compiled CELF step. Each shortlist used the same compiled fixed-world CELF routine as CELF-300, with identical sampling seeds. Sparse matrix methods implement Degree and reverse PageRank, with tolerance 1e-7 in L1 for PageRank. IMMcpp includes text graph preparation and uses the project's C++ solver. RNG implementation and kernels differ from those of the smaller graphs. Compare each against baselines on the same network. The time spent on the shared CSR input and probabilities is excluded.

Memory reduction
At a zero seed mask, the network's spread gate is zero, so the derivative of the readout times this gate is zero. The derivative of the gate itself is propagated through the same number of diffusion hops using the outgoing probability matrix. The ranking computes the neural readout in destination blocks and applies that derivative directly. This shortcut is valid only at the empty mask. On a 1,000-node check both models agreed with the original autograd ranking within the numerical tolerance, with identical top 100 sets. The YouTube simulator was checked on a 70-node directed graph using the same random draws as a separate Python implementation. It matched 20 greedy choices and 300 paired counts. See validate.py, ranking.py and logs.

Equal shortlist comparison
The combined report has 11 configurations per graph. The main trial files contain 10 columns. The additional TwoHop100 counts are in the two-column *matched-paired.csv files. matched-paired.csv without a network prefix is YouTube. equal-shortlists.csv reports Hybrid100 minus TwoHop100. In comparison.csv the reference is always 300-candidate CELF. The extra baseline uses the same weighted two-hop shortlist as the CELF reference, restricted to 100 candidates. Paired simulation replay was verified by comparing every Hybrid100 evaluation count with the original run. Single timing runs had different concurrent loads. Do not treat near-ties as reliable runtime differences.

Source version note
The active project source changed during benchmarking. No project source or checkpoint was modified by this benchmark. The original single-ranking shortlist implementation has been pinned from d9a016496e3fa2e6d855f76d62bd2cb2a2f65046 for reproducibility. The Wiki Talk hybrid measurements were replaced by re-runs with that version (see check.log). The batch-size-one and fixed Lite4 selectors did not request candidate pruning, adaptive overlap or swap features. Results are for these configurations, not for newer experimental defaults. Checkpoint digests stayed the same.

Reproduction uses the stored compressed public input files and the project's three original input files. macOS, clang++, and the existing project environment are required. The pinned module snapshot is for this local test only. The project solver is compiled from the included C++ source for repeats. This script runs sequentially, so timing will differ. Source input hashes are in sources.sha256.
