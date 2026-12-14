# Adaptive Structural-RR results

Each cell shows average simulated reach / median selection seconds. Higher reach and lower time are preferable. Eight threads, 20 starting users, 1,000 simulation trials per selection. Numbers for other methods come from the saved paper run. These are separate timing sessions.

| Network | Adaptive | Structural-RR | Structural-RR+Swap | IMM | GLIE-GT-RR | GLIE-GT-RR+Swap | RandomInit-RR | RandomInit-RR+Swap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YouTube | **271,340.09 / 9.4715** | 271,278.66 / 7.2440 | 271,278.66 / 20.3126 | 271,280.84 / 18.2750 | 271,213.16 / 7.0073 | 271,213.16 / 28.0875 | 271,213.16 / 11.1034 | 271,209.38 / 31.9292 |
| MathOverflow | **9,868.48 / 0.1372** | 9,856.83 / 0.1322 | 9,876.22 / 0.4445 | 9,877.02 / 0.2317 | 9,857.25 / 0.1282 | 9,875.90 / 0.7198 | 9,857.25 / 0.2508 | 9,875.90 / 0.8322 |
| WikiTalk-tail1M | **77,331.55 / 0.0033** | 77,331.55 / 0.0117 | 77,401.41 / 0.8227 | 77,459.43 / 0.0076 | 77,331.55 / 0.0142 | 77,540.89 / 2.4051 | 77,331.55 / 0.5261 | 77,540.89 / 2.8960 |
| AskUbuntu | **42,560.97 / 0.1931** | 42,563.29 / 0.1566 | 42,573.01 / 1.0338 | 42,705.41 / 0.3464 | 42,540.03 / 0.1557 | 42,558.72 / 2.0838 | 42,540.03 / 0.6031 | 42,558.72 / 2.5322 |
| Email-EuAll | **12,022.99 / 0.0747** | 12,011.34 / 0.0596 | 12,087.41 / 0.2556 | 12,086.44 / 0.0859 | 12,005.41 / 0.0591 | 12,085.01 / 1.1955 | 12,005.41 / 0.5070 | 12,085.01 / 1.6472 |

## What the swaps changed

| Graph | Runs | Runs with swaps | Total swaps | Gain vs plain RR | Median check (ms) | One-time shortlist (s) |
|---|---:|---:|---:|---:|---:|---:|
| YouTube | 5 | 3 | 3 | +61.43 | 0.986 | 1.2531 |
| MathOverflow | 10 | 5 | 5 | +11.65 | 0.620 | 0.0260 |
| WikiTalk-tail1M | 10 | 0 | 0 | +0.00 | 0.064 | 0.1567 |
| AskUbuntu | 10 | 2 | 2 | -2.32 | 0.316 | 0.1327 |
| Email-EuAll | 10 | 7 | 9 | +11.66 | 0.208 | 0.0681 |

The swap check took under 1 ms at the median on each graph. Preparing the shortlist is separate. On YouTube, the mean advantage against plain Structural-RR was 61.43 nodes, about 0.023%. The paired 95% interval spans −22 to +145, so the result needs replication. MathOverflow showed a positive exploratory paired interval (+2.8 to +20.5). The new method fell below the previous simulation-based Structural+Swap mean on four networks.

For a stronger comparison, alternate methods in the same timing session and repeat on fresh selection seeds and evaluation worlds. Keep the two-sample acceptance threshold fixed before testing. See README.md for assumptions and CSV files under results for the full data.
