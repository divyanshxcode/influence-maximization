# Frozen-model tests on two new networks

The existing GLIE-GT checkpoint selected five people using only contacts already observed. Each method then started a new simulated campaign in the next period. For the school, all four successive school-day pairs were used. For Ask Ubuntu, the fixed test slice was calendar year 2015, using the eleven successive month pairs from January–February through November–December. Each period received equal weight in the summary.

| Test | GLIE-GT mean reach | Most distinct contacts | Fixed-world CELF |
|---|---:|---:|---:|
| School, next day | 246.34 | 239.71 | 255.44 |
| Ask Ubuntu, next month | 270.92 | 270.31 | 270.87 |

On the school data GLIE-GT reached 6.63 more students on average than degree ranking, and CELF reached 9.10 more than GLIE-GT. On Ask Ubuntu every method chose the same five accounts in five of the eleven decisions. The average reach gap between GLIE-GT and CELF was 0.05 people.

| Mean CPU decision time | GLIE-GT | Most distinct contacts | Fixed-world CELF |
|---|---:|---:|---:|
| School | 0.287 s | 0.00014 s | 0.337 s |
| Ask Ubuntu | 1.898 s | 0.00375 s | 0.452 s |

Each timing covers one observed decision per window and includes GLIE-GT's state maintenance. Shared history graph construction and future scoring are excluded. The experiments ran in parallel on one machine, so these are indicative timings. The environment used macOS on arm64 with Python 3.9.6, PyTorch 2.8.0 (one CPU thread per model run), NetworkX 3.2.1, NumPy 2.0.2 and SciPy 1.13.1.

## Interpretation and reproduction

- Only people present in the preceding school day or calendar month could be selected. The model received clipped weighted-cascade history graphs and carried its state forward for previously observed nodes. Its weights remained fixed. Degree counted distinct neighbors, outgoing on Ask Ubuntu. CELF used 150 fixed simulated worlds and a candidate pool capped at 250.
- During verification, each recorded contact offered a 10% transmission chance. Repeated contacts created repeated opportunities. School encounters were two-way, and Ask Ubuntu interactions ran from the author of the answer or comment to the post owner. Simultaneous events saw the same starting state. All three methods shared the same 256 random worlds per window. The count includes the original five people.
- The two settings measure simulated reach under this assumption. The data record interactions. There is no ground-truth record of an announcement spreading. The studies do not isolate the contribution of memory or establish performance on other years or transmission probabilities.
- Participants and events are documented in the [SocioPatterns high-school contact dataset](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/) and the [Stanford SNAP Ask Ubuntu temporal network](https://snap.stanford.edu/data/sx-askubuntu.html). The school data are credited to R. Mastrandrea, J. Fournet and A. Barrat (2015); the SNAP temporal dataset cites A. Paranjape, A. R. Benson and J. Leskovec (2017).

To reproduce, start in this folder with the project's macOS environment. Set PROJECT to the extracted BTP_Phase1_Package path. The two test scripts can run independently.

```sh
PROJECT="/Users/kartikey/Documents/coding/btech project/BTP_Phase1_Package"
curl -fsSL https://sociopatterns.org/assets/data/HighSchool2013_proximity_net.csv.gz -o school.gz
curl -fsSL https://snap.stanford.edu/data/sx-askubuntu.txt.gz -o ubuntu.gz
"$PROJECT/.venv_mac/bin/python" score.py
PYTHONPATH="$PROJECT" "$PROJECT/.venv_mac/bin/python" school.py school.gz "$PROJECT/checkpoints/glie_gt.pt" school-rerun.json
"$PROJECT/.venv_mac/bin/python" ubuntu.py --project "$PROJECT" --data ubuntu.gz --out ubuntu-rerun.json
```

window-results.csv gives the observed and tested periods, selected IDs, mean reach, times and selected people active in the future period. school.json and ubuntu.json retain the per-trial counts and SHA-256 checksums for the source data and model weights.
