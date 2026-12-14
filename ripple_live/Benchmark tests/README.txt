compare.py produced selection-test.csv on up to 400 highest incident-degree nodes, k=5.
full.py produced full-test.csv on all nodes, k=20.
From this directory run either script as
PYTHONPATH=.. ../../BTP_Phase1_Package/.venv_mac/bin/python -B compare.py
Results regenerate in outputs/ under this directory.
Default = original model, block 1, verify 8. Block4 = original, block 4, verify 8.
Lite4 = distilled Lite, block 4, verify 4. Hybrid and Hybrid100 = distilled Lite shortlist of 50 or 100 followed by CELF. CELF baseline uses up to 300 candidates. All CELF runs use 100 selection worlds, seed 42.
Selection time in milliseconds is the median of three calls in shuffled order. Model loading, shared graph creation and evaluation excluded. Single PyTorch thread. Some small and full runs overlapped on this machine. Use isolated repeats before publication.
Reach is the mean including seeds over 1,000 paired weighted-cascade worlds with seed 23319. The approximate 95% intervals are for paired reach differences from CELF conditional on selected seeds, with no multiple testing correction. Temporal data are aggregated. See ../engine.py for data processing. These tests do not establish superiority across budgets or networks.
