"""Reproduce the corrected k=20 baseline comparisons reported in the manuscript."""
import json

import numpy as np
import torch

from src.baselines import celf_seeds
from src.data_loader import assign_constant_cascade_probs, load_dynamic_snapshots, load_static_graph
from src.evaluate import DEVICE, RESULTS_DIR, load_trained_models
from src.extensions import run_high_mc_statistical_tests
from src.ic_simulator import FastICGraph, FastLTGraph
from src.live_edges import paired_spreads
from src.models import neural_adaptive_select


def write_results(name, values):
    directory = RESULTS_DIR / "review"
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(json.dumps(values, indent=2), encoding="utf-8")


def main():
    torch.set_num_threads(1)
    write_results("paired-static-results.json", run_high_mc_statistical_tests())
    corrected = {}
    for name in ("ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"):
        graph = load_static_graph(name)
        seeds, elapsed, stats = celf_seeds(graph, 20, mc_sims=150, seed=42, candidate_limit=250)
        sim = FastICGraph(graph)
        means = [float(paired_spreads(sim, [seeds], 1000, seed)[0]) for seed in range(1000, 1010)]
        corrected[name] = dict(seeds=seeds, runtime_sec=elapsed, block_means=means,
                               mean_10k=float(np.mean(means)), **stats)
    write_results("corrected-celf.json", corrected)

    _, transformer, _ = load_trained_models()
    comparisons = {}
    graphs = {"CA-GrQc": load_static_graph("CA-GrQc"),
              "CollegeMsg-T1": load_dynamic_snapshots("CollegeMsg")[0][1]}
    for name, graph in graphs.items():
        for regime in ("LT", "Constant-IC"):
            if regime == "LT":
                sim = FastLTGraph(graph)
                trials, pool = 200, 300
            else:
                graph = assign_constant_cascade_probs(graph.copy(), 0.1)
                sim = FastICGraph(graph)
                trials, pool = 100, 200
            celf, t1, _ = celf_seeds(graph, 20, trials, 42, pool, sim)
            neural, t2, _ = neural_adaptive_select(transformer, graph, 20, top_m_verify=8, device=str(DEVICE))
            seeds = [celf, neural]
            blocks = np.array([paired_spreads(sim, seeds, 400, seed) for seed in range(100, 105)])
            comparisons[f"{name} {regime}"] = dict(
                methods=["fixed-world CELF", "GLIE-GT"], seeds=seeds, selection_seconds=[t1, t2],
                block_means=blocks.tolist(), mean=blocks.mean(0).tolist(), std=blocks.std(0).tolist(),
            )
    write_results("paired-cross-regime.json", comparisons)


if __name__ == "__main__":
    main()
