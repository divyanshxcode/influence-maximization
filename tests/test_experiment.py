"""Smoke test of the full experiment pipeline on a synthetic graph

(no SNAP download needed). Verifies the results table, seed-result
bookkeeping, CSV/JSON persistence, and end-to-end reproducibility.
"""
from __future__ import annotations

import json

import networkx as nx
import numpy as np

from config import default_settings
from src.data_loader import relabel_compact
from src.experiment import run_experiment
from src.seed_selection import ALGORITHMS


def _synth_graph(n=150, seed=0):
    g = nx.barabasi_albert_graph(n, 3, seed=seed)
    dg = nx.DiGraph(g)
    dg.graph["directed"] = False
    return relabel_compact(dg)


def test_experiment_end_to_end(tmp_path, monkeypatch):
    settings = default_settings(dataset="wiki-vote",
                                seed_budgets=[5, 10],
                                mc_simulations=30,
                                greedy_mc_simulations=10,
                                subgraph_size=60)
    result = run_experiment(settings=settings, graph=_synth_graph())

    # one row per (algorithm, k)
    assert len(result.results_df) == len(ALGORITHMS) * len(settings.seed_budgets)
    assert set(result.results_df["algorithm"]) == set(ALGORITHMS)
    assert sorted(result.results_df["k"].unique()) == [5, 10]

    # sanity of every spread: seeds <= spread <= graph size
    for _, row in result.results_df.iterrows():
        assert row["mean_spread"] >= row["k"]
        assert row["mean_spread"] <= 60
        assert row["min_spread"] >= row["k"]
        assert row["max_spread"] <= 60
        assert len(row["seeds_working_ids"]) == row["k"]
        assert row["selection_time_s"] >= 0

    # greedy marginal gains recorded for both budgets
    for k in settings.seed_budgets:
        gr = result.seed_results["greedy"][k]
        assert len(gr.marginal_gains) == k

    # persistence: CSV + JSON valid and complete
    paths = result.save()
    import csv
    with open(paths["csv"]) as fh:
        rows = list(csv.DictReader(fh))
        assert len(rows) == len(result.results_df)
    with open(paths["json"]) as fh:
        payload = json.load(fh)
    assert payload["results"][0]["mean_spread"] > 0
    assert payload["settings"]["seed_budgets"] == [5, 10]
    assert payload["working_graph"]["mode"] == "subgraph"


def test_experiment_reproducible():
    settings = default_settings(dataset="ca-hepth",
                                seed_budgets=[5],
                                mc_simulations=20,
                                greedy_mc_simulations=8,
                                subgraph_size=50)
    g = _synth_graph(seed=1)
    r1 = run_experiment(settings=settings, graph=g)
    r2 = run_experiment(settings=settings, graph=g)
    a = r1.results_df.sort_values("algorithm").reset_index(drop=True)
    b = r2.results_df.sort_values("algorithm").reset_index(drop=True)
    assert np.allclose(a["mean_spread"], b["mean_spread"])
    assert (a["seeds_working_ids"] == b["seeds_working_ids"]).all()


def test_full_graph_mode_tags_results():
    settings = default_settings(dataset="wiki-vote",
                                seed_budgets=[5],
                                mc_simulations=10,
                                greedy_mc_simulations=5,
                                use_subgraph=False)
    result = run_experiment(settings=settings, graph=_synth_graph())
    assert set(result.results_df["graph_mode"]) == {"full"}
    assert result.results_df["graph_nodes"].iloc[0] == 150


def test_sweep_matches_full_experiment_for_greedy():
    """run_sweep's greedy prefixes must equal per-k greedy runs exactly."""
    from src.experiment import run_sweep
    settings = default_settings(dataset="wiki-vote",
                                seed_budgets=[5, 10],
                                mc_simulations=20,
                                greedy_mc_simulations=8,
                                subgraph_size=60)
    g = _synth_graph(seed=2)
    full = run_experiment(settings=settings, graph=g)
    sweep = run_sweep(settings=settings, graph=g)
    f = full.results_df[full.results_df.algorithm == "greedy"].sort_values("k")
    s = sweep.results_df[sweep.results_df.algorithm == "greedy"].sort_values("k")
    assert np.allclose(f["mean_spread"].values, s["mean_spread"].values)
    assert (f["seeds_working_ids"] == s["seeds_working_ids"]).all()
    assert (f["std_spread"].values == s["std_spread"].values).all()
