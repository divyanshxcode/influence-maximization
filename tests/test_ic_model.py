"""Tests for the Independent Cascade simulator.

Covers the 10 required scenarios plus the structural invariants:
activated nodes never deactivate, each node activates at most once, the
process terminates, spread >= #seeds, and spread <= #nodes.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.data_loader import relabel_compact
from src.ic_model import IndependentCascade


def make_di(edges, n_isolated=0):
    """Directed graph relabeled to 0..n-1, with optional isolated nodes."""
    g = nx.DiGraph()
    g.add_edges_from(edges)
    base = max((max(e) for e in edges), default=-1) + 1
    g.add_nodes_from(range(base, base + n_isolated))
    g.graph["directed"] = True
    return relabel_compact(g)


def make_undi(edges):
    """Undirected graph stored as DiGraph with arcs in both directions."""
    g = nx.Graph()
    g.add_edges_from(edges)
    dg = nx.DiGraph(g)
    dg.graph["directed"] = False
    return relabel_compact(dg)


# ---------------------------------------------------------------------------
# 1-4. Topology scenarios
# ---------------------------------------------------------------------------
def test_directed_propagation_follows_edge_direction():
    """1. In a directed chain 0->1->2->3, activation flows downhill only."""
    g = make_di([(0, 1), (1, 2), (2, 3)])
    ic = IndependentCascade(g)

    rng = np.random.default_rng(0)
    res = ic.simulate([0], 1.0, rng)
    assert res.activated_count == 4
    assert res.activated == [0, 1, 2, 3]
    assert res.per_round_counts == [1, 1, 1, 1]
    assert res.rounds == 3

    rng = np.random.default_rng(0)
    res = ic.simulate([3], 1.0, rng)
    assert res.activated_count == 1          # nothing downstream of node 3

    rng = np.random.default_rng(0)
    res = ic.simulate([1], 1.0, rng)
    assert res.activated_count == 3
    assert 0 not in res.activated            # direction preserved


def test_undirected_propagation_works_both_ways():
    """2. In an undirected path 0-1-2, either endpoint reaches everything."""
    g = make_undi([(0, 1), (1, 2)])
    ic = IndependentCascade(g)
    for seed in ([0], [2]):
        rng = np.random.default_rng(0)
        res = ic.simulate(seed, 1.0, rng)
        assert res.activated_count == 3


def test_graph_with_no_edges():
    """3. No edges: only the seeds activate, zero propagation rounds."""
    g = make_di([], n_isolated=4)
    ic = IndependentCascade(g)
    rng = np.random.default_rng(0)
    res = ic.simulate([1], 1.0, rng)
    assert res.activated_count == 1
    assert res.rounds == 0
    assert res.per_round_counts == [1]


def test_single_node_graph():
    """4. Single-node graph: the node activates and nothing else happens."""
    g = nx.DiGraph()
    g.add_node(0)
    g.graph["directed"] = True
    ic = IndependentCascade(relabel_compact(g))
    rng = np.random.default_rng(0)
    res = ic.simulate([0], 0.5, rng)
    assert res.activated_count == 1
    assert res.rounds == 0
    assert res.activated == [0]


# ---------------------------------------------------------------------------
# 5-8. Activation probability / seed scenarios
# ---------------------------------------------------------------------------
def test_multiple_initial_seeds():
    """5. Multiple seeds are all active immediately (round 0)."""
    g = make_di([(0, 1), (1, 2), (2, 3)])
    ic = IndependentCascade(g)
    rng = np.random.default_rng(0)
    res = ic.simulate([0, 3], 1.0, rng)
    assert res.activated_count == 4
    assert res.per_round_counts[0] == 2


def test_p_zero_blocks_all_propagation():
    """6. p=0: nothing beyond the seeds can ever activate."""
    g = make_di([(0, 1), (1, 2)])
    ic = IndependentCascade(g)
    rng = np.random.default_rng(0)
    res = ic.simulate([0], 0.0, rng)
    assert res.activated_count == 1
    assert res.rounds == 0


def test_p_one_propagates_through_all_reachable_nodes():
    """7. p=1: every reachable node activates, in BFS distance order."""
    g = make_di([(0, 1), (1, 2)])
    ic = IndependentCascade(g)
    rng = np.random.default_rng(0)
    res = ic.simulate([0], 1.0, rng)
    assert res.activated_count == 3
    assert res.per_round_counts == [1, 1, 1]


def test_all_nodes_already_activated():
    """8. Seeding every node terminates immediately with spread == n."""
    g = make_di([(0, 1), (1, 2)])
    ic = IndependentCascade(g)
    rng = np.random.default_rng(0)
    res = ic.simulate([0, 1, 2], 1.0, rng)
    assert res.activated_count == 3
    assert res.rounds == 0


# ---------------------------------------------------------------------------
# 9. Reproducibility
# ---------------------------------------------------------------------------
def test_simulation_reproducible_with_same_seed():
    """9. Same rng seed -> identical simulation outcome."""
    g = make_di([(0, 1), (1, 2), (0, 3), (3, 4), (4, 2), (1, 5)])
    ic = IndependentCascade(g)
    out1 = ic.simulate([0], 0.3, np.random.default_rng(42))
    out2 = ic.simulate([0], 0.3, np.random.default_rng(42))
    out3 = ic.simulate([0], 0.3, np.random.default_rng(43))
    assert out1.per_round_counts == out2.per_round_counts
    assert out1.activated == out2.activated
    # a different seed should (almost surely) differ for this stochastic graph
    assert out1.per_round_counts != out3.per_round_counts


def test_monte_carlo_reproducible():
    ic = IndependentCascade(make_di([(0, 1), (1, 2), (0, 2), (2, 3)]))
    m1 = ic.monte_carlo([0], 0.4, 200, np.random.default_rng(7))
    m2 = ic.monte_carlo([0], 0.4, 200, np.random.default_rng(7))
    assert m1["mean"] == m2["mean"]
    assert m1["std"] == m2["std"]
    assert m1["min"] == m2["min"] and m1["max"] == m2["max"]


# ---------------------------------------------------------------------------
# Invariants / correctness properties
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_invariants_hold_on_random_graphs(seed):
    """A node is never deactivated, each activates at most once, spread is
    between the seed count and n, and per-round counts sum to the total."""
    rng_graph = np.random.default_rng(seed)
    g = nx.gnp_random_graph(30, 0.08, seed=seed, directed=True)
    g.graph["directed"] = True
    g = relabel_compact(g)
    ic = IndependentCascade(g)

    n_seeds = int(rng_graph.integers(1, 8))
    all_nodes = np.arange(30)
    seeds = rng_graph.choice(all_nodes, size=n_seeds, replace=False).tolist()
    p = float(rng_graph.random())

    res = ic.simulate(seeds, p, np.random.default_rng(100 + seed))
    assert len(res.activated) == len(set(res.activated))          # at most once
    assert res.activated_count >= len(set(seeds))                 # never below seeds
    assert res.activated_count <= g.number_of_nodes()             # never above n
    assert sum(res.per_round_counts) == res.activated_count
    # seeds are active from round 0
    assert set(seeds) <= set(res.activated)


def test_process_terminates_via_max_rounds():
    g = make_di([(i, (i + 1) % 20) for i in range(20)])
    ic = IndependentCascade(g)
    res = ic.simulate([0], 1.0, np.random.default_rng(0), max_rounds=3)
    assert res.rounds == 3
    assert res.activated_count <= 20


def test_validate_arguments():
    g = make_di([(0, 1)])
    ic = IndependentCascade(g)
    with pytest.raises(ValueError):
        ic.simulate([0], 1.5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        ic.monte_carlo([0], 0.5, 0, np.random.default_rng(0))


def test_requires_directed_relabeled_graph():
    g = make_di([(0, 1)])
    with pytest.raises(TypeError):
        IndependentCascade(nx.Graph([(0, 1)]))                    # undirected
    bad = nx.DiGraph()
    bad.add_nodes_from([10, 20])                                  # not 0..n-1
    with pytest.raises(ValueError):
        IndependentCascade(bad)


def test_mc_moments_are_consistent():
    g = make_di([(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 3)])
    ic = IndependentCascade(g)
    mc = ic.monte_carlo([0], 0.5, 500, np.random.default_rng(3))
    assert mc["min"] <= mc["mean"] <= mc["max"]
    assert mc["min"] >= 1
    assert mc["max"] <= g.number_of_nodes()
    assert mc["std"] >= 0.0
    assert mc["spreads"].shape == (500,)
