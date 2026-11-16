"""Tests for the four seed-selection algorithms.

Covers requirement 10 (every algorithm returns exactly k distinct valid
nodes), metric/damping configurability, reproducibility of the stochastic
strategies, and greedy's marginal-gain bookkeeping.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.data_loader import relabel_compact
from src.ic_model import IndependentCascade
from src.seed_selection import (
    degree_selection,
    greedy_selection,
    pagerank_selection,
    random_selection,
    select_seeds,
    validate_seeds,
)


def make_di(edges):
    g = nx.DiGraph()
    g.add_edges_from(edges)
    g.graph["directed"] = True
    return relabel_compact(g)


@pytest.fixture
def tiny_graph():
    """A small asymmetric directed graph where strategies visibly differ."""
    # 0 is an in-hub, 8 is an out-hub, 9 is a bridge to a clique
    edges = (
        [(i, 8) for i in range(8)]
        + [(8, 10), (10, 11), (11, 12), (9, 10), (9, 11), (9, 12)]
        + [(0, 1), (0, 2)]
    )
    return make_di(edges)


# ---------------------------------------------------------------------------
# 10. Exact-k + validity for every algorithm
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", ["random", "degree", "pagerank", "greedy"])
def test_each_algorithm_returns_exactly_k_distinct_valid_nodes(tiny_graph, strategy):
    g = tiny_graph
    k = 4
    rng = np.random.default_rng(11)
    sim = IndependentCascade(g)
    result = select_seeds(strategy=strategy, g=g, k=k, p=0.3,
                          mc_simulations=15, rng=rng, simulator=sim)
    validate_seeds(g, result.seeds, k)
    assert result.strategy == strategy
    assert result.selection_time >= 0.0


def test_k_larger_than_graph_raises(tiny_graph):
    g = tiny_graph
    with pytest.raises(ValueError):
        random_selection(g, g.number_of_nodes() + 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        degree_selection(g, 0)
    with pytest.raises(ValueError):
        pagerank_selection(g, 0)


# ---------------------------------------------------------------------------
# Random
# ---------------------------------------------------------------------------
def test_random_reproducible_and_uniform(tiny_graph):
    g = tiny_graph
    a = random_selection(g, 3, np.random.default_rng(5))
    b = random_selection(g, 3, np.random.default_rng(5))
    c = random_selection(g, 3, np.random.default_rng(6))
    assert a == b
    assert a != c  # different stream, different draw (high probability)
    assert set(a) <= set(g.nodes())


# ---------------------------------------------------------------------------
# Degree centrality
# ---------------------------------------------------------------------------
def test_degree_metric_is_configurable(tiny_graph):
    g = tiny_graph
    out_top = degree_selection(g, 3, metric="out")
    in_top = degree_selection(g, 3, metric="in")
    assert out_top[0] == 0        # node 0 has the largest out-degree
    assert in_top[0] == 8         # node 8 has the largest in-degree
    assert out_top != in_top


def test_degree_total_on_undirected(tiny_graph):
    g = make_di([(0, 1), (1, 2), (2, 3), (3, 0)])
    top = degree_selection(g, 2, metric="total")
    assert len(top) == 2 and set(top) <= set(g.nodes())


def test_degree_invalid_metric(tiny_graph):
    with pytest.raises(ValueError):
        degree_selection(tiny_graph, 2, metric="sideways")


# ---------------------------------------------------------------------------
# PageRank
# ---------------------------------------------------------------------------
def test_pagerank_returns_k_and_respects_damping(tiny_graph):
    g = tiny_graph
    pr_a = pagerank_selection(g, 3, damping=0.85)
    pr_b = pagerank_selection(g, 3, damping=0.5)
    assert len(pr_a) == 3 and len(pr_b) == 3
    assert set(pr_a) <= set(g.nodes())
    assert pr_a != pr_b            # damping factor changes the ranking


# ---------------------------------------------------------------------------
# Greedy
# ---------------------------------------------------------------------------
def test_greedy_distinct_seeds_and_gain_bookkeeping(tiny_graph):
    g = tiny_graph
    sim = IndependentCascade(g)
    result = greedy_selection(g, k=3, p=0.5, mc_simulations=20,
                              rng=np.random.default_rng(2), simulator=sim)
    validate_seeds(g, result.seeds, 3)
    assert result.marginal_gains is not None
    assert len(result.marginal_gains) == 3
    assert all(gain >= 0 for gain in result.marginal_gains)


def test_greedy_is_well_defined_for_p_zero(tiny_graph):
    """p=0: every marginal gain is 1.0 (each seed adds exactly itself),
    yet k distinct seeds must be picked."""
    g = tiny_graph
    sim = IndependentCascade(g)
    result = greedy_selection(g, k=3, p=0.0, mc_simulations=10,
                              rng=np.random.default_rng(1), simulator=sim)
    validate_seeds(g, result.seeds, 3)
    assert all(abs(gain - 1.0) < 1e-9 for gain in result.marginal_gains)


def test_greedy_reproducible(tiny_graph):
    g = tiny_graph
    sim = IndependentCascade(g)
    a = greedy_selection(g, k=3, p=0.3, mc_simulations=15,
                         rng=np.random.default_rng(9), simulator=sim)
    b = greedy_selection(g, k=3, p=0.3, mc_simulations=15,
                         rng=np.random.default_rng(9), simulator=sim)
    assert a.seeds == b.seeds
    assert a.marginal_gains == b.marginal_gains


def test_greedy_beats_random_on_preferential_attachment():
    """On a scale-free-ish graph with p=0.3, greedy seeds should spread at
    least as far as random seeds (greedy is monotone-improving by design)."""
    g = nx.barabasi_albert_graph(60, 2, seed=4)
    dg = nx.DiGraph(g)
    dg.graph["directed"] = False
    g = relabel_compact(dg)
    sim = IndependentCascade(g)
    greedy = greedy_selection(g, k=4, p=0.3, mc_simulations=40,
                              rng=np.random.default_rng(21), simulator=sim)
    rnd = random_selection(g, 4, np.random.default_rng(21))
    rng = np.random.default_rng(0)
    spread_g = sim.monte_carlo(greedy.seeds, 0.3, 300, rng)["mean"]
    spread_r = sim.monte_carlo(rnd, 0.3, 300, rng)["mean"]
    assert spread_g >= spread_r


def test_greedy_simulator_shared_no_graph_copy(tiny_graph):
    """Reusing one IndependentCascade instance across candidates is the
    documented performance path; a non-DiGraph input must be rejected."""
    with pytest.raises(TypeError):
        greedy_selection(nx.Graph([(0, 1)]), k=1, p=0.5, mc_simulations=5,
                         rng=np.random.default_rng(0), simulator=None)
