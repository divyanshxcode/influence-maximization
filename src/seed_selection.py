"""Seed-selection algorithms behind a common interface.

Implemented (Phase 1)
---------------------
* ``random``   - k distinct nodes drawn uniformly at random.
* ``degree``   - top-k nodes by degree (in/out/total, configurable).
* ``pagerank`` - top-k nodes by PageRank score (damping configurable).
* ``greedy``   - classical hill climbing maximizing expected IC spread
                (Kempe-Kleinberg-Tardos); Monte Carlo based, expensive, and
                therefore intended for small subgraphs (see
                :mod:`src.preprocessing`).

CELF, GLIE and Graph-Transformer based selection arrive in later phases;
the registry below is the extension point.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

ALGORITHMS: List[str] = ["random", "degree", "pagerank", "greedy"]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class SeedSetResult:
    strategy: str
    seeds: List[int]                  # node ids of the working graph
    selection_time: float
    marginal_gains: Optional[List[float]] = None   # greedy only
    details: Dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.seeds)


# ---------------------------------------------------------------------------
# Individual strategies
# ---------------------------------------------------------------------------
def random_selection(g: nx.Graph, k: int, rng: np.random.Generator) -> List[int]:
    """Draw k distinct nodes uniformly at random (reproducible via ``rng``)."""
    nodes = np.asarray(sorted(g.nodes()), dtype=np.int64)
    if k > len(nodes):
        raise ValueError(f"k={k} exceeds the graph's {len(nodes)} nodes.")
    return sorted(int(x) for x in rng.choice(nodes, size=k, replace=False))


def degree_selection(g: nx.Graph, k: int, metric: str = "out") -> List[int]:
    """Top-k nodes by degree, using ``metric`` in {"in", "out", "total"}.

    For undirected graphs (stored with both arcs) all three metrics coincide.
    Ties are broken by node id for deterministic output. Degree is a useful
    baseline because high-degree nodes reach many neighbors in one hop and
    are cheap to compute; it ignores the network structure beyond local
    connectivity and is usually beaten by PageRank/greedy on real networks.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    if metric not in ("in", "out", "total"):
        raise ValueError(f"Unknown degree metric '{metric}'.")
    deg = g.degree(weight=None)
    if metric == "in":
        scores: Dict[int, int] = {v: d for v, d in g.in_degree()}
    elif metric == "out":
        scores = {v: d for v, d in g.out_degree()}
    else:
        scores = {v: d for v, d in deg}
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [v for v, _ in ranked[:k]]


def pagerank_selection(g: nx.Graph, k: int, damping: float = 0.85) -> List[int]:
    """Top-k nodes by PageRank score (NetworkX power iteration)."""
    if k <= 0:
        raise ValueError("k must be positive.")
    pr = nx.pagerank(g, alpha=damping)
    ranked = sorted(pr.items(), key=lambda item: (-item[1], item[0]))
    return [v for v, _ in ranked[:k]]


# ---------------------------------------------------------------------------
# Greedy influence maximization
# ---------------------------------------------------------------------------
ProgressFn = Callable[[int, int, float, int, float], None]
# signature: (iteration, candidates_checked, best_gain, best_node, elapsed_s)


def greedy_selection(
    g: nx.Graph,
    k: int,
    p: float,
    mc_simulations: int,
    rng: np.random.Generator,
    simulator=None,
    progress: Optional[ProgressFn] = None,
) -> SeedSetResult:
    """Classical greedy hill-climbing for influence maximization.

    Iteratively adds the node with the highest *marginal* gain
        MG(v | S) = spread(S ∪ {v}) - spread(S),
    where spread is estimated by Monte Carlo IC simulations (default 100).
    The seed set is built node by node; seeds are distinct by construction.

    ``simulator``: an ``IndependentCascade`` instance over ``g`` (built
    once, reused for every evaluation — no per-candidate graph copies).
    """
    n = g.number_of_nodes()
    if k > n:
        raise ValueError(f"k={k} exceeds the graph's {n} nodes.")
    if simulator is None:
        from .ic_model import IndependentCascade
        simulator = IndependentCascade(g)

    start = time.perf_counter()
    seeds: List[int] = []
    candidates = sorted(g.nodes())
    gains: List[float] = []

    # spread of the empty set is 0, but we track it explicitly so the
    # reported marginal gains are exact measured differences.
    mc_best = 0.0

    for iteration in range(1, k + 1):
        iter_start = time.perf_counter()
        best_node: int = candidates[0]
        best_gain = -float("inf")
        for v in candidates:
            mc = simulator.monte_carlo(seeds + [v], p, mc_simulations, rng)["mean"]
            gain = mc - mc_best
            if gain > best_gain:
                best_gain, best_node = gain, v
        seeds.append(best_node)
        candidates.remove(best_node)
        mc_best += best_gain
        gains.append(best_gain)
        if progress is not None:
            progress(iteration, len(candidates) + 1, best_gain, best_node,
                     time.perf_counter() - iter_start)

    return SeedSetResult(
        strategy="greedy",
        seeds=seeds,
        selection_time=time.perf_counter() - start,
        marginal_gains=gains,
        details={"mc_simulations": mc_simulations, "p": p,
                 "graph_nodes": int(n), "graph_size": int(n)},
    )


# ---------------------------------------------------------------------------
# Registry / dispatcher
# ---------------------------------------------------------------------------
def select_seeds(
    strategy: str,
    g: nx.Graph,
    k: int,
    p: float,
    mc_simulations: int,
    rng: np.random.Generator,
    simulator=None,
    degree_metric: str = "out",
    pagerank_damping: float = 0.85,
    progress: Optional[ProgressFn] = None,
) -> SeedSetResult:
    """Unified entry point: dispatch to a strategy, returning a SeedSetResult."""
    start = time.perf_counter()
    if strategy == "random":
        seeds = random_selection(g, k, rng)
        result = SeedSetResult(strategy=strategy, seeds=seeds,
                               selection_time=time.perf_counter() - start,
                               details={"random_seed": None})
    elif strategy == "degree":
        seeds = degree_selection(g, k, degree_metric)
        result = SeedSetResult(strategy=strategy, seeds=seeds,
                               selection_time=time.perf_counter() - start,
                               details={"degree_metric": degree_metric})
    elif strategy == "pagerank":
        seeds = pagerank_selection(g, k, pagerank_damping)
        result = SeedSetResult(strategy=strategy, seeds=seeds,
                               selection_time=time.perf_counter() - start,
                               details={"damping": pagerank_damping})
    elif strategy == "greedy":
        result = greedy_selection(g, k, p, mc_simulations, rng, simulator, progress)
        result.details["p"] = p
    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Options: {ALGORITHMS}")
    return result


def validate_seeds(g: nx.Graph, seeds: Sequence[int], k: int) -> None:
    """Assert a seed set is valid: exactly k distinct nodes inside the graph."""
    s = set(seeds)
    nodes = set(g.nodes())
    assert len(seeds) == k, f"expected {k} seeds, got {len(seeds)}"
    assert len(s) == k, "seeds must be distinct"
    assert s <= nodes, f"seeds outside the graph: {s - nodes}"
