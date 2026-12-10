"""Classical and CELF Influence Maximization baselines."""

from __future__ import annotations

import heapq
import time
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

from src.ic_simulator import FastICGraph


def random_seeds(G: nx.DiGraph, k: int, seed: int = 42) -> Tuple[List[int], float]:
    """Select k seed nodes uniformly at random."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    k_eff = min(k, len(nodes))
    chosen = rng.choice(nodes, size=k_eff, replace=False).tolist()
    return [int(x) for x in chosen], time.perf_counter() - t0


def degree_seeds(G: nx.DiGraph, k: int) -> Tuple[List[int], float]:
    """Select top-k nodes by weighted out-degree (expected direct 1-hop spread)."""
    t0 = time.perf_counter()
    scores = {
        n: sum(float(G[n][v].get("weight", 0.1)) for v in G.successors(n))
        for n in G.nodes()
    }
    ranked = sorted(scores.keys(), key=lambda n: (scores[n], G.out_degree(n)), reverse=True)
    return [int(x) for x in ranked[:k]], time.perf_counter() - t0


def pagerank_seeds(G: nx.DiGraph, k: int) -> Tuple[List[int], float]:
    """Select top-k nodes by PageRank on the reversed influence graph (nodes that influence many)."""
    t0 = time.perf_counter()
    # In influence spread, a node is influential if it points to many nodes;
    # running PageRank on reversed edges scores strong out-hubs.
    pr = nx.pagerank(G.reverse(copy=False), weight="weight", max_iter=100)
    ranked = sorted(pr.keys(), key=lambda n: pr[n], reverse=True)
    return [int(x) for x in ranked[:k]], time.perf_counter() - t0


def celf_seeds(
    G: nx.DiGraph,
    k: int,
    mc_sims: int = 100,
    seed: int = 42,
    candidate_limit: int | None = None,
) -> Tuple[List[int], float, Dict[str, int]]:
    """
    Cost-Effective Lazy Forward (CELF) greedy algorithm using FastICGraph.

    Optionally restricts initial evaluation to top `candidate_limit` nodes by 2-hop
    weighted reachability when graphs are very large, while keeping exact CELF lazy
    heap semantics over the candidate pool.
    """
    t0 = time.perf_counter()
    ic = FastICGraph(G)
    nodes = list(G.nodes())

    if candidate_limit is not None and len(nodes) > candidate_limit:
        # 2-hop weighted out-reachability score to prune completely isolated/low-degree nodes
        one_hop = {
            u: sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u))
            for u in nodes
        }
        two_hop = {
            u: one_hop[u]
            + sum(float(G[u][v].get("weight", 0.1)) * one_hop[v] for v in G.successors(u))
            for u in nodes
        }
        nodes = sorted(nodes, key=lambda u: two_hop[u], reverse=True)[:candidate_limit]

    # Max-heap via negated marginal gain: (-marginal_gain, node_id, last_updated_step)
    heap: List[Tuple[float, int, int]] = []
    mc_evals = 0

    for idx, u in enumerate(nodes):
        spread_u = ic.estimate_spread([u], mc_sims=mc_sims, seed=seed + idx)
        mc_evals += 1
        heapq.heappush(heap, (-spread_u, int(u), 0))

    seeds: List[int] = []
    current_spread = 0.0
    step = 0

    while len(seeds) < min(k, len(nodes)) and heap:
        neg_mg, u, last_step = heapq.heappop(heap)
        if last_step == len(seeds):
            seeds.append(u)
            current_spread += -neg_mg
            step += 1
        else:
            new_spread = ic.estimate_spread(seeds + [u], mc_sims=mc_sims, seed=seed + 10000 + mc_evals)
            mc_evals += 1
            mg = max(0.0, new_spread - current_spread)
            heapq.heappush(heap, (-mg, u, len(seeds)))

    elapsed = time.perf_counter() - t0
    stats = {"mc_evaluations": mc_evals, "candidates_considered": len(nodes)}
    return seeds, elapsed, stats
