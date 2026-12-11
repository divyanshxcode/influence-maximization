"""Shared IC and LT live-edge trials for paired comparisons and CELF."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

from src.ic_simulator import FastLTGraph


def live_worlds(simulator, trials, seed, seed_sets=()):
    """Yield sparse worlds. Optional extra source nodes reach each supplied seed set."""
    if trials < 1:
        raise ValueError("trials must be positive")
    n = simulator.num_nodes
    src = np.repeat(np.arange(n), np.diff(simulator.indptr))
    dst = simulator.indices
    is_lt = isinstance(simulator, FastLTGraph)
    if is_lt:
        # Each target chooses at most one parent, with the residual mass choosing none.
        low = np.empty(len(src))
        totals = np.zeros(n)
        for i, v in enumerate(dst):
            low[i] = totals[v]
            totals[v] += simulator.weights[i]
        high = low + simulator.weights
    roots = np.repeat(np.arange(n, n + len(seed_sets)), [len(s) for s in seed_sets]).astype(int)
    targets = np.asarray([v for seeds in seed_sets for v in seeds], dtype=int)
    size = n + len(seed_sets)
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        if is_lt:
            roll = rng.random(n)[dst]
            live = (low <= roll) & (roll < high)
        else:
            live = rng.random(len(src)) < simulator.probs
        rows = np.concatenate((src[live], roots))
        cols = np.concatenate((dst[live], targets))
        yield csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(size, size))


def paired_spreads(simulator, seed_sets, trials, seed):
    """Mean reach per method on the same independently sampled worlds."""
    totals = np.zeros(len(seed_sets))
    for world in live_worlds(simulator, trials, seed, seed_sets):
        for i in range(len(seed_sets)):
            reached = breadth_first_order(world, simulator.num_nodes + i, return_predecessors=False)
            totals[i] += len(reached) - 1
    return totals / trials
