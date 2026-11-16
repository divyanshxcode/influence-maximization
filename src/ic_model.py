"""Independent Cascade (IC) diffusion model, implemented from scratch.

The simulator works on a NetworkX ``DiGraph`` whose nodes are relabeled to
``0..n-1`` (see :mod:`src.data_loader`). Undirected datasets are stored with
arcs in both directions, so propagation naturally works both ways while a
single, direction-aware code path is kept.

Model (per Kempe, Kleinberg & Tardos, KDD 2003)
-----------------------------------------------
1. All seed nodes are active at round 0.
2. In each round, every node activated in the *previous* round gets exactly
   one chance to activate each of its still-inactive out-neighbors.
3. Each attempt succeeds independently with probability ``p``.
4. A node can only be activated once; the process stops when no new nodes
   are activated.

Performance
-----------
The graph adjacency is precomputed once into NumPy arrays. Each simulation
reuses those arrays and only allocates a boolean activation mask, so the
graph itself is never copied and Monte Carlo loops are fast.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class ICResult:
    """Outcome of a single IC simulation."""

    activated_count: int
    rounds: int  # number of propagation rounds after seeding
    activated: List[int] = field(default_factory=list)
    per_round_counts: List[int] = field(default_factory=list)  # [seeds, r1, r2, ...]

    def to_dict(self) -> Dict:
        return {
            "activated_count": self.activated_count,
            "rounds": self.rounds,
            "activated": self.activated,
            "per_round_counts": self.per_round_counts,
        }


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
class IndependentCascade:
    """Array-backed Independent Cascade simulator for a fixed graph."""

    def __init__(self, graph: nx.DiGraph):
        if not graph.is_directed():
            raise TypeError("IndependentCascade requires a DiGraph (undirected "
                            "datasets are stored with both arcs).")
        self.n = graph.number_of_nodes()
        if set(graph.nodes()) != set(range(self.n)):
            raise ValueError(
                "Graph nodes must be relabeled to 0..n-1. Use "
                "src.data_loader.relabel_compact() first."
            )
        # Precompute out-neighbor arrays once; never copy the graph again.
        self.adj: List[np.ndarray] = [
            np.asarray(sorted(graph.successors(v)), dtype=np.int64)
            for v in range(self.n)
        ]
        self.directed = graph.graph.get("directed", True)

    # -- single simulation -------------------------------------------------
    def simulate(
        self,
        seeds: Sequence[int],
        p: float,
        rng: Optional[np.random.Generator] = None,
        max_rounds: Optional[int] = None,
    ) -> ICResult:
        """Run one IC simulation from ``seeds`` with activation prob ``p``.

        ``rng`` must be a ``numpy.random.Generator``; passing the same
        generator state reproduces identical results.
        """
        if rng is None:
            rng = np.random.default_rng(0)
        if not 0.0 <= p <= 1.0:
            raise ValueError("Activation probability p must be in [0, 1].")

        seeds_int = np.asarray(seeds, dtype=np.int64)
        seeds_int = np.unique(seeds_int)
        seeds_int = seeds_int[seeds_int < self.n]  # guard against invalid labels

        active = np.zeros(self.n, dtype=bool)
        active[seeds_int] = True
        frontier = seeds_int.tolist()
        per_round = [int(seeds_int.size)]
        rounds_run = 0

        while frontier:
            if max_rounds is not None and rounds_run >= max_rounds:
                break
            new_frontier: List[int] = []
            for u in frontier:
                nb = self.adj[u]
                if nb.size == 0:
                    continue
                inactive_mask = ~active[nb]
                if not inactive_mask.any():
                    continue
                candidates = nb[inactive_mask]
                # One independent Bernoulli(p) attempt per inactive neighbor.
                newly = candidates[rng.random(candidates.size) < p]
                if newly.size:
                    active[newly] = True
                    new_frontier.extend(int(x) for x in newly.tolist())
            if not new_frontier:
                break  # no new activations: the process terminates
            rounds_run += 1
            frontier = new_frontier
            per_round.append(len(new_frontier))

        return ICResult(
            activated_count=int(active.sum()),
            rounds=rounds_run,
            activated=np.flatnonzero(active).astype(int).tolist(),
            per_round_counts=per_round,
        )

    # -- Monte Carlo --------------------------------------------------------
    def monte_carlo(
        self,
        seeds: Sequence[int],
        p: float,
        num_simulations: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict:
        """Estimate the expected influence spread over R simulations.

        Returns ``mean``, ``std`` (sample std, ddof=1), ``min``, ``max`` and
        the raw ``spreads`` array. The expected spread is
        ``(1/R) * sum(activated_nodes)`` as defined in the project spec.
        """
        if num_simulations < 1:
            raise ValueError("num_simulations must be >= 1")
        if rng is None:
            rng = np.random.default_rng(0)
        spreads = np.empty(num_simulations, dtype=np.int64)
        for i in range(num_simulations):
            spreads[i] = self.simulate(seeds, p, rng).activated_count
        return {
            "mean": float(spreads.mean()),
            "std": float(spreads.std(ddof=1)) if num_simulations > 1 else 0.0,
            "min": int(spreads.min()),
            "max": int(spreads.max()),
            "spreads": spreads,
        }


def spread(g: nx.DiGraph, seeds: Sequence[int], p: float,
           rng: Optional[np.random.Generator] = None, num_simulations: int = 1000) -> Dict:
    """Convenience wrapper: build a simulator and run Monte Carlo in one call."""
    return IndependentCascade(g).monte_carlo(seeds, p, num_simulations, rng)
