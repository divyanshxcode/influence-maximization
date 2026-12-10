"""Fast Independent Cascade (IC) Monte Carlo simulator using adjacency CSR arrays."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np


class FastICGraph:
    """Compact CSR representation of a directed weighted graph for fast IC simulation."""

    def __init__(self, G: nx.DiGraph):
        self.num_nodes = G.number_of_nodes()
        self.indptr = np.zeros(self.num_nodes + 1, dtype=np.int32)
        indices_list: List[int] = []
        probs_list: List[float] = []

        for u in range(self.num_nodes):
            nbrs = sorted(G.successors(u)) if G.has_node(u) else []
            for v in nbrs:
                indices_list.append(int(v))
                probs_list.append(float(G[u][v].get("weight", 0.1)))
            self.indptr[u + 1] = len(indices_list)

        self.indices = np.array(indices_list, dtype=np.int32)
        self.probs = np.array(probs_list, dtype=np.float32)

    def simulate_once(
        self, seeds: Sequence[int], rng: np.random.Generator
    ) -> Tuple[int, List[List[int]]]:
        """Run one Independent Cascade simulation, returning total activated count and wave layers."""
        active = np.zeros(self.num_nodes, dtype=bool)
        valid_seeds = [int(s) for s in seeds if 0 <= int(s) < self.num_nodes]
        if not valid_seeds:
            return 0, []

        active[valid_seeds] = True
        frontier = np.array(valid_seeds, dtype=np.int32)
        waves: List[List[int]] = [list(valid_seeds)]

        while frontier.size > 0:
            next_frontier: List[int] = []
            for u in frontier:
                start, end = self.indptr[u], self.indptr[u + 1]
                if start == end:
                    continue
                nbrs = self.indices[start:end]
                p = self.probs[start:end]
                inactive_mask = ~active[nbrs]
                if not np.any(inactive_mask):
                    continue
                cand_nbrs = nbrs[inactive_mask]
                cand_p = p[inactive_mask]
                rolls = rng.random(cand_nbrs.size)
                activated = cand_nbrs[rolls < cand_p]
                if activated.size > 0:
                    active[activated] = True
                    next_frontier.extend(activated.tolist())
            if next_frontier:
                waves.append(next_frontier)
            frontier = np.array(next_frontier, dtype=np.int32)

        return int(np.sum(active)), waves

    def estimate_spread(
        self,
        seeds: Iterable[int],
        mc_sims: int = 500,
        seed: int = 42,
    ) -> float:
        """Estimate expected influence spread over `mc_sims` Independent Cascade trials."""
        seed_list = list(dict.fromkeys(int(s) for s in seeds))
        if not seed_list:
            return 0.0
        rng = np.random.default_rng(seed)
        total = 0
        for _ in range(mc_sims):
            count, _ = self.simulate_once(seed_list, rng)
            total += count
        return float(total) / float(mc_sims)

    def estimate_spread_with_std(
        self,
        seeds: Iterable[int],
        mc_sims: int = 500,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """Return (mean_spread, std_spread) over `mc_sims` trials."""
        seed_list = list(dict.fromkeys(int(s) for s in seeds))
        if not seed_list:
            return 0.0, 0.0
        rng = np.random.default_rng(seed)
        counts = np.empty(mc_sims, dtype=np.float64)
        for i in range(mc_sims):
            counts[i], _ = self.simulate_once(seed_list, rng)
        return float(np.mean(counts)), float(np.std(counts))
