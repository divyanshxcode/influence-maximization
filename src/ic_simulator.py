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
        valid_seeds = list(dict.fromkeys(int(s) for s in seeds if 0 <= int(s) < self.num_nodes))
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


class FastLTGraph:
    """
    Fast CSR-based Linear Threshold (LT) Monte Carlo simulator.
    Each node v samples a threshold theta_v ~ Uniform(0, 1) per trial and activates
    when incoming active edge weights sum >= theta_v (with weights normalized so sum_in <= 1).
    """

    def __init__(self, G: nx.DiGraph):
        self.num_nodes = G.number_of_nodes()
        # Normalize incoming edge weights per target v so sum_{u->v} w(u,v) <= 1.0
        in_sum = np.zeros(self.num_nodes, dtype=np.float64)
        for u, v, data in G.edges(data=True):
            in_sum[int(v)] += float(data.get("weight", 0.1))

        self.indptr = np.zeros(self.num_nodes + 1, dtype=np.int32)
        indices_list: List[int] = []
        weights_list: List[float] = []
        for u in range(self.num_nodes):
            nbrs = sorted(G.successors(u)) if G.has_node(u) else []
            for v in nbrs:
                w = float(G[u][v].get("weight", 0.1))
                if in_sum[v] > 1.0:
                    w /= in_sum[v]
                indices_list.append(int(v))
                weights_list.append(w)
            self.indptr[u + 1] = len(indices_list)

        self.indices = np.array(indices_list, dtype=np.int32)
        self.weights = np.array(weights_list, dtype=np.float32)

    def simulate_once(self, seeds: Sequence[int], rng: np.random.Generator) -> int:
        active = np.zeros(self.num_nodes, dtype=bool)
        valid_seeds = list(dict.fromkeys(int(s) for s in seeds if 0 <= int(s) < self.num_nodes))
        if not valid_seeds:
            return 0

        thresholds = rng.random(self.num_nodes)
        acc_weight = np.zeros(self.num_nodes, dtype=np.float32)
        active[valid_seeds] = True
        frontier = np.array(valid_seeds, dtype=np.int32)

        while frontier.size > 0:
            touched: set[int] = set()
            for u in frontier:
                start, end = self.indptr[u], self.indptr[u + 1]
                for idx in range(start, end):
                    v = int(self.indices[idx])
                    if not active[v]:
                        acc_weight[v] += self.weights[idx]
                        touched.add(v)
            next_frontier = [v for v in touched if acc_weight[v] >= thresholds[v]]
            if next_frontier:
                active[next_frontier] = True
            frontier = np.array(next_frontier, dtype=np.int32)

        return int(np.sum(active))

    def estimate_spread(self, seeds: Iterable[int], mc_sims: int = 400, seed: int = 42) -> float:
        seed_list = list(dict.fromkeys(int(s) for s in seeds))
        if not seed_list:
            return 0.0
        rng = np.random.default_rng(seed)
        total = 0
        for _ in range(mc_sims):
            total += self.simulate_once(seed_list, rng)
        return float(total) / float(mc_sims)


class TimeRespectingICGraph:
    """
    Time-respecting chronological IC simulator over a canonically sorted event stream (u, v, ts).
    Simultaneous-timestamp propagation rule: edge activations induced at timestamp t
    take effect strictly at later timestamps (tau > t), while seed injections at
    t_inj <= t may trigger out-edges starting at t. Events sharing identical
    timestamps are canonically ordered by (ts, u, v), ensuring complete invariance to
    input edge list permutations.
    """

    def __init__(self, num_nodes: int, events: Sequence[Tuple[int, int, int]], edge_prob: float = 0.15):
        self.num_nodes = int(num_nodes)
        if events:
            src_raw = np.array([int(e[0]) for e in events], dtype=np.int32)
            dst_raw = np.array([int(e[1]) for e in events], dtype=np.int32)
            ts_raw = np.array([int(e[2]) for e in events], dtype=np.int64)
            order = np.lexsort((dst_raw, src_raw, ts_raw))
            self.src = src_raw[order]
            self.dst = dst_raw[order]
            self.ts = ts_raw[order]
        else:
            self.src = np.empty(0, dtype=np.int32)
            self.dst = np.empty(0, dtype=np.int32)
            self.ts = np.empty(0, dtype=np.int64)
        self.edge_prob = float(edge_prob)

    def estimate_spread(
        self,
        schedule: List[Tuple[int, Sequence[int]]],
        mc_sims: int = 300,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """Return (mean, std) over `mc_sims` order-invariant chronological stream passes."""
        rng = np.random.default_rng(seed)
        ordered_sched = sorted(schedule, key=lambda x: x[0])
        counts = np.empty(mc_sims, dtype=np.float64)
        n_events = self.src.shape[0]
        inf_t = np.iinfo(np.int64).max

        # Precompute unique timestamp slices so simultaneous events read a frozen active state.
        if n_events > 0:
            change_pts = np.flatnonzero(self.ts[1:] != self.ts[:-1]) + 1
            batch_starts = np.concatenate(([0], change_pts))
            batch_ends = np.concatenate((change_pts, [n_events]))
        else:
            batch_starts = np.empty(0, dtype=np.int64)
            batch_ends = np.empty(0, dtype=np.int64)

        for trial in range(mc_sims):
            active_time = np.full(self.num_nodes, inf_t, dtype=np.int64)
            sched_ptr = 0
            rolls = rng.random(n_events)
            for b_start, b_end in zip(batch_starts, batch_ends):
                t_cur = int(self.ts[b_start])
                while sched_ptr < len(ordered_sched) and ordered_sched[sched_ptr][0] <= t_cur:
                    t_inj, s_nodes = ordered_sched[sched_ptr]
                    for s in s_nodes:
                        si = int(s)
                        if 0 <= si < self.num_nodes and t_inj < active_time[si]:
                            active_time[si] = t_inj
                    sched_ptr += 1

                # Snapshot active sources prior to any same-timestamp edge activations.
                was_active = active_time <= t_cur
                for idx in range(int(b_start), int(b_end)):
                    u = int(self.src[idx])
                    if was_active[u]:
                        v = int(self.dst[idx])
                        if active_time[v] > t_cur and rolls[idx] < self.edge_prob:
                            active_time[v] = t_cur

            while sched_ptr < len(ordered_sched):
                t_inj, s_nodes = ordered_sched[sched_ptr]
                for s in s_nodes:
                    si = int(s)
                    if 0 <= si < self.num_nodes and t_inj < active_time[si]:
                        active_time[si] = t_inj
                sched_ptr += 1

            counts[trial] = float(np.sum(active_time < inf_t))

        return float(np.mean(counts)), float(np.std(counts))
