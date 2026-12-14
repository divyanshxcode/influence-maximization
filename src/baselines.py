"""Classical and CELF Influence Maximization baselines."""

from __future__ import annotations

import heapq
import math
import time
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from scipy.sparse.csgraph import breadth_first_order

from src.ic_simulator import FastICGraph, FastLTGraph
from src.live_edges import live_worlds


def random_seeds(G: nx.DiGraph, k: int, seed: int = 42) -> Tuple[List[int], float]:
    """Select k seed nodes uniformly at random."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    k_eff = min(k, len(nodes))
    chosen = rng.choice(nodes, size=k_eff, replace=False).tolist()
    return [int(x) for x in chosen], time.perf_counter() - t0


def degree_seeds(
    G: nx.DiGraph,
    k: int,
    eligible_nodes: Optional[List[int]] = None,
) -> Tuple[List[int], float]:
    """Select top-k nodes by weighted out-degree (expected direct 1-hop spread)."""
    t0 = time.perf_counter()
    nodes = list(G.nodes()) if eligible_nodes is None else [int(u) for u in eligible_nodes if G.has_node(u)]
    scores = {
        n: sum(float(G[n][v].get("weight", 0.1)) for v in G.successors(n))
        for n in nodes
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


def degree_discount_seeds(
    G: nx.DiGraph,
    k: int,
    eligible_nodes: Optional[List[int]] = None,
) -> Tuple[List[int], float]:
    """
    Weighted General Degree Discount (Chen et al., KDD 2009) extended to directed
    edge probabilities: maintains residual target availability r[v] = prod_{s in S}(1 - p_{s,v})
    (with r[s]=0) so overlapping out-neighbors are dynamically discounted without MC sims.
    """
    t0 = time.perf_counter()
    n = G.number_of_nodes()
    allowed = set(range(n)) if eligible_nodes is None else {int(u) for u in eligible_nodes if G.has_node(u)}
    k_eff = min(max(0, int(k)), len(allowed))
    if k_eff == 0:
        return [], 0.0

    r = np.ones(n, dtype=np.float64)
    dd = np.zeros(n, dtype=np.float64)
    for u in allowed:
        dd[u] = sum(float(G[u][w].get("weight", 0.1)) for w in G.successors(u))

    heap: List[Tuple[float, int]] = [(-dd[u], int(u)) for u in allowed]
    heapq.heapify(heap)
    chosen: List[int] = []
    chosen_set: set[int] = set()

    def _dec_target(target_v: int, old_r: float, new_r: float) -> None:
        diff = old_r - new_r
        if diff <= 1e-12:
            return
        for pred in G.predecessors(target_v):
            if pred in allowed and pred not in chosen_set:
                dd[pred] -= float(G[pred][target_v].get("weight", 0.1)) * diff

    while len(chosen) < k_eff and heap:
        neg_val, u = heapq.heappop(heap)
        if u in chosen_set:
            continue
        if abs(-neg_val - dd[u]) > 1e-9:
            heapq.heappush(heap, (-dd[u], u))
            continue
        chosen.append(u)
        chosen_set.add(u)
        if r[u] > 0.0:
            old_ru = float(r[u])
            r[u] = 0.0
            _dec_target(u, old_ru, 0.0)
        for w in G.successors(u):
            if w in chosen_set or r[w] <= 0.0:
                continue
            p_uw = float(G[u][w].get("weight", 0.1))
            old_rw = float(r[w])
            new_rw = old_rw * max(0.0, 1.0 - p_uw)
            r[w] = new_rw
            _dec_target(w, old_rw, new_rw)

    return chosen, time.perf_counter() - t0


def celf_pp_seeds(
    G: nx.DiGraph,
    k: int,
    mc_sims: int = 100,
    seed: int = 42,
    candidate_limit: int | None = None,
    simulator=None,
    eligible_nodes: Optional[List[int]] = None,
) -> Tuple[List[int], float, Dict[str, int]]:
    """
    CELF++ (Goyal, Lu, Lakshmanan, WWW 2011) exploiting submodularity lookahead
    with `prev_best` caching over fixed live-edge worlds (`FastICGraph`/`FastLTGraph`).
    """
    t0 = time.perf_counter()
    ic = simulator if simulator is not None else FastICGraph(G)
    nodes = list(G.nodes()) if eligible_nodes is None else [int(u) for u in eligible_nodes if G.has_node(u)]

    if candidate_limit is not None and len(nodes) > candidate_limit:
        one_hop = {
            u: sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u))
            for u in nodes
        }
        two_hop = {
            u: one_hop[u]
            + sum(float(G[u][v].get("weight", 0.1)) * one_hop.get(v, 0.0) for v in G.successors(u))
            for u in nodes
        }
        nodes = sorted(nodes, key=lambda u: two_hop[u], reverse=True)[:candidate_limit]

    if not isinstance(ic, (FastICGraph, FastLTGraph)):
        return celf_seeds(G, k, mc_sims=mc_sims, seed=seed, candidate_limit=candidate_limit, simulator=simulator, eligible_nodes=eligible_nodes)

    worlds = list(live_worlds(ic, mc_sims, seed))
    covered = [set() for _ in worlds]
    reach_cache = {}
    for u in nodes:
        r_u = []
        for world in worlds:
            r_u.append(frozenset(int(x) for x in breadth_first_order(world, u, return_predecessors=False)))
        reach_cache[int(u)] = r_u

    def marginal_over(u: int, extra_sets: Optional[List[frozenset]] = None) -> float:
        r_u = reach_cache[u]
        gain = 0
        if extra_sets is None:
            for w_idx, active in enumerate(covered):
                if u not in active:
                    gain += len(r_u[w_idx] - active)
        else:
            for w_idx, (active, ex) in enumerate(zip(covered, extra_sets)):
                if u not in active and u not in ex:
                    gain += len(r_u[w_idx] - active - ex)
        return gain / mc_sims

    # Heap entries: (-mg1, flag, u, mg2, prev_best)
    # Using [ -mg1, u, flag, mg2, prev_best ] cleanly
    heap: List[Tuple[float, int, int, float, Optional[int]]] = []
    mc_evals = 0
    best_u: Optional[int] = None
    for u in nodes:
        iu = int(u)
        mg1 = marginal_over(iu)
        mc_evals += 1
        if best_u is None:
            mg2 = 0.0
            pb = None
            best_u = iu
        else:
            mg2 = marginal_over(iu, reach_cache[best_u])
            mc_evals += 1
            pb = best_u
        heapq.heappush(heap, (-mg1, iu, 0, mg2, pb))
        if best_u is not None and iu != best_u and mg1 > 0:
            # Track running best in initial scan
            pass

    # Standard WWW'11 CELF++ loop tracking last_seed & cur_best
    seeds: List[int] = []
    last_seed: Optional[int] = None
    cur_best: Optional[int] = None
    cur_best_gain = -1.0
    for item in heap:
        if -item[0] > cur_best_gain:
            cur_best_gain = -item[0]
            cur_best = item[1]
    k_eff = min(k, len(nodes))

    while len(seeds) < k_eff and heap:
        neg_mg1, u, flag, mg2, pb = heapq.heappop(heap)
        if flag == len(seeds):
            for w_idx, active in enumerate(covered):
                active.update(reach_cache[u][w_idx])
            seeds.append(u)
            last_seed = u
            cur_best = None
            cur_best_gain = -1.0
            continue
        if pb == last_seed and pb is not None and flag == len(seeds) - 1:
            # Reuse lookahead mg2 directly!
            mg1 = mg2
            new_pb = cur_best
            mg2_new = marginal_over(u, reach_cache[new_pb]) if (new_pb is not None and new_pb != u) else mg1
            if new_pb is not None and new_pb != u:
                mc_evals += 1
        else:
            mg1 = marginal_over(u)
            mc_evals += 1
            new_pb = cur_best
            mg2_new = marginal_over(u, reach_cache[new_pb]) if (new_pb is not None and new_pb != u) else mg1
            if new_pb is not None and new_pb != u:
                mc_evals += 1
        if mg1 > cur_best_gain:
            cur_best_gain = mg1
            cur_best = u
        heapq.heappush(heap, (-mg1, u, len(seeds), mg2_new, new_pb))

    return seeds, time.perf_counter() - t0, {"mc_evaluations": mc_evals, "candidates_considered": len(nodes)}


def celf_seeds(
    G: nx.DiGraph,
    k: int,
    mc_sims: int = 100,
    seed: int = 42,
    candidate_limit: int | None = None,
    simulator=None,
    eligible_nodes: Optional[List[int]] = None,
) -> Tuple[List[int], float, Dict[str, int]]:
    """
    Cost-Effective Lazy Forward (CELF) greedy algorithm using FastICGraph (or a
    custom diffusion simulator such as FastLTGraph).

    Optionally restricts initial evaluation to `eligible_nodes` and top
    `candidate_limit` nodes by 2-hop weighted reachability when graphs are very large,
    while keeping exact CELF lazy heap semantics over the candidate pool.
    """
    t0 = time.perf_counter()
    ic = simulator if simulator is not None else FastICGraph(G)
    nodes = list(G.nodes()) if eligible_nodes is None else [int(u) for u in eligible_nodes if G.has_node(u)]

    if candidate_limit is not None and len(nodes) > candidate_limit:
        # 2-hop weighted out-reachability score to prune completely isolated/low-degree nodes
        one_hop = {
            u: sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u))
            for u in nodes
        }
        two_hop = {
            u: one_hop[u]
            + sum(float(G[u][v].get("weight", 0.1)) * one_hop.get(v, 0.0) for v in G.successors(u))
            for u in nodes
        }
        nodes = sorted(nodes, key=lambda u: two_hop[u], reverse=True)[:candidate_limit]

    # Max-heap via negated marginal gain: (-marginal_gain, node_id, last_updated_step)
    heap: List[Tuple[float, int, int]] = []
    mc_evals = 0

    # Fixed live-edge worlds give a submodular empirical coverage objective.
    if isinstance(ic, (FastICGraph, FastLTGraph)):
        worlds = list(live_worlds(ic, mc_sims, seed))
        covered = [set() for _ in worlds]

        def marginal(u):
            gain = 0
            for world, active in zip(worlds, covered):
                if u not in active:
                    reached = breadth_first_order(world, u, return_predecessors=False)
                    gain += sum(v not in active for v in reached)
            return gain / mc_sims

        def commit(u):
            for world, active in zip(worlds, covered):
                if u not in active:
                    active.update(breadth_first_order(world, u, return_predecessors=False))
    else:
        # Preserve the custom simulator interface for deterministic spread oracles.
        def marginal(u):
            return ic.estimate_spread(seeds + [u], mc_sims=mc_sims, seed=seed) - current_spread

        def commit(u):
            pass

    seeds = []
    current_spread = 0.0
    for u in nodes:
        heapq.heappush(heap, (-marginal(u), int(u), 0))
        mc_evals += 1
    while len(seeds) < min(k, len(nodes)) and heap:
        neg_gain, u, last_step = heapq.heappop(heap)
        if last_step == len(seeds):
            commit(u)
            seeds.append(u)
            current_spread -= neg_gain
        else:
            heapq.heappush(heap, (-marginal(u), u, len(seeds)))
            mc_evals += 1

    elapsed = time.perf_counter() - t0
    stats = {"mc_evaluations": mc_evals, "candidates_considered": len(nodes)}
    return seeds, elapsed, stats


def _sample_rr_sets(
    rev_adj: List[List[Tuple[int, float]]],
    n: int,
    count: int,
    rng: np.random.Generator,
) -> List[List[int]]:
    """Sample `count` Reverse Reachable (RR) sets under Independent Cascade."""
    rr_sets: List[List[int]] = []
    roots = rng.integers(0, n, size=count)
    for root in roots:
        r_int = int(root)
        visited = {r_int}
        queue = [r_int]
        q_idx = 0
        while q_idx < len(queue):
            curr = queue[q_idx]
            q_idx += 1
            for prev_u, prob in rev_adj[curr]:
                if prev_u not in visited and rng.random() < prob:
                    visited.add(prev_u)
                    queue.append(prev_u)
        rr_sets.append(queue)
    return rr_sets


def _max_cover_rr(rr_sets: List[List[int]], n: int, k: int) -> Tuple[List[int], float]:
    """Greedy maximum coverage over RR sets, returning (seeds, covered_fraction)."""
    node_to_rr: List[List[int]] = [[] for _ in range(n)]
    for rr_idx, rr in enumerate(rr_sets):
        for u in rr:
            node_to_rr[u].append(rr_idx)

    deg = [len(node_to_rr[u]) for u in range(n)]
    heap: List[Tuple[int, int]] = [(-deg[u], u) for u in range(n) if deg[u] > 0]
    heapq.heapify(heap)

    covered = [False] * len(rr_sets)
    seeds: List[int] = []
    total_covered = 0

    while len(seeds) < min(k, n) and heap:
        neg_gain, u = heapq.heappop(heap)
        if deg[u] != -neg_gain:
            heapq.heappush(heap, (-deg[u], u))
            continue
        if deg[u] <= 0:
            break
        seeds.append(u)
        total_covered += deg[u]
        for rr_idx in node_to_rr[u]:
            if not covered[rr_idx]:
                covered[rr_idx] = True
                for w in rr_sets[rr_idx]:
                    if w != u:
                        deg[w] -= 1
        deg[u] = 0

    if len(seeds) < min(k, n):
        chosen = set(seeds)
        for u in range(n):
            if u not in chosen:
                seeds.append(u)
                if len(seeds) >= min(k, n):
                    break

    frac = float(total_covered) / float(max(1, len(rr_sets)))
    return seeds, frac


def imm_seeds(
    G: nx.DiGraph,
    k: int,
    eps: float = 0.25,
    ell: float = 1.0,
    seed: int = 42,
    max_rr: int = 80000,
) -> Tuple[List[int], float, Dict[str, int]]:
    """
    Influence Maximization via Martingales (IMM; Tang, Shi & Xiao, SIGMOD 2015).
    The RR sample cap can truncate the theoretical sampling requirement.
    """
    t0 = time.perf_counter()
    n = G.number_of_nodes()
    k_eff = min(k, n)
    rng = np.random.default_rng(seed)

    rev_adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, data in G.edges(data=True):
        rev_adj[int(v)].append((int(u), float(data.get("weight", 0.1))))

    log_comb = math.lgamma(n + 1) - math.lgamma(k_eff + 1) - math.lgamma(n - k_eff + 1)
    ell_eff = ell * (1.0 + math.log(2.0) / max(1e-9, math.log(max(2, n))))

    # Phase 1: Martingale estimation of OPT lower bound
    rr_sets: List[List[int]] = []
    lb = 1.0
    eps_p = math.sqrt(2.0) * eps
    log_n = math.log(max(2, n))
    lambda_p = ((2.0 + 2.0 / 3.0 * eps_p) * (log_comb + ell_eff * log_n + math.log(max(2.0, math.log2(max(2, n))))) * n) / (eps_p ** 2)

    max_i = max(1, int(math.log2(max(2, n))))
    for i in range(1, max_i):
        x = n / (2.0 ** i)
        theta_i = int(math.ceil(lambda_p / max(1.0, x)))
        theta_i = min(theta_i, max_rr)
        if theta_i > len(rr_sets):
            rr_sets.extend(_sample_rr_sets(rev_adj, n, theta_i - len(rr_sets), rng))
        _, frac = _max_cover_rr(rr_sets, n, k_eff)
        if n * frac >= (1.0 + eps_p) * x or theta_i >= max_rr:
            lb = max(1.0, (n * frac) / (1.0 + eps_p))
            break

    # Phase 2: Final RR-set count and greedy selection
    e_const = math.e
    alpha = math.sqrt(ell_eff * log_n + math.log(2.0))
    beta = math.sqrt((1.0 - 1.0 / e_const) * (log_comb + ell_eff * log_n + math.log(2.0)))
    lambda_star = 2.0 * n * (((1.0 - 1.0 / e_const) * alpha + beta) ** 2) / (eps ** 2)
    theta = int(min(max_rr, math.ceil(lambda_star / max(1.0, lb))))
    if theta > len(rr_sets):
        rr_sets.extend(_sample_rr_sets(rev_adj, n, theta - len(rr_sets), rng))

    seeds, _ = _max_cover_rr(rr_sets, n, k_eff)
    elapsed = time.perf_counter() - t0
    return seeds, elapsed, {"rr_sets": len(rr_sets)}


def static_freeze_seeds(
    initial_global_seeds: List[int],
    cur_G: nx.DiGraph,
    k: int,
) -> Tuple[List[int], float]:
    """
    Carry forward initial T1 seeds via global_id onto cur_G (backfilling departed
    nodes by weighted out-degree), serving as a non-adaptive static baseline.
    """
    t0 = time.perf_counter()
    gid_to_local = {
        int(cur_G.nodes[u].get("global_id", u)): int(u)
        for u in range(cur_G.number_of_nodes())
    }
    seeds: List[int] = []
    seen = set()
    for gid in initial_global_seeds:
        lu = gid_to_local.get(int(gid))
        if lu is not None and lu not in seen:
            seeds.append(lu)
            seen.add(lu)
            if len(seeds) >= k:
                break

    if len(seeds) < min(k, cur_G.number_of_nodes()):
        deg_ranked, _ = degree_seeds(cur_G, cur_G.number_of_nodes())
        for u in deg_ranked:
            if u not in seen:
                seeds.append(u)
                seen.add(u)
                if len(seeds) >= min(k, cur_G.number_of_nodes()):
                    break
    return seeds, time.perf_counter() - t0


def ubi_seeds(
    cur_G: nx.DiGraph,
    k: int,
    prev_global_seeds: Optional[List[int]] = None,
    mc_sims: int = 80,
    candidate_limit: int = 80,
    max_swaps: int = 12,
    seed: int = 42,
) -> Tuple[List[int], float, Dict[str, int]]:
    """
    Snapshot Interchange Baseline (inspired by UBI; Song et al., IEEE TKDE 2017):
    Initializes from surviving T_{t-1} seeds (or weighted degree at T1) and
    performs greedy 1-for-1 interchange swaps over top reachability candidates.
    """
    t0 = time.perf_counter()
    ic = FastICGraph(cur_G)
    if prev_global_seeds:
        cur_seeds, _ = static_freeze_seeds(prev_global_seeds, cur_G, k)
    else:
        cur_seeds, _ = degree_seeds(cur_G, k)

    cur_spread = ic.estimate_spread(cur_seeds, mc_sims=mc_sims, seed=seed)
    deg_cands, _ = degree_seeds(cur_G, min(candidate_limit, cur_G.number_of_nodes()))

    evals = 1
    swaps = 0
    cur_set = set(cur_seeds)
    for cand in deg_cands:
        if cand in cur_set or swaps >= max_swaps:
            continue
        best_spread = cur_spread
        best_replace_idx = -1
        for idx in range(len(cur_seeds)):
            trial = list(cur_seeds)
            trial[idx] = cand
            sp = ic.estimate_spread(trial, mc_sims=mc_sims, seed=seed + (swaps + 1) * 1000)
            evals += 1
            if sp > best_spread + 0.5:
                best_spread = sp
                best_replace_idx = idx
        if best_replace_idx >= 0:
            cur_set.remove(cur_seeds[best_replace_idx])
            cur_seeds[best_replace_idx] = cand
            cur_set.add(cand)
            cur_spread = best_spread
            swaps += 1

    elapsed = time.perf_counter() - t0
    return cur_seeds, elapsed, {"mc_evaluations": evals, "swaps": swaps}


def imm_cpp_seeds(
    G: nx.DiGraph,
    k: int,
    eps: float = 0.25,
    seed: int = 42,
    max_rr: int = 80000,
) -> Tuple[List[int], float, Dict[str, float]]:
    """Run compiled C++ (-O3) native IMM binary on G, separating prep vs solver time."""
    import subprocess
    import tempfile
    from pathlib import Path

    bin_path = Path(__file__).resolve().parent / "cpp_imm" / "imm_solver"
    if not bin_path.exists():
        raise FileNotFoundError(f"Compiled C++ IMM binary missing at {bin_path}")

    t_prep0 = time.perf_counter()
    n = G.number_of_nodes()
    edges = [(int(u), int(v), float(d.get("weight", 0.1))) for u, v, d in G.edges(data=True)]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tmp_path = tf.name
        tf.write(f"{n} {len(edges)}\n")
        for u, v, p in edges:
            tf.write(f"{u} {v} {p:.6f}\n")
    prep_sec = time.perf_counter() - t_prep0

    try:
        t_solve0 = time.perf_counter()
        out = subprocess.check_output(
            [str(bin_path), tmp_path, str(int(k)), str(float(eps)), str(int(seed)), str(int(max_rr))],
            text=True,
        ).strip()
        solve_sec = time.perf_counter() - t_solve0
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    parts = [int(x) for x in out.split()]
    rr_cnt = parts[0] if parts else 0
    seeds = parts[1 : 1 + min(k, n)]
    return seeds, solve_sec, {"rr_sets": rr_cnt, "prep_sec": prep_sec, "total_sec": prep_sec + solve_sec}
