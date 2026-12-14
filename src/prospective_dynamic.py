"""
Prospective Dynamic Influence Maximization Evaluation (strictly causal prefix -> future):
  1. Decisions at step t observe ONLY prefix events (ts <= bounds[t][1]).
  2. Eligibility is restricted strictly to global IDs observed up to bounds[t][1].
  3. Evaluation scores strictly on future events (ts > bounds[t][1]).
  4. Compares Static-Freeze, Recomputed Degree, Recomputed Fixed-World CELF,
     adapted GLIE, GLIE-GT (Memory Reset), and GLIE-GT (With Memory) across
     both equal-event and equal-duration window partitions, plus both Per-Window
     Refresh (k=15) and Cumulative Staged (K=15 unique seeds across 4 decisions) regimes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon

from src.baselines import celf_seeds, degree_seeds, imm_cpp_seeds, ubi_seeds
from src.data_loader import (
    _compute_window_bins,
    assign_weighted_cascade_probs,
    download_snap_dataset,
    load_dynamic_snapshots,
)
from src.ic_simulator import FastICGraph, TimeRespectingICGraph
from src.live_edges import live_worlds
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    align_prev_node_states,
    graph_to_tensor_data,
    neural_adaptive_select,
)
from scipy.sparse.csgraph import breadth_first_order

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_prefix_and_future_splits(
    dataset_name: str,
    num_windows: int = 5,
    window_mode: str = "equal_events",
) -> Tuple[int, List[Dict]]:
    """
    Build strictly causal window splits:
      For t in 0..(num_windows-2):
        - observed_graph: active nodes & WC weights over events with ts <= t_end[t]
        - future_window_graph: global-indexed [0..n_total-1] graph over W_{t+1} events ONLY
        - future_events: chronological events with ts > t_end[t] (for TimeRespectingICGraph)
        - telemetry: active_users, new_arrivals, returning_users for window W_{t+1} & W_t
    """
    txt_path = download_snap_dataset(dataset_name)
    edges_with_ts: List[Tuple[int, int, int]] = []
    all_nodes: Set[int] = set()
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            u, v, ts = int(parts[0]), int(parts[1]), int(parts[2])
            if u == v:
                continue
            edges_with_ts.append((u, v, ts))
            all_nodes.add(u)
            all_nodes.add(v)

    edges_with_ts.sort(key=lambda x: x[2])
    node_map = {old_id: idx for idx, old_id in enumerate(sorted(all_nodes))}
    n_total = len(node_map)
    events = [(node_map[u], node_map[v], ts) for u, v, ts in edges_with_ts]
    timestamps = np.array([e[2] for e in events], dtype=np.int64)
    bins = _compute_window_bins(timestamps, num_windows, window_mode)

    # Compute telemetry per window first
    window_meta: List[Dict] = []
    seen_so_far: Set[int] = set()
    for w_idx, idxs in enumerate(bins):
        w_edges = [(events[int(i)][0], events[int(i)][1]) for i in idxs]
        w_users = {u for u, _ in w_edges} | {v for _, v in w_edges}
        new_arrivals = len(w_users - seen_so_far)
        returning = len(w_users & seen_so_far)
        seen_so_far.update(w_users)
        window_meta.append(
            {
                "window": w_idx + 1,
                "num_events": int(len(idxs)),
                "unique_edges": len(set(w_edges)),
                "active_users": len(w_users),
                "new_arrivals": new_arrivals,
                "returning_users": returning,
                "t_start": int(timestamps[idxs[0]]) if len(idxs) else None,
                "t_end": int(timestamps[idxs[-1]]) if len(idxs) else None,
            }
        )

    # Filter out non-empty trailing decisions
    non_empty_indices = [i for i, arr in enumerate(bins) if len(arr) > 0]
    decisions: List[Dict] = []
    cum_events: List[Tuple[int, int]] = []
    known_gids: Set[int] = set()
    last_active_ts: Dict[int, int] = {}

    for pos in range(len(non_empty_indices) - 1):
        w_cur = non_empty_indices[pos]
        w_next = non_empty_indices[pos + 1]
        cur_win_edges: Set[Tuple[int, int]] = set()
        recent_out_map: Dict[int, int] = {}
        for i in bins[w_cur]:
            u, v, ts_ev = events[int(i)]
            cum_events.append((u, v))
            known_gids.add(u)
            known_gids.add(v)
            last_active_ts[u] = max(last_active_ts.get(u, int(ts_ev)), int(ts_ev))
            if (u, v) not in cur_win_edges:
                cur_win_edges.add((u, v))
                recent_out_map[u] = recent_out_map.get(u, 0) + 1

        t_cut = int(timestamps[bins[w_cur][-1]])
        # Observed prefix graph (contiguous relabeled, with `global_id` stored)
        G_raw = nx.DiGraph()
        sorted_known = sorted(known_gids)
        G_raw.add_nodes_from(sorted_known)
        G_raw.add_edges_from(cum_events)
        G_obs = nx.DiGraph()
        g_to_loc = {gid: loc for loc, gid in enumerate(sorted_known)}
        G_obs.add_nodes_from(range(len(sorted_known)))
        for gid, loc in g_to_loc.items():
            G_obs.nodes[loc]["global_id"] = gid
        G_obs.add_edges_from((g_to_loc[u], g_to_loc[v]) for u, v in cum_events)
        assign_weighted_cascade_probs(G_obs)

        # Strictly future next-window graph (indexed over all 0..n_total-1 global IDs)
        t_next_start = int(timestamps[bins[w_next][0]])
        if t_next_start <= t_cut:
            raise AssertionError(
                f"Temporal boundary violation in {dataset_name} ({window_mode}): "
                f"next_start={t_next_start} <= t_cut={t_cut}"
            )
        next_edges = [(events[int(i)][0], events[int(i)][1]) for i in bins[w_next] if events[int(i)][2] > t_cut]
        G_next = nx.DiGraph()
        G_next.add_nodes_from(range(n_total))
        G_next.add_edges_from(next_edges)
        assign_weighted_cascade_probs(G_next)
        next_out_active = {u for u in range(n_total) if G_next.out_degree(u) > 0}

        decisions.append(
            {
                "decision_step": len(decisions) + 1,
                "prefix_through_window": w_cur + 1,
                "target_window": w_next + 1,
                "t_cut": t_cut,
                "target_t_start": t_next_start,
                "target_t_end": int(timestamps[bins[w_next][-1]]),
                "observed_graph": G_obs,
                "g_to_loc": g_to_loc,
                "loc_to_g": {loc: gid for gid, loc in g_to_loc.items()},
                "eligible_global_ids": sorted_known,
                "recent_window_deg": {gid: float(recent_out_map.get(gid, 0)) for gid in sorted_known},
                "dormancy_age": {
                    gid: float(max(0, t_cut - last_active_ts.get(gid, t_cut))) / 86400.0
                    for gid in sorted_known
                },
                "future_window_graph": G_next,
                "future_window_active_senders": next_out_active,
                "future_events": [e for e in events if e[2] > t_cut],
                "window_telemetry": window_meta,
            }
        )
    return n_total, decisions


def paired_reach_per_world(
    simulator: FastICGraph,
    seed_sets: List[List[int]],
    trials: int,
    seed: int,
) -> np.ndarray:
    """Return [M_methods, trials] array of per-world activation counts on identical worlds."""
    m = len(seed_sets)
    out = np.zeros((m, trials), dtype=np.float64)
    for w_idx, world in enumerate(live_worlds(simulator, trials, seed, seed_sets)):
        for i in range(m):
            reached = breadth_first_order(world, simulator.num_nodes + i, return_predecessors=False)
            out[i, w_idx] = float(len(reached) - 1)
    return out


def select_prospective_seeds(
    policy: str,
    decision: Dict,
    budget: int,
    glie: Optional[GLIEEstimator] = None,
    glie_gt: Optional[GLIEGraphTransformer] = None,
    blocked_global_ids: Optional[Set[int]] = None,
    frozen_global_ids: Optional[List[int]] = None,
    prev_global_seeds: Optional[Set[int]] = None,
    prev_global_outdeg: Optional[Dict[int, float]] = None,
    prev_obs_graph: Optional[nx.DiGraph] = None,
    prev_node_state: Optional[torch.Tensor] = None,
    celf_mc: int = 150,
    block_size: int = 1,
) -> Tuple[List[int], float, Dict]:
    """
    Strictly causal policy selector returning global_id seeds chosen ONLY from
    `observed_graph` & `eligible_global_ids` minus `blocked_global_ids`.
    """
    G_obs: nx.DiGraph = decision["observed_graph"]
    loc_to_g: Dict[int, int] = decision["loc_to_g"]
    g_to_loc: Dict[int, int] = decision["g_to_loc"]
    blocked = blocked_global_ids or set()
    eligible_locs = [loc for gid, loc in g_to_loc.items() if gid not in blocked]

    t0 = time.perf_counter()
    if policy == "Static-Freeze":
        # Choose only from known frozen seeds (respecting causal eligibility)
        picks = [int(g) for g in (frozen_global_ids or []) if g in g_to_loc and g not in blocked][:budget]
        if len(picks) < min(budget, len(eligible_locs)):
            deg_locs, _ = degree_seeds(G_obs, len(eligible_locs), eligible_nodes=eligible_locs)
            for lu in deg_locs:
                gid = loc_to_g[lu]
                if gid not in picks:
                    picks.append(gid)
                    if len(picks) >= budget:
                        break
        return picks, time.perf_counter() - t0, {}

    if policy == "Degree":
        locs, rt = degree_seeds(G_obs, budget, eligible_nodes=eligible_locs)
        return [loc_to_g[lu] for lu in locs], rt, {}

    if policy == "IMM (C++)":
        k_req = min(G_obs.number_of_nodes(), budget + len(blocked))
        locs, rt, stats = imm_cpp_seeds(G_obs, k_req, eps=0.25, seed=42 + decision["decision_step"], max_rr=60000)
        allowed_loc_set = set(eligible_locs)
        filtered = [loc_to_g[lu] for lu in locs if lu in allowed_loc_set][:budget]
        if len(filtered) < min(budget, len(eligible_locs)):
            deg_locs, _ = degree_seeds(G_obs, len(eligible_locs), eligible_nodes=eligible_locs)
            for lu in deg_locs:
                g = loc_to_g[lu]
                if g not in filtered:
                    filtered.append(g)
                    if len(filtered) >= min(budget, len(eligible_locs)):
                        break
        return filtered, rt, stats

    if policy == "UBI":
        prev_locs = [g_to_loc[g] for g in (prev_global_seeds or set()) if g in g_to_loc and g not in blocked]
        locs, rt, stats = ubi_seeds(
            G_obs, budget, prev_global_seeds=prev_locs or None, mc_sims=60, candidate_limit=60, max_swaps=8, seed=42
        )
        allowed_loc_set = set(eligible_locs)
        filtered = [loc_to_g[lu] for lu in locs if lu in allowed_loc_set][:budget]
        if len(filtered) < min(budget, len(eligible_locs)):
            deg_locs, _ = degree_seeds(G_obs, len(eligible_locs), eligible_nodes=eligible_locs)
            for lu in deg_locs:
                g = loc_to_g[lu]
                if g not in filtered:
                    filtered.append(g)
                    if len(filtered) >= min(budget, len(eligible_locs)):
                        break
        return filtered, rt, stats

    if policy == "CELF":
        locs, rt, stats = celf_seeds(
            G_obs,
            budget,
            mc_sims=celf_mc,
            seed=42 + decision["decision_step"],
            candidate_limit=250,
            eligible_nodes=eligible_locs,
        )
        return [loc_to_g[lu] for lu in locs], rt, stats

    if policy == "GLIE":
        assert glie is not None
        locs, rt, info = neural_adaptive_select(
            glie, G_obs, budget, top_m_verify=8, device=str(DEVICE), eligible_nodes=eligible_locs
        )
        return [loc_to_g[lu] for lu in locs], rt, info

    if policy in ("GLIE-GT (NoMem)", "GLIE-GT (Mem)"):
        assert glie_gt is not None
        n_obs = G_obs.number_of_nodes()
        use_mem = policy == "GLIE-GT (Mem)" and prev_obs_graph is not None and prev_node_state is not None
        prev_seed_arr = None
        prev_deg_arr = None
        aligned_h = None
        if use_mem:
            prev_seed_arr = np.zeros(n_obs, dtype=np.float32)
            prev_deg_arr = np.zeros(n_obs, dtype=np.float32)
            for lu in range(n_obs):
                gid = loc_to_g[lu]
                if prev_global_seeds and gid in prev_global_seeds:
                    prev_seed_arr[lu] = 1.0
                if prev_global_outdeg:
                    prev_deg_arr[lu] = prev_global_outdeg.get(gid, 0.0)
            aligned_h = align_prev_node_states(prev_obs_graph, prev_node_state, G_obs, device=DEVICE)

        locs, rt, info = neural_adaptive_select(
            glie_gt,
            G_obs,
            budget,
            prev_seed_mask=prev_seed_arr,
            prev_out_deg=prev_deg_arr,
            prev_node_state=aligned_h,
            top_m_verify=8,
            block_size=block_size,
            device=str(DEVICE),
            eligible_nodes=eligible_locs,
        )
        sel_gids = [loc_to_g[lu] for lu in locs]
        extra: Dict = dict(info)
        if policy == "GLIE-GT (Mem)":
            # Extract H_t strictly on G_obs under selected prefix seeds (without seeing future events!)
            cur_deg = {loc_to_g[lu]: float(G_obs.out_degree(lu)) for lu in range(n_obs)}
            gt_data = graph_to_tensor_data(
                G_obs,
                prev_seed_mask=prev_seed_arr,
                prev_out_deg=prev_deg_arr,
                prev_node_state=aligned_h,
                device=DEVICE,
            )
            mask = torch.zeros((1, n_obs), dtype=torch.float32, device=DEVICE)
            for lu in locs:
                mask[0, lu] = 1.0
            extra["next_h"] = glie_gt.extract_node_states(gt_data, mask)
            extra["next_deg"] = cur_deg
        return sel_gids, rt, extra

    raise ValueError(f"Unknown policy '{policy}'")


def evaluate_prospective_dataset(
    dataset_name: str,
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    window_mode: str = "equal_events",
    per_window_budget: int = 15,
    total_staged_budget: int = 15,
    mc_worlds_per_block: int = 200,
    num_blocks: int = 5,
    celf_mc: int = 120,
    include_ubi: bool = True,
) -> Dict:
    """
    Run prospective Regime A (k=15/step) and Regime B (K=15 staged unique seeds)
    on `dataset_name` under `window_mode`, returning paired comparisons + telemetry.
    """
    n_total, decisions = load_prefix_and_future_splits(dataset_name, num_windows=5, window_mode=window_mode)
    policies = (
        ["Static-Freeze", "Degree", "UBI", "CELF", "IMM (C++)", "GLIE", "GLIE-GT (NoMem)", "GLIE-GT (Mem)"]
        if include_ubi
        else ["Static-Freeze", "Degree", "CELF", "IMM (C++)", "GLIE", "GLIE-GT (NoMem)", "GLIE-GT (Mem)"]
    )

    # ---------------- Regime A: Per-Window Refresh (k = 15 on W_{<=t} -> W_{t+1}) ----------------
    frozen_seeds_a: Optional[List[int]] = None
    prev_h_a: Optional[torch.Tensor] = None
    prev_G_a: Optional[nx.DiGraph] = None
    prev_gids_a: Set[int] = set()
    prev_deg_a: Dict[int, float] = {}
    prev_selected_by_pol: Dict[str, Set[int]] = {p: set() for p in policies}

    regime_a_steps: List[Dict] = []
    # Keep track of per-block paired means across decisions for paired diff analysis
    agg_block_spreads_a: Dict[str, List[np.ndarray]] = {p: [] for p in policies}
    agg_inactivity_a: Dict[str, List[float]] = {p: [] for p in policies}
    agg_repeat_a: Dict[str, List[float]] = {p: [] for p in policies}
    agg_times_a: Dict[str, List[float]] = {p: [] for p in policies}

    for dec in decisions:
        G_obs = dec["observed_graph"]
        G_fut = dec["future_window_graph"]
        active_fut = dec["future_window_active_senders"]
        sim_fut = FastICGraph(G_fut)

        # Freeze initial W1 CELF seed set once as the Static-Freeze anchor
        if frozen_seeds_a is None:
            frozen_seeds_a, _, _ = select_prospective_seeds(
                "CELF", dec, per_window_budget, celf_mc=celf_mc
            )

        selected_map: Dict[str, List[int]] = {}
        runtimes_map: Dict[str, float] = {}
        for pol in policies:
            p_gids = prev_selected_by_pol.get("UBI") if pol == "UBI" else prev_gids_a
            gids, rt, extra = select_prospective_seeds(
                pol,
                dec,
                per_window_budget,
                glie=glie,
                glie_gt=glie_gt,
                frozen_global_ids=frozen_seeds_a,
                prev_global_seeds=p_gids,
                prev_global_outdeg=prev_deg_a,
                prev_obs_graph=prev_G_a,
                prev_node_state=prev_h_a,
                celf_mc=celf_mc,
            )
            selected_map[pol] = gids
            runtimes_map[pol] = rt
            if pol == "GLIE-GT (Mem)":
                prev_h_a = extra.get("next_h")
                prev_deg_a = extra.get("next_deg", {})
                prev_gids_a = set(gids)
                prev_G_a = G_obs

        # Paired future evaluation over 5 blocks x `mc_worlds_per_block` shared worlds
        seed_lists = [selected_map[p] for p in policies]
        step_block_means = np.zeros((len(policies), num_blocks), dtype=np.float64)
        for b_idx in range(num_blocks):
            w_arr = paired_reach_per_world(
                sim_fut, seed_lists, trials=mc_worlds_per_block, seed=700 + dec["decision_step"] * 20 + b_idx
            )
            step_block_means[:, b_idx] = w_arr.mean(axis=1)

        step_entry = {
            "decision_step": dec["decision_step"],
            "prefix_windows": f"W1..W{dec['prefix_through_window']}",
            "target_window": f"W{dec['target_window']}",
            "eligible_nodes": len(dec["eligible_global_ids"]),
            "methods": {},
        }
        mem_blocks = step_block_means[policies.index("GLIE-GT (Mem)")]
        for idx, pol in enumerate(policies):
            gids = selected_map[pol]
            gids_set = set(gids)
            inactive_cnt = sum(1 for g in gids if g not in active_fut)
            inactive_pct = 100.0 * inactive_cnt / max(1, len(gids))
            repeat_pct = (
                100.0 * len(gids_set & prev_selected_by_pol[pol]) / max(1, len(gids))
                if dec["decision_step"] > 1
                else 0.0
            )
            prev_selected_by_pol[pol] = gids_set

            b_vals = step_block_means[idx]
            diff_vs_mem = b_vals - mem_blocks
            agg_block_spreads_a[pol].append(b_vals)
            agg_inactivity_a[pol].append(inactive_pct)
            agg_repeat_a[pol].append(repeat_pct)
            agg_times_a[pol].append(runtimes_map[pol])

            step_entry["methods"][pol] = {
                "selected_global_ids": gids,
                "future_spread_mean": round(float(np.mean(b_vals)), 2),
                "future_spread_std": round(float(np.std(b_vals)), 2),
                "diff_vs_glie_gt_mem": round(float(np.mean(mem_blocks - b_vals)), 2),
                "runtime_sec": round(float(runtimes_map[pol]), 4),
                "subsequently_inactive_count": inactive_cnt,
                "subsequently_inactive_pct": round(inactive_pct, 1),
                "repeat_selection_pct": round(repeat_pct, 1),
            }
        regime_a_steps.append(step_entry)

    regime_a_summary: Dict[str, Dict] = {}
    mem_all = np.mean(agg_block_spreads_a["GLIE-GT (Mem)"], axis=0)
    for pol in policies:
        mean_per_block = np.mean(agg_block_spreads_a[pol], axis=0)
        diffs = mem_all - mean_per_block
        p_val = None
        if pol != "GLIE-GT (Mem)":
            try:
                _, pv = wilcoxon(mem_all, mean_per_block)
                p_val = round(float(pv), 4)
            except ValueError:
                p_val = 1.0
        regime_a_summary[pol] = {
            "mean_future_spread": round(float(np.mean(mean_per_block)), 2),
            "std_future_spread": round(float(np.std(mean_per_block)), 2),
            "paired_diff_glie_gt_mem_minus_method": round(float(np.mean(diffs)), 2),
            "paired_diff_std": round(float(np.std(diffs)), 2),
            "wilcoxon_p_vs_mem": p_val,
            "mean_runtime_sec": round(float(np.mean(agg_times_a[pol])), 4),
            "mean_inactive_pct": round(float(np.mean(agg_inactivity_a[pol])), 1),
            "mean_repeat_pct": round(float(np.mean(agg_repeat_a[pol][1:])) if len(agg_repeat_a[pol]) > 1 else 0.0, 1),
        }

    # ---------------- Regime B: Cumulative Staged Campaign Budget (15 UNIQUE seeds across 4 future waves) ----------------
    # Split total_staged_budget across len(decisions) evenly (e.g., [4, 4, 4, 3] = 15 for 4 future windows)
    n_dec = len(decisions)
    base_k, rem_k = divmod(total_staged_budget, max(1, n_dec))
    step_budgets = [base_k + (1 if i < rem_k else 0) for i in range(n_dec)]

    t_first_future = decisions[0]["t_cut"] if decisions else 0
    stream_events = decisions[0]["future_events"] if decisions else []
    p_stream = 0.08 if dataset_name == "CollegeMsg" else (0.02 if "email" in dataset_name else 0.05)
    tric = TimeRespectingICGraph(n_total, stream_events, edge_prob=p_stream)

    staged_schedules: Dict[str, List[Tuple[int, List[int]]]] = {p: [] for p in policies}
    staged_chosen: Dict[str, Set[int]] = {p: set() for p in policies}
    prev_h_b: Optional[torch.Tensor] = None
    prev_G_b: Optional[nx.DiGraph] = None
    prev_gids_b: Set[int] = set()
    prev_deg_b: Dict[int, float] = {}

    for step_idx, (dec, k_s) in enumerate(zip(decisions, step_budgets)):
        if k_s <= 0:
            continue
        for pol in policies:
            if pol == "Static-Freeze":
                if step_idx == 0:
                    # Static-Freeze spends full K=15 budget immediately after observing W1 (at future start)
                    picks = list(frozen_seeds_a or [])[:total_staged_budget]
                    staged_schedules[pol].append((dec["target_t_start"], picks))
                    staged_chosen[pol].update(picks)
                continue

            gids, _, extra = select_prospective_seeds(
                pol,
                dec,
                k_s,
                glie=glie,
                glie_gt=glie_gt,
                blocked_global_ids=staged_chosen[pol],
                prev_global_seeds=prev_gids_b,
                prev_global_outdeg=prev_deg_b,
                prev_obs_graph=prev_G_b,
                prev_node_state=prev_h_b,
                celf_mc=celf_mc,
            )
            staged_chosen[pol].update(gids)
            staged_schedules[pol].append((dec["target_t_start"], gids))
            if pol == "GLIE-GT (Mem)":
                prev_h_b = extra.get("next_h")
                prev_deg_b = extra.get("next_deg", {})
                prev_gids_b = set(staged_chosen[pol])
                prev_G_b = dec["observed_graph"]

    # Score all policies strictly on chronological future events (ts > t_cut_0) with shared trial seeds
    regime_b_summary: Dict[str, Dict] = {}
    block_vals_b: Dict[str, List[float]] = {}
    for pol in policies:
        vals = [
            float(tric.estimate_spread(staged_schedules[pol], mc_sims=80, seed=900 + r)[0])
            for r in range(num_blocks)
        ]
        block_vals_b[pol] = vals
        regime_b_summary[pol] = {
            "total_unique_seeds": len(staged_chosen[pol]),
            "step_budgets": [len(s[1]) for s in staged_schedules[pol]],
            "mean_chronological_spread": round(float(np.mean(vals)), 2),
            "std_chronological_spread": round(float(np.std(vals)), 2),
            "edge_prob": p_stream,
        }
    mem_b_arr = np.array(block_vals_b["GLIE-GT (Mem)"])
    for pol in policies:
        diff_b = mem_b_arr - np.array(block_vals_b[pol])
        regime_b_summary[pol]["paired_diff_mem_minus_method"] = round(float(np.mean(diff_b)), 2)

    return {
        "dataset": dataset_name,
        "window_mode": window_mode,
        "num_global_nodes": n_total,
        "window_telemetry": decisions[0]["window_telemetry"] if decisions else [],
        "regime_a_per_window_refresh": {
            "budget_per_window": per_window_budget,
            "steps": regime_a_steps,
            "summary": regime_a_summary,
        },
        "regime_b_cumulative_staged": {
            "total_budget": total_staged_budget,
            "step_budgets": step_budgets,
            "first_future_cutoff_ts": int(t_first_future),
            "summary": regime_b_summary,
        },
    }


def run_prospective_suite(
    datasets: Sequence[str] = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"),
    window_modes: Sequence[str] = ("equal_events", "equal_duration"),
    mc_worlds_per_block: int = 200,
) -> Dict[str, Dict]:
    from src.evaluate import load_trained_models

    glie, glie_gt, _ = load_trained_models()
    out: Dict[str, Dict] = {}
    for ds in datasets:
        out[ds] = {}
        for mode in window_modes:
            n_mc = 100 if ds == "sx-mathoverflow" else mc_worlds_per_block
            print(f"\n[prospective] Evaluating {ds} ({mode}, mc={n_mc}x5) ...", flush=True)
            res = evaluate_prospective_dataset(
                ds, glie, glie_gt, window_mode=mode, mc_worlds_per_block=n_mc
            )
            out[ds][mode] = res
            for pol, s in res["regime_a_per_window_refresh"]["summary"].items():
                print(
                    f"  [Regime-A | {ds:22s} | {mode:14s}] {pol:16s}: "
                    f"spread={s['mean_future_spread']:7.2f} ± {s['std_future_spread']:4.2f} "
                    f"(mem_diff={s['paired_diff_glie_gt_mem_minus_method']:+6.2f}) | "
                    f"inact={s['mean_inactive_pct']:4.1f}% | t={s['mean_runtime_sec']:.3f}s",
                    flush=True,
                )
            for pol, s in res["regime_b_cumulative_staged"]["summary"].items():
                print(
                    f"  [Regime-B | {ds:22s} | {mode:14s}] {pol:16s}: "
                    f"stream_spread={s['mean_chronological_spread']:7.2f} ± {s['std_chronological_spread']:4.2f} "
                    f"(seeds={s['total_unique_seeds']}, diff={s['paired_diff_mem_minus_method']:+6.2f})",
                    flush=True,
                )
    return out
