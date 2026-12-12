"""
Controlled 2x2 Factorial Verdict Experiment separating:
  Factor A (Memory): Temporal state carry-over OFF (NoMem) vs ON (Mem, H_{t-1} -> H_t)
  Factor B (Block):  Block size b = 1 vs b = 4 (same frozen glie_gt.pt weights)

Compared against Fixed-World CELF and Degree ranking on identical histories, identical
future interactions, repeated timings on an idle 1-thread CPU, AND an untouched final period across:
  1. SocioPatterns High School 2013 (k=5, untouched day: 2013-12-05 -> 2013-12-06)
  2. SNAP Ask Ubuntu (k=5, 2015 months + untouched 2016 months: 2015-12 -> 2016-01 -> 2016-02)
  3. SNAP Temporal Streams: CollegeMsg, email-Eu-core-temporal, sx-mathoverflow (k=5 & k=15, W1..W3 vs untouched W5)
"""

from __future__ import annotations

import calendar
from collections import defaultdict
from datetime import datetime
import gzip
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon

from src.baselines import celf_seeds, degree_seeds
from src.data_loader import DATA_DIR, assign_weighted_cascade_probs
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEGraphTransformer,
    align_prev_node_states,
    graph_to_tensor_data,
    neural_adaptive_select,
)
from src.prospective_dynamic import load_prefix_and_future_splits, paired_reach_per_world
from src.run_manifest import CKPT_DIR, RESULTS_DIR, ROOT_DIR, create_run_dir, write_run_manifest

SCORE_PY = ROOT_DIR / "results" / "fresh-network-test" / "score.py"
_spec = importlib.util.spec_from_file_location("fresh_score_mod", str(SCORE_PY))
_score_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_score_mod)
time_respecting_score = _score_mod.score


ARMS = [
    "Degree",
    "CELF (Fixed-World)",
    "GLIE-GT (NoMem, b=1)",
    "GLIE-GT (Mem, b=1)",
    "GLIE-GT (NoMem, b=4)",
    "GLIE-GT (Mem, b=4)",
]


def _load_frozen_model(ckpt_path: Path) -> GLIEGraphTransformer:
    model = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.to("cpu").eval()
    return model


def _median_timed(fn, reps: int = 3) -> Tuple[object, float]:
    """Run explicit warm-up call + `reps` sequential 1-thread timings; return last output and median seconds."""
    _ = fn()
    times = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, round(float(np.median(times)), 4)


def _select_glie_gt_arm(
    model: GLIEGraphTransformer,
    graph: nx.DiGraph,
    ids: List[int],
    budget: int,
    use_mem: bool,
    block_size: int,
    prev_tuple: Optional[Tuple],
) -> Tuple[List[int], Optional[Tuple]]:
    prior_mask = prior_deg = aligned = None
    if use_mem and prev_tuple is not None:
        old_g, old_h, old_seeds, old_deg = prev_tuple
        prior_mask = np.asarray([gid in old_seeds for gid in ids], dtype=np.float32)
        prior_deg = np.asarray([old_deg.get(gid, 0.0) for gid in ids], dtype=np.float32)
        aligned = align_prev_node_states(old_g, old_h, graph, device="cpu")

    chosen, _, _ = neural_adaptive_select(
        model,
        graph,
        budget,
        prev_seed_mask=prior_mask,
        prev_out_deg=prior_deg,
        prev_node_state=aligned,
        top_m_verify=8,
        block_size=block_size,
        device="cpu",
    )
    chosen_ids = [int(ids[u]) for u in chosen]
    next_prev = None
    if use_mem:
        data = graph_to_tensor_data(graph, prior_mask, prior_deg, aligned, device="cpu")
        mask = torch.zeros((1, len(ids)), dtype=torch.float32)
        mask[0, chosen] = 1.0
        state = model.extract_node_states(data, mask)
        next_prev = (
            graph,
            state,
            set(chosen_ids),
            {gid: float(graph.out_degree(i)) for i, gid in enumerate(ids)},
        )
    return chosen_ids, next_prev


def _run_six_arms_timed(
    model: GLIEGraphTransformer,
    graph: nx.DiGraph,
    ids: List[int],
    budget: int,
    celf_seed: int,
    mem_states: Dict[str, Optional[Tuple]],
    reps: int = 3,
    celf_mc: int = 150,
) -> Tuple[Dict[str, List[int]], Dict[str, float], Dict[str, Optional[Tuple]]]:
    """Run all 6 arms on identical `graph` with warm-up + `reps` idle 1-thread CPU timings."""
    seeds_out: Dict[str, List[int]] = {}
    times_out: Dict[str, float] = {}

    def _deg():
        ranked = sorted(graph, key=lambda u: (-graph.out_degree(u), int(ids[u])))
        return [int(ids[u]) for u in ranked[:budget]]

    def _celf():
        locs, _, _ = celf_seeds(graph, budget, mc_sims=celf_mc, seed=celf_seed, candidate_limit=250)
        return [int(ids[u]) for u in locs]

    seeds_out["Degree"], times_out["Degree"] = _median_timed(_deg, reps=reps)
    seeds_out["CELF (Fixed-World)"], times_out["CELF (Fixed-World)"] = _median_timed(_celf, reps=reps)

    next_states = dict(mem_states)
    for use_mem, b_sz, arm_name in [
        (False, 1, "GLIE-GT (NoMem, b=1)"),
        (True, 1, "GLIE-GT (Mem, b=1)"),
        (False, 4, "GLIE-GT (NoMem, b=4)"),
        (True, 4, "GLIE-GT (Mem, b=4)"),
    ]:
        prev_st = mem_states.get(arm_name)
        res, med_t = _median_timed(
            lambda um=use_mem, bs=b_sz, ps=prev_st: _select_glie_gt_arm(
                model, graph, ids, budget, use_mem=um, block_size=bs, prev_tuple=ps
            ),
            reps=reps,
        )
        seeds_out[arm_name] = res[0]
        next_states[arm_name] = res[1]
        times_out[arm_name] = med_t

    return seeds_out, times_out, next_states


def _summarize_windows(win_rows: List[Dict], label: str) -> Dict:
    """Compute mean spread, mean selection time, and 2x2 factorial contrasts on `win_rows`."""
    summary: Dict[str, Dict] = {}
    per_win_arr = {arm: np.asarray([w["means"][arm] for w in win_rows], dtype=np.float64) for arm in ARMS}
    # Use per-trial concatenated matrix when available for exact paired stats across all worlds
    all_trials = {
        arm: np.concatenate([np.asarray(w["trial_counts"][arm], dtype=np.float64) for w in win_rows])
        for arm in ARMS
    }
    for arm in ARMS:
        times = [w["times"][arm] for w in win_rows]
        inact = [w["inactive_pct"][arm] for w in win_rows]
        summary[arm] = {
            "mean_reach": round(float(np.mean(per_win_arr[arm])), 2),
            "mean_time_sec": round(float(np.mean(times)), 4),
            "median_time_sec": round(float(np.median(times)), 4),
            "mean_inactive_pct": round(float(np.mean(inact)), 1),
        }

    # Exact 2x2 factorial decomposition on shared per-trial reach
    mem_eff_b1 = float(np.mean(all_trials["GLIE-GT (Mem, b=1)"] - all_trials["GLIE-GT (NoMem, b=1)"]))
    mem_eff_b4 = float(np.mean(all_trials["GLIE-GT (Mem, b=4)"] - all_trials["GLIE-GT (NoMem, b=4)"]))
    mem_main = 0.5 * (mem_eff_b1 + mem_eff_b4)
    blk_eff_nomem = float(np.mean(all_trials["GLIE-GT (NoMem, b=4)"] - all_trials["GLIE-GT (NoMem, b=1)"]))
    blk_eff_mem = float(np.mean(all_trials["GLIE-GT (Mem, b=4)"] - all_trials["GLIE-GT (Mem, b=1)"]))
    blk_main = 0.5 * (blk_eff_nomem + blk_eff_mem)

    speedup_nomem = round(
        summary["GLIE-GT (NoMem, b=1)"]["mean_time_sec"] / max(1e-6, summary["GLIE-GT (NoMem, b=4)"]["mean_time_sec"]),
        2,
    )
    speedup_mem = round(
        summary["GLIE-GT (Mem, b=1)"]["mean_time_sec"] / max(1e-6, summary["GLIE-GT (Mem, b=4)"]["mean_time_sec"]),
        2,
    )
    vs_celf_b1_mem = round(float(np.mean(all_trials["GLIE-GT (Mem, b=1)"] - all_trials["CELF (Fixed-World)"])), 2)
    vs_celf_b4_nomem = round(float(np.mean(all_trials["GLIE-GT (NoMem, b=4)"] - all_trials["CELF (Fixed-World)"])), 2)

    p_mem = 1.0
    try:
        _, p_mem = wilcoxon(all_trials["GLIE-GT (Mem, b=1)"], all_trials["GLIE-GT (NoMem, b=1)"])
    except ValueError:
        p_mem = 1.0

    print(
        f"  [{label}] Reach: Deg={summary['Degree']['mean_reach']:.2f}, CELF={summary['CELF (Fixed-World)']['mean_reach']:.2f} | "
        f"NoMem(b1/b4)={summary['GLIE-GT (NoMem, b=1)']['mean_reach']:.2f}/{summary['GLIE-GT (NoMem, b=4)']['mean_reach']:.2f} | "
        f"Mem(b1/b4)={summary['GLIE-GT (Mem, b=1)']['mean_reach']:.2f}/{summary['GLIE-GT (Mem, b=4)']['mean_reach']:.2f} | "
        f"MemEffect={mem_main:+.2f} (p={p_mem:.3f}) | BlkEffect={blk_main:+.2f}, Speedup={speedup_nomem:.2f}x/{speedup_mem:.2f}x",
        flush=True,
    )
    return {
        "arms": summary,
        "factorial": {
            "memory_effect_b1": round(mem_eff_b1, 2),
            "memory_effect_b4": round(mem_eff_b4, 2),
            "memory_main_effect": round(mem_main, 2),
            "memory_wilcoxon_p_b1": round(float(p_mem), 4),
            "block4_vs_1_effect_nomem": round(blk_eff_nomem, 2),
            "block4_vs_1_effect_mem": round(blk_eff_mem, 2),
            "block4_vs_1_main_effect": round(blk_main, 2),
            "block_speedup_nomem": speedup_nomem,
            "block_speedup_mem": speedup_mem,
            "glie_gt_mem_b1_minus_celf": vs_celf_b1_mem,
            "glie_gt_nomem_b4_minus_celf": vs_celf_b4_nomem,
        },
    }


def evaluate_school_2x2(model: GLIEGraphTransformer, reps: int = 3) -> Dict:
    """SocioPatterns High School 2013 (k=5, p=0.10, 256 trials, day 4->5 untouched)."""
    print("\n=== [2x2 Factorial | High School 2013 (k=5, p=0.10, idle 1-thread CPU)] ===", flush=True)
    path = DATA_DIR / "HighSchool2013_proximity_net.csv.gz"
    days = defaultdict(list)
    paris = ZoneInfo("Europe/Paris")
    with gzip.open(path, "rt") as stream:
        for line in stream:
            ts, a, b, *_ = line.split()
            t, u, v = int(ts), int(a), int(b)
            day = datetime.fromtimestamp(t, paris).date().isoformat()
            days[day].append((min(u, v), max(u, v), t))
    windows = [
        (day, np.asarray(sorted(recs, key=lambda x: (x[2], x[0], x[1]))))
        for day, recs in sorted(days.items())
    ]

    mem_states: Dict[str, Optional[Tuple]] = {a: None for a in ARMS}
    win_rows: List[Dict] = []
    for i, ((date, history), (next_date, future)) in enumerate(zip(windows, windows[1:])):
        assert history[-1, 2] < future[0, 2]
        ids = sorted(map(int, np.unique(history[:, :2])))
        loc = {gid: idx for idx, gid in enumerate(ids)}
        graph = nx.DiGraph()
        graph.add_nodes_from((idx, {"global_id": gid}) for idx, gid in enumerate(ids))
        for u, v in np.unique(history[:, :2], axis=0):
            graph.add_edge(loc[int(u)], loc[int(v)])
            graph.add_edge(loc[int(v)], loc[int(u)])
        assign_weighted_cascade_probs(graph)

        seeds_out, times_out, mem_states = _run_six_arms_timed(
            model, graph, ids, budget=5, celf_seed=42 + i, mem_states=mem_states, reps=reps, celf_mc=150
        )
        counts = time_respecting_score(future, seeds_out, undirected=True, p=0.10, trials=256, seed=4100 + i)
        active = set(map(int, np.unique(future[:, :2])))
        row = {
            "history": date,
            "future": next_date,
            "untouched": (i == len(windows) - 2),
            "history_nodes": len(ids),
            "future_events": len(future),
            "times": times_out,
            "means": {a: round(float(np.mean(counts[a])), 2) for a in ARMS},
            "inactive_pct": {a: round(100.0 * sum(1 for g in seeds_out[a] if g not in active) / 5.0, 1) for a in ARMS},
            "trial_counts": {a: np.asarray(counts[a], dtype=int).tolist() for a in ARMS},
        }
        win_rows.append(row)

    all_s = _summarize_windows(win_rows, "School All 4 Days")
    unt_s = _summarize_windows([win_rows[-1]], "School Untouched Day 4->5")
    # Strip bulky per-trial lists before saving
    compact_rows = [{k: v for k, v in r.items() if k != "trial_counts"} for r in win_rows]
    return {"all_windows": all_s, "untouched_final": unt_s, "windows": compact_rows}


def evaluate_askubuntu_2x2(model: GLIEGraphTransformer, reps: int = 3) -> Dict:
    """SNAP Ask Ubuntu (k=5, p=0.10, 256 trials): 2015 (11 pairs) + Untouched 2016 (2015-12->2016-01, 2016-01->02)."""
    print("\n=== [2x2 Factorial | Ask Ubuntu 2015 + Untouched 2016 (k=5, p=0.10, idle 1-thread CPU)] ===", flush=True)
    path = DATA_DIR / "sx-askubuntu.txt.gz"
    with gzip.open(path, "rt") as stream:
        events = np.loadtxt(stream, dtype=np.int64)

    # Boundaries from 2015-01 through 2016-03 (covers 11 transitions in 2015 + 2 untouched transitions into 2016-02)
    b_dates = [(2015, m) for m in range(1, 13)] + [(2016, 1), (2016, 2), (2016, 3)]
    boundaries = [calendar.timegm((yr, mo, 1, 0, 0, 0)) for yr, mo in b_dates]
    events = events[(events[:, 2] >= boundaries[0]) & (events[:, 2] < boundaries[-1]) & (events[:, 0] != events[:, 1])]
    events = events[np.argsort(events[:, 2], kind="stable")]
    windows = [
        (f"{yr}-{mo:02d}", events[(events[:, 2] >= lo) & (events[:, 2] < hi)])
        for (yr, mo), lo, hi in zip(b_dates[:-1], boundaries[:-1], boundaries[1:])
    ]

    mem_states: Dict[str, Optional[Tuple]] = {a: None for a in ARMS}
    win_rows: List[Dict] = []
    for i, ((h_lbl, history), (f_lbl, future)) in enumerate(zip(windows, windows[1:]), 1):
        assert history[-1, 2] < future[0, 2]
        ids = sorted(set(history[:, 0].tolist()) | set(history[:, 1].tolist()))
        loc = {int(u): idx for idx, u in enumerate(ids)}
        graph = nx.DiGraph()
        graph.add_nodes_from((idx, {"global_id": int(u)}) for idx, u in enumerate(ids))
        graph.add_edges_from((loc[int(u)], loc[int(v)]) for u, v, _ in history)
        assign_weighted_cascade_probs(graph)

        seeds_out, times_out, mem_states = _run_six_arms_timed(
            model, graph, ids, budget=5, celf_seed=42 + i, mem_states=mem_states, reps=reps, celf_mc=150
        )
        counts = time_respecting_score(future, seeds_out, undirected=False, p=0.10, trials=256, seed=12000 + i)
        active = set(future[:, 0].tolist()) | set(future[:, 1].tolist())
        row = {
            "history": h_lbl,
            "future": f_lbl,
            "untouched": f_lbl.startswith("2016-"),
            "history_nodes": len(ids),
            "future_events": len(future),
            "times": times_out,
            "means": {a: round(float(np.mean(counts[a])), 2) for a in ARMS},
            "inactive_pct": {a: round(100.0 * sum(1 for g in seeds_out[a] if g not in active) / 5.0, 1) for a in ARMS},
            "trial_counts": {a: np.asarray(counts[a], dtype=int).tolist() for a in ARMS},
        }
        win_rows.append(row)
        print(f"  [Ubuntu {h_lbl} -> {f_lbl} | unt={row['untouched']}] CELF={row['means']['CELF (Fixed-World)']:.2f} ({row['times']['CELF (Fixed-World)']:.3f}s) | NoMem-b1={row['means']['GLIE-GT (NoMem, b=1)']:.2f} ({row['times']['GLIE-GT (NoMem, b=1)']:.3f}s) | Mem-b1={row['means']['GLIE-GT (Mem, b=1)']:.2f} ({row['times']['GLIE-GT (Mem, b=1)']:.3f}s) | NoMem-b4={row['means']['GLIE-GT (NoMem, b=4)']:.2f} ({row['times']['GLIE-GT (NoMem, b=4)']:.3f}s)", flush=True)

    dev_rows = [r for r in win_rows if not r["untouched"]]
    unt_rows = [r for r in win_rows if r["untouched"]]
    dev_s = _summarize_windows(dev_rows, "Ubuntu 2015 (11 months)")
    unt_s = _summarize_windows(unt_rows, "Ubuntu Untouched 2016 (2 months)")
    compact_rows = [{k: v for k, v in r.items() if k != "trial_counts"} for r in win_rows]
    return {"dev_2015": dev_s, "untouched_2016": unt_s, "windows": compact_rows}


def evaluate_snap_temporal_2x2(model: GLIEGraphTransformer, budget: int = 15, reps: int = 3) -> Dict:
    """2x2 factorial evaluation on CollegeMsg, email-Eu-core-temporal, and sx-mathoverflow (W1..W4, untouched W5)."""
    print(f"\n=== [2x2 Factorial | SNAP Prefix Streams (k={budget}, equal_events, idle 1-thread CPU)] ===", flush=True)
    out: Dict[str, Dict] = {}
    for ds_name in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
        _, decisions = load_prefix_and_future_splits(ds_name, num_windows=5, window_mode="equal_events")
        mem_states: Dict[str, Optional[Tuple]] = {a: None for a in ARMS}
        win_rows: List[Dict] = []
        mc_t = 120 if "sx" in ds_name else 200
        for dec in decisions:
            G_obs = dec["observed_graph"]
            G_fut = dec["future_window_graph"]
            ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
            seeds_out, times_out, mem_states = _run_six_arms_timed(
                model,
                G_obs,
                ids,
                budget=budget,
                celf_seed=42 + dec["decision_step"],
                mem_states=mem_states,
                reps=reps,
                celf_mc=120,
            )
            sim_fut = FastICGraph(G_fut)
            arr = paired_reach_per_world(sim_fut, [seeds_out[a] for a in ARMS], trials=mc_t, seed=9100 + dec["decision_step"])
            active = dec["future_window_active_senders"]
            row = {
                "history": f"W1..W{dec['prefix_through_window']}",
                "future": f"W{dec['target_window']}",
                "untouched": (dec["target_window"] == 5),
                "times": times_out,
                "means": {a: round(float(np.mean(arr[idx])), 2) for idx, a in enumerate(ARMS)},
                "inactive_pct": {
                    a: round(100.0 * sum(1 for g in seeds_out[a] if g not in active) / max(1, len(seeds_out[a])), 1)
                    for a in ARMS
                },
                "trial_counts": {a: arr[idx].tolist() for idx, a in enumerate(ARMS)},
            }
            win_rows.append(row)
        all_s = _summarize_windows(win_rows, f"{ds_name} k={budget} All W2..W5")
        unt_s = _summarize_windows([win_rows[-1]], f"{ds_name} k={budget} Untouched W5")
        compact_rows = [{k: v for k, v in r.items() if k != "trial_counts"} for r in win_rows]
        out[ds_name] = {"all_windows": all_s, "untouched_final": unt_s, "windows": compact_rows}
    return out


def compute_verdict(school: Dict, ubuntu: Dict, snap_k15: Dict) -> Dict:
    """Summarize exact 2x2 verdict across untouched & full periods to choose the honest paper thesis."""
    untouched_slices = [
        ("HighSchool Day4->5 (k=5)", school["untouched_final"]["factorial"]),
        ("AskUbuntu 2016 (k=5)", ubuntu["untouched_2016"]["factorial"]),
        ("CollegeMsg W5 (k=15)", snap_k15["CollegeMsg"]["untouched_final"]["factorial"]),
        ("email-Eu-core W5 (k=15)", snap_k15["email-Eu-core-temporal"]["untouched_final"]["factorial"]),
        ("sx-mathoverflow W5 (k=15)", snap_k15["sx-mathoverflow"]["untouched_final"]["factorial"]),
    ]
    mem_deltas = [f["memory_main_effect"] for _, f in untouched_slices]
    blk_deltas = [f["block4_vs_1_main_effect"] for _, f in untouched_slices]
    blk_speedups = [0.5 * (f["block_speedup_nomem"] + f["block_speedup_mem"]) for _, f in untouched_slices]

    mean_mem = round(float(np.mean(mem_deltas)), 2)
    mean_blk = round(float(np.mean(blk_deltas)), 2)
    mean_sp = round(float(np.mean(blk_speedups)), 2)
    pos_mem_count = sum(1 for d in mem_deltas if d > 0.5)
    # Decide honestly: if memory helps meaningfully and consistently (>1 node & majority positive), lead with memory; else lead with block selection
    recommended_lead = "TEMPORAL_MEMORY" if (mean_mem > 1.0 and pos_mem_count >= 3) else "BLOCK_SELECTION"

    return {
        "untouched_summary": [{"dataset": name, **f} for name, f in untouched_slices],
        "mean_untouched_memory_effect": mean_mem,
        "mean_untouched_block4_effect": mean_blk,
        "mean_untouched_block4_speedup": mean_sp,
        "recommended_paper_lead": recommended_lead,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ckpt_path = CKPT_DIR / "glie_gt.pt"
    model = _load_frozen_model(ckpt_path)

    school = evaluate_school_2x2(model, reps=3)
    ubuntu = evaluate_askubuntu_2x2(model, reps=3)
    snap_k15 = evaluate_snap_temporal_2x2(model, budget=15, reps=3)
    verdict = compute_verdict(school, ubuntu, snap_k15)

    print("\n=== [2x2 VERDICT ON UNTOUCHED FINAL PERIODS] ===", flush=True)
    for row in verdict["untouched_summary"]:
        print(
            f"  {row['dataset']:28s}: MemEffect={row['memory_main_effect']:+6.2f} | "
            f"BlkEffect={row['block4_vs_1_main_effect']:+6.2f} | Speedup={row['block_speedup_nomem']:.2f}x",
            flush=True,
        )
    print(
        f"  -> Recommended Paper Lead: {verdict['recommended_paper_lead']} "
        f"(mean Mem={verdict['mean_untouched_memory_effect']:+.2f}, "
        f"mean Blk4={verdict['mean_untouched_block4_effect']:+.2f}, "
        f"mean Speedup={verdict['mean_untouched_block4_speedup']:.2f}x)",
        flush=True,
    )

    payload = {
        "checkpoint": str(ckpt_path.relative_to(ROOT_DIR)),
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "torch_num_threads": 1,
        "reps_per_decision": 3,
        "school": school,
        "ubuntu": ubuntu,
        "snap_k15": snap_k15,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_file = RESULTS_DIR / "factorial_2x2_verdict.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    run_dir = create_run_dir("factorial_2x2_verdict", set_as_paper_run=False)
    (run_dir / "factorial_2x2_verdict.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_run_manifest(
        run_dir,
        tag="factorial_2x2_verdict",
        datasets=["HighSchool2013", "sx-askubuntu", "CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"],
        config={"arms": ARMS, "torch_num_threads": 1, "reps_per_decision": 3},
        artifacts=["factorial_2x2_verdict.json"],
    )
    print(f"\n[factorial-2x2] Saved to {out_file} and immutable {run_dir} in {payload['total_runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
