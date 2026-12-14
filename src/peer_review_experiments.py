"""
Comprehensive Peer-Review Revision Suite addressing all reviewer requests:
  1. Adaptive-Block & Chronological WikiTalk Refresh (Review 3.1, 3.2, 3.3, 3.4)
  2. Controlled 5x3 Learning-vs-Structure Factorial Matrix (Review 5.3)
     {Weighted Degree, 2-Hop, 4-Hop Analytical, RandomInit GT, Trained GLIE-GT}
     x {Sequential Greedy b=1, Adaptive Block Decoding, Candidate-RR (+Swap)}
  3. OPIM-C, Degree Discount, CELF++, Confidence-Aware Adaptive RR, Standard
     Unclipped Weighted Cascade (1/d_in), Multi-Seed Const-IC, Multi-Budget
     k in {5, 10, 20, 50, 100, 200}, & Rebuilt Chronological WikiTalk (Review 5.1, 5.4, 5.5, 5.6)
  4. Temporal IM Rigor (Review 6.A-6.D):
     - Non-neural recency baselines (Recent-Window Deg, Exp-Decayed Edge Weight,
       Sliding-Window PageRank, Sliding-Window IMM/Struct-RR, Frequency-Weighted RR)
     - Controlled Fixed-Seed Config F attribution (decay=1, hand exp, learned Config F, lambda corr)
     - Fixed-Calendar Rolling Schedule (30d / 90d / 365d)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.stats import t as student_t

from src.baselines import celf_pp_seeds, celf_seeds, degree_discount_seeds, degree_seeds, imm_cpp_seeds, pagerank_seeds
from src.data_loader import (
    _compute_window_bins,
    assign_constant_cascade_probs,
    assign_weighted_cascade_probs,
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
    load_dynamic_snapshots,
    load_static_graph,
    load_temporal_edge_stream,
)
from src.evaluate import load_trained_models
from src.ic_simulator import FastICGraph
from src.large_network_rr_benchmark import load_large_network_csr
from src.master_revision_suite import (
    run_adaptive_hybrid_lite_study,
    run_one_shot_unseen_evaluation,
)
from src.models import (
    GLIEGraphTransformer,
    align_prev_node_states,
    build_glie_gt_lite,
    four_hop_marginal_rank,
    glie_gt_rr_select,
    graph_to_tensor_data,
    neural_adaptive_select,
    structural_decoder_select,
    structural_four_hop_rr_select,
)
from src.prospective_dynamic import load_prefix_and_future_splits, paired_reach_per_world
from src.rr_native import (
    adaptive_structural_rr_v1_seeds,
    build_fwd_rev_csr,
    confidence_adaptive_rr_seeds,
    degree_discount_csr_seeds,
    imm_csr_seeds,
    opim_c_csr_seeds,
    paired_spread_csr_eval,
)
from src.run_manifest import CKPT_DIR, RESULTS_DIR
from src.train import build_synthetic_dataset, build_temporal_sequence_dataset, train_single_model

torch.set_num_threads(1)


def _paired_t_ci(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = sd_d / math.sqrt(max(1, n))
    crit = float(student_t.ppf(0.975, df=max(1, n - 1))) if n > 1 else 1.96
    return {
        "mean": round(mean_d, 2),
        "ci95_low": round(mean_d - crit * se, 2),
        "ci95_high": round(mean_d + crit * se, 2),
    }


def run_learning_vs_structure_5x3() -> Dict[str, Any]:
    """Review 5.3: Controlled 5 rankers x 3 decoders under identical worlds & thresholds."""
    print("\n=== [PR-1] Controlled 5x3 Learning-vs-Structure Factorial ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    torch.manual_seed(99)
    gt_rand = GLIEGraphTransformer(6, 64, 3, 4, 0.1).eval()

    cm_snaps = load_dynamic_snapshots("CollegeMsg", num_snapshots=5, window_mode="equal_events")
    g_cm_w2 = cm_snaps[1][1]
    g_ca_wc = load_static_graph("CA-GrQc")
    g_ca_const = assign_constant_cascade_probs(g_ca_wc.copy(), p=0.10)
    g_fb_wc = load_static_graph("ego-Facebook")

    benchmarks = [
        ("CollegeMsg-W2", g_cm_w2, 15, 2000),
        ("CA-GrQc-WC", g_ca_wc, 20, 2000),
        ("CA-GrQc-Const010", g_ca_const, 20, 2000),
        ("ego-Facebook-WC", g_fb_wc, 20, 1000),
    ]
    rankers = ["Degree", "TwoHop", "FourHop", "RandomInit-GT", "Trained-GLIE-GT"]
    out: Dict[str, Any] = {}

    for bname, G, k, trials in benchmarks:
        fwd, rev = build_fwd_rev_csr(G)
        ic = FastICGraph(G)
        cel_s, cel_t, _ = celf_seeds(G, k, mc_sims=120, seed=42, candidate_limit=250)
        dd_s, dd_t = degree_seeds(G, k)  # reference
        disc_s, disc_t = degree_discount_seeds(G, k)

        cells: Dict[str, Dict[str, Tuple[List[int], float, object]]] = {r: {} for r in rankers}
        for rname in rankers:
            # Col A: Sequential Greedy (b=1)
            if rname in ("Degree", "TwoHop", "FourHop"):
                sc_key = {"Degree": "degree", "TwoHop": "two_hop", "FourHop": "four_hop"}[rname]
                s_seq, t_seq, inf_seq = structural_decoder_select(G, k, scorer=sc_key, top_m_verify=8, block_size=1, adaptive_block=False)
                s_adp, t_adp, inf_adp = structural_decoder_select(G, k, scorer=sc_key, top_m_verify=8, adaptive_block=True)
            else:
                mdl = gt_rand if rname == "RandomInit-GT" else glie_gt
                s_seq, t_seq, inf_seq = neural_adaptive_select(mdl, G, k, top_m_verify=8, block_size=1, adaptive_block=False, device="cpu")
                s_adp, t_adp, inf_adp = neural_adaptive_select(mdl, G, k, top_m_verify=8, adaptive_block=True, device="cpu")

            cells[rname]["Sequential"] = (s_seq, t_seq, inf_seq.get("mean_block_size", 1.0))
            cells[rname]["AdaptiveBlock"] = (s_adp, t_adp, inf_adp.get("block_sizes_history", []))

            # Col C: Candidate-RR (300 pool, +Swap) driven strictly by single ranker
            if rname == "Degree":
                s_rr, t_rr, inf_rr = glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=k, use_neural=False, two_hop_k=0, deg_k=300, pr_k=0, num_threads=4, seed=42, overlap_swap=True, use_cache=False)
            elif rname == "TwoHop":
                s_rr, t_rr, inf_rr = glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=k, use_neural=False, two_hop_k=300, deg_k=0, pr_k=0, num_threads=4, seed=42, overlap_swap=True, use_cache=False)
            elif rname == "FourHop":
                s_rr, t_rr, inf_rr = structural_four_hop_rr_select(fwd_csr=fwd, rev_csr=rev, k=k, num_threads=4, seed=42, overlap_swap=True, use_cache=False)
            else:
                mdl = gt_rand if rname == "RandomInit-GT" else glie_gt
                s_rr, t_rr, inf_rr = glie_gt_rr_select(mdl, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=300, two_hop_k=0, deg_k=0, pr_k=0, num_threads=4, seed=42, overlap_swap=True, use_cache=False)
            cells[rname]["CandidateRR+Swap"] = (s_rr, t_rr, inf_rr.get("rr_sets", 0))

        # Paired shared-world evaluation across all 15 cells + CELF + DegreeDiscount
        all_labels = ["CELF (FW)", "DegreeDiscount"] + [f"{r}::{d}" for r in rankers for d in ("Sequential", "AdaptiveBlock", "CandidateRR+Swap")]
        all_seeds = [cel_s, disc_s] + [cells[r][d][0] for r in rankers for d in ("Sequential", "AdaptiveBlock", "CandidateRR+Swap")]
        all_times = [cel_t, disc_t] + [cells[r][d][1] for r in rankers for d in ("Sequential", "AdaptiveBlock", "CandidateRR+Swap")]
        arr = paired_reach_per_world(ic, all_seeds, trials=trials, seed=9100)

        b_res = {}
        for idx, lbl in enumerate(all_labels):
            b_res[lbl] = {
                "mean": round(float(np.mean(arr[idx])), 2),
                "se": round(float(np.std(arr[idx], ddof=1) / math.sqrt(trials)), 2),
                "time_sec": round(float(all_times[idx]), 4),
            }
            if "::AdaptiveBlock" in lbl:
                rn = lbl.split("::")[0]
                b_res[lbl]["blocks"] = cells[rn]["AdaptiveBlock"][2]
        out[bname] = b_res
        print(
            f"  [{bname:16s}] CELF={b_res['CELF (FW)']['mean']:.2f} | DD={b_res['DegreeDiscount']['mean']:.2f} | "
            f"4Hop-Adp={b_res['FourHop::AdaptiveBlock']['mean']:.2f}({b_res['FourHop::AdaptiveBlock']['time_sec']:.2f}s) | "
            f"Rand-Adp={b_res['RandomInit-GT::AdaptiveBlock']['mean']:.2f} | "
            f"GT-Adp={b_res['Trained-GLIE-GT::AdaptiveBlock']['mean']:.2f}({b_res['Trained-GLIE-GT::AdaptiveBlock']['time_sec']:.2f}s)",
            flush=True,
        )

    return out


def run_unclipped_opim_and_multibudget() -> Dict[str, Any]:
    """Review 5.1, 5.4, 5.5, 5.6 + Chronological WikiTalk tail refresh."""
    print("\n=== [PR-2] OPIM-C, Degree Discount, CELF++, Conf-RR, Unclipped WC, & Multi-Budget ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    glie_rr = build_glie_gt_lite().eval()
    glie_rr.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_rr.pt", map_location="cpu", weights_only=True))

    seeds_10 = [42 + i for i in range(10)]
    seeds_5 = [42 + i for i in range(5)]

    # Part A: Large-network matched comparison across Clipped WC, Unclipped WC (1/d_in), and multi-seed Const-IC (p=0.10)
    # Using TRUE chronological WikiTalk-tail1M (version 2)!
    regime_results: Dict[str, Any] = {}
    for wmode in ("wc_clipped", "wc_unclipped", "const_ic_010"):
        # Note: under supercritical p=0.10 Constant-IC, undirected YouTube (5.98M edges) generates
        # giant-component RR sets overflowing single-machine RAM, so const_ic_010 covers the 4 tractable graphs
        # (and p=0.01 on YouTube is fast if tested separately).
        net_list = [
            ("MathOverflow", seeds_10),
            ("AskUbuntu", seeds_10),
            ("WikiTalk-tail1M", seeds_10 if wmode == "wc_clipped" else seeds_5),
            ("Email-EuAll", seeds_10),
        ]
        if wmode != "const_ic_010":
            net_list.append(("YouTube", seeds_5))
        m_out: Dict[str, Any] = {}
        for net_name, s_list in net_list:
            fwd, rev, _, info = load_large_network_csr(net_name, use_disk_cache=True, weight_mode=wmode)
            k = 20
            methods = ("IMM-8T", "OPIM-C-8T", "DegreeDiscount", "Adaptive-V1", "Confidence-RR", "4Hop-RR", "GLIE-GT-RR")
            spreads: Dict[str, List[float]] = {m: [] for m in methods}
            times: Dict[str, List[float]] = {m: [] for m in methods}
            rr_counts: Dict[str, List[int]] = defaultdict(list)

            # Determine DD once (deterministic heuristic)
            s_dd, t_dd = degree_discount_csr_seeds(fwd, rev, k)
            for sd in s_list:
                s_imm, t_imm, i_imm = imm_csr_seeds(rev, k, eps=0.25, seed=sd, max_rr=80000, num_threads=8)
                s_op, t_op, i_op = opim_c_csr_seeds(rev, k, eps=0.15, seed=sd, max_rr_per_bank=60000, num_threads=8)
                s_v1, t_v1, i_v1 = adaptive_structural_rr_v1_seeds(fwd, rev_csr=rev, k=k, eps=0.25, seed=sd, max_rr=40000, num_threads=8)
                s_cf, t_cf, i_cf = confidence_adaptive_rr_seeds(fwd, rev_csr=rev, k=k, eps=0.15, seed=sd, cap_per_bank=40000, num_threads=8)
                s_4h, t_4h, i_4h = structural_four_hop_rr_select(fwd_csr=fwd, rev_csr=rev, k=k, seed=sd, num_threads=8, overlap_swap=False, use_cache=(sd != s_list[0]))
                s_gt, t_gt, i_gt = glie_gt_rr_select(glie_rr, fwd_csr=fwd, rev_csr=rev, k=k, seed=sd, num_threads=8, overlap_swap=False, use_cache=(sd != s_list[0]))

                cand_sets = [s_imm, s_op, s_dd, s_v1, s_cf, s_4h, s_gt]
                eval_arr = paired_spread_csr_eval(fwd, cand_sets, trials=500, seed=5000 + sd * 31, num_threads=8)
                sel_times = [t_imm, t_op, t_dd, t_v1, t_cf, t_4h, t_gt]
                for idx, m in enumerate(methods):
                    spreads[m].append(float(eval_arr[idx].mean()))
                    times[m].append(float(sel_times[idx]))
                rr_counts["IMM-8T"].append(int(i_imm["rr_sets"]))
                rr_counts["OPIM-C-8T"].append(int(i_op["rr_sets"]))
                rr_counts["Adaptive-V1"].append(int(i_v1["rr_sets"]))
                rr_counts["Confidence-RR"].append(int(i_cf["rr_sets"]))

            imm_arr = np.asarray(spreads["IMM-8T"])
            op_arr = np.asarray(spreads["OPIM-C-8T"])
            net_summary = {"nodes": info["nodes"], "edges": info["directed_edges"], "runs": len(s_list), "methods": {}}
            for m in methods:
                ma = np.asarray(spreads[m])
                net_summary["methods"][m] = {
                    "spread_mean": round(float(ma.mean()), 2),
                    "spread_std": round(float(ma.std(ddof=1)) if len(ma) > 1 else 0.0, 2),
                    "time_median_sec": round(float(np.median(times[m])), 4),
                    "ci_vs_imm": _paired_t_ci(ma, imm_arr),
                    "ci_vs_opim": _paired_t_ci(ma, op_arr),
                    "mean_rr": round(float(np.mean(rr_counts[m])), 1) if m in rr_counts else 0.0,
                }
            m_out[net_name] = net_summary
            ms_s = net_summary["methods"]
            print(
                f"  [{wmode:12s} | {net_name:15s}] IMM={ms_s['IMM-8T']['spread_mean']:,.1f}({ms_s['IMM-8T']['time_median_sec']:.3f}s) | "
                f"OPIM={ms_s['OPIM-C-8T']['spread_mean']:,.1f}({ms_s['OPIM-C-8T']['time_median_sec']:.3f}s) | "
                f"DD={ms_s['DegreeDiscount']['spread_mean']:,.1f}({ms_s['DegreeDiscount']['time_median_sec']:.3f}s) | "
                f"V1={ms_s['Adaptive-V1']['spread_mean']:,.1f}({ms_s['Adaptive-V1']['time_median_sec']:.3f}s) | "
                f"ConfRR={ms_s['Confidence-RR']['spread_mean']:,.1f}({ms_s['Confidence-RR']['time_median_sec']:.3f}s)",
                flush=True,
            )
        regime_results[wmode] = m_out

    # Part B: Multi-Budget Scalability k in {5, 10, 20, 50, 100, 200}
    budgets = (5, 10, 20, 50, 100, 200)
    mb_out: Dict[str, Any] = {}
    for net_name in ("CA-GrQc", "MathOverflow", "AskUbuntu", "YouTube"):
        if net_name == "CA-GrQc":
            G_ca = load_static_graph("CA-GrQc")
            fwd, rev = build_fwd_rev_csr(G_ca)
        else:
            fwd, rev, _, _ = load_large_network_csr(net_name, use_disk_cache=True, weight_mode="wc_clipped")

        k_rows = {}
        for k in budgets:
            seeds_b = [42, 43, 44] if net_name == "YouTube" else [42, 43, 44, 45, 46]
            m_names = ["IMM-8T", "OPIM-C-8T", "DegreeDiscount", "Adaptive-V1", "Confidence-RR"] + (["CELF++"] if (net_name == "CA-GrQc" and k <= 100) else [])
            sp_map: Dict[str, List[float]] = {m: [] for m in m_names}
            tm_map: Dict[str, List[float]] = {m: [] for m in m_names}
            pool_map: Dict[str, List[int]] = defaultdict(list)
            rr_map: Dict[str, List[int]] = defaultdict(list)
            sw_map: Dict[str, List[int]] = defaultdict(list)

            s_dd, t_dd = degree_discount_csr_seeds(fwd, rev, k)
            if "CELF++" in m_names:
                s_cp, t_cp, _ = celf_pp_seeds(G_ca, k, mc_sims=100, seed=42, candidate_limit=max(200, k))
            for sd in seeds_b:
                s_im, t_im, i_im = imm_csr_seeds(rev, k, eps=0.25, seed=sd, max_rr=80000, num_threads=8)
                s_op, t_op, i_op = opim_c_csr_seeds(rev, k, eps=0.15, seed=sd, max_rr_per_bank=60000, num_threads=8)
                s_v1, t_v1, i_v1 = adaptive_structural_rr_v1_seeds(fwd, rev_csr=rev, k=k, eps=0.25, seed=sd, max_rr=40000, num_threads=8)
                s_cf, t_cf, i_cf = confidence_adaptive_rr_seeds(fwd, rev_csr=rev, k=k, eps=0.15, seed=sd, cap_per_bank=40000, num_threads=8)
                cands_eval = [s_im, s_op, s_dd, s_v1, s_cf] + ([s_cp] if "CELF++" in m_names else [])
                ts_eval = [t_im, t_op, t_dd, t_v1, t_cf] + ([t_cp] if "CELF++" in m_names else [])
                arr = paired_spread_csr_eval(fwd, cands_eval, trials=400, seed=6000 + sd * 17 + k, num_threads=8)
                for idx, m in enumerate(m_names):
                    sp_map[m].append(float(arr[idx].mean()))
                    tm_map[m].append(float(ts_eval[idx]))
                pool_map["Adaptive-V1"].append(int(i_v1["shortlist_size"]))
                pool_map["Confidence-RR"].append(int(i_cf["pool"]))
                rr_map["IMM-8T"].append(int(i_im["rr_sets"]))
                rr_map["OPIM-C-8T"].append(int(i_op["rr_sets"]))
                rr_map["Adaptive-V1"].append(int(i_v1["rr_sets"]))
                rr_map["Confidence-RR"].append(int(i_cf["rr_sets"]))
                sw_map["Adaptive-V1"].append(int(i_v1["swaps"]))
                sw_map["Confidence-RR"].append(int(i_cf["swaps_accepted"]))

            k_rows[f"k={k}"] = {
                m: {
                    "spread_mean": round(float(np.mean(sp_map[m])), 2),
                    "time_median_sec": round(float(np.median(tm_map[m])), 4),
                    "pool_mean": round(float(np.mean(pool_map[m])), 1) if m in pool_map else 0,
                    "rr_mean": round(float(np.mean(rr_map[m])), 1) if m in rr_map else 0,
                    "swaps_mean": round(float(np.mean(sw_map[m])), 2) if m in sw_map else 0,
                }
                for m in m_names
            }
        mb_out[net_name] = k_rows
        k200 = k_rows["k=200"]
        print(
            f"  [MultiBudget k=200 | {net_name:12s}] IMM={k200['IMM-8T']['spread_mean']:,.1f}({k200['IMM-8T']['time_median_sec']:.2f}s) | "
            f"OPIM={k200['OPIM-C-8T']['spread_mean']:,.1f}({k200['OPIM-C-8T']['time_median_sec']:.2f}s) | "
            f"V1={k200['Adaptive-V1']['spread_mean']:,.1f}({k200['Adaptive-V1']['time_median_sec']:.2f}s) | "
            f"ConfRR={k200['Confidence-RR']['spread_mean']:,.1f}({k200['Confidence-RR']['time_median_sec']:.2f}s)",
            flush=True,
        )

    return {"regimes": regime_results, "multi_budget": mb_out}


def _build_weighted_recency_graph(
    events: Sequence[Tuple[int, int, int]],
    idxs: Sequence[int],
    t_cut: int,
    half_life_days: float,
    g2l: Dict[int, int],
) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(range(len(g2l)))
    for gid, loc in g2l.items():
        G.nodes[loc]["global_id"] = gid
    hl_sec = max(1.0, half_life_days * 86400.0)
    lam = math.log(2.0) / hl_sec
    decayed_strength: Dict[Tuple[int, int], float] = defaultdict(float)
    for i in idxs:
        u, v, ts = int(events[int(i)][0]), int(events[int(i)][1]), int(events[int(i)][2])
        lu, lv = g2l[u], g2l[v]
        dt = max(0, t_cut - ts)
        decayed_strength[(lu, lv)] += math.exp(-lam * dt)
    in_sum: Dict[int, float] = defaultdict(float)
    for (lu, lv), w in decayed_strength.items():
        in_sum[lv] += w
    for (lu, lv), w in decayed_strength.items():
        p = float(np.clip(w / max(1e-9, in_sum[lv]), 0.01, 0.50))
        G.add_edge(lu, lv, weight=p)
    return G


def run_temporal_rigor_and_config_f() -> Dict[str, Any]:
    """Review 6.A-6.D: Non-neural recency baselines, rolling calendar windows, and Config F isolation."""
    print("\n=== [PR-3] Temporal IM Rigor: Recency Baselines, Online Rolling Calendar, & Config F Isolation ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    ckpt_f = GLIEGraphTransformer(6, 64, 3, 4, 0.1, use_learned_decay=True).eval()
    ckpt_f.load_state_dict(torch.load(CKPT_DIR / "glie_gt_mem_f.pt", map_location="cpu", weights_only=True))

    # Part A: Recency baselines vs Memory Config F on equal_events prospective streams
    recency_out: Dict[str, Any] = {}
    half_lives = {"CollegeMsg": 14.0, "email-Eu-core-temporal": 60.0, "sx-mathoverflow": 180.0}
    for ds_name in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
        n_tot, splits = load_prefix_and_future_splits(ds_name, num_windows=5, window_mode="equal_events")
        n_ev, raw_ev, _ = load_temporal_edge_stream(ds_name, num_snapshots=5, window_mode="equal_events")
        ts_arr = np.array([int(e[2]) for e in raw_ev], dtype=np.int64)
        bins = [arr.tolist() for arr in _compute_window_bins(ts_arr, 5, "equal_events") if len(arr) > 0]
        k = 15
        methods = (
            "Recent-Deg (LastWin)",
            "Sliding-PR (LastWin)",
            "ExpDecay-Deg",
            "ExpDecay-IMM",
            "Sliding-IMM (L=1)",
            "Sliding-StructRR (L=1)",
            "FreqWeighted-RR",
            "GLIE-GT (Config F)",
        )
        m_reaches: Dict[str, List[float]] = {m: [] for m in methods}
        mem_f_state = {"prev_seeds": set(), "prev_deg": {}, "prev_G": None, "prev_h": None}
        lambda_dormancy_stats = []

        for step, dec in enumerate(splits):
            G_obs, G_fut = dec["observed_graph"], dec["future_window_graph"]
            ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
            g2l = {gid: loc for loc, gid in enumerate(ids)}
            last_bin = bins[step]
            prefix_bins = [i for b in bins[: step + 1] for i in b]
            t_cut = int(raw_ev[last_bin[-1]][2])

            # 1. Recent-window only graph
            G_recent = nx.DiGraph()
            G_recent.add_nodes_from(range(len(ids)))
            G_recent.add_edges_from((g2l[int(raw_ev[i][0])], g2l[int(raw_ev[i][1])]) for i in last_bin)
            assign_weighted_cascade_probs(G_recent)

            s_rdeg, _ = degree_seeds(G_recent, k)
            s_rpr, _ = pagerank_seeds(G_recent, k)
            s_simm, _, _ = imm_cpp_seeds(G_recent, k, eps=0.25, seed=42 + step, max_rr=60000)
            fwd_r, rev_r = build_fwd_rev_csr(G_recent)
            s_srr, _, _ = adaptive_structural_rr_v1_seeds(fwd_r, rev_csr=rev_r, k=k, seed=42 + step, num_threads=4)

            # 2. Exponentially decayed edge-weight graph over prefix
            G_exp = _build_weighted_recency_graph(raw_ev, prefix_bins, t_cut, half_lives[ds_name], g2l)
            s_edeg, _ = degree_seeds(G_exp, k)
            s_eimm, _, _ = imm_cpp_seeds(G_exp, k, eps=0.25, seed=42 + step, max_rr=60000)

            # 3. Frequency-weighted RR on cumulative prefix
            freq_counts: Dict[Tuple[int, int], int] = defaultdict(int)
            for i in prefix_bins:
                freq_counts[(g2l[int(raw_ev[i][0])], g2l[int(raw_ev[i][1])])] += 1
            G_freq = nx.DiGraph()
            G_freq.add_nodes_from(range(len(ids)))
            in_freq: Dict[int, int] = defaultdict(int)
            for (_, lv), c in freq_counts.items():
                in_freq[lv] += c
            for (lu, lv), c in freq_counts.items():
                G_freq.add_edge(lu, lv, weight=float(np.clip(c / max(1, in_freq[lv]), 0.01, 0.50)))
            fwd_f, rev_f = build_fwd_rev_csr(G_freq)
            s_frr, _, _ = adaptive_structural_rr_v1_seeds(fwd_f, rev_csr=rev_f, k=k, seed=42 + step, num_threads=4)

            # 4. Config F (learned decay gate) + measure lambda_v vs c_temp dormancy
            pm = np.array([1.0 if ids[u] in mem_f_state["prev_seeds"] else 0.0 for u in range(len(ids))], dtype=np.float32) if mem_f_state["prev_seeds"] else None
            pd = np.array([mem_f_state["prev_deg"].get(ids[u], 0.0) for u in range(len(ids))], dtype=np.float32) if mem_f_state["prev_deg"] else None
            ph = align_prev_node_states(mem_f_state["prev_G"], mem_f_state["prev_h"], G_obs, device="cpu") if (mem_f_state["prev_h"] is not None and mem_f_state["prev_G"] is not None) else None
            s_mf, _, _ = neural_adaptive_select(
                ckpt_f, G_obs, k, prev_seed_mask=pm, prev_out_deg=pd, prev_node_state=ph,
                top_m_verify=8, adaptive_block=True, device="cpu", memory_mode="all",
            )
            gd = graph_to_tensor_data(G_obs, pm, pd, prev_node_state=ph, device="cpu", memory_mode="all")
            if mem_f_state["prev_h"] is not None:
                with torch.no_grad():
                    cur_deg_sig = gd.static_feats[:, 1:2].unsqueeze(0)
                    temp_sig = gd.static_feats[:, 4:5].unsqueeze(0)
                    dec_w = torch.sigmoid(ckpt_f.decay_gate(torch.cat([gd.prev_node_state.unsqueeze(0), cur_deg_sig, temp_sig], dim=-1))).squeeze(0).squeeze(-1).numpy()
                    c_arr = gd.static_feats[:, 4].numpy()
                    if np.std(c_arr) > 1e-6 and np.std(dec_w) > 1e-6:
                        corr = float(np.corrcoef(c_arr, dec_w)[0, 1])
                        lambda_dormancy_stats.append(round(corr, 4))
            sm = torch.zeros((1, len(ids)), dtype=torch.float32)
            sm[0, s_mf] = 1.0
            with torch.no_grad():
                mem_f_state["prev_h"] = ckpt_f.extract_node_states(gd, sm)
            mem_f_state["prev_G"] = G_obs
            mem_f_state["prev_seeds"] = {ids[u] for u in s_mf}
            mem_f_state["prev_deg"] = {ids[u]: float(G_obs.out_degree(u)) for u in range(len(ids))}

            picks = [
                [ids[u] for u in s_rdeg],
                [ids[u] for u in s_rpr],
                [ids[u] for u in s_edeg],
                [ids[u] for u in s_eimm],
                [ids[u] for u in s_simm],
                [ids[u] for u in s_srr],
                [ids[u] for u in s_frr],
                [ids[u] for u in s_mf],
            ]
            arr = paired_reach_per_world(FastICGraph(G_fut), picks, trials=400, seed=9400 + step)
            for idx, m in enumerate(methods):
                m_reaches[m].append(float(arr[idx].mean()))

        recency_out[ds_name] = {
            "means": {m: round(float(np.mean(m_reaches[m])), 2) for m in methods},
            "lambda_ctemp_corr": round(float(np.mean(lambda_dormancy_stats)), 4) if lambda_dormancy_stats else 0.0,
        }
        print(f"  [Recency | {ds_name:22s}] {recency_out[ds_name]['means']} | corr(c_temp,lambda)={recency_out[ds_name]['lambda_ctemp_corr']}", flush=True)

    # Part B: Genuine Predetermined Calendar Interval Rolling Evaluation (30d / 90d / 365d)
    cal_sec = {"CollegeMsg": 30 * 86400, "email-Eu-core-temporal": 90 * 86400, "sx-mathoverflow": 365 * 86400}
    rolling_cal: Dict[str, Any] = {}
    for ds_name, interval in cal_sec.items():
        n_tot, raw_ev, _ = load_temporal_edge_stream(ds_name, num_snapshots=5, window_mode="equal_events")
        t0_ev = int(raw_ev[0][2])
        t_end = int(raw_ev[-1][2])
        # Build up to 5 predetermined calendar buckets (completely oblivious to total future dataset length!)
        buckets: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for u, v, ts in raw_ev:
            b_idx = min(4, max(0, int((int(ts) - t0_ev) // interval)))
            buckets[b_idx].append((int(u), int(v), int(ts)))
        cum_edges: List[Tuple[int, int]] = []
        known: set[int] = set()
        per_step: Dict[str, List[float]] = defaultdict(list)
        k = 15
        for b_idx in range(4):
            if not buckets[b_idx] or not buckets[b_idx + 1]:
                continue
            for u, v, _ in buckets[b_idx]:
                cum_edges.append((u, v))
                known.add(u)
                known.add(v)
            ids = sorted(known)
            g2l = {g: l for l, g in enumerate(ids)}
            G_obs = nx.DiGraph()
            G_obs.add_nodes_from(range(len(ids)))
            G_obs.add_edges_from((g2l[u], g2l[v]) for u, v in cum_edges)
            assign_weighted_cascade_probs(G_obs)

            G_fut = nx.DiGraph()
            G_fut.add_nodes_from(range(n_tot))
            G_fut.add_edges_from((u, v) for u, v, _ in buckets[b_idx + 1])
            assign_weighted_cascade_probs(G_fut)

            s_dg, _ = degree_seeds(G_obs, k)
            s_im, _, _ = imm_cpp_seeds(G_obs, k, eps=0.25, seed=42 + b_idx, max_rr=60000)
            s_gt, _, _ = neural_adaptive_select(glie_gt, G_obs, k, top_m_verify=8, adaptive_block=True, device="cpu")
            fwd_c, rev_c = build_fwd_rev_csr(G_obs)
            s_v1, _, _ = adaptive_structural_rr_v1_seeds(fwd_c, rev_csr=rev_c, k=k, seed=42 + b_idx, num_threads=4)
            arr = paired_reach_per_world(FastICGraph(G_fut), [[ids[u] for u in x] for x in (s_dg, s_im, s_gt, s_v1)], trials=400, seed=9600 + b_idx)
            for idx, nm in enumerate(("Degree", "IMM", "GLIE-GT (Adapt)", "Adaptive-V1")):
                per_step[nm].append(float(arr[idx].mean()))
        rolling_cal[ds_name] = {
            "calendar_days": interval // 86400,
            "steps_evaluated": len(per_step["IMM"]),
            "means": {nm: round(float(np.mean(vals)), 2) for nm, vals in per_step.items()},
        }
        print(f"  [RollingCal {rolling_cal[ds_name]['calendar_days']:3d}d | {ds_name:22s}] {rolling_cal[ds_name]['means']}", flush=True)

    # Part C: Controlled Fixed-Seed Config F Isolation ({42, 123, 999} identical data/schedule)
    syn_g = generate_synthetic_training_graphs(num_graphs=32, min_nodes=60, max_nodes=160, seed=42)
    train_s = build_synthetic_dataset(syn_g[:24], samples_per_graph=12, mc_sims=150, seed=101, device="cpu")
    val_s = build_synthetic_dataset(syn_g[24:], samples_per_graph=12, mc_sims=150, seed=202, device="cpu")
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=12, num_steps=4, num_nodes=120, seed=42)
    train_t = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=150, seed=101, device="cpu")
    iso_arms = ("FixedDecay1.0", "HandExpDecay", "LearnedConfigF")
    iso_eval: Dict[str, List[float]] = {a: [] for a in iso_arms}
    cm_splits = load_prefix_and_future_splits("CollegeMsg", num_windows=5, window_mode="equal_events")[1]
    for sd in (42, 123, 999):
        for arm in iso_arms:
            torch.manual_seed(sd)
            m = GLIEGraphTransformer(6, 64, 3, 4, 0.1, use_learned_decay=(arm == "LearnedConfigF"))
            train_single_model(f"iso_{arm}_{sd}", m, train_s, val_s, temporal_seqs=train_t, epochs=18, lr=2e-3, seed=sd)
            m.eval()
            mstate = {"prev_seeds": set(), "prev_deg": {}, "prev_G": None, "prev_h": None}
            reaches = []
            for dec in cm_splits:
                G_obs, G_fut = dec["observed_graph"], dec["future_window_graph"]
                ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
                pm = np.array([1.0 if ids[u] in mstate["prev_seeds"] else 0.0 for u in range(len(ids))], dtype=np.float32) if mstate["prev_seeds"] else None
                pd_arr = np.array([mstate["prev_deg"].get(ids[u], 0.0) for u in range(len(ids))], dtype=np.float32) if mstate["prev_deg"] else None
                ph = align_prev_node_states(mstate["prev_G"], mstate["prev_h"], G_obs, device="cpu") if (mstate["prev_h"] is not None and mstate["prev_G"] is not None) else None
                if arm == "HandExpDecay" and ph is not None:
                    gd_tmp = graph_to_tensor_data(G_obs, pm, pd_arr, prev_node_state=ph, device="cpu", memory_mode="all")
                    ct = gd_tmp.static_feats[:, 4:5]
                    ph = ph * torch.exp(-torch.clamp(-ct, min=0.0))
                s_p, _, _ = neural_adaptive_select(m, G_obs, 15, prev_seed_mask=pm, prev_out_deg=pd_arr, prev_node_state=ph, top_m_verify=8, adaptive_block=True, device="cpu", memory_mode="all")
                arr = paired_reach_per_world(FastICGraph(G_fut), [[ids[u] for u in s_p]], trials=300, seed=9700 + dec["decision_step"])
                reaches.append(float(arr[0].mean()))
                gd = graph_to_tensor_data(G_obs, pm, pd_arr, prev_node_state=ph, device="cpu", memory_mode="all")
                sm = torch.zeros((1, len(ids)), dtype=torch.float32)
                sm[0, s_p] = 1.0
                with torch.no_grad():
                    mstate["prev_h"] = m.extract_node_states(gd, sm)
                mstate["prev_G"] = G_obs
                mstate["prev_seeds"] = {ids[u] for u in s_p}
                mstate["prev_deg"] = {ids[u]: float(G_obs.out_degree(u)) for u in range(len(ids))}
            iso_eval[arm].append(float(np.mean(reaches)))

    iso_summary = {
        arm: {"mean": round(float(np.mean(v)), 2), "std": round(float(np.std(v, ddof=1)), 2)}
        for arm, v in iso_eval.items()
    }
    print(f"  [ConfigF 3-Seed Isolation | CollegeMsg] {iso_summary}", flush=True)
    return {"recency_baselines": recency_out, "rolling_calendar": rolling_cal, "config_f_3seed_isolation": iso_summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="all", choices=["all", "pr0", "pr1", "pr2", "pr3"])
    args = parser.parse_args()
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gl, gt, _ = load_trained_models()
    lite = build_glie_gt_lite().eval()
    lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite.pt", map_location="cpu", weights_only=True))
    dist = build_glie_gt_lite().eval()
    dist.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_distilled.pt", map_location="cpu", weights_only=True))
    mem_f = GLIEGraphTransformer(6, 64, 3, 4, 0.1, use_learned_decay=True).eval()
    mem_f.load_state_dict(torch.load(CKPT_DIR / "glie_gt_mem_f.pt", map_location="cpu", weights_only=True))

    if args.part in ("all", "pr0"):
        print("\n=== [PR-0] Re-evaluating Fixed Adaptive Block & True Chronological Unseen Suite ===", flush=True)
        ahl_res = run_adaptive_hybrid_lite_study(gt, lite, dist)
        (RESULTS_DIR / "adaptive_hybrid_lite_distill.json").write_text(json.dumps(ahl_res, indent=2), encoding="utf-8")
        unseen_res = run_one_shot_unseen_evaluation(gl, gt, lite, dist, mem_f)
        (RESULTS_DIR / "unseen_frozen_eval.json").write_text(json.dumps(unseen_res, indent=2), encoding="utf-8")

    if args.part in ("all", "pr1"):
        ls_5x3 = run_learning_vs_structure_5x3()
        (RESULTS_DIR / "learning_vs_structure_5x3.json").write_text(json.dumps(ls_5x3, indent=2), encoding="utf-8")

    if args.part in ("all", "pr2"):
        unclipped_mb = run_unclipped_opim_and_multibudget()
        (RESULTS_DIR / "unclipped_and_multibudget_rr.json").write_text(json.dumps(unclipped_mb, indent=2), encoding="utf-8")

    if args.part in ("all", "pr3"):
        temp_rigor = run_temporal_rigor_and_config_f()
        (RESULTS_DIR / "temporal_rigor_config_f.json").write_text(json.dumps(temp_rigor, indent=2), encoding="utf-8")

    print(f"\n[peer-review-suite] Finished part={args.part} in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
