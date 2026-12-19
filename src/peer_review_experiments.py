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
import itertools
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    load_bitcoin_otc_stream,
    load_dynamic_snapshots,
    load_static_graph,
    load_temporal_edge_stream,
)
from src.evaluate import load_trained_models
from src.ic_simulator import FastICGraph
from src.large_network_rr_benchmark import load_large_network_csr
from src.live_edges import live_worlds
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
    adaptive_structural_rr_v2_seeds,
    build_fwd_rev_csr,
    candidate_rr_seeds,
    celf_csr_seeds,
    confidence_adaptive_rr_seeds,
    degree_discount_csr_seeds,
    imm_csr_seeds,
    opim_c_csr_seeds,
    paired_spread_csr_eval,
    structural_shortlist,
)
from src.run_manifest import CKPT_DIR, RESULTS_DIR, collect_checkpoint_inventory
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
    """
    Review 3.1, 3.2, 5.3, 10: Strictly controlled 5 rankers x 3 decoders under identical
    300-node single-ranker shortlists, identical RR budgets, 5 random initializations for
    RandomInit-GT, separate Multi-Source shortlist control, and Unrestricted CELF (1,000 MC).
    """
    print("\n=== [PR-1] Controlled 5x3 Learning-vs-Structure + Unrestricted CELF ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    rand_seeds = (99, 100, 101, 102, 103)
    gt_rands = []
    for rsd in rand_seeds:
        torch.manual_seed(rsd)
        gt_rands.append(GLIEGraphTransformer(6, 64, 3, 4, 0.1).eval())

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
        n_nodes = G.number_of_nodes()
        cel_s, cel_t, _ = celf_seeds(G, k, mc_sims=120, seed=42, candidate_limit=250)
        # Strong Unrestricted CELF: all N nodes, 1,000 MC simulations on independent C++ stream (seed=43)
        ucel_s, ucel_t, _ = celf_csr_seeds(fwd, list(range(n_nodes)), k, mc_sims=1000, seed=43)
        disc_s, disc_t = degree_discount_seeds(G, k)

        # Evaluate multi-source hybrid (100+150+25+25) separately from pure 300 single-ranker FourHop!
        ms_s, ms_t, _ = structural_four_hop_rr_select(
            fwd_csr=fwd, rev_csr=rev, k=k, num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True, use_cache=False
        )

        cells: Dict[str, Dict[str, Tuple[List[int], float, object]]] = {r: {} for r in rankers}
        rand_variants: Dict[str, List[Tuple[List[int], float]]] = {"Sequential": [], "AdaptiveBlock": [], "CandidateRR+Swap": []}

        for rname in rankers:
            if rname in ("Degree", "TwoHop", "FourHop"):
                sc_key = {"Degree": "degree", "TwoHop": "two_hop", "FourHop": "four_hop"}[rname]
                s_seq, t_seq, inf_seq = structural_decoder_select(G, k, scorer=sc_key, top_m_verify=8, block_size=1, adaptive_block=False)
                s_adp, t_adp, inf_adp = structural_decoder_select(G, k, scorer=sc_key, top_m_verify=8, adaptive_block=True)
                cells[rname]["Sequential"] = (s_seq, t_seq, inf_seq.get("mean_block_size", 1.0))
                cells[rname]["AdaptiveBlock"] = (s_adp, t_adp, inf_adp.get("block_sizes_history", []))
                # Pure single-ranker 300-node shortlist with exact fixed_rr=24000
                kw_pool = {
                    "Degree": {"deg_k": 300, "two_hop_k": 0, "four_hop_k": 0, "pr_k": 0},
                    "TwoHop": {"deg_k": 0, "two_hop_k": 300, "four_hop_k": 0, "pr_k": 0},
                    "FourHop": {"deg_k": 0, "two_hop_k": 0, "four_hop_k": 300, "pr_k": 0},
                }[rname]
                s_ns, t_ns, inf_ns = glie_gt_rr_select(
                    None, fwd_csr=fwd, rev_csr=rev, k=k, use_neural=False,
                    num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=False, use_cache=False, **kw_pool
                )
                s_cs, t_cs, inf_cs = glie_gt_rr_select(
                    None, fwd_csr=fwd, rev_csr=rev, k=k, use_neural=False,
                    num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True,
                    swap_mode="structural", restrict_swap_to_shortlist=True, use_cache=False, **kw_pool
                )
                s_rr, t_rr, inf_rr = glie_gt_rr_select(
                    None, fwd_csr=fwd, rev_csr=rev, k=k, use_neural=False,
                    num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True, use_cache=False, **kw_pool
                )
                cells[rname]["CandidateRR (NoSwap)"] = (s_ns, t_ns, int(inf_ns.get("rr_sets", 0)))
                cells[rname]["CandidateRR (CommonSwap)"] = (s_cs, t_cs, bool(inf_cs.get("exited_initial_shortlist", False)))
                cells[rname]["CandidateRR+Swap"] = (s_rr, t_rr, int(inf_rr.get("rr_sets", 0)))
            elif rname == "RandomInit-GT":
                rand_rr_sets = []
                for dec_nm in ("CandidateRR (NoSwap)", "CandidateRR (CommonSwap)"):
                    rand_variants.setdefault(dec_nm, [])
                for gtr in gt_rands:
                    sr_s, tr_s, _ = neural_adaptive_select(gtr, G, k, top_m_verify=8, block_size=1, adaptive_block=False, device="cpu")
                    sr_a, tr_a, _ = neural_adaptive_select(gtr, G, k, top_m_verify=8, adaptive_block=True, device="cpu")
                    sr_ns, tr_ns, _ = glie_gt_rr_select(
                        gtr, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=300, two_hop_k=0, deg_k=0, four_hop_k=0, pr_k=0,
                        num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=False, use_cache=False
                    )
                    sr_cs, tr_cs, _ = glie_gt_rr_select(
                        gtr, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=300, two_hop_k=0, deg_k=0, four_hop_k=0, pr_k=0,
                        num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True,
                        swap_mode="structural", restrict_swap_to_shortlist=True, use_cache=False
                    )
                    sr_r, tr_r, inf_rr_r = glie_gt_rr_select(
                        gtr, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=300, two_hop_k=0, deg_k=0, four_hop_k=0, pr_k=0,
                        num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True, use_cache=False
                    )
                    rand_variants["Sequential"].append((sr_s, tr_s))
                    rand_variants["AdaptiveBlock"].append((sr_a, tr_a))
                    rand_variants["CandidateRR (NoSwap)"].append((sr_ns, tr_ns))
                    rand_variants["CandidateRR (CommonSwap)"].append((sr_cs, tr_cs))
                    rand_variants["CandidateRR+Swap"].append((sr_r, tr_r))
                    rand_rr_sets.append(int(inf_rr_r.get("rr_sets", 0)))
                cells[rname]["Sequential"] = (rand_variants["Sequential"][0][0], rand_variants["Sequential"][0][1], 1.0)
                cells[rname]["AdaptiveBlock"] = (rand_variants["AdaptiveBlock"][0][0], rand_variants["AdaptiveBlock"][0][1], [])
                cells[rname]["CandidateRR (NoSwap)"] = (rand_variants["CandidateRR (NoSwap)"][0][0], rand_variants["CandidateRR (NoSwap)"][0][1], 24000)
                cells[rname]["CandidateRR (CommonSwap)"] = (rand_variants["CandidateRR (CommonSwap)"][0][0], rand_variants["CandidateRR (CommonSwap)"][0][1], False)
                cells[rname]["CandidateRR+Swap"] = (rand_variants["CandidateRR+Swap"][0][0], rand_variants["CandidateRR+Swap"][0][1], rand_rr_sets[0])
            else:
                s_seq, t_seq, inf_seq = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=1, adaptive_block=False, device="cpu")
                s_adp, t_adp, inf_adp = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, adaptive_block=True, device="cpu")
                s_ns, t_ns, inf_ns = glie_gt_rr_select(
                    glie_gt, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=300, two_hop_k=0, deg_k=0, four_hop_k=0, pr_k=0,
                    num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=False, use_cache=False
                )
                s_cs, t_cs, inf_cs = glie_gt_rr_select(
                    glie_gt, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=300, two_hop_k=0, deg_k=0, four_hop_k=0, pr_k=0,
                    num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True,
                    swap_mode="structural", restrict_swap_to_shortlist=True, use_cache=False
                )
                s_rr, t_rr, inf_rr = glie_gt_rr_select(
                    glie_gt, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=300, two_hop_k=0, deg_k=0, four_hop_k=0, pr_k=0,
                    num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True, use_cache=False
                )
                cells[rname]["Sequential"] = (s_seq, t_seq, inf_seq.get("mean_block_size", 1.0))
                cells[rname]["AdaptiveBlock"] = (s_adp, t_adp, inf_adp.get("block_sizes_history", []))
                cells[rname]["CandidateRR (NoSwap)"] = (s_ns, t_ns, int(inf_ns.get("rr_sets", 0)))
                cells[rname]["CandidateRR (CommonSwap)"] = (s_cs, t_cs, bool(inf_cs.get("exited_initial_shortlist", False)))
                cells[rname]["CandidateRR+Swap"] = (s_rr, t_rr, int(inf_rr.get("rr_sets", 0)))

        # Paired shared-world evaluation across all de-confounded decoders + RandomInit 5-seed ensemble
        decs_all = ("Sequential", "AdaptiveBlock", "CandidateRR (NoSwap)", "CandidateRR (CommonSwap)", "CandidateRR+Swap")
        base_labels = ["CELF (250, 120MC)", "CELF (Unrestricted, 1k)", "DegreeDiscount", "MultiSource-RR (100/150/25/25)"]
        base_seeds = [cel_s, ucel_s, disc_s, ms_s]
        base_times = [cel_t, ucel_t, disc_t, ms_t]
        if bname == "CollegeMsg-W2":
            py_s, py_t, _ = celf_seeds(G, k, mc_sims=1000, seed=43, candidate_limit=None)
            base_labels.append("CELF (Unrest-Py, 1k)")
            base_seeds.append(py_s)
            base_times.append(py_t)

        cell_labels = [f"{r}::{d}" for r in rankers for d in decs_all if r != "RandomInit-GT"]
        cell_seeds = [cells[r][d][0] for r in rankers for d in decs_all if r != "RandomInit-GT"]
        cell_times = [cells[r][d][1] for r in rankers for d in decs_all if r != "RandomInit-GT"]

        rand_labels = [f"RandomInit-GT::{d}::s{sd}" for d in decs_all for sd in rand_seeds]
        rand_seed_lists = [item[0] for d in decs_all for item in rand_variants[d]]
        rand_time_lists = [item[1] for d in decs_all for item in rand_variants[d]]

        all_labels = base_labels + cell_labels + rand_labels
        all_seeds = base_seeds + cell_seeds + rand_seed_lists
        all_times = base_times + cell_times + rand_time_lists
        arr = paired_reach_per_world(ic, all_seeds, trials=trials, seed=9100)

        b_res: Dict[str, Any] = {}
        ucel_set = set(ucel_s)
        idx_map = {lbl: idx for idx, lbl in enumerate(all_labels)}
        for idx, lbl in enumerate(all_labels):
            if lbl.startswith("RandomInit-GT::"):
                continue
            b_res[lbl] = {
                "mean": round(float(np.mean(arr[idx])), 2),
                "se": round(float(np.std(arr[idx], ddof=1) / math.sqrt(trials)), 2),
                "time_sec": round(float(all_times[idx]), 4),
                "overlap_vs_unrest_celf": len(set(all_seeds[idx]) & ucel_set),
            }
            if "::AdaptiveBlock" in lbl:
                rn = lbl.split("::")[0]
                b_res[lbl]["blocks"] = cells[rn]["AdaptiveBlock"][2]
            if "::CandidateRR (CommonSwap)" in lbl:
                rn = lbl.split("::")[0]
                b_res[lbl]["exited_initial_shortlist"] = bool(cells[rn]["CandidateRR (CommonSwap)"][2])

        # Aggregate 5-seed RandomInit-GT mean +/- std cleanly + paired CIs vs FourHop & Trained-GLIE-GT
        off = len(base_labels) + len(cell_labels)
        for d_idx, d in enumerate(decs_all):
            s_means = [float(np.mean(arr[off + d_idx * len(rand_seeds) + j])) for j in range(len(rand_seeds))]
            s_times = [float(rand_time_lists[d_idx * len(rand_seeds) + j]) for j in range(len(rand_seeds))]
            b_res[f"RandomInit-GT::{d}"] = {
                "mean": round(float(np.mean(s_means)), 2),
                "init_std": round(float(np.std(s_means, ddof=1)), 2),
                "se": round(float(np.std(arr[off + d_idx * len(rand_seeds)], ddof=1) / math.sqrt(trials)), 2),
                "time_sec": round(float(np.median(s_times)), 4),
            }
            gt_w = arr[idx_map[f"Trained-GLIE-GT::{d}"]]
            fh_w = arr[idx_map[f"FourHop::{d}"]]
            b_res[f"Delta_GT_minus_FourHop::{d}"] = _paired_t_ci(gt_w, fh_w)
            if d == "CandidateRR (CommonSwap)":
                b_res[f"Delta_GT_minus_RandInit_CommonSwap"] = _paired_t_ci(
                    gt_w, arr[off + d_idx * len(rand_seeds)]
                )

        # Explicitly compute exact AdaptiveBlock / Sequential retention for every ranker (Review 3.2!)
        for r in rankers:
            seq_m = b_res[f"{r}::Sequential"]["mean"]
            adp_m = b_res[f"{r}::AdaptiveBlock"]["mean"]
            b_res[f"{r}::AdaptiveRetentionPct"] = round(100.0 * adp_m / max(1e-6, seq_m), 2)

        out[bname] = b_res
        print(
            f"  [{bname:16s}] CELF250={b_res['CELF (250, 120MC)']['mean']:.2f} | "
            f"UnrestCELF={b_res['CELF (Unrestricted, 1k)']['mean']:.2f}({b_res['CELF (Unrestricted, 1k)']['time_sec']:.2f}s) | "
            f"4Hop-RR={b_res['FourHop::CandidateRR+Swap']['mean']:.2f} | "
            f"Rand-Adp={b_res['RandomInit-GT::AdaptiveBlock']['mean']:.2f}±{b_res['RandomInit-GT::AdaptiveBlock']['init_std']:.2f} | "
            f"GT-Adp={b_res['Trained-GLIE-GT::AdaptiveBlock']['mean']:.2f}({b_res['Trained-GLIE-GT::AdaptiveBlock']['time_sec']:.2f}s, ov={b_res['Trained-GLIE-GT::AdaptiveBlock']['overlap_vs_unrest_celf']}/{k})",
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

    # Part B: Genuine Strict Fixed-Calendar Interval Rolling Evaluation (30d / 90d / 365d, NO trailing clamping!)
    # Disclose ALL eligible windows vs skipped future <50-event subset cleanly (Review 6.2).
    cal_sec = {"CollegeMsg": 30 * 86400, "email-Eu-core-temporal": 90 * 86400, "sx-mathoverflow": 365 * 86400}
    rolling_cal: Dict[str, Any] = {}
    for ds_name, interval in cal_sec.items():
        n_tot, raw_ev, _ = load_temporal_edge_stream(ds_name, num_snapshots=5, window_mode="equal_events")
        t0_ev = int(raw_ev[0][2])
        t_end = int(raw_ev[-1][2])
        total_full_buckets = int((t_end - t0_ev) // interval)  # Exclude partial trailing interval < interval
        buckets: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for u, v, ts in raw_ev:
            b_idx = int((int(ts) - t0_ev) // interval)
            if 0 <= b_idx < total_full_buckets:
                buckets[b_idx].append((int(u), int(v), int(ts)))
        cum_edges: List[Tuple[int, int]] = []
        known: set[int] = set()
        per_step_all: Dict[str, List[float]] = defaultdict(list)
        per_step_active: Dict[str, List[float]] = defaultdict(list)
        bucket_spans_days: List[float] = []
        skipped_lt50 = 0
        k = 15
        for b_idx in range(total_full_buckets - 1):
            for u, v, _ in buckets[b_idx]:
                cum_edges.append((u, v))
                known.add(u)
                known.add(v)
            if len(known) < k or len(buckets[b_idx + 1]) == 0 or not cum_edges:
                continue
            is_active = (len(buckets[b_idx]) >= 50 and len(buckets[b_idx + 1]) >= 50)
            if not is_active:
                skipped_lt50 += 1
            else:
                bucket_spans_days.append(round((buckets[b_idx + 1][-1][2] - buckets[b_idx + 1][0][2]) / 86400.0, 2))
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
                val = float(arr[idx].mean())
                per_step_all[nm].append(val)
                if is_active:
                    per_step_active[nm].append(val)
        rolling_cal[ds_name] = {
            "calendar_days": interval // 86400,
            "full_buckets_total": total_full_buckets,
            "steps_evaluated": len(per_step_active["IMM"]),
            "all_eligible_steps": len(per_step_all["IMM"]),
            "skipped_future_lt50": skipped_lt50,
            "max_bucket_days": max(bucket_spans_days) if bucket_spans_days else 0.0,
            "means": {nm: round(float(np.mean(vals)), 2) for nm, vals in per_step_active.items()},
            "all_eligible_means": {nm: round(float(np.mean(vals)), 2) for nm, vals in per_step_all.items()},
        }
        print(
            f"  [StrictRolling {rolling_cal[ds_name]['calendar_days']:3d}d (active={rolling_cal[ds_name]['steps_evaluated']}/{rolling_cal[ds_name]['all_eligible_steps']}, skipped_lt50={skipped_lt50}, max={rolling_cal[ds_name]['max_bucket_days']:.1f}d) | {ds_name:22s}] {rolling_cal[ds_name]['means']}",
            flush=True,
        )

    # Part C: Controlled Fixed-Seed Config F Isolation ({42, 123, 999}) with aligned training features & identical neural_adaptive_select decoder!
    syn_g = generate_synthetic_training_graphs(num_graphs=32, min_nodes=60, max_nodes=160, seed=42)
    train_s = build_synthetic_dataset(syn_g[:24], samples_per_graph=12, mc_sims=150, seed=101, device="cpu")
    val_s = build_synthetic_dataset(syn_g[24:], samples_per_graph=12, mc_sims=150, seed=202, device="cpu")
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=12, num_steps=4, num_nodes=120, seed=42)
    train_t = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=150, seed=101, device="cpu")
    iso_arms = ("FixedDecay1.0", "HandExpDecay", "LearnedConfigF")
    iso_by_ds: Dict[str, Any] = {}
    neg_ctemp_by_ds: Dict[str, float] = {}
    neg_ctemp_fracs: List[float] = []
    from src.models import precompute_selector_cache
    for ds_iso in ("CollegeMsg", "email-Eu-core-temporal"):
        iso_eval: Dict[str, List[float]] = {a: [] for a in iso_arms}
        ds_neg_fracs: List[float] = []
        splits_iso = load_prefix_and_future_splits(ds_iso, num_windows=5, window_mode="equal_events")[1]
        for sd in (42, 123, 999):
            for arm in iso_arms:
                torch.manual_seed(sd)
                m = GLIEGraphTransformer(6, 64, 3, 4, 0.1, use_learned_decay=(arm == "LearnedConfigF"))
                train_single_model(f"iso_{ds_iso}_{arm}_{sd}", m, train_s, val_s, temporal_seqs=train_t, epochs=18, lr=2e-3, seed=sd)
                m.eval()
                mstate = {"prev_seeds": set(), "prev_recent_deg": {}, "prev_G": None, "prev_h": None}
                reaches = []
                for dec in splits_iso:
                    G_obs, G_fut = dec["observed_graph"], dec["future_window_graph"]
                    ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
                    pm = np.array([1.0 if ids[u] in mstate["prev_seeds"] else 0.0 for u in range(len(ids))], dtype=np.float32) if mstate["prev_seeds"] else None
                    rec_arr = np.array([dec["recent_window_deg"].get(ids[u], 0.0) for u in range(len(ids))], dtype=np.float32)
                    pd_arr = np.array([mstate["prev_recent_deg"].get(ids[u], 0.0) for u in range(len(ids))], dtype=np.float32) if mstate["prev_recent_deg"] else None
                    dorm_arr = np.array([dec["dormancy_age"].get(ids[u], 0.0) / 30.0 for u in range(len(ids))], dtype=np.float32)
                    ph = align_prev_node_states(mstate["prev_G"], mstate["prev_h"], G_obs, device="cpu") if (mstate["prev_h"] is not None and mstate["prev_G"] is not None) else None
                    g_cache = precompute_selector_cache(
                        m, G_obs, prev_seed_mask=pm, prev_out_deg=pd_arr, prev_node_state=ph,
                        device="cpu", memory_mode="all", recent_out_deg=rec_arr, dormancy_age=dorm_arr,
                    )
                    gd_cur = g_cache["data"]
                    if sd == 42 and arm == "LearnedConfigF" and pd_arr is not None:
                        ct_vals = gd_cur.static_feats[:, 4].numpy()
                        frac = float(np.mean(ct_vals < 0.0))
                        ds_neg_fracs.append(frac)
                        neg_ctemp_fracs.append(frac)
                    if arm == "HandExpDecay" and gd_cur.prev_node_state is not None:
                        ct = gd_cur.static_feats[:, 4:5]
                        gd_cur.prev_node_state = gd_cur.prev_node_state * torch.exp(-0.5 * torch.clamp(-ct, min=0.0))

                    # Identical adaptive decoder across FixedDecay1.0, HandExpDecay, and LearnedConfigF
                    s_p, _, _ = neural_adaptive_select(
                        m, G_obs, 15, top_m_verify=8, adaptive_block=True, device="cpu", graph_cache=g_cache
                    )
                    arr = paired_reach_per_world(FastICGraph(G_fut), [[ids[u] for u in s_p]], trials=300, seed=9700 + dec["decision_step"])
                    reaches.append(float(arr[0].mean()))
                    sm = torch.zeros((1, len(ids)), dtype=torch.float32)
                    sm[0, s_p] = 1.0
                    with torch.no_grad():
                        mstate["prev_h"] = m.extract_node_states(gd_cur, sm)
                    mstate["prev_G"] = G_obs
                    mstate["prev_seeds"] = {ids[u] for u in s_p}
                    mstate["prev_recent_deg"] = {ids[u]: float(dec["recent_window_deg"].get(ids[u], 0.0)) for u in range(len(ids))}
                iso_eval[arm].append(float(np.mean(reaches)))
        neg_ctemp_by_ds[ds_iso] = round(float(np.mean(ds_neg_fracs)) if ds_neg_fracs else 0.0, 4)
        cf_a = np.asarray(iso_eval["LearnedConfigF"])
        fx_a = np.asarray(iso_eval["FixedDecay1.0"])
        hd_a = np.asarray(iso_eval["HandExpDecay"])
        iso_by_ds[ds_iso] = {
            **{
                arm: {"mean": round(float(np.mean(v)), 2), "std": round(float(np.std(v, ddof=1)), 2)}
                for arm, v in iso_eval.items()
            },
            "neg_ctemp_fraction": neg_ctemp_by_ds[ds_iso],
            "delta_learned_vs_fixed": _paired_t_ci(cf_a, fx_a),
            "delta_learned_vs_handexp": _paired_t_ci(cf_a, hd_a),
        }
        print(f"  [ConfigF Genuine-Recency 3-Seed | {ds_iso:22s}] {iso_by_ds[ds_iso]}", flush=True)

    return {
        "recency_baselines": recency_out,
        "rolling_calendar": rolling_cal,
        "config_f_3seed_isolation": iso_by_ds.get("CollegeMsg", {}),
        "config_f_3seed_by_dataset": iso_by_ds,
        "neg_ctemp_by_dataset": neg_ctemp_by_ds,
        "mean_negative_ctemp_fraction": round(float(np.mean(neg_ctemp_fracs)) if neg_ctemp_fracs else 0.0, 4),
    }


def exact_expected_spreads_all_subsets(G: nx.DiGraph, k: int) -> Tuple[List[Tuple[int, ...]], np.ndarray]:
    """
    Mathematically exact IC expected spread across all 2^{|E|} live-edge worlds Omega:
      sigma(S) = sum_{omega in Omega} P(omega) * |R_omega(S)|
    with zero Monte Carlo sampling error. Practical for |E| <= 16.
    """
    edges = [(int(u), int(v), float(G[u][v].get("weight", 0.1))) for u, v in G.edges()]
    n = int(G.number_of_nodes())
    m = len(edges)
    if m > 18:
        raise ValueError(f"Exact 2^|E| enumeration requires |E|<=18, got {m}")
    all_subs = [tuple(int(x) for x in c) for c in itertools.combinations(range(n), k)]
    spreads = np.zeros(len(all_subs), dtype=np.float64)
    total_prob = 0.0

    # Iterate all 2^m worlds deterministically via bitmasks
    for mask in range(1 << m):
        p_w = 1.0
        adj = [[] for _ in range(n)]
        for e_idx, (u, v, p) in enumerate(edges):
            if (mask >> e_idx) & 1:
                p_w *= p
                adj[u].append(v)
            else:
                p_w *= (1.0 - p)
        if p_w <= 0.0:
            continue
        total_prob += p_w
        # Reachable bitmask per single node v via DFS/BFS in this world
        reach_mask = [1 << u for u in range(n)]
        for src in range(n):
            vis = 1 << src
            stack = [src]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    bit = 1 << nxt
                    if not (vis & bit):
                        vis |= bit
                        stack.append(nxt)
            reach_mask[src] = vis
        for s_idx, sub in enumerate(all_subs):
            u_mask = 0
            for u in sub:
                u_mask |= reach_mask[u]
            spreads[s_idx] += p_w * float(u_mask.bit_count() if hasattr(u_mask, "bit_count") else bin(u_mask).count("1"))
    if not math.isclose(total_prob, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError(f"Live-edge probability sum mismatch: {total_prob}")
    return all_subs, spreads


def _build_adversarial_exact_graphs() -> List[Tuple[str, nx.DiGraph]]:
    """Six difficult exact-enumerable test topologies (|V| in 6..9, |E| <= 14)."""
    cases: List[Tuple[str, nx.DiGraph]] = []

    def _mk(n: int, edge_list: Sequence[Tuple[int, int, float]]) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(range(n))
        for u, v, w in edge_list:
            g.add_edge(u, v, weight=float(w))
        return g

    # 1. Directed star hub + peripheral bridge pair
    cases.append(("Star+Bridge", _mk(8, [(0, 1, 0.35), (0, 2, 0.35), (0, 3, 0.35), (0, 4, 0.35), (0, 5, 0.35), (6, 7, 0.50), (5, 6, 0.15)])))
    # 2. Disconnected 5-node cluster + 3-node chain
    cases.append(("Disconnected-2Comp", _mk(8, [(0, 1, 0.4), (0, 2, 0.4), (1, 2, 0.3), (2, 3, 0.35), (3, 4, 0.35), (5, 6, 0.5), (6, 7, 0.5)])))
    # 3. Dense 4-clique core saturating top-4 shortlist (`q_C < 1.0`, missing optimal peripheral node 4)
    cases.append((
        "CorePackTrap (qC<1)",
        _mk(
            10,
            [
                (0, 1, 0.40), (0, 2, 0.40), (0, 3, 0.40),
                (1, 2, 0.40), (1, 3, 0.40), (1, 0, 0.40),
                (2, 3, 0.40), (2, 0, 0.40), (2, 1, 0.40),
                (3, 0, 0.40), (3, 1, 0.40), (3, 2, 0.40),
                (4, 5, 0.45), (4, 6, 0.45),
            ],
        ),
    ))
    # 4. Higher-weight 4-cycle core vs disjoint pair (moderate nontrivial q_C < 1)
    cases.append((
        "DenseCycleTrap (qC<1)",
        _mk(
            10,
            [
                (0, 1, 0.55), (0, 2, 0.55), (0, 3, 0.55),
                (1, 2, 0.55), (1, 3, 0.55), (1, 0, 0.55),
                (2, 3, 0.55), (2, 0, 0.55), (2, 1, 0.55),
                (3, 0, 0.55), (3, 1, 0.55), (3, 2, 0.55),
                (4, 5, 0.60), (6, 7, 0.55),
            ],
        ),
    ))
    # 5. Asymmetric bridge bottleneck connecting two communities
    cases.append(("BridgeBottleneck", _mk(8, [(0, 1, 0.4), (0, 2, 0.4), (1, 3, 0.4), (2, 3, 0.4), (3, 4, 0.5), (4, 5, 0.45), (4, 6, 0.45), (5, 7, 0.45)])))
    # 6. Directed asymmetric funnel DAG
    cases.append(("AsymFunnelDAG", _mk(9, [(0, 2, 0.4), (0, 3, 0.4), (1, 3, 0.4), (1, 4, 0.4), (2, 5, 0.35), (3, 5, 0.35), (4, 6, 0.45), (6, 7, 0.5), (7, 8, 0.5)])))
    # 7. Core-periphery with twin spokes
    cases.append(("CoreTwinSpokes", _mk(8, [(0, 1, 0.45), (1, 0, 0.45), (0, 2, 0.4), (1, 2, 0.4), (0, 3, 0.35), (1, 4, 0.35), (5, 6, 0.45), (6, 7, 0.45)])))
    return cases


def run_exact_and_v2_ablations() -> Dict[str, Any]:
    """
    P0.2, P1.6 & P0.5 + Review 3.4:
      1. True mathematically exact 2^{|E|} live-edge enumeration across 7 diverse topologies (including q_C=1,
         q_C<1 shortlist-loss traps, disconnected, overlapping communities, and insufficient RR cap)
         verifying true exact sigma(S) = sum P(w)|R_w(S)|, q_C, and pool vs global upper/lower bound checks.
      2. Unified 3-factor Adaptive V2 factorial ablation through `adaptive_structural_rr_v2_seeds`:
         {Fixed-300, AdaptivePool} x {Fixed-22k, AdaptiveStop} x {NoSwap, VerifiedSwap}.
      3. Retrospective descriptive regime summary (explicitly labeled as retrospective, NOT LOOCV).
    """
    print("\n=== [PR-4] True 2^|E| Exact Optimality, Unified V2 Factorial, & Retrospective Regime Table ===", flush=True)
    _, glie_gt, _ = load_trained_models()

    # Part A: True Exact 2^{|E|} Enumeration across 7 adversarial topologies (including nontrivial q_C < 1)
    exact_cases = _build_adversarial_exact_graphs()
    exact_rows: List[Dict[str, Any]] = []
    exact_summary: Dict[str, List[float]] = defaultdict(list)
    q_c_vals: List[float] = []
    v1_vs_pool_opt: List[float] = []
    opim_cov_ok = conf_pool_cov_ok = conf_global_cov_ok = conf_tight_cap_uncert = 0

    for g_idx, (g_lbl, Gs) in enumerate(exact_cases):
        k_sm, pool_c = 2, 4
        fwd, rev = build_fwd_rev_csr(Gs)
        all_subs, exact_means = exact_expected_spreads_all_subsets(Gs, k_sm)
        sub_to_idx = {sub: i for i, sub in enumerate(all_subs)}
        opt_idx = int(np.argmax(exact_means))
        opt_spread = float(exact_means[opt_idx])

        pool_ids = sorted([int(x) for x in structural_shortlist(fwd, rev, k=k_sm, pool_size=pool_c, adaptive_pool=False)[0]])
        pool_set = set(pool_ids)
        pool_sub_idxs = [i for i, sub in enumerate(all_subs) if set(sub).issubset(pool_set)]
        pool_opt_spread = float(max(exact_means[i] for i in pool_sub_idxs))
        q_c = pool_opt_spread / max(1e-6, opt_spread)
        q_c_vals.append(q_c)

        s_im, _, info_im = imm_csr_seeds(rev, k_sm, eps=0.15, seed=42 + g_idx, max_rr=12000, num_threads=4)
        s_op, _, info_op = opim_c_csr_seeds(rev, k_sm, eps=0.10, seed=42 + g_idx, max_rr_per_bank=8000, num_threads=4)
        s_uc, _, _ = celf_csr_seeds(fwd, list(range(Gs.number_of_nodes())), k_sm, mc_sims=1000, seed=43 + g_idx)
        s_gt, _, _ = neural_adaptive_select(glie_gt, Gs, k_sm, top_m_verify=8, adaptive_block=True, device="cpu")
        s_v1_nosw, _, _ = adaptive_structural_rr_v1_seeds(fwd, rev_csr=rev, k=k_sm, pool_size=pool_c, adaptive_pool=False, eps=0.20, seed=42 + g_idx, max_rr=6000, num_threads=4, fixed_rr=0, rounds=0)
        s_v1, _, _ = adaptive_structural_rr_v1_seeds(fwd, rev_csr=rev, k=k_sm, pool_size=pool_c, adaptive_pool=False, eps=0.20, seed=42 + g_idx, max_rr=6000, num_threads=4, fixed_rr=0, rounds=2)
        s_cf, _, info_cf = confidence_adaptive_rr_seeds(fwd, rev_csr=rev, k=k_sm, eps=0.10, seed=42 + g_idx, cap_per_bank=8000, num_threads=4, adaptive_pool=False, pool_size=pool_c)
        _, _, info_tiny = confidence_adaptive_rr_seeds(fwd, rev_csr=rev, k=k_sm, eps=0.05, seed=42 + g_idx, cap_per_bank=50, num_threads=4, adaptive_pool=False, pool_size=pool_c)
        if not info_tiny["certified_within_pool"]:
            conf_tight_cap_uncert += 1

        method_map = {
            "IMM": s_im, "OPIM-C": s_op, "CELF (1k)": s_uc,
            "GLIE-GT (Adapt)": s_gt, "V1-NoSwap": s_v1_nosw,
            "Adaptive-V1": s_v1, "Confidence-RR": s_cf,
        }
        row_scores: Dict[str, float] = {}
        for mnm, s_pick in method_map.items():
            key = tuple(sorted(int(u) for u in s_pick))
            sc = float(exact_means[sub_to_idx[key]])
            row_scores[mnm] = round(sc, 4)
            exact_summary[mnm].append(sc / max(1e-6, opt_spread))
        v1_vs_pool_opt.append(row_scores["Adaptive-V1"] / max(1e-6, pool_opt_spread))
        # Exact theoretical bound checks (Review 4.3 & 3.4):
        # Global OPIM-C: sigma_L <= sigma(S) and global S* <= sigma_U
        # Pool-scoped Confidence-RR: sigma_L <= sigma(S) and pool-optimal S_C* <= sigma_U
        if info_op["sigma_lower"] <= row_scores["OPIM-C"] + 1e-6 and opt_spread <= info_op["sigma_upper"] + 1e-6:
            opim_cov_ok += 1
        if info_cf["sigma_lower"] <= row_scores["Confidence-RR"] + 1e-6 and pool_opt_spread <= info_cf["sigma_upper"] + 1e-6:
            conf_pool_cov_ok += 1
        if info_cf["sigma_lower"] <= row_scores["Confidence-RR"] + 1e-6 and opt_spread <= info_cf["sigma_upper"] + 1e-6:
            conf_global_cov_ok += 1
        exact_rows.append({
            "topology": g_lbl, "nodes": Gs.number_of_nodes(), "edges": Gs.number_of_edges(),
            "exact_worlds": 1 << Gs.number_of_edges(), "exact_opt": round(opt_spread, 4),
            "pool_opt": round(pool_opt_spread, 4), "q_C": round(q_c, 4),
            "conf_sigma_lower": round(float(info_cf["sigma_lower"]), 4),
            "conf_sigma_upper": round(float(info_cf["sigma_upper"]), 4),
            "scores": row_scores,
        })

    exact_block = {
        "enumeration_mode": "exact_2_to_E_live_edge_universe",
        "num_graphs": len(exact_cases),
        "mean_q_C": round(float(np.mean(q_c_vals)), 4),
        "min_q_C": round(float(np.min(q_c_vals)), 4),
        "max_q_C": round(float(np.max(q_c_vals)), 4),
        "v1_mean_in_pool_ratio": round(float(np.mean(v1_vs_pool_opt)), 4),
        "opim_bound_exact_coverage": f"{opim_cov_ok}/{len(exact_cases)}",
        "confidence_rr_pool_bound_exact_coverage": f"{conf_pool_cov_ok}/{len(exact_cases)}",
        "confidence_rr_global_bound_exact_coverage": f"{conf_global_cov_ok}/{len(exact_cases)}",
        "tiny_cap_un_certified_count": f"{conf_tight_cap_uncert}/{len(exact_cases)}",
        "mean_opt_ratio": {m: round(float(np.mean(v)), 4) for m, v in exact_summary.items()},
        "per_graph": exact_rows,
    }
    print(f"  [True Exact 2^|E| Opt] mean_q_C={exact_block['mean_q_C']} | opt_ratio={exact_block['mean_opt_ratio']} | bounds=(OPIM {exact_block['opim_bound_exact_coverage']}, ConfRR-pool {exact_block['confidence_rr_pool_bound_exact_coverage']})", flush=True)

    # Part B: Unified 3-Factor V2 Factorial Ablation via adaptive_structural_rr_v2_seeds
    # Factor 1: Pool in {Fixed-300, Adaptive}; Factor 2: Stop in {Fixed-22k, AdaptiveStop}; Factor 3: Swap in {NoSwap, VerifiedSwap}
    v2_ablation: Dict[str, Any] = {}
    factor_defs = [
        ("Fixed300_Fixed22k_NoSwap", False, 300, 22000, True),
        ("Fixed300_Fixed22k_Swap", False, 300, 22000, False),
        ("Fixed300_AdpStop_NoSwap", False, 300, 6000, True),
        ("Fixed300_AdpStop_Swap", False, 300, 6000, False),
        ("AdpPool_Fixed22k_NoSwap", True, None, 22000, True),
        ("AdpPool_Fixed22k_Swap", True, None, 22000, False),
        ("AdpPool_AdpStop_NoSwap", True, None, 6000, True),
        ("AdpPool_AdpStop_Swap", True, None, 6000, False),
    ]
    for net_name in ("MathOverflow", "AskUbuntu", "Email-EuAll"):
        fwd, rev, _, _ = load_large_network_csr(net_name, use_disk_cache=True, weight_mode="wc_clipped")
        net_res: Dict[str, Any] = {}
        for k in (10, 20, 50):
            seeds_5 = [42, 43, 44, 45, 46]
            sp_v: Dict[str, List[float]] = {fn[0]: [] for fn in factor_defs}
            tm_v: Dict[str, List[float]] = {fn[0]: [] for fn in factor_defs}
            sw_acc = pools_adp = rr_adp = []
            sw_acc, pools_adp, rr_adp = [], [], []
            for sd in seeds_5:
                cell_seeds = []
                for lbl, ap, ps, init_r, nosw in factor_defs:
                    ps_eff = (max(int(ps), k) if ps is not None else None)
                    s_c, t_c, inf_c = adaptive_structural_rr_v2_seeds(
                        fwd, rev_csr=rev, k=k, seed=sd, num_threads=8,
                        initial=init_r, step=4000, cap=22000, trials=96,
                        adaptive_pool=ap, pool_size=ps_eff, skip_swap=nosw,
                    )
                    cell_seeds.append(s_c)
                    tm_v[lbl].append(float(t_c))
                    if lbl == "AdpPool_AdpStop_Swap":
                        sw_acc.append(1 if inf_c["accepted"] else 0)
                        pools_adp.append(int(inf_c["pool"]))
                        rr_adp.append(int(inf_c["rr_sets"]))

                arr = paired_spread_csr_eval(fwd, cell_seeds, trials=500, seed=7100 + sd * 13 + k, num_threads=8)
                for idx, (lbl, _, _, _, _) in enumerate(factor_defs):
                    sp_v[lbl].append(float(arr[idx].mean()))

            net_res[f"k={k}"] = {
                "pools_selected": sorted(set(pools_adp)),
                "mean_rr_used": round(float(np.mean(rr_adp)), 1),
                "verified_swaps_accepted": int(sum(sw_acc)),
                "methods": {
                    lbl: {"spread": round(float(np.mean(sp_v[lbl])), 2), "time_sec": round(float(np.median(tm_v[lbl])), 4)}
                    for lbl, _, _, _, _ in factor_defs
                },
            }
        v2_ablation[net_name] = net_res
        print(f"  [Unified 2x2x2 V2 Factorial | {net_name:12s}] k=20: {v2_ablation[net_name]['k=20']['methods']}", flush=True)

    # Part C: Retrospective Descriptive Regime Summary (explicitly retrospective, NOT held-out CV)
    rule_cases = [
        {"name": "CollegeMsg-W2", "is_const_ic": 0, "persistent_dynamic": 1, "gpu_dense": 0, "actual_nn_beats_struct": 1},
        {"name": "email-Eu-core", "is_const_ic": 0, "persistent_dynamic": 1, "gpu_dense": 0, "actual_nn_beats_struct": 1},
        {"name": "CA-GrQc-Const010", "is_const_ic": 1, "persistent_dynamic": 0, "gpu_dense": 0, "actual_nn_beats_struct": 1},
        {"name": "Email-Enron-T4", "is_const_ic": 0, "persistent_dynamic": 0, "gpu_dense": 1, "actual_nn_beats_struct": 0},
        {"name": "CA-GrQc-WC", "is_const_ic": 0, "persistent_dynamic": 0, "gpu_dense": 0, "actual_nn_beats_struct": 0},
        {"name": "ego-Facebook-WC", "is_const_ic": 0, "persistent_dynamic": 0, "gpu_dense": 0, "actual_nn_beats_struct": 0},
        {"name": "YouTube-WC", "is_const_ic": 0, "persistent_dynamic": 0, "gpu_dense": 0, "actual_nn_beats_struct": 0},
        {"name": "WikiTalk-1M-WC", "is_const_ic": 0, "persistent_dynamic": 0, "gpu_dense": 0, "actual_nn_beats_struct": 0},
    ]
    retro_fit = sum(1 for c in rule_cases if (1 if (c["is_const_ic"] or c["persistent_dynamic"]) else 0) == c["actual_nn_beats_struct"])

    return {
        "exact_small_graph_opt": exact_block,
        "v2_component_ablation": v2_ablation,
        "retrospective_descriptive_regime_summary": {
            "note": "Retrospective summary rule matching the 8 studied regimes (NOT cross-validated prediction).",
            "rule": "Use learned GLIE-GT / Mem-F only when regime is Constant-IC OR moderated persistent dynamic stream; otherwise prefer training-free Adaptive V1 / IMM / OPIM-C.",
            "retrospective_fit": f"{retro_fit}/{len(rule_cases)}",
            "cases": rule_cases,
        },
    }


def run_untouched_holdout_v2() -> Dict[str, Any]:
    """
    Immutable Holdout V2 evaluation (`p2p-Gnutella09` & `soc-sign-bitcoinalpha`):
    Verifies locked original `results/preregistered_holdout_v2_protocol.json` SHA-256 and
    frozen checkpoint SHA-256s BEFORE executing, records any timing amendments separately in
    `results/preregistered_holdout_v2_amendments.json`, and runs 5-rep timings + 1,000 paired worlds.
    """
    import hashlib as _hashlib

    EXPECTED_ORIGINAL_SHA256 = "60bafb0060a3d4741f78aa14bd8b105b87ac5245bafdc1d51543066b711f9b42"
    print("\n=== [PR-5] Immutable Pre-Registered Holdout V2 (5-Rep Timings + Paired CI) ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    glie_lite = build_glie_gt_lite().eval()
    glie_lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite.pt", map_location="cpu", weights_only=True))
    proto_path = RESULTS_DIR / "preregistered_holdout_v2_protocol.json"
    if not proto_path.exists():
        raise FileNotFoundError(
            f"Missing locked preregistered holdout protocol: {proto_path}. Restore original protocol before running holdout."
        )
    protocol_sha256 = _hashlib.sha256(proto_path.read_bytes()).hexdigest()
    if protocol_sha256 != EXPECTED_ORIGINAL_SHA256:
        raise RuntimeError(
            f"Preregistered protocol SHA-256 mismatch: expected {EXPECTED_ORIGINAL_SHA256}, got {protocol_sha256}."
        )
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    ckpts = collect_checkpoint_inventory()
    for ck_name, expected_ck_sha in protocol.get("frozen_checkpoint_sha256", {}).items():
        actual_ck_sha = ckpts.get(ck_name, {}).get("sha256")
        if actual_ck_sha != expected_ck_sha:
            raise RuntimeError(f"Frozen checkpoint {ck_name} hash mismatch: expected {expected_ck_sha}, got {actual_ck_sha}")
    amend_path = RESULTS_DIR / "preregistered_holdout_v2_amendments.json"
    amendments = json.loads(amend_path.read_text(encoding="utf-8")) if amend_path.exists() else {}
    amendments_sha256 = _hashlib.sha256(amend_path.read_bytes()).hexdigest() if amend_path.exists() else None

    # 1. Static P2P: p2p-Gnutella09 (8,114 N) with 5 repeated timing calls -> median & IQR
    G_g9 = load_static_graph("p2p-Gnutella09")
    fwd9, rev9 = build_fwd_rev_csr(G_g9)
    ic9 = FastICGraph(G_g9)
    k9 = 20
    from src.models import glie_gt_hybrid_select

    def _time5(fn) -> Tuple[List[int], float, float]:
        tms = []
        s_last: List[int] = []
        for _ in range(5):
            s_out, t_out = fn()
            tms.append(float(t_out))
            s_last = s_out
        arr_t = np.sort(np.asarray(tms, dtype=float))
        return s_last, round(float(np.median(arr_t)), 4), round(float(arr_t[3] - arr_t[1]), 4)

    s9_deg, t9_deg, iq9_deg = _time5(lambda: degree_seeds(G_g9, k9))
    s9_dd, t9_dd, iq9_dd = _time5(lambda: degree_discount_csr_seeds(fwd9, rev9, k9))
    s9_im, t9_im, iq9_im = _time5(lambda: imm_csr_seeds(rev9, k9, eps=0.25, seed=42, max_rr=80000, num_threads=4)[:2])
    s9_op, t9_op, iq9_op = _time5(lambda: opim_c_csr_seeds(rev9, k9, eps=0.15, seed=42, max_rr_per_bank=60000, num_threads=4)[:2])
    s9_uc, t9_uc, iq9_uc = _time5(lambda: celf_csr_seeds(fwd9, list(range(G_g9.number_of_nodes())), k9, mc_sims=1000, seed=43)[:2])
    s9_v1, t9_v1, iq9_v1 = _time5(lambda: adaptive_structural_rr_v1_seeds(fwd9, rev_csr=rev9, k=k9, seed=42, num_threads=4)[:2])
    s9_hy, t9_hy, iq9_hy = _time5(lambda: neural_adaptive_select(glie_gt, G_g9, k9, top_m_verify=8, adaptive_block=False, device="cpu")[:2])
    s9_gt, t9_gt, iq9_gt = _time5(lambda: neural_adaptive_select(glie_gt, G_g9, k9, top_m_verify=8, adaptive_block=True, device="cpu")[:2])
    s9_hyb, t9_hyb, iq9_hyb = _time5(lambda: glie_gt_hybrid_select(glie_gt, G_g9, k9, filter_k=100, mc_sims=200, device="cpu")[:2])

    m9_names = ["Degree", "DegreeDiscount", "IMM", "OPIM-C", "CELF-Unrest", "Adaptive-V1", "GLIE-GT (Seq)", "GLIE-GT (Adapt)", "GLIE-GT Hybrid"]
    m9_seeds = [s9_deg, s9_dd, s9_im, s9_op, s9_uc, s9_v1, s9_hy, s9_gt, s9_hyb]
    m9_times = [t9_deg, t9_dd, t9_im, t9_op, t9_uc, t9_v1, t9_hy, t9_gt, t9_hyb]
    m9_iqrs = [iq9_deg, iq9_dd, iq9_im, iq9_op, iq9_uc, iq9_v1, iq9_hy, iq9_gt, iq9_hyb]
    arr9 = paired_reach_per_world(ic9, m9_seeds, trials=1000, seed=9801)
    g9_res = {
        nm: {
            "spread": round(float(arr9[i].mean()), 2),
            "se": round(float(arr9[i].std(ddof=1) / math.sqrt(1000)), 2),
            "time_sec": float(m9_times[i]),
            "time_iqr_sec": float(m9_iqrs[i]),
        }
        for i, nm in enumerate(m9_names)
    }
    g9_paired = {
        "V1_minus_IMM": _paired_t_ci(arr9[5], arr9[2]),
        "Hybrid_minus_CELF": _paired_t_ci(arr9[8], arr9[4]),
    }

    # 2. Signed temporal: soc-sign-bitcoinalpha
    n_al, ev_al, b_al = load_bitcoin_otc_stream(num_snapshots=5, dataset_name="soc-sign-bitcoinalpha")
    al_totals: Dict[str, List[float]] = defaultdict(list)
    al_times: Dict[str, List[float]] = defaultdict(list)
    cum_e: List[Tuple[int, int, float]] = []
    known_al: set[int] = set()
    for step in range(4):
        w_lo, w_hi = b_al[step]
        f_lo, f_hi = b_al[step + 1]
        for u, v, ts, rf in ev_al:
            if w_lo <= ts <= w_hi:
                cum_e.append((u, v, rf))
                known_al.add(u)
                known_al.add(v)
        ids = sorted(known_al)
        g2l = {g: l for l, g in enumerate(ids)}
        G_obs = nx.DiGraph()
        G_obs.add_nodes_from(range(len(ids)))
        for u, v, rf in cum_e:
            G_obs.add_edge(g2l[u], g2l[v], trust=rf)
        assign_weighted_cascade_probs(G_obs)
        for u, v in G_obs.edges():
            G_obs[u][v]["weight"] = float(np.clip(G_obs[u][v]["weight"] * G_obs[u][v].get("trust", 1.0), 0.01, 0.50))

        G_fut = nx.DiGraph()
        G_fut.add_nodes_from(range(n_al))
        for u, v, ts, rf in ev_al:
            if ts > w_hi and f_lo <= ts <= f_hi:
                G_fut.add_edge(u, v, trust=rf)
        assign_weighted_cascade_probs(G_fut)
        for u, v in G_fut.edges():
            G_fut[u][v]["weight"] = float(np.clip(G_fut[u][v]["weight"] * G_fut[u][v].get("trust", 1.0), 0.01, 0.50))

        k_al = 15
        fwd_a, rev_a = build_fwd_rev_csr(G_obs)
        sd_a, td_a = degree_seeds(G_obs, k_al)
        si_a, ti_a, _ = imm_csr_seeds(rev_a, k_al, eps=0.25, seed=42 + step, max_rr=40000, num_threads=4)
        sv1_a, tv1_a, _ = adaptive_structural_rr_v1_seeds(fwd_a, rev_csr=rev_a, k=k_al, seed=42 + step, num_threads=4)
        sgt_a, tgt_a, _ = neural_adaptive_select(glie_gt, G_obs, k_al, top_m_verify=8, adaptive_block=True, device="cpu")
        arr_a = paired_reach_per_world(FastICGraph(G_fut), [[ids[u] for u in x] for x in (sd_a, si_a, sv1_a, sgt_a)], trials=1000, seed=9801 + step)
        for i, nm in enumerate(("Degree", "IMM", "Adaptive-V1", "GLIE-GT (Adapt)")):
            al_totals[nm].append(float(arr_a[i].mean()))
            al_times[nm].append(float([td_a, ti_a, tv1_a, tgt_a][i]))

    al_summary = {
        nm: {"spread": round(float(np.mean(al_totals[nm])), 2), "time_sec": round(float(np.mean(al_times[nm])), 4)}
        for nm in ("Degree", "IMM", "Adaptive-V1", "GLIE-GT (Adapt)")
    }
    outcomes = {
        "H_hold_A": g9_res["Adaptive-V1"]["spread"] >= 0.99 * g9_res["IMM"]["spread"],
        "H_hold_B": g9_res["GLIE-GT Hybrid"]["spread"] >= 0.99 * g9_res["CELF-Unrest"]["spread"] and g9_res["GLIE-GT Hybrid"]["time_sec"] < g9_res["CELF-Unrest"]["time_sec"],
        "H_hold_C": al_summary["GLIE-GT (Adapt)"]["spread"] > al_summary["Degree"]["spread"],
    }
    print(f"  [Holdout p2p-Gnutella09] {g9_res}", flush=True)
    print(f"  [Holdout bitcoinalpha]   {al_summary} | outcomes={outcomes}", flush=True)
    return {
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "amendments": amendments,
        "amendments_sha256": amendments_sha256,
        "p2p-Gnutella09": {"num_nodes": G_g9.number_of_nodes(), "num_edges": G_g9.number_of_edges(), "methods": g9_res, "paired_ci": g9_paired},
        "soc-sign-bitcoinalpha": {"num_nodes": n_al, "methods": al_summary},
        "outcomes": outcomes,
    }


def main() -> None:
    from src.run_manifest import resolve_paper_run_dir

    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="all", choices=["all", "pr0", "pr1", "pr2", "pr3", "pr4", "pr5"])
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory to mirror generated JSONs (defaults to active PAPER_RUN_ID dir when present)")
    args = parser.parse_args()
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.run_dir) if args.run_dir else resolve_paper_run_dir()
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)

    def _emit(fname: str, obj: Dict[str, Any]) -> None:
        raw = json.dumps(obj, indent=2)
        (RESULTS_DIR / fname).write_text(raw, encoding="utf-8")
        if sync_dir is not None:
            from src.run_manifest import mark_run_artifact_fresh
            (sync_dir / fname).write_text(raw, encoding="utf-8")
            mark_run_artifact_fresh(sync_dir, fname)

    gl, gt, _ = load_trained_models()
    lite = build_glie_gt_lite().eval()
    lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite.pt", map_location="cpu", weights_only=True))
    dist = build_glie_gt_lite().eval()
    dist.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_distilled.pt", map_location="cpu", weights_only=True))
    mem_f = GLIEGraphTransformer(6, 64, 3, 4, 0.1, use_learned_decay=True).eval()
    mem_f.load_state_dict(torch.load(CKPT_DIR / "glie_gt_mem_f.pt", map_location="cpu", weights_only=True))

    if args.part in ("all", "pr0"):
        print("\n=== [PR-0] Re-evaluating Fixed Adaptive Block & True Chronological Unseen Suite ===", flush=True)
        _emit("adaptive_hybrid_lite_distill.json", run_adaptive_hybrid_lite_study(gt, lite, dist))
        _emit("unseen_frozen_eval.json", run_one_shot_unseen_evaluation(gl, gt, lite, dist, mem_f))

    if args.part in ("all", "pr1"):
        _emit("learning_vs_structure_5x3.json", run_learning_vs_structure_5x3())

    if args.part in ("all", "pr2"):
        _emit("unclipped_and_multibudget_rr.json", run_unclipped_opim_and_multibudget())

    if args.part in ("all", "pr3"):
        _emit("temporal_rigor_config_f.json", run_temporal_rigor_and_config_f())

    if args.part in ("all", "pr4"):
        _emit("exact_and_v2_ablations.json", run_exact_and_v2_ablations())

    if args.part in ("all", "pr5"):
        _emit("unseen_untouched_holdout_v2.json", run_untouched_holdout_v2())
        if sync_dir is not None:
            for p_fn in ("preregistered_holdout_v2_protocol.json", "preregistered_holdout_v2_amendments.json"):
                if (RESULTS_DIR / p_fn).exists():
                    (sync_dir / p_fn).write_text((RESULTS_DIR / p_fn).read_text(encoding="utf-8"), encoding="utf-8")

    print(f"\n[peer-review-suite] Finished part={args.part} in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
