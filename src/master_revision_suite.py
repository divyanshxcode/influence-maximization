"""
Master Revision Benchmark & Validation Suite (Single-Source Immutable Output):
  1. Trains/loads GLIE-GT Lite (24,665 params), CELF-Distilled Lite, Mem-F (learned activity decay),
     and the 5-seed controlled training objective comparison (Same-Graph / Next-Period / +Marginal).
  2. Executes matched 1-thread CPU static+cross-regime suite with CSR optimization, reps=10 median/IQR,
     and isolated subprocess OS Peak RSS (ru_maxrss) for every baseline + new variants.
  3. Runs corrected 2x2 factorial suite (individual + interaction + Holm-Bonferroni + 95% CIs + retention range).
  4. Runs Adaptive Block Selection, GLIE-GT Hybrid, Lite+Distillation, and CSR microbenchmark.
  5. Runs Temporal Memory A..F decomposition, history horizon L_hist in {1,2,3,5}, and k / p / hop sweeps.
  6. Executes ONE-SHOT frozen evaluation on 3 genuinely unseen datasets (p2p-Gnutella08, soc-sign-bitcoinotc,
     wiki-talk-temporal) against pre-registered hypotheses in results/preregistered_unseen_hypotheses.json.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch

from src.baselines import celf_seeds, degree_seeds, imm_cpp_seeds, pagerank_seeds
from src.convincing_benchmarks import (
    _measure_os_peak_rss_mb_subprocess,
    _measure_time_only,
    run_matched_static_and_cross_regime,
    train_or_load_orig_glie_and_multi_ckpts,
)
from src.data_loader import (
    _compute_window_bins,
    assign_constant_cascade_probs,
    assign_weighted_cascade_probs,
    generate_synthetic_training_graphs,
    load_bitcoin_otc_stream,
    load_dynamic_snapshots,
    load_static_graph,
    load_temporal_edge_stream,
    load_wiki_talk_tail_stream,
)
from src.evaluate import load_trained_models
from src.factorial_verdict import (
    compute_verdict,
    evaluate_askubuntu_2x2,
    evaluate_school_2x2,
    evaluate_snap_temporal_2x2,
)
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEGraphTransformer,
    align_prev_node_states,
    build_glie_gt_lite,
    glie_gt_hybrid_select,
    glie_gt_lite_adaptive_hybrid_select,
    graph_to_tensor_data,
    neural_adaptive_select,
    precompute_selector_cache,
)
from src.prospective_dynamic import load_prefix_and_future_splits, paired_reach_per_world, run_prospective_suite
from src.run_manifest import (
    CKPT_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    collect_checkpoint_inventory,
    create_run_dir,
    write_run_manifest,
)
from src.train import (
    run_controlled_5seed_objective_study,
    train_glie_gt_lite_and_distilled,
    train_glie_gt_rr_lite,
    train_learned_decay_memory_model,
)

DEVICE = torch.device("cpu")


def _save(run_dir: Path, name: str, payload: Dict[str, Any]) -> str:
    p = run_dir / name
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return name


def _build_stream_prefix_splits(
    n_total: int,
    events: Sequence[Tuple[Any, ...]],
    window_bounds: Sequence[Tuple[int, int]],
    weighted_trust: bool = False,
) -> List[Dict]:
    """
    Strictly causal prefix -> next-window builder for arbitrary temporal event streams
    (supporting optional signed positive trust rating fraction in 4th tuple slot).
    """
    # Partition strictly via tie-safe chronological equal_events window boundaries
    ts_arr = np.array([int(e[2]) for e in events], dtype=np.int64)
    splits = [arr.tolist() for arr in _compute_window_bins(ts_arr, max(2, len(window_bounds)), "equal_events") if len(arr) > 0]
    cum_edges: List[Tuple[int, int, float]] = []
    known_gids = set()
    decisions: List[Dict] = []
    for pos in range(len(splits) - 1):
        cur_idxs = splits[pos]
        next_idxs = splits[pos + 1]
        for i in cur_idxs:
            ev = events[int(i)]
            u, v = int(ev[0]), int(ev[1])
            rf = float(ev[3]) if (weighted_trust and len(ev) >= 4) else 1.0
            cum_edges.append((u, v, rf))
            known_gids.add(u)
            known_gids.add(v)

        sorted_known = sorted(known_gids)
        g_to_loc = {gid: loc for loc, gid in enumerate(sorted_known)}
        G_obs = nx.DiGraph()
        G_obs.add_nodes_from(range(len(sorted_known)))
        for gid, loc in g_to_loc.items():
            G_obs.nodes[loc]["global_id"] = gid

        edge_trust_obs: Dict[Tuple[int, int], float] = {}
        for u, v, rf in cum_edges:
            lu, lv = g_to_loc[u], g_to_loc[v]
            edge_trust_obs[(lu, lv)] = max(edge_trust_obs.get((lu, lv), 0.0), rf)
        G_obs.add_edges_from(edge_trust_obs.keys())
        assign_weighted_cascade_probs(G_obs)
        if weighted_trust:
            for (lu, lv), rf in edge_trust_obs.items():
                G_obs[lu][lv]["weight"] = float(np.clip(G_obs[lu][lv]["weight"] * rf, 0.01, 0.40))

        G_next = nx.DiGraph()
        G_next.add_nodes_from(range(n_total))
        edge_trust_next: Dict[Tuple[int, int], float] = {}
        for i in next_idxs:
            ev = events[int(i)]
            u, v = int(ev[0]), int(ev[1])
            rf = float(ev[3]) if (weighted_trust and len(ev) >= 4) else 1.0
            edge_trust_next[(u, v)] = max(edge_trust_next.get((u, v), 0.0), rf)
        G_next.add_edges_from(edge_trust_next.keys())
        assign_weighted_cascade_probs(G_next)
        if weighted_trust:
            for (u, v), rf in edge_trust_next.items():
                G_next[u][v]["weight"] = float(np.clip(G_next[u][v]["weight"] * rf, 0.01, 0.40))

        next_out_active = {u for u in range(n_total) if G_next.out_degree(u) > 0}
        decisions.append({
            "decision_step": pos + 1,
            "prefix_through_window": pos + 1,
            "target_window": pos + 2,
            "observed_graph": G_obs,
            "loc_to_g": {loc: gid for gid, loc in g_to_loc.items()},
            "future_window_graph": G_next,
            "future_window_active_senders": next_out_active,
        })
    return decisions


def run_adaptive_hybrid_lite_study(glie_gt, glie_lite, glie_distilled) -> Dict[str, Any]:
    """Compare Adaptive-Block, Fixed b in {1,2,4,8}, Hybrid-CELF, Deg-CELF, Lite vs Distilled, & CSR speed."""
    print("\n=== [Stage C] Adaptive Block, Hybrid-CELF, Lite+Distill, CSR Speedup ===", flush=True)
    k = 20
    static_block_cmp: Dict[str, Any] = {}
    hybrid_cmp: Dict[str, Any] = {}
    lite_cmp: Dict[str, Any] = {}

    for ds_name in ("ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"):
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        n = G.number_of_nodes()

        # 1. Fixed b in {1,2,4,8} vs Adaptive
        cfg_seeds, cfg_times, cfg_blocks = {}, {}, {}
        for b in (1, 2, 4, 8):
            s, dt, info = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=b, device="cpu")
            cfg_seeds[f"b={b}"] = s
            cfg_times[f"b={b}"] = round(dt, 4)
            cfg_blocks[f"b={b}"] = [int(x) for x in info.get("block_sizes_history", [])]
        s_ad, dt_ad, info_ad = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, adaptive_block=True, device="cpu")
        cfg_seeds["Adaptive"] = s_ad
        cfg_times["Adaptive"] = round(dt_ad, 4)
        cfg_blocks["Adaptive"] = [int(x) for x in info_ad.get("block_sizes_history", [])]

        names_blk = list(cfg_seeds.keys())
        bmeans = np.zeros((len(names_blk), 5), dtype=np.float64)
        for rep in range(5):
            arr = paired_reach_per_world(ic, [cfg_seeds[m] for m in names_blk], trials=400, seed=3100 + rep)
            bmeans[:, rep] = arr.mean(axis=1)
        b1_val = float(np.mean(bmeans[0]))
        static_block_cmp[ds_name] = {
            m: {
                "mean_2k": round(float(np.mean(bmeans[i])), 2),
                "std_5block": round(float(np.std(bmeans[i])), 2),
                "retention_pct_vs_b1": round(100.0 * float(np.mean(bmeans[i])) / max(1e-6, b1_val), 2),
                "runtime_sec": cfg_times[m],
                "speedup_vs_b1": round(cfg_times["b=1"] / max(1e-4, cfg_times[m]), 2),
                "blocks_history": cfg_blocks[m],
            }
            for i, m in enumerate(names_blk)
        }

        # 2. Hybrid & Candidate Filtering
        deg_ranked = [int(u) for u, _ in sorted(G.out_degree(), key=lambda x: x[1], reverse=True)][:100]
        s_dc, t_dc, _ = celf_seeds(G, k, mc_sims=150, seed=42, candidate_limit=100, eligible_nodes=deg_ranked)
        s_fc, t_fc, _ = celf_seeds(G, k, mc_sims=150, seed=42, candidate_limit=250)
        s_im, t_im, _ = imm_cpp_seeds(G, k, eps=0.25, seed=42, max_rr=80000)
        s_h50, t_h50, inf_50 = glie_gt_hybrid_select(glie_gt, G, k, filter_k=50, mc_sims=150, device="cpu")
        s_h100, t_h100, inf_100 = glie_gt_hybrid_select(glie_gt, G, k, filter_k=100, mc_sims=150, device="cpu")
        s_lhy, t_lhy, inf_lhy = glie_gt_lite_adaptive_hybrid_select(glie_distilled, G, k, filter_k=100, mc_sims=150, device="cpu")

        hmap = {
            "Degree-Filter-100 + CELF": (s_dc, t_dc),
            "CELF (Deg-250)": (s_fc, t_fc),
            "IMM (C++ -O3)": (s_im, t_im),
            "GLIE-GT (Adaptive)": (s_ad, dt_ad),
            "GLIE-GT Hybrid (k=50)": (s_h50, t_h50),
            "GLIE-GT Hybrid (k=100)": (s_h100, t_h100),
            "GLIE-GT-Lite (Hybrid)": (s_lhy, t_lhy),
        }
        hnames = list(hmap.keys())
        hmeans = np.zeros((len(hnames), 5), dtype=np.float64)
        for rep in range(5):
            arr = paired_reach_per_world(ic, [hmap[m][0] for m in hnames], trials=400, seed=3200 + rep)
            hmeans[:, rep] = arr.mean(axis=1)
        hybrid_cmp[ds_name] = {
            m: {
                "mean_2k": round(float(np.mean(hmeans[i])), 2),
                "std_5block": round(float(np.std(hmeans[i])), 2),
                "runtime_sec": round(float(hmap[m][1]), 4),
            }
            for i, m in enumerate(hnames)
        }
        hybrid_cmp[ds_name]["GLIE-GT Hybrid (k=100)"]["neural_filter_sec"] = inf_100["neural_filter_sec"]
        hybrid_cmp[ds_name]["GLIE-GT Hybrid (k=100)"]["celf_verify_sec"] = inf_100["celf_verify_sec"]

        # 3. Lite & Knowledge Distillation
        s_l, t_l, inf_l = neural_adaptive_select(glie_lite, G, k, top_m_verify=4, adaptive_block=True, device="cpu")
        s_d, t_d, inf_d = neural_adaptive_select(glie_distilled, G, k, top_m_verify=4, adaptive_block=True, device="cpu")
        lmap = {
            "GLIE-GT (Adaptive, 129.9K)": (s_ad, dt_ad),
            "GLIE-GT-Lite (Spread, 24.7K)": (s_l, t_l),
            "GLIE-GT-Lite (Distilled, 24.7K)": (s_d, t_d),
        }
        lnames = list(lmap.keys())
        lmeans = np.zeros((len(lnames), 5), dtype=np.float64)
        for rep in range(5):
            arr = paired_reach_per_world(ic, [lmap[m][0] for m in lnames], trials=400, seed=3300 + rep)
            lmeans[:, rep] = arr.mean(axis=1)
        full_sp = float(np.mean(lmeans[0]))
        lite_cmp[ds_name] = {
            m: {
                "mean_2k": round(float(np.mean(lmeans[i])), 2),
                "retention_vs_full_pct": round(100.0 * float(np.mean(lmeans[i])) / max(1e-6, full_sp), 2),
                "runtime_sec": round(float(lmap[m][1]), 4),
                "speedup_vs_full": round(dt_ad / max(1e-4, float(lmap[m][1])), 2),
            }
            for i, m in enumerate(lnames)
        }
        print(
            f"  [Static {ds_name:12s}] b1={b1_val:.1f}({cfg_times['b=1']:.2f}s) | "
            f"Adapt={static_block_cmp[ds_name]['Adaptive']['mean_2k']:.1f}({dt_ad:.2f}s) | "
            f"Hybrid100={hybrid_cmp[ds_name]['GLIE-GT Hybrid (k=100)']['mean_2k']:.1f}({t_h100:.2f}s) | "
            f"DistillLite={lite_cmp[ds_name]['GLIE-GT-Lite (Distilled, 24.7K)']['mean_2k']:.1f}({t_d:.2f}s)",
            flush=True,
        )

    # Dynamic per-window block recovery check (explicitly checking CollegeMsg W2 & email-Eu-core W2..W5)
    dyn_window_recovery: Dict[str, Any] = {}
    for ds_name in ("CollegeMsg", "email-Eu-core-temporal"):
        _, decs = load_prefix_and_future_splits(ds_name, num_windows=5, window_mode="equal_events")
        w_list = []
        for dec in decs:
            G_obs, G_fut = dec["observed_graph"], dec["future_window_graph"]
            ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
            arms_s, arms_t, arms_blk = {}, {}, {}
            for key, kw in [
                ("b=1", {"block_size": 1}),
                ("b=4", {"block_size": 4}),
                ("b=8", {"block_size": 8}),
                ("Adaptive", {"adaptive_block": True}),
                ("Adaptive-2HopPen", {"adaptive_block": True, "overlap_hops": 2, "overlap_lambda": 0.15}),
            ]:
                ls, rt, inf = neural_adaptive_select(glie_gt, G_obs, 15, top_m_verify=8, device="cpu", **kw)
                arms_s[key] = [ids[u] for u in ls]
                arms_t[key] = round(rt, 4)
                arms_blk[key] = [int(x) for x in inf.get("block_sizes_history", [])]
            sim = FastICGraph(G_fut)
            order_k = ("b=1", "b=4", "b=8", "Adaptive", "Adaptive-2HopPen")
            arr = paired_reach_per_world(sim, [arms_s[k_] for k_ in order_k], trials=250, seed=4400 + dec["decision_step"])
            m_vals = {k_: round(float(np.mean(arr[i])), 2) for i, k_ in enumerate(order_k)}
            b1_r = m_vals["b=1"]
            w_list.append({
                "window": f"W{dec['target_window']}",
                "reaches": m_vals,
                "times_sec": arms_t,
                "ret_b4_pct": round(100.0 * m_vals["b=4"] / max(1e-6, b1_r), 2),
                "ret_b8_pct": round(100.0 * m_vals["b=8"] / max(1e-6, b1_r), 2),
                "ret_adaptive_pct": round(100.0 * m_vals["Adaptive"] / max(1e-6, b1_r), 2),
                "ret_adaptive_2hop_pct": round(100.0 * m_vals["Adaptive-2HopPen"] / max(1e-6, b1_r), 2),
                "adaptive_blocks": arms_blk["Adaptive"],
            })
        dyn_window_recovery[ds_name] = w_list

    # Priority 7 + Reviewer Sec B.1: Synthetic validation sweep over (tau_ov, overlap_lambda, overlap_hops)
    # Uses strictly held-out synthetic validation graphs (NO real-dataset tuning!)
    val_syn = generate_synthetic_training_graphs(num_graphs=64, min_nodes=60, max_nodes=200, seed=42)[52:58]
    syn_sweep = {}
    for cfg_lbl, kw in [
        ("tau=0.10,h1", {"overlap_threshold": 0.10, "overlap_hops": 1, "overlap_lambda": 0.0}),
        ("tau=0.25,h1", {"overlap_threshold": 0.25, "overlap_hops": 1, "overlap_lambda": 0.0}),
        ("tau=0.40,h1", {"overlap_threshold": 0.40, "overlap_hops": 1, "overlap_lambda": 0.0}),
        ("tau=0.60,h1", {"overlap_threshold": 0.60, "overlap_hops": 1, "overlap_lambda": 0.0}),
        ("tau=0.25,h1,lam=0.15", {"overlap_threshold": 0.25, "overlap_hops": 1, "overlap_lambda": 0.15}),
        ("tau=0.25,h2,lam=0.15", {"overlap_threshold": 0.25, "overlap_hops": 2, "overlap_lambda": 0.15}),
    ]:
        rets, times_s = [], []
        for gi, Gv in enumerate(val_syn):
            icv = FastICGraph(Gv)
            sb1, _, _ = neural_adaptive_select(glie_gt, Gv, 10, top_m_verify=8, block_size=1, device="cpu")
            sad, t_sad, _ = neural_adaptive_select(glie_gt, Gv, 10, top_m_verify=8, adaptive_block=True, device="cpu", **kw)
            a = paired_reach_per_world(icv, [sb1, sad], trials=200, seed=9400 + gi)
            rets.append(100.0 * float(a[1].mean()) / max(1e-6, float(a[0].mean())))
            times_s.append(t_sad)
        syn_sweep[cfg_lbl] = {"mean_ret_pct": round(float(np.mean(rets)), 2), "mean_time_sec": round(float(np.mean(times_s)), 4)}

    # Cross-call selector cache speedup on ego-Facebook
    G_fb = load_static_graph("ego-Facebook")
    d_fb = graph_to_tensor_data(G_fb, device="cpu")
    A_csr = d_fb.get_sparse_adj()
    X_test = torch.randn((G_fb.number_of_nodes(), 64))
    t0 = time.perf_counter()
    for _ in range(16):
        _ = torch.sparse.mm(A_csr, X_test)
    csr_16_sec = round(time.perf_counter() - t0, 4)
    t1 = time.perf_counter()
    for _ in range(16):
        out = torch.zeros_like(X_test)
        out.index_add_(0, d_fb.dst, X_test[d_fb.src] * d_fb.edge_prob.unsqueeze(-1))
    scatter_16_sec = round(time.perf_counter() - t1, 4)

    _, dt_uncached, _ = neural_adaptive_select(glie_distilled, G_fb, 10, top_m_verify=4, adaptive_block=True, device="cpu")
    fb_cache = precompute_selector_cache(glie_distilled, G_fb, device="cpu")
    _, dt_cached, _ = neural_adaptive_select(glie_distilled, G_fb, 10, top_m_verify=4, adaptive_block=True, device="cpu", graph_cache=fb_cache)

    return {
        "static_block_comparison": static_block_cmp,
        "hybrid_comparison": hybrid_cmp,
        "lite_and_distillation": lite_cmp,
        "dynamic_per_window_recovery": dyn_window_recovery,
        "synthetic_adaptive_threshold_sweep": syn_sweep,
        "csr_optimization_benchmark": {
            "dataset": "ego-Facebook",
            "op_repetitions": 16,
            "csr_sparse_mm_sec": csr_16_sec,
            "edge_scatter_sec": scatter_16_sec,
            "speedup": round(scatter_16_sec / max(1e-4, csr_16_sec), 2),
            "lite_uncached_k10_sec": round(dt_uncached, 4),
            "lite_cached_k10_sec": round(dt_cached, 4),
        },
    }


def run_memory_decomposition_af_and_history(glie_gt, glie_mem_f) -> Dict[str, Any]:
    """
    Temporal Memory Feature Decomposition (Improvement 4: Configs A..F)
    + Prefix History Horizon Sweep L_hist in {1, 2, 3, 5}.
    """
    print("\n=== [Stage D1] Temporal Memory A..F Decomposition & L_hist Sweep ===", flush=True)
    configs = [
        ("A_GraphOnly", "none", False, "glie_gt"),
        ("B_PrevDeg", "prev_deg_only", False, "glie_gt"),
        ("C_PrevSeeds", "prev_seeds_only", False, "glie_gt"),
        ("D_PrevHidden", "none", True, "glie_gt"),
        ("E_AllPrev_Fixed", "all", True, "glie_gt"),
        ("F_LearnedDecayGate", "all", True, "glie_mem_f"),
    ]
    af_results: Dict[str, Any] = {}
    for ds_name in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
        _, decs = load_prefix_and_future_splits(ds_name, num_windows=5, window_mode="equal_events")
        states = {
            c[0]: {"prev_seeds": set(), "prev_deg": {}, "prev_G": None, "prev_h": None}
            for c in configs
        }
        win_reaches: Dict[str, List[float]] = {c[0]: [] for c in configs}
        win_rows = []
        for dec in decs:
            G_obs, G_fut = dec["observed_graph"], dec["future_window_graph"]
            ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
            cur_deg = {ids[u]: float(G_obs.out_degree(u)) for u in range(G_obs.number_of_nodes())}
            chosen_by_cfg = {}
            for cname, mode, use_h, mtag in configs:
                st = states[cname]
                model = glie_mem_f if mtag == "glie_mem_f" else glie_gt
                n = G_obs.number_of_nodes()
                pm = np.array([1.0 if ids[u] in st["prev_seeds"] else 0.0 for u in range(n)], dtype=np.float32) if (mode in ("all", "prev_seeds_only") and st["prev_seeds"]) else None
                pd = np.array([st["prev_deg"].get(ids[u], 0.0) for u in range(n)], dtype=np.float32) if (mode in ("all", "prev_deg_only") and st["prev_deg"]) else None
                ph = align_prev_node_states(st["prev_G"], st["prev_h"], G_obs, device="cpu") if (use_h and st["prev_h"] is not None and st["prev_G"] is not None) else None
                ls, _, _ = neural_adaptive_select(
                    model, G_obs, 15, prev_seed_mask=pm, prev_out_deg=pd, prev_node_state=ph,
                    top_m_verify=8, adaptive_block=True, device="cpu", memory_mode=mode,
                )
                g_seeds = [ids[u] for u in ls]
                chosen_by_cfg[cname] = g_seeds
                # Advance state
                gd = graph_to_tensor_data(G_obs, pm, pd, prev_node_state=ph, device="cpu", memory_mode=mode)
                sm = torch.zeros((1, n), dtype=torch.float32)
                sm[0, ls] = 1.0
                with torch.no_grad():
                    st["prev_h"] = model.extract_node_states(gd, sm)
                st["prev_G"] = G_obs
                st["prev_seeds"] = set(g_seeds)
                st["prev_deg"] = cur_deg

            sim = FastICGraph(G_fut)
            mc_t = 120 if "sx" in ds_name else 200
            arr = paired_reach_per_world(sim, [chosen_by_cfg[c[0]] for c in configs], trials=mc_t, seed=5500 + dec["decision_step"])
            row = {"window": f"W{dec['target_window']}"}
            for idx, (cname, _, _, _) in enumerate(configs):
                val = round(float(np.mean(arr[idx])), 2)
                win_reaches[cname].append(val)
                row[cname] = val
            win_rows.append(row)

        means = {c[0]: round(float(np.mean(win_reaches[c[0]])), 2) for c in configs}
        base_a = means["A_GraphOnly"]
        deltas = {c[0]: round(means[c[0]] - base_a, 2) for c in configs}
        af_results[ds_name] = {"means": means, "delta_vs_A": deltas, "windows": win_rows}
        print(f"  [Mem A-F {ds_name:22s}] " + " | ".join(f"{k[:6]}={deltas[k]:+.2f}" for k in deltas), flush=True)

    # Prefix history horizon L_hist in {1, 2, 3, 5} evaluating W5 future window across all 3 SNAP streams
    l_hist_res: Dict[str, Any] = {}
    for ds_name in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
        n_tot, raw_ev, _ = load_temporal_edge_stream(ds_name, num_snapshots=6, window_mode="equal_events")
        ts_ev = np.array([int(e[2]) for e in raw_ev], dtype=np.int64)
        splits = [arr.tolist() for arr in _compute_window_bins(ts_ev, 6, "equal_events") if len(arr) > 0]
        target_idxs = splits[-1]
        G_fut = nx.DiGraph()
        G_fut.add_nodes_from(range(n_tot))
        G_fut.add_edges_from((raw_ev[i][0], raw_ev[i][1]) for i in target_idxs)
        assign_weighted_cascade_probs(G_fut)
        sim = FastICGraph(G_fut)

        horizon_seeds = {}
        horizon_times = {}
        for L in (1, 2, 3, 5):
            used_bins = splits[5 - L : 5]
            obs_edges = [(raw_ev[i][0], raw_ev[i][1]) for b in used_bins for i in b]
            known = sorted({u for u, _ in obs_edges} | {v for _, v in obs_edges})
            g2l = {g: l for l, g in enumerate(known)}
            G_obs = nx.DiGraph()
            G_obs.add_nodes_from(range(len(known)))
            G_obs.add_edges_from((g2l[u], g2l[v]) for u, v in obs_edges)
            assign_weighted_cascade_probs(G_obs)
            ls, rt, _ = neural_adaptive_select(glie_gt, G_obs, 15, top_m_verify=8, adaptive_block=True, device="cpu")
            horizon_seeds[L] = [known[u] for u in ls]
            horizon_times[L] = round(rt, 4)
        mc_lh = 150 if "sx" in ds_name else 300
        arr = paired_reach_per_world(sim, [horizon_seeds[L] for L in (1, 2, 3, 5)], trials=mc_lh, seed=6600)
        l_hist_res[ds_name] = {
            f"L={L}": {"reach": round(float(np.mean(arr[i])), 2), "runtime_sec": horizon_times[L]}
            for i, L in enumerate((1, 2, 3, 5))
        }

    # 5-seed real-graph robustness for GLIE-GT-Lite (24.7K) & Config F (129,996 params)
    seeds_5 = (42, 123, 456, 789, 999)
    five_seed_lite_real: Dict[str, Any] = {}
    for ds_s in ("ego-Facebook", "CA-GrQc"):
        G_s = load_static_graph(ds_s)
        ic_s = FastICGraph(G_s)
        lite_sp, hy_sp = [], []
        for s in seeds_5:
            p_ls = CKPT_DIR / f"glie_gt_lite_s{s}.pt"
            if not p_ls.exists():
                continue
            ms = build_glie_gt_lite()
            ms.load_state_dict(torch.load(p_ls, map_location="cpu", weights_only=True))
            ms.eval()
            s_a, _, _ = neural_adaptive_select(ms, G_s, 20, top_m_verify=4, adaptive_block=True, device="cpu")
            s_h, _, _ = glie_gt_lite_adaptive_hybrid_select(ms, G_s, 20, filter_k=100, mc_sims=150, device="cpu")
            lite_sp.append(float(paired_reach_per_world(ic_s, [s_a], trials=500, seed=6700 + s)[0].mean()))
            hy_sp.append(float(paired_reach_per_world(ic_s, [s_h], trials=500, seed=6700 + s)[0].mean()))
        if lite_sp:
            five_seed_lite_real[ds_s] = {
                "lite_adapt_mean": round(float(np.mean(lite_sp)), 2),
                "lite_adapt_std": round(float(np.std(lite_sp)), 2),
                "lite_hybrid_mean": round(float(np.mean(hy_sp)), 2),
                "lite_hybrid_std": round(float(np.std(hy_sp)), 2),
            }

    _, decs_cm = load_prefix_and_future_splits("CollegeMsg", num_windows=5, window_mode="equal_events")
    memf_vals = []
    for s in seeds_5:
        p_fs = CKPT_DIR / f"glie_gt_mem_f_s{s}.pt"
        if not p_fs.exists():
            continue
        mf = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, use_learned_decay=True)
        mf.load_state_dict(torch.load(p_fs, map_location="cpu", weights_only=True))
        mf.eval()
        st_f = {"prev_seeds": set(), "prev_deg": {}, "prev_G": None, "prev_h": None}
        wr = []
        for dec in decs_cm:
            G_obs, G_fut = dec["observed_graph"], dec["future_window_graph"]
            ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
            n = G_obs.number_of_nodes()
            pm = np.array([1.0 if ids[u] in st_f["prev_seeds"] else 0.0 for u in range(n)], dtype=np.float32) if st_f["prev_seeds"] else None
            pd = np.array([st_f["prev_deg"].get(ids[u], 0.0) for u in range(n)], dtype=np.float32) if st_f["prev_deg"] else None
            ph = align_prev_node_states(st_f["prev_G"], st_f["prev_h"], G_obs, device="cpu") if (st_f["prev_h"] is not None and st_f["prev_G"] is not None) else None
            ls, _, _ = neural_adaptive_select(mf, G_obs, 15, prev_seed_mask=pm, prev_out_deg=pd, prev_node_state=ph, top_m_verify=8, adaptive_block=True, device="cpu", memory_mode="all")
            g_s = [ids[u] for u in ls]
            wr.append(float(paired_reach_per_world(FastICGraph(G_fut), [g_s], trials=150, seed=6800 + dec["decision_step"])[0].mean()))
            gd = graph_to_tensor_data(G_obs, pm, pd, prev_node_state=ph, device="cpu", memory_mode="all")
            sm = torch.zeros((1, n), dtype=torch.float32); sm[0, ls] = 1.0
            with torch.no_grad():
                st_f["prev_h"] = mf.extract_node_states(gd, sm)
            st_f["prev_G"] = G_obs; st_f["prev_seeds"] = set(g_s)
            st_f["prev_deg"] = {ids[u]: float(G_obs.out_degree(u)) for u in range(n)}
        memf_vals.append(float(np.mean(wr)))
    if memf_vals:
        five_seed_lite_real["CollegeMsg_MemF"] = {
            "mean": round(float(np.mean(memf_vals)), 2),
            "std": round(float(np.std(memf_vals)), 2),
        }

    return {"configs_af": af_results, "history_horizon_L": l_hist_res, "five_seed_lite_and_memf_real": five_seed_lite_real}


def run_parameter_sweeps(glie_gt, glie_lite, glie_distilled) -> Dict[str, Any]:
    """Sweeps over k in {5,10,20,50,100}, edge prob p in {0.01,0.05,0.10,0.20}, and gate_hops in {2,4,6,8}."""
    print("\n=== [Stage E] Parameter Sweeps (Budget k, Constant-IC p, Reachability Hops) ===", flush=True)
    G_ca = load_static_graph("CA-GrQc")
    ic_ca = FastICGraph(G_ca)

    # 1. Budget sweep k in {5, 10, 20, 50, 100}
    k_sweep = {}
    for k in (5, 10, 20, 50, 100):
        s_d, t_d = degree_seeds(G_ca, k)
        s_c, t_c, _ = celf_seeds(G_ca, k, mc_sims=120, seed=42, candidate_limit=250)
        s_i, t_i, _ = imm_cpp_seeds(G_ca, k, eps=0.25, seed=42, max_rr=60000)
        s_g1, t_g1, _ = neural_adaptive_select(glie_gt, G_ca, k, top_m_verify=8, block_size=1, device="cpu")
        s_ga, t_ga, _ = neural_adaptive_select(glie_gt, G_ca, k, top_m_verify=8, adaptive_block=True, device="cpu")
        s_gl, t_gl, _ = neural_adaptive_select(glie_lite, G_ca, k, top_m_verify=4, adaptive_block=True, device="cpu")
        s_gh, t_gh, _ = glie_gt_hybrid_select(glie_gt, G_ca, k, filter_k=min(120, max(60, 2 * k)), mc_sims=120, device="cpu")
        s_lh, t_lh, _ = glie_gt_lite_adaptive_hybrid_select(glie_distilled, G_ca, k, filter_k=min(120, max(60, 2 * k)), mc_sims=120, device="cpu")
        names = ["Degree", "CELF (FW)", "IMM (C++)", "GLIE-GT (b=1)", "GLIE-GT (Adaptive)", "GLIE-GT-Lite", "GLIE-GT Hybrid", "GLIE-GT-Lite (Hybrid)"]
        slist = [s_d, s_c, s_i, s_g1, s_ga, s_gl, s_gh, s_lh]
        tlist = [t_d, t_c, t_i, t_g1, t_ga, t_gl, t_gh, t_lh]
        arr = paired_reach_per_world(ic_ca, slist, trials=400, seed=7100 + k)
        k_sweep[f"k={k}"] = {
            nm: {"reach": round(float(np.mean(arr[i])), 2), "time_sec": round(float(tlist[i]), 4)}
            for i, nm in enumerate(names)
        }

    # 2. Transmission probability sweep p in {0.01, 0.05, 0.10, 0.20} on CA-GrQc (k=20)
    p_sweep = {}
    for p_val in (0.01, 0.05, 0.10, 0.20):
        G_p = assign_constant_cascade_probs(G_ca.copy(), p=p_val)
        ic_p = FastICGraph(G_p)
        s_d, t_d = degree_seeds(G_p, 20)
        s_c, t_c, _ = celf_seeds(G_p, 20, mc_sims=100, seed=42, candidate_limit=200)
        s_i, t_i, _ = imm_cpp_seeds(G_p, 20, eps=0.25, seed=42, max_rr=60000)
        s_ga, t_ga, _ = neural_adaptive_select(glie_gt, G_p, 20, top_m_verify=8, adaptive_block=True, device="cpu")
        s_gh, t_gh, _ = glie_gt_hybrid_select(glie_gt, G_p, 20, filter_k=100, mc_sims=100, device="cpu")
        s_lh, t_lh, _ = glie_gt_lite_adaptive_hybrid_select(glie_distilled, G_p, 20, filter_k=100, mc_sims=100, device="cpu")
        names = ["Degree", "CELF (FW)", "IMM (C++)", "GLIE-GT (Adaptive)", "GLIE-GT Hybrid", "GLIE-GT-Lite (Hybrid)"]
        slist = [s_d, s_c, s_i, s_ga, s_gh, s_lh]
        tlist = [t_d, t_c, t_i, t_ga, t_gh, t_lh]
        arr = paired_reach_per_world(ic_p, slist, trials=400, seed=7200 + int(p_val * 100))
        p_sweep[f"p={p_val:.2f}"] = {
            nm: {"reach": round(float(np.mean(arr[i])), 2), "time_sec": round(float(tlist[i]), 4)}
            for i, nm in enumerate(names)
        }

    # 3. Reachability distance gate sweep hops in {2, 4, 6, 8}
    hop_sweep = {}
    for h_val in (2, 4, 6, 8):
        orig_h = glie_gt.gate_hops
        glie_gt.gate_hops = h_val
        s_h, t_h, _ = neural_adaptive_select(glie_gt, G_ca, 20, top_m_verify=8, adaptive_block=True, device="cpu")
        glie_gt.gate_hops = orig_h
        arr = paired_reach_per_world(ic_ca, [s_h], trials=400, seed=7300 + h_val)
        hop_sweep[f"hops={h_val}"] = {"reach": round(float(np.mean(arr[0])), 2), "time_sec": round(float(t_h), 4)}

    return {"budget_sweep_CA_GrQc": k_sweep, "prob_sweep_CA_GrQc_k20": p_sweep, "gate_hop_sweep_CA_GrQc": hop_sweep}


def run_one_shot_unseen_evaluation(glie, glie_gt, glie_lite, glie_distilled, glie_mem_f) -> Dict[str, Any]:
    """
    Execute strictly ONCE on the 3 newly added unseen SNAP datasets under frozen weights,
    explicitly scoring against results/preregistered_unseen_hypotheses.json.
    """
    print("\n=== [Stage F] ONE-SHOT Frozen Evaluation on Unseen SNAP Datasets ===", flush=True)
    prereg_path = RESULTS_DIR / "preregistered_unseen_hypotheses.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))

    # 1. Static p2p-Gnutella08 (k=20, 2,000 paired worlds)
    G_gn = load_static_graph("p2p-Gnutella08")
    ic_gn = FastICGraph(G_gn)
    k_gn = 20
    gn_runs = {
        "Degree": degree_seeds(G_gn, k_gn),
        "CELF (Fixed-World)": celf_seeds(G_gn, k_gn, mc_sims=150, seed=42, candidate_limit=250)[:2],
        "IMM (C++ -O3)": imm_cpp_seeds(G_gn, k_gn, eps=0.25, seed=42, max_rr=80000)[:2],
        "GLIE-Adapted": neural_adaptive_select(glie, G_gn, k_gn, top_m_verify=8, device="cpu")[:2],
        "GLIE-GT (b=1)": neural_adaptive_select(glie_gt, G_gn, k_gn, top_m_verify=8, block_size=1, device="cpu")[:2],
        "GLIE-GT (b=4)": neural_adaptive_select(glie_gt, G_gn, k_gn, top_m_verify=8, block_size=4, device="cpu")[:2],
        "GLIE-GT (b=8)": neural_adaptive_select(glie_gt, G_gn, k_gn, top_m_verify=8, block_size=8, device="cpu")[:2],
        "GLIE-GT (Adaptive)": neural_adaptive_select(glie_gt, G_gn, k_gn, top_m_verify=8, adaptive_block=True, device="cpu")[:2],
        "GLIE-GT-Lite (Adaptive)": neural_adaptive_select(glie_lite, G_gn, k_gn, top_m_verify=4, adaptive_block=True, device="cpu")[:2],
        "GLIE-GT-Lite (Distilled)": neural_adaptive_select(glie_distilled, G_gn, k_gn, top_m_verify=4, adaptive_block=True, device="cpu")[:2],
        "GLIE-GT Hybrid": glie_gt_hybrid_select(glie_gt, G_gn, k_gn, filter_k=100, mc_sims=150, device="cpu")[:2],
        "GLIE-GT-Lite (Hybrid)": glie_gt_lite_adaptive_hybrid_select(glie_distilled, G_gn, k_gn, filter_k=100, mc_sims=150, device="cpu")[:2],
    }
    gn_names = list(gn_runs.keys())
    gn_arr = np.zeros((len(gn_names), 5), dtype=np.float64)
    for b in range(5):
        a = paired_reach_per_world(ic_gn, [gn_runs[m][0] for m in gn_names], trials=400, seed=8100 + b)
        gn_arr[:, b] = a.mean(axis=1)
    gn_res = {
        m: {
            "mean_2k": round(float(np.mean(gn_arr[i])), 2),
            "std_5block": round(float(np.std(gn_arr[i])), 2),
            "runtime_sec": round(float(gn_runs[m][1]), 4),
        }
        for i, m in enumerate(gn_names)
    }
    print(
        f"  [Unseen p2p-Gnutella08] IMM={gn_res['IMM (C++ -O3)']['mean_2k']} ({gn_res['IMM (C++ -O3)']['runtime_sec']}s) | "
        f"b1={gn_res['GLIE-GT (b=1)']['mean_2k']} ({gn_res['GLIE-GT (b=1)']['runtime_sec']}s) | "
        f"Adapt={gn_res['GLIE-GT (Adaptive)']['mean_2k']} ({gn_res['GLIE-GT (Adaptive)']['runtime_sec']}s) | "
        f"Hybrid={gn_res['GLIE-GT Hybrid']['mean_2k']} ({gn_res['GLIE-GT Hybrid']['runtime_sec']}s)",
        flush=True,
    )

    # 2. Temporal helper for Bitcoin OTC & Wiki-Talk Tail
    def _eval_unseen_stream(ds_label: str, n_tot: int, events: Sequence, bounds: Sequence, weighted_trust: bool, mc_w: int, budget: int) -> Dict:
        decs = _build_stream_prefix_splits(n_tot, events, bounds, weighted_trust=weighted_trust)
        arms = ("Degree", "CELF (Fixed-World)", "IMM (C++ -O3)", "GLIE-GT (b=1)", "GLIE-GT (Adaptive)", "GLIE-GT-Lite (Adaptive)", "GLIE-GT Hybrid", "GLIE-GT-Lite (Hybrid)", "GLIE-GT Mem-F")
        win_reaches = {a: [] for a in arms}
        win_times = {a: [] for a in arms}
        mem_state_f = {"prev_seeds": set(), "prev_deg": {}, "prev_G": None, "prev_h": None}
        per_win = []
        for dec in decs:
            G_obs, G_fut = dec["observed_graph"], dec["future_window_graph"]
            ids = [dec["loc_to_g"][u] for u in range(G_obs.number_of_nodes())]
            n_obs = G_obs.number_of_nodes()
            cands_lim = min(200, n_obs)
            max_rr = 25000 if "Wiki" in ds_label else 60000

            s_d, t_d = degree_seeds(G_obs, budget)
            s_c, t_c, _ = celf_seeds(G_obs, budget, mc_sims=80 if "Wiki" in ds_label else 120, seed=42 + dec["decision_step"], candidate_limit=cands_lim)
            s_i, t_i, _ = imm_cpp_seeds(G_obs, budget, eps=0.35 if "Wiki" in ds_label else 0.25, seed=42, max_rr=max_rr)
            s_b1, t_b1, _ = neural_adaptive_select(glie_gt, G_obs, budget, top_m_verify=8, block_size=1, device="cpu")
            s_ad, t_ad, _ = neural_adaptive_select(glie_gt, G_obs, budget, top_m_verify=8, adaptive_block=True, device="cpu")
            s_li, t_li, _ = neural_adaptive_select(glie_lite, G_obs, budget, top_m_verify=4, adaptive_block=True, device="cpu")
            s_hy, t_hy, _ = glie_gt_hybrid_select(glie_gt, G_obs, budget, filter_k=min(80, n_obs), mc_sims=80 if "Wiki" in ds_label else 120, device="cpu")
            s_lh, t_lh, _ = glie_gt_lite_adaptive_hybrid_select(glie_distilled, G_obs, budget, filter_k=min(80, n_obs), mc_sims=80 if "Wiki" in ds_label else 120, device="cpu")

            cur_deg = {ids[u]: float(G_obs.out_degree(u)) for u in range(n_obs)}
            pm = np.array([1.0 if ids[u] in mem_state_f["prev_seeds"] else 0.0 for u in range(n_obs)], dtype=np.float32) if mem_state_f["prev_seeds"] else None
            pd = np.array([mem_state_f["prev_deg"].get(ids[u], 0.0) for u in range(n_obs)], dtype=np.float32) if mem_state_f["prev_deg"] else None
            ph = align_prev_node_states(mem_state_f["prev_G"], mem_state_f["prev_h"], G_obs, device="cpu") if (mem_state_f["prev_h"] is not None and mem_state_f["prev_G"] is not None) else None
            s_mf, t_mf, _ = neural_adaptive_select(
                glie_mem_f, G_obs, budget, prev_seed_mask=pm, prev_out_deg=pd, prev_node_state=ph,
                top_m_verify=8, adaptive_block=True, device="cpu", memory_mode="all",
            )
            gd = graph_to_tensor_data(G_obs, pm, pd, prev_node_state=ph, device="cpu", memory_mode="all")
            sm = torch.zeros((1, n_obs), dtype=torch.float32)
            sm[0, s_mf] = 1.0
            with torch.no_grad():
                mem_state_f["prev_h"] = glie_mem_f.extract_node_states(gd, sm)
            mem_state_f["prev_G"] = G_obs
            mem_state_f["prev_seeds"] = {ids[u] for u in s_mf}
            mem_state_f["prev_deg"] = cur_deg

            chosen = {
                "Degree": ([ids[u] for u in s_d], t_d),
                "CELF (Fixed-World)": ([ids[u] for u in s_c], t_c),
                "IMM (C++ -O3)": ([ids[u] for u in s_i], t_i),
                "GLIE-GT (b=1)": ([ids[u] for u in s_b1], t_b1),
                "GLIE-GT (Adaptive)": ([ids[u] for u in s_ad], t_ad),
                "GLIE-GT-Lite (Adaptive)": ([ids[u] for u in s_li], t_li),
                "GLIE-GT Hybrid": ([ids[u] for u in s_hy], t_hy),
                "GLIE-GT-Lite (Hybrid)": ([ids[u] for u in s_lh], t_lh),
                "GLIE-GT Mem-F": ([ids[u] for u in s_mf], t_mf),
            }
            sim_fut = FastICGraph(G_fut)
            arr = paired_reach_per_world(sim_fut, [chosen[a][0] for a in arms], trials=mc_w, seed=8500 + dec["decision_step"])
            wrow = {"window": f"W{dec['target_window']}"}
            for i, a in enumerate(arms):
                rval = round(float(np.mean(arr[i])), 2)
                win_reaches[a].append(rval)
                win_times[a].append(round(float(chosen[a][1]), 4))
                wrow[a] = rval
            per_win.append(wrow)

        summary = {
            a: {
                "mean_reach": round(float(np.mean(win_reaches[a])), 2),
                "mean_time_sec": round(float(np.mean(win_times[a])), 4),
            }
            for a in arms
        }
        print(
            f"  [Unseen {ds_label:15s}] IMM={summary['IMM (C++ -O3)']['mean_reach']}({summary['IMM (C++ -O3)']['mean_time_sec']:.2f}s) | "
            f"b1={summary['GLIE-GT (b=1)']['mean_reach']}({summary['GLIE-GT (b=1)']['mean_time_sec']:.2f}s) | "
            f"Adapt={summary['GLIE-GT (Adaptive)']['mean_reach']}({summary['GLIE-GT (Adaptive)']['mean_time_sec']:.2f}s) | "
            f"MemF={summary['GLIE-GT Mem-F']['mean_reach']}",
            flush=True,
        )
        return {"num_global_nodes": n_tot, "budget": budget, "summary": summary, "windows": per_win}

    n_btc, ev_btc, b_btc = load_bitcoin_otc_stream(num_snapshots=5)
    btc_res = _eval_unseen_stream("soc-sign-bitcoinotc", n_btc, ev_btc, b_btc, weighted_trust=True, mc_w=300, budget=15)

    n_wt, ev_wt, b_wt = load_wiki_talk_tail_stream(num_snapshots=5, max_events=250_000)
    wt_res = _eval_unseen_stream("wiki-talk-temporal", n_wt, ev_wt, b_wt, weighted_trust=False, mc_w=200, budget=15)

    # Evaluate pre-registered hypotheses strictly post-hoc
    h1_pass = (
        (gn_res["GLIE-GT (b=1)"]["runtime_sec"] / max(1e-4, gn_res["GLIE-GT (Adaptive)"]["runtime_sec"]) >= 2.0)
        and (btc_res["summary"]["GLIE-GT (b=1)"]["mean_time_sec"] / max(1e-4, btc_res["summary"]["GLIE-GT (Adaptive)"]["mean_time_sec"]) >= 2.0)
        and (wt_res["summary"]["GLIE-GT (b=1)"]["mean_time_sec"] / max(1e-4, wt_res["summary"]["GLIE-GT (Adaptive)"]["mean_time_sec"]) >= 2.0)
    )
    h2_pass = gn_res["GLIE-GT (Adaptive)"]["mean_2k"] >= gn_res["GLIE-GT (b=8)"]["mean_2k"] - 1e-6
    h3_classical_competitive = gn_res["IMM (C++ -O3)"]["mean_2k"] >= gn_res["GLIE-GT (Adaptive)"]["mean_2k"] - 1.0
    h4_memf_stable = (
        abs(btc_res["summary"]["GLIE-GT Mem-F"]["mean_reach"] - btc_res["summary"]["GLIE-GT (Adaptive)"]["mean_reach"]) <= 0.05 * btc_res["summary"]["GLIE-GT (Adaptive)"]["mean_reach"]
        and abs(wt_res["summary"]["GLIE-GT Mem-F"]["mean_reach"] - wt_res["summary"]["GLIE-GT (Adaptive)"]["mean_reach"]) <= 0.05 * wt_res["summary"]["GLIE-GT (Adaptive)"]["mean_reach"]
    )
    return {
        "preregistration": prereg,
        "p2p-Gnutella08": {"num_nodes": G_gn.number_of_nodes(), "num_edges": G_gn.number_of_edges(), "methods": gn_res},
        "soc-sign-bitcoinotc": btc_res,
        "wiki-talk-temporal": wt_res,
        "hypothesis_outcomes": {
            "H1_adaptive_speedup_ge_2x": h1_pass,
            "H2_adaptive_ge_b8_gnutella": h2_pass,
            "H3_classical_competitive_on_gnutella": h3_classical_competitive,
            "H4_memf_within_5pct_of_adaptive": h4_memf_stable,
        },
        "protocol_deviations": {
            "Gnutella_edge_clipping": "Loader uses [0.01, 0.50] WC clipping rather than preregistered [0.02, 0.35].",
            "Bitcoin_and_WikiTalk_mc_trials": "300 paired trials (Bitcoin OTC) and 200 (WikiTalk) vs preregistered 400 and 300 due to CPU budget.",
            "WikiTalk_future_diffusion": "Evaluated with aggregated future-window FastICGraph rather than stream TimeRespectingICGraph.",
        },
    }


def main() -> None:
    torch.set_num_threads(1)
    t_start = time.perf_counter()

    # Step 1: Train / verify Lite, Diverse Marginal Distilled Lite, 5-seed Lite & Mem-F, & 5-Seed Objective Study
    print("\n=== [Stage A] Models & Controlled 5-Seed Training Objective Study ===", flush=True)
    orig_meta = train_or_load_orig_glie_and_multi_ckpts(force_retrain=False)
    # Retrain distilled checkpoint once if 5-seed checkpoints haven't been created with diverse teacher yet
    need_diverse_retrain = not (CKPT_DIR / "glie_gt_lite_s42.pt").exists()
    lite_meta = train_glie_gt_lite_and_distilled(force_retrain=need_diverse_retrain, epochs=35, seed=42)
    rr_lite_meta = train_glie_gt_rr_lite(force_retrain=False, epochs=35, seed=42)
    mem_f_meta = train_learned_decay_memory_model(force_retrain=False, epochs=35, seed=42)
    import argparse

    parser = argparse.ArgumentParser(description="Run master conference revision benchmark suite")
    parser.add_argument("--fast-resume", action="store_true", help="Reuse cached five_seed & prospective JSONs")
    parser.add_argument("--run-dir", type=str, default=None, help="Existing run directory to write artifacts into")
    parser.add_argument("--skip-manifest", action="store_true", help="Defer manifest.json and PAPER_RUN_ID.txt publishing to downstream run_manifest CLI")
    cli_args, _ = parser.parse_known_args()

    reuse_1 = RESULTS_DIR / "runs" / "20261212_173626Z_master_conference_revision"
    reuse_2 = RESULTS_DIR / "runs" / "20261213_093432Z_master_conference_revision"
    fast_resume = bool(cli_args.fast_resume)
    fs_cache = RESULTS_DIR / "five_seed_objective_study.json"
    if fast_resume and fs_cache.exists():
        five_seed_obj = json.loads(fs_cache.read_text(encoding="utf-8"))
        print("[master-suite] Reusing verified five_seed_objective_study.json", flush=True)
    else:
        five_seed_obj = run_controlled_5seed_objective_study(seeds=(42, 123, 456, 789, 999), epochs=35)
        fs_cache.write_text(json.dumps(five_seed_obj, indent=2), encoding="utf-8")

    # Create or target ONE single immutable master run directory for 100% single-source linkage
    prev_run = RESULTS_DIR / "runs" / "20261211_170637Z_full_conference_suite"
    if cli_args.run_dir:
        run_dir = Path(cli_args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_dir("master_conference_revision", set_as_paper_run=not cli_args.skip_manifest)
    print(f"[master-suite] Single-source immutable run dir: {run_dir}", flush=True)

    # Carry over immutable diagnostic files from prior verified run
    artifacts: List[str] = []
    for fname in (
        "multi_checkpoint_variance.json",
        "budget_by_block.json",
        "hop_analysis.json",
        "block_overlap_rescoring.json",
        "causal_bridge_validation.json",
        "win_loss_dissection.json",
        "fairness_extension.json",
    ):
        src_p = prev_run / fname
        if src_p.exists():
            shutil.copy2(src_p, run_dir / fname)
            artifacts.append(fname)
    for res_extra in (
        "three_changes_results.json",
        "preregistered_unseen_hypotheses.json",
        "touplegdd_results.json",
        "touplegdd_finetuned_results.json",
        "cuda_gpu_timings.json",
        "cuda_gpu_timings_v2.json",
        "large_network_rr_benchmark.json",
        "adaptive_v1_v2_benchmark.json",
        "residual_and_regime_check.json",
        "askubuntu_recall_diagnostic.json",
    ):
        rp = RESULTS_DIR / res_extra
        if rp.exists():
            shutil.copy2(rp, run_dir / res_extra)
            artifacts.append(res_extra)

    train_hist_path = RESULTS_DIR / "training_history.json"
    offline_times: Dict[str, Any] = {
        "GLIE": None,
        "GLIE-GT": None,
        "GLIE-GT-Lite": lite_meta.get("lite_train_sec"),
        "GLIE-GT-Lite-RR": rr_lite_meta.get("train_sec"),
        "GLIE-GT-MemF": mem_f_meta.get("train_sec"),
    }
    if train_hist_path.exists():
        th = json.loads(train_hist_path.read_text(encoding="utf-8"))
        if "GLIE" in th and th["GLIE"].get("train_time_sec"):
            offline_times["GLIE"] = float(th["GLIE"]["train_time_sec"][0])
        if "GLIE-GT" in th and th["GLIE-GT"].get("train_time_sec"):
            offline_times["GLIE-GT"] = float(th["GLIE-GT"]["train_time_sec"][0])
    for m_k, ck_p in (
        ("GLIE", CKPT_DIR / "glie_meta.json"),
        ("GLIE-GT", CKPT_DIR / "glie_gt_meta.json"),
        ("GLIE-GT-Lite", CKPT_DIR / "glie_gt_lite_meta.json"),
        ("GLIE-GT-Lite-RR", CKPT_DIR / "glie_gt_lite_rr_meta.json"),
        ("GLIE-GT-MemF", CKPT_DIR / "glie_gt_mem_f_meta.json"),
    ):
        if offline_times.get(m_k) is None and ck_p.exists():
            offline_times[m_k] = json.loads(ck_p.read_text(encoding="utf-8")).get("train_sec")
    artifacts.append(_save(run_dir, "training_meta.json", {
        "offline_times": offline_times,
        "extra_ckpts": orig_meta,
        "lite_distill_meta": lite_meta,
        "rr_lite_meta": rr_lite_meta,
        "mem_f_meta": mem_f_meta,
    }))

    artifact_provenance: Dict[str, Any] = {}
    for fname in artifacts:
        if fname in (
            "multi_checkpoint_variance.json", "budget_by_block.json", "hop_analysis.json",
            "block_overlap_rescoring.json", "causal_bridge_validation.json",
            "win_loss_dissection.json", "fairness_extension.json",
        ):
            artifact_provenance[fname] = {"status": "reused", "source_run": prev_run.name}
        elif fname in ("adaptive_v1_v2_benchmark.json", "residual_and_regime_check.json", "askubuntu_recall_diagnostic.json"):
            artifact_provenance[fname] = {
                "status": "inherited_results_json",
                "source": f"results/{fname}",
                "inherited_from_run": "20261214_111257Z_master_conference_revision",
            }
        elif fname in ("three_changes_results.json", "preregistered_unseen_hypotheses.json", "touplegdd_results.json", "touplegdd_finetuned_results.json", "cuda_gpu_timings.json", "cuda_gpu_timings_v2.json", "large_network_rr_benchmark.json"):
            artifact_provenance[fname] = {
                "status": "inherited_results_json",
                "source": f"results/{fname}",
                "inherited_from_run": "20261213_102555Z_master_conference_revision" if fname != "cuda_gpu_timings_v2.json" else "20261213_154500Z_master_conference_revision",
            }
        else:
            artifact_provenance[fname] = {"status": "fresh", "source_run": run_dir.name}

    # Load all frozen checkpoints AFTER training completes
    glie, glie_gt, _ = load_trained_models()
    glie_lite = build_glie_gt_lite().to(DEVICE)
    glie_lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite.pt", map_location=DEVICE, weights_only=True))
    glie_lite.eval()
    glie_distilled = build_glie_gt_lite().to(DEVICE)
    glie_distilled.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_distilled.pt", map_location=DEVICE, weights_only=True))
    glie_distilled.eval()
    glie_mem_f = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, use_learned_decay=True).to(DEVICE)
    glie_mem_f.load_state_dict(torch.load(CKPT_DIR / "glie_gt_mem_f.pt", map_location=DEVICE, weights_only=True))
    glie_mem_f.eval()

    # Step 2: Prospective Dynamic Suite & Matched Static Suite
    if fast_resume and (reuse_2 / "prospective_dynamic.json").exists():
        prospective = json.loads((reuse_2 / "prospective_dynamic.json").read_text(encoding="utf-8"))
        artifact_provenance["prospective_dynamic.json"] = {"status": "reused", "source_run": reuse_2.name}
        print(f"[master-suite] Reusing verified prospective_dynamic.json from {reuse_2.name}", flush=True)
    elif fast_resume and (reuse_1 / "prospective_dynamic.json").exists():
        prospective = json.loads((reuse_1 / "prospective_dynamic.json").read_text(encoding="utf-8"))
        artifact_provenance["prospective_dynamic.json"] = {"status": "reused", "source_run": reuse_1.name}
        print(f"[master-suite] Reusing verified prospective_dynamic.json from {reuse_1.name}", flush=True)
    else:
        prospective = run_prospective_suite(
            datasets=("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"),
            window_modes=("equal_events", "equal_duration"),
            mc_worlds_per_block=200,
        )
        artifact_provenance["prospective_dynamic.json"] = {"status": "fresh", "source_run": run_dir.name}
    artifacts.append(_save(run_dir, "prospective_dynamic.json", prospective))

    if fast_resume and (reuse_2 / "matched_benchmarks.json").exists():
        matched = json.loads((reuse_2 / "matched_benchmarks.json").read_text(encoding="utf-8"))
        artifact_provenance["matched_benchmarks.json"] = {"status": "reused", "source_run": reuse_2.name}
        print(f"[master-suite] Reusing verified matched_benchmarks.json from {reuse_2.name}", flush=True)
    elif fast_resume and (reuse_1 / "matched_benchmarks.json").exists():
        matched = json.loads((reuse_1 / "matched_benchmarks.json").read_text(encoding="utf-8"))
        artifact_provenance["matched_benchmarks.json"] = {"status": "reused", "source_run": reuse_1.name}
        print(f"[master-suite] Reusing verified matched_benchmarks.json from {reuse_1.name}", flush=True)
    else:
        matched = run_matched_static_and_cross_regime(offline_times, num_threads=1)
        artifact_provenance["matched_benchmarks.json"] = {"status": "fresh", "source_run": run_dir.name}
    artifacts.append(_save(run_dir, "matched_benchmarks.json", matched))

    # Step 3: Corrected 2x2 factorial verdict with Holm-Bonferroni & retention min/max/>5%
    if fast_resume and (reuse_2 / "factorial_2x2_verdict.json").exists():
        fv_payload = json.loads((reuse_2 / "factorial_2x2_verdict.json").read_text(encoding="utf-8"))
        artifact_provenance["factorial_2x2_verdict.json"] = {"status": "reused", "source_run": reuse_2.name}
        print(f"[master-suite] Reusing verified factorial_2x2_verdict.json from {reuse_2.name}", flush=True)
    else:
        school = evaluate_school_2x2(glie_gt, reps=3)
        ubuntu = evaluate_askubuntu_2x2(glie_gt, reps=3)
        snap_k15 = evaluate_snap_temporal_2x2(glie_gt, budget=15, reps=3)
        verdict = compute_verdict(school, ubuntu, snap_k15)
        fv_payload = {
            "checkpoint": "checkpoints/glie_gt.pt",
            "checkpoint_sha256": hashlib.sha256((CKPT_DIR / "glie_gt.pt").read_bytes()).hexdigest(),
            "torch_num_threads": 1,
            "reps_per_decision": 3,
            "school": school,
            "ubuntu": ubuntu,
            "snap_k15": snap_k15,
            "verdict": verdict,
        }
        artifact_provenance["factorial_2x2_verdict.json"] = {"status": "fresh", "source_run": run_dir.name}
    (RESULTS_DIR / "factorial_2x2_verdict.json").write_text(json.dumps(fv_payload, indent=2), encoding="utf-8")
    artifacts.append(_save(run_dir, "factorial_2x2_verdict.json", fv_payload))

    # Step 4: Adaptive Block, Hybrid, Lite+Distillation, CSR study
    if fast_resume and (reuse_2 / "adaptive_hybrid_lite_distill.json").exists():
        adapt_res = json.loads((reuse_2 / "adaptive_hybrid_lite_distill.json").read_text(encoding="utf-8"))
        artifact_provenance["adaptive_hybrid_lite_distill.json"] = {"status": "reused", "source_run": reuse_2.name}
        print(f"[master-suite] Reusing verified adaptive_hybrid_lite_distill.json from {reuse_2.name}", flush=True)
    else:
        adapt_res = run_adaptive_hybrid_lite_study(glie_gt, glie_lite, glie_distilled)
        artifact_provenance["adaptive_hybrid_lite_distill.json"] = {"status": "fresh", "source_run": run_dir.name}
    artifacts.append(_save(run_dir, "adaptive_hybrid_lite_distill.json", adapt_res))

    # Step 5: Memory A..F decomposition, prefix horizon L_hist, 5-seed objective study
    mem_af = run_memory_decomposition_af_and_history(glie_gt, glie_mem_f)
    artifact_provenance["memory_af_and_5seed.json"] = {"status": "fresh", "source_run": run_dir.name}
    artifacts.append(_save(run_dir, "memory_af_and_5seed.json", {**mem_af, "five_seed_objective_study": five_seed_obj}))

    # Step 6: Sweeps (k, p, gate_hops)
    sweeps = run_parameter_sweeps(glie_gt, glie_lite, glie_distilled)
    artifact_provenance["sweeps_and_rss.json"] = {"status": "fresh", "source_run": run_dir.name}
    artifacts.append(_save(run_dir, "sweeps_and_rss.json", sweeps))

    # Step 7: ONE-SHOT frozen evaluation on p2p-Gnutella08, soc-sign-bitcoinotc, wiki-talk-temporal
    unseen = run_one_shot_unseen_evaluation(glie, glie_gt, glie_lite, glie_distilled, glie_mem_f)
    artifact_provenance["unseen_frozen_eval.json"] = {"status": "fresh", "source_run": run_dir.name}
    artifacts.append(_save(run_dir, "unseen_frozen_eval.json", unseen))

    total_sec = round(time.perf_counter() - t_start, 2)
    (run_dir / "_provenance_sidecar.json").write_text(json.dumps(artifact_provenance, indent=2), encoding="utf-8")
    if not cli_args.skip_manifest:
        write_run_manifest(
            run_dir,
            tag="master_conference_revision",
            datasets=[
                "ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc",
                "CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow",
                "HighSchool2013", "sx-askubuntu", "email-Eu-core-department-labels",
                "p2p-Gnutella08", "soc-sign-bitcoinotc", "wiki-talk-temporal",
            ],
            config={
                "torch_num_threads": 1,
                "static_mc_worlds": 10000,
                "preregistered_unseen_frozen": True,
                "total_suite_sec": total_sec,
            },
            artifacts=artifacts,
            artifact_provenance=artifact_provenance,
        )
    print(f"\n[master-suite] ALL DONE in {total_sec}s -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
