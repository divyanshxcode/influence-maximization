"""
Conference-grade research extensions runner:
1. High-budget (k <= 50) fine-tuning of GLIE-GT on CUDA GPU.
2. Large-scale SNAP evaluation (Email-Enron 36.7K N, soc-Epinions1 75.9K N).
3. Block-greedy gradient selection Pareto study (block_size b in {1, 2, 4}).
4. Dynamic temporal upgrades:
   - 5-seed confidence intervals on existing Table IV snapshots
   - Frequency-weighted empirical cascade dynamic snapshots
   - True time-respecting continuous chronological cascades (TimeRespectingICGraph)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.baselines import (
    degree_seeds,
    imm_seeds,
    pagerank_seeds,
    random_seeds,
    static_freeze_seeds,
)
from src.data_loader import (
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
    load_dynamic_snapshots,
    load_static_graph,
    load_temporal_edge_stream,
)
from src.evaluate import RESULTS_DIR, CKPT_DIR, load_trained_models
from src.ic_simulator import FastICGraph, TimeRespectingICGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    GNNRanker,
    align_prev_node_states,
    gnn_rank_select,
    graph_to_tensor_data,
    neural_adaptive_select,
)
from src.train import build_temporal_sequence_dataset, train_single_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def _timed(fn):
    _sync()
    t0 = time.perf_counter()
    res = fn()
    _sync()
    return res, round(time.perf_counter() - t0, 4)


def _verify_5seed(sim: FastICGraph, seeds: List[int], eval_mc: int = 400, base_seed: int = 100) -> tuple[float, float]:
    vals = [sim.estimate_spread(seeds, mc_sims=eval_mc, seed=base_seed + r) for r in range(5)]
    return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)


def _build_high_budget_dataset(graphs, samples_per_graph: int = 20, mc_sims: int = 200, seed: int = 777):
    """Build synthetic IC spread labels sampling seed budgets k in [1, 50]."""
    rng = np.random.default_rng(seed)
    dataset = []
    for g_idx, G in enumerate(graphs):
        ic = FastICGraph(G)
        n = G.number_of_nodes()
        out_deg = np.array([float(G.out_degree(u)) for u in range(n)], dtype=np.float32)
        if g_idx % 3 == 0:
            prev_seed = np.zeros(n, dtype=np.float32)
            prev_seed[rng.choice(n, size=min(10, n), replace=False)] = 1.0
            prev_deg = np.maximum(0.0, out_deg + rng.normal(0.0, 1.5, size=n)).astype(np.float32)
            g_tensor = graph_to_tensor_data(G, prev_seed_mask=prev_seed, prev_out_deg=prev_deg, device=DEVICE)
        else:
            g_tensor = graph_to_tensor_data(G, device=DEVICE)

        w_out = np.array(
            [sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u)) for u in range(n)],
            dtype=np.float64,
        )
        prob_bias = (w_out + 1e-3) / np.sum(w_out + 1e-3)
        masks = np.zeros((samples_per_graph, n), dtype=np.float32)
        targets = np.zeros(samples_per_graph, dtype=np.float32)

        for s_idx in range(samples_per_graph):
            if s_idx < 3:
                k = 1
            elif s_idx < 10:
                k = int(rng.integers(5, min(25, max(6, n // 4)) + 1))
            else:
                k = int(rng.integers(20, min(55, max(22, n // 3)) + 1))
            chosen = rng.choice(n, size=min(k, n), replace=False, p=prob_bias if s_idx % 2 == 0 else None)
            masks[s_idx, chosen] = 1.0
            targets[s_idx] = ic.estimate_spread(chosen, mc_sims=mc_sims, seed=seed + g_idx * 100 + s_idx)

        dataset.append((g_tensor, torch.from_numpy(masks).to(DEVICE), torch.from_numpy(targets).to(DEVICE)))
    return dataset


def run_high_budget_retraining(glie_orig: GLIEEstimator, glie_gt_orig: GLIEGraphTransformer) -> Dict[str, dict]:
    """Fine-tune GLIE-GT on budgets k in [1, 55] and compare before vs. after."""
    print("\n=== [Ext 1] High-Budget (k<=50) Fine-Tuning on", DEVICE, "===")
    graphs = generate_synthetic_training_graphs(num_graphs=48, min_nodes=90, max_nodes=300, seed=707)
    train_data = _build_high_budget_dataset(graphs[:38], samples_per_graph=20, mc_sims=200, seed=707)
    val_data = _build_high_budget_dataset(graphs[38:], samples_per_graph=18, mc_sims=200, seed=808)

    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=10, num_steps=4, num_nodes=160, seed=909)
    temp_data = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=200, seed=919)
    temp_gpu = [
        [
            (
                G_t,
                graph_to_tensor_data(G_t, device=DEVICE),
                m_t.to(DEVICE),
                y_t.to(DEVICE),
                rm_t.to(DEVICE),
            )
            for G_t, _, m_t, y_t, rm_t in seq
        ]
        for seq in temp_data
    ]

    gt_k50 = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
    gt_k50.load_state_dict(torch.load(CKPT_DIR / "glie_gt.pt", map_location=DEVICE, weights_only=True))

    hist = train_single_model(
        "GLIE-GT-HighK",
        gt_k50,
        train_data,
        val_data,
        temporal_seqs=temp_gpu,
        epochs=25,
        lr=8e-4,
        seed=42,
    )
    torch.save(gt_k50.state_dict(), CKPT_DIR / "glie_gt_k50.pt")
    gt_k50.eval()

    comparison = {"train_summary": {"best_val_mae": hist["best_val_mae"][0], "time_sec": hist["train_time_sec"][0]}, "eval": {}}
    for ds_name, budgets in [("CA-GrQc", [20, 50]), ("ego-Facebook", [20, 50]), ("Wiki-Vote", [20]), ("CA-HepTh", [20])]:
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        comparison["eval"][ds_name] = {}
        for k in budgets:
            s_base, t_base = _timed(lambda: neural_adaptive_select(glie_gt_orig, G, k, top_m_verify=8, device=str(DEVICE))[0])
            s_ft, t_ft = _timed(lambda: neural_adaptive_select(gt_k50, G, k, top_m_verify=8, device=str(DEVICE))[0])
            m_base, sd_base = _verify_5seed(ic, s_base, eval_mc=400)
            m_ft, sd_ft = _verify_5seed(ic, s_ft, eval_mc=400)
            comparison["eval"][ds_name][f"k={k}"] = {
                "GLIE-GT (k<=20)": {"mean": m_base, "std": sd_base, "time": t_base},
                "GLIE-GT (k<=50 ft)": {"mean": m_ft, "std": sd_ft, "time": t_ft},
            }
            print(f"  [{ds_name:12s} k={k:2d}] Base: {m_base:.2f}±{sd_base:.2f} ({t_base:.2f}s) -> High-K FT: {m_ft:.2f}±{sd_ft:.2f} ({t_ft:.2f}s)")
    return comparison


def run_large_scale_snap(glie: GLIEEstimator, glie_gt: GLIEGraphTransformer, gnn_rank: GNNRanker) -> Dict[str, dict]:
    """Evaluate 36.7K-node Email-Enron and 75.9K-node soc-Epinions1 at k=20."""
    print("\n=== [Ext 2] Large-Scale SNAP Benchmark on", DEVICE, "===")
    out: Dict[str, dict] = {}
    k = 20
    for ds_name in ["Email-Enron", "soc-Epinions1"]:
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        print(f"  [{ds_name}] {G.number_of_nodes():,} nodes, {G.number_of_edges():,} directed edges", flush=True)

        runners = [
            ("Random", lambda: random_seeds(G, k, seed=42)[0]),
            ("Degree", lambda: degree_seeds(G, k)[0]),
            ("PageRank", lambda: pagerank_seeds(G, k)[0]),
            ("GNN-Rank", lambda: gnn_rank_select(gnn_rank, G, k, device=DEVICE)[0]),
            ("GLIE", lambda: neural_adaptive_select(glie, G, k, top_m_verify=8, block_size=1, device=str(DEVICE))[0]),
            ("GLIE-GT (b=1)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=1, device=str(DEVICE))[0]),
            ("GLIE-GT (b=4)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=4, device=str(DEVICE))[0]),
            ("IMM (12K RR)", lambda: imm_seeds(G, k, eps=0.35, seed=42, max_rr=12000)[0]),
        ]
        ds_res = {"num_nodes": G.number_of_nodes(), "num_edges": G.number_of_edges(), "k": k, "eval_mc_per_seed": 150, "methods": {}}
        for m, fn in runners:
            seeds, rt = _timed(fn)
            print(f"    -> [{ds_name:13s}] selected {m:14s} in {rt:.3f}s; running 5x150 MC...", flush=True)
            ci_m, ci_s = _verify_5seed(ic, seeds, eval_mc=150)
            ds_res["methods"][m] = {"spread_mean": ci_m, "spread_std": ci_s, "runtime_sec": rt}
            print(f"    [{ds_name:13s} | {m:14s}] spread={ci_m:8.2f} ± {ci_s:5.2f} | time={rt:.3f}s", flush=True)
        out[ds_name] = ds_res
    return out


def run_block_greedy_pareto(glie_gt: GLIEGraphTransformer) -> Dict[str, dict]:
    """Benchmark block_size b in {1, 2, 4} (M=8) latency vs. spread on CUDA T4."""
    print("\n=== [Ext 3] Block-Greedy Pareto (b in {1, 2, 4}) on", DEVICE, "===")
    out: Dict[str, dict] = {}
    k = 20
    for ds_name in ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]:
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        out[ds_name] = {}
        for b_val in [1, 2, 4]:
            (seeds, _, info), rt = _timed(
                lambda b=b_val: neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=b, device=str(DEVICE))
            )
            ci_m, ci_s = _verify_5seed(ic, seeds, eval_mc=400)
            out[ds_name][f"b={b_val}"] = {
                "spread_mean": ci_m,
                "spread_std": ci_s,
                "runtime_sec": rt,
                "neural_evals": int(info["neural_evaluations"]),
            }
            print(f"  [{ds_name:12s} | b={b_val}] {ci_m:7.2f} ± {ci_s:4.2f} | {rt:.3f}s | evals={int(info['neural_evaluations'])}")
    return out


def _eval_dynamic_snapshots_5seed(
    ds_name: str,
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    gnn_rank: GNNRanker,
    frequency_weighted: bool = False,
    k: int = 15,
    eval_mc: int = 400,
) -> Dict[str, dict]:
    """Run all fast dynamic baselines + neural models across T1..T5 with 5-seed CI."""
    snaps = load_dynamic_snapshots(ds_name, num_snapshots=5, cumulative=False, frequency_weighted=frequency_weighted)
    method_names = ["Static-Freeze", "Degree", "PageRank", "IMM", "GNN-Rank", "GLIE", "GLIE-GT"]
    spreads: Dict[str, List[float]] = {m: [] for m in method_names}
    stds: Dict[str, List[float]] = {m: [] for m in method_names}
    times: Dict[str, List[float]] = {m: [] for m in method_names}

    prev_imm_gids: List[int] = []
    prev_G_gt, prev_h_gt, prev_gids, prev_deg = None, None, set(), {}

    for snap_idx, (_, G) in enumerate(snaps):
        ic = FastICGraph(G)
        n = G.number_of_nodes()
        prev_seed_arr = np.zeros(n, dtype=np.float32)
        prev_deg_arr = np.zeros(n, dtype=np.float32)
        cur_deg = {}
        for u in range(n):
            gid = int(G.nodes[u].get("global_id", u))
            cur_deg[gid] = float(G.out_degree(u))
            if snap_idx > 0:
                if gid in prev_gids:
                    prev_seed_arr[u] = 1.0
                prev_deg_arr[u] = prev_deg.get(gid, 0.0)
        aligned_h = align_prev_node_states(prev_G_gt, prev_h_gt, G, device=DEVICE) if snap_idx > 0 else None

        (s_deg, _), t_deg = _timed(lambda: degree_seeds(G, k))
        (s_pr, _), t_pr = _timed(lambda: pagerank_seeds(G, k))
        (s_imm, _, _), t_imm = _timed(lambda: imm_seeds(G, k, eps=0.25, seed=42 + snap_idx))
        if snap_idx == 0:
            s_sf, t_sf = list(s_imm), 0.0
            prev_imm_gids = [int(G.nodes[u].get("global_id", u)) for u in s_imm]
        else:
            (s_sf, _), t_sf = _timed(lambda: static_freeze_seeds(prev_imm_gids, G, k))

        (s_rank, _), t_rank = _timed(lambda: gnn_rank_select(gnn_rank, G, k, device=DEVICE))
        (s_glie, _, _), t_glie = _timed(lambda: neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE)))
        (s_gt, _, _), t_gt = _timed(
            lambda: neural_adaptive_select(
                glie_gt,
                G,
                k,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_h,
                top_m_verify=8,
                device=str(DEVICE),
            )
        )

        gt_data = graph_to_tensor_data(
            G,
            prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
            prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
            prev_node_state=aligned_h,
            device=DEVICE,
        )
        mask = torch.zeros((1, n), dtype=torch.float32, device=DEVICE)
        mask[0, s_gt] = 1.0
        prev_h_gt = glie_gt.extract_node_states(gt_data, mask)
        prev_G_gt = G
        prev_gids = {int(G.nodes[u].get("global_id", u)) for u in s_gt}
        prev_deg = cur_deg

        for m, sl, rt in [
            ("Static-Freeze", s_sf, t_sf),
            ("Degree", s_deg, t_deg),
            ("PageRank", s_pr, t_pr),
            ("IMM", s_imm, t_imm),
            ("GNN-Rank", s_rank, t_rank),
            ("GLIE", s_glie, t_glie),
            ("GLIE-GT", s_gt, t_gt),
        ]:
            cm, cs = _verify_5seed(ic, sl, eval_mc=eval_mc, base_seed=300 + snap_idx * 10)
            spreads[m].append(cm)
            stds[m].append(cs)
            times[m].append(rt)
        print(f"    [{ds_name} T{snap_idx+1}] IMM={spreads['IMM'][-1]:.1f} | GLIE={spreads['GLIE'][-1]:.1f} | GLIE-GT={spreads['GLIE-GT'][-1]:.1f}", flush=True)

    return {
        m: {
            "mean_spread": round(float(np.mean(spreads[m])), 2),
            "mean_5seed_std": round(float(np.mean(stds[m])), 2),
            "mean_time_sec": round(float(np.mean(times[m])), 4),
        }
        for m in method_names
    }


def compute_dynamic_5seed_ci(
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    gnn_rank: GNNRanker,
) -> Dict[str, dict]:
    """Compute exact 5-seed CI (mean ± std across 5xMC) for Table IV dynamic benchmarks."""
    print("\n=== [Ext 4a] 5-Seed Confidence Intervals on Table IV Dynamic Snapshots ===", flush=True)
    summary_ci: Dict[str, dict] = {}
    for ds_name in ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]:
        mc_n = 150 if ds_name == "sx-mathoverflow" else 400
        res = _eval_dynamic_snapshots_5seed(ds_name, glie, glie_gt, gnn_rank, frequency_weighted=False, k=15, eval_mc=mc_n)
        summary_ci[ds_name] = res
        for m, r in res.items():
            print(f"  [Dyn-5Seed | {ds_name:22s}] {m:14s}: {r['mean_spread']:7.2f} ± {r['mean_5seed_std']:4.2f} ({r['mean_time_sec']:.3f}s)", flush=True)
    return summary_ci


def run_frequency_weighted_and_time_respecting(
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    gnn_rank: GNNRanker,
) -> Dict[str, dict]:
    """Run frequency-weighted snapshots AND true time-respecting chronological cascades."""
    print("\n=== [Ext 4b/4c] Frequency-Weighted Snapshots & Continuous Chronological Cascades ===", flush=True)
    out: Dict[str, dict] = {"frequency_weighted_dynamic": {}, "time_respecting_continuous": {}}

    for ds_name in ["CollegeMsg", "sx-mathoverflow"]:
        mc_n = 150 if ds_name == "sx-mathoverflow" else 400
        res = _eval_dynamic_snapshots_5seed(ds_name, glie, glie_gt, gnn_rank, frequency_weighted=True, k=15, eval_mc=mc_n)
        out["frequency_weighted_dynamic"][ds_name] = res
        for m, r in res.items():
            print(f"  [Freq-WC | {ds_name:16s}] {m:14s}: {r['mean_spread']:7.2f} ± {r['mean_5seed_std']:4.2f} ({r['mean_time_sec']:.3f}s)", flush=True)

    # 4c: Time-respecting chronological edge stream (3 seeds/window x 5 windows = 15 seeds vs 15 static at T1)
    for ds_name, p_ev in [("CollegeMsg", 0.08), ("email-Eu-core-temporal", 0.02)]:
        n_glob, events, bounds = load_temporal_edge_stream(ds_name, num_snapshots=5)
        snaps = load_dynamic_snapshots(ds_name, num_snapshots=5, cumulative=False, frequency_weighted=True)
        tric = TimeRespectingICGraph(n_glob, events, edge_prob=p_ev)

        k_step = 3
        k_static = k_step * len(snaps)
        schedules: Dict[str, List[tuple[int, List[int]]]] = {
            "Static-T1 (IMM)": [],
            "Degree (Dyn)": [],
            "IMM (Dyn)": [],
            "GLIE (Dyn)": [],
            "GLIE-GT (Dyn)": [],
        }
        chosen_global: Dict[str, set[int]] = {m: set() for m in schedules}

        # Static-T1 allocates full budget=15 at T1 start
        G0 = snaps[0][1]
        s0_imm, _, _ = imm_seeds(G0, k_static, eps=0.25, seed=42)
        schedules["Static-T1 (IMM)"].append((bounds[0][0], [int(G0.nodes[u]["global_id"]) for u in s0_imm]))

        prev_G_gt, prev_h_gt, prev_gids, prev_deg = None, None, set(), {}
        for snap_idx, ((_, G), (t_start, _)) in enumerate(zip(snaps, bounds)):
            n = G.number_of_nodes()
            g_to_glob = {u: int(G.nodes[u]["global_id"]) for u in range(n)}
            prev_seed_arr = np.zeros(n, dtype=np.float32)
            prev_deg_arr = np.zeros(n, dtype=np.float32)
            cur_deg = {}
            for u in range(n):
                gid = g_to_glob[u]
                cur_deg[gid] = float(G.out_degree(u))
                if snap_idx > 0:
                    if gid in prev_gids:
                        prev_seed_arr[u] = 1.0
                    prev_deg_arr[u] = prev_deg.get(gid, 0.0)
            aligned_h = align_prev_node_states(prev_G_gt, prev_h_gt, G, device=DEVICE) if snap_idx > 0 else None

            def _pick_novel(raw_ranked: List[int], key: str) -> List[int]:
                out_gids = []
                for u in raw_ranked:
                    gid = g_to_glob[int(u)]
                    if gid not in chosen_global[key]:
                        out_gids.append(gid)
                        chosen_global[key].add(gid)
                        if len(out_gids) == k_step:
                            break
                return out_gids

            s_d, _ = degree_seeds(G, k_static)
            s_i, _, _ = imm_seeds(G, k_static, eps=0.25, seed=42 + snap_idx)
            s_g, _, _ = neural_adaptive_select(glie, G, k_static, top_m_verify=8, device=str(DEVICE))
            s_gt, _, _ = neural_adaptive_select(
                glie_gt,
                G,
                k_static,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_h,
                top_m_verify=8,
                device=str(DEVICE),
            )

            schedules["Degree (Dyn)"].append((t_start, _pick_novel(s_d, "Degree (Dyn)")))
            schedules["IMM (Dyn)"].append((t_start, _pick_novel(s_i, "IMM (Dyn)")))
            schedules["GLIE (Dyn)"].append((t_start, _pick_novel(s_g, "GLIE (Dyn)")))
            gt_picked_gids = _pick_novel(s_gt, "GLIE-GT (Dyn)")
            schedules["GLIE-GT (Dyn)"].append((t_start, gt_picked_gids))

            gt_data = graph_to_tensor_data(
                G,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_h,
                device=DEVICE,
            )
            mask = torch.zeros((1, n), dtype=torch.float32, device=DEVICE)
            glob_to_loc = {gid: u for u, gid in g_to_glob.items()}
            for gid in gt_picked_gids:
                lu = glob_to_loc.get(gid)
                if lu is not None:
                    mask[0, lu] = 1.0
            prev_h_gt = glie_gt.extract_node_states(gt_data, mask)
            prev_G_gt = G
            prev_gids = set(gt_picked_gids)
            prev_deg = cur_deg

        out["time_respecting_continuous"][ds_name] = {}
        for m, sched in schedules.items():
            # 5 independent 120-trial chronological runs (600 trials total)
            vals = [tric.estimate_spread(sched, mc_sims=120, seed=500 + r)[0] for r in range(5)]
            cm = round(float(np.mean(vals)), 2)
            cs = round(float(np.std(vals)), 2)
            out["time_respecting_continuous"][ds_name][m] = {"mean": cm, "std": cs, "edge_prob": p_ev}
            print(f"  [TimeResp | {ds_name:22s}] {m:15s}: {cm:7.2f} ± {cs:4.2f}")

    return out


def run_multi_seed_stability() -> Dict[str, dict]:
    """Train GLIE-GT across 3 independent random seeds {42, 123, 999} to quantify initialization variance."""
    from src.train import build_synthetic_dataset

    print("\n=== [Ext 5] Multi-Seed Training Stability (seeds={42, 123, 999}) on", DEVICE, "===")
    graphs = generate_synthetic_training_graphs(num_graphs=88, min_nodes=60, max_nodes=240, seed=42)
    train_data = build_synthetic_dataset(graphs[:72], samples_per_graph=20, mc_sims=200, seed=101)
    val_data = build_synthetic_dataset(graphs[72:], samples_per_graph=20, mc_sims=200, seed=202)
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=12, num_steps=4, num_nodes=120, seed=303)
    temp_data = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=200, seed=404)

    train_gpu = [(graph_to_tensor_data(G_raw), m, y) for G_raw, (_, m, y) in zip(graphs[:72], train_data)]
    # Move existing dataset tensors once onto DEVICE
    train_gpu = [
        (graph_to_tensor_data(G_raw, device=DEVICE), m.to(DEVICE), y.to(DEVICE))
        for G_raw, (_, m, y) in zip(graphs[:72], train_data)
    ]
    val_gpu = [
        (graph_to_tensor_data(G_raw, device=DEVICE), m.to(DEVICE), y.to(DEVICE))
        for G_raw, (_, m, y) in zip(graphs[72:], val_data)
    ]
    temp_gpu = [
        [(G_t, graph_to_tensor_data(G_t, device=DEVICE), m_t.to(DEVICE), y_t.to(DEVICE), rm_t.to(DEVICE))
         for G_t, _, m_t, y_t, rm_t in seq]
        for seq in temp_data
    ]

    G_fb = load_static_graph("ego-Facebook")
    G_gr = load_static_graph("CA-GrQc")
    ic_fb, ic_gr = FastICGraph(G_fb), FastICGraph(G_gr)

    seeds_list = [42, 123, 999]
    val_maes, fb_spreads, gr_spreads = [], [], []
    per_seed = {}
    for tr_seed in seeds_list:
        torch.manual_seed(tr_seed)
        m = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
        hist = train_single_model(f"GLIE-GT-s{tr_seed}", m, train_gpu, val_gpu, temporal_seqs=temp_gpu, epochs=45, lr=2e-3, seed=tr_seed)
        m.eval()
        s_fb, _, _ = neural_adaptive_select(m, G_fb, 20, top_m_verify=8, device=str(DEVICE))
        s_gr, _, _ = neural_adaptive_select(m, G_gr, 20, top_m_verify=8, device=str(DEVICE))
        fb_m, _ = _verify_5seed(ic_fb, s_fb, eval_mc=400)
        gr_m, _ = _verify_5seed(ic_gr, s_gr, eval_mc=400)
        v_mae = hist["best_val_mae"][0]
        val_maes.append(v_mae)
        fb_spreads.append(fb_m)
        gr_spreads.append(gr_m)
        per_seed[str(tr_seed)] = {"val_mae": v_mae, "ego_Facebook_k20": fb_m, "CA_GrQc_k20": gr_m}
        print(f"  [Stability s={tr_seed}] val_mae={v_mae:.4f} | FB={fb_m:.2f} | GrQc={gr_m:.2f}", flush=True)

    return {
        "training_seeds": seeds_list,
        "per_seed": per_seed,
        "summary": {
            "val_mae_mean": round(float(np.mean(val_maes)), 4),
            "val_mae_std": round(float(np.std(val_maes)), 4),
            "ego_Facebook_mean": round(float(np.mean(fb_spreads)), 2),
            "ego_Facebook_std": round(float(np.std(fb_spreads)), 2),
            "CA_GrQc_mean": round(float(np.mean(gr_spreads)), 2),
            "CA_GrQc_std": round(float(np.std(gr_spreads)), 2),
        },
    }


def run_high_mc_statistical_tests() -> Dict[str, dict]:
    """10,000-MC (10 x 1,000) paired statistical comparison using saved static Table I seed sets."""
    from scipy.stats import wilcoxon

    print("\n=== [Ext 6] 10,000-MC Verification & Paired Significance Tests ===", flush=True)
    static_res = json.loads((RESULTS_DIR / "static_results.json").read_text(encoding="utf-8"))
    out: Dict[str, dict] = {}
    k = 20
    eval_list = ["Degree", "CELF", "IMM", "GNN-Rank", "GLIE-CELF", "GLIE", "GLIE-GT", "GLIE-GT-b4"]
    for ds_name in ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]:
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        methods = {
            m: static_res[ds_name]["methods"][m]["seeds"][:k]
            for m in eval_list
            if m in static_res[ds_name]["methods"]
        }
        # 10 common-seed blocks x 1,000 trials = 10,000 MC rollouts per method
        block_vals: Dict[str, List[float]] = {m: [] for m in methods}
        for r in range(10):
            for m, sl in methods.items():
                block_vals[m].append(ic.estimate_spread(sl, mc_sims=1000, seed=1000 + r))

        ds_out: Dict[str, dict] = {}
        gt_arr = np.array(block_vals["GLIE-GT"])
        for m, vals in block_vals.items():
            arr = np.array(vals)
            p_vs_gt = None
            if m != "GLIE-GT":
                try:
                    _, p_val = wilcoxon(gt_arr, arr)
                    p_vs_gt = round(float(p_val), 4)
                except ValueError:
                    p_vs_gt = 1.0
            ds_out[m] = {
                "mean_10k": round(float(np.mean(arr)), 2),
                "std_10block": round(float(np.std(arr)), 2),
                "p_wilcoxon_vs_gt_b1": p_vs_gt,
            }
            print(f"  [10K-MC | {ds_name:12s}] {m:16s}: {ds_out[m]['mean_10k']:7.2f} ± {ds_out[m]['std_10block']:4.2f} (p={p_vs_gt})", flush=True)
        out[ds_name] = ds_out
    return out


def run_time_respecting_only(glie: GLIEEstimator, glie_gt: GLIEGraphTransformer) -> Dict[str, dict]:
    """Re-run continuous TimeRespectingICGraph (with deduplicated H_t seed mask fix) preserving freq-WC T4 results."""
    print("\n=== [Ext 4c] Fixed Continuous Chronological TimeRespectingICGraph ===", flush=True)
    out: Dict[str, dict] = {}
    for ds_name, p_ev in [("CollegeMsg", 0.08), ("email-Eu-core-temporal", 0.02)]:
        n_glob, events, bounds = load_temporal_edge_stream(ds_name, num_snapshots=5)
        snaps = load_dynamic_snapshots(ds_name, num_snapshots=5, cumulative=False, frequency_weighted=True)
        tric = TimeRespectingICGraph(n_glob, events, edge_prob=p_ev)

        k_step = 3
        k_static = k_step * len(snaps)
        schedules: Dict[str, List[tuple[int, List[int]]]] = {
            "Static-T1 (IMM)": [],
            "Degree (Dyn)": [],
            "IMM (Dyn)": [],
            "GLIE (Dyn)": [],
            "GLIE-GT (Dyn)": [],
        }
        chosen_global: Dict[str, set[int]] = {m: set() for m in schedules}

        G0 = snaps[0][1]
        s0_imm, _, _ = imm_seeds(G0, k_static, eps=0.25, seed=42)
        schedules["Static-T1 (IMM)"].append((bounds[0][0], [int(G0.nodes[u]["global_id"]) for u in s0_imm]))

        prev_G_gt, prev_h_gt, prev_gids, prev_deg = None, None, set(), {}
        for snap_idx, ((_, G), (t_start, _)) in enumerate(zip(snaps, bounds)):
            n = G.number_of_nodes()
            g_to_glob = {u: int(G.nodes[u]["global_id"]) for u in range(n)}
            glob_to_loc = {gid: u for u, gid in g_to_glob.items()}
            prev_seed_arr = np.zeros(n, dtype=np.float32)
            prev_deg_arr = np.zeros(n, dtype=np.float32)
            cur_deg = {}
            for u in range(n):
                gid = g_to_glob[u]
                cur_deg[gid] = float(G.out_degree(u))
                if snap_idx > 0:
                    if gid in prev_gids:
                        prev_seed_arr[u] = 1.0
                    prev_deg_arr[u] = prev_deg.get(gid, 0.0)
            aligned_h = align_prev_node_states(prev_G_gt, prev_h_gt, G, device=DEVICE) if snap_idx > 0 else None

            def _pick_novel(raw_ranked: List[int], key: str) -> List[int]:
                out_gids = []
                for u in raw_ranked:
                    gid = g_to_glob[int(u)]
                    if gid not in chosen_global[key]:
                        out_gids.append(gid)
                        chosen_global[key].add(gid)
                        if len(out_gids) == k_step:
                            break
                return out_gids

            s_d, _ = degree_seeds(G, k_static)
            s_i, _, _ = imm_seeds(G, k_static, eps=0.25, seed=42 + snap_idx)
            s_g, _, _ = neural_adaptive_select(glie, G, k_static, top_m_verify=8, device=str(DEVICE))
            s_gt, _, _ = neural_adaptive_select(
                glie_gt,
                G,
                k_static,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_h,
                top_m_verify=8,
                device=str(DEVICE),
            )

            schedules["Degree (Dyn)"].append((t_start, _pick_novel(s_d, "Degree (Dyn)")))
            schedules["IMM (Dyn)"].append((t_start, _pick_novel(s_i, "IMM (Dyn)")))
            schedules["GLIE (Dyn)"].append((t_start, _pick_novel(s_g, "GLIE (Dyn)")))
            gt_picked_gids = _pick_novel(s_gt, "GLIE-GT (Dyn)")
            schedules["GLIE-GT (Dyn)"].append((t_start, gt_picked_gids))

            gt_data = graph_to_tensor_data(
                G,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_h,
                device=DEVICE,
            )
            mask = torch.zeros((1, n), dtype=torch.float32, device=DEVICE)
            for gid in gt_picked_gids:
                lu = glob_to_loc.get(gid)
                if lu is not None:
                    mask[0, lu] = 1.0
            prev_h_gt = glie_gt.extract_node_states(gt_data, mask)
            prev_G_gt = G
            prev_gids = set(gt_picked_gids)
            prev_deg = cur_deg

        out[ds_name] = {}
        for m, sched in schedules.items():
            vals = [tric.estimate_spread(sched, mc_sims=120, seed=500 + r)[0] for r in range(5)]
            cm = round(float(np.mean(vals)), 2)
            cs = round(float(np.std(vals)), 2)
            out[ds_name][m] = {"mean": cm, "std": cs, "edge_prob": p_ev}
            print(f"  [TimeResp | {ds_name:22s}] {m:15s}: {cm:7.2f} ± {cs:4.2f}", flush=True)
    return out


def main(parts: List[str] | None = None) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    glie, glie_gt, gnn_rank = load_trained_models()
    selected = set(parts or ["large", "block", "dyn_ci", "temporal"])
    out_path = RESULTS_DIR / "extensions_results.json"
    payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if DEVICE.type == "cuda":
        payload["device"] = str(DEVICE)
        payload["gpu"] = torch.cuda.get_device_name(0)

    t0 = time.perf_counter()
    if "k50" in selected:
        payload["high_budget_retraining"] = run_high_budget_retraining(glie, glie_gt)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "large" in selected:
        payload["large_scale_snap"] = run_large_scale_snap(glie, glie_gt, gnn_rank)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "block" in selected:
        payload["block_greedy_pareto"] = run_block_greedy_pareto(glie_gt)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "dyn_ci" in selected:
        payload["dynamic_5seed_ci"] = compute_dynamic_5seed_ci(glie, glie_gt, gnn_rank)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "temporal" in selected:
        payload["temporal_extensions"] = run_frequency_weighted_and_time_respecting(glie, glie_gt, gnn_rank)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "time_respecting" in selected:
        payload.setdefault("temporal_extensions", {})["time_respecting_continuous"] = run_time_respecting_only(glie, glie_gt)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "stability" in selected:
        payload["multi_seed_stability"] = run_multi_seed_stability()
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "high_mc" in selected:
        payload["high_mc_10k_stats"] = run_high_mc_statistical_tests()
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[extensions] Saved {sorted(selected)} to {out_path} in {payload['elapsed_sec']:.1f}s", flush=True)


def generate_extension_plot() -> None:
    """Plot Large-Scale SNAP runtime speedup and Block-Greedy b in {1,2,4} Pareto curve."""
    import matplotlib.pyplot as plt
    import shutil

    data = json.loads((RESULTS_DIR / "extensions_results.json").read_text(encoding="utf-8"))
    large = data["large_scale_snap"]
    pareto = data["block_greedy_pareto"]

    plt.rcParams.update({"font.size": 9.2, "figure.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))

    # Left: Large-scale SNAP runtime (log scale) on 36.7K Enron & 75.9K Epinions
    ds_names = ["Email-Enron", "soc-Epinions1"]
    methods = ["GNN-Rank", "GLIE", "GLIE-GT (b=4)", "GLIE-GT (b=1)", "IMM (12K RR)"]
    colors = ["#0ea5e9", "#f97316", "#16a34a", "#dc2626", "#475569"]
    x = np.arange(len(ds_names))
    w = 0.15
    for idx, (m, col) in enumerate(zip(methods, colors)):
        vals = [large[d]["methods"][m]["runtime_sec"] for d in ds_names]
        axes[0].bar(x + (idx - 2) * w, vals, w, label=m, color=col, alpha=0.92)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Email-Enron\n(36.7K N / 367.7K E)", "soc-Epinions1\n(75.9K N / 508.8K E)"])
    axes[0].set_ylabel("Selection Time (s, log scale)")
    axes[0].set_title("Large-Scale SNAP Scalability (k=20, Tesla T4)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.8, loc="upper right")

    # Right: Block-Greedy b in {1,2,4} spread retention (%) vs T4 runtime
    ds_pareto = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]
    p_cols = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]
    for d, col in zip(ds_pareto, p_cols):
        b1_sp = pareto[d]["b=1"]["spread_mean"]
        xs = [pareto[d][f"b={b}"]["runtime_sec"] for b in [1, 2, 4]]
        ys = [100.0 * pareto[d][f"b={b}"]["spread_mean"] / b1_sp for b in [1, 2, 4]]
        axes[1].plot(xs, ys, marker="o", lw=2.0, color=col, label=d)
        for b, xv, yv in zip([1, 2, 4], xs, ys):
            axes[1].annotate(f"b={b}", (xv, yv), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=col)
    axes[1].axhline(100.0, color="#64748b", linestyle="--", lw=1.0)
    axes[1].set_xlabel("Tesla T4 Runtime (s)")
    axes[1].set_ylabel("Spread (% of b=1 GLIE-GT)")
    axes[1].set_title("Block-Greedy Pareto Knob (b in {1, 2, 4})")
    axes[1].set_ylim(97.0, 101.2)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="lower right")

    fig.tight_layout()
    plots_dir = RESULTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots_dir / "extensions_scaling_pareto.png", bbox_inches="tight")
    fig.savefig(plots_dir / "extensions_scaling_pareto.pdf", bbox_inches="tight")
    plt.close(fig)
    fig_dir = Path(__file__).resolve().parent.parent / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(plots_dir / "extensions_scaling_pareto.pdf", fig_dir / "extensions_scaling_pareto.pdf")
    print(f"[extensions] Saved {plots_dir / 'extensions_scaling_pareto.pdf'} and copied to {fig_dir}")


if __name__ == "__main__":
    import sys
    args = set(sys.argv[1:])
    if "--plot" in args:
        generate_extension_plot()
    elif "--all" in args:
        main(["large", "block", "dyn_ci", "temporal", "stability", "high_mc"])
        generate_extension_plot()
    elif args:
        parts = []
        if "--k50" in args:
            parts.append("k50")
        if "--large" in args:
            parts.append("large")
        if "--block" in args:
            parts.append("block")
        if "--dyn-ci" in args:
            parts.append("dyn_ci")
        if "--temporal" in args:
            parts.append("temporal")
        if "--time-respecting" in args:
            parts.append("time_respecting")
        if "--stability" in args:
            parts.append("stability")
        if "--high-mc" in args:
            parts.append("high_mc")
        if parts:
            main(parts)
    else:
        main()
