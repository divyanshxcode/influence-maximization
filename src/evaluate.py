"""
Full comparative evaluation pipeline:
1. Static SNAP graphs (ego-Facebook, Wiki-Vote) across budgets k = 5, 10, 15, 20
2. Dynamic temporal SNAP snapshots (CollegeMsg, email-Eu-core-temporal)
3. Generates JSON result files + publication-quality plots in results/plots/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from src.baselines import (
    celf_seeds,
    degree_seeds,
    imm_seeds,
    pagerank_seeds,
    random_seeds,
    static_freeze_seeds,
    ubi_seeds,
)
from src.data_loader import (
    assign_constant_cascade_probs,
    load_dynamic_snapshots,
    load_static_graph,
)
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    GNNRanker,
    align_prev_node_states,
    gnn_rank_select,
    graph_to_tensor_data,
    neural_adaptive_select,
    neural_celf_select,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

STATIC_METHODS = ["Random", "Degree", "PageRank", "CELF", "IMM", "GNN-Rank", "GLIE", "GLIE-GT"]
DYNAMIC_METHODS = ["Random", "Degree", "PageRank", "Static-Freeze", "UBI", "CELF", "IMM", "GNN-Rank", "GLIE", "GLIE-GT"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained_models() -> Tuple[GLIEEstimator, GLIEGraphTransformer, GNNRanker]:
    glie = GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3)
    glie_gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)
    gnn_rank = GNNRanker(in_dim=5, hidden_dim=64, num_layers=3)

    glie_path = CKPT_DIR / "glie.pt"
    gt_path = CKPT_DIR / "glie_gt.pt"
    rank_path = CKPT_DIR / "gnn_rank.pt"
    if not glie_path.exists() or not gt_path.exists():
        raise FileNotFoundError("Checkpoints missing. Run `python -m src.train` first.")

    glie.load_state_dict(torch.load(glie_path, map_location=DEVICE, weights_only=True))
    glie_gt.load_state_dict(torch.load(gt_path, map_location=DEVICE, weights_only=True))
    if rank_path.exists():
        gnn_rank.load_state_dict(torch.load(rank_path, map_location=DEVICE, weights_only=True))
    glie.to(DEVICE).eval()
    glie_gt.to(DEVICE).eval()
    gnn_rank.to(DEVICE).eval()
    # Warm up CUDA context so initialization overhead doesn't skew first timing
    if DEVICE.type == "cuda":
        from src.models import GraphTensorData
        dummy = GraphTensorData(
            num_nodes=4,
            src=torch.tensor([0, 1, 2], dtype=torch.long, device=DEVICE),
            dst=torch.tensor([1, 2, 3], dtype=torch.long, device=DEVICE),
            edge_prob=torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=DEVICE),
            static_feats=torch.zeros((4, 5), dtype=torch.float32, device=DEVICE),
            candidate_pool=[0, 1, 2, 3],
        )
        with torch.no_grad():
            _ = glie(dummy, torch.ones((1, 4), device=DEVICE))
            _ = glie_gt(dummy, torch.ones((1, 4), device=DEVICE))
        torch.cuda.synchronize()
    return glie, glie_gt, gnn_rank


def evaluate_static_datasets(
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    gnn_rank: GNNRanker,
    budgets: List[int] = [5, 10, 15, 20],
    eval_mc: int = 400,
    celf_mc: int = 200,
) -> Dict[str, dict]:
    """Benchmark all 7 static methods on SNAP graphs across budgets k."""
    static_results: Dict[str, dict] = {}
    dataset_names = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]

    for ds_name in dataset_names:
        print(f"\n[eval-static] Loading {ds_name} ...")
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        n_nodes, n_edges = G.number_of_nodes(), G.number_of_edges()
        print(f"[eval-static] {ds_name}: {n_nodes} nodes, {n_edges} directed edges")

        max_k = max(budgets)
        runs: Dict[str, Tuple[List[int], float]] = {}

        s_rand, t_rand = random_seeds(G, max_k, seed=42)
        runs["Random"] = (s_rand, t_rand)

        s_deg, t_deg = degree_seeds(G, max_k)
        runs["Degree"] = (s_deg, t_deg)

        s_pr, t_pr = pagerank_seeds(G, max_k)
        runs["PageRank"] = (s_pr, t_pr)

        print(f"[eval-static] Running CELF (CRN mc={celf_mc}, cand_limit=300) on {ds_name} ...")
        s_celf, t_celf, celf_stats = celf_seeds(G, max_k, mc_sims=celf_mc, seed=42, candidate_limit=300)
        runs["CELF"] = (s_celf, t_celf)
        print(f"  -> CELF took {t_celf:.2f}s ({celf_stats['mc_evaluations']} MC evals)")

        s_imm, t_imm, imm_stats = imm_seeds(G, max_k, eps=0.25, seed=42)
        runs["IMM"] = (s_imm, t_imm)
        print(f"  -> IMM took {t_imm:.2f}s ({imm_stats['rr_sets']} RR sets)")

        s_rank, t_rank = gnn_rank_select(gnn_rank, G, max_k, device=DEVICE)
        runs["GNN-Rank"] = (s_rank, t_rank)
        print(f"  -> GNN-Rank took {t_rank:.3f}s")

        s_glie, t_glie, _ = neural_adaptive_select(glie, G, max_k, top_m_verify=8, device=str(DEVICE))
        runs["GLIE"] = (s_glie, t_glie)
        print(f"  -> GLIE (Adaptive, m=8) took {t_glie:.3f}s")

        s_gt, t_gt, _ = neural_adaptive_select(glie_gt, G, max_k, top_m_verify=8, device=str(DEVICE))
        runs["GLIE-GT"] = (s_gt, t_gt)
        print(f"  -> GLIE-GT (Adaptive, m=8) took {t_gt:.3f}s")

        ds_table: Dict[str, dict] = {
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "budgets": budgets,
            "eval_mc": eval_mc,
            "celf_mc": celf_mc,
            "methods": {},
        }

        for m_name in STATIC_METHODS:
            full_seeds, full_time = runs[m_name]
            spreads_mean: List[float] = []
            spreads_std: List[float] = []
            for k in budgets:
                mean_sp, std_sp = ic.estimate_spread_with_std(full_seeds[:k], mc_sims=eval_mc, seed=99 + k)
                spreads_mean.append(round(mean_sp, 2))
                spreads_std.append(round(std_sp, 2))
            ds_table["methods"][m_name] = {
                "seeds": full_seeds,
                "runtime_sec": round(full_time, 4),
                "spread_mean": spreads_mean,
                "spread_std": spreads_std,
            }
            print(f"  [{m_name:10s}] time={full_time:7.3f}s | spreads({budgets})={spreads_mean}")

        static_results[ds_name] = ds_table

    return static_results


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union > 0 else 0.0


def evaluate_dynamic_datasets(
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    gnn_rank: GNNRanker,
    k: int = 15,
    num_snapshots: int = 5,
    eval_mc: int = 400,
    celf_mc: int = 200,
) -> Dict[str, dict]:
    """Evaluate all methods across chronological snapshots of dynamic SNAP datasets."""
    dynamic_results: Dict[str, dict] = {}
    dataset_names = ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]

    for ds_name in dataset_names:
        print(f"\n[eval-dynamic] Loading {ds_name} ({num_snapshots} snapshots) ...")
        snapshots = load_dynamic_snapshots(ds_name, num_snapshots=num_snapshots, cumulative=False)

        ds_out: Dict[str, dict] = {
            "budget_k": k,
            "num_snapshots": len(snapshots),
            "snapshots": [],
        }

        prev_global_seeds_gt: set[int] = set()
        prev_global_outdeg: Dict[int, float] = {}
        prev_G_gt: nx.DiGraph | None = None
        prev_h_gt: torch.Tensor | None = None
        initial_freeze_gids: List[int] = []
        prev_ubi_gids: List[int] = []
        prev_seeds_by_method: Dict[str, set[int]] = {m: set() for m in DYNAMIC_METHODS}

        for snap_idx, (label, G) in enumerate(snapshots):
            ic = FastICGraph(G)
            n = G.number_of_nodes()
            e = G.number_of_edges()
            print(f"[eval-dynamic] {ds_name} | {label}")

            prev_seed_arr = np.zeros(n, dtype=np.float32)
            prev_deg_arr = np.zeros(n, dtype=np.float32)
            cur_global_outdeg: Dict[int, float] = {}
            for local_u in range(n):
                gid = int(G.nodes[local_u].get("global_id", local_u))
                cur_global_outdeg[gid] = float(G.out_degree(local_u))
                if snap_idx > 0:
                    if gid in prev_global_seeds_gt:
                        prev_seed_arr[local_u] = 1.0
                    prev_deg_arr[local_u] = prev_global_outdeg.get(gid, 0.0)

            aligned_prev_h = (
                align_prev_node_states(prev_G_gt, prev_h_gt, G, device=DEVICE)
                if (snap_idx > 0 and prev_G_gt is not None and prev_h_gt is not None)
                else None
            )

            s_rand, t_rand = random_seeds(G, k, seed=42 + snap_idx)
            s_deg, t_deg = degree_seeds(G, k)
            s_pr, t_pr = pagerank_seeds(G, k)
            s_imm, t_imm, _ = imm_seeds(G, k, eps=0.25, seed=42 + snap_idx)

            if snap_idx == 0:
                s_freeze = list(s_imm)
                t_freeze = t_imm
                initial_freeze_gids = [int(G.nodes[u].get("global_id", u)) for u in s_freeze]
            else:
                s_freeze, t_freeze = static_freeze_seeds(initial_freeze_gids, G, k)

            s_ubi, t_ubi, _ = ubi_seeds(
                G,
                k,
                prev_global_seeds=prev_ubi_gids if snap_idx > 0 else None,
                mc_sims=80,
                candidate_limit=60,
                max_swaps=10,
                seed=42 + snap_idx,
            )
            prev_ubi_gids = [int(G.nodes[u].get("global_id", u)) for u in s_ubi]

            s_celf, t_celf, _ = celf_seeds(G, k, mc_sims=celf_mc, seed=42 + snap_idx, candidate_limit=300)
            s_rank, t_rank = gnn_rank_select(gnn_rank, G, k, device=DEVICE)
            s_glie, t_glie, _ = neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE))
            s_gt, t_gt, _ = neural_adaptive_select(
                glie_gt,
                G,
                k,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_prev_h,
                top_m_verify=8,
                device=str(DEVICE),
            )

            # Extract H_t for carry-over to snapshot t+1
            gt_data = graph_to_tensor_data(
                G,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_prev_h,
                device=DEVICE,
            )
            gt_mask = torch.zeros((1, n), dtype=torch.float32, device=DEVICE)
            gt_mask[0, s_gt] = 1.0
            prev_h_gt = glie_gt.extract_node_states(gt_data, gt_mask)
            prev_G_gt = G

            method_runs = {
                "Random": (s_rand, t_rand),
                "Degree": (s_deg, t_deg),
                "PageRank": (s_pr, t_pr),
                "Static-Freeze": (s_freeze, t_freeze),
                "UBI": (s_ubi, t_ubi),
                "CELF": (s_celf, t_celf),
                "IMM": (s_imm, t_imm),
                "GNN-Rank": (s_rank, t_rank),
                "GLIE": (s_glie, t_glie),
                "GLIE-GT": (s_gt, t_gt),
            }

            snap_entry: Dict[str, dict] = {
                "label": label,
                "num_nodes": n,
                "num_edges": e,
                "methods": {},
            }

            for m_name in DYNAMIC_METHODS:
                seeds_local, runtime = method_runs[m_name]
                mean_sp, std_sp = ic.estimate_spread_with_std(seeds_local, mc_sims=eval_mc, seed=300 + snap_idx)
                global_seeds = {int(G.nodes[u].get("global_id", u)) for u in seeds_local}
                jaccard = _jaccard(prev_seeds_by_method[m_name], global_seeds) if snap_idx > 0 else None
                prev_seeds_by_method[m_name] = global_seeds

                snap_entry["methods"][m_name] = {
                    "spread_mean": round(mean_sp, 2),
                    "spread_std": round(std_sp, 2),
                    "runtime_sec": round(runtime, 4),
                    "seed_retention_jaccard": round(jaccard, 3) if jaccard is not None else None,
                }
                print(f"  [{m_name:13s}] spread={mean_sp:6.2f} | time={runtime:6.3f}s")

            prev_global_seeds_gt = {int(G.nodes[u].get("global_id", u)) for u in s_gt}
            prev_global_outdeg = cur_global_outdeg
            ds_out["snapshots"].append(snap_entry)

        dynamic_results[ds_name] = ds_out

    return dynamic_results


def generate_plots(
    training_history: dict,
    static_results: dict,
    dynamic_results: dict,
) -> None:
    """Create crisp publication-style plots in results/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 180,
        }
    )

    colors = {
        "Random": "#8c8c8c",
        "Degree": "#1f77b4",
        "PageRank": "#9467bd",
        "Static-Freeze": "#7f7f7f",
        "UBI": "#17becf",
        "CELF": "#2ca02c",
        "IMM": "#8c564b",
        "GNN-Rank": "#e377c2",
        "GLIE": "#ff7f0e",
        "GLIE-GT": "#d62728",
    }
    markers = {
        "Random": "x",
        "Degree": "s",
        "PageRank": "^",
        "Static-Freeze": "v",
        "UBI": "P",
        "CELF": "D",
        "IMM": "<",
        "GNN-Rank": "h",
        "GLIE": "o",
        "GLIE-GT": "*",
    }

    def _save_fig(fig_obj, stem: str) -> None:
        fig_obj.savefig(PLOTS_DIR / f"{stem}.png", bbox_inches="tight")
        fig_obj.savefig(PLOTS_DIR / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig_obj)

    # 1. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    epochs = range(1, len(training_history["GLIE"]["train_loss"]) + 1)
    axes[0].plot(epochs, training_history["GLIE"]["train_loss"], label="GLIE Train", color="#ff7f0e", lw=2)
    axes[0].plot(epochs, training_history["GLIE"]["val_loss"], "--", label="GLIE Val", color="#ff7f0e", lw=1.8)
    axes[0].plot(epochs, training_history["GLIE-GT"]["train_loss"], label="GLIE-GT Train", color="#d62728", lw=2)
    axes[0].plot(epochs, training_history["GLIE-GT"]["val_loss"], "--", label="GLIE-GT Val", color="#d62728", lw=1.8)
    axes[0].set_title("Training & Validation SmoothL1 Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, training_history["GLIE"]["val_mae"], label="GLIE Val MAE", color="#ff7f0e", lw=2)
    axes[1].plot(epochs, training_history["GLIE-GT"]["val_mae"], label="GLIE-GT Val MAE", color="#d62728", lw=2)
    axes[1].set_title("Unseen Graph Validation MAE (Spread Error)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Absolute Error (Nodes)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    _save_fig(fig, "training_curves")

    # 2. Static Spread vs k
    ds_list = list(static_results.keys())
    fig, axes = plt.subplots(1, len(ds_list), figsize=(4.5 * len(ds_list), 4.2))
    if len(ds_list) == 1:
        axes = [axes]
    for ax, ds_name in zip(axes, ds_list):
        ds = static_results[ds_name]
        budgets = ds["budgets"]
        for m in STATIC_METHODS:
            vals = ds["methods"][m]["spread_mean"]
            lw = 2.4 if m in ("GLIE-GT", "IMM") else 1.6
            ms = 8 if m == "GLIE-GT" else 5.2
            ax.plot(budgets, vals, label=m, color=colors[m], marker=markers[m], linewidth=lw, markersize=ms)
        ax.set_title(f"{ds_name} ({ds['num_nodes']}N, {ds['num_edges']}E)")
        ax.set_xlabel("Seed Budget (k)")
        ax.set_ylabel("Expected IC Spread (Nodes)")
        ax.set_xticks(budgets)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    _save_fig(fig, "static_spread_comparison")

    # 3. Static Runtime Comparison (log scale)
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    x = np.arange(len(STATIC_METHODS))
    width = min(0.20, 0.8 / max(1, len(ds_list)))
    for idx, ds_name in enumerate(ds_list):
        times = [max(1e-4, static_results[ds_name]["methods"][m]["runtime_sec"]) for m in STATIC_METHODS]
        offset = (idx - (len(ds_list) - 1) / 2.0) * width
        ax.bar(x + offset, times, width, label=ds_name, alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(STATIC_METHODS)
    ax.set_ylabel("Execution Time (seconds, log scale)")
    ax.set_title("Runtime Comparison on Static SNAP Graphs (k = 20)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, "static_runtime_comparison")

    # 4. Dynamic Snapshots Spread
    dyn_list = list(dynamic_results.keys())
    fig, axes = plt.subplots(1, len(dyn_list), figsize=(5.0 * len(dyn_list), 4.3))
    if len(dyn_list) == 1:
        axes = [axes]
    for ax, ds_name in zip(axes, dyn_list):
        snaps = dynamic_results[ds_name]["snapshots"]
        x_lbls = [f"T{i+1}\n({s['num_nodes']}N)" for i, s in enumerate(snaps)]
        xs = np.arange(len(snaps))
        for m in DYNAMIC_METHODS:
            vals = [s["methods"][m]["spread_mean"] for s in snaps]
            lw = 2.4 if m in ("GLIE-GT", "IMM") else 1.5
            ms = 8 if m == "GLIE-GT" else 5.0
            ax.plot(xs, vals, label=m, color=colors[m], marker=markers[m], linewidth=lw, markersize=ms)
        ax.set_title(f"{ds_name} (k={dynamic_results[ds_name]['budget_k']})")
        ax.set_xlabel("Chronological Snapshot")
        ax.set_ylabel("Expected IC Spread")
        ax.set_xticks(xs)
        ax.set_xticklabels(x_lbls, fontsize=8.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, ncol=2)
    fig.tight_layout()
    _save_fig(fig, "dynamic_snapshots_spread")

    # 5. Dynamic Avg Runtime & Seed Retention
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ds_name in dyn_list:
        snaps = dynamic_results[ds_name]["snapshots"]
        avg_times = [np.mean([s["methods"][m]["runtime_sec"] for s in snaps]) for m in DYNAMIC_METHODS]
        axes[0].plot(DYNAMIC_METHODS, avg_times, marker="o", lw=2, label=ds_name)
    axes[0].set_yscale("log")
    axes[0].set_title("Mean Per-Snapshot Runtime (Log Scale)")
    axes[0].set_ylabel("Seconds")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    focus_methods = ["Degree", "PageRank", "UBI", "CELF", "IMM", "GNN-Rank", "GLIE", "GLIE-GT"]
    for ds_name in dyn_list:
        snaps = dynamic_results[ds_name]["snapshots"][1:]
        avg_j = [
            np.mean([s["methods"][m]["seed_retention_jaccard"] for s in snaps if s["methods"][m]["seed_retention_jaccard"] is not None])
            for m in focus_methods
        ]
        axes[1].plot(focus_methods, avg_j, marker="s", lw=2, label=ds_name)
    axes[1].set_title("Mean Consecutive Snapshot Seed Retention (Jaccard)")
    axes[1].set_ylabel("Jaccard Overlap")
    axes[1].set_ylim(0, 1.0)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    _save_fig(fig, "dynamic_runtime_and_turnover")

    print(f"[plots] Saved 5 PNG+PDF plot pairs to {PLOTS_DIR}")


def evaluate_constant_ic_datasets(
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    gnn_rank: GNNRanker,
    p: float = 0.10,
    k: int = 20,
    eval_mc: int = 400,
    celf_mc: int = 200,
) -> Dict[str, dict]:
    """Evaluate generalization under Constant-Probability Independent Cascade (p=0.10)."""
    out: Dict[str, dict] = {}
    targets = [
        ("CA-GrQc (Const p=0.10)", assign_constant_cascade_probs(load_static_graph("CA-GrQc"), p=p)),
        ("CollegeMsg-T1 (Const p=0.10)", assign_constant_cascade_probs(load_dynamic_snapshots("CollegeMsg", num_snapshots=5)[0][1], p=p)),
    ]
    for label, G in targets:
        print(f"\n[eval-const-ic] {label}: {G.number_of_nodes()}N / {G.number_of_edges()}E")
        ic = FastICGraph(G)
        s_rand, t_rand = random_seeds(G, k, seed=42)
        s_deg, t_deg = degree_seeds(G, k)
        s_pr, t_pr = pagerank_seeds(G, k)
        s_celf, t_celf, _ = celf_seeds(G, k, mc_sims=celf_mc, seed=42, candidate_limit=200)
        s_imm, t_imm, _ = imm_seeds(G, k, eps=0.25, seed=42)
        s_rank, t_rank = gnn_rank_select(gnn_rank, G, k, device=DEVICE)
        s_glie, t_glie, _ = neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE))
        s_gt, t_gt, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, device=str(DEVICE))

        runs = {
            "Random": (s_rand, t_rand),
            "Degree": (s_deg, t_deg),
            "PageRank": (s_pr, t_pr),
            "CELF": (s_celf, t_celf),
            "IMM": (s_imm, t_imm),
            "GNN-Rank": (s_rank, t_rank),
            "GLIE": (s_glie, t_glie),
            "GLIE-GT": (s_gt, t_gt),
        }
        ds_res = {"num_nodes": G.number_of_nodes(), "num_edges": G.number_of_edges(), "p": p, "k": k, "methods": {}}
        for m in STATIC_METHODS:
            seeds, rt = runs[m]
            mean_sp, std_sp = ic.estimate_spread_with_std(seeds, mc_sims=eval_mc, seed=99 + k)
            ds_res["methods"][m] = {
                "seeds": seeds,
                "spread_mean": round(mean_sp, 2),
                "spread_std": round(std_sp, 2),
                "runtime_sec": round(rt, 4),
            }
            print(f"  [{m:10s}] spread={mean_sp:7.2f} ± {std_sp:5.2f} | time={rt:6.3f}s")
        out[label] = ds_res
    return out


def _verify_5seed(ic: FastICGraph, seeds: List[int], eval_mc: int = 400) -> Tuple[float, float]:
    """Return (mean_across_5_seeds, std_across_5_seeds) of MC spread estimates."""
    vals = [ic.estimate_spread(seeds, mc_sims=eval_mc, seed=100 + r) for r in range(5)]
    return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)


def _fast_update_neural_and_constant(
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    gnn_rank: GNNRanker,
    eval_mc: int = 400,
) -> Tuple[dict, dict, dict]:
    """
    Re-evaluate GLIE & GLIE-GT uniformly with top_m_verify=8 across all static &
    dynamic graphs, attach 5-seed IC verification confidence intervals to all
    methods, and run the Constant-IC (p=0.10) suite.
    """
    static_res = json.loads((RESULTS_DIR / "static_results.json").read_text(encoding="utf-8"))
    for ds_name, ds in static_res.items():
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        budgets = ds["budgets"]
        max_k = max(budgets)

        s_celf, t_celf, _ = celf_seeds(G, max_k, mc_sims=150, seed=42, candidate_limit=250)
        s_gcelf, t_gcelf, _ = neural_celf_select(glie, G, max_k, candidate_limit=300, batch_size=8, device=DEVICE)
        s_g, t_g, _ = neural_adaptive_select(glie, G, max_k, top_m_verify=8, device=str(DEVICE))
        s_gt, t_gt, _ = neural_adaptive_select(glie_gt, G, max_k, top_m_verify=8, device=str(DEVICE))
        s_gt4, t_gt4, _ = neural_adaptive_select(glie_gt, G, max_k, top_m_verify=8, block_size=4, device=str(DEVICE))
        for m_name, full_seeds, full_time in [
            ("CELF", s_celf, t_celf),
            ("GLIE-CELF", s_gcelf, t_gcelf),
            ("GLIE", s_g, t_g),
            ("GLIE-GT", s_gt, t_gt),
            ("GLIE-GT-b4", s_gt4, t_gt4),
        ]:
            sp_m, sp_s = [], []
            for k in budgets:
                m_val, s_val = ic.estimate_spread_with_std(full_seeds[:k], mc_sims=eval_mc, seed=99 + k)
                sp_m.append(round(m_val, 2))
                sp_s.append(round(s_val, 2))
            ds["methods"][m_name] = {
                "seeds": full_seeds,
                "runtime_sec": round(full_time, 4),
                "spread_mean": sp_m,
                "spread_std": sp_s,
            }

        # Add 5-seed CI at max budget k=20 for every method
        for m_name in STATIC_METHODS + ["GLIE-CELF", "GLIE-GT-b4"]:
            m_info = ds["methods"][m_name]
            ci_m, ci_s = _verify_5seed(ic, m_info["seeds"][:max_k], eval_mc=eval_mc)
            m_info["spread_ci_mean_k20"] = ci_m
            m_info["spread_ci_std_k20"] = ci_s
            m_info["spread_mean"][-1] = ci_m
            print(f"[5seed-static | {ds_name}] {m_name:10s}: k=20 -> {ci_m:.2f} ± {ci_s:.2f} (t={m_info['runtime_sec']:.3f}s)")

        ds["methods"] = {m: ds["methods"][m] for m in STATIC_METHODS + ["GLIE-CELF", "GLIE-GT-b4"] if m in ds["methods"]}

    dynamic_res = json.loads((RESULTS_DIR / "dynamic_results.json").read_text(encoding="utf-8"))
    for ds_name, ds in dynamic_res.items():
        k = ds["budget_k"]
        snaps = load_dynamic_snapshots(ds_name, num_snapshots=ds["num_snapshots"], cumulative=False)
        prev_G_gt, prev_h_gt, prev_gids, prev_deg = None, None, set(), {}
        prev_glie_gids: set[int] = set()
        prev_gt_gids: set[int] = set()

        for snap_idx, ((_, G), snap_entry) in enumerate(zip(snaps, ds["snapshots"])):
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
            s_glie, t_glie, _ = neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE))
            s_gt, t_gt, _ = neural_adaptive_select(
                glie_gt,
                G,
                k,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                prev_node_state=aligned_h,
                top_m_verify=8,
                device=str(DEVICE),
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

            for m_name, sloc, rt, pgids in [
                ("GLIE", s_glie, t_glie, prev_glie_gids),
                ("GLIE-GT", s_gt, t_gt, prev_gt_gids),
            ]:
                msp, ssp = ic.estimate_spread_with_std(sloc, mc_sims=eval_mc, seed=300 + snap_idx)
                gids = {int(G.nodes[u].get("global_id", u)) for u in sloc}
                jacc = _jaccard(pgids, gids) if snap_idx > 0 else None
                if m_name == "GLIE":
                    prev_glie_gids = gids
                else:
                    prev_gt_gids = gids
                snap_entry["methods"][m_name] = {
                    "spread_mean": round(msp, 2),
                    "spread_std": round(ssp, 2),
                    "runtime_sec": round(rt, 4),
                    "seed_retention_jaccard": round(jacc, 3) if jacc is not None else None,
                }
            snap_entry["methods"] = {m: snap_entry["methods"][m] for m in DYNAMIC_METHODS if m in snap_entry["methods"]}
            print(f"[uniform-m8 | {ds_name} T{snap_idx+1}] GLIE={snap_entry['methods']['GLIE']['spread_mean']} ({snap_entry['methods']['GLIE']['runtime_sec']}s) | GLIE-GT={snap_entry['methods']['GLIE-GT']['spread_mean']} ({snap_entry['methods']['GLIE-GT']['runtime_sec']}s)")

    const_res = evaluate_constant_ic_datasets(glie, glie_gt, gnn_rank, p=0.10, k=20, eval_mc=eval_mc, celf_mc=100)
    # Attach 5-seed CI on Constant-IC results using the already-computed seed sets (no duplicate CELF run)
    targets = [
        ("CA-GrQc (Const p=0.10)", assign_constant_cascade_probs(load_static_graph("CA-GrQc"), p=p_val))
        if False else ("CA-GrQc (Const p=0.10)", assign_constant_cascade_probs(load_static_graph("CA-GrQc"), p=0.10)),
        ("CollegeMsg-T1 (Const p=0.10)", assign_constant_cascade_probs(load_dynamic_snapshots("CollegeMsg", num_snapshots=5)[0][1], p=0.10)),
    ]
    for label, G in targets:
        ic = FastICGraph(G)
        for m in STATIC_METHODS:
            m_info = const_res[label]["methods"][m]
            ci_m, ci_s = _verify_5seed(ic, m_info["seeds"], eval_mc=eval_mc)
            m_info["spread_ci_mean"] = ci_m
            m_info["spread_ci_std"] = ci_s
            m_info["spread_mean"] = ci_m
            print(f"[5seed-const | {label}] {m:10s}: {ci_m:.2f} ± {ci_s:.2f}")

    return static_res, dynamic_res, const_res


def main() -> None:
    import sys
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    glie, glie_gt, gnn_rank = load_trained_models()

    t0 = time.perf_counter()
    if "--update-neural-and-constant" in sys.argv:
        static_res, dynamic_res, const_res = _fast_update_neural_and_constant(glie, glie_gt, gnn_rank)
    else:
        static_res = evaluate_static_datasets(glie, glie_gt, gnn_rank)
        dynamic_res = evaluate_dynamic_datasets(glie, glie_gt, gnn_rank)
        const_res = evaluate_constant_ic_datasets(glie, glie_gt, gnn_rank)

    with open(RESULTS_DIR / "static_results.json", "w", encoding="utf-8") as f:
        json.dump(static_res, f, indent=2)
    with open(RESULTS_DIR / "dynamic_results.json", "w", encoding="utf-8") as f:
        json.dump(dynamic_res, f, indent=2)
    with open(RESULTS_DIR / "constant_ic_results.json", "w", encoding="utf-8") as f:
        json.dump(const_res, f, indent=2)

    with open(RESULTS_DIR / "training_history.json", "r", encoding="utf-8") as f:
        train_hist = json.load(f)

    generate_plots(train_hist, static_res, dynamic_res)
    print(f"\n[evaluate] Completed evaluation in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
