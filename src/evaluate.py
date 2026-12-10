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

from src.baselines import celf_seeds, degree_seeds, pagerank_seeds, random_seeds
from src.data_loader import load_dynamic_snapshots, load_static_graph
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    neural_celf_select,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

METHODS = ["Random", "Degree", "PageRank", "CELF", "GLIE", "GLIE-GT"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained_models() -> Tuple[GLIEEstimator, GLIEGraphTransformer]:
    glie = GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3)
    glie_gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)

    glie_path = CKPT_DIR / "glie.pt"
    gt_path = CKPT_DIR / "glie_gt.pt"
    if not glie_path.exists() or not gt_path.exists():
        raise FileNotFoundError("Checkpoints missing. Run `python -m src.train` first.")

    glie.load_state_dict(torch.load(glie_path, map_location=DEVICE, weights_only=True))
    glie_gt.load_state_dict(torch.load(gt_path, map_location=DEVICE, weights_only=True))
    glie.to(DEVICE).eval()
    glie_gt.to(DEVICE).eval()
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
    return glie, glie_gt


def evaluate_static_datasets(
    glie: GLIEEstimator,
    glie_gt: GLIEGraphTransformer,
    budgets: List[int] = [5, 10, 15, 20],
    eval_mc: int = 200,
    celf_mc: int = 50,
) -> Dict[str, dict]:
    """Benchmark all 6 methods on static SNAP graphs across budgets k."""
    static_results: Dict[str, dict] = {}
    dataset_names = ["ego-Facebook", "Wiki-Vote"]

    for ds_name in dataset_names:
        print(f"\n[eval-static] Loading {ds_name} ...")
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        n_nodes, n_edges = G.number_of_nodes(), G.number_of_edges()
        print(f"[eval-static] {ds_name}: {n_nodes} nodes, {n_edges} directed edges")

        max_k = max(budgets)
        # Run each seed selection method once up to max_k, then evaluate prefixes for incremental speed/fairness
        # (Except Random/Degree/PageRank/CELF/GLIE/GLIE-GT all produce ranked greedy order!)
        runs: Dict[str, Tuple[List[int], float]] = {}

        s_rand, t_rand = random_seeds(G, max_k, seed=42)
        runs["Random"] = (s_rand, t_rand)

        s_deg, t_deg = degree_seeds(G, max_k)
        runs["Degree"] = (s_deg, t_deg)

        s_pr, t_pr = pagerank_seeds(G, max_k)
        runs["PageRank"] = (s_pr, t_pr)

        print(f"[eval-static] Running CELF (mc={celf_mc}, cand_limit=100) on {ds_name} ...")
        s_celf, t_celf, celf_stats = celf_seeds(G, max_k, mc_sims=celf_mc, seed=42, candidate_limit=100)
        runs["CELF"] = (s_celf, t_celf)
        print(f"  -> CELF took {t_celf:.2f}s ({celf_stats['mc_evaluations']} MC evals)")

        s_glie, t_glie, _ = neural_celf_select(glie, G, max_k, candidate_limit=120, batch_size=8, device=DEVICE)
        runs["GLIE"] = (s_glie, t_glie)
        print(f"  -> GLIE took {t_glie:.3f}s")

        s_gt, t_gt, _ = neural_celf_select(glie_gt, G, max_k, candidate_limit=120, batch_size=8, device=DEVICE)
        runs["GLIE-GT"] = (s_gt, t_gt)
        print(f"  -> GLIE-GT took {t_gt:.3f}s")

        ds_table: Dict[str, dict] = {
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "budgets": budgets,
            "eval_mc": eval_mc,
            "celf_mc": celf_mc,
            "methods": {},
        }

        for m_name in METHODS:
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
            print(f"  [{m_name:8s}] time={full_time:7.3f}s | spreads({budgets})={spreads_mean}")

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
    k: int = 15,
    num_snapshots: int = 5,
    eval_mc: int = 200,
    celf_mc: int = 50,
) -> Dict[str, dict]:
    """Evaluate all methods across chronological snapshots of dynamic SNAP datasets."""
    dynamic_results: Dict[str, dict] = {}
    dataset_names = ["CollegeMsg", "email-Eu-core-temporal"]

    for ds_name in dataset_names:
        print(f"\n[eval-dynamic] Loading {ds_name} ({num_snapshots} snapshots) ...")
        snapshots = load_dynamic_snapshots(ds_name, num_snapshots=num_snapshots, cumulative=False)

        ds_out: Dict[str, dict] = {
            "budget_k": k,
            "num_snapshots": len(snapshots),
            "snapshots": [],
        }

        # Track previous global seed sets and out-degrees for temporal carry-over
        prev_global_seeds_gt: set[int] = set()
        prev_global_outdeg: Dict[int, float] = {}
        prev_seeds_by_method: Dict[str, set[int]] = {m: set() for m in METHODS}

        for snap_idx, (label, G) in enumerate(snapshots):
            ic = FastICGraph(G)
            n = G.number_of_nodes()
            e = G.number_of_edges()
            print(f"[eval-dynamic] {ds_name} | {label}")

            # Map previous snapshot global_id stats onto current snapshot node indices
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

            s_rand, t_rand = random_seeds(G, k, seed=42 + snap_idx)
            s_deg, t_deg = degree_seeds(G, k)
            s_pr, t_pr = pagerank_seeds(G, k)
            s_celf, t_celf, _ = celf_seeds(G, k, mc_sims=celf_mc, seed=42 + snap_idx, candidate_limit=100)
            s_glie, t_glie, _ = neural_celf_select(glie, G, k, candidate_limit=120, batch_size=8, device=DEVICE)
            s_gt, t_gt, _ = neural_celf_select(
                glie_gt,
                G,
                k,
                prev_seed_mask=prev_seed_arr if snap_idx > 0 else None,
                prev_out_deg=prev_deg_arr if snap_idx > 0 else None,
                candidate_limit=120,
                batch_size=8,
                device=DEVICE,
            )

            method_runs = {
                "Random": (s_rand, t_rand),
                "Degree": (s_deg, t_deg),
                "PageRank": (s_pr, t_pr),
                "CELF": (s_celf, t_celf),
                "GLIE": (s_glie, t_glie),
                "GLIE-GT": (s_gt, t_gt),
            }

            snap_entry: Dict[str, dict] = {
                "label": label,
                "num_nodes": n,
                "num_edges": e,
                "methods": {},
            }

            for m_name in METHODS:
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
                print(f"  [{m_name:8s}] spread={mean_sp:6.2f} | time={runtime:6.3f}s")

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
        "CELF": "#2ca02c",
        "GLIE": "#ff7f0e",
        "GLIE-GT": "#d62728",
    }
    markers = {
        "Random": "x",
        "Degree": "s",
        "PageRank": "^",
        "CELF": "D",
        "GLIE": "o",
        "GLIE-GT": "*",
    }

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
    fig.savefig(PLOTS_DIR / "training_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Static Spread vs k
    ds_list = list(static_results.keys())
    fig, axes = plt.subplots(1, len(ds_list), figsize=(11.0, 4.3))
    if len(ds_list) == 1:
        axes = [axes]
    for ax, ds_name in zip(axes, ds_list):
        ds = static_results[ds_name]
        budgets = ds["budgets"]
        for m in METHODS:
            vals = ds["methods"][m]["spread_mean"]
            lw = 2.4 if m in ("GLIE-GT", "CELF") else 1.7
            ms = 8 if m == "GLIE-GT" else 5.5
            ax.plot(budgets, vals, label=m, color=colors[m], marker=markers[m], linewidth=lw, markersize=ms)
        ax.set_title(f"{ds_name} ({ds['num_nodes']}N, {ds['num_edges']}E)")
        ax.set_xlabel("Seed Budget (k)")
        ax.set_ylabel("Expected IC Spread (Nodes)")
        ax.set_xticks(budgets)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "static_spread_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Static Runtime Comparison (log scale)
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    x = np.arange(len(METHODS))
    width = 0.35
    for idx, ds_name in enumerate(ds_list):
        times = [max(1e-4, static_results[ds_name]["methods"][m]["runtime_sec"]) for m in METHODS]
        bars = ax.bar(x + (idx - 0.5) * width, times, width, label=ds_name, alpha=0.9)
        for b, t_val in zip(bars, times):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                t_val * 1.12,
                f"{t_val:.2f}s" if t_val >= 0.05 else f"{t_val*1000:.0f}ms",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)
    ax.set_ylabel("Execution Time (seconds, log scale)")
    ax.set_title("Runtime Comparison on Static SNAP Graphs (k = 20)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "static_runtime_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Dynamic Snapshots Spread
    dyn_list = list(dynamic_results.keys())
    fig, axes = plt.subplots(1, len(dyn_list), figsize=(11.2, 4.3))
    if len(dyn_list) == 1:
        axes = [axes]
    for ax, ds_name in zip(axes, dyn_list):
        snaps = dynamic_results[ds_name]["snapshots"]
        x_lbls = [f"T{i+1}\n({s['num_nodes']}N)" for i, s in enumerate(snaps)]
        xs = np.arange(len(snaps))
        for m in METHODS:
            vals = [s["methods"][m]["spread_mean"] for s in snaps]
            lw = 2.4 if m in ("GLIE-GT", "CELF") else 1.7
            ms = 8 if m == "GLIE-GT" else 5.5
            ax.plot(xs, vals, label=m, color=colors[m], marker=markers[m], linewidth=lw, markersize=ms)
        ax.set_title(f"{ds_name} (Dynamic Snapshots, k={dynamic_results[ds_name]['budget_k']})")
        ax.set_xlabel("Chronological Snapshot")
        ax.set_ylabel("Expected IC Spread")
        ax.set_xticks(xs)
        ax.set_xticklabels(x_lbls, fontsize=8.5)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "dynamic_snapshots_spread.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Dynamic Avg Runtime & Seed Retention
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ds_name in dyn_list:
        snaps = dynamic_results[ds_name]["snapshots"]
        avg_times = [np.mean([s["methods"][m]["runtime_sec"] for s in snaps]) for m in METHODS]
        axes[0].plot(METHODS, avg_times, marker="o", lw=2, label=ds_name)
    axes[0].set_yscale("log")
    axes[0].set_title("Mean Per-Snapshot Runtime (Log Scale)")
    axes[0].set_ylabel("Seconds")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    focus_methods = ["Degree", "PageRank", "CELF", "GLIE", "GLIE-GT"]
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
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "dynamic_runtime_and_turnover.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[plots] Saved 5 plots to {PLOTS_DIR}")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    glie, glie_gt = load_trained_models()

    t0 = time.perf_counter()
    static_res = evaluate_static_datasets(glie, glie_gt)
    with open(RESULTS_DIR / "static_results.json", "w", encoding="utf-8") as f:
        json.dump(static_res, f, indent=2)

    dynamic_res = evaluate_dynamic_datasets(glie, glie_gt)
    with open(RESULTS_DIR / "dynamic_results.json", "w", encoding="utf-8") as f:
        json.dump(dynamic_res, f, indent=2)

    with open(RESULTS_DIR / "training_history.json", "r", encoding="utf-8") as f:
        train_hist = json.load(f)

    generate_plots(train_hist, static_res, dynamic_res)
    print(f"\n[evaluate] Completed full evaluation in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
