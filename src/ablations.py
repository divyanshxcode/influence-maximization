"""
Ablation studies, multi-seed evaluation, and edge-attention interpretability
analysis for GLIE-GT (conference-paper RQ3 & RQ4 experiments).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data_loader import (
    assign_constant_cascade_probs,
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
    load_dynamic_snapshots,
    load_static_graph,
)
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    align_prev_node_states,
    graph_to_tensor_data,
    neural_adaptive_select,
    neural_celf_select,
)
from src.train import (
    build_synthetic_dataset,
    build_temporal_sequence_dataset,
    train_single_model,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_ablation_suite(eval_mc: int = 400) -> Dict[str, dict]:
    """Train & evaluate architectural ablations plus memoryless vs temporal dynamic check."""
    t0 = time.perf_counter()

    # Load primary trained models
    glie = GLIEEstimator(6, 64, 3).to(DEVICE)
    gt_full = GLIEGraphTransformer(6, 64, 3, 4, 0.1).to(DEVICE)
    glie.load_state_dict(torch.load(CKPT_DIR / "glie.pt", map_location=DEVICE, weights_only=True))
    gt_full.load_state_dict(torch.load(CKPT_DIR / "glie_gt.pt", map_location=DEVICE, weights_only=True))
    glie.eval()
    gt_full.eval()

    # Build the exact synthetic training split to train No-Gate & No-Edge-Feat ablations fairly
    print("[ablation] Preparing synthetic training split for architectural ablations...")
    graphs = generate_synthetic_training_graphs(num_graphs=88, min_nodes=60, max_nodes=240, seed=42)
    train_data = build_synthetic_dataset(graphs[:72], samples_per_graph=20, mc_sims=200, seed=101, device=DEVICE)
    val_data = build_synthetic_dataset(graphs[72:], samples_per_graph=20, mc_sims=200, seed=202, device=DEVICE)
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=12, num_steps=4, num_nodes=120, seed=303)
    temp_train_data = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=200, seed=404, device=DEVICE)

    gt_no_gate = GLIEGraphTransformer(6, 64, 3, 4, 0.1, use_gate=False, use_edge_feats=True).to(DEVICE)
    gt_no_edge = GLIEGraphTransformer(6, 64, 3, 4, 0.1, use_gate=True, use_edge_feats=False).to(DEVICE)

    print("[ablation] Training GLIE-GT (No Diffusion Gate; keeping 4-hop readout surrogate)...")
    hist_no_gate = train_single_model(
        "No-DiffGate", gt_no_gate, train_data, val_data, temporal_seqs=temp_train_data, epochs=35, lr=2e-3, seed=42
    )
    print("[ablation] Training GLIE-GT (No Edge Features)...")
    hist_no_edge = train_single_model(
        "No-EdgeFeat", gt_no_edge, train_data, val_data, temporal_seqs=temp_train_data, epochs=35, lr=2e-3, seed=42
    )

    # 1. Static ablation on ego-Facebook & Wiki-Vote (k=20)
    static_ablation: Dict[str, dict] = {}
    for ds_name in ["ego-Facebook", "Wiki-Vote"]:
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        variants = {}

        s_g, t_g, _ = neural_adaptive_select(glie, G, 20, top_m_verify=8, device=str(DEVICE))
        s_celf, t_celf, _ = neural_celf_select(gt_full, G, 20, candidate_limit=120, batch_size=8, device=DEVICE)
        s_ng, t_ng, _ = neural_adaptive_select(gt_no_gate, G, 20, top_m_verify=8, device=str(DEVICE))
        s_ne, t_ne, _ = neural_adaptive_select(gt_no_edge, G, 20, top_m_verify=8, device=str(DEVICE))
        s_full, t_full, _ = neural_adaptive_select(gt_full, G, 20, top_m_verify=8, device=str(DEVICE))

        for label, seeds, rt in [
            ("GLIE (Base)", s_g, t_g),
            ("GLIE-GT (CELF Select)", s_celf, t_celf),
            ("GLIE-GT (No DiffGate)", s_ng, t_ng),
            ("GLIE-GT (No Edge Feat)", s_ne, t_ne),
            ("GLIE-GT (Full Adaptive)", s_full, t_full),
        ]:
            # Multi-seed MC verification (5 seeds) for confidence intervals
            seed_means = [ic.estimate_spread(seeds, mc_sims=eval_mc, seed=100 + r) for r in range(5)]
            variants[label] = {
                "spread_mean": round(float(np.mean(seed_means)), 2),
                "spread_ci_std": round(float(np.std(seed_means)), 2),
                "runtime_sec": round(rt, 4),
            }
            print(f"  [static-abl | {ds_name}] {label:25s}: {variants[label]['spread_mean']} ± {variants[label]['spread_ci_std']} ({rt:.2f}s)")
        static_ablation[ds_name] = variants

    # 2. Dynamic temporal memory ablation on CollegeMsg & email-Eu-core-temporal (k=15)
    dynamic_ablation: Dict[str, dict] = {}
    for ds_name in ["CollegeMsg", "email-Eu-core-temporal"]:
        snaps = load_dynamic_snapshots(ds_name, num_snapshots=5, cumulative=False)
        mem_spreads, nomem_spreads = [], []
        prev_G, prev_h, prev_gids, prev_deg = None, None, set(), {}

        for idx, (_, G) in enumerate(snaps):
            ic = FastICGraph(G)
            n = G.number_of_nodes()

            # Memoryless (5-seed MC)
            s_nomem, _, _ = neural_adaptive_select(gt_full, G, 15, top_m_verify=8, device=str(DEVICE))
            nomem_vals = [ic.estimate_spread(s_nomem, mc_sims=eval_mc, seed=300 + idx * 10 + r) for r in range(5)]
            nomem_spreads.append(round(float(np.mean(nomem_vals)), 2))

            # Temporal carry-over
            prev_seed_arr = np.zeros(n, dtype=np.float32)
            prev_deg_arr = np.zeros(n, dtype=np.float32)
            cur_deg = {}
            for u in range(n):
                gid = int(G.nodes[u].get("global_id", u))
                cur_deg[gid] = float(G.out_degree(u))
                if idx > 0:
                    if gid in prev_gids:
                        prev_seed_arr[u] = 1.0
                    prev_deg_arr[u] = prev_deg.get(gid, 0.0)

            aligned_h = align_prev_node_states(prev_G, prev_h, G, device=DEVICE) if idx > 0 else None
            s_mem, _, _ = neural_adaptive_select(
                gt_full,
                G,
                15,
                prev_seed_mask=prev_seed_arr if idx > 0 else None,
                prev_out_deg=prev_deg_arr if idx > 0 else None,
                prev_node_state=aligned_h,
                top_m_verify=8,
                device=str(DEVICE),
            )
            mem_vals = [ic.estimate_spread(s_mem, mc_sims=eval_mc, seed=300 + idx * 10 + r) for r in range(5)]
            mem_spreads.append(round(float(np.mean(mem_vals)), 2))

            gt_data = graph_to_tensor_data(
                G,
                prev_seed_mask=prev_seed_arr if idx > 0 else None,
                prev_out_deg=prev_deg_arr if idx > 0 else None,
                prev_node_state=aligned_h,
                device=DEVICE,
            )
            mask = torch.zeros((1, n), dtype=torch.float32, device=DEVICE)
            mask[0, s_mem] = 1.0
            prev_h = gt_full.extract_node_states(gt_data, mask)
            prev_G = G
            prev_gids = {int(G.nodes[u].get("global_id", u)) for u in s_mem}
            prev_deg = cur_deg

        dynamic_ablation[ds_name] = {
            "memoryless_per_snap": nomem_spreads,
            "temporal_per_snap": mem_spreads,
            "memoryless_mean": round(float(np.mean(nomem_spreads)), 2),
            "temporal_mean": round(float(np.mean(mem_spreads)), 2),
        }
        print(f"  [dyn-abl | {ds_name}] Memoryless={dynamic_ablation[ds_name]['memoryless_mean']} vs Temporal={dynamic_ablation[ds_name]['temporal_mean']}")

    # 3. Edge Attention Interpretability: Inter-community Bridges vs Intra-cluster Triangle Edges
    #    Tested under WC, Constant-IC (p=0.10), strict non-leaf bridges, and Untrained Null control
    torch.manual_seed(999)
    gt_untrained = GLIEGraphTransformer(6, 64, 3, 4, 0.1).to(DEVICE).eval()

    attn_stats: Dict[str, dict] = {}
    configs = [
        ("WC", ["ego-Facebook", "Wiki-Vote", "CA-HepTh"], gt_full, ""),
        ("Const-0.10", ["ego-Facebook", "CA-HepTh"], gt_full, ""),
        ("Const-0.10-Untrained", ["ego-Facebook", "CA-HepTh"], gt_untrained, " [Untrained Null]"),
    ]
    for regime, ds_list, model_eval, tag in configs:
        for ds_name in ds_list:
            G = load_static_graph(ds_name)
            if "Const-0.10" in regime:
                G = assign_constant_cascade_probs(G, p=0.10)
            undir = G.to_undirected()
            adj_sets = {u: set(undir.neighbors(u)) for u in undir.nodes()}
            undir_deg = {u: len(adj_sets[u]) for u in undir.nodes()}
            in_deg = np.array([max(1, G.in_degree(v)) for v in range(G.number_of_nodes())], dtype=np.float32)

            seeds, _, _ = neural_adaptive_select(model_eval, G, 15, top_m_verify=8, device=str(DEVICE))
            data = graph_to_tensor_data(G, device=DEVICE)
            mask = torch.zeros((1, G.number_of_nodes()), dtype=torch.float32, device=DEVICE)
            mask[0, seeds] = 1.0
            with torch.no_grad():
                _, attn = model_eval.forward_with_attention(data, mask)
            attn_np = attn.squeeze(0).detach().cpu().numpy()
            src_np = data.src.detach().cpu().numpy()
            dst_np = data.dst.detach().cpu().numpy()
            prob_np = data.edge_prob.detach().cpu().numpy()

            rel_attn = attn_np * (in_deg[dst_np] + 1.0)
            bridge_attn, strict_bridge_attn, tri_attn = [], [], []
            bridge_prob, tri_prob = [], []
            for i in range(len(src_np)):
                u, v = int(src_np[i]), int(dst_np[i])
                common = len(adj_sets[u] & adj_sets[v])
                if common == 0:
                    bridge_attn.append(float(rel_attn[i]))
                    bridge_prob.append(float(prob_np[i]))
                    if undir_deg[u] >= 2 and undir_deg[v] >= 2:
                        strict_bridge_attn.append(float(rel_attn[i]))
                else:
                    tri_attn.append(float(rel_attn[i]))
                    tri_prob.append(float(prob_np[i]))

            key = f"{ds_name} ({regime}){tag}"
            attn_stats[key] = {
                "num_bridge_edges": len(bridge_attn),
                "num_strict_bridges": len(strict_bridge_attn),
                "num_triangle_edges": len(tri_attn),
                "bridge_rel_attn_mean": round(float(np.mean(bridge_attn)) if bridge_attn else 0.0, 4),
                "bridge_rel_attn_median": round(float(np.median(bridge_attn)) if bridge_attn else 0.0, 4),
                "bridge_rel_attn_iqr": [
                    round(float(np.percentile(bridge_attn, 25)) if bridge_attn else 0.0, 4),
                    round(float(np.percentile(bridge_attn, 75)) if bridge_attn else 0.0, 4),
                ],
                "strict_bridge_rel_attn_mean": round(float(np.mean(strict_bridge_attn)) if strict_bridge_attn else 0.0, 4),
                "strict_bridge_rel_attn_median": round(float(np.median(strict_bridge_attn)) if strict_bridge_attn else 0.0, 4),
                "triangle_rel_attn_mean": round(float(np.mean(tri_attn)) if tri_attn else 0.0, 4),
                "triangle_rel_attn_median": round(float(np.median(tri_attn)) if tri_attn else 0.0, 4),
                "bridge_prob_mean": round(float(np.mean(bridge_prob)) if bridge_prob else 0.0, 4),
                "triangle_prob_mean": round(float(np.mean(tri_prob)) if tri_prob else 0.0, 4),
            }
            print(
                f"  [attn | {key}] Bridge={attn_stats[key]['bridge_rel_attn_mean']:.3f} "
                f"(med={attn_stats[key]['bridge_rel_attn_median']:.3f}, strict={attn_stats[key]['strict_bridge_rel_attn_mean']:.3f}) "
                f"vs Triangle={attn_stats[key]['triangle_rel_attn_mean']:.3f} (med={attn_stats[key]['triangle_rel_attn_median']:.3f})"
            )

    out = {
        "val_mae": {
            "No-DiffGate": hist_no_gate["best_val_mae"][0],
            "No-EdgeFeat": hist_no_edge["best_val_mae"][0],
        },
        "static_ablation": static_ablation,
        "dynamic_ablation": dynamic_ablation,
        "attention_interpretability": attn_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    _plot_ablations(out)
    return out


def _plot_ablations(out: dict) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 180})

    # Plot 1: Static Ablation Bar Chart
    static_abl = out["static_ablation"]
    labels = list(next(iter(static_abl.values())).keys())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, ds_name in zip(axes, ["ego-Facebook", "Wiki-Vote"]):
        vals = [static_abl[ds_name][lbl]["spread_mean"] for lbl in labels]
        errs = [static_abl[ds_name][lbl]["spread_ci_std"] for lbl in labels]
        colors = ["#ff7f0e", "#9467bd", "#64748b", "#3b82f6", "#d62728"]
        bars = ax.bar(range(len(labels)), vals, yerr=errs, capsize=3, color=colors, alpha=0.9)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([l.replace("GLIE-GT ", "") for l in labels], rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel("Expected IC Spread (k=20)")
        ax.set_title(f"Ablation Study on {ds_name}")
        ax.set_ylim(min(vals) * 0.94, max(vals) * 1.03)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004 * max(vals), f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ablation_comparison.png", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "ablation_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Attention Interpretability (Bridge vs Triangle Edges, log scale for Const-0.10 clarity)
    attn = out["attention_interpretability"]
    ds_names = list(attn.keys())
    x = np.arange(len(ds_names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    b_vals = [attn[d]["bridge_rel_attn_mean"] for d in ds_names]
    t_vals = [attn[d]["triangle_rel_attn_mean"] for d in ds_names]
    ax.bar(x - w / 2, b_vals, w, label="Bridge Edges (0 Common Neighbors)", color="#dc2626", alpha=0.9)
    ax.bar(x + w / 2, t_vals, w, label="Redundant Cluster Edges (>=1 Common Neighbor)", color="#64748b", alpha=0.85)
    ax.axhline(1.0, color="#0f172a", linestyle="--", lw=1.2, label="Uniform Baseline (1.0)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_names, rotation=16, ha="right", fontsize=8.8)
    ax.set_ylabel("Degree-Normalized Edge Attention (Log)")
    ax.set_title("GLIE-GT Edge Attention Selectivity (Weighted Cascade & Equal-Prob Const-0.10)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "attention_interpretability.png", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "attention_interpretability.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[ablation] Saved ablation & attention plots to {PLOTS_DIR}")


def update_attention_and_sensitivity() -> None:
    """Fast update of Constant-IC attention check + M=4 vs M=8 sensitivity into ablation_results.json."""
    out = json.loads((RESULTS_DIR / "ablation_results.json").read_text(encoding="utf-8"))
    gt_full = GLIEGraphTransformer(6, 64, 3, 4, 0.1).to(DEVICE)
    gt_full.load_state_dict(torch.load(CKPT_DIR / "glie_gt.pt", map_location=DEVICE, weights_only=True))
    gt_full.eval()

    attn_stats: Dict[str, dict] = {}
    for regime, ds_list in [("WC", ["ego-Facebook", "Wiki-Vote", "CA-HepTh"]), ("Const-0.10", ["ego-Facebook", "CA-HepTh"])]:
        for ds_name in ds_list:
            G = load_static_graph(ds_name)
            if regime == "Const-0.10":
                G = assign_constant_cascade_probs(G, p=0.10)
            undir = G.to_undirected()
            adj_sets = {u: set(undir.neighbors(u)) for u in undir.nodes()}
            in_deg = np.array([max(1, G.in_degree(v)) for v in range(G.number_of_nodes())], dtype=np.float32)

            seeds, _, _ = neural_adaptive_select(gt_full, G, 15, top_m_verify=8, device=str(DEVICE))
            data = graph_to_tensor_data(G, device=DEVICE)
            mask = torch.zeros((1, G.number_of_nodes()), dtype=torch.float32, device=DEVICE)
            mask[0, seeds] = 1.0
            with torch.no_grad():
                _, attn = gt_full.forward_with_attention(data, mask)
            attn_np = attn.squeeze(0).detach().cpu().numpy()
            src_np = data.src.detach().cpu().numpy()
            dst_np = data.dst.detach().cpu().numpy()
            prob_np = data.edge_prob.detach().cpu().numpy()
            rel_attn = attn_np * (in_deg[dst_np] + 1.0)

            b_attn, t_attn, b_prob, t_prob = [], [], [], []
            for i in range(len(src_np)):
                u, v = int(src_np[i]), int(dst_np[i])
                if len(adj_sets[u] & adj_sets[v]) == 0:
                    b_attn.append(float(rel_attn[i]))
                    b_prob.append(float(prob_np[i]))
                else:
                    t_attn.append(float(rel_attn[i]))
                    t_prob.append(float(prob_np[i]))
            key = f"{ds_name} ({regime})"
            attn_stats[key] = {
                "num_bridge_edges": len(b_attn),
                "num_triangle_edges": len(t_attn),
                "bridge_rel_attn_mean": round(float(np.mean(b_attn)), 4),
                "triangle_rel_attn_mean": round(float(np.mean(t_attn)), 4),
                "bridge_prob_mean": round(float(np.mean(b_prob)), 4),
                "triangle_prob_mean": round(float(np.mean(t_prob)), 4),
            }
            print(f"[attn-upd | {key}] Bridge={attn_stats[key]['bridge_rel_attn_mean']} vs Triangle={attn_stats[key]['triangle_rel_attn_mean']}")

    out["attention_interpretability"] = attn_stats
    with open(RESULTS_DIR / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    _plot_ablations(out)


if __name__ == "__main__":
    import sys
    if "--attention-only" in sys.argv:
        update_attention_and_sensitivity()
    else:
        run_ablation_suite()
