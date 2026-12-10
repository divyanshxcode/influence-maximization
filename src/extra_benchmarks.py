"""
Additional conference benchmarks:
1. Seed-set diversity (adjacent-seed edge rate, mean pairwise shortest-path
   distance, and Jaccard alignment with IMM) from static_results.json.
2. High-budget regime (k = 50) on ego-Facebook and CA-GrQc.
3. Second diffusion model: Linear Threshold (LT) on CA-GrQc and CollegeMsg-T1.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from src.baselines import celf_seeds, degree_seeds, imm_seeds, pagerank_seeds, random_seeds
from src.data_loader import load_dynamic_snapshots, load_static_graph
from src.ic_simulator import FastICGraph, FastLTGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    GNNRanker,
    gnn_rank_select,
    graph_to_tensor_data,
    neural_adaptive_select,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _verify_5seed(sim, seeds: List[int], eval_mc: int = 400) -> tuple[float, float]:
    vals = [sim.estimate_spread(seeds, mc_sims=eval_mc, seed=100 + r) for r in range(5)]
    return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)


def compute_seed_diversity() -> Dict[str, dict]:
    """Compute rich-club adjacency rate, mean shortest path, and IMM overlap at k=20."""
    static_res = json.loads((RESULTS_DIR / "static_results.json").read_text(encoding="utf-8"))
    out: Dict[str, dict] = {}
    focus = ["Degree", "PageRank", "IMM", "GNN-Rank", "GLIE", "GLIE-GT"]

    for ds_name in ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]:
        G = load_static_graph(ds_name)
        undir = G.to_undirected()
        imm_set = set(static_res[ds_name]["methods"]["IMM"]["seeds"][:20])
        ds_div = {}

        for m in focus:
            seeds = static_res[ds_name]["methods"][m]["seeds"][:20]
            seed_set = set(seeds)
            # Adjacent seed-pair density (rich-club overlap)
            sub_edges = undir.subgraph(seeds).number_of_edges()
            max_pairs = len(seeds) * (len(seeds) - 1) / 2.0
            adj_pct = 100.0 * sub_edges / max(1.0, max_pairs)

            # Mean pairwise shortest-path distance across reachable seed pairs
            dists = []
            for i, s1 in enumerate(seeds):
                lengths = nx.single_source_shortest_path_length(undir, s1, cutoff=8)
                for s2 in seeds[i + 1 :]:
                    if s2 in lengths:
                        dists.append(lengths[s2])
            mean_dist = float(np.mean(dists)) if dists else 0.0

            jacc_imm = len(seed_set & imm_set) / max(1, len(seed_set | imm_set))
            ds_div[m] = {
                "adj_seed_pairs_pct": round(adj_pct, 2),
                "mean_seed_dist": round(mean_dist, 3),
                "jaccard_with_imm": round(jacc_imm, 3),
            }
            print(
                f"  [div | {ds_name:12s}] {m:9s}: adj={adj_pct:5.1f}% | "
                f"dist={mean_dist:.2f} | imm_jacc={jacc_imm:.3f}"
            )
        out[ds_name] = ds_div
    return out


def run_high_budget_k50(glie, glie_gt, gnn_rank) -> Dict[str, dict]:
    """Evaluate k=50 high-budget regime on ego-Facebook and CA-GrQc."""
    out: Dict[str, dict] = {}
    k = 50
    for ds_name in ["ego-Facebook", "CA-GrQc"]:
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        print(f"\n[k=50] Running high-budget benchmark on {ds_name} ...")

        s_rand, t_rand = random_seeds(G, k, seed=42)
        s_deg, t_deg = degree_seeds(G, k)
        s_pr, t_pr = pagerank_seeds(G, k)
        s_imm, t_imm, _ = imm_seeds(G, k, eps=0.25, seed=42)
        s_rank, t_rank = gnn_rank_select(gnn_rank, G, k, device=DEVICE)
        s_glie, t_glie, _ = neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE))
        s_gt, t_gt, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, device=str(DEVICE))

        ds_res = {}
        for m, seeds, rt in [
            ("Random", s_rand, t_rand),
            ("Degree", s_deg, t_deg),
            ("PageRank", s_pr, t_pr),
            ("IMM", s_imm, t_imm),
            ("GNN-Rank", s_rank, t_rank),
            ("GLIE", s_glie, t_glie),
            ("GLIE-GT", s_gt, t_gt),
        ]:
            ci_m, ci_s = _verify_5seed(ic, seeds, eval_mc=400)
            ds_res[m] = {"spread_mean": ci_m, "spread_std": ci_s, "runtime_sec": round(rt, 3)}
            print(f"  [k=50 | {ds_name}] {m:9s}: {ci_m:7.2f} ± {ci_s:4.2f} ({rt:.2f}s)")
        out[ds_name] = ds_res
    return out


def run_linear_threshold_benchmark(glie, glie_gt, gnn_rank) -> Dict[str, dict]:
    """Evaluate zero-shot generalization under Linear Threshold (LT) diffusion at k=20."""
    out: Dict[str, dict] = {}
    k = 20
    targets = [
        ("CA-GrQc (LT)", load_static_graph("CA-GrQc")),
        ("CollegeMsg-T1 (LT)", load_dynamic_snapshots("CollegeMsg", num_snapshots=5)[0][1]),
    ]
    for label, G in targets:
        lt = FastLTGraph(G)
        print(f"\n[LT] Running Linear Threshold benchmark on {label} ...")
        s_rand, t_rand = random_seeds(G, k, seed=42)
        s_deg, t_deg = degree_seeds(G, k)
        s_pr, t_pr = pagerank_seeds(G, k)
        s_celf, t_celf, _ = celf_seeds(G, k, mc_sims=120, seed=42, candidate_limit=120, simulator=lt)
        s_rank, t_rank = gnn_rank_select(gnn_rank, G, k, device=DEVICE)
        s_glie, t_glie, _ = neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE))
        s_gt, t_gt, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, device=str(DEVICE))

        ds_res = {}
        for m, seeds, rt in [
            ("Random", s_rand, t_rand),
            ("Degree", s_deg, t_deg),
            ("PageRank", s_pr, t_pr),
            ("CELF-LT", s_celf, t_celf),
            ("GNN-Rank", s_rank, t_rank),
            ("GLIE", s_glie, t_glie),
            ("GLIE-GT", s_gt, t_gt),
        ]:
            ci_m, ci_s = _verify_5seed(lt, seeds, eval_mc=400)
            ds_res[m] = {"spread_mean": ci_m, "spread_std": ci_s, "runtime_sec": round(rt, 3)}
            print(f"  [LT | {label}] {m:9s}: {ci_m:7.2f} ± {ci_s:4.2f} ({rt:.2f}s)")
        out[label] = ds_res
    return out


def _plot_extra(k50: dict, lt_res: dict) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Left: k=50 on ego-Facebook & CA-GrQc normalized to IMM=100%
    methods_50 = ["Degree", "PageRank", "GNN-Rank", "GLIE", "GLIE-GT", "IMM"]
    x = np.arange(len(methods_50))
    w = 0.35
    for idx, ds_name in enumerate(["ego-Facebook", "CA-GrQc"]):
        imm_val = k50[ds_name]["IMM"]["spread_mean"]
        ratios = [100.0 * k50[ds_name][m]["spread_mean"] / imm_val for m in methods_50]
        axes[0].bar(x + (idx - 0.5) * w, ratios, w, label=ds_name, alpha=0.9)
    axes[0].axhline(100.0, color="#0f172a", linestyle="--", lw=1.1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods_50, rotation=20, ha="right")
    axes[0].set_ylim(75, 105)
    axes[0].set_ylabel("Spread (% of IMM at k=50)")
    axes[0].set_title("High-Budget Regime (k = 50)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    # Right: Linear Threshold (LT) on CA-GrQc & CollegeMsg-T1 normalized to CELF-LT=100%
    methods_lt = ["Degree", "PageRank", "GNN-Rank", "GLIE", "GLIE-GT", "CELF-LT"]
    x2 = np.arange(len(methods_lt))
    for idx, label in enumerate(["CA-GrQc (LT)", "CollegeMsg-T1 (LT)"]):
        ref = lt_res[label]["CELF-LT"]["spread_mean"]
        ratios = [100.0 * lt_res[label][m]["spread_mean"] / ref for m in methods_lt]
        axes[1].bar(x2 + (idx - 0.5) * w, ratios, w, label=label, alpha=0.9)
    axes[1].axhline(100.0, color="#0f172a", linestyle="--", lw=1.1)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(methods_lt, rotation=20, ha="right")
    axes[1].set_ylim(75, 112)
    axes[1].set_ylabel("Spread (% of CELF-LT at k=20)")
    axes[1].set_title("Zero-Shot Linear Threshold (LT) Generalization")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "extra_benchmarks.png", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "extra_benchmarks.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    glie = GLIEEstimator(6, 64, 3).to(DEVICE)
    glie_gt = GLIEGraphTransformer(6, 64, 3, 4, 0.1).to(DEVICE)
    gnn_rank = GNNRanker(5, 64, 3).to(DEVICE)

    glie.load_state_dict(torch.load(CKPT_DIR / "glie.pt", map_location=DEVICE, weights_only=True))
    glie_gt.load_state_dict(torch.load(CKPT_DIR / "glie_gt.pt", map_location=DEVICE, weights_only=True))
    gnn_rank.load_state_dict(torch.load(CKPT_DIR / "gnn_rank.pt", map_location=DEVICE, weights_only=True))
    glie.eval()
    glie_gt.eval()
    gnn_rank.eval()

    div_res = compute_seed_diversity()
    k50_res = run_high_budget_k50(glie, glie_gt, gnn_rank)
    lt_res = run_linear_threshold_benchmark(glie, glie_gt, gnn_rank)

    out = {
        "seed_diversity": div_res,
        "high_budget_k50": k50_res,
        "linear_threshold": lt_res,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(RESULTS_DIR / "extra_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    _plot_extra(k50_res, lt_res)
    print(f"\n[extra] Completed extra benchmarks in {time.perf_counter() - t0:.1f}s")


def run_m_sensitivity_and_case_study() -> None:
    """Run verification-width M in {1, 4, 8} Pareto check and render cascade case-study figure."""
    gt = GLIEGraphTransformer(6, 64, 3, 4, 0.1).to(DEVICE)
    gt.load_state_dict(torch.load(CKPT_DIR / "glie_gt.pt", map_location=DEVICE, weights_only=True))
    gt.eval()

    m_sens: Dict[str, dict] = {}
    for ds_name in ["ego-Facebook", "Wiki-Vote", "CA-HepTh"]:
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        m_sens[ds_name] = {}
        for m_val in [1, 4, 8]:
            seeds, rt, _ = neural_adaptive_select(gt, G, 20, top_m_verify=m_val, device=str(DEVICE))
            ci_m, ci_s = _verify_5seed(ic, seeds, eval_mc=400)
            m_sens[ds_name][f"M={m_val}"] = {
                "spread_mean": ci_m,
                "spread_std": ci_s,
                "runtime_sec": round(rt, 3),
            }
            print(f"  [M-sens | {ds_name:12s}] M={m_val}: {ci_m:7.2f} ± {ci_s:4.2f} ({rt:.2f}s)")

    # Qualitative case-study figure on CollegeMsg-T1 (seeds, 1-2 hop IC cascade, GLIE-GT attention)
    _, G_cm = load_dynamic_snapshots("CollegeMsg", num_snapshots=5)[0]
    seeds, _, _ = neural_adaptive_select(gt, G_cm, 10, top_m_verify=8, device=str(DEVICE))
    g_data = graph_to_tensor_data(G_cm, device=DEVICE)
    mask = torch.zeros((1, g_data.num_nodes), dtype=torch.float32, device=DEVICE)
    mask[0, seeds] = 1.0
    with torch.no_grad():
        _, attn = gt.forward_with_attention(g_data, mask)
    attn_np = attn.squeeze(0).detach().cpu().numpy()
    src_cpu = g_data.src.detach().cpu().numpy()
    dst_cpu = g_data.dst.detach().cpu().numpy()
    edge_attn = {(int(src_cpu[i]), int(dst_cpu[i])): float(attn_np[i]) for i in range(len(attn_np))}

    ic_cm = FastICGraph(G_cm)
    _, waves = ic_cm.simulate_once(seeds, np.random.default_rng(7))
    activated = set()
    for w in waves:
        activated.update(w)

    display_nodes = list(seeds)
    seen = set(seeds)
    for u in list(activated):
        if u not in seen and len(display_nodes) < 75:
            seen.add(u)
            display_nodes.append(u)
    for s in seeds:
        for nb in list(G_cm.successors(s))[:8]:
            if nb not in seen and len(display_nodes) < 75:
                seen.add(nb)
                display_nodes.append(nb)

    sub = G_cm.subgraph(display_nodes).copy()
    pos = nx.spring_layout(sub, seed=42, k=0.45)
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=200)
    seed_set = set(seeds)
    act_non_seed = [n for n in sub.nodes() if n in activated and n not in seed_set]
    inactive_nodes = [n for n in sub.nodes() if n not in activated]
    edges = list(sub.edges())
    widths = [0.6 + 4.5 * edge_attn.get((u, v), 0.05) for u, v in edges]
    e_cols = [edge_attn.get((u, v), 0.05) for u, v in edges]
    nx.draw_networkx_edges(
        sub, pos, ax=ax, edgelist=edges, width=widths, edge_color=e_cols,
        edge_cmap=plt.cm.YlOrRd, alpha=0.72, arrows=True, arrowsize=8
    )
    nx.draw_networkx_nodes(sub, pos, nodelist=inactive_nodes, node_color="#cbd5e1", node_size=75, ax=ax, label="Inactive")
    nx.draw_networkx_nodes(sub, pos, nodelist=act_non_seed, node_color="#fb923c", node_size=135, ax=ax, label="Activated (IC)")
    nx.draw_networkx_nodes(sub, pos, nodelist=list(seed_set & set(sub.nodes())), node_color="#dc2626", node_size=240, edgecolors="#0f172a", linewidths=1.2, ax=ax, label="GLIE-GT Seeds")
    nx.draw_networkx_labels(sub, pos, labels={s: str(s) for s in seed_set if s in sub.nodes()}, font_size=7, font_color="white", font_weight="bold", ax=ax)
    ax.set_title(f"CollegeMsg-T1 Cascade Subgraph ({len(sub.nodes())}N shown | {len(activated)} activated | Edge Width = GLIE-GT Attention)", fontsize=9.8)
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / "cascade_case_study.png", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "cascade_case_study.pdf", bbox_inches="tight")
    plt.close(fig)

    extra_path = RESULTS_DIR / "extra_benchmarks.json"
    out = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.exists() else {}
    out["m_sensitivity"] = m_sens
    extra_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[extra] Saved M-sensitivity & cascade_case_study.pdf to {PLOTS_DIR}")


if __name__ == "__main__":
    import sys
    if "--sensitivity-and-case" in sys.argv:
        run_m_sensitivity_and_case_study()
    else:
        main()
