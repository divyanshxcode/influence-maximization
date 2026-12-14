"""
Streamlit Interactive Evaluation Dashboard for:
Dynamic Influence Maximization in Social Networks using GNNs (GLIE) and Graph Transformers (GLIE-GT)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.baselines import (
    celf_seeds,
    degree_seeds,
    imm_cpp_seeds,
    imm_seeds,
    pagerank_seeds,
    random_seeds,
)
from src.data_loader import assign_constant_cascade_probs, load_dynamic_snapshots, load_static_graph
from src.ic_simulator import FastICGraph, FastLTGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    GLIEOriginalBaseline,
    RR_DEFAULT_CONFIG,
    adaptive_structural_rr_v1_select,
    adaptive_structural_rr_v2_select,
    build_glie_gt_lite,
    glie_gt_hybrid_select,
    glie_gt_lite_adaptive_hybrid_select,
    glie_gt_rr_select,
    graph_to_tensor_data,
    neural_adaptive_select,
    neural_celf_select,
    structural_four_hop_rr_select,
)
from src.run_manifest import count_model_parameters, resolve_paper_run_dir, sha256_file

ROOT_DIR = Path(__file__).resolve().parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

st.set_page_config(
    page_title="Dynamic IM: GLIE vs GLIE-GT",
    page_icon="🕸️",
    layout="wide",
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_models():
    glie = GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3)
    glie_gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)
    glie_orig = GLIEOriginalBaseline(in_dim=2, hidden_dim=64, num_layers=3)
    glie_lite = build_glie_gt_lite()
    glie_rr = build_glie_gt_lite()
    glie_p = CKPT_DIR / "glie.pt"
    gt_p = CKPT_DIR / "glie_gt.pt"
    orig_p = CKPT_DIR / "glie_orig.pt"
    lite_p = CKPT_DIR / "glie_gt_lite_distilled.pt"
    if not lite_p.exists():
        lite_p = CKPT_DIR / "glie_gt_lite.pt"
    rr_p = CKPT_DIR / str(RR_DEFAULT_CONFIG["checkpoint"])
    meta: Dict[str, Dict] = {}
    if glie_p.exists() and gt_p.exists():
        glie.load_state_dict(torch.load(glie_p, map_location=DEVICE, weights_only=True))
        glie_gt.load_state_dict(torch.load(gt_p, map_location=DEVICE, weights_only=True))
        glie.to(DEVICE).eval()
        glie_gt.to(DEVICE).eval()
        meta["glie"] = {
            "file": glie_p.name,
            "params": count_model_parameters(glie)["total"],
            "sha256": (sha256_file(glie_p) or "")[:10],
        }
        meta["glie_gt"] = {
            "file": gt_p.name,
            "params": count_model_parameters(glie_gt)["total"],
            "sha256": (sha256_file(gt_p) or "")[:10],
        }
        orig_loaded = False
        if orig_p.exists():
            glie_orig.load_state_dict(torch.load(orig_p, map_location=DEVICE, weights_only=True))
            glie_orig.to(DEVICE).eval()
            orig_loaded = True
            meta["glie_orig"] = {
                "file": orig_p.name,
                "params": count_model_parameters(glie_orig)["total"],
                "sha256": (sha256_file(orig_p) or "")[:10],
            }
        if lite_p.exists():
            glie_lite.load_state_dict(torch.load(lite_p, map_location=DEVICE, weights_only=True))
            glie_lite.to(DEVICE).eval()
            meta["glie_gt_lite"] = {
                "file": lite_p.name,
                "params": count_model_parameters(glie_lite)["total"],
                "sha256": (sha256_file(lite_p) or "")[:10],
            }
        rr_loaded = False
        if rr_p.exists():
            glie_rr.load_state_dict(torch.load(rr_p, map_location="cpu", weights_only=True), strict=True)
            glie_rr.to("cpu").eval()
            rr_loaded = True
            meta["glie_gt_rr"] = {
                "file": rr_p.name,
                "params": count_model_parameters(glie_rr)["total"],
                "sha256": (sha256_file(rr_p) or "")[:10],
            }
        return glie, glie_gt, (glie_orig if orig_loaded else None), (glie_lite if lite_p.exists() else None), (glie_rr if rr_loaded else None), meta, True
    return glie.to(DEVICE), glie_gt.to(DEVICE), None, None, None, meta, False


@st.cache_resource
def get_static_graph(name: str) -> nx.DiGraph:
    return load_static_graph(name)


@st.cache_resource
def get_dynamic_snaps(name: str):
    return load_dynamic_snapshots(name, num_snapshots=5, cumulative=False)


def render_cascade_subgraph(
    G: nx.DiGraph,
    seeds: List[int],
    waves: List[List[int]],
    edge_attn_map: Dict[tuple, float] | None = None,
    max_display_nodes: int = 85,
):
    """Visualize the top seed nodes and a sample 1-2 hop Independent Cascade realization."""
    activated = set()
    for w in waves:
        activated.update(w)

    display_nodes = list(seeds)
    seen = set(seeds)
    # Add activated nodes first, then 1-hop neighbors for context
    for u in list(activated):
        if u not in seen and len(display_nodes) < max_display_nodes:
            seen.add(u)
            display_nodes.append(u)
    for s in seeds:
        for nb in list(G.successors(s))[:10]:
            if nb not in seen and len(display_nodes) < max_display_nodes:
                seen.add(nb)
                display_nodes.append(nb)

    sub = G.subgraph(display_nodes).copy()
    pos = nx.spring_layout(sub, seed=42, k=0.45)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    seed_set = set(seeds)
    act_non_seed = [n for n in sub.nodes() if n in activated and n not in seed_set]
    inactive_nodes = [n for n in sub.nodes() if n not in activated]

    # Edge widths from Graph Transformer attention if available
    edges = list(sub.edges())
    if edge_attn_map:
        widths = [0.6 + 4.0 * edge_attn_map.get((u, v), 0.1) for u, v in edges]
        edge_colors = [edge_attn_map.get((u, v), 0.1) for u, v in edges]
        nx.draw_networkx_edges(
            sub, pos, ax=ax, edgelist=edges, width=widths, edge_color=edge_colors,
            edge_cmap=plt.cm.YlOrRd, alpha=0.65, arrows=True, arrowsize=9
        )
    else:
        nx.draw_networkx_edges(
            sub, pos, ax=ax, width=0.8, edge_color="#b0b8c4", alpha=0.55, arrows=True, arrowsize=8
        )

    nx.draw_networkx_nodes(sub, pos, nodelist=inactive_nodes, node_color="#cbd5e1", node_size=90, ax=ax, label="Inactive")
    nx.draw_networkx_nodes(sub, pos, nodelist=act_non_seed, node_color="#fb923c", node_size=150, ax=ax, label="Activated (IC Cascade)")
    nx.draw_networkx_nodes(sub, pos, nodelist=list(seed_set & set(sub.nodes())), node_color="#dc2626", node_size=280, edgecolors="#111827", linewidths=1.3, ax=ax, label="Selected Seeds")

    seed_labels = {s: str(s) for s in seed_set if s in sub.nodes()}
    nx.draw_networkx_labels(sub, pos, labels=seed_labels, font_size=7.5, font_color="white", font_weight="bold", ax=ax)

    ax.set_title(f"Subgraph Cascade View ({len(sub.nodes())} nodes shown | {len(activated)} total activated in sample run)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.axis("off")
    fig.tight_layout()
    return fig


def main():
    st.title("Dynamic Influence Maximization: GNN (GLIE) & Graph Transformer")
    st.caption("DTU/CSE/BTP/GP067 | Guide: Dr. Sanjay Kumar | Comparative Study on Static & Temporal SNAP Networks")

    glie, glie_gt, glie_orig, glie_lite, glie_rr, ckpt_meta, ckpts_ok = load_models()
    if not ckpts_ok:
        st.warning("Model checkpoints not found in `checkpoints/`. Run `python -m src.train` or `python -m src.quick_reproduce` first.")

    tab1, tab2, tab3 = st.tabs(["📊 Benchmark Results", "⚡ Live Interactive Demo", "🧠 Architecture & Roadmap"])

    with tab1:
        st.subheader("Static & Prospective Dynamic Benchmarks")
        run_dir = resolve_paper_run_dir()
        matched_file = (run_dir / "matched_benchmarks.json") if run_dir else None
        prosp_file = (run_dir / "prospective_dynamic.json") if run_dir else None
        manifest_file = (run_dir / "manifest.json") if run_dir else None
        static_file = RESULTS_DIR / "static_results.json"
        dynamic_file = RESULTS_DIR / "dynamic_results.json"
        hist_file = RESULTS_DIR / "training_history.json"

        if run_dir and matched_file and matched_file.exists() and prosp_file and prosp_file.exists():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if (manifest_file and manifest_file.exists()) else {}
            matched = json.loads(matched_file.read_text(encoding="utf-8"))
            prosp = json.loads(prosp_file.read_text(encoding="utf-8"))
            hw = manifest.get("hardware", {})
            st.info(
                f"**Provenance: Historical Saved Benchmark Run** `{run_dir.name}` | "
                f"Git `{str(manifest.get('git', {}).get('commit', ''))[:8]}` | "
                f"CPU threads: `{matched.get('num_threads', hw.get('torch_num_threads', 1))}` | "
                f"GLIE-GT `{ckpt_meta.get('glie_gt', {}).get('params', 129929):,}` params (`sha256:{ckpt_meta.get('glie_gt', {}).get('sha256', 'unknown')}`)"
            )

            st.markdown("### 1. Prospective Dynamic Evaluation (Causal Prefix -> Strictly Future Events)")
            for ds_name in ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]:
                if ds_name not in prosp:
                    continue
                st.markdown(f"**{ds_name} — Regime A (`k = 15`/window)**")
                rows_p = []
                for mode in ("equal_events", "equal_duration"):
                    smap = prosp[ds_name][mode]["regime_a_per_window_refresh"]["summary"]
                    for m_name, st_m in smap.items():
                        rows_p.append({
                            "Window Mode": mode,
                            "Policy": m_name,
                            "Future Spread": st_m["mean_future_spread"],
                            "Delta (Mem - Method)": st_m["paired_diff_glie_gt_mem_minus_method"],
                            "Wilcoxon p": st_m["wilcoxon_p_vs_mem"],
                            "Inactive %": st_m["mean_inactive_pct"],
                            "Repeat %": st_m["mean_repeat_pct"],
                            "Time (s)": st_m["mean_runtime_sec"],
                        })
                st.dataframe(pd.DataFrame(rows_p), use_container_width=True, hide_index=True)

            for fname in ["prospective_dynamic_comparison.png", "pareto_latency_vs_spread.png"]:
                p = PLOTS_DIR / fname
                if p.exists():
                    st.image(str(p), use_container_width=True)

            st.markdown("### 2. Matched Single-Thread CPU Static Comparison (10,000 Shared Worlds, `k = 20`)")
            ds_keys = list(matched["static_paired_10k"].keys())
            for row_start in range(0, len(ds_keys), 2):
                cols = st.columns(2)
                for col, ds_name in zip(cols, ds_keys[row_start : row_start + 2]):
                    ds = matched["static_paired_10k"][ds_name]
                    rows = []
                    for m, info in ds["methods"].items():
                        rows.append({
                            "Method": m,
                            "10K-MC Spread": info["mean_10k"],
                            "Delta vs CELF": info["diff_vs_celf"],
                            "Prep (s)": info["graph_prep_sec"],
                            "Selection (s)": info["selection_sec"],
                            "Total (s)": info["total_sec"],
                        })
                    col.markdown(f"**{ds_name}** (`{ds['num_nodes']}` nodes, `{ds['num_edges']}` directed edges)")
                    col.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            f_cols = st.columns(2)
            for idx, fname in enumerate(["hop_cutoff_comparison.png", "fairness_extension.png"]):
                p = PLOTS_DIR / fname
                if p.exists():
                    f_cols[idx].image(str(p), use_container_width=True)
        elif static_file.exists() and dynamic_file.exists():
            st.info("**Provenance: Legacy Static/Dynamic Benchmark JSONs**")
            static_res = json.loads(static_file.read_text(encoding="utf-8"))
            dynamic_res = json.loads(dynamic_file.read_text(encoding="utf-8"))

            ds_keys = list(static_res.keys())
            for row_start in range(0, len(ds_keys), 2):
                cols = st.columns(2)
                for col, ds_name in zip(cols, ds_keys[row_start : row_start + 2]):
                    ds = static_res[ds_name]
                    rows = []
                    for m, info in ds["methods"].items():
                        row = {"Method": m, "Runtime (s)": info["runtime_sec"]}
                        for k_val, sp in zip(ds["budgets"], info["spread_mean"]):
                            row[f"Spread (k={k_val})"] = sp
                        rows.append(row)
                    col.markdown(f"**{ds_name}** (`{ds['num_nodes']}` nodes, `{ds['num_edges']}` edges)")
                    col.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.markdown("---")
            p_cols = st.columns(2)
            for idx, fname in enumerate(["static_spread_comparison.png", "static_runtime_comparison.png"]):
                p = PLOTS_DIR / fname
                if p.exists():
                    p_cols[idx].image(str(p), use_container_width=True)

            st.markdown("---")
            st.subheader("Dynamic Temporal Network Snapshots")
            d_cols = st.columns(2)
            for idx, fname in enumerate(["dynamic_snapshots_spread.png", "dynamic_runtime_and_turnover.png"]):
                p = PLOTS_DIR / fname
                if p.exists():
                    d_cols[idx].image(str(p), use_container_width=True)

            for ds_name, ds in dynamic_res.items():
                st.markdown(f"**{ds_name} — Per-Snapshot Summary (`k = {ds['budget_k']}`)**")
                rows = []
                show_methods = [m for m in ["Degree", "PageRank", "Static-Freeze", "UBI", "CELF", "IMM", "GLIE", "GLIE-GT"] if m in ds["snapshots"][0]["methods"]]
                for snap in ds["snapshots"]:
                    row = {"Snapshot": snap["label"]}
                    for m in show_methods:
                        row[f"{m}"] = snap["methods"][m]["spread_mean"]
                    row["CELF (s)"] = snap["methods"]["CELF"]["runtime_sec"]
                    row["GLIE-GT (s)"] = snap["methods"]["GLIE-GT"]["runtime_sec"]
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            if (PLOTS_DIR / "ablation_comparison.png").exists() and (PLOTS_DIR / "attention_interpretability.png").exists():
                st.markdown("---")
                st.subheader("Ablation Studies & Edge-Attention Interpretability")
                a_cols = st.columns(2)
                a_cols[0].image(str(PLOTS_DIR / "ablation_comparison.png"), use_container_width=True)
                a_cols[1].image(str(PLOTS_DIR / "attention_interpretability.png"), use_container_width=True)

            if hist_file.exists() and (PLOTS_DIR / "training_curves.png").exists():
                st.markdown("---")
                st.subheader("Inductive Training Convergence (Small Synthetic Graphs → Real SNAP Graphs)")
                st.image(str(PLOTS_DIR / "training_curves.png"), use_container_width=True)
        else:
            st.info("No evaluation JSONs found yet. Run `python -m src.quick_reproduce` or `python -m src.run_full_benchmark`.")

    with tab2:
        st.subheader("Live Seed Selection & Diffusion Simulation")
        with st.expander("🧭 Practitioner Regime Selection Guide (Unified Recommendation Matrix)", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {"Network Regime": "Bursty / Clustered Temporal Streams (CollegeMsg W2)", "Recommended Method": "GLIE-GT Adaptive-Block (b_t in 1..8)", "Verified Evidence": "Recovers 84.8% -> 100.0% fixed-block collapse; 3.84x faster on CA-GrQc"},
                    {"Network Regime": "High-Churn Temporal Streams (sx-mathoverflow)", "Recommended Method": "GLIE-GT (Config F Decay Gate)", "Verified Evidence": "Flips memory effect from -13.48 (Config B) to +8.14 (5-seed stable)"},
                    {"Network Regime": "GPU Batch Deployment (Email-Enron, soc-Epinions1)", "Recommended Method": "GLIE-GT-Lite Adaptive (24.7K params)", "Verified Evidence": "1.61s on Tesla T4 vs 11.28s same-VM CPU IMM (7.0x speedup)"},
                    {"Network Regime": "Million-Node CPU Graphs (YouTube 1.13M, MathOverflow)", "Recommended Method": "Adaptive Structural-RR V1 (Zero-MC Swap)", "Verified Evidence": "271,249.7 spread in 8.125s on YouTube (2.41x faster than IMM 19.586s)"},
                ]),
                use_container_width=True,
                hide_index=True,
            )
        if ckpts_ok:
            st.caption(
                f"Active Checkpoints — `GLIE-GT`: {ckpt_meta['glie_gt']['params']:,} params "
                f"(`sha256:{ckpt_meta['glie_gt']['sha256']}`) | `GLIE-Adapted`: {ckpt_meta['glie']['params']:,} params "
                f"(`sha256:{ckpt_meta['glie']['sha256']}`)"
            )
        c1, c2, c3, c4, c5 = st.columns(5)
        ds_choice = c1.selectbox(
            "Network Dataset",
            [
                "ego-Facebook (Static)",
                "Wiki-Vote (Static)",
                "CA-HepTh (Static)",
                "CA-GrQc (Static)",
                "p2p-Gnutella08 (Static Unseen)",
                "CollegeMsg (Dynamic)",
                "email-Eu-core-temporal (Dynamic)",
                "sx-mathoverflow (Dynamic)",
            ],
        )
        method_options = [
            "Adaptive Structural-RR V1 (Proposed Fast)",
            "Adaptive Structural-RR V2 (Pool+EarlyStop)",
            "GLIE-GT Adaptive-Block (Proposed)",
            "GLIE-GT Fixed-Block",
            "GLIE-GT Hybrid (Neural+CELF)",
            "GLIE-GT-Lite Adaptive (24.7K)",
            "GLIE-GT-Lite Hybrid (Proposed)",
            "GLIE-GT-RR (Proposed C++ RR)",
            "Structural-RR + 4-Hop (Training-Free)",
            "GLIE-GT CELF",
            "GLIE Adaptive (Base)",
            "GLIE-Orig (CELF)",
            "IMM (C++ -O3)",
            "IMM (Python)",
            "CELF (Fixed-World)",
            "PageRank",
            "Degree",
            "Random",
        ]
        method_choice = c2.selectbox("Algorithm", method_options)
        diff_mode = c3.selectbox(
            "Diffusion Model",
            [
                "Weighted Cascade (IC)",
                "Constant-IC (p=0.10)",
                "Linear Threshold (LT)",
            ],
        )
        budget_k = c4.slider("Seed Budget (k)", min_value=5, max_value=50, value=20, step=5)
        block_size = c5.selectbox("Fixed Block Size (b)", [1, 2, 4, 8], index=0)
        tc1, tc2, tc3 = st.columns([2, 1, 2])
        mc_trials = tc1.slider("Verification Live-Edge Trials", min_value=100, max_value=1000, value=250, step=50)
        rr_threads = tc2.selectbox("RR Threads (RR / IMM)", [8, 1], index=0)
        compare_choice = tc3.selectbox(
            "Compare Side-by-Side With (Optional)",
            ["None"] + [m for m in method_options if m != method_choice],
            index=0,
        )

        snap_idx = 0
        if "Dynamic" in ds_choice:
            raw_name = ds_choice.split(" (")[0]
            snaps = get_dynamic_snaps(raw_name)
            snap_labels = [lbl for lbl, _ in snaps]
            chosen_lbl = st.selectbox("Select Chronological Snapshot", snap_labels)
            snap_idx = snap_labels.index(chosen_lbl)
            base_G = snaps[snap_idx][1]
        else:
            raw_name = ds_choice.split(" (")[0]
            base_G = get_static_graph(raw_name)

        G = assign_constant_cascade_probs(base_G.copy(), p=0.10) if diff_mode == "Constant-IC (p=0.10)" else base_G
        sim = FastLTGraph(G) if diff_mode == "Linear Threshold (LT)" else FastICGraph(G)

        def _execute_selector(m_name: str, capture_attn: bool = True):
            edge_attn_map = None
            prep_sec = 0.0
            sel_sec = 0.0
            used_ckpt = "Classical / Non-Neural"
            extra_notes = ""
            if m_name.startswith("Adaptive Structural-RR V1"):
                used_ckpt = "None (Training-Free 150/75/75 + C++ CSR RR + refine.hpp Swap)"
                seeds, runtime, ninfo = adaptive_structural_rr_v1_select(
                    G=G, k=budget_k, eps=float(RR_DEFAULT_CONFIG["eps"]),
                    max_rr=int(RR_DEFAULT_CONFIG["max_rr"]), num_threads=int(rr_threads), seed=42,
                )
                prep_sec = float(ninfo.get("prep_sec", 0.0))
                sel_sec = float(ninfo.get("rr_sec", runtime))
                extra_notes = f"RR={ninfo.get('rr_sets', 0)}, swaps={ninfo.get('swaps', 0)}"
            elif m_name.startswith("Adaptive Structural-RR V2"):
                used_ckpt = "None (Training-Free Adaptive Pool + EarlyStop + 96-Trial Swap Check)"
                seeds, runtime, ninfo = adaptive_structural_rr_v2_select(
                    G=G, k=budget_k, num_threads=int(rr_threads), seed=42,
                )
                prep_sec = float(ninfo.get("prep_sec", 0.0))
                sel_sec = float(ninfo.get("rr_sec", runtime)) + float(ninfo.get("verification_sec", 0.0))
                extra_notes = f"pool={ninfo.get('pool', 0)}, RR={ninfo.get('rr_sets', 0)}, accepted={ninfo.get('accepted', False)}"
            elif m_name.startswith("Structural-RR + 4-Hop"):
                used_ckpt = "None (Training-Free Analytical 4-Hop + C++ CSR RR)"
                seeds, runtime, ninfo = structural_four_hop_rr_select(
                    G=G, k=budget_k, four_hop_k=int(RR_DEFAULT_CONFIG["neural_k"]),
                    two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]), deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
                    pr_k=int(RR_DEFAULT_CONFIG["pr_k"]), eps=float(RR_DEFAULT_CONFIG["eps"]),
                    max_rr=int(RR_DEFAULT_CONFIG["max_rr"]), num_threads=int(rr_threads), seed=42, overlap_swap=True,
                )
                prep_sec = float(ninfo.get("prep_sec", 0.0)) + float(ninfo.get("struct_sec", 0.0))
                sel_sec = float(ninfo.get("rr_sec", runtime)) + float(ninfo.get("swap_sec", 0.0))
            elif m_name.startswith("GLIE-GT-RR"):
                if glie_rr is None:
                    raise RuntimeError(f"checkpoints/{RR_DEFAULT_CONFIG['checkpoint']} not found — refusing fallback to distilled checkpoint.")
                used_ckpt = f"{ckpt_meta['glie_gt_rr']['file']} ({ckpt_meta['glie_gt_rr']['params']:,} params, sha256:{ckpt_meta['glie_gt_rr']['sha256']})"
                seeds, runtime, ninfo = glie_gt_rr_select(
                    glie_rr, G=G, k=budget_k, neural_k=int(RR_DEFAULT_CONFIG["neural_k"]),
                    two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]), deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
                    pr_k=int(RR_DEFAULT_CONFIG["pr_k"]), eps=float(RR_DEFAULT_CONFIG["eps"]),
                    max_rr=int(RR_DEFAULT_CONFIG["max_rr"]), num_threads=int(rr_threads), seed=42,
                )
                prep_sec = float(ninfo.get("prep_sec", 0.0)) + float(ninfo.get("neural_sec", 0.0)) + float(ninfo.get("struct_sec", 0.0))
                sel_sec = float(ninfo.get("rr_sec", runtime))
            elif m_name.startswith("GLIE-GT-Lite"):
                if glie_lite is None:
                    raise RuntimeError("checkpoints/glie_gt_lite.pt not found.")
                used_ckpt = f"{ckpt_meta['glie_gt_lite']['file']} ({ckpt_meta['glie_gt_lite']['params']:,} params, sha256:{ckpt_meta['glie_gt_lite']['sha256']})"
                if "Hybrid" in m_name:
                    seeds, runtime, ninfo = glie_gt_lite_adaptive_hybrid_select(
                        glie_lite, G, budget_k, filter_k=100, mc_sims=150, device=str(DEVICE), simulator=sim
                    )
                    prep_sec = float(ninfo.get("neural_filter_sec", 0.0))
                    sel_sec = float(ninfo.get("celf_verify_sec", runtime))
                else:
                    seeds, runtime, ninfo = neural_adaptive_select(
                        glie_lite, G, budget_k, top_m_verify=4, adaptive_block=True, device=str(DEVICE)
                    )
                    prep_sec = float(ninfo.get("graph_prep_sec", 0.0))
                    sel_sec = float(ninfo.get("selection_sec", runtime))
            elif m_name.startswith("GLIE-GT"):
                used_ckpt = f"{ckpt_meta['glie_gt']['file']} ({ckpt_meta['glie_gt']['params']:,} params, sha256:{ckpt_meta['glie_gt']['sha256']})"
                if "Hybrid" in m_name:
                    seeds, runtime, ninfo = glie_gt_hybrid_select(
                        glie_gt, G, budget_k, filter_k=100, mc_sims=150, device=str(DEVICE), simulator=sim
                    )
                    prep_sec = float(ninfo.get("neural_filter_sec", 0.0))
                    sel_sec = float(ninfo.get("celf_verify_sec", runtime))
                elif "Adaptive-Block" in m_name:
                    seeds, runtime, ninfo = neural_adaptive_select(
                        glie_gt, G, budget_k, top_m_verify=8, adaptive_block=True, device=str(DEVICE)
                    )
                    prep_sec = float(ninfo.get("graph_prep_sec", 0.0))
                    sel_sec = float(ninfo.get("selection_sec", runtime))
                elif "Fixed-Block" in m_name:
                    seeds, runtime, ninfo = neural_adaptive_select(
                        glie_gt, G, budget_k, top_m_verify=8, block_size=int(block_size), device=str(DEVICE)
                    )
                    prep_sec = float(ninfo.get("graph_prep_sec", 0.0))
                    sel_sec = float(ninfo.get("selection_sec", runtime))
                else:
                    seeds, runtime, _ = neural_celf_select(glie_gt, G, budget_k, candidate_limit=200, batch_size=8, device=DEVICE)
                    sel_sec = runtime
                if capture_attn:
                    g_data = graph_to_tensor_data(G, device=DEVICE)
                    mask = torch.zeros((1, g_data.num_nodes), dtype=torch.float32, device=DEVICE)
                    mask[0, seeds] = 1.0
                    with torch.no_grad():
                        _, attn = glie_gt.forward_with_attention(g_data, mask)
                    attn_np = attn.squeeze(0).detach().cpu().numpy()
                    src_cpu = g_data.src.detach().cpu().numpy()
                    dst_cpu = g_data.dst.detach().cpu().numpy()
                    edge_attn_map = {(int(src_cpu[i]), int(dst_cpu[i])): float(attn_np[i]) for i in range(len(attn_np))}
            elif m_name == "GLIE-Orig (CELF)":
                if glie_orig is None:
                    raise RuntimeError("checkpoints/glie_orig.pt not found.")
                used_ckpt = f"{ckpt_meta['glie_orig']['file']} ({ckpt_meta['glie_orig']['params']:,} params, sha256:{ckpt_meta['glie_orig']['sha256']})"
                seeds, runtime, _ = neural_celf_select(glie_orig, G, budget_k, candidate_limit=200, batch_size=8, device=DEVICE)
                sel_sec = runtime
            elif m_name.startswith("GLIE"):
                used_ckpt = f"{ckpt_meta['glie']['file']} ({ckpt_meta['glie']['params']:,} params, sha256:{ckpt_meta['glie']['sha256']})"
                seeds, runtime, ninfo = neural_adaptive_select(glie, G, budget_k, top_m_verify=8, device=str(DEVICE))
                prep_sec = float(ninfo.get("graph_prep_sec", 0.0))
                sel_sec = float(ninfo.get("selection_sec", runtime))
            elif m_name == "IMM (C++ -O3)":
                seeds, runtime, _ = imm_cpp_seeds(G, budget_k, eps=0.25, seed=42)
                sel_sec = runtime
            elif m_name == "IMM (Python)":
                seeds, runtime, _ = imm_seeds(G, budget_k, eps=0.25, seed=42)
                sel_sec = runtime
            elif m_name.startswith("CELF"):
                seeds, runtime, _ = celf_seeds(G, budget_k, mc_sims=100, seed=42, candidate_limit=250, simulator=sim)
                sel_sec = runtime
            elif m_name == "PageRank":
                seeds, runtime = pagerank_seeds(G, budget_k)
                sel_sec = runtime
            elif m_name == "Degree":
                seeds, runtime = degree_seeds(G, budget_k)
                sel_sec = runtime
            else:
                seeds, runtime = random_seeds(G, budget_k)
                sel_sec = runtime
            return seeds, float(runtime), prep_sec, sel_sec, used_ckpt, extra_notes, edge_attn_map

        if st.button("🚀 Run Influence Maximization", type="primary"):
            if (method_choice.startswith("GLIE") or compare_choice.startswith("GLIE")) and not ckpts_ok:
                st.error("Train or restore neural checkpoints to run GLIE/GLIE-GT methods.")
                return
            with st.spinner(f"Live computing {method_choice} on {ds_choice} ({diff_mode})..."):
                try:
                    seeds, runtime, prep_sec, sel_sec, used_ckpt, extra_notes, edge_attn_map = _execute_selector(method_choice, True)
                except RuntimeError as exc:
                    st.error(str(exc))
                    return
                mean_sp, std_sp = sim.estimate_spread_with_std(seeds, mc_sims=mc_trials, seed=42)
                cmp_res = None
                if compare_choice != "None":
                    try:
                        c_seeds, c_rt, c_prep, c_sel, c_ckpt, c_notes, _ = _execute_selector(compare_choice, False)
                        c_sp, c_std = sim.estimate_spread_with_std(c_seeds, mc_sims=mc_trials, seed=42)
                        cmp_res = (c_seeds, c_rt, c_prep, c_sel, c_ckpt, c_notes, c_sp, c_std)
                    except RuntimeError as exc:
                        st.warning(f"Comparison selector failed: {exc}")
                if isinstance(sim, FastICGraph):
                    _, sample_waves = sim.simulate_once(seeds, np.random.default_rng(7))
                else:
                    sample_waves = [seeds]

            st.success(
                f"**Provenance: Live Computed** | Primary: `{method_choice}` (`{used_ckpt}`) | Diffusion: `{diff_mode}` | Budget: `k={budget_k}`"
                + (f" | {extra_notes}" if extra_notes else "")
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Graph Size", f"{G.number_of_nodes()}N / {G.number_of_edges()}E")
            m2.metric("Expected Spread", f"{mean_sp:.2f} ± {std_sp:.1f}")
            m3.metric("Total Time (Prep+Sel)", f"{runtime:.3f} s ({prep_sec:.2f}+{sel_sec:.2f})")
            m4.metric("Selected Seeds", f"{len(seeds)} nodes")

            if cmp_res is not None:
                c_seeds, c_rt, c_prep, c_sel, c_ckpt, c_notes, c_sp, c_std = cmp_res
                overlap_cnt = len(set(seeds) & set(c_seeds))
                st.markdown("#### Side-by-Side Live Comparison (Shared Evaluation World Seed)")
                cmp_df = pd.DataFrame([
                    {
                        "Method": method_choice,
                        "Expected Spread": round(mean_sp, 2),
                        "MC Std": round(std_sp, 2),
                        "Total Time (s)": round(runtime, 4),
                        "Seed Overlap vs Primary": f"{len(seeds)}/{len(seeds)}",
                        "Notes / Checkpoint": extra_notes or used_ckpt,
                    },
                    {
                        "Method": compare_choice,
                        "Expected Spread": round(c_sp, 2),
                        "MC Std": round(c_std, 2),
                        "Total Time (s)": round(c_rt, 4),
                        "Seed Overlap vs Primary": f"{overlap_cnt}/{len(seeds)}",
                        "Notes / Checkpoint": c_notes or c_ckpt,
                    },
                ])
                st.dataframe(cmp_df, use_container_width=True, hide_index=True)

            st.write("**Top Selected Seed Node IDs:**", seeds)
            fig = render_cascade_subgraph(G, seeds, sample_waves, edge_attn_map=edge_attn_map)
            st.pyplot(fig, use_container_width=True)

    with tab3:
        gt_p = ckpt_meta.get("glie_gt", {}).get("params", 129929)
        gl_p = ckpt_meta.get("glie", {}).get("params", 33537)
        or_p = ckpt_meta.get("glie_orig", {}).get("params", 29057)
        st.subheader("How GLIE-GT Extends GLIE for Dynamic Influence Maximization")
        st.markdown(
            f"""
            1. **Base Models (`GLIE-Orig` {or_p:,} params & `GLIE-Adapted` {gl_p:,} params):**
               - Parameterizes an inductive multi-hop upper bound on synthetic graphs (60–240 nodes) and evaluates zero-shot on SNAP graphs.
            2. **Proposed Extension (`GLIE-GT`, {gt_p:,} verified parameters):**
               - Anchors non-seed readout with an **analytical 4-hop IC union upper bound** $u_v^{{(4)}}$ (Proposition 1: zero contribution beyond 4 hops).
               - Replaces neighbor summation with **Sparse Multi-Head Graph Transformer Attention** conditioned on $p(u, v)$ plus a **Gated Diffusion Skip Stream**.
               - Supports tunable **block-greedy selection** ($b \\in \\{{1, 2, 4\\}}$) trading latency against marginal submodular overlap, and **strictly causal prospective temporal carry-over** ($H_{{t-1}} \\to H_t$).
            3. **Trustworthy Experimental Suite (`src/run_full_benchmark.py` & `src/build_all_artifacts.py`):**
               - **Prospective Causal Evaluation** (Regimes A & B, equal-event vs equal-duration binning, post-decision inactivity tracking, Static-Freeze / Degree / Fixed-World CELF controls).
               - **Matched 1-Thread CPU Comparisons** alongside compiled `C++17 (-O3)` IMM, 3-seed multi-checkpoint variance, causal cut-bridge perturbation (`nx.bridges`), and `email-Eu-core` department fairness (`Fair-Maximin`).
            """
        )


if __name__ == "__main__":
    main()
