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
    imm_seeds,
    pagerank_seeds,
    random_seeds,
)
from src.data_loader import load_dynamic_snapshots, load_static_graph
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    graph_to_tensor_data,
    neural_adaptive_select,
    neural_celf_select,
)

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
    glie_p = CKPT_DIR / "glie.pt"
    gt_p = CKPT_DIR / "glie_gt.pt"
    if glie_p.exists() and gt_p.exists():
        glie.load_state_dict(torch.load(glie_p, map_location=DEVICE, weights_only=True))
        glie_gt.load_state_dict(torch.load(gt_p, map_location=DEVICE, weights_only=True))
        glie.to(DEVICE).eval()
        glie_gt.to(DEVICE).eval()
        return glie, glie_gt, True
    return glie.to(DEVICE), glie_gt.to(DEVICE), False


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

    glie, glie_gt, ckpts_ok = load_models()
    if not ckpts_ok:
        st.warning("Model checkpoints not found in `checkpoints/`. Run `python -m src.train` and `python -m src.evaluate` first.")

    tab1, tab2, tab3 = st.tabs(["📊 Benchmark Results", "⚡ Live Interactive Demo", "🧠 Architecture & Roadmap"])

    with tab1:
        st.subheader("Static & Dynamic Experimental Benchmarks")
        static_file = RESULTS_DIR / "static_results.json"
        dynamic_file = RESULTS_DIR / "dynamic_results.json"
        hist_file = RESULTS_DIR / "training_history.json"

        if static_file.exists() and dynamic_file.exists():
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
            st.info("No evaluation JSONs found yet. Run `python -m src.evaluate` to populate benchmark results.")

    with tab2:
        st.subheader("Live Seed Selection & Independent Cascade Simulation")
        c1, c2, c3, c4 = st.columns(4)
        ds_choice = c1.selectbox(
            "Network Dataset",
            [
                "ego-Facebook (Static)",
                "Wiki-Vote (Static)",
                "CA-HepTh (Static)",
                "CA-GrQc (Static)",
                "CollegeMsg (Dynamic)",
                "email-Eu-core-temporal (Dynamic)",
                "sx-mathoverflow (Dynamic)",
            ],
        )
        method_choice = c2.selectbox(
            "Algorithm",
            [
                "GLIE-GT Adaptive (Proposed)",
                "GLIE-GT CELF",
                "GLIE Adaptive (Base)",
                "IMM (RR Martingale)",
                "CELF (Greedy MC)",
                "PageRank",
                "Degree",
                "Random",
            ],
        )
        budget_k = c3.slider("Seed Budget (k)", min_value=5, max_value=25, value=10, step=5)
        mc_trials = c4.slider("Verification MC Sims", min_value=100, max_value=500, value=250, step=50)

        snap_idx = 0
        if "Dynamic" in ds_choice:
            raw_name = ds_choice.split(" (")[0]
            snaps = get_dynamic_snaps(raw_name)
            snap_labels = [lbl for lbl, _ in snaps]
            chosen_lbl = st.selectbox("Select Chronological Snapshot", snap_labels)
            snap_idx = snap_labels.index(chosen_lbl)
            G = snaps[snap_idx][1]
        else:
            raw_name = ds_choice.split(" (")[0]
            G = get_static_graph(raw_name)

        if st.button("🚀 Run Influence Maximization", type="primary"):
            with st.spinner(f"Running {method_choice} on {ds_choice}..."):
                edge_attn_map = None
                if method_choice.startswith("GLIE-GT"):
                    if "Adaptive" in method_choice:
                        seeds, runtime, _ = neural_adaptive_select(glie_gt, G, budget_k, top_m_verify=4, device=str(DEVICE))
                    else:
                        seeds, runtime, _ = neural_celf_select(glie_gt, G, budget_k, candidate_limit=120, batch_size=8, device=DEVICE)
                    # Extract learned edge attention weights for visualization
                    g_data = graph_to_tensor_data(G, device=DEVICE)
                    mask = torch.zeros((1, g_data.num_nodes), dtype=torch.float32, device=DEVICE)
                    mask[0, seeds] = 1.0
                    with torch.no_grad():
                        _, attn = glie_gt.forward_with_attention(g_data, mask)
                    attn_np = attn.squeeze(0).detach().cpu().numpy()
                    src_cpu = g_data.src.detach().cpu().numpy()
                    dst_cpu = g_data.dst.detach().cpu().numpy()
                    edge_attn_map = {
                        (int(src_cpu[i]), int(dst_cpu[i])): float(attn_np[i])
                        for i in range(len(attn_np))
                    }
                elif method_choice.startswith("GLIE"):
                    seeds, runtime, _ = neural_adaptive_select(glie, G, budget_k, top_m_verify=4, device=str(DEVICE))
                elif method_choice.startswith("IMM"):
                    seeds, runtime, _ = imm_seeds(G, budget_k, eps=0.25, seed=42)
                elif method_choice.startswith("CELF"):
                    seeds, runtime, _ = celf_seeds(G, budget_k, mc_sims=80, candidate_limit=120)
                elif method_choice == "PageRank":
                    seeds, runtime = pagerank_seeds(G, budget_k)
                elif method_choice == "Degree":
                    seeds, runtime = degree_seeds(G, budget_k)
                else:
                    seeds, runtime = random_seeds(G, budget_k)

                ic = FastICGraph(G)
                mean_sp, std_sp = ic.estimate_spread_with_std(seeds, mc_sims=mc_trials, seed=42)
                _, sample_waves = ic.simulate_once(seeds, np.random.default_rng(7))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Graph Size", f"{G.number_of_nodes()}N / {G.number_of_edges()}E")
            m2.metric("Expected Spread", f"{mean_sp:.2f} ± {std_sp:.1f}")
            m3.metric("Selection Time", f"{runtime:.3f} s")
            m4.metric("Selected Seeds", f"{len(seeds)} nodes")

            st.write("**Top Selected Seed Node IDs:**", seeds)
            fig = render_cascade_subgraph(G, seeds, sample_waves, edge_attn_map=edge_attn_map)
            st.pyplot(fig, use_container_width=True)

    with tab3:
        st.subheader("How GLIE-GT Extends GLIE for Dynamic Influence Maximization")
        st.markdown(
            """
            1. **Base Paper (GLIE — Panagopoulos et al., ASONAM 2023):**
               - Parameterizes a theoretical multi-hop upper bound of Independent Cascade spread using weighted message passing:
                 $H^{(l+1)} = \\text{ReLU}([H^{(l)}, A_{\\text{in}} H^{(l)}] W^{(l)})$.
               - Trained inductively on small synthetic graphs (60–240 nodes) and evaluated zero-shot on larger real SNAP graphs.
            2. **Proposed Extension (`GLIE-GT`):**
               - Anchors non-seed readout with an **analytical 4-hop IC union upper bound** $u_v^{(4)}$ so unreachable nodes contribute exactly zero regardless of graph size.
               - Replaces blind neighbor summation with **Sparse Multi-Head Graph Transformer Attention** conditioned on edge cascade probabilities $p(u, v)$ plus a **Gated Diffusion Skip Stream**.
               - Propagates aligned cross-snapshot hidden node states $H_{t-1} \\to H_t$ across chronological snapshots $G_1, \\dots, G_T$ and selects seeds via $\\mathcal{O}(k)$ **Gradient-Guided Adaptive Neural Selection**.
            3. **Conference-Ready Deliverables (`paper/`):**
               - Expanded benchmarks (`CA-HepTh`, `CA-GrQc`, `sx-mathoverflow`, `IMM`, `Static-Freeze`, `UBI`).
               - Architectural & dynamic ablations (`src/ablations.py`) and bridge-vs-triangle edge attention interpretability (`8.6x` selectivity on `ego-Facebook`).
            """
        )


if __name__ == "__main__":
    main()
