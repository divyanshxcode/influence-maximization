"""Streamlit dashboard for the Phase 1 Influence Maximization demo.

Run with:
    streamlit run dashboard/app.py

Layout
------
* Sidebar : dataset, IC parameters (p, k, Monte Carlo counts, subgraph
            size, random seed) and the two run buttons.
* Section 1: dataset overview (statistics + graph visualization).
* Section 2: four-algorithm comparison at a single k.
* Section 3: visual analytics (spread-vs-k sweep, timing, greedy gains,
             round-by-round propagation).
* Section 4: detailed single-algorithm simulation (round-by-round).

Heavy computations are cached by their full parameter fingerprints, so
re-running the dashboard never repeats work that has already been done.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import visualization as viz  # noqa: E402
from src.data_loader import graph_stats, load_graph, relabel_compact  # noqa: E402
from src.experiment import run_experiment, run_sweep  # noqa: E402
from src.preprocessing import largest_component, sample_random_walk, working_graph  # noqa: E402
from src.seed_selection import ALGORITHMS  # noqa: E402

st.set_page_config(page_title="Influence Maximization - Phase 1",
                   page_icon="📡", layout="wide")

# ---------------------------------------------------------------------------
# Data helpers (module-level cache: full graphs are loaded once per session)
# ---------------------------------------------------------------------------
_GRAPH_CACHE: dict = {}


def _get_graph(dataset: str):
    if dataset not in _GRAPH_CACHE:
        _GRAPH_CACHE[dataset] = load_graph(dataset)
    return _GRAPH_CACHE[dataset]


def _display_seeds(seeds, wg):
    """Map working-graph seed ids back to original SNAP node ids."""
    node_map = wg.graph.get("node_map", {})
    return [node_map.get(s, s) for s in seeds]


# ---------------------------------------------------------------------------
# Cached computations (keyed by every parameter that affects the result)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_comparison(dataset, p, k, mc, greedy_mc, subgraph_size, use_subgraph,
                   random_seed, degree_metric, damping):
    """All four algorithms at a single k. Returns picklable dicts."""
    settings = config.default_settings(
        dataset=dataset, activation_prob=p, seed_budgets=[k],
        mc_simulations=mc, greedy_mc_simulations=greedy_mc,
        subgraph_size=subgraph_size, use_subgraph=use_subgraph,
        random_seed=random_seed, degree_metric=degree_metric,
        pagerank_damping=damping)
    result = run_experiment(settings=settings, graph=_get_graph(dataset))
    return (result.results_df.to_dict(orient="records"),
            result.original_stats, result.total_time)


@st.cache_data(show_spinner=False)
def run_sweep_cached(dataset, budgets, p, mc, greedy_mc, subgraph_size,
                     use_subgraph, random_seed, degree_metric, damping):
    """k-sweep with incremental greedy; also returns greedy gains per k."""
    settings = config.default_settings(
        dataset=dataset, activation_prob=p, seed_budgets=budgets,
        mc_simulations=mc, greedy_mc_simulations=greedy_mc,
        subgraph_size=subgraph_size, use_subgraph=use_subgraph,
        random_seed=random_seed, degree_metric=degree_metric,
        pagerank_damping=damping)
    result = run_sweep(settings=settings, graph=_get_graph(dataset))
    gains = {k: {"seeds": res.seeds, "gains": res.marginal_gains or []}
             for k, res in result.seed_results.get("greedy", {}).items()}
    return result.results_df.to_dict(orient="records"), gains, result.total_time


def _viz_subgraph(wg, max_nodes=60, random_seed=7):
    """Small relabeled sample of the working graph for propagation plots."""
    sub = wg
    if sub.number_of_nodes() > max_nodes:
        nodes = sample_random_walk(sub, max_nodes,
                                   np.random.default_rng(random_seed))
        sub = sub.subgraph(nodes).copy()
    return relabel_compact(sub)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuration")
DEFAULT = config.default_settings()

dataset = st.sidebar.selectbox(
    "Dataset", sorted(config.DATASETS),
    index=sorted(config.DATASETS).index(DEFAULT.dataset),
    help=config.DATASETS[DEFAULT.dataset]["description"])

p = st.sidebar.slider("Activation probability p", 0.01, 1.0,
                      DEFAULT.activation_prob, 0.01)
k = st.sidebar.slider("Seed budget k", 1, 50, 30)
mc = st.sidebar.number_input("Final MC simulations", 50, 5000, 1000, 50)
greedy_mc = st.sidebar.number_input("Greedy selection MC", 10, 1000, 100, 10)
subgraph_size = st.sidebar.number_input("Subgraph size", 50, 3000, 400, 50)
use_subgraph = st.sidebar.checkbox("Run on sampled subgraph", value=True)
random_seed = st.sidebar.number_input("Random seed", 0, 2**31, 42, 1)

st.sidebar.markdown("---")
st.sidebar.markdown("### Algorithm options")
degree_metric = st.sidebar.selectbox(
    "Degree metric", ["out", "in", "total"],
    help="Out-degree is the default for directed Wiki-Vote.")
damping = st.sidebar.slider("PageRank damping", 0.1, 0.99, 0.85, 0.01)

st.sidebar.markdown("---")
run_cmp = st.sidebar.button("▶ Run comparison (single k)")
sweep_budgets = st.sidebar.multiselect("k-sweep budgets",
                                       [5, 10, 15, 20, 25, 30],
                                       default=[5, 10, 15, 20, 25, 30])
run_sweep_btn = st.sidebar.button("▶ Run k-sweep experiment",
                                  disabled=not sweep_budgets)

st.sidebar.markdown("---")
st.sidebar.caption("Phase 1 baseline: Random, Degree, PageRank, Greedy (IC). "
                   "CELF / GLIE / Graph Transformers arrive in later phases.")

st.title("Dynamic Influence Maximization — Phase 1 Demo")
st.caption("Independent Cascade model on Stanford SNAP networks. "
           "Every number comes from real Monte Carlo simulations.")

# ---------------------------------------------------------------------------
# Section 1: Dataset overview
# ---------------------------------------------------------------------------
st.header("1. Dataset Overview")
full = _get_graph(dataset)
stats = graph_stats(full)
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Nodes", f"{stats['n_nodes']:,}")
c2.metric("Edges", f"{stats['n_edges']:,}")
c3.metric("Avg degree", f"{stats['avg_degree']:.2f}")
c4.metric("Density", f"{stats['density']:.5f}")
c5.metric("Components", f"{stats['n_components']:,}")
c6.metric("Largest component", f"{stats['largest_component_size']:,}")
st.caption(f"Directed: {full.graph.get('directed', True)} · "
           f"{config.DATASETS[dataset]['description']}")

wg = working_graph(_get_graph(dataset), subgraph_size, use_subgraph, random_seed)
if use_subgraph:
    st.info(f"⚡ All experiments below run on a **{wg.number_of_nodes()}-node "
            f"sampled subgraph** of the {full.number_of_nodes():,}-node dataset "
            f"(required for tractable greedy IM). Results are labeled "
            f"`subgraph` and are NOT full-dataset numbers.")

fig, ax = plt.subplots(figsize=(9, 4.5))
viz.plot_graph_overview(largest_component(wg), ax, max_nodes=150,
                        random_seed=random_seed)
st.pyplot(fig)

# ---------------------------------------------------------------------------
# Section 2: Algorithm comparison at single k
# ---------------------------------------------------------------------------
st.header("2. Algorithm Comparison")
if run_cmp:
    with st.spinner(f"Running all 4 algorithms at k={k} "
                    f"(greedy: ~{greedy_mc} MC per candidate)..."):
        rows, _stats, total = run_comparison(
            dataset, p, k, mc, greedy_mc, subgraph_size, use_subgraph,
            random_seed, degree_metric, damping)
    df = pd.DataFrame(rows)
    df_disp = df[[
        "algorithm", "k", "mean_spread", "std_spread", "min_spread",
        "max_spread", "selection_time_s", "evaluation_time_s",
    ]].rename(columns={
        "algorithm": "Algorithm", "mean_spread": "Avg spread",
        "std_spread": "Std", "min_spread": "Min", "max_spread": "Max",
        "selection_time_s": "Selection (s)", "evaluation_time_s": "Eval (s)",
    })
    st.dataframe(df_disp, hide_index=True)

    st.markdown("**Selected seeds (original SNAP node ids):**")
    for _, row in df.iterrows():
        st.markdown(f"- **{row['algorithm'].capitalize()}** "
                    f"k={int(row['k'])}: "
                    f"`{_display_seeds(row['seeds_working_ids'], wg)}`")

    st.pyplot(viz.plot_spread_bar(df, k))
    st.caption(f"Total wall time: {total:.1f}s. Greedy dominates: it evaluates "
               f"up to {int(df['graph_nodes'].iloc[0])} candidate marginal "
               f"gains × {greedy_mc} MC simulations per seed.")
else:
    st.info("Press **▶ Run comparison (single k)** in the sidebar.")

# ---------------------------------------------------------------------------
# Section 3: Visual analytics (sweep)
# ---------------------------------------------------------------------------
st.header("3. Visual Analytics")
if run_sweep_btn:
    budgets = sorted(set(sweep_budgets))
    with st.spinner(f"Running k-sweep on k = {budgets} "
                    f"(greedy computed incrementally once)..."):
        sweep_rows, greedy_gains_by_k, sweep_time = run_sweep_cached(
            dataset, budgets, p, mc, greedy_mc, subgraph_size, use_subgraph,
            random_seed, degree_metric, damping)
    sdf = pd.DataFrame(sweep_rows)
    st.success(f"Sweep finished in {sweep_time:.1f}s "
               f"(results cached; re-run is instant).")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Spread vs seed budget")
        st.pyplot(viz.plot_spread_vs_k(sdf))
    with c2:
        st.subheader("Execution time")
        st.pyplot(viz.plot_execution_time(sdf))

    if greedy_gains_by_k:
        st.subheader("Greedy marginal gain")
        k_sel = st.select_slider("Budget for marginal-gain view",
                                 options=sorted(greedy_gains_by_k),
                                 value=min(greedy_gains_by_k))
        gains = greedy_gains_by_k[k_sel]["gains"]
        st.pyplot(viz.plot_greedy_marginal_gain(gains, k=k_sel))
        st.caption("Marginal gain $MG(v \\mid S)$ = MC-estimated spread "
                   "increase from adding each greedy seed. Values are the "
                   "measured differences recorded during selection.")
else:
    st.info("Press **▶ Run k-sweep experiment** in the sidebar.")

# ---------------------------------------------------------------------------
# Section 4: Detailed simulation
# ---------------------------------------------------------------------------
st.header("4. Detailed IC Simulation")
if run_cmp:
    rows4, _s4, _t4 = run_comparison(
        dataset, p, k, mc, greedy_mc, subgraph_size, use_subgraph,
        random_seed, degree_metric, damping)
    df4 = pd.DataFrame(rows4)
    algo = st.selectbox("Algorithm", ALGORITHMS,
                        format_func=lambda a: a.capitalize())
    picked = df4[df4.algorithm == algo].iloc[0]
    seeds_working = picked["seeds_working_ids"]

    st.markdown(f"**{algo.capitalize()}** selected **{len(seeds_working)}** "
                f"seeds (original ids): "
                f"`{_display_seeds(seeds_working, wg)}`")
    st.markdown(f"Average spread over {mc} MC runs: "
                f"**{picked['mean_spread']:.2f}** "
                f"(min {picked['min_spread']}, max {picked['max_spread']}).")

    viz_sub = _viz_subgraph(wg)
    node_map = viz_sub.graph.get("node_map", {})
    rev = {orig: new for new, orig in node_map.items()}
    sim_seeds = [rev[s] for s in seeds_working if s in rev]
    dropped = len(seeds_working) - len(sim_seeds)

    step = st.number_input("Propagation run seed", 0, 10**9, 1, 1,
                           key="sim_run_seed")
    frontiers = viz.compute_frontiers(viz_sub, sim_seeds, p, rng_seed=step)

    per_round = pd.DataFrame({
        "Round": list(range(len(frontiers))),
        "Newly activated": [len(f) for f in frontiers],
        "Cumulative active": [sum(map(len, frontiers[:i + 1]))
                              for i in range(len(frontiers))],
    })
    st.markdown("**Activated nodes per round** (single IC simulation on a "
                f"visualization subgraph of {viz_sub.number_of_nodes()} nodes"
                + (f"; {dropped} seed(s) not in the sample excluded" if dropped else "")
                + ")")
    st.dataframe(per_round, hide_index=True)

    max_round = max(len(frontiers) - 1, 0)
    if max_round > 0:
        round_idx = st.slider("Round", 0, max_round, max(0, max_round))
    else:
        # slider needs min < max; nothing propagated, so round 0 is the only frame
        round_idx = 0
        st.caption("No propagation beyond the seeding round "
                   "(no activation attempts succeeded). Showing round 0.")
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    pos = nx.spring_layout(viz_sub, seed=random_seed)
    viz.plot_propagation_round(viz_sub, frontiers, round_idx, ax2, pos=pos)
    st.pyplot(fig2)
    st.caption("Gray: inactive · Red: initial seeds · Green: newly activated "
               "this round · Light blue: activated earlier.")
else:
    st.info("Run the comparison (Section 2) first to enable the detailed view.")
