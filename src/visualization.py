"""Publication-quality Matplotlib visualizations for the Phase 1 demo.

All figures use a consistent color scheme per algorithm so plot 1-3 read as
one family. Figures are saved under ``output/figures`` at 300 dpi and are
also returned as matplotlib Figure objects so the Streamlit dashboard can
reuse them directly.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe for scripts; harmless under Streamlit
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from config import FIGURES_DIR
from src.data_loader import relabel_compact
from src.ic_model import IndependentCascade
from src.preprocessing import sample_random_walk

logger = logging.getLogger(__name__)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 11})

ALGO_COLORS = {"random": "#7f7f7f", "degree": "#4e79a7", "pagerank": "#f28e2b",
               "greedy": "#e15759"}
MARKERS = {"random": "o", "degree": "s", "pagerank": "^", "greedy": "D"}


def _save(fig, path: Optional[Path | str]) -> plt.Figure:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        logger.info("Saved figure: %s", path)
    return fig


# ---------------------------------------------------------------------------
# Plot 1: Influence spread vs seed budget
# ---------------------------------------------------------------------------
def plot_spread_vs_k(df: pd.DataFrame, out_path: Optional[str] = None,
                     title: str | None = None) -> plt.Figure:
    """Line plot: average influence spread (mean of R MC runs) vs k."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for algo, group in df.groupby("algorithm"):
        g = group.sort_values("k")
        ax.plot(g["k"], g["mean_spread"], marker=MARKERS.get(algo, "o"),
                label=algo.capitalize(), color=ALGO_COLORS.get(algo), linewidth=2,
                markersize=6)
        ax.fill_between(g["k"], g["mean_spread"] - g["std_spread"],
                        g["mean_spread"] + g["std_spread"],
                        color=ALGO_COLORS.get(algo), alpha=0.12)
    ax.set_xlabel("Seed budget $k$")
    ax.set_ylabel("Average influence spread (MC mean)")
    ax.set_title(title or "Influence Spread vs Seed Budget (Independent Cascade)")
    ax.legend(title="Algorithm")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(sorted(df["k"].unique()))
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Plot 2: Spread comparison at a selected k (bar chart)
# ---------------------------------------------------------------------------
def plot_spread_bar(df: pd.DataFrame, k: int,
                    out_path: Optional[str] = None) -> plt.Figure:
    """Bar chart comparing the four algorithms at a single seed budget."""
    sub = df[df["k"] == k].copy()
    if sub.empty:
        raise ValueError(f"No results for k={k}.")
    sub = sub.sort_values("mean_spread", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [ALGO_COLORS.get(a, "#888888") for a in sub["algorithm"]]
    bars = ax.bar(sub["algorithm"].str.capitalize(), sub["mean_spread"],
                  yerr=sub["std_spread"], capsize=4, color=colors, alpha=0.9)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_ylabel("Average influence spread")
    ax.set_title(f"Influence Spread Comparison at k = {k}")
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Plot 3: Execution time comparison
# ---------------------------------------------------------------------------
def plot_execution_time(df: pd.DataFrame, out_path: Optional[str] = None) -> plt.Figure:
    """Total execution time per algorithm (log scale: greedy dominates)."""
    times = (df.groupby("algorithm")["total_time_s"].sum()
             .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [ALGO_COLORS.get(a, "#888888") for a in times.index]
    bars = ax.bar(times.index.str.capitalize(), times.values, color=colors, alpha=0.9)
    ax.bar_label(bars, fmt="%.1fs", padding=3)
    ax.set_ylabel("Total execution time (seconds, all k)")
    ax.set_title("Algorithm Execution Time (seed selection + evaluation)")
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# IC round helpers (shared by the static plot and the dashboard animation)
# ---------------------------------------------------------------------------
def compute_frontiers(g: nx.DiGraph, seeds: Sequence[int], p: float,
                      rng_seed: int = 42) -> List[set]:
    """Run one IC simulation and return the activated set per round.

    ``frontiers[0]`` is the seed set; ``frontiers[r]`` holds nodes newly
    activated during propagation round r. Deterministic for a given
    ``rng_seed``.
    """
    sim = IndependentCascade(g)
    sim_rng = np.random.default_rng(rng_seed)
    frontiers: List[set] = [set(s for s in seeds if s in set(g.nodes()))]
    cur = list(frontiers[0])
    active_now = set(frontiers[0])
    while cur:
        nxt = set()
        for u in cur:
            for v in sim.adj[u]:
                if v not in active_now and sim_rng.random() < p:
                    nxt.add(int(v))
        if not nxt:
            break
        frontiers.append(nxt)
        active_now |= nxt
        cur = list(nxt)
    return frontiers


def plot_propagation_round(g: nx.DiGraph, frontiers: List[set], round_idx: int,
                           ax, pos=None, random_seed: int = 42) -> None:
    """Draw one propagation round: gray inactive, red seeds, green newly
    activated this round, light blue activated earlier."""
    if pos is None:
        pos = nx.spring_layout(g, seed=random_seed)
    newly = frontiers[min(round_idx, len(frontiers) - 1)]
    earlier = (set().union(*frontiers[:max(round_idx, 1)]) - newly
               if round_idx > 0 else set())
    colors = []
    for v in g.nodes():
        if v in newly:
            colors.append("#e15759" if round_idx == 0 else "#2ca02c")
        elif v in earlier:
            colors.append("#aec7e8")
        else:
            colors.append("#d9d9d9")
    nx.draw_networkx_nodes(g, pos, node_color=colors, node_size=260, ax=ax,
                           edgecolors="white", linewidths=0.6)
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#bbbbbb", width=0.8,
                           arrows=g.is_directed(), arrowsize=8)
    ax.set_title("Round 0 (seeds)" if round_idx == 0
                 else f"Round {round_idx}: +{len(newly)} new")
    ax.axis("off")


# ---------------------------------------------------------------------------
# Plot 4: IC propagation visualization (round by round)
# ---------------------------------------------------------------------------
def plot_ic_propagation(
    g: nx.DiGraph,
    seeds: Sequence[int],
    p: float,
    out_path: Optional[str] = None,
    random_seed: int = 42,
    sample_size: int = 45,
    rng_seed: Optional[int] = None,
) -> plt.Figure:
    """Visualize a single IC simulation on a small sample of ``g``.

    Colors: gray = inactive, red = initial seeds, light blue = activated in
    an earlier round, green = newly activated in the current round.
    """
    rng = np.random.default_rng(random_seed)
    if g.number_of_nodes() > sample_size:
        nodes = sample_random_walk(g, sample_size, rng)
        sub = g.subgraph(nodes).copy()
        sub = relabel_compact(sub)               # IC needs 0..n-1 ids
        node_map = sub.graph.get("node_map", {})  # new -> original (working) id
        rev = {orig: new for new, orig in node_map.items()}
        seeds = [rev[s] for s in seeds if s in rev]
        g = sub
    g = g.copy()
    frontiers = compute_frontiers(g, seeds, p,
                                  rng_seed if rng_seed is not None else random_seed)
    total_rounds = max(len(frontiers) - 1, 0)
    display_rounds = min(total_rounds, 5)
    cols = display_rounds + 1                         # + the seeding round
    fig, axes = plt.subplots(1, cols, figsize=(3.3 * cols, 3.4))
    if cols == 1:
        axes = [axes]
    pos = nx.spring_layout(g, seed=random_seed)
    for ax, r in zip(axes, range(cols)):
        plot_propagation_round(g, frontiers, r, ax, pos=pos)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d9d9d9",
                   markersize=9, label="Inactive"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#e15759",
                   markersize=9, label="Initial seed"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c",
                   markersize=9, label="Newly activated"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#aec7e8",
                   markersize=9, label="Activated earlier"),
    ]
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                    fontsize=9, frameon=True)
    activated = sum(len(f) for f in frontiers)
    fig.suptitle(f"IC propagation (p={p:g}, seeds={len(frontiers[0])}, "
                 f"{activated}/{g.number_of_nodes()} activated, "
                 f"{total_rounds} rounds)", y=1.02)
    fig.tight_layout()
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Plot 5: Greedy marginal gains
# ---------------------------------------------------------------------------
def plot_greedy_marginal_gain(gains: Sequence[float],
                              out_path: Optional[str] = None,
                              k: Optional[int] = None) -> plt.Figure:
    """Marginal gain earned at each greedy seed-selection iteration."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = np.arange(1, len(gains) + 1)
    ax.bar(xs, gains, color="#e15759", alpha=0.85, edgecolor="white")
    ax.plot(xs, gains, "o-", color="#8c564b", linewidth=1.4)
    ax.set_xlabel("Greedy iteration (seed added)")
    ax.set_ylabel("Marginal gain $MG(v \\mid S)$ = spread gain (MC mean)")
    ax.set_title(f"Greedy Marginal Gain per Iteration" + (f" (k = {k})" if k else ""))
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.3)
    for x, y in zip(xs, gains):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=8)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Auxiliary: dataset overview (for the dashboard)
# ---------------------------------------------------------------------------
def plot_graph_overview(g: nx.DiGraph, ax, max_nodes: int = 150,
                        random_seed: int = 42) -> None:
    """Lightweight graph drawing for the dashboard (bounded node count)."""
    if g.number_of_nodes() > max_nodes:
        rng = np.random.default_rng(random_seed)
        nodes = sample_random_walk(g, max_nodes, rng)
        g = g.subgraph(nodes).copy()
    pos = nx.spring_layout(g, seed=random_seed, k=0.6)
    sizes = [40 + 8 * d for _, d in g.degree()]
    nx.draw_networkx_nodes(g, pos, node_size=sizes, node_color="#4e79a7",
                           alpha=0.85, edgecolors="white", linewidths=0.5, ax=ax)
    nx.draw_networkx_edges(g, pos, edge_color="#bbbbbb", width=0.5, ax=ax,
                           alpha=0.6, arrows=g.is_directed(), arrowsize=6)
    ax.set_title(f"Graph view ({g.number_of_nodes()} nodes shown"
                 + (", sampled" if g.number_of_nodes() < 1000 else "") + ")")
    ax.axis("off")


def generate_all_plots(
    df: pd.DataFrame,
    bar_k: int,
    wg: nx.DiGraph,
    seeds_at_bar_k: List[int],
    p: float,
    greedy_gains: Optional[List[float]],
    out_dir: Path = FIGURES_DIR,
) -> Dict[str, Path]:
    """Generate and save all five mandatory figures; return saved paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    saved["spread_vs_k"] = plot_spread_vs_k(df, out_dir / "01_spread_vs_k.png")
    saved["spread_bar"] = plot_spread_bar(df, bar_k, out_dir / "02_spread_bar.png")
    saved["execution_time"] = plot_execution_time(df, out_dir / "03_execution_time.png")
    saved["propagation"] = plot_ic_propagation(wg, seeds_at_bar_k, p,
                                               out_dir / "04_propagation.png")
    if greedy_gains:
        saved["greedy_gains"] = plot_greedy_marginal_gain(
            greedy_gains, out_dir / "05_greedy_marginal_gain.png",
            k=len(greedy_gains))
    return saved
