"""Experiment runner: orchestrates datasets, seed selection and evaluation.

Fairness guarantees
-------------------
* ALL algorithms run on the SAME working graph (full graph or the same
  sampled subgraph) and the same activation probability, and are evaluated
  with the SAME Monte Carlo count.
* At each seed budget ``k``, every algorithm is evaluated with an RNG
  derived from the same master stream (common random numbers), removing
  sampling luck from the comparison.
* Greedy always runs on the working graph; if that graph is a sampled
  subgraph the results are explicitly tagged ``graph_mode="subgraph"`` so
  they are never presented as full-dataset numbers.
* Nothing is hardcoded: every number below comes from actual simulations.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd

from config import RESULTS_DIR, Settings, default_settings
from src.data_loader import graph_stats, load_graph
from src.ic_model import IndependentCascade
from src.preprocessing import working_graph
from src.seed_selection import ALGORITHMS, SeedSetResult, greedy_selection, select_seeds

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, int, int], None]  # (message, algo_index, k_index)


@dataclass
class ExperimentResult:
    """Everything produced by one experiment run."""

    settings: Settings
    original_stats: Dict
    working_graph: nx.Graph
    results_df: pd.DataFrame
    seed_results: Dict[str, Dict[int, SeedSetResult]] = field(default_factory=dict)
    total_time: float = 0.0

    def save(self) -> Dict[str, str]:
        """Persist the results table as CSV and JSON; return file paths."""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        tag = self.settings.experiment_tag()
        csv_path = RESULTS_DIR / f"{tag}.csv"
        json_path = RESULTS_DIR / f"{tag}.json"
        self.results_df.to_csv(csv_path, index=False)

        payload = {
            "settings": {
                "dataset": self.settings.dataset,
                "activation_prob": self.settings.activation_prob,
                "seed_budgets": self.settings.seed_budgets,
                "mc_simulations": self.settings.mc_simulations,
                "greedy_mc_simulations": self.settings.greedy_mc_simulations,
                "subgraph_size": self.settings.subgraph_size,
                "use_subgraph": self.settings.use_subgraph,
                "random_seed": self.settings.random_seed,
                "degree_metric": self.settings.degree_metric,
                "pagerank_damping": self.settings.pagerank_damping,
            },
            "original_dataset_stats": self.original_stats,
            "working_graph": {
                "mode": "subgraph" if self.working_graph.graph.get("sampled") else "full",
                "n_nodes": self.working_graph.number_of_nodes(),
                "n_edges": self.working_graph.number_of_edges(),
                "directed": self.working_graph.graph.get("directed", True),
                "parent_size": self.working_graph.graph.get("parent_size", None),
            },
            "results": json.loads(self.results_df.to_json(orient="records")),
            "total_time_seconds": self.total_time,
        }
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return {"csv": str(csv_path), "json": str(json_path)}


def _node_label(g: nx.Graph, node: int) -> int:
    """Map a working-graph node id back to its original SNAP label."""
    node_map = g.graph.get("node_map")
    return node_map.get(node, node) if node_map else node


def _run_experiment(
    settings: Settings,
    graph: Optional[nx.Graph],
    progress: Optional[ProgressFn],
    algorithms: Optional[List[str]],
    greedy_once_for_sweep: bool,
) -> ExperimentResult:
    """Shared implementation behind :func:`run_experiment` and
    :func:`run_sweep`. ``greedy_once_for_sweep`` exploits that greedy
    selection is incremental: seeds for k are a prefix of seeds for k'>k
    with identical marginal gains, so a sweep computes greedy ONCE at
    max(k) and slices prefixes (per-k times are reported proportionally).
    """
    if settings is None:
        settings = default_settings()
    algorithms = algorithms or ALGORITHMS
    for a in algorithms:
        if a not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm '{a}'. Options: {ALGORITHMS}")

    t0 = time.perf_counter()

    # -- dataset -----------------------------------------------------------
    if graph is None:
        graph = load_graph(settings.dataset)
    original_stats = graph_stats(graph)
    if progress:
        progress(f"Loaded {settings.dataset}: {original_stats['n_nodes']} nodes, "
                 f"{original_stats['n_edges']} edges", 0, 0)
    logger.info("Original graph: %s", original_stats)

    # -- working graph -----------------------------------------------------
    wg = working_graph(graph, settings.subgraph_size, settings.use_subgraph,
                       settings.random_seed)
    sampled = bool(wg.graph.get("sampled"))
    if sampled and "greedy" in algorithms:
        if wg.number_of_nodes() > settings.max_subgraph_for_greedy_warning:
            logger.warning(
                "Greedy on a %d-node graph: expect a long run (~%d MC sims per "
                "candidate per iteration). Consider a smaller subgraph.",
                wg.number_of_nodes(), settings.greedy_mc_simulations,
            )
    if not sampled and wg.number_of_nodes() > settings.max_subgraph_for_greedy_warning \
            and "greedy" in algorithms:
        logger.warning(
            "Greedy on the FULL %d-node graph will be extremely slow. Use "
            "use_subgraph=True for the greedy demonstration.",
            wg.number_of_nodes(),
        )

    simulator = IndependentCascade(wg)
    master_rng = np.random.default_rng(settings.random_seed)

    # -- per (k) evaluation stream: common random numbers ------------------
    eval_seed_cache: Dict[int, int] = {}
    for k in settings.seed_budgets:
        eval_seed_cache[k] = int(master_rng.integers(0, 2**31 - 1))

    rows: List[Dict] = []
    seed_results: Dict[str, Dict[int, SeedSetResult]] = {a: {} for a in algorithms}

    greedy_progress_counter = {"iter": 0}
    current_k = {"value": None}

    def _greedy_progress(iteration, candidates, gain, node, elapsed):
        greedy_progress_counter["iter"] = iteration
        kk = current_k["value"]
        if progress:
            progress(f"greedy: picked seed {iteration}/{kk} "
                     f"(node {_node_label(wg, node)}, gain {gain:.2f}, "
                     f"{elapsed:.1f}s)", -1, -1)
        else:
            logger.info("  greedy iter %d/%d: node %s gain %.3f (%.1fs)",
                        iteration, kk, _node_label(wg, node), gain, elapsed)

    # Precompute greedy once at max budget when sweeping.
    greedy_full: Optional[SeedSetResult] = None
    greedy_max_k = max(settings.seed_budgets) if settings.seed_budgets else 0
    if greedy_once_for_sweep and "greedy" in algorithms:
        current_k["value"] = greedy_max_k
        if progress:
            progress(f"greedy: selecting {greedy_max_k} seeds incrementally "
                     "(single run reused for all k)...", 0, 0)
        greedy_full = greedy_selection(
            wg, greedy_max_k, settings.activation_prob,
            settings.greedy_mc_simulations,
            np.random.default_rng(settings.random_seed), simulator,
            progress=_greedy_progress,
        )

    for k in settings.seed_budgets:
        current_k["value"] = k
        eval_rng = np.random.default_rng(eval_seed_cache[k])
        for algo in algorithms:
            t_selection = time.perf_counter()
            if progress:
                progress(f"{algo} (k={k}): selecting seeds...", 0, k)
            sel_rng = master_rng if algo == "random" else np.random.default_rng(
                settings.random_seed)
            if greedy_once_for_sweep and algo == "greedy":
                # prefix slice: identical seeds/gains to a fresh run at this k
                seeds = greedy_full.seeds[:k]
                gains = greedy_full.marginal_gains[:k]
                result = SeedSetResult(
                    strategy="greedy", seeds=seeds,
                    selection_time=greedy_full.selection_time * (k / greedy_max_k),
                    marginal_gains=gains,
                    details={**greedy_full.details,
                             "prefix_of_sweep": True, "sweep_max_k": greedy_max_k},
                )
            else:
                result = select_seeds(
                    strategy=algo, g=wg, k=k, p=settings.activation_prob,
                    mc_simulations=settings.greedy_mc_simulations, rng=sel_rng,
                    simulator=simulator, degree_metric=settings.degree_metric,
                    pagerank_damping=settings.pagerank_damping,
                    progress=_greedy_progress if algo == "greedy" else None,
                )
            t_selection = time.perf_counter() - t_selection

            if progress:
                progress(f"{algo} (k={k}): evaluating with "
                         f"{settings.mc_simulations} MC sims...", 0, k)
            t_eval = time.perf_counter()
            mc = simulator.monte_carlo(result.seeds, settings.activation_prob,
                                       settings.mc_simulations, eval_rng)
            t_eval = time.perf_counter() - t_eval

            seed_results[algo][k] = result
            rows.append({
                "algorithm": algo,
                "dataset": settings.dataset,
                "directed": wg.graph.get("directed", True),
                "graph_mode": "subgraph" if sampled else "full",
                "graph_nodes": wg.number_of_nodes(),
                "k": k,
                "seeds_working_ids": [int(s) for s in result.seeds],
                "seeds_original_ids": [_node_label(wg, s) for s in result.seeds],
                "mean_spread": mc["mean"],
                "std_spread": mc["std"],
                "min_spread": mc["min"],
                "max_spread": mc["max"],
                "selection_time_s": round(t_selection, 4),
                "evaluation_time_s": round(t_eval, 4),
                "total_time_s": round(t_selection + t_eval, 4),
                "mc_simulations": settings.mc_simulations,
            })
            logger.info(
                "[%s k=%d] mean spread %.2f (std %.2f) | selection %.2fs "
                "| eval %.2fs", algo, k, mc["mean"], mc["std"], t_selection, t_eval)

    results_df = pd.DataFrame(rows)
    total_time = time.perf_counter() - t0
    logger.info("Experiment finished in %.1f s", total_time)

    return ExperimentResult(
        settings=settings,
        original_stats=original_stats,
        working_graph=wg,
        results_df=results_df,
        seed_results=seed_results,
        total_time=total_time,
    )


def run_experiment(
    settings: Optional[Settings] = None,
    graph: Optional[nx.Graph] = None,
    progress: Optional[ProgressFn] = None,
    algorithms: Optional[List[str]] = None,
) -> ExperimentResult:
    """Run the full evaluation pipeline for all algorithms and seed budgets.

    Every algorithm is selected and evaluated independently at each budget
    (greedy re-runs per k). Results are identical to :func:`run_sweep` but
    slower; use this when you want per-k greedy timing.
    """
    return _run_experiment(settings, graph, progress, algorithms, False)


def run_sweep(
    settings: Optional[Settings] = None,
    graph: Optional[nx.Graph] = None,
    progress: Optional[ProgressFn] = None,
    algorithms: Optional[List[str]] = None,
) -> ExperimentResult:
    """Like :func:`run_experiment`, but greedy selection runs once at the
    largest budget and is sliced per k (identical seed sets & gains).
    """
    return _run_experiment(settings, graph, progress, algorithms, True)
