"""Command-line entry point for the Phase 1 influence-maximization demo.

Examples
--------
    python main.py                                   # defaults (wiki-vote, subgraph 400)
    python main.py --dataset ca-hepth --p 0.05
    python main.py --k 5 10 15 --mc-simulations 200
    python main.py --full-graph --k 5              # scalable algos only, full dataset
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

import config
from src import visualization as viz
from src.data_loader import DownloadError, graph_stats, load_graph
from src.experiment import run_experiment
from src.seed_selection import ALGORITHMS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def build_parser() -> argparse.ArgumentParser:
    defaults = config.default_settings()
    p = argparse.ArgumentParser(description="Influence Maximization - Phase 1 baseline")
    p.add_argument("--dataset", choices=sorted(config.DATASETS), default=defaults.dataset)
    p.add_argument("--p", dest="activation_prob", type=float,
                   default=defaults.activation_prob, help="IC activation probability")
    p.add_argument("--k", dest="seed_budgets", type=int, nargs="+",
                   default=defaults.seed_budgets, help="seed budgets")
    p.add_argument("--mc-simulations", type=int, default=defaults.mc_simulations,
                   help="final evaluation MC count")
    p.add_argument("--greedy-mc", dest="greedy_mc_simulations", type=int,
                   default=defaults.greedy_mc_simulations,
                   help="MC count inside greedy selection")
    p.add_argument("--subgraph-size", type=int, default=defaults.subgraph_size)
    p.add_argument("--seed", dest="random_seed", type=int, default=defaults.random_seed)
    p.add_argument("--degree-metric", choices=["in", "out", "total"],
                   default=defaults.degree_metric)
    p.add_argument("--damping", type=float, default=defaults.pagerank_damping)
    p.add_argument("--full-graph", action="store_true",
                   help="run on the complete dataset (greedy becomes very slow)")
    p.add_argument("--algos", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    p.add_argument("--bar-k", type=int, default=None,
                   help="seed budget used in the bar-chart figure (default: middle k)")
    p.add_argument("--no-plots", action="store_true", help="skip figure generation")
    return p


def _print_stats(stats: dict) -> None:
    print("\n=== Dataset statistics ===")
    for key, value in stats.items():
        print(f"  {key:24s}: {value}")


def _print_summary(df: pd.DataFrame, mc: int) -> None:
    print("\n=== Average influence spread (MC mean) ===")
    pivot = df.pivot_table(index="k", columns="algorithm", values="mean_spread",
                           aggfunc="first")
    pivot = pivot[ALGORITHMS]
    print(pivot.round(2).to_string())
    print(f"\nAll numbers come from actual IC simulations (MC={mc}).")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    budgets = list(dict.fromkeys(args.seed_budgets))  # keep order, dedupe
    budgets.sort()
    settings = config.default_settings(
        dataset=args.dataset,
        activation_prob=args.activation_prob,
        seed_budgets=budgets,
        mc_simulations=args.mc_simulations,
        greedy_mc_simulations=args.greedy_mc_simulations,
        subgraph_size=args.subgraph_size,
        use_subgraph=not args.full_graph,
        random_seed=args.random_seed,
        degree_metric=args.degree_metric,
        pagerank_damping=args.damping,
    )

    # Dataset availability check first (exits with a clear message on failure)
    try:
        graph = load_graph(settings.dataset)
    except DownloadError as exc:
        print(f"\n[error] {exc}", file=sys.stderr)
        return 1

    print(f"\nProject: Dynamic Influence Maximization (Phase 1 baseline)")
    print(f"Dataset : {settings.dataset} "
          f"({settings.dataset_description()})")
    _print_stats(graph_stats(graph))

    bar_k = args.bar_k if args.bar_k is not None else budgets[len(budgets) // 2]
    if bar_k not in budgets:
        logger.warning("--bar-k %d not in budgets; using %d", bar_k, budgets[-1])
        bar_k = budgets[-1]

    result = run_experiment(settings=settings, graph=graph, algorithms=args.algos)

    _print_summary(result.results_df, settings.mc_simulations)
    paths = result.save()
    print(f"\nResults written to:\n  {paths['csv']}\n  {paths['json']}")

    if args.no_plots:
        print("Figures skipped (--no-plots).")
    else:
        # Figure 4 uses greedy seeds at the bar-chart budget when available.
        greedy_seeds = result.seed_results.get("greedy", {}).get(bar_k)
        if greedy_seeds is None:
            greedy_seeds = result.seed_results.get("pagerank", {}).get(bar_k)
        if greedy_seeds is None:
            greedy_seeds = result.seed_results.get(args.algos[0], {}).get(bar_k)
        seed_list = greedy_seeds.seeds if greedy_seeds else []
        gains = []
        if "greedy" in result.seed_results and bar_k in result.seed_results["greedy"]:
            gains = result.seed_results["greedy"][bar_k].marginal_gains or []
        saved = viz.generate_all_plots(
            df=result.results_df,
            bar_k=bar_k,
            wg=result.working_graph,
            seeds_at_bar_k=seed_list,
            p=settings.activation_prob,
            greedy_gains=gains,
        )
        print("\nFigures saved:")
        for name, path in saved.items():
            print(f"  {name:16s}: {path}")

    print(f"\nTotal experiment time: {result.total_time:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
