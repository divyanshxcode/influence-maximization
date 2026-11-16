"""Central configuration for the Influence Maximization project.

Every important parameter lives here so experiments stay reproducible and
configurable from one place. All values can be overridden from the CLI
(``python main.py``) or the Streamlit dashboard.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Paths (relative to the project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR = OUTPUT_DIR / "results"

# ---------------------------------------------------------------------------
# SNAP dataset registry
# ---------------------------------------------------------------------------
# directed: whether the network is directed. ca-HepTh is a co-authorship
# network and is treated as undirected (downstream code stores undirected
# graphs as directed graphs with arcs in BOTH directions so the IC simulator
# has one code path).
DATASETS: dict = {
    "wiki-vote": {
        "url": "https://snap.stanford.edu/data/wiki-Vote.txt.gz",
        "gz_filename": "wiki-Vote.txt.gz",
        "directed": True,
        "description": "Wikipedia voting network (users vote on each other).",
    },
    "ca-hepth": {
        "url": "https://snap.stanford.edu/data/ca-HepTh.txt.gz",
        "gz_filename": "ca-HepTh.txt.gz",
        "directed": False,
        "description": "High-energy physics theory co-authorship network.",
    },
}


@dataclass
class Settings:
    """All tunable parameters of the pipeline.

    Attributes
    ----------
    dataset:
        Name of the SNAP dataset: "wiki-vote" or "ca-hepth".
    activation_prob:
        Edge activation probability p of the Independent Cascade model.
    seed_budgets:
        List of seed-set sizes k to evaluate.
    mc_simulations:
        Number of Monte Carlo simulations for the *final* evaluation of a
        seed set (default 1,000 per the project spec).
    greedy_mc_simulations:
        Number of Monte Carlo simulations used *inside* greedy seed
        selection (lower than ``mc_simulations``; 100-200 is typical).
    subgraph_size:
        Size of the sampled subgraph used for computationally expensive
        experiments (greedy). Only used when ``use_subgraph`` is True.
    use_subgraph:
        If True, ALL algorithms are evaluated on the same sampled subgraph
        so every result is directly comparable. If False, algorithms run on
        the full graph (greedy may be extremely slow on large graphs).
    random_seed:
        Master random seed for reproducible sampling, selection and
        evaluation.
    degree_metric:
        Degree variant for the degree-centrality heuristic:
        "in", "out" or "total".
    pagerank_damping:
        Damping factor for PageRank (default 0.85).
    max_subgraph_for_greedy_warning:
        Above this many nodes a warning is printed before greedy runs.
    """

    dataset: str = "wiki-vote"
    activation_prob: float = 0.1
    seed_budgets: List[int] = field(default_factory=lambda: [5, 10, 15, 20, 25, 30])
    mc_simulations: int = 1000
    greedy_mc_simulations: int = 100
    subgraph_size: int = 400
    use_subgraph: bool = True
    random_seed: int = 42
    degree_metric: str = "out"
    pagerank_damping: float = 0.85
    max_subgraph_for_greedy_warning: int = 2000

    def __post_init__(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(
                f"Unknown dataset '{self.dataset}'. Choose from {sorted(DATASETS)}."
            )
        if self.degree_metric not in ("in", "out", "total"):
            raise ValueError("degree_metric must be one of 'in', 'out', 'total'.")
        if self.activation_prob < 0 or self.activation_prob > 1:
            raise ValueError("activation_prob must be in [0, 1].")
        if self.subgraph_size < 2:
            raise ValueError("subgraph_size must be >= 2.")

    def dataset_url(self) -> str:
        return DATASETS[self.dataset]["url"]

    def dataset_directed(self) -> bool:
        return DATASETS[self.dataset]["directed"]

    def dataset_description(self) -> str:
        return DATASETS[self.dataset]["description"]

    def experiment_tag(self) -> str:
        budgets = "-".join(str(k) for k in self.seed_budgets)
        return (
            f"{self.dataset}_k{self.seed_budgets[0]}-{self.seed_budgets[-1]}"
            f"_p{self.activation_prob:g}"
            f"_mc{self.mc_simulations}"
            f"_sub{self.subgraph_size if self.use_subgraph else 'full'}"
        )


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------
def default_settings(**overrides) -> Settings:
    return Settings(**overrides)


def small_fast_settings(**overrides) -> Settings:
    """A settings variant tuned for quick sanity runs / CI."""
    base = dict(
        seed_budgets=[5, 10],
        mc_simulations=50,
        greedy_mc_simulations=20,
        subgraph_size=120,
    )
    base.update(overrides)
    return Settings(**base)
