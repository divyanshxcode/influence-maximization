"""Evaluation metrics for seed sets under the IC model."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .ic_model import IndependentCascade


def evaluate_seed_set(
    simulator: IndependentCascade,
    seeds: Sequence[int],
    p: float,
    num_simulations: int,
    rng: np.random.Generator,
) -> Dict:
    """Monte Carlo evaluation of one seed set.

    Returns mean / std / min / max spread. The mean is the expected spread
    E[|Activated(S)|] = (1/R) * sum over R simulations.

    ``rng`` is shared across evaluations so all algorithms are scored with
    the same random stream (common random numbers -> fairer comparison).
    """
    return simulator.monte_carlo(seeds, p, num_simulations, rng)
