import unittest

import networkx as nx
import numpy as np
import torch

from src.baselines import celf_seeds
from src.ic_simulator import FastICGraph, FastLTGraph
from src.live_edges import paired_spreads
from src.models import GLIEEstimator, graph_to_tensor_data, neural_adaptive_select


class DiffusionChecks(unittest.TestCase):
    def setUp(self):
        self.graph = nx.DiGraph()
        self.graph.add_weighted_edges_from([(0, 2, 0.5), (1, 2, 0.5), (2, 3, 1.0)])
        self.graph.add_node(4)

    def test_ic_and_lt_shared_worlds(self):
        for simulator, expected in [(FastICGraph, 3.5), (FastLTGraph, 4.0)]:
            sim = simulator(self.graph)
            means = paired_spreads(sim, [[0, 1], [1, 0], []], 1500, 17)
            self.assertAlmostEqual(means[0], expected, delta=0.09)
            self.assertEqual(means[0], means[1])
            self.assertEqual(means[2], 0)
            self.assertEqual(sim.simulate_once([0], np.random.default_rng(4)),
                             sim.simulate_once([0, 0], np.random.default_rng(4)))

    def test_lazy_greedy_matches_exhaustive_fixed_world_greedy(self):
        for simulator in [FastICGraph, FastLTGraph]:
            sim = simulator(self.graph)
            chosen = []
            for _ in range(3):
                candidates = sorted(set(self.graph) - set(chosen))
                gains = paired_spreads(sim, [chosen + [u] for u in candidates], 40, 7)
                chosen.append(candidates[int(np.argmax(gains))])
            result, _, _ = celf_seeds(self.graph, 3, mc_sims=40, seed=7, simulator=sim)
            self.assertEqual(result, chosen)

    def test_block_spread_matches_final_mask(self):
        model = GLIEEstimator(hidden_dim=8, num_layers=1)
        seeds, _, info = neural_adaptive_select(model, self.graph, 4, block_size=2)
        mask = torch.zeros(1, len(self.graph))
        mask[0, seeds] = 1
        self.assertEqual(len(set(seeds)), 4)
        self.assertAlmostEqual(info["predicted_spread"], model(graph_to_tensor_data(self.graph), mask).item())
        self.assertTrue(all(p.grad is None for p in model.parameters()))
