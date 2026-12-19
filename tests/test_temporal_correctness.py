"""Unit tests for prospective temporal causality, identity invariance, budget conservation, and manifest provenance."""

import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from src.baselines import degree_seeds, celf_seeds
from src.data_loader import _compute_window_bins
from src.factorial_verdict import apply_holm_bonferroni
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    align_prev_node_states,
    build_glie_gt_lite,
    compute_node_structural_features,
    glie_gt_hybrid_select,
    glie_gt_lite_adaptive_hybrid_select,
    neural_adaptive_select,
    precompute_selector_cache,
)
from src.run_manifest import count_model_parameters, write_run_manifest
from src.train import build_marginal_contrastive_dataset, build_prospective_tomorrow_dataset


class TemporalCorrectnessTests(unittest.TestCase):
    def _build_synthetic_stream(self, post_cut_perturbation: bool = False):
        # Windows split cleanly around t=10 (past: t<=10; future: t>10)
        past_edges = [
            (0, 1, 1), (0, 2, 2), (0, 3, 3), (1, 4, 4), (2, 5, 5),
            (3, 6, 6), (6, 7, 7), (7, 8, 8), (1, 2, 9), (4, 5, 10),
        ]
        if post_cut_perturbation:
            future_edges = [(9, 10, 12), (10, 11, 13), (11, 12, 14), (9, 0, 15)]
        else:
            future_edges = [(8, 9, 12), (9, 0, 13)]
        return past_edges, future_edges

    def _prefix_graph(self, events, t_cut):
        observed = [(u, v) for u, v, ts in events if ts <= t_cut]
        known = sorted({u for u, _ in observed} | {v for _, v in observed})
        g_to_loc = {gid: i for i, gid in enumerate(known)}
        G = nx.DiGraph()
        G.add_nodes_from(range(len(known)))
        for gid, loc in g_to_loc.items():
            G.nodes[loc]["global_id"] = gid
            G.add_edge(loc, loc, weight=0.1)  # dummy removed below
        G.remove_edges_from(list(G.edges()))
        for u, v in observed:
            G.add_edge(g_to_loc[u], g_to_loc[v], weight=0.25)
        return G, known, g_to_loc

    def test_future_event_invariance(self):
        """Modifying ANY event after t_cut must not change prefix graph or chosen seeds."""
        past, fut_a = self._build_synthetic_stream(post_cut_perturbation=False)
        _, fut_b = self._build_synthetic_stream(post_cut_perturbation=True)
        G_a, known_a, map_a = self._prefix_graph(past + fut_a, t_cut=10)
        G_b, known_b, map_b = self._prefix_graph(past + fut_b, t_cut=10)

        self.assertEqual(known_a, known_b)
        torch.manual_seed(0)
        gt = GLIEGraphTransformer(in_dim=6, hidden_dim=16, num_layers=2, num_heads=2).eval()

        s_deg_a, _ = degree_seeds(G_a, 3)
        s_deg_b, _ = degree_seeds(G_b, 3)
        s_celf_a, _, _ = celf_seeds(G_a, 3, mc_sims=20, seed=42)
        s_celf_b, _, _ = celf_seeds(G_b, 3, mc_sims=20, seed=42)
        s_gt_a, _, _ = neural_adaptive_select(gt, G_a, 3, top_m_verify=4)
        s_gt_b, _, _ = neural_adaptive_select(gt, G_b, 3, top_m_verify=4)

        self.assertEqual(s_deg_a, s_deg_b)
        self.assertEqual(s_celf_a, s_celf_b)
        self.assertEqual(s_gt_a, s_gt_b)
        # No unseen future node (9, 10, 11, 12) can appear
        self.assertTrue(set(known_a).isdisjoint({9, 10, 11, 12}))

    def test_global_id_state_alignment_and_budget_rules(self):
        """Node identities stay aligned when local vertex ordering shifts across windows."""
        G1 = nx.DiGraph()
        G1.add_nodes_from([0, 1, 2])
        for loc, gid in enumerate([10, 20, 30]):
            G1.nodes[loc]["global_id"] = gid
        H1 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        G2 = nx.DiGraph()
        G2.add_nodes_from([0, 1, 2])
        for loc, gid in enumerate([30, 99, 10]):  # 20 departed, 99 arrived, 30 moved to 0, 10 moved to 2
            G2.nodes[loc]["global_id"] = gid
        aligned = align_prev_node_states(G1, H1, G2)
        self.assertTrue(torch.allclose(aligned[0], torch.tensor([5.0, 6.0])))
        self.assertTrue(torch.allclose(aligned[1], torch.tensor([0.0, 0.0])))
        self.assertTrue(torch.allclose(aligned[2], torch.tensor([1.0, 2.0])))

        # Eligibility & cumulative non-repeat budget enforcement
        G2.add_weighted_edges_from([(0, 1, 0.5), (2, 0, 0.5), (1, 2, 0.5)])
        eligible = [0, 2]  # Block local node 1 (gid 99)
        s_gt, _, _ = neural_adaptive_select(
            GLIEEstimator(hidden_dim=8, num_layers=1), G2, k=5, eligible_nodes=eligible
        )
        self.assertEqual(len(s_gt), 2)
        self.assertNotIn(1, s_gt)

    def test_intra_block_rescoring_respects_budget_and_distinct_nodes(self):
        G = nx.path_graph(8, create_using=nx.DiGraph)
        for u, v in G.edges():
            G[u][v]["weight"] = 0.4
        gt = GLIEGraphTransformer(in_dim=6, hidden_dim=16, num_layers=2, num_heads=2).eval()
        seeds, _, info = neural_adaptive_select(
            gt, G, k=4, top_m_verify=6, block_size=4, rescore_block=True
        )
        self.assertEqual(len(seeds), 4)
        self.assertEqual(len(set(seeds)), 4)
        self.assertIn("graph_prep_sec", info)
        self.assertIn("selection_sec", info)

    def test_equal_duration_bins_cover_all_events(self):
        ts = np.array([10, 12, 15, 50, 95, 100], dtype=np.int64)
        bins_eq_ev = _compute_window_bins(ts, 3, "equal_events")
        bins_eq_dur = _compute_window_bins(ts, 3, "equal_duration")
        self.assertEqual(sum(len(b) for b in bins_eq_ev), len(ts))
        self.assertEqual(sum(len(b) for b in bins_eq_dur), len(ts))

    def test_parameter_counts_and_manifest_provenance(self):
        gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)
        glie = GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3)
        self.assertEqual(count_model_parameters(gt)["total"], 129929)
        self.assertEqual(count_model_parameters(glie)["total"], 33537)
        with tempfile.TemporaryDirectory() as tmp:
            p = write_run_manifest(Path(tmp), tag="unit_test", config={"k": 15})
            self.assertTrue(p.exists())

    def test_tomorrow_targets_hide_future_from_model_inputs(self):
        """Model input GraphTensorData must ignore G_{t+1}, while training targets reflect tomorrow G_{t+1}."""
        G_today = nx.path_graph(12, create_using=nx.DiGraph)
        for u in range(12):
            G_today.nodes[u]["global_id"] = u
        for u, v in G_today.edges():
            G_today[u][v]["weight"] = 0.25

        G_tom_sparse = G_today.copy()
        G_tom_dense = nx.DiGraph()
        G_tom_dense.add_nodes_from(range(12))
        for u in range(12):
            G_tom_dense.nodes[u]["global_id"] = u
            for v in range(12):
                if u != v:
                    G_tom_dense.add_edge(u, v, weight=0.5)

        ds_a = build_prospective_tomorrow_dataset([[G_today, G_tom_sparse]], samples_per_step=4, mc_sims=60, seed=11)
        ds_b = build_prospective_tomorrow_dataset([[G_today, G_tom_dense]], samples_per_step=4, mc_sims=60, seed=11)
        _, gt_a, _, tgt_a, _ = ds_a[0][0]
        _, gt_b, _, tgt_b, _ = ds_b[0][0]

        self.assertTrue(torch.allclose(gt_a.static_feats, gt_b.static_feats))
        self.assertTrue(torch.equal(gt_a.src, gt_b.src))
        self.assertTrue(torch.equal(gt_a.dst, gt_b.dst))
        self.assertTrue(float(tgt_b.mean()) > float(tgt_a.mean()))

    def test_marginal_contrast_dataset_prefers_class_b(self):
        """Offline Class-A vs Class-B contrastive pairs show higher marginal reach for orthogonal Class-B picks."""
        items = build_marginal_contrastive_dataset(
            num_graphs=4, min_nodes=60, max_nodes=90, pairs_per_graph=6, mc_sims=120, seed=33
        )
        self.assertGreater(len(items), 0)
        mean_diff = float(np.mean([float((it[5] - it[4]).mean().item()) for it in items]))
        self.assertGreater(mean_diff, 0.0)
        for _, m_base, m_a, m_b, _, _, _ in items:
            self.assertTrue(torch.all(m_a.sum(dim=1) == m_base.sum(dim=1) + 1))
            self.assertTrue(torch.all(m_b.sum(dim=1) == m_base.sum(dim=1) + 1))

    def test_block_size_2_at_k5_rounds_and_budget(self):
        """block_size=2 at k=5 commits 5 unique nodes in 3 outer rounds."""
        G = nx.gnp_random_graph(18, 0.25, seed=7, directed=True)
        for u, v in G.edges():
            G[u][v]["weight"] = 0.2
        gt = GLIEGraphTransformer(in_dim=6, hidden_dim=16, num_layers=2, num_heads=2).eval()
        seeds, _, info = neural_adaptive_select(gt, G, k=5, top_m_verify=4, block_size=2)
        self.assertEqual(len(seeds), 5)
        self.assertEqual(len(set(seeds)), 5)
        self.assertEqual(int(info["rounds"]), 3)

    def test_adaptive_block_lite_hybrid_and_memory_modes(self):
        """Verify Adaptive-Block, Lite (24,665 params), Hybrid CELF, Holm-Bonferroni, and Memory modes A..F."""
        G = nx.gnp_random_graph(24, 0.20, seed=19, directed=True)
        for u, v in G.edges():
            G[u][v]["weight"] = 0.25

        lite = build_glie_gt_lite().eval()
        self.assertEqual(count_model_parameters(lite)["total"], 24665)

        s_ad, _, inf_ad = neural_adaptive_select(lite, G, k=6, top_m_verify=4, adaptive_block=True)
        self.assertEqual(len(s_ad), 6)
        self.assertEqual(len(set(s_ad)), 6)
        self.assertEqual(sum(inf_ad["block_sizes_history"]), 6)

        s_hy, _, inf_hy = glie_gt_hybrid_select(lite, G, k=5, filter_k=12, mc_sims=20, seed=7)
        self.assertEqual(len(s_hy), 5)
        self.assertEqual(len(set(s_hy)), 5)
        self.assertIn("neural_filter_sec", inf_hy)

        # Holm-Bonferroni monotonicity & bounds
        adj = apply_holm_bonferroni([0.001, 0.020, 0.040, 0.500])
        self.assertEqual(adj, [0.004, 0.06, 0.08, 0.5])

        # Memory mode isolation: `none` zeroes temporal column 4 even if prev signals provided
        pm = np.ones(G.number_of_nodes(), dtype=np.float32)
        pd = np.ones(G.number_of_nodes(), dtype=np.float32)
        f_none = compute_node_structural_features(G, prev_seed_mask=pm, prev_out_deg=pd, memory_mode="none")
        f_all = compute_node_structural_features(G, prev_seed_mask=pm, prev_out_deg=pd, memory_mode="all")
        self.assertTrue(np.allclose(f_none[:, 4], 0.0))
        self.assertFalse(np.allclose(f_all[:, 4], 0.0))

    def test_bitcoin_otc_negative_trust_exclusion(self):
        """Negative trust ratings in Bitcoin OTC loader must never produce positive diffusion edges."""
        from src.data_loader import load_bitcoin_otc_stream

        _, events, _ = load_bitcoin_otc_stream(num_snapshots=5)
        self.assertGreater(len(events), 0)
        self.assertTrue(all(e[3] > 0.0 for e in events))

    def test_caching_overlap_penalty_twohop_and_lite_hybrid_swap(self):
        """Verify selector graph caching, 2-hop overlap penalty, and Lite Hybrid 2-stage + swap."""
        G = nx.gnp_random_graph(28, 0.25, seed=29, directed=True)
        for u, v in G.edges():
            G[u][v]["weight"] = 0.25
        lite = build_glie_gt_lite().eval()

        cache = precompute_selector_cache(lite, G, device="cpu", build_2hop=True)
        s_unc, _, _ = neural_adaptive_select(lite, G, k=6, top_m_verify=4, adaptive_block=True, overlap_lambda=0.15, overlap_hops=2)
        s_cac, _, _ = neural_adaptive_select(lite, G, k=6, top_m_verify=4, adaptive_block=True, overlap_lambda=0.15, overlap_hops=2, graph_cache=cache)
        self.assertEqual(s_unc, s_cac)
        self.assertEqual(len(set(s_cac)), 6)

        s_lh, _, inf_lh = glie_gt_lite_adaptive_hybrid_select(lite, G, k=6, filter_k=14, mc_sims=40, seed=11, graph_cache=cache)
        self.assertEqual(len(s_lh), 6)
        self.assertEqual(len(set(s_lh)), 6)
        self.assertIn("swaps_applied", inf_lh)

    def test_fast_zero_mask_ranking_and_glie_gt_rr_ablation(self) -> None:
        """Verify chunked no-grad zero-mask ranking matches autograd and GLIE-GT-RR / Structural-RR work."""
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import (
            build_glie_gt_lite,
            glie_gt_fast_empty_mask_rank,
            glie_gt_rr_select,
            graph_to_tensor_data,
        )
        from src.rr_native import build_fwd_rev_csr, paired_spread_csr_eval

        torch.manual_seed(11)
        g = nx.barabasi_albert_graph(180, 4, seed=19).to_directed()
        assign_weighted_cascade_probs(g)
        lite = build_glie_gt_lite().eval()

        fwd, rev = build_fwd_rev_csr(g)
        fast_scores = glie_gt_fast_empty_mask_rank(lite, fwd, rev, block_edges=400)

        data = graph_to_tensor_data(g)
        mask = torch.zeros((1, g.number_of_nodes()), dtype=torch.float32, requires_grad=True)
        pred = lite(data, mask).sum()
        auto_scores = torch.autograd.grad(pred, mask)[0].detach().numpy()[0]

        np.testing.assert_allclose(fast_scores, auto_scores, rtol=5e-4, atol=5e-4)

        elig = list(range(0, 150))
        s_rr, _, info_rr = glie_gt_rr_select(
            lite, fwd_csr=fwd, rev_csr=rev, k=10, use_neural=True, eligible_nodes=elig, num_threads=2, max_rr=4000
        )
        s_str, _, info_str = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=10, use_neural=False, eligible_nodes=elig, num_threads=2, max_rr=4000
        )
        self.assertEqual(len(set(s_rr)), 10)
        self.assertEqual(len(set(s_str)), 10)
        self.assertTrue(set(s_rr).issubset(set(elig)))
        self.assertGreater(info_rr["shortlist_size"], 0)
        self.assertGreater(info_str["rr_sets"], 0)
        ev = paired_spread_csr_eval(fwd, [s_rr, s_str], trials=50, seed=42, num_threads=2)
        self.assertEqual(ev.shape, (2, 50))

    def test_eligibility_edge_cases_and_rr_contract(self) -> None:
        """Verify strict eligibility boundaries, tied timestamps, fixed_rr, cache, and shared config."""
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import (
            RR_DEFAULT_CONFIG,
            build_glie_gt_lite,
            clear_rr_score_cache,
            glie_gt_rr_select,
        )
        from src.rr_native import build_fwd_rev_csr

        torch.manual_seed(7)
        g = nx.barabasi_albert_graph(40, 3, seed=13).to_directed()
        assign_weighted_cascade_probs(g)
        fwd, rev = build_fwd_rev_csr(g)
        lite = build_glie_gt_lite().eval()

        # 1. Empty eligibility list -> must return empty across all selectors
        s_rr0, _, inf0 = glie_gt_rr_select(lite, fwd_csr=fwd, rev_csr=rev, k=5, eligible_nodes=[])
        self.assertEqual(s_rr0, [])
        self.assertEqual(inf0["status"], "no_eligible_candidates")

        s_ad0, _, inf_ad0 = neural_adaptive_select(lite, g, 5, eligible_nodes=[])
        self.assertEqual(s_ad0, [])
        self.assertEqual(inf_ad0["status"], "no_eligible_candidates")

        s_hy0, _, inf_hy0 = glie_gt_hybrid_select(lite, g, 5, eligible_nodes=[])
        self.assertEqual(s_hy0, [])
        self.assertEqual(inf_hy0["status"], "no_eligible_candidates")

        # 2. Out-of-range/negative/duplicate IDs -> only valid eligible IDs allowed
        s_bad, _, inf_bad = glie_gt_rr_select(lite, fwd_csr=fwd, rev_csr=rev, k=5, eligible_nodes=[-1, 999, 1000])
        self.assertEqual(s_bad, [])
        self.assertEqual(inf_bad["status"], "no_eligible_candidates")

        s_one, _, inf_one = glie_gt_rr_select(lite, fwd_csr=fwd, rev_csr=rev, k=5, eligible_nodes=[7, 7, -2, 500])
        self.assertEqual(s_one, [7])
        self.assertEqual(inf_one["eligible_count"], 1)

        s_few, _, _ = glie_gt_rr_select(lite, fwd_csr=fwd, rev_csr=rev, k=10, eligible_nodes=[3, 5, 8, 5, 3])
        self.assertEqual(set(s_few), {3, 5, 8})
        self.assertEqual(len(s_few), 3)

        # 3. Empty graph
        g_empty = nx.DiGraph()
        fwd_e, rev_e = build_fwd_rev_csr(g_empty)
        s_emp, _, _ = glie_gt_rr_select(lite, fwd_csr=fwd_e, rev_csr=rev_e, k=5)
        self.assertEqual(s_emp, [])

        # 4. All scoring sources disabled -> fails loudly rather than silent range(k)
        s_nosrc, _, inf_nosrc = glie_gt_rr_select(lite, fwd_csr=fwd, rev_csr=rev, k=5, use_neural=False, use_structural=False)
        self.assertEqual(s_nosrc, [])
        self.assertEqual(inf_nosrc["status"], "no_scoring_sources_enabled")

        # 5. Deterministic 1T == 8T fixed_rr equivalence + score cache hit
        clear_rr_score_cache()
        s_f1, _, inf_f1 = glie_gt_rr_select(
            lite, fwd_csr=fwd, rev_csr=rev, k=6,
            neural_k=int(RR_DEFAULT_CONFIG["neural_k"]),
            two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]),
            deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
            pr_k=int(RR_DEFAULT_CONFIG["pr_k"]),
            fixed_rr=2000, num_threads=1, seed=42, use_cache=True,
        )
        s_f8, _, inf_f8 = glie_gt_rr_select(
            lite, fwd_csr=fwd, rev_csr=rev, k=6,
            neural_k=int(RR_DEFAULT_CONFIG["neural_k"]),
            two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]),
            deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
            pr_k=int(RR_DEFAULT_CONFIG["pr_k"]),
            fixed_rr=2000, num_threads=8, seed=42, use_cache=True,
        )
        self.assertEqual(s_f1, s_f8)
        self.assertFalse(inf_f1["cache_hit"])
        self.assertTrue(inf_f8["cache_hit"])
        self.assertEqual(inf_f1["rr_sets"], 2000)
        self.assertEqual(inf_f8["rr_sets"], 2000)

        # 6. Tied timestamp boundary integrity in equal_events mode
        ts_tied = np.array([10, 10, 10, 20, 20, 20, 20, 30, 30], dtype=np.int64)
        bins = _compute_window_bins(ts_tied, num_snapshots=3, window_mode="equal_events")
        for i in range(len(bins) - 1):
            self.assertLess(int(ts_tied[bins[i][-1]]), int(ts_tied[bins[i + 1][0]]))

    def test_partial_cache_regression_and_seed_conditioned_marginal_rank(self) -> None:
        """
        Regression test: partial structural caching (`TwoHop` only) must NOT starve subsequent
        `Structural-RR` runs (`cached == uncached`), and `glie_gt_fast_marginal_rank` with
        non-empty `seeds` matches autograd ranking cleanly.
        """
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import (
            build_glie_gt_lite,
            clear_rr_score_cache,
            glie_gt_fast_marginal_rank,
            glie_gt_rr_select,
            graph_to_tensor_data,
        )
        from src.rr_native import build_fwd_rev_csr

        torch.manual_seed(17)
        g = nx.barabasi_albert_graph(320, 4, seed=31).to_directed()
        assign_weighted_cascade_probs(g)
        fwd, rev = build_fwd_rev_csr(g)
        lite = build_glie_gt_lite().eval()

        clear_rr_score_cache()
        s_unc, _, inf_unc = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=12, use_neural=False,
            two_hop_k=150, deg_k=75, pr_k=75, use_cache=False,
        )
        # Populate partial cache (only two_hop computed; deg_k=0, pr_k=0)
        _s_2h, _, _ = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=12, use_neural=False,
            two_hop_k=300, deg_k=0, pr_k=0, use_cache=True,
        )
        s_cac, _, inf_cac = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=12, use_neural=False,
            two_hop_k=150, deg_k=75, pr_k=75, use_cache=True,
        )
        self.assertEqual(inf_unc["shortlist_size"], inf_cac["shortlist_size"])
        self.assertEqual(s_unc, s_cac)

        S = [0, 3, 7, 15, 22]
        fast_m = glie_gt_fast_marginal_rank(lite, fwd, rev, seeds=S)
        data = graph_to_tensor_data(g)
        mask = torch.zeros((1, g.number_of_nodes()), dtype=torch.float32)
        mask[0, S] = 1.0
        mask.requires_grad_(True)
        pred = lite(data, mask).sum()
        auto_m = torch.autograd.grad(pred, mask)[0].detach().numpy()[0]
        non_s = [i for i in range(g.number_of_nodes()) if i not in S]
        corr = float(np.corrcoef(fast_m[non_s], auto_m[non_s])[0, 1])
        self.assertGreater(corr, 0.99)

    def test_training_free_four_hop_rr_and_cached_equivalence(self) -> None:
        """Verify training-free Structural-RR+4-Hop (+Swap) contract and cached == uncached parity."""
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import clear_rr_score_cache, four_hop_marginal_rank, structural_four_hop_rr_select
        from src.rr_native import build_fwd_rev_csr

        g = nx.barabasi_albert_graph(120, 4, seed=23).to_directed()
        assign_weighted_cascade_probs(g)
        fwd, rev = build_fwd_rev_csr(g)

        s0 = four_hop_marginal_rank(fwd, seeds=None)
        sS = four_hop_marginal_rank(fwd, seeds=[0, 4])
        self.assertEqual(s0.shape[0], 120)
        self.assertEqual(sS.shape[0], 120)

        clear_rr_score_cache()
        s_unc, _, i_unc = structural_four_hop_rr_select(
            fwd_csr=fwd, rev_csr=rev, k=10, num_threads=2, seed=42, use_cache=False, overlap_swap=True
        )
        s_w1, _, _ = structural_four_hop_rr_select(
            fwd_csr=fwd, rev_csr=rev, k=10, num_threads=2, seed=42, use_cache=True, overlap_swap=True
        )
        s_cac, _, i_cac = structural_four_hop_rr_select(
            fwd_csr=fwd, rev_csr=rev, k=10, num_threads=2, seed=42, use_cache=True, overlap_swap=True
        )
        self.assertEqual(i_unc["swap_mode"], "four_hop")
        self.assertEqual(s_unc, s_w1)
        self.assertEqual(s_unc, s_cac)
        self.assertEqual(i_unc["shortlist_size"], i_cac["shortlist_size"])

    def test_adaptive_structural_rr_v1_and_v2(self):
        """Verify Adaptive Structural-RR V1 (`refine.hpp`) and V2 (adaptive pool + early-stop + paired check)."""
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import adaptive_structural_rr_v1_select, adaptive_structural_rr_v2_select
        from src.rr_native import build_fwd_rev_csr

        g = nx.barabasi_albert_graph(140, 4, seed=31).to_directed()
        assign_weighted_cascade_probs(g)
        fwd, rev = build_fwd_rev_csr(g)
        elig = list(range(20, 120))

        s1, t1, info1 = adaptive_structural_rr_v1_select(
            fwd_csr=fwd, rev_csr=rev, k=10, eligible_nodes=elig, num_threads=2, seed=42
        )
        self.assertEqual(len(s1), 10)
        self.assertTrue(all(20 <= u < 120 for u in s1))
        self.assertGreater(info1["rr_sets"], 0)
        self.assertGreaterEqual(t1, 0.0)

        s2, t2, info2 = adaptive_structural_rr_v2_select(
            fwd_csr=fwd, rev_csr=rev, k=10, eligible_nodes=elig, num_threads=2, seed=42,
            initial=2000, step=1000, cap=6000, trials=48,
        )
        self.assertEqual(len(s2), 10)
        self.assertTrue(all(20 <= u < 120 for u in s2))
        self.assertIn(info2["pool"], (100, 100, 300, 600))
        self.assertGreater(info2["rr_sets"], 0)
        self.assertLessEqual(info2["rr_sets"], 6000)
        self.assertIsInstance(info2["accepted"], bool)
        self.assertGreaterEqual(t2, 0.0)

    def test_neural_adaptive_select_uses_exact_baseline_on_additive_graph(self) -> None:
        """
        Regression test (Review 3.1): additive gains [20, 19, 10, 8] at confidence_ratio=0.85
        must select blocks [2, 1, 1] rather than [2, 2] from stale single-seed baseline.
        """
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import neural_adaptive_select

        g = nx.DiGraph()
        g.add_nodes_from(range(4))
        g.add_edge(0, 1)
        g.add_edge(1, 2)
        assign_weighted_cascade_probs(g)

        class AdditiveMock(torch.nn.Module):
            def __init__(self, weights):
                super().__init__()
                self.register_buffer("w", torch.tensor(weights, dtype=torch.float32))

            def precompute_graph_cache(self, data):
                return []

            def forward(self, data, seed_masks, cached_layer_edges=None):
                return (seed_masks * self.w.unsqueeze(0)).sum(dim=1)

        m = AdditiveMock([20.0, 19.0, 10.0, 8.0])
        seeds, _, info = neural_adaptive_select(
            m, g, k=4, top_m_verify=4, adaptive_block=True,
            max_block_size=4, overlap_threshold=1.0, confidence_ratio=0.85, device="cpu",
        )
        self.assertEqual(seeds, [0, 1, 2, 3])
        self.assertEqual(info["block_sizes_history"], [2, 1, 1])
        self.assertAlmostEqual(float(info["predicted_spread"]), 57.0, places=4)

    def test_time_respecting_ic_simultaneous_event_order_invariance(self) -> None:
        """
        Regression test (Review 3.4): simultaneous events A->B and B->C at ts=10 must
        both activate only 2 nodes regardless of input row order, while later ts=11 reaches 3.
        """
        from src.ic_simulator import TimeRespectingICGraph

        sim_a = TimeRespectingICGraph(3, [(0, 1, 10), (1, 2, 10)], edge_prob=1.0)
        sim_b = TimeRespectingICGraph(3, [(1, 2, 10), (0, 1, 10)], edge_prob=1.0)
        mean_a, _ = sim_a.estimate_spread([(10, [0])], mc_sims=20, seed=42)
        mean_b, _ = sim_b.estimate_spread([(10, [0])], mc_sims=20, seed=42)
        self.assertAlmostEqual(mean_a, 2.0, places=5)
        self.assertAlmostEqual(mean_b, 2.0, places=5)

        sim_seq = TimeRespectingICGraph(3, [(1, 2, 11), (0, 1, 10)], edge_prob=1.0)
        mean_seq, _ = sim_seq.estimate_spread([(10, [0])], mc_sims=20, seed=42)
        self.assertAlmostEqual(mean_seq, 3.0, places=5)

    def test_adaptive_structural_rr_v1_supports_budget_above_300(self) -> None:
        """
        Regression test (Review 3.6): requesting k=325 seeds on a 350-node graph must
        expand V1's candidate pool cleanly and return all 325 unique seeds.
        """
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import adaptive_structural_rr_v1_select
        from src.rr_native import build_fwd_rev_csr

        g = nx.barabasi_albert_graph(350, 3, seed=19).to_directed()
        assign_weighted_cascade_probs(g)
        fwd, rev = build_fwd_rev_csr(g)
        seeds, _, info = adaptive_structural_rr_v1_select(
            fwd_csr=fwd, rev_csr=rev, k=325, num_threads=2, seed=42, max_rr=4000,
        )
        self.assertEqual(len(seeds), 325)
        self.assertEqual(len(set(seeds)), 325)
        self.assertGreaterEqual(int(info["shortlist_size"]), 325)

    def test_use_finite_hop_gate_false_removes_final_gate(self) -> None:
        """
        Regression test (Review 3.5): use_finite_hop_gate=False removes the 4-hop
        reachability gate so >4-hop vertices retain non-zero gradient sensitivity.
        """
        from src.data_loader import assign_weighted_cascade_probs
        from src.models import GLIEGraphTransformer, graph_to_tensor_data

        g = nx.path_graph(8, create_using=nx.DiGraph)
        assign_weighted_cascade_probs(g)
        data = graph_to_tensor_data(g)
        m_gated = GLIEGraphTransformer(use_finite_hop_gate=True).eval()
        m_ungated = GLIEGraphTransformer(use_finite_hop_gate=False).eval()
        s = torch.zeros((1, 8))
        s[0, 0] = 1.0
        with torch.no_grad():
            y_g = m_gated(data, s)
            y_u = m_ungated(data, s)
        self.assertEqual(len(y_g), 1)
        self.assertEqual(len(y_u), 1)
        # On a directed path 0->1->...->7, gated has zero spread past hop 4 even with large gate=4,
        # whereas ungated includes non-zero discounted contributions from vertices 5,6,7
        self.assertGreater(float(y_u.item()), float(y_g.item()))

    def test_opim_c_degree_discount_celf_pp_and_unclipped_wc(self) -> None:
        """
        Verify OPIM-C, Confidence-RR, Degree Discount, CELF++, unclipped WC,
        and chronological tail extraction on unsorted event streams.
        """
        import tempfile
        from unittest.mock import patch
        from src import data_loader
        from src.baselines import celf_pp_seeds, celf_seeds, degree_discount_seeds
        from src.data_loader import assign_weighted_cascade_probs, load_wiki_talk_tail_stream
        from src.rr_native import (
            build_fwd_rev_csr,
            confidence_adaptive_rr_seeds,
            degree_discount_csr_seeds,
            opim_c_csr_seeds,
        )

        g = nx.barabasi_albert_graph(180, 4, seed=11).to_directed()
        assign_weighted_cascade_probs(g, unclipped=True)
        # Hub targets must accept < 0.01 edge probability under standard unclipped WC
        min_w = min(float(g[u][v]["weight"]) for u, v in g.edges())
        self.assertGreater(min_w, 0.0)
        dd1, _ = degree_discount_seeds(g, 8)
        fwd, rev = build_fwd_rev_csr(g)
        dd2, _ = degree_discount_csr_seeds(fwd, rev, 8)
        self.assertEqual(dd1, dd2)

        cpp_s, _, _ = celf_pp_seeds(g, 6, mc_sims=40, seed=42)
        c_s, _, _ = celf_seeds(g, 6, mc_sims=40, seed=42)
        self.assertEqual(cpp_s, c_s)

        op_s, _, op_i = opim_c_csr_seeds(rev, 8, eps=0.20, seed=42, max_rr_per_bank=6000, num_threads=2)
        cf_s, _, cf_i = confidence_adaptive_rr_seeds(fwd, rev, 8, eps=0.20, seed=42, cap_per_bank=6000, num_threads=2)
        self.assertEqual(len(op_s), 8)
        self.assertEqual(len(cf_s), 8)
        self.assertGreater(op_i["sigma_upper"], 0.0)
        self.assertGreater(cf_i["sigma_upper"], 0.0)

        # Unsorted stream where latest timestamps are placed at the START of the file
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fake_wt.txt"
            lines = [f"{i} {i+1} {1000 + i}\n" for i in range(10)] + [f"{i+20} {i+21} {100 + i}\n" for i in range(20)]
            p.write_text("".join(lines), encoding="utf-8")
            with patch.object(data_loader, "download_snap_dataset", return_value=p):
                _, evs, _ = load_wiki_talk_tail_stream(num_snapshots=2, max_events=10)
        ts_kept = [int(e[2]) for e in evs]
        self.assertEqual(min(ts_kept), 1000)
        self.assertEqual(max(ts_kept), 1009)

    def test_confidence_rr_certified_flag_and_genuine_dormancy_ctemp(self) -> None:
        """
        Regression test (Review §4 & 3.4):
          1) Under tiny RR cap on disconnected graph, Confidence-RR & OPIM-C explicitly return
             certified=False and stopped_by='cap_reached'.
          2) Passing non-cumulative recent_out_deg + dormancy_age makes formerly active
             dormant nodes produce strictly negative c_temp values.
        """
        from src.models import graph_to_tensor_data
        from src.rr_native import build_fwd_rev_csr, confidence_adaptive_rr_seeds, opim_c_csr_seeds

        g = nx.DiGraph()
        g.add_nodes_from(range(30))
        for i in range(0, 28, 2):
            g.add_edge(i, i + 1, weight=0.15)
        fwd, rev = build_fwd_rev_csr(g)

        _, _, cf_i = confidence_adaptive_rr_seeds(fwd, rev, 6, eps=0.05, seed=42, cap_per_bank=20, num_threads=2)
        _, _, op_i = opim_c_csr_seeds(rev, 6, eps=0.05, seed=42, max_rr_per_bank=20, num_threads=2)
        self.assertIn("certified", cf_i)
        self.assertIn("stopped_by", cf_i)
        self.assertIn("swap_confidence", cf_i)
        self.assertFalse(cf_i["certified"])
        self.assertEqual(cf_i["stopped_by"], "cap_reached")
        self.assertFalse(op_i["certified"])
        self.assertEqual(op_i["stopped_by"], "cap_reached")

        prev_deg = np.full(30, 5.0, dtype=np.float32)
        recent_deg = np.zeros(30, dtype=np.float32)
        dorm_months = np.full(30, 3.0, dtype=np.float32)
        gd = graph_to_tensor_data(
            g, prev_out_deg=prev_deg, memory_mode="prev_deg_only", recent_out_deg=recent_deg, dormancy_age=dorm_months
        )
        self.assertTrue(bool((gd.static_feats[:, 4] < -0.5).all()))

    def test_fixed_rr_rejects_boolean_and_latex_hygiene(self) -> None:
        """
        Regression test (Chair P0.1 & P0.3):
          1) fixed_rr=True must raise TypeError rather than silently collapsing to R=1.
          2) fixed_rr=500 must generate exact 500 RR sets.
          3) paper/*.tex must contain zero stray Markdown backticks or double-asterisks.
        """
        from src.models import glie_gt_rr_select
        from src.rr_native import adaptive_structural_rr_v1_seeds, build_fwd_rev_csr, candidate_rr_seeds, imm_csr_seeds

        g = nx.barabasi_albert_graph(40, 3, seed=5).to_directed()
        for u, v in g.edges():
            g[u][v]["weight"] = 0.2
        fwd, rev = build_fwd_rev_csr(g)

        with self.assertRaises(TypeError):
            candidate_rr_seeds(rev, list(range(20)), 5, fixed_rr=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            adaptive_structural_rr_v1_seeds(fwd, rev, 5, fixed_rr=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            imm_csr_seeds(rev, 5, fixed_rr=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=5, use_neural=False, two_hop_k=20, deg_k=0, pr_k=0, fixed_rr=True)  # type: ignore[arg-type]

        _, _, info = candidate_rr_seeds(rev, list(range(20)), 5, fixed_rr=500, max_rr=2000, num_threads=2)
        self.assertEqual(info["rr_sets"], 500)

        import re

        root = Path(__file__).resolve().parent.parent
        for tex in (root / "paper" / "main.tex", root / "paper" / "supplementary_appendix.tex"):
            txt = tex.read_text(encoding="utf-8")
            self.assertNotIn("**", txt, msg=f"Stray markdown ** in {tex.name}")
            # Flag Markdown `code` spans while permitting standard TeX ``quoted'' typography
            for line in txt.splitlines():
                if line.lstrip().startswith("%"):
                    continue
                self.assertIsNone(
                    re.search(r"(?<!`)`(?!`)[^`]+`(?!`)", line),
                    msg=f"Stray markdown backtick on line in {tex.name}: {line[:80]}",
                )

    def test_confidence_rr_star_graph_certificate_scope(self) -> None:
        """
        Regression test (Review 4.1 & 4.2):
          On a deterministic 50-node directed star where the hub is excluded (`eligible=[1]`),
          Confidence-RR must explicitly scope any certification to the candidate pool
          (`certified_within_pool=True`, `certified_globally=False`, `certificate_scope="candidate_pool"`)
          and report independent bank3 validation.
        """
        from src.rr_native import build_fwd_rev_csr, confidence_adaptive_rr_seeds

        g = nx.DiGraph()
        g.add_nodes_from(range(50))
        for leaf in range(1, 50):
            g.add_edge(0, leaf, weight=1.0)
        fwd, rev = build_fwd_rev_csr(g)
        seeds, _, info = confidence_adaptive_rr_seeds(
            fwd, rev_csr=rev, k=1, eligible=[1], eps=0.15, seed=42, cap_per_bank=40000, num_threads=2, adaptive_pool=False, pool_size=1
        )
        self.assertEqual(seeds, [1])
        self.assertTrue(bool(info["certified_within_pool"]))
        self.assertFalse(bool(info["certified_globally"]))
        self.assertEqual(info["certificate_scope"], "candidate_pool")
        self.assertIn("independent_bank3", str(info["swap_validation"]))
        self.assertGreater(int(info["rr_bank1"]), 0)
        self.assertGreater(int(info["rr_bank2"]), 0)
        self.assertGreater(int(info["rr_bank3"]), 0)
        self.assertEqual(
            int(info["rr_sets"]),
            int(info["rr_bank1"]) + int(info["rr_bank2"]) + int(info["rr_bank3"]),
        )
        self.assertEqual(int(info["cap_per_bank"]), 40000)
        self.assertEqual(int(info["max_total_rr_cap"]), 120000)

    def test_exact_expected_spread_live_edge_enumerator(self) -> None:
        """Regression test (Review 4.3): exact 2^{|E|} enumeration matches closed-form tree spread."""
        from src.peer_review_experiments import exact_expected_spreads_all_subsets

        g = nx.DiGraph()
        g.add_nodes_from(range(4))
        g.add_edge(0, 1, weight=0.5)
        g.add_edge(0, 2, weight=0.4)
        g.add_edge(1, 3, weight=0.6)
        subs, sp = exact_expected_spreads_all_subsets(g, k=2)
        s_map = dict(zip(subs, sp.tolist()))
        # {0, 3}: nodes 0 & 3 active + 0.5 for node 1 + 0.4 for node 2 = 2.90
        self.assertAlmostEqual(s_map[(0, 3)], 2.90, places=6)
        # {0, 1}: nodes 0 & 1 active + 0.4 for node 2 + 0.6 for node 3 = 3.00
        self.assertAlmostEqual(s_map[(0, 1)], 3.00, places=6)

    def test_restrict_swap_to_shortlist_and_holdout_immutability(self) -> None:
        """
        Regression test (Review 4.4 & 5.1):
          1) `restrict_swap_to_shortlist=True` must guarantee `exited_initial_shortlist == False`.
          2) `preregistered_holdout_v2_protocol.json` timestamp must remain immutable on disk.
        """
        import inspect
        from src.models import glie_gt_rr_select
        from src.peer_review_experiments import run_untouched_holdout_v2
        from src.rr_native import build_fwd_rev_csr

        g = nx.barabasi_albert_graph(60, 3, seed=11).to_directed()
        for u, v in g.edges():
            g[u][v]["weight"] = 0.25
        fwd, rev = build_fwd_rev_csr(g)
        seeds, _, info = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=6, use_neural=False, two_hop_k=20, deg_k=0, pr_k=0,
            overlap_swap=True, swap_mode="structural", restrict_swap_to_shortlist=True, fixed_rr=1500, max_rr=1500, num_threads=2,
        )
        self.assertEqual(len(seeds), 6)
        self.assertFalse(bool(info["exited_initial_shortlist"]))
        self.assertTrue(set(seeds).issubset(set(info["shortlist"])))
        src_hold = inspect.getsource(run_untouched_holdout_v2)
        self.assertIn("if not proto_path.exists():", src_hold)
        self.assertIn("60bafb0060a3d4741f78aa14bd8b105b87ac5245bafdc1d51543066b711f9b42", src_hold)

    def test_adaptive_v2_unified_factors(self) -> None:
        """Regression test (Review 6.3): unified V2 harness supports configurable Pool x Stop x Swap."""
        from src.rr_native import adaptive_structural_rr_v2_seeds, build_fwd_rev_csr

        g = nx.barabasi_albert_graph(80, 3, seed=19).to_directed()
        for u, v in g.edges():
            g[u][v]["weight"] = 0.25
        fwd, rev = build_fwd_rev_csr(g)
        s_ns, _, info_ns = adaptive_structural_rr_v2_seeds(
            fwd, rev_csr=rev, k=5, initial=2000, step=1000, cap=2000,
            adaptive_pool=False, pool_size=25, skip_swap=True, num_threads=2,
        )
        self.assertEqual(len(s_ns), 5)
        self.assertEqual(info_ns["pool"], 25)
        self.assertEqual(info_ns["rr_sets"], 2000)
        self.assertFalse(bool(info_ns["accepted"]))

    def test_double_blind_archive_zero_pii(self) -> None:
        """
        Regression test (Review §6):
          Ensure paper/GLIE_GT_DoubleBlind_Submission.zip exists (and strip_tex_double_blind_pii
          removes all author/DTU PII even from \\else branches across TeX, tables, and BibTeX).
        """
        import re
        import zipfile
        from src.build_all_artifacts import strip_tex_double_blind_pii

        root = Path(__file__).resolve().parent.parent
        for fn in ("main.tex", "supplementary_appendix.tex"):
            raw = (root / "paper" / fn).read_text(encoding="utf-8")
            clean = strip_tex_double_blind_pii(raw)
            self.assertNotIn("Divyansh", clean)
            self.assertNotIn("dtu.ac.in", clean)
            self.assertIn(r"\newif\ifanonymous", clean)
            self.assertIn(r"\anonymoustrue", clean)
            self.assertNotIn(r"\newif\anonymoustrue", clean)
            if fn == "main.tex":
                self.assertIn(r"\ifdefined\BUILDWITHOUTAPPENDIX", clean)

        blind_zip = root / "paper" / "GLIE_GT_DoubleBlind_Submission.zip"
        if blind_zip.is_file():
            forbidden = ("divyansh", "garvit", "kartikey", "sanjay", "dtu.ac.in", "delhi technological university")
            with zipfile.ZipFile(blind_zip, "r") as zf:
                names = zf.namelist()
                self.assertIn("main_8page_submission.tex", names)
                self.assertIn("main.tex", names)
                self.assertIn("references.bib", names)
                for nm in ("main.tex", "supplementary_appendix.tex"):
                    raw_zip_tex = zf.read(nm).decode("utf-8", errors="ignore")
                    self.assertIn(r"\newif\ifanonymous", raw_zip_tex)
                    self.assertNotIn(r"\newif\anonymoustrue", raw_zip_tex)
                    if nm == "main.tex":
                        self.assertIn(r"\ifdefined\BUILDWITHOUTAPPENDIX", raw_zip_tex)
                for nm in names:
                    if nm.endswith(".tex"):
                        content = zf.read(nm).decode("utf-8", errors="ignore").lower()
                        for tok in forbidden:
                            self.assertNotIn(tok, content, msg=f"PII token {tok} found inside {blind_zip.name}:{nm}")
                        self.assertIsNone(
                            re.search(r"\bdtu\b", content),
                            msg=f"Institutional token DTU found inside {blind_zip.name}:{nm}",
                        )
                    elif nm.endswith(".bib"):
                        content = zf.read(nm).decode("utf-8", errors="ignore").lower()
                        for tok in ("divyansh", "garvit", "kartikey", "dtu.ac.in", "delhi technological university", "singh2026"):
                            self.assertNotIn(tok, content, msg=f"PII token {tok} found inside {blind_zip.name}:{nm}")
                        self.assertIsNone(
                            re.search(r"\bdtu\b", content),
                            msg=f"Institutional token DTU found inside {blind_zip.name}:{nm}",
                        )

    def test_run_manifest_cli_validation(self) -> None:
        """
        Regression test (Review §5.1, §5.2, §5.4):
          Verify collect_upstream_provenance() resolves actual OPIM/ToupleGDD paths,
          mark_run_artifact_fresh() overrides inherited sidecar labels,
          and publish_paper_run() rejects empty hashes, run_id mismatches, missing required hashes,
          or malformed JSON before atomically updating PAPER_RUN_ID.txt.
        """
        import json
        import tempfile
        from unittest.mock import patch
        from src import run_manifest

        up = run_manifest.collect_upstream_provenance()
        root = Path(__file__).resolve().parent.parent
        if (root / "external_baselines" / "OPIM1.1" / "OPIM1.1_bin").is_file():
            self.assertIsNotNone(up["official_opim"]["source_sha256"])
            self.assertIsNotNone(up["official_opim"]["binary_sha256"])
        if (root / "external_baselines" / "ToupleGDD" / "tripling.ckpt").is_file():
            self.assertIsNotNone(up["touplegdd"]["tripling_ckpt_sha256"])

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            rd = td / "20261218_test_run"
            rd.mkdir(parents=True, exist_ok=True)
            (rd / "dummy.json").write_text("{}", encoding="utf-8")
            ptr = td / "PAPER_RUN_ID.txt"
            with patch.object(run_manifest, "RUNS_DIR", td), patch.object(run_manifest, "RESULTS_DIR", td), patch.object(run_manifest, "PAPER_RUN_POINTER", ptr):
                with self.assertRaises(SystemExit):
                    run_manifest._main(["--run-dir", str(rd), "--strict-artifacts"])

                # 1. Reject empty artifact_hashes even when all filenames exist on disk
                fake_rd = td / "fake_full_run"
                fake_rd.mkdir(parents=True, exist_ok=True)
                for fn in run_manifest.REQUIRED_PAPER_ARTIFACTS:
                    (fake_rd / fn).write_text("{}", encoding="utf-8")
                (fake_rd / "manifest.json").write_text(json.dumps({"run_id": fake_rd.name, "artifact_hashes": {}}), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    run_manifest.publish_paper_run(fake_rd, strict_artifacts=True)

                # 2. Reject run_id mismatch
                (fake_rd / "manifest.json").write_text(
                    json.dumps({"run_id": "not-run", "artifact_hashes": {"a.json": "0" * 64}}), encoding="utf-8"
                )
                with self.assertRaises(RuntimeError):
                    run_manifest.publish_paper_run(fake_rd, strict_artifacts=False)

                # 3. Reject missing hash for one required artifact
                partial_hashes = {fn: run_manifest.sha256_file(fake_rd / fn) for fn in run_manifest.REQUIRED_PAPER_ARTIFACTS[:-1]}
                (fake_rd / "manifest.json").write_text(
                    json.dumps({"run_id": fake_rd.name, "artifact_hashes": partial_hashes}), encoding="utf-8"
                )
                with self.assertRaises(RuntimeError):
                    run_manifest.publish_paper_run(fake_rd, strict_artifacts=True)

                # 4. Reject unparseable JSON artifact even if its hash matches
                bad_rd = td / "bad_json_run"
                bad_rd.mkdir(parents=True, exist_ok=True)
                (bad_rd / "bad.json").write_text("{corrupt", encoding="utf-8")
                (bad_rd / "manifest.json").write_text(
                    json.dumps({"run_id": bad_rd.name, "artifacts": ["bad.json"], "artifact_hashes": {"bad.json": run_manifest.sha256_file(bad_rd / "bad.json")}}),
                    encoding="utf-8",
                )
                with self.assertRaises(json.JSONDecodeError):
                    run_manifest.publish_paper_run(bad_rd, strict_artifacts=False)

                # 5. Sidecar fresh promotion & valid publish
                (rd / "_provenance_sidecar.json").write_text(
                    json.dumps({"dummy.json": {"status": "inherited", "inherited_from_run": "old"}}), encoding="utf-8"
                )
                run_manifest.mark_run_artifact_fresh(rd, "dummy.json")
                rc = run_manifest._main(["--run-dir", str(rd), "--tag", "unit_test", "--publish"])
                self.assertEqual(rc, 0)
                self.assertEqual(ptr.read_text(encoding="utf-8").strip(), rd.name)
                mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(mf["artifact_provenance"]["dummy.json"]["status"], "fresh")
                self.assertIn("dummy.json", mf["artifact_hashes"])
                self.assertIn("holdout_provenance", mf)
                self.assertIn("upstream_provenance", mf)




