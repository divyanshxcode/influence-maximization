"""
Group 3 & Group 5 Diagnostics (Hop Cutoff, Block Overlap + Rescoring, Causal Bridge Perturbation,
Win vs Loss Case Studies, and Department-Labeled Fairness Extension):
  1. Actual IC activation fraction occurring strictly after hop 4 (`hop > 4`) + 2/4/6-hop model ablation.
  2. Within-block cascade overlap and 2-stage intra-block rescoring evaluation.
  3. True graph cut-edges (`nx.bridges`) + degree/prob-matched controls + causal bias perturbation.
  4. Detailed Win (`CA-GrQc Constant-IC`) vs Loss (`CollegeMsg-T1 LT`) structural dissection.
  5. Deliberate fairness extension using real SNAP `email-Eu-core-department-labels`.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.sparse.csgraph import breadth_first_order

from src.baselines import celf_seeds, degree_seeds
from src.data_loader import (
    assign_constant_cascade_probs,
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
    load_dynamic_snapshots,
    load_email_eu_department_labels,
    load_static_graph,
)
from src.ic_simulator import FastICGraph, FastLTGraph
from src.live_edges import live_worlds
from src.models import GLIEGraphTransformer, graph_to_tensor_data, neural_adaptive_select
from src.prospective_dynamic import paired_reach_per_world
from src.run_manifest import CKPT_DIR
from src.train import build_synthetic_dataset, build_temporal_sequence_dataset, train_single_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def measure_hop_cutoff_loss(mc_sims: int = 1000) -> Dict[str, Dict]:
    """Record exact fraction of activated non-seed nodes falling strictly beyond hop 4."""
    from src.evaluate import load_trained_models

    print("\n=== [Diag 1a] Measuring Real IC Activations Occurring After Hop 4 ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    targets = [
        ("ego-Facebook (WC)", load_static_graph("ego-Facebook")),
        ("Wiki-Vote (WC)", load_static_graph("Wiki-Vote")),
        ("CA-HepTh (WC)", load_static_graph("CA-HepTh")),
        ("CA-GrQc (WC)", load_static_graph("CA-GrQc")),
        ("CA-GrQc (Const p=0.10)", assign_constant_cascade_probs(load_static_graph("CA-GrQc"), 0.10)),
        ("CollegeMsg-T1 (Const p=0.10)", assign_constant_cascade_probs(load_dynamic_snapshots("CollegeMsg")[0][1], 0.10)),
    ]
    out: Dict[str, Dict] = {}
    for label, G in targets:
        ic = FastICGraph(G)
        seeds, _, _ = neural_adaptive_select(glie_gt, G, 20, top_m_verify=8, device=str(DEVICE))
        rng = np.random.default_rng(42)
        within_4, beyond_4 = 0, 0
        per_hop = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
        for _ in range(mc_sims):
            _, waves = ic.simulate_once(seeds, rng)
            for h_idx, layer in enumerate(waves[1:], start=1):  # exclude seeds at waves[0]
                cnt = len(layer)
                if h_idx <= 4:
                    within_4 += cnt
                else:
                    beyond_4 += cnt
                bucket = min(6, h_idx)
                per_hop[bucket] += cnt
        tot_non_seed = max(1, within_4 + beyond_4)
        frac_beyond = 100.0 * beyond_4 / tot_non_seed
        out[label] = {
            "mc_sims": mc_sims,
            "mean_non_seed_within_4": round(within_4 / mc_sims, 2),
            "mean_non_seed_beyond_4": round(beyond_4 / mc_sims, 2),
            "beyond_4_pct": round(frac_beyond, 2),
            "hop_distribution_pct": {
                ("6+" if h == 6 else str(h)): round(100.0 * v / tot_non_seed, 2) for h, v in per_hop.items()
            },
        }
        print(
            f"  [HopCutoff | {label:28s}] <=4: {within_4/mc_sims:6.1f} | >4: {beyond_4/mc_sims:5.1f} ({frac_beyond:5.2f}% missed)",
            flush=True,
        )
    return out


def run_hop_gate_comparison(force_retrain: bool = False) -> Dict[str, Dict]:
    """Train and evaluate 2-, 4-, and 6-hop gate GLIE-GT models under identical setup."""
    print("\n=== [Diag 1b] Training & Comparing 2-, 4-, and 6-Hop Gates ===", flush=True)
    ckpt_map = {h: CKPT_DIR / f"glie_gt_h{h}.pt" for h in (2, 4, 6)}
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    need = force_retrain or any(not p.exists() for p in ckpt_map.values())

    graphs = generate_synthetic_training_graphs(num_graphs=88, min_nodes=60, max_nodes=240, seed=42)
    val_data = build_synthetic_dataset(graphs[72:], samples_per_graph=20, mc_sims=200, seed=202)
    val_meta: Dict[int, float] = {}

    if need:
        train_data = build_synthetic_dataset(graphs[:72], samples_per_graph=20, mc_sims=200, seed=101)
        temp_seqs = generate_synthetic_temporal_sequences(num_sequences=12, num_steps=4, num_nodes=120, seed=303)
        temp_train_data = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=200, seed=404)
        for h in (2, 4, 6):
            if force_retrain or not ckpt_map[h].exists():
                torch.manual_seed(42)
                m = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, gate_hops=h).to(DEVICE)
                hist = train_single_model(f"GLIE-GT-{h}hop", m, train_data, val_data, temporal_seqs=temp_train_data, epochs=45, lr=2e-3, seed=42)
                torch.save(m.state_dict(), ckpt_map[h])
                val_meta[h] = hist["best_val_mae"][0]

    models = {}
    for h in (2, 4, 6):
        m = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, gate_hops=h).to(DEVICE)
        m.load_state_dict(torch.load(ckpt_map[h], map_location=DEVICE, weights_only=True))
        m.eval()
        models[h] = m
        if h not in val_meta:
            from src.train import evaluate_dataset
            _, mae, _ = evaluate_dataset(m, val_data, torch.nn.SmoothL1Loss(beta=2.0))
            val_meta[h] = round(mae, 4)

    eval_tasks = [
        ("ego-Facebook (WC)", load_static_graph("ego-Facebook"), "IC"),
        ("Wiki-Vote (WC)", load_static_graph("Wiki-Vote"), "IC"),
        ("CA-GrQc (WC)", load_static_graph("CA-GrQc"), "IC"),
        ("CA-GrQc (Const p=0.10)", assign_constant_cascade_probs(load_static_graph("CA-GrQc"), 0.10), "IC"),
        ("CollegeMsg-T1 (LT)", load_dynamic_snapshots("CollegeMsg")[0][1], "LT"),
    ]
    bench: Dict[str, Dict] = {}
    for label, G, kind in eval_tasks:
        sim = FastLTGraph(G) if kind == "LT" else FastICGraph(G)
        s_list, rts = [], {}
        for h in (2, 4, 6):
            seeds, rt, _ = neural_adaptive_select(models[h], G, 20, top_m_verify=8, device=str(DEVICE))
            s_list.append(seeds)
            rts[h] = round(rt, 4)
        bmeans = np.zeros((3, 5), dtype=np.float64)
        for rep in range(5):
            arr = paired_reach_per_world(sim, s_list, trials=400, seed=300 + rep)
            bmeans[:, rep] = arr.mean(axis=1)
        h4_arr = bmeans[1]
        bench[label] = {}
        for idx, h in enumerate((2, 4, 6)):
            bm = bmeans[idx]
            bench[label][f"hops={h}"] = {
                "mean_2k": round(float(np.mean(bm)), 2),
                "std_5block": round(float(np.std(bm)), 2),
                "diff_vs_4hop": round(float(np.mean(bm - h4_arr)), 2),
                "runtime_sec": rts[h],
            }
            print(f"  [HopGate | {label:25s} L={h}] {bench[label][f'hops={h}']['mean_2k']:6.2f} (Δh4={bench[label][f'hops={h}']['diff_vs_4hop']:+5.2f}) | {rts[h]:.3f}s", flush=True)
    return {"val_mae": {f"hops={h}": val_meta[h] for h in (2, 4, 6)}, "benchmarks": bench}


def run_block_overlap_and_rescoring() -> Dict[str, Dict]:
    """Measure within-block overlap on b=4 and test 2-stage intra-block rescoring."""
    from src.evaluate import load_trained_models

    print("\n=== [Diag 2] Block-4 Overlap & Intra-Block Rescoring Check ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    out: Dict[str, Dict] = {}
    for ds_name, k in [("CA-GrQc", 20), ("CA-GrQc", 50), ("ego-Facebook", 20)]:
        label = f"{ds_name} (k={k})"
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)

        s_b1, t_b1, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=1, device=str(DEVICE))
        s_b4, t_b4, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=4, device=str(DEVICE), rescore_block=False)
        s_b4r, t_b4r, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=4, device=str(DEVICE), rescore_block=True)

        # Measure within-block cascade overlap for b=4 vs b=4-rescore across 300 shared worlds
        def _block_overlap(seeds_seq: List[int]) -> Tuple[float, float]:
            overlaps, unique_block_gains = [], []
            for world in live_worlds(ic, 300, seed=42):
                cum = set()
                for start in range(0, len(seeds_seq), 4):
                    blk = seeds_seq[start : start + 4]
                    singles = [set(breadth_first_order(world, u, return_predecessors=False).tolist()) for u in blk]
                    sum_individual = sum(len(s - cum) for s in singles)
                    union_blk = set().union(*singles) - cum
                    if sum_individual > 0:
                        overlaps.append(1.0 - float(len(union_blk)) / float(sum_individual))
                    unique_block_gains.append(len(union_blk))
                    cum.update(union_blk)
            return round(100.0 * float(np.mean(overlaps)), 2), round(float(np.mean(unique_block_gains)), 2)

        ov_b4, bg_b4 = _block_overlap(s_b4)
        ov_b4r, bg_b4r = _block_overlap(s_b4r)

        bmeans = np.zeros((3, 5), dtype=np.float64)
        for rep in range(5):
            arr = paired_reach_per_world(ic, [s_b1, s_b4, s_b4r], trials=400, seed=400 + rep)
            bmeans[:, rep] = arr.mean(axis=1)

        out[label] = {
            "b=1": {"mean_2k": round(float(np.mean(bmeans[0])), 2), "std": round(float(np.std(bmeans[0])), 2), "runtime_sec": round(t_b1, 3)},
            "b=4_parallel": {
                "mean_2k": round(float(np.mean(bmeans[1])), 2),
                "std": round(float(np.std(bmeans[1])), 2),
                "diff_vs_b1": round(float(np.mean(bmeans[1] - bmeans[0])), 2),
                "runtime_sec": round(t_b4, 3),
                "within_block_redundancy_pct": ov_b4,
            },
            "b=4_rescore": {
                "mean_2k": round(float(np.mean(bmeans[2])), 2),
                "std": round(float(np.std(bmeans[2])), 2),
                "diff_vs_b4": round(float(np.mean(bmeans[2] - bmeans[1])), 2),
                "diff_vs_b1": round(float(np.mean(bmeans[2] - bmeans[0])), 2),
                "runtime_sec": round(t_b4r, 3),
                "within_block_redundancy_pct": ov_b4r,
            },
        }
        print(
            f"  [BlockOverlap | {label:18s}] b=1: {out[label]['b=1']['mean_2k']} ({t_b1:.2f}s) | "
            f"b=4: {out[label]['b=4_parallel']['mean_2k']} ({t_b4:.2f}s, ov={ov_b4}%) | "
            f"b=4-rescore: {out[label]['b=4_rescore']['mean_2k']} ({t_b4r:.2f}s, ov={ov_b4r}%)",
            flush=True,
        )
    return out


def run_causal_bridge_validation() -> Dict[str, Dict]:
    """
    Validate bridge attention using:
      1. True cut-edges `nx.bridges(undir)` & non-leaf `common==0` edges (`min deg >= 2`).
      2. Endpoint-degree-bucket matched comparisons under uniform Constant-IC p=0.10.
      3. Causal bias perturbation on bridge edges vs matched control non-bridges during selection.
    """
    from src.evaluate import load_trained_models

    print("\n=== [Diag 3] Direct Cut-Bridge Attention & Causal Perturbation ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    out: Dict[str, Dict] = {}

    for ds_name in ("CA-HepTh", "CA-GrQc", "ego-Facebook"):
        G = assign_constant_cascade_probs(load_static_graph(ds_name), p=0.10)
        ic = FastICGraph(G)
        undir = G.to_undirected()
        true_bridges_undir = set(nx.bridges(undir))
        # Normalize unordered pairs
        true_bridge_pairs = {(min(u, v), max(u, v)) for u, v in true_bridges_undir}
        adj_sets = {u: set(undir.neighbors(u)) for u in undir.nodes()}
        deg = {u: len(adj_sets[u]) for u in undir.nodes()}
        in_deg = np.array([max(1, G.in_degree(v)) for v in range(G.number_of_nodes())], dtype=np.float32)

        seeds_orig, _, _ = neural_adaptive_select(glie_gt, G, 20, top_m_verify=8, device=str(DEVICE))
        data = graph_to_tensor_data(G, device=DEVICE)
        mask = torch.zeros((1, G.number_of_nodes()), dtype=torch.float32, device=DEVICE)
        mask[0, seeds_orig] = 1.0
        with torch.no_grad():
            _, attn = glie_gt.forward_with_attention(data, mask)

        attn_np = attn.squeeze(0).detach().cpu().numpy()
        src_np = data.src.detach().cpu().numpy()
        dst_np = data.dst.detach().cpu().numpy()
        rel_attn = attn_np * (in_deg[dst_np] + 1.0)

        def _deg_bucket(d: int) -> str:
            if d <= 2:
                return "1-2"
            if d <= 10:
                return "3-10"
            return "11+"

        cut_vals, nonleaf_c0_vals, nonbridge_vals = [], [], []
        cut_by_bucket: Dict[Tuple[str, str], List[float]] = {}
        non_by_bucket: Dict[Tuple[str, str], List[float]] = {}
        bridge_edge_idxs: List[int] = []
        nonbridge_edge_idxs: List[int] = []

        for idx in range(len(src_np)):
            u, v = int(src_np[idx]), int(dst_np[idx])
            pair = (min(u, v), max(u, v))
            val = float(rel_attn[idx])
            bkey = (_deg_bucket(deg[u]), _deg_bucket(deg[v]))
            is_cut = pair in true_bridge_pairs and deg[u] >= 2 and deg[v] >= 2
            is_c0_nonleaf = len(adj_sets[u] & adj_sets[v]) == 0 and deg[u] >= 2 and deg[v] >= 2
            if is_cut:
                cut_vals.append(val)
                cut_by_bucket.setdefault(bkey, []).append(val)
                bridge_edge_idxs.append(idx)
            elif is_c0_nonleaf:
                nonleaf_c0_vals.append(val)
                bridge_edge_idxs.append(idx)
            else:
                nonbridge_vals.append(val)
                non_by_bucket.setdefault(bkey, []).append(val)
                nonbridge_edge_idxs.append(idx)

        # Degree-bucket matched bridge vs non-bridge ratio (across shared buckets)
        matched_b_means, matched_nb_means = [], []
        for bkey, bvals in cut_by_bucket.items():
            if bkey in non_by_bucket and len(non_by_bucket[bkey]) >= 5:
                matched_b_means.append(float(np.mean(bvals)))
                matched_nb_means.append(float(np.mean(non_by_bucket[bkey])))

        # Causal perturbation: suppress attention biases (edge_bias = -10.0) on bridge edges vs random equal-count non-bridges
        base_cached = glie_gt.precompute_graph_cache(data)
        target_idxs = bridge_edge_idxs[: min(1500, len(bridge_edge_idxs))]
        rng = np.random.default_rng(42)
        ctrl_idxs = rng.choice(nonbridge_edge_idxs, size=min(len(target_idxs), len(nonbridge_edge_idxs)), replace=False).tolist()

        def _mute_cache(edge_positions: List[int]):
            muted = []
            pos_t = torch.tensor(edge_positions, dtype=torch.long, device=DEVICE)
            for bias, gate in base_cached:
                b_new = bias.clone()
                g_new = gate.clone()
                if len(pos_t) > 0:
                    b_new[pos_t] = -10.0
                    g_new[pos_t] = 0.0
                muted.append((b_new, g_new))
            return muted

        seeds_mute_bridge, _, _ = neural_adaptive_select(
            glie_gt, G, 20, top_m_verify=8, device=str(DEVICE), cached_edges_override=_mute_cache(target_idxs)
        )
        seeds_mute_ctrl, _, _ = neural_adaptive_select(
            glie_gt, G, 20, top_m_verify=8, device=str(DEVICE), cached_edges_override=_mute_cache(ctrl_idxs)
        )
        bmeans = np.zeros((3, 5), dtype=np.float64)
        for rep in range(5):
            arr = paired_reach_per_world(ic, [seeds_orig, seeds_mute_bridge, seeds_mute_ctrl], trials=300, seed=800 + rep)
            bmeans[:, rep] = arr.mean(axis=1)

        orig_set, br_set, ct_set = set(seeds_orig), set(seeds_mute_bridge), set(seeds_mute_ctrl)
        out[ds_name] = {
            "num_nonleaf_cut_bridges": len(cut_vals),
            "num_nonleaf_c0_bridges": len(nonleaf_c0_vals),
            "num_nonbridges": len(nonbridge_vals),
            "cut_bridge_attn_mean": round(float(np.mean(cut_vals)) if cut_vals else 0.0, 4),
            "cut_bridge_attn_median": round(float(np.median(cut_vals)) if cut_vals else 0.0, 4),
            "c0_nonleaf_attn_mean": round(float(np.mean(nonleaf_c0_vals)) if nonleaf_c0_vals else 0.0, 4),
            "nonbridge_attn_mean": round(float(np.mean(nonbridge_vals)) if nonbridge_vals else 0.0, 4),
            "nonbridge_attn_median": round(float(np.median(nonbridge_vals)) if nonbridge_vals else 0.0, 4),
            "deg_matched_cut_mean": round(float(np.mean(matched_b_means)) if matched_b_means else 0.0, 4),
            "deg_matched_nonbridge_mean": round(float(np.mean(matched_nb_means)) if matched_nb_means else 0.0, 4),
            "causal_perturbation": {
                "num_perturbed_edges": len(target_idxs),
                "orig_spread": round(float(np.mean(bmeans[0])), 2),
                "muted_bridge_spread": round(float(np.mean(bmeans[1])), 2),
                "muted_ctrl_spread": round(float(np.mean(bmeans[2])), 2),
                "seed_flips_muted_bridge": len(orig_set ^ br_set) // 2,
                "seed_flips_muted_ctrl": len(orig_set ^ ct_set) // 2,
            },
        }
        print(
            f"  [BridgeCausal | {ds_name:12s}] cut={out[ds_name]['cut_bridge_attn_mean']:.3f} vs non={out[ds_name]['nonbridge_attn_mean']:.3f} "
            f"(matched={out[ds_name]['deg_matched_cut_mean']:.3f} vs {out[ds_name]['deg_matched_nonbridge_mean']:.3f}) | "
            f"flips_bridge={out[ds_name]['causal_perturbation']['seed_flips_muted_bridge']} vs ctrl={out[ds_name]['causal_perturbation']['seed_flips_muted_ctrl']} "
            f"(Δspread={out[ds_name]['causal_perturbation']['muted_bridge_spread'] - out[ds_name]['causal_perturbation']['orig_spread']:+.2f})",
            flush=True,
        )
    return out


def run_win_loss_case_studies() -> Dict[str, Dict]:
    """
    Inspect one win (CA-GrQc Constant-IC: GLIE-GT vs CELF) and one loss (CollegeMsg-T1 LT: CELF vs GLIE-GT):
    seed overlap, 1-hop reach, hop-by-hop cascade reach, and pairwise cascade redundancy.
    """
    from src.evaluate import load_trained_models

    print("\n=== [Diag 4] Win vs Loss Diagnostic Dissection ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    cases = [
        ("Win: CA-GrQc Const-0.10", assign_constant_cascade_probs(load_static_graph("CA-GrQc"), 0.10), "IC", 100, 200),
        ("Loss: CollegeMsg-T1 LT", load_dynamic_snapshots("CollegeMsg", num_snapshots=5)[0][1], "LT", 200, 300),
    ]
    out: Dict[str, Dict] = {}
    for label, G, kind, celf_mc, cand_lim in cases:
        sim = FastLTGraph(G) if kind == "LT" else FastICGraph(G)
        s_celf, _, _ = celf_seeds(G, 20, mc_sims=celf_mc, seed=42, candidate_limit=cand_lim, simulator=sim)
        s_gt, _, _ = neural_adaptive_select(glie_gt, G, 20, top_m_verify=8, device=str(DEVICE))

        overlap_n = len(set(s_celf) & set(s_gt))
        jacc = overlap_n / max(1, len(set(s_celf) | set(s_gt)))

        def _dissect(seeds: List[int]) -> Dict:
            one_hop_nbrs = set().union(*(set(G.successors(u)) for u in seeds)) - set(seeds)
            out_w_sum = sum(sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u)) for u in seeds)
            adj_sub = G.to_undirected().subgraph(seeds).number_of_edges()

            # Compute individual single-seed spreads vs union spread on 400 shared worlds for redundancy
            indiv_sum = 0.0
            union_sp = 0.0
            n_w = 400
            for world in live_worlds(sim, n_w, seed=77):
                u_reached = set()
                for u in seeds:
                    r = set(breadth_first_order(world, u, return_predecessors=False).tolist())
                    indiv_sum += len(r)
                    u_reached.update(r)
                union_sp += len(u_reached)
            indiv_mean = indiv_sum / n_w
            union_mean = union_sp / n_w
            redundancy_pct = 100.0 * (1.0 - union_mean / max(1e-9, indiv_mean))

            # Hop-by-hop IC reach when applicable
            hop_reach = {}
            if isinstance(sim, FastICGraph):
                rng = np.random.default_rng(77)
                acc = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
                for _ in range(400):
                    _, waves = sim.simulate_once(seeds, rng)
                    for h_idx, layer in enumerate(waves[1:], start=1):
                        acc[min(5, h_idx)] += len(layer)
                hop_reach = {("5+" if h == 5 else str(h)): round(v / 400.0, 2) for h, v in acc.items()}

            return {
                "unique_1hop_neighbors": len(one_hop_nbrs),
                "total_out_weight_sum": round(out_w_sum, 2),
                "adjacent_seed_edges": int(adj_sub),
                "sum_individual_spread": round(indiv_mean, 2),
                "joint_paired_spread": round(union_mean, 2),
                "cascade_overlap_pct": round(redundancy_pct, 2),
                "hop_reach_ic": hop_reach,
            }

        res_celf = _dissect(s_celf)
        res_gt = _dissect(s_gt)
        out[label] = {
            "seed_overlap_count": overlap_n,
            "seed_jaccard": round(jacc, 3),
            "fixed_world_CELF": res_celf,
            "GLIE_GT": res_gt,
        }
        print(
            f"  [{label}] overlap={overlap_n}/20 (J={jacc:.2f}) | "
            f"CELF joint={res_celf['joint_paired_spread']:.2f} (1hopN={res_celf['unique_1hop_neighbors']}, ov={res_celf['cascade_overlap_pct']:.1f}%) vs "
            f"GT joint={res_gt['joint_paired_spread']:.2f} (1hopN={res_gt['unique_1hop_neighbors']}, ov={res_gt['cascade_overlap_pct']:.1f}%)",
            flush=True,
        )
    return out


def run_fairness_extension(min_group_size: int = 20, k: int = 20) -> Dict:
    """
    Deliberate Fairness Extension on `email-Eu-core` using real SNAP organizational department labels:
    Reports total reach, per-group activated fraction, and least-served group fraction.
    """
    print("\n=== [Diag 5 / Ext] Group-Fair Influence Extension on email-Eu-core Departments ===", flush=True)
    from src.evaluate import load_trained_models

    _, glie_gt, _ = load_trained_models()
    gid_to_dept = load_email_eu_department_labels()
    # Cumulative active graph over all timestamps in email-Eu-core-temporal
    snaps = load_dynamic_snapshots("email-Eu-core-temporal", num_snapshots=1, cumulative=True)
    _, G = snaps[0]
    n = G.number_of_nodes()
    ic = FastICGraph(G)

    # Map local node -> ground-truth department
    loc_to_dept = {}
    dept_members: Dict[int, List[int]] = {}
    for lu in range(n):
        gid = int(G.nodes[lu].get("global_id", lu))
        if gid in gid_to_dept:
            d = gid_to_dept[gid]
            loc_to_dept[lu] = d
            dept_members.setdefault(d, []).append(lu)

    # Evaluate across departments with >= min_group_size active members so group fractions are meaningful
    eval_groups = {d: np.array(mems, dtype=np.int64) for d, mems in dept_members.items() if len(mems) >= min_group_size}

    s_deg, _ = degree_seeds(G, k)
    s_celf, _, _ = celf_seeds(G, k, mc_sims=150, seed=42, candidate_limit=250)
    s_gt, _, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, device=str(DEVICE))

    # Maximin Fair-Greedy baseline maximizing min_g activated_fraction(g) over 150 fixed live worlds
    worlds = list(live_worlds(ic, 150, seed=42))
    top_pool, _ = degree_seeds(G, min(120, n))
    reach_cache: Dict[int, List[np.ndarray]] = {}
    for u in top_pool:
        reach_cache[u] = [breadth_first_order(w, u, return_predecessors=False) for w in worlds]

    fair_seeds: List[int] = []
    covered = [np.zeros(n, dtype=bool) for _ in worlds]
    for _ in range(k):
        best_u, best_score = None, (-1.0, -1.0)
        for u in top_pool:
            if u in fair_seeds:
                continue
            grp_fracs = {d: 0.0 for d in eval_groups}
            tot_gain = 0.0
            for w_idx in range(len(worlds)):
                new_cov = covered[w_idx].copy()
                new_cov[reach_cache[u][w_idx]] = True
                tot_gain += float(np.sum(new_cov))
                for d, mems in eval_groups.items():
                    grp_fracs[d] += float(np.mean(new_cov[mems]))
            min_f = min(v / len(worlds) for v in grp_fracs.values())
            mean_r = tot_gain / len(worlds)
            score = (round(min_f, 5), mean_r)
            if score > best_score:
                best_score = score
                best_u = u
        if best_u is None:
            break
        fair_seeds.append(best_u)
        for w_idx in range(len(worlds)):
            covered[w_idx][reach_cache[best_u][w_idx]] = True

    # Shared 1,000-world evaluation of total reach + per-group activated fractions
    eval_worlds = list(live_worlds(ic, 1000, seed=777))
    candidates = {"Degree": s_deg, "CELF (Fixed-World)": s_celf, "GLIE-GT": s_gt, "Fair-Maximin": fair_seeds}
    results: Dict[str, Dict] = {}
    for m, sl in candidates.items():
        tot_reach = 0.0
        grp_sum = {d: 0.0 for d in eval_groups}
        for world in eval_worlds:
            act = np.zeros(n, dtype=bool)
            for s in sl:
                act[breadth_first_order(world, s, return_predecessors=False)] = True
            tot_reach += float(np.sum(act))
            for d, mems in eval_groups.items():
                grp_sum[d] += float(np.mean(act[mems]))
        grp_frac = {str(d): round(v / len(eval_worlds), 4) for d, v in sorted(grp_sum.items())}
        vals_only = list(grp_frac.values())
        results[m] = {
            "total_reach": round(tot_reach / len(eval_worlds), 2),
            "least_served_group_fraction": round(min(vals_only), 4),
            "mean_group_fraction": round(float(np.mean(vals_only)), 4),
            "max_min_group_disparity": round(max(vals_only) - min(vals_only), 4),
            "per_group_fractions": grp_frac,
        }
        print(
            f"  [Fairness | {m:18s}] reach={results[m]['total_reach']:6.2f} | "
            f"least_served_frac={results[m]['least_served_group_fraction']:.4f} | "
            f"disparity={results[m]['max_min_group_disparity']:.4f}",
            flush=True,
        )

    return {
        "dataset": "email-Eu-core-temporal (cumulative core + SNAP department labels)",
        "num_nodes": n,
        "num_eval_departments": len(eval_groups),
        "min_department_size": min_group_size,
        "department_sizes": {str(d): int(len(m)) for d, m in sorted(eval_groups.items())},
        "methods": results,
    }
