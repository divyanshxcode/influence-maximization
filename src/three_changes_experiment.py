"""
Experiments and training pipeline for the three requested improvements:
  Change 1: Same-checkpoint block_size in {2, 1, 4} at k=5 (3 rounds at b=2 vs 5 at b=1, 2 at b=4), zero retraining.
  Change 2: Prospective tomorrow-target training (input G_t -> simulation target on G_{t+1} only during training).
  Change 3: Offline Class-A vs Class-B marginal-gain training examples (incremental reach after Class-A seed).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon

from src.baselines import degree_seeds
from src.convincing_benchmarks import DEVICE
from src.data_loader import (
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
    load_static_graph,
)
from src.ic_simulator import FastICGraph
from src.models import GLIEGraphTransformer, align_prev_node_states, graph_to_tensor_data, neural_adaptive_select
from src.prospective_dynamic import load_prefix_and_future_splits, paired_reach_per_world, select_prospective_seeds
from src.run_manifest import CKPT_DIR, RESULTS_DIR, create_run_dir, write_run_manifest
from src.train import (
    build_marginal_contrastive_dataset,
    build_prospective_tomorrow_dataset,
    build_synthetic_dataset,
    evaluate_dataset,
    evaluate_marginal_contrast_accuracy,
    train_single_model,
)


def _intra_block_overlap_rate(G: nx.DiGraph, seeds: List[int]) -> float:
    """Pairwise Jaccard overlap of 1-hop neighborhoods across selected seeds (proxy for overlapping friends)."""
    if len(seeds) < 2:
        return 0.0
    nbrs = [set(G.successors(u)) | {u} for u in seeds]
    vals = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            union_sz = len(nbrs[i] | nbrs[j])
            vals.append(len(nbrs[i] & nbrs[j]) / union_sz if union_sz else 0.0)
    return round(100.0 * float(np.mean(vals)), 2)


def run_change1_block_size_no_retrain(glie_gt: GLIEGraphTransformer, k: int = 5) -> Dict:
    """
    Change 1: Same checkpoint (glie_gt.pt, zero retraining), comparing block_size in {2, 1, 4}
    with budget k=5 (3 rounds for b=2, 5 rounds for b=1, 2 rounds for b=4).
    """
    print(f"\n=== [Change 1] Same-Checkpoint Block Size {1, 2, 4} at k={k} (Zero Retraining) ===", flush=True)
    torch.set_num_threads(1)

    static_out: Dict[str, Dict] = {}
    for ds_name in ("ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"):
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        # Warm up cache once
        _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=2, device=str(DEVICE))

        seeds_by_b: Dict[int, List[int]] = {}
        rts_by_b: Dict[int, float] = {}
        ov_by_b: Dict[int, float] = {}
        for b in (2, 1, 4):
            times = []
            picks = []
            for _ in range(3):
                s, rt, _ = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=b, device=str(DEVICE))
                picks = s
                times.append(rt)
            seeds_by_b[b] = picks
            rts_by_b[b] = round(float(np.median(times)), 4)
            ov_by_b[b] = _intra_block_overlap_rate(G, picks)

        order_b = [1, 2, 4]
        bmeans = np.zeros((3, 5), dtype=np.float64)
        for rep in range(5):
            arr = paired_reach_per_world(ic, [seeds_by_b[b] for b in order_b], trials=400, seed=1100 + rep)
            bmeans[:, rep] = arr.mean(axis=1)

        ds_entry: Dict[str, Dict] = {}
        for idx, b in enumerate(order_b):
            rounds = int(math.ceil(k / b))
            diff = bmeans[idx] - bmeans[0]
            ds_entry[f"b={b}"] = {
                "block_size": b,
                "rounds": rounds,
                "mean_2k": round(float(np.mean(bmeans[idx])), 2),
                "std_5block": round(float(np.std(bmeans[idx])), 2),
                "diff_vs_b1": round(float(np.mean(diff)), 2),
                "runtime_sec": rts_by_b[b],
                "speedup_vs_b1": round(rts_by_b[1] / max(1e-6, rts_by_b[b]), 2),
                "neighbor_overlap_pct": ov_by_b[b],
                "seeds": seeds_by_b[b],
            }
            print(
                f"  [Static k={k} | {ds_name:12s} | b={b} ({rounds} rnds)] "
                f"spread={ds_entry[f'b={b}']['mean_2k']:7.2f} (Δb1={ds_entry[f'b={b}']['diff_vs_b1']:+5.2f}) | "
                f"time={rts_by_b[b]:.3f}s ({ds_entry[f'b={b}']['speedup_vs_b1']:.2f}x) | nbr_ov={ov_by_b[b]:.1f}%",
                flush=True,
            )
        static_out[ds_name] = ds_entry

    # Prospective Dynamic (equal_events, k=5) across b in {2, 1, 4}
    prosp_out: Dict[str, Dict] = {}
    for ds_name in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
        _, decisions = load_prefix_and_future_splits(ds_name, num_windows=5, window_mode="equal_events")
        order_b = [1, 2, 4]
        block_agg = {b: [] for b in order_b}
        rt_agg = {b: [] for b in order_b}
        ov_agg = {b: [] for b in order_b}
        for dec in decisions:
            G_obs = dec["observed_graph"]
            G_fut = dec["future_window_graph"]
            sim_fut = FastICGraph(G_fut)
            g_to_loc = dec["g_to_loc"]
            s_by_b = []
            for b in order_b:
                gids, rt, _ = select_prospective_seeds(
                    "GLIE-GT (NoMem)", dec, k, glie_gt=glie_gt, block_size=b
                )
                s_by_b.append(gids)
                rt_agg[b].append(rt)
                ov_agg[b].append(_intra_block_overlap_rate(G_obs, [g_to_loc[g] for g in gids]))
            step_bmeans = np.zeros((3, 5), dtype=np.float64)
            for rep in range(5):
                arr = paired_reach_per_world(sim_fut, s_by_b, trials=150, seed=1300 + dec["decision_step"] * 10 + rep)
                step_bmeans[:, rep] = arr.mean(axis=1)
            for idx, b in enumerate(order_b):
                block_agg[b].append(step_bmeans[idx])

        b1_blocks = np.mean(block_agg[1], axis=0)
        ds_p: Dict[str, Dict] = {}
        for b in order_b:
            bm = np.mean(block_agg[b], axis=0)
            ds_p[f"b={b}"] = {
                "block_size": b,
                "rounds": int(math.ceil(k / b)),
                "mean_future_spread": round(float(np.mean(bm)), 2),
                "diff_vs_b1": round(float(np.mean(bm - b1_blocks)), 2),
                "mean_runtime_sec": round(float(np.mean(rt_agg[b])), 4),
                "speedup_vs_b1": round(float(np.mean(rt_agg[1])) / max(1e-6, float(np.mean(rt_agg[b]))), 2),
                "neighbor_overlap_pct": round(float(np.mean(ov_agg[b])), 2),
            }
            print(
                f"  [Prosp  k={k} | {ds_name:22s} | b={b}] "
                f"spread={ds_p[f'b={b}']['mean_future_spread']:7.2f} (Δb1={ds_p[f'b={b}']['diff_vs_b1']:+5.2f}) | "
                f"t={ds_p[f'b={b}']['mean_runtime_sec']:.3f}s ({ds_p[f'b={b}']['speedup_vs_b1']:.2f}x) | ov={ds_p[f'b={b}']['neighbor_overlap_pct']:.1f}%",
                flush=True,
            )
        prosp_out[ds_name] = ds_p

    return {"budget_k": k, "static": static_out, "prospective_equal_events": prosp_out}


def train_and_evaluate_changes2_and3(force_retrain: bool = False) -> Dict:
    """
    Changes 2 & 3:
      - Build evolving synthetic sequences (G_t -> target simulated on tomorrow G_{t+1}).
      - Build offline Class-A vs Class-B marginal-gain contrastive examples.
      - Train `glie_gt_tomorrow.pt` (Change 2 only) and `glie_gt_tomorrow_marginal.pt` (Changes 2+3).
      - Benchmark against original `glie_gt.pt` on:
          (a) Synthetic next-period validation MAE & Class-B vs Class-A contrast accuracy,
          (b) Strictly causal prospective SNAP (k=5 b=2 AND k=15 b=2) under equal_events & equal_duration,
          (c) Static paired k=5 b=2 & k=20 b=1 inference-cost parity.
    """
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    graphs = generate_synthetic_training_graphs(num_graphs=88, min_nodes=60, max_nodes=240, seed=42)
    train_graphs, val_graphs = graphs[:72], graphs[72:]
    train_static = build_synthetic_dataset(train_graphs, samples_per_graph=16, mc_sims=150, seed=101)
    val_static = build_synthetic_dataset(val_graphs, samples_per_graph=16, mc_sims=150, seed=202)

    # Synthetic evolving sequences split into 18 train sequences + 6 held-out val sequences
    all_seqs = generate_synthetic_temporal_sequences(num_sequences=24, num_steps=4, num_nodes=125, seed=505)
    train_seqs, val_seqs = all_seqs[:18], all_seqs[18:]
    tom_train = build_prospective_tomorrow_dataset(train_seqs, samples_per_step=12, mc_sims=200, seed=707)
    tom_val_seqs = build_prospective_tomorrow_dataset(val_seqs, samples_per_step=12, mc_sims=200, seed=808)
    tom_val_flat = [(gt, m, tgt) for seq in tom_val_seqs for (_, gt, m, tgt, _) in seq]

    # Build evolving SBM pairs (G_t -> G_{t+1}) + static SBM for Change 3 Class-A vs Class-B examples
    evolving_sbm_pairs = [
        (seq[t], seq[t + 1])
        for s_idx, seq in enumerate(train_seqs)
        if s_idx % 2 == 1
        for t in range(len(seq) - 1)
    ]
    evolving_val_pairs = [
        (seq[t], seq[t + 1])
        for s_idx, seq in enumerate(val_seqs)
        if s_idx % 2 == 1
        for t in range(len(seq) - 1)
    ]
    tr_contrast = build_marginal_contrastive_dataset(
        num_graphs=28, min_nodes=75, max_nodes=165, pairs_per_graph=10, mc_sims=200, seed=909
    ) + build_marginal_contrastive_dataset(
        pairs_per_graph=8, mc_sims=200, seed=919, evolving_pairs=evolving_sbm_pairs
    )
    va_contrast = build_marginal_contrastive_dataset(
        num_graphs=12, min_nodes=80, max_nodes=160, pairs_per_graph=10, mc_sims=200, seed=1009
    ) + build_marginal_contrastive_dataset(
        pairs_per_graph=8, mc_sims=200, seed=1019, evolving_pairs=evolving_val_pairs
    )

    p_orig = CKPT_DIR / "glie_gt.pt"
    p_tom = CKPT_DIR / "glie_gt_tomorrow.pt"
    p_tm = CKPT_DIR / "glie_gt_tomorrow_marginal.pt"

    m_orig = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
    m_orig.load_state_dict(torch.load(p_orig, map_location=DEVICE, weights_only=True))
    m_orig.eval()

    train_meta: Dict[str, Dict] = {}
    if force_retrain or not p_tom.exists():
        print("\n=== [Change 2 Training] GLIE-GT Tomorrow-Trained (G_t -> target on G_{t+1}) ===", flush=True)
        torch.manual_seed(42)
        m_tom = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
        h_tom = train_single_model(
            "GLIE-GT-Tomorrow",
            m_tom,
            train_static,
            tom_val_flat,
            temporal_seqs=tom_train,
            epochs=45,
            lr=2e-3,
            seed=42,
        )
        torch.save(m_tom.state_dict(), p_tom)
        train_meta["GLIE-GT (Tomorrow)"] = {"train_time_sec": h_tom["train_time_sec"][0], "val_tomorrow_mae": h_tom["best_val_mae"][0]}
    else:
        m_tom = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
        m_tom.load_state_dict(torch.load(p_tom, map_location=DEVICE, weights_only=True))
        train_meta["GLIE-GT (Tomorrow)"] = {"train_time_sec": 0.0}
    m_tom.eval()

    if force_retrain or not p_tm.exists():
        print("\n=== [Change 2+3 Training] GLIE-GT Tomorrow + Class-A/B Marginal Contrast ===", flush=True)
        torch.manual_seed(42)
        m_tm = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
        h_tm = train_single_model(
            "GLIE-GT-Tomorrow+Marginal",
            m_tm,
            train_static,
            tom_val_flat,
            temporal_seqs=tom_train,
            marginal_contrast_data=tr_contrast,
            epochs=45,
            lr=2e-3,
            seed=42,
        )
        torch.save(m_tm.state_dict(), p_tm)
        train_meta["GLIE-GT (Tomorrow+Marginal)"] = {"train_time_sec": h_tm["train_time_sec"][0], "val_tomorrow_mae": h_tm["best_val_mae"][0]}
    else:
        m_tm = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
        m_tm.load_state_dict(torch.load(p_tm, map_location=DEVICE, weights_only=True))
        train_meta["GLIE-GT (Tomorrow+Marginal)"] = {"train_time_sec": 0.0}
    m_tm.eval()

    # Synthetic diagnostics: Next-period MAE & Class-A vs Class-B Contrastive Marginal Accuracy
    loss_fn = torch.nn.SmoothL1Loss(beta=2.0)
    models_cmp = {
        "GLIE-GT (Same-Graph)": m_orig,
        "GLIE-GT (Tomorrow)": m_tom,
        "GLIE-GT (Tomorrow+Marginal)": m_tm,
    }
    synth_eval: Dict[str, Dict] = {}
    print("\n=== [Synthetic Verification] Tomorrow MAE & Class-A vs Class-B Marginal Accuracy ===", flush=True)
    for m_name, mod in models_cmp.items():
        _, s_mae, _ = evaluate_dataset(mod, val_static, loss_fn)
        _, t_mae, t_mape = evaluate_dataset(mod, tom_val_flat, loss_fn)
        c_eval = evaluate_marginal_contrast_accuracy(mod, va_contrast)
        synth_eval[m_name] = {
            "static_val_mae": round(s_mae, 4),
            "tomorrow_val_mae": round(t_mae, 4),
            "tomorrow_val_mape": round(t_mape, 2),
            **c_eval,
        }
        print(
            f"  [{m_name:28s}] static_mae={s_mae:.3f} | tomorrow_mae={t_mae:.3f} ({t_mape:.1f}%) | "
            f"class_B_pref_acc={c_eval['contrast_accuracy_pct']:.1f}% | marg_mae={c_eval['marginal_gain_mae']:.3f}",
            flush=True,
        )

    # Real Prospective SNAP Evaluation (single thread) comparing Same-Graph vs Tomorrow vs Tomorrow+Marginal (b=2, k=5 & k=15)
    torch.set_num_threads(1)
    prosp_cmp: Dict[str, Dict] = {}
    print("\n=== [Real SNAP Prospective Comparison] b=2 Across k=5 & k=15 ===", flush=True)
    for ds_name in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
        prosp_cmp[ds_name] = {}
        for mode in ("equal_events", "equal_duration"):
            _, decisions = load_prefix_and_future_splits(ds_name, num_windows=5, window_mode=mode)
            prosp_cmp[ds_name][mode] = {}
            for k_val in (5, 15):
                pol_order = ["Degree", "GLIE-GT (Same-Graph)", "GLIE-GT (Tomorrow)", "GLIE-GT (Tomorrow+Marginal)"]
                block_agg = {p: [] for p in pol_order}
                rt_agg = {p: [] for p in pol_order}
                inact_agg = {p: [] for p in pol_order}
                ov_agg = {p: [] for p in pol_order}
                mc_t = 100 if "sx" in ds_name else 200

                # Track carry-over state per neural variant cleanly
                state_mem = {p: {"h": None, "G": None, "gids": set(), "deg": {}} for p in pol_order if p != "Degree"}
                for dec in decisions:
                    G_obs = dec["observed_graph"]
                    G_fut = dec["future_window_graph"]
                    active_fut = dec["future_window_active_senders"]
                    sim_fut = FastICGraph(G_fut)
                    g_to_loc = dec["g_to_loc"]
                    seeds_list = []
                    for pol in pol_order:
                        if pol == "Degree":
                            gids, rt, _ = select_prospective_seeds("Degree", dec, k_val)
                        else:
                            mod = models_cmp[pol]
                            sm = state_mem[pol]
                            gids, rt, extra = select_prospective_seeds(
                                "GLIE-GT (Mem)",
                                dec,
                                k_val,
                                glie_gt=mod,
                                prev_global_seeds=sm["gids"],
                                prev_global_outdeg=sm["deg"],
                                prev_obs_graph=sm["G"],
                                prev_node_state=sm["h"],
                                block_size=2,
                            )
                            sm["h"] = extra.get("next_h")
                            sm["deg"] = extra.get("next_deg", {})
                            sm["gids"] = set(gids)
                            sm["G"] = G_obs
                        seeds_list.append(gids)
                        rt_agg[pol].append(rt)
                        inact_agg[pol].append(100.0 * sum(1 for g in gids if g not in active_fut) / max(1, len(gids)))
                        ov_agg[pol].append(_intra_block_overlap_rate(G_obs, [g_to_loc[g] for g in gids]))

                    step_bm = np.zeros((len(pol_order), 5), dtype=np.float64)
                    for rep in range(5):
                        arr = paired_reach_per_world(sim_fut, seeds_list, trials=mc_t, seed=1500 + dec["decision_step"] * 20 + rep)
                        step_bm[:, rep] = arr.mean(axis=1)
                    for idx, pol in enumerate(pol_order):
                        block_agg[pol].append(step_bm[idx])

                base_blocks = np.mean(block_agg["GLIE-GT (Same-Graph)"], axis=0)
                k_summary: Dict[str, Dict] = {}
                for pol in pol_order:
                    bm = np.mean(block_agg[pol], axis=0)
                    diff = bm - base_blocks
                    p_val = None
                    if pol != "GLIE-GT (Same-Graph)":
                        try:
                            _, pv = wilcoxon(bm, base_blocks)
                            p_val = round(float(pv), 4)
                        except ValueError:
                            p_val = 1.0
                    k_summary[pol] = {
                        "mean_future_spread": round(float(np.mean(bm)), 2),
                        "diff_vs_same_graph": round(float(np.mean(diff)), 2),
                        "wilcoxon_p_vs_same_graph": p_val,
                        "mean_runtime_sec": round(float(np.mean(rt_agg[pol])), 4),
                        "mean_inactive_pct": round(float(np.mean(inact_agg[pol])), 1),
                        "neighbor_overlap_pct": round(float(np.mean(ov_agg[pol])), 2),
                    }
                print(
                    f"  [{ds_name:22s} | {mode:14s} | k={k_val:2d}, b=2] "
                    f"Same={k_summary['GLIE-GT (Same-Graph)']['mean_future_spread']:.2f} | "
                    f"Tomorrow={k_summary['GLIE-GT (Tomorrow)']['mean_future_spread']:.2f} "
                    f"({k_summary['GLIE-GT (Tomorrow)']['diff_vs_same_graph']:+.2f}) | "
                    f"Tom+Marg={k_summary['GLIE-GT (Tomorrow+Marginal)']['mean_future_spread']:.2f} "
                    f"({k_summary['GLIE-GT (Tomorrow+Marginal)']['diff_vs_same_graph']:+.2f})",
                    flush=True,
                )
                prosp_cmp[ds_name][mode][f"k={k_val}"] = k_summary

    return {
        "train_meta": train_meta,
        "synthetic_verification": synth_eval,
        "prospective_snap_b2": prosp_cmp,
    }


def main() -> None:
    t0 = time.perf_counter()
    glie_gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
    glie_gt.load_state_dict(torch.load(CKPT_DIR / "glie_gt.pt", map_location=DEVICE, weights_only=True))
    glie_gt.eval()

    ch1 = run_change1_block_size_no_retrain(glie_gt, k=5)
    ch23 = train_and_evaluate_changes2_and3(force_retrain=False)

    payload = {
        "change1_block_sizes_no_retrain_k5": ch1,
        "changes2_and3_tomorrow_and_marginal": ch23,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_file = RESULTS_DIR / "three_changes_results.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    run_dir = create_run_dir("three_changes_experiment", set_as_paper_run=False)
    (run_dir / "three_changes_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_run_manifest(
        run_dir,
        tag="three_changes_experiment",
        datasets=["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc", "CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"],
        config={"change1_k": 5, "block_sizes": [1, 2, 4], "change2": "tomorrow G_{t+1} targets", "change3": "Class-A vs Class-B marginal contrast"},
        artifacts=["three_changes_results.json"],
    )
    print(f"\n[three-changes] Saved to {out_file} and immutable {run_dir} in {payload['total_runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
