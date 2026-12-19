"""
Targeted Empirical Checks:
  1. Unclamped Residual Neural Logit Amplification (`exp(clamp(beta * (logits - mean), -2.5, 2.5))`)
     vs. bounded `[0, 1.05]` readout and Training-Free `4Hop-RR` on `MathOverflow` & `AskUbuntu`.
  2. Multi-Graph Cross-Regime Evaluation (`Constant-IC p=0.10` & `Linear Threshold`) across
     `MathOverflow`, `AskUbuntu`, and `Email-EuAll` for `IMM`, `Structural-RR`, `V1`, `V2`, `4Hop-RR`, and `GLIE-GT-RR (+Swap)`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.sparse import csr_matrix

from src.large_network_rr_benchmark import load_large_network_csr
from src.models import (
    adaptive_structural_rr_v1_select,
    adaptive_structural_rr_v2_select,
    build_glie_gt_lite,
    glie_gt_fast_marginal_rank,
    glie_gt_rr_select,
    structural_four_hop_rr_select,
)
from src.rr_native import (
    candidate_rr_seeds,
    csr_reverse_pagerank,
    csr_two_hop_scores,
    csr_weighted_degree_scores,
    imm_csr_seeds,
    paired_spread_csr_eval,
)
from src.run_manifest import CKPT_DIR, RESULTS_DIR


def estimate_lt_spread_csr(fwd_csr: csr_matrix, rev_csr: csr_matrix, seeds: List[int], trials: int = 120, seed: int = 1234) -> float:
    """Vectorized CSR Linear Threshold live-edge simulator for large graphs."""
    n = int(fwd_csr.shape[0])
    indptr, indices, data = fwd_csr.indptr, fwd_csr.indices, fwd_csr.data
    in_sum = np.asarray(rev_csr.sum(axis=1)).ravel()
    scale = np.where(in_sum > 1.0, 1.0 / in_sum, 1.0).astype(np.float32)

    rng = np.random.default_rng(seed)
    seed_arr = np.asarray(list(dict.fromkeys(int(s) for s in seeds if 0 <= int(s) < n)), dtype=np.int32)
    total = 0.0
    for _ in range(trials):
        thresh = rng.random(n, dtype=np.float32)
        active = np.zeros(n, dtype=bool)
        acc = np.zeros(n, dtype=np.float32)
        active[seed_arr] = True
        frontier = seed_arr
        while frontier.size > 0:
            sub = fwd_csr[frontier]
            if sub.nnz == 0:
                break
            targets = sub.indices
            weights = sub.data * scale[targets]
            inactive_mask = ~active[targets]
            if not np.any(inactive_mask):
                break
            t_in = targets[inactive_mask]
            w_in = weights[inactive_mask]
            np.add.at(acc, t_in, w_in)
            uniq_t = np.unique(t_in)
            newly = uniq_t[acc[uniq_t] >= thresh[uniq_t]]
            if newly.size == 0:
                break
            active[newly] = True
            frontier = newly
        total += float(active.sum())
    return round(total / max(1, trials), 2)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Residual neural scaling & cross-regime check")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory to write residual_and_regime_check.json")
    args = parser.parse_args(argv)
    ckpt = CKPT_DIR / "glie_gt_lite_rr.pt"
    model = build_glie_gt_lite(gate_hops=4)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    out: Dict[str, object] = {"residual_unclamped": {}, "cross_regime": {}}
    test_seeds = list(range(42, 52))

    # 1. Unclamped residual check on MathOverflow & AskUbuntu (10 seeds each)
    for net in ("MathOverflow", "AskUbuntu"):
        fwd, rev, _, _ = load_large_network_csr(net)
        print(f"[residual] Running unclamped check on {net} ...", flush=True)
        sets_4hop = []
        sets_v1 = []
        for s in test_seeds:
            sh, _, _ = structural_four_hop_rr_select(fwd_csr=fwd, rev_csr=rev, k=20, num_threads=8, seed=s, overlap_swap=False)
            sv1, _, _ = adaptive_structural_rr_v1_select(fwd_csr=fwd, rev_csr=rev, k=20, num_threads=8, seed=s)
            sets_4hop.append(sh)
            sets_v1.append(sv1)

        two_h = csr_two_hop_scores(fwd)
        w_deg = csr_weighted_degree_scores(fwd)
        r_pr = csr_reverse_pagerank(rev)

        res_net: Dict[str, object] = {}
        for beta in (1.0, 3.0):
            t0 = time.perf_counter()
            u_scores = glie_gt_fast_marginal_rank(model, fwd, rev, seeds=None, unclamped_beta=beta)
            rank_sec = time.perf_counter() - t0
            top_u = np.argpartition(-u_scores, 99)[:100]
            top_u = top_u[np.argsort(-u_scores[top_u], kind="stable")].tolist()
            seen = set(top_u)
            for arr, q in [(two_h, 150), (w_deg, 25), (r_pr, 25)]:
                ord_i = np.argsort(-arr, kind="stable")
                cnt = 0
                for u in ord_i:
                    ui = int(u)
                    if ui not in seen:
                        seen.add(ui)
                        top_u.append(ui)
                        cnt += 1
                        if cnt >= q:
                            break
            sets_u = []
            rr_times = []
            for s in test_seeds:
                su, rt_u, _ = candidate_rr_seeds(rev, top_u, k=20, eps=0.25, seed=s, max_rr=40000, num_threads=8)
                sets_u.append(su)
                rr_times.append(rank_sec + rt_u)
            mat = paired_spread_csr_eval(fwd, sets_u + sets_4hop + sets_v1, trials=1000, seed=77711, num_threads=8)
            sp_u = mat[:10].mean(axis=1)
            sp_4h = mat[10:20].mean(axis=1)
            sp_v1 = mat[20:30].mean(axis=1)
            ties_4h = sum(1 for a, b in zip(sets_u, sets_4hop) if a == b)
            diff_4h = sp_u - sp_4h
            ci_4h = 2.262157 * float(diff_4h.std(ddof=1)) / np.sqrt(10.0)
            res_net[f"beta_{beta:.1f}"] = {
                "unclamped_mean": round(float(sp_u.mean()), 2),
                "four_hop_mean": round(float(sp_4h.mean()), 2),
                "v1_mean": round(float(sp_v1.mean()), 2),
                "diff_vs_4hop": round(float(diff_4h.mean()), 2),
                "ci95_vs_4hop": [round(float(diff_4h.mean() - ci_4h), 2), round(float(diff_4h.mean() + ci_4h), 2)],
                "ties_vs_4hop": ties_4h,
                "median_time_sec": round(float(np.median(rr_times)), 4),
            }
        out["residual_unclamped"][net] = res_net

    # 2. Cross-regime (Constant-IC p=0.10 & Linear Threshold) on MathOverflow, AskUbuntu, Email-EuAll
    for net in ("MathOverflow", "AskUbuntu", "Email-EuAll"):
        fwd_wc, rev_wc, _, _ = load_large_network_csr(net)
        print(f"[cross-regime] Running {net} Constant-IC + LT ...", flush=True)
        fwd_c = fwd_wc.copy()
        fwd_c.data = np.full_like(fwd_c.data, 0.10, dtype=np.float32)
        rev_c = fwd_c.T.tocsr().astype(np.float32)
        rev_c.sort_indices()

        s_imm, t_imm, _ = imm_csr_seeds(rev_c, k=20, eps=0.25, seed=42, max_rr=80000, num_threads=8)
        s_v1, t_v1, _ = adaptive_structural_rr_v1_select(fwd_csr=fwd_c, rev_csr=rev_c, k=20, num_threads=8, seed=42)
        s_v2, t_v2, _ = adaptive_structural_rr_v2_select(fwd_csr=fwd_c, rev_csr=rev_c, k=20, num_threads=8, seed=42)
        s_4h, t_4h, _ = structural_four_hop_rr_select(fwd_csr=fwd_c, rev_csr=rev_c, k=20, num_threads=8, seed=42, overlap_swap=False)
        s_gt, t_gt, _ = glie_gt_rr_select(model, fwd_csr=fwd_c, rev_csr=rev_c, k=20, num_threads=8, seed=42, overlap_swap=False)
        s_gtsw, t_gtsw, _ = glie_gt_rr_select(model, fwd_csr=fwd_c, rev_csr=rev_c, k=20, num_threads=8, seed=42, overlap_swap=True)
        mat_c = paired_spread_csr_eval(fwd_c, [s_imm, s_v1, s_v2, s_4h, s_gt, s_gtsw], trials=1000, seed=88811, num_threads=8)

        sw_v1, _, _ = adaptive_structural_rr_v1_select(fwd_csr=fwd_wc, rev_csr=rev_wc, k=20, num_threads=8, seed=42)
        sw_v2, _, _ = adaptive_structural_rr_v2_select(fwd_csr=fwd_wc, rev_csr=rev_wc, k=20, num_threads=8, seed=42)
        sw_4h, _, _ = structural_four_hop_rr_select(fwd_csr=fwd_wc, rev_csr=rev_wc, k=20, num_threads=8, seed=42, overlap_swap=False)
        sw_4hsw, _, _ = structural_four_hop_rr_select(fwd_csr=fwd_wc, rev_csr=rev_wc, k=20, num_threads=8, seed=42, overlap_swap=True)
        sw_gtsw, _, _ = glie_gt_rr_select(model, fwd_csr=fwd_wc, rev_csr=rev_wc, k=20, num_threads=8, seed=42, overlap_swap=True)

        lt_trials = 250 if net == "MathOverflow" else 100
        out["cross_regime"][net] = {
            "constant_ic_010": {
                "IMM-8T": {"spread": round(float(mat_c[0].mean()), 2), "time": round(t_imm, 4)},
                "Adaptive-V1": {"spread": round(float(mat_c[1].mean()), 2), "time": round(t_v1, 4)},
                "Adaptive-V2": {"spread": round(float(mat_c[2].mean()), 2), "time": round(t_v2, 4)},
                "4Hop-RR": {"spread": round(float(mat_c[3].mean()), 2), "time": round(t_4h, 4)},
                "GLIE-GT-RR": {"spread": round(float(mat_c[4].mean()), 2), "time": round(t_gt, 4)},
                "GLIE-GT-RR+Swap": {"spread": round(float(mat_c[5].mean()), 2), "time": round(t_gtsw, 4)},
            },
            "linear_threshold_transfer": {
                "Adaptive-V1": estimate_lt_spread_csr(fwd_wc, rev_wc, sw_v1, trials=lt_trials, seed=9101),
                "Adaptive-V2": estimate_lt_spread_csr(fwd_wc, rev_wc, sw_v2, trials=lt_trials, seed=9101),
                "4Hop-RR": estimate_lt_spread_csr(fwd_wc, rev_wc, sw_4h, trials=lt_trials, seed=9101),
                "4Hop+Swap": estimate_lt_spread_csr(fwd_wc, rev_wc, sw_4hsw, trials=lt_trials, seed=9101),
                "GLIE-GT-RR+Swap": estimate_lt_spread_csr(fwd_wc, rev_wc, sw_gtsw, trials=lt_trials, seed=9101),
            },
        }

    out_text = json.dumps(out, indent=2)
    out_path = RESULTS_DIR / "residual_and_regime_check.json"
    out_path.write_text(out_text, encoding="utf-8")
    if args.run_dir:
        from src.run_manifest import mark_run_artifact_fresh
        rd = Path(args.run_dir)
        rd_path = rd / "residual_and_regime_check.json"
        rd_path.parent.mkdir(parents=True, exist_ok=True)
        rd_path.write_text(out_text, encoding="utf-8")
        mark_run_artifact_fresh(rd, "residual_and_regime_check.json")
        print("DONE ->", rd_path)
    print("DONE ->", out_path)
    print(out_text)


if __name__ == "__main__":
    main()
