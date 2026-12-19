"""
Shortlist Recall & Pool Scaling Diagnostic on AskUbuntu and Email-EuAll.
Directly measures what fraction of IMM's 20 selected seeds fall inside
300-, 600-, and 1000-node structural shortlists and whether pool / RR-cap
expansion closes the gap against IMM-8T with V1 (`refine.hpp`) swaps.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.large_network_rr_benchmark import load_large_network_csr
from src.models import adaptive_structural_rr_v1_select, adaptive_structural_rr_v2_select
from src.rr_native import (
    _csr_ptrs,
    _ensure_lib,
    csr_reverse_pagerank,
    csr_two_hop_scores,
    csr_weighted_degree_scores,
    imm_csr_seeds,
    paired_spread_csr_eval,
)
from src.run_manifest import RESULTS_DIR
import ctypes


def _build_scaled_pool(fwd, rev, pool_total: int) -> List[int]:
    """Scale the V1 50%/25%/25% (two-hop / deg / rev-PR) distinct pool to `pool_total`."""
    q_two = pool_total // 2
    q_deg = pool_total // 4
    q_pr = pool_total - q_two - q_deg
    picked: Dict[int, None] = {}
    for scores, q in [
        (csr_two_hop_scores(fwd), q_two),
        (csr_weighted_degree_scores(fwd), q_deg),
        (csr_reverse_pagerank(rev), q_pr),
    ]:
        order = np.argsort(-scores, kind="stable")
        added = 0
        for u in order:
            ui = int(u)
            if ui not in picked:
                picked[ui] = None
                added += 1
                if added >= q:
                    break
    return list(picked)


def _solve_v1_on_pool(rev_csr, pool: List[int], k: int, seed: int, max_rr: int, threads: int = 8):
    lib = _ensure_lib()
    cand = np.ascontiguousarray(pool, dtype=np.int32)
    indptr, indices, data = _csr_ptrs(rev_csr)
    out = np.full(2 * k, -1, dtype=np.int32)
    stats = np.zeros(3, dtype=np.int32)
    rsec = ctypes.c_double(0.0)
    t0 = time.perf_counter()
    rr_used = lib.adaptive_rr_solve(
        int(rev_csr.shape[0]),
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cand.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(len(cand)),
        int(k),
        0.25,
        int(seed),
        int(max_rr),
        int(threads),
        0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        2,
        2,
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(rsec),
    )
    return out[k:].tolist(), time.perf_counter() - t0, int(rr_used)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Shortlist recall & pool scaling diagnostic")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory to write askubuntu_recall_diagnostic.json")
    args = parser.parse_args(argv)
    seeds = list(range(42, 52))
    out: Dict[str, object] = {"seeds": seeds, "networks": {}}

    for net in ("AskUbuntu", "Email-EuAll"):
        fwd, rev, _, _ = load_large_network_csr(net)
        print(f"[recall-diag] Analyzing {net} ...", flush=True)
        pools = {sz: _build_scaled_pool(fwd, rev, sz) for sz in (300, 600, 1000, 2000)}
        pool_sets = {sz: set(p) for sz, p in pools.items()}

        imm_sets, imm_t = [], []
        v1_sets, v1_t = [], []
        v2_sets, v2_t = [], []
        v2_40_sets, v2_40_t = [], []
        p600_sets, p600_t = [], []
        p1000_sets, p1000_t = [], []
        p2000_sets, p2000_t = [], []

        recall = {str(sz): [] for sz in (300, 600, 1000, 2000)}
        for s in seeds:
            si, ti, _ = imm_csr_seeds(rev, k=20, eps=0.25, seed=s, max_rr=80000, num_threads=8)
            imm_sets.append(si)
            imm_t.append(ti)
            si_set = set(si)
            for sz in (300, 600, 1000, 2000):
                recall[str(sz)].append(len(si_set & pool_sets[sz]))

            sv1, tv1, _ = adaptive_structural_rr_v1_select(fwd_csr=fwd, rev_csr=rev, k=20, seed=s, num_threads=8)
            v1_sets.append(sv1)
            v1_t.append(tv1)

            sv2, tv2, _ = adaptive_structural_rr_v2_select(fwd_csr=fwd, rev_csr=rev, k=20, seed=s, num_threads=8, cap=22000)
            v2_sets.append(sv2)
            v2_t.append(tv2)

            sv2_40, tv2_40, _ = adaptive_structural_rr_v2_select(fwd_csr=fwd, rev_csr=rev, k=20, seed=s, num_threads=8, cap=40000)
            v2_40_sets.append(sv2_40)
            v2_40_t.append(tv2_40)

            sp6, tp6, _ = _solve_v1_on_pool(rev, pools[600], k=20, seed=s, max_rr=40000, threads=8)
            p600_sets.append(sp6)
            p600_t.append(tp6)

            sp1k, tp1k, _ = _solve_v1_on_pool(rev, pools[1000], k=20, seed=s, max_rr=40000, threads=8)
            p1000_sets.append(sp1k)
            p1000_t.append(tp1k)

            sp2k, tp2k, _ = _solve_v1_on_pool(rev, pools[2000], k=20, seed=s, max_rr=80000, threads=8)
            p2000_sets.append(sp2k)
            p2000_t.append(tp2k)

        all_sets = imm_sets + v1_sets + v2_sets + v2_40_sets + p600_sets + p1000_sets + p2000_sets
        mat = paired_spread_csr_eval(fwd, all_sets, trials=1000, seed=94211, num_threads=8)
        means = mat.mean(axis=1)

        def _summarize(idx_start: int, times: List[float], ref: np.ndarray) -> Dict[str, object]:
            sp = means[idx_start : idx_start + 10]
            diff = sp - ref
            ci = 2.262157 * float(diff.std(ddof=1)) / np.sqrt(10.0)
            return {
                "spread_mean": round(float(sp.mean()), 2),
                "median_time_sec": round(float(np.median(times)), 4),
                "diff_vs_imm": round(float(diff.mean()), 2),
                "ci95_vs_imm": [round(float(diff.mean() - ci), 2), round(float(diff.mean() + ci), 2)],
            }

        ref_imm = means[:10]
        out["networks"][net] = {
            "imm_seed_recall_out_of_20": {sz: round(float(np.mean(vals)), 2) for sz, vals in recall.items()},
            "imm_seed_recall_min_max": {sz: [int(min(vals)), int(max(vals))] for sz, vals in recall.items()},
            "methods": {
                "IMM-8T": _summarize(0, imm_t, ref_imm),
                "V1-300": _summarize(10, v1_t, ref_imm),
                "V2-22K": _summarize(20, v2_t, ref_imm),
                "V2-40K": _summarize(30, v2_40_t, ref_imm),
                "V1-Pool600": _summarize(40, p600_t, ref_imm),
                "V1-Pool1000": _summarize(50, p1000_t, ref_imm),
                "V1-Pool2000-80K": _summarize(60, p2000_t, ref_imm),
            },
        }

    out_text = json.dumps(out, indent=2)
    p = RESULTS_DIR / "askubuntu_recall_diagnostic.json"
    p.write_text(out_text, encoding="utf-8")
    if args.run_dir:
        from src.run_manifest import mark_run_artifact_fresh
        rd = Path(args.run_dir)
        rd_p = rd / "askubuntu_recall_diagnostic.json"
        rd_p.parent.mkdir(parents=True, exist_ok=True)
        rd_p.write_text(out_text, encoding="utf-8")
        mark_run_artifact_fresh(rd, "askubuntu_recall_diagnostic.json")
        print("DONE ->", rd_p)
    print("DONE ->", p)
    print(out_text)


if __name__ == "__main__":
    main()
