"""
Large-Scale CSR + Parallel RR Coverage Benchmark across 5 Massive Networks:
  1. MathOverflow      (24,759 N,   227,991 E)
  2. AskUbuntu        (157,222 N,   544,621 E)
  3. WikiTalk-tail1M  (310,628 N,   520,766 E)
  4. Email-EuAll      (265,214 N,   418,956 E)
  5. YouTube        (1,134,890 N, 5,975,248 E)

Compares identical paired live-edge worlds (1,000 trials, seed=23319, k=20):
  - Degree, Reverse PageRank
  - CELF (300 TwoHop, compiled C++ CSR)
  - IMM (C++ CSR, 1 thread vs 8 threads)
  - Structural-RR (Deg 50 + PR 50 + TwoHop 100, NO neural — explicit ablation)
  - TwoHop-RR (Top 300 TwoHop, NO neural — equal shortlist-size ablation)
  - GLIE-GT-RR (Lite-RR 100 + Struct 200, 1 thread vs 8 threads)
"""

from __future__ import annotations

import gzip
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix

from src.models import build_glie_gt_lite, glie_gt_fast_empty_mask_rank, glie_gt_rr_select
from src.rr_native import (
    celf_csr_seeds,
    csr_reverse_pagerank,
    csr_two_hop_scores,
    csr_weighted_degree_scores,
    imm_csr_seeds,
    paired_spread_csr_eval,
)
from src.run_manifest import CKPT_DIR, DATA_DIR, RESULTS_DIR, ROOT_DIR

EXTRA_CACHE_DIR = ROOT_DIR.parent / "Ripple Live" / "Benchmark tests" / "Large networks"

URLS = {
    "email-EuAll.txt.gz": "https://snap.stanford.edu/data/email-EuAll.txt.gz",
    "com-youtube.ungraph.txt.gz": "https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz",
}


def _find_or_download_gz(fname: str) -> Path:
    p_local = DATA_DIR / fname
    if p_local.exists() and p_local.stat().st_size > 0:
        return p_local
    p_ext = EXTRA_CACHE_DIR / fname
    if p_ext.exists() and p_ext.stat().st_size > 0:
        return p_ext
    if fname not in URLS:
        raise FileNotFoundError(f"Missing dataset archive {fname}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[large-rr] Downloading {fname} from {URLS[fname]} ...", flush=True)
    urllib.request.urlretrieve(URLS[fname], p_local)
    return p_local


def load_large_network_csr(name: str) -> Tuple[csr_matrix, csr_matrix, Dict[str, int]]:
    """
    Build weighted-cascade `(fwd_csr, rev_csr)` on dense contiguous IDs `0..N-1`
    directly in NumPy/SciPy (avoids building 1.13M Python dicts in NetworkX).
    """
    t0 = time.perf_counter()
    rows: List[int] = []
    cols: List[int] = []
    seen = set()

    if name == "MathOverflow":
        p = DATA_DIR / "sx-mathoverflow.txt"
        raw = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        src_lines = raw
    elif name == "AskUbuntu":
        p = DATA_DIR / "sx-askubuntu.txt.gz"
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
            src_lines = f.read().splitlines()
    elif name == "WikiTalk-tail1M":
        p = DATA_DIR / "wiki-talk-temporal.txt"
        from collections import deque
        dq: deque[str] = deque(maxlen=1_000_000)
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line and not line.startswith("#") and not line.startswith("%"):
                    dq.append(line)
        src_lines = list(dq)
    elif name == "Email-EuAll":
        gz = _find_or_download_gz("email-EuAll.txt.gz")
        with gzip.open(gz, "rt", encoding="utf-8", errors="ignore") as f:
            src_lines = f.read().splitlines()
    elif name == "YouTube":
        gz = _find_or_download_gz("com-youtube.ungraph.txt.gz")
        with gzip.open(gz, "rt", encoding="utf-8", errors="ignore") as f:
            src_lines = f.read().splitlines()
    else:
        raise ValueError(f"Unknown large network: {name}")

    is_sym = name == "YouTube"
    raw_u: List[int] = []
    raw_v: List[int] = []
    for line in src_lines:
        s = line.strip()
        if not s or s[0] in ("#", "%"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        u, v = int(parts[0]), int(parts[1])
        if u == v:
            continue
        raw_u.append(u)
        raw_v.append(v)
        if is_sym:
            raw_u.append(v)
            raw_v.append(u)

    arr_u = np.asarray(raw_u, dtype=np.int64)
    arr_v = np.asarray(raw_v, dtype=np.int64)
    uniq, inv = np.unique(np.concatenate([arr_u, arr_v]), return_inverse=True)
    n = int(len(uniq))
    m_raw = len(arr_u)
    u_dense = inv[:m_raw].astype(np.int32)
    v_dense = inv[m_raw:].astype(np.int32)

    # Deduplicate ordered pairs via packed int64 keys
    keys = u_dense.astype(np.int64) * np.int64(n) + v_dense.astype(np.int64)
    _, first_idx = np.unique(keys, return_index=True)
    u_e = u_dense[first_idx]
    v_e = v_dense[first_idx]
    del raw_u, raw_v, arr_u, arr_v, inv, keys, first_idx

    in_deg = np.bincount(v_e, minlength=n).astype(np.float32)
    probs = np.clip(1.0 / np.maximum(1.0, in_deg[v_e]), 0.01, 0.50).astype(np.float32)
    fwd = csr_matrix((probs, (u_e, v_e)), shape=(n, n), dtype=np.float32)
    fwd.sort_indices()
    rev = fwd.T.tocsr().astype(np.float32)
    rev.sort_indices()
    del u_e, v_e, probs

    return fwd, rev, {
        "nodes": n,
        "directed_edges": int(fwd.nnz),
        "load_sec": round(time.perf_counter() - t0, 3),
    }


def run_large_rr_benchmark(
    networks: Tuple[str, ...] = ("MathOverflow", "AskUbuntu", "WikiTalk-tail1M", "Email-EuAll", "YouTube"),
    k: int = 20,
    eval_trials: int = 1000,
    threads_multi: int = 8,
) -> Dict[str, Dict]:
    torch.set_num_threads(1)
    ckpt_p = CKPT_DIR / "glie_gt_lite_rr.pt"
    if not ckpt_p.exists():
        ckpt_p = CKPT_DIR / "glie_gt_lite_distilled.pt"
    lite_rr = build_glie_gt_lite()
    lite_rr.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
    lite_rr.eval()

    out: Dict[str, Dict] = {
        "checkpoint": ckpt_p.name,
        "k": k,
        "eval_trials": eval_trials,
        "threads_multi": threads_multi,
        "networks": {},
    }

    out_path = RESULTS_DIR / "large_network_rr_benchmark.json"
    for net_name in networks:
        print(f"\n[large-rr] Loading {net_name} ...", flush=True)
        fwd, rev, meta = load_large_network_csr(net_name)
        n = meta["nodes"]
        print(f"  -> {n:,} nodes, {meta['directed_edges']:,} directed edges ({meta['load_sec']:.2f}s)", flush=True)

        # Exact per-method structural scoring (timed cleanly inside selectors too!)
        w_deg = csr_weighted_degree_scores(fwd)
        two_h = csr_two_hop_scores(fwd)
        pr = csr_reverse_pagerank(rev)

        def _t_deg():
            t0 = time.perf_counter()
            s = np.argsort(-w_deg, kind="stable")[:k].tolist()
            return [int(x) for x in s], time.perf_counter() - t0, {}

        def _t_pr():
            t0 = time.perf_counter()
            s = np.argsort(-pr, kind="stable")[:k].tolist()
            return [int(x) for x in s], time.perf_counter() - t0, {}

        def _t_celf():
            t0 = time.perf_counter()
            th_c = np.argsort(-two_h, kind="stable")[: min(300, n)].tolist()
            s, c_t, st = celf_csr_seeds(fwd, th_c, k, mc_sims=100, seed=42)
            return s, time.perf_counter() - t0, st

        # Timed baseline selectors
        runs: Dict[str, Tuple[List[int], float, Dict]] = {}
        runs["Degree"] = _t_deg()
        runs["PageRank"] = _t_pr()
        runs["CELF-300 (C++ CSR)"] = _t_celf()
        runs["IMM (C++ CSR, 1T)"] = imm_csr_seeds(rev, k, eps=0.25, seed=42, max_rr=60000, num_threads=1)
        runs[f"IMM (C++ CSR, {threads_multi}T)"] = imm_csr_seeds(rev, k, eps=0.25, seed=42, max_rr=60000, num_threads=threads_multi)

        # Ablation 1: Structural-RR (unique 150 TwoHop + 75 Deg + 75 PR = 300, NO Neural, 1T)
        runs["Structural-RR (1T, NoNeural)"] = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=75, pr_k=75, two_hop_k=150,
            use_neural=False, eps=0.25, max_rr=40000, num_threads=1, seed=42,
        )
        runs["TwoHop-300 RR (1T, NoNeural)"] = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=0, pr_k=0, two_hop_k=300,
            use_neural=False, eps=0.25, max_rr=40000, num_threads=1, seed=42,
        )

        # Proposed GLIE-GT-RR (unique 100 Lite-RR + 150 TwoHop + 25 Deg + 25 PR = 300 -> C++ RR Coverage)
        runs["GLIE-GT-RR (1T)"] = glie_gt_rr_select(
            lite_rr, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=100, deg_k=25, pr_k=25, two_hop_k=150,
            use_neural=True, eps=0.25, max_rr=40000, num_threads=1, seed=42,
        )
        runs[f"GLIE-GT-RR ({threads_multi}T)"] = glie_gt_rr_select(
            lite_rr, fwd_csr=fwd, rev_csr=rev, k=k, neural_k=100, deg_k=25, pr_k=25, two_hop_k=150,
            use_neural=True, eps=0.25, max_rr=40000, num_threads=threads_multi, seed=42,
        )

        mnames = list(runs.keys())
        mat = paired_spread_csr_eval(
            fwd, [runs[m][0] for m in mnames], trials=eval_trials, seed=23319, num_threads=threads_multi
        )
        celf_idx = mnames.index("CELF-300 (C++ CSR)")
        celf_arr = mat[celf_idx].astype(np.float64)
        imm_seeds = set(runs["IMM (C++ CSR, 1T)"][0])
        celf_seeds_set = set(runs["CELF-300 (C++ CSR)"][0])

        net_res: Dict[str, Dict] = {}
        for idx, m in enumerate(mnames):
            arr = mat[idx].astype(np.float64)
            diff = arr - celf_arr
            sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
            ci = 1.96 * sd_d / np.sqrt(max(1, len(diff)))
            s_chosen = runs[m][0]
            net_res[m] = {
                "mean_spread": round(float(np.mean(arr)), 2),
                "diff_vs_celf": round(float(np.mean(diff)), 2),
                "ci95_diff": round(float(ci), 2),
                "runtime_sec": round(float(runs[m][1]), 4),
                "overlap_with_imm": len(set(s_chosen) & imm_seeds),
                "overlap_with_celf": len(set(s_chosen) & celf_seeds_set),
                "details": runs[m][2],
            }
            print(
                f"  [{net_name:15s}] {m:30s} | spread={net_res[m]['mean_spread']:9.2f} "
                f"({net_res[m]['diff_vs_celf']:+8.2f}) | t={net_res[m]['runtime_sec']:6.3f}s",
                flush=True,
            )

        out["networks"][net_name] = {**meta, "methods": net_res}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[large-rr] Saved complete benchmark -> {out_path}", flush=True)
    return out


if __name__ == "__main__":
    run_large_rr_benchmark()
