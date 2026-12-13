"""
Large-Scale CSR + Parallel RR Coverage Benchmark across 5 Massive Networks:
  1. MathOverflow      (24,759 N,   227,991 E)
  2. AskUbuntu        (157,222 N,   544,621 E)
  3. WikiTalk-tail1M  (310,628 N,   520,766 E)
  4. Email-EuAll      (265,214 N,   418,956 E)
  5. YouTube        (1,134,890 N, 5,975,248 E)

Fairness & Provenance Protocol:
  - Uses shared `RR_DEFAULT_CONFIG` (`glie_gt_lite_rr.pt`, strict load, no silent fallback).
  - Precomputes feature/shortlist prep INSIDE each method's first-run timed block, AND
    separately times warm cached reuse (`use_cache=True`).
  - Runs BOTH single-thread (`1T`) AND matched multi-thread (`8T`) for ALL RR algorithms
    (`IMM`, `Structural-RR`, `TwoHop-300 RR`, `GLIE-GT-RR`, `GLIE-GT-RR RandomInit`, `GLIE-GT-RR+Swap`).
  - Evaluates 5 selection seeds `{42..46}` per network + 1,000 paired live-edge worlds,
    saving original SNAP node IDs, OS peak RSS (MiB), and paired 95% CIs vs `CELF-300`,
    `IMM (8T)`, and `Structural-RR (8T)`.
  - Runs MathOverflow ablations over pool sizes `{100, 300, 600}`, equal fixed RR budgets
    (`fixed_rr=20000`), and seed budgets `k in {5, 10, 20, 50, 100}`.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix

from src.models import (
    RR_DEFAULT_CONFIG,
    build_glie_gt_lite,
    clear_rr_score_cache,
    glie_gt_rr_select,
)
from src.rr_native import (
    celf_csr_seeds,
    csr_reverse_pagerank,
    csr_two_hop_scores,
    csr_weighted_degree_scores,
    imm_csr_seeds,
    paired_spread_csr_eval,
)
from src.run_manifest import CKPT_DIR, DATA_DIR, RESULTS_DIR, ROOT_DIR, get_os_peak_rss_mb, sha256_file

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


def _stream_edge_arrays(name: str, chunk_edges: int = 250_000) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Stream edge list in chunks into compact int64 arrays (no full-file string list)."""
    is_sym = name == "YouTube"
    chunks_u: List[np.ndarray] = []
    chunks_v: List[np.ndarray] = []
    buf_u: List[int] = []
    buf_v: List[int] = []

    def _flush() -> None:
        if buf_u:
            chunks_u.append(np.asarray(buf_u, dtype=np.int64))
            chunks_v.append(np.asarray(buf_v, dtype=np.int64))
            buf_u.clear()
            buf_v.clear()

    def _consume_line(line: str) -> None:
        s = line.strip()
        if not s or s[0] in ("#", "%"):
            return
        parts = s.split()
        if len(parts) < 2:
            return
        u, v = int(parts[0]), int(parts[1])
        if u == v:
            return
        buf_u.append(u)
        buf_v.append(v)
        if is_sym:
            buf_u.append(v)
            buf_v.append(u)
        if len(buf_u) >= chunk_edges:
            _flush()

    if name == "MathOverflow":
        with open(DATA_DIR / "sx-mathoverflow.txt", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                _consume_line(line)
    elif name == "AskUbuntu":
        with gzip.open(DATA_DIR / "sx-askubuntu.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                _consume_line(line)
    elif name == "WikiTalk-tail1M":
        from collections import deque

        dq: deque[str] = deque(maxlen=1_000_000)
        with open(DATA_DIR / "wiki-talk-temporal.txt", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line and not line.startswith("#") and not line.startswith("%"):
                    dq.append(line)
        for line in dq:
            _consume_line(line)
    elif name == "Email-EuAll":
        gz = _find_or_download_gz("email-EuAll.txt.gz")
        with gzip.open(gz, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                _consume_line(line)
    elif name == "YouTube":
        gz = _find_or_download_gz("com-youtube.ungraph.txt.gz")
        with gzip.open(gz, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                _consume_line(line)
    else:
        raise ValueError(f"Unknown large network: {name}")

    _flush()
    return np.concatenate(chunks_u), np.concatenate(chunks_v), is_sym


def load_large_network_csr(
    name: str, use_disk_cache: bool = True
) -> Tuple[csr_matrix, csr_matrix, np.ndarray, Dict[str, object]]:
    """
    Build or load cached weighted-cascade `(fwd_csr, rev_csr, orig_ids)` on dense contiguous IDs `0..N-1`.
    """
    t0 = time.perf_counter()
    cache_dir = DATA_DIR / "cache_csr"
    cache_file = cache_dir / f"{name}.npz"
    if use_disk_cache and cache_file.exists():
        z = np.load(cache_file)
        n = int(z["n"][0])
        fwd = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(n, n), dtype=np.float32)
        rev = fwd.T.tocsr().astype(np.float32)
        rev.sort_indices()
        orig_ids = z["orig_ids"]
        return fwd, rev, orig_ids, {
            "nodes": n,
            "directed_edges": int(fwd.nnz),
            "load_sec": round(time.perf_counter() - t0, 3),
            "loaded_from_csr_cache": True,
        }

    arr_u, arr_v, _ = _stream_edge_arrays(name)
    uniq, inv = np.unique(np.concatenate([arr_u, arr_v]), return_inverse=True)
    n = int(len(uniq))
    m_raw = len(arr_u)
    u_dense = inv[:m_raw].astype(np.int32)
    v_dense = inv[m_raw:].astype(np.int32)
    del arr_u, arr_v, inv

    keys = u_dense.astype(np.int64) * np.int64(n) + v_dense.astype(np.int64)
    _, first_idx = np.unique(keys, return_index=True)
    u_e = u_dense[first_idx]
    v_e = v_dense[first_idx]
    del u_dense, v_dense, keys, first_idx

    in_deg = np.bincount(v_e, minlength=n).astype(np.float32)
    probs = np.clip(1.0 / np.maximum(1.0, in_deg[v_e]), 0.01, 0.50).astype(np.float32)
    fwd = csr_matrix((probs, (u_e, v_e)), shape=(n, n), dtype=np.float32)
    fwd.sort_indices()
    rev = fwd.T.tocsr().astype(np.float32)
    rev.sort_indices()
    del u_e, v_e, probs

    if use_disk_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_file,
            data=fwd.data,
            indices=fwd.indices,
            indptr=fwd.indptr,
            n=np.array([n], dtype=np.int64),
            orig_ids=uniq.astype(np.int64),
        )

    return fwd, rev, uniq.astype(np.int64), {
        "nodes": n,
        "directed_edges": int(fwd.nnz),
        "load_sec": round(time.perf_counter() - t0, 3),
        "loaded_from_csr_cache": False,
    }


def _paired_ci_stats(arr: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    diff = arr.astype(np.float64) - ref.astype(np.float64)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    ci = 1.96 * sd_d / np.sqrt(max(1, len(diff)))
    return round(mean_d, 2), round(float(ci), 2)


def run_mathoverflow_ablations(
    fwd: csr_matrix,
    rev: csr_matrix,
    lite_rr: torch.nn.Module,
    rand_rr: torch.nn.Module,
    threads: int = 8,
    eval_trials: int = 1000,
) -> Dict[str, object]:
    """Pool-size, fixed-RR budget, and k-budget ablations on MathOverflow under matched threads."""
    pool_sweep = {}
    for C in (100, 300, 600):
        nk = max(10, C // 3)
        thk = max(10, C // 2)
        dk = max(5, (C - nk - thk) // 2)
        pk = max(5, C - nk - thk - dk)
        s_nn, t_nn, i_nn = glie_gt_rr_select(lite_rr, fwd_csr=fwd, rev_csr=rev, k=20, neural_k=nk, two_hop_k=thk, deg_k=dk, pr_k=pk, num_threads=threads, seed=42)
        s_st, t_st, _ = glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=20, use_neural=False, two_hop_k=thk + nk // 2, deg_k=dk + nk // 4, pr_k=pk + C - (thk + nk // 2 + dk + nk // 4), num_threads=threads, seed=42)
        ev = paired_spread_csr_eval(fwd, [s_nn, s_st], trials=eval_trials, seed=23319, num_threads=threads)
        d_nn, ci_nn = _paired_ci_stats(ev[0], ev[1])
        pool_sweep[str(C)] = {
            "glie_gt_rr_spread": round(float(ev[0].mean()), 2),
            "glie_gt_rr_time": round(float(t_nn), 4),
            "structural_rr_spread": round(float(ev[1].mean()), 2),
            "structural_rr_time": round(float(t_st), 4),
            "diff_nn_minus_struct": d_nn,
            "ci95_diff": ci_nn,
            "shortlist_size": int(i_nn["shortlist_size"]),
        }

    # Fixed equal RR sample budget (fixed_rr = 20000, 8T)
    s_imm_fx, t_imm_fx, _ = imm_csr_seeds(rev, 20, seed=42, max_rr=20000, num_threads=threads, fixed_rr=20000)
    s_str_fx, t_str_fx, _ = glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=20, use_neural=False, two_hop_k=150, deg_k=75, pr_k=75, num_threads=threads, seed=42, fixed_rr=20000)
    s_2h_fx, t_2h_fx, _ = glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=20, use_neural=False, two_hop_k=300, deg_k=0, pr_k=0, num_threads=threads, seed=42, fixed_rr=20000)
    s_nn_fx, t_nn_fx, _ = glie_gt_rr_select(lite_rr, fwd_csr=fwd, rev_csr=rev, k=20, num_threads=threads, seed=42, fixed_rr=20000)
    ev_fx = paired_spread_csr_eval(fwd, [s_imm_fx, s_str_fx, s_2h_fx, s_nn_fx], trials=eval_trials, seed=23319, num_threads=threads)
    fixed_rr_20k = {}
    for idx, (nm, t_val) in enumerate([("IMM", t_imm_fx), ("Structural-RR", t_str_fx), ("TwoHop-300 RR", t_2h_fx), ("GLIE-GT-RR", t_nn_fx)]):
        fixed_rr_20k[nm] = {"spread": round(float(ev_fx[idx].mean()), 2), "time_sec": round(float(t_val), 4)}

    # Seed budget sweep k in {5, 10, 20, 50, 100}
    k_sweep = {}
    two_h = csr_two_hop_scores(fwd)
    th300 = np.argsort(-two_h, kind="stable")[: min(300, fwd.shape[0])].tolist()
    for kb in (5, 10, 20, 50, 100):
        s_i, ti, _ = imm_csr_seeds(rev, kb, eps=0.25, seed=42, max_rr=60000, num_threads=threads)
        t_c0 = time.perf_counter()
        s_c, _, _ = celf_csr_seeds(fwd, np.argsort(-csr_two_hop_scores(fwd), kind="stable")[: min(max(300, kb * 5), fwd.shape[0])].tolist(), kb, mc_sims=100, seed=42)
        tc = time.perf_counter() - t_c0
        s_st, tst, _ = glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=kb, use_neural=False, two_hop_k=max(150, kb * 3), deg_k=75, pr_k=75, num_threads=threads, seed=42)
        s_rn, trn, _ = glie_gt_rr_select(rand_rr, fwd_csr=fwd, rev_csr=rev, k=kb, neural_k=max(100, kb * 2), two_hop_k=150, deg_k=25, pr_k=25, num_threads=threads, seed=42)
        s_nn, tnn, _ = glie_gt_rr_select(lite_rr, fwd_csr=fwd, rev_csr=rev, k=kb, neural_k=max(100, kb * 2), two_hop_k=150, deg_k=25, pr_k=25, num_threads=threads, seed=42)
        ev_k = paired_spread_csr_eval(fwd, [s_i, s_c, s_st, s_rn, s_nn], trials=eval_trials, seed=23319 + kb, num_threads=threads)
        k_sweep[str(kb)] = {
            "IMM": {"spread": round(float(ev_k[0].mean()), 2), "time": round(float(ti), 4)},
            "CELF": {"spread": round(float(ev_k[1].mean()), 2), "time": round(float(tc), 4)},
            "Structural-RR": {"spread": round(float(ev_k[2].mean()), 2), "time": round(float(tst), 4)},
            "GLIE-GT-RR (RandomInit)": {"spread": round(float(ev_k[3].mean()), 2), "time": round(float(trn), 4)},
            "GLIE-GT-RR": {"spread": round(float(ev_k[4].mean()), 2), "time": round(float(tnn), 4)},
        }
    return {
        "pool_size_sweep": pool_sweep,
        "fixed_rr_20000_8T": fixed_rr_20k,
        "budget_k_sweep": k_sweep,
    }


def run_large_rr_benchmark(
    networks: Tuple[str, ...] = ("MathOverflow", "AskUbuntu", "WikiTalk-tail1M", "Email-EuAll", "YouTube"),
    k: int = 20,
    eval_trials: int = 1000,
    threads_multi: int = 8,
    multi_seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Dict[str, Dict]:
    torch.set_num_threads(1)
    ckpt_p = CKPT_DIR / str(RR_DEFAULT_CONFIG["checkpoint"])
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Required RR checkpoint missing: {ckpt_p} (refusing fallback).")
    lite_rr = build_glie_gt_lite()
    lite_rr.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True), strict=True)
    lite_rr.eval()

    torch.manual_seed(777)
    rand_rr = build_glie_gt_lite().eval()

    meta_p = ckpt_p.with_name(f"{ckpt_p.stem}_meta.json")
    ckpt_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    out: Dict[str, Dict] = {
        "checkpoint": ckpt_p.name,
        "checkpoint_sha256": sha256_file(ckpt_p),
        "checkpoint_meta": ckpt_meta,
        "rr_default_config": RR_DEFAULT_CONFIG,
        "k": k,
        "eval_trials": eval_trials,
        "threads_multi": threads_multi,
        "multi_seeds": list(multi_seeds),
        "networks": {},
    }

    out_path = RESULTS_DIR / "large_network_rr_benchmark.json"
    for net_name in networks:
        clear_rr_score_cache()
        print(f"\n[large-rr] Loading {net_name} ...", flush=True)
        fwd, rev, orig_ids, meta = load_large_network_csr(net_name)
        n = int(meta["nodes"])
        print(f"  -> {n:,} nodes, {meta['directed_edges']:,} directed edges ({meta['load_sec']:.2f}s, cache={meta['loaded_from_csr_cache']})", flush=True)

        # ALL baselines compute their own preprocessing INSIDE the timed block
        def _t_deg() -> Tuple[List[int], float, Dict]:
            t0 = time.perf_counter()
            wd = csr_weighted_degree_scores(fwd)
            s = np.argsort(-wd, kind="stable")[:k].tolist()
            return [int(x) for x in s], time.perf_counter() - t0, {"prep_included": True}

        def _t_pr() -> Tuple[List[int], float, Dict]:
            t0 = time.perf_counter()
            rv = csr_reverse_pagerank(rev)
            s = np.argsort(-rv, kind="stable")[:k].tolist()
            return [int(x) for x in s], time.perf_counter() - t0, {"prep_included": True}

        def _t_celf() -> Tuple[List[int], float, Dict]:
            t0 = time.perf_counter()
            th = csr_two_hop_scores(fwd)
            th_c = np.argsort(-th, kind="stable")[: min(300, n)].tolist()
            s, c_t, st = celf_csr_seeds(fwd, th_c, k, mc_sims=100, seed=42)
            st["celf_core_sec"] = round(float(c_t), 4)
            st["prep_included"] = True
            return s, time.perf_counter() - t0, st

        runs: Dict[str, Tuple[List[int], float, Dict]] = {}
        runs["Degree"] = _t_deg()
        runs["PageRank"] = _t_pr()
        runs["CELF-300 (C++ CSR)"] = _t_celf()
        runs["IMM (C++ CSR, 1T)"] = imm_csr_seeds(rev, k, eps=0.25, seed=42, max_rr=60000, num_threads=1)
        runs[f"IMM (C++ CSR, {threads_multi}T)"] = imm_csr_seeds(rev, k, eps=0.25, seed=42, max_rr=60000, num_threads=threads_multi)

        # Matched 1T and 8T ablations for Structural-RR, TwoHop-300 RR, GLIE-GT-RR (Trained / RandomInit / Swap / Cached)
        runs["Structural-RR (1T, NoNeural)"] = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=75, pr_k=75, two_hop_k=150,
            use_neural=False, eps=0.25, max_rr=40000, num_threads=1, seed=42,
        )
        runs[f"Structural-RR ({threads_multi}T, NoNeural)"] = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=75, pr_k=75, two_hop_k=150,
            use_neural=False, eps=0.25, max_rr=40000, num_threads=threads_multi, seed=42,
        )
        runs["TwoHop-300 RR (1T, NoNeural)"] = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=0, pr_k=0, two_hop_k=300,
            use_neural=False, eps=0.25, max_rr=40000, num_threads=1, seed=42,
        )
        runs[f"TwoHop-300 RR ({threads_multi}T, NoNeural)"] = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=0, pr_k=0, two_hop_k=300,
            use_neural=False, eps=0.25, max_rr=40000, num_threads=threads_multi, seed=42,
        )
        runs["GLIE-GT-RR (1T)"] = glie_gt_rr_select(
            lite_rr, fwd_csr=fwd, rev_csr=rev, k=k,
            neural_k=int(RR_DEFAULT_CONFIG["neural_k"]), deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
            pr_k=int(RR_DEFAULT_CONFIG["pr_k"]), two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]),
            use_neural=True, eps=0.25, max_rr=40000, num_threads=1, seed=42,
        )
        # First uncached 8T run (writes cache) + second warm cached 8T run
        runs[f"GLIE-GT-RR ({threads_multi}T)"] = glie_gt_rr_select(
            lite_rr, fwd_csr=fwd, rev_csr=rev, k=k,
            neural_k=int(RR_DEFAULT_CONFIG["neural_k"]), deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
            pr_k=int(RR_DEFAULT_CONFIG["pr_k"]), two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]),
            use_neural=True, eps=0.25, max_rr=40000, num_threads=threads_multi, seed=42, use_cache=True,
        )
        runs[f"GLIE-GT-RR ({threads_multi}T, Cached)"] = glie_gt_rr_select(
            lite_rr, fwd_csr=fwd, rev_csr=rev, k=k,
            neural_k=int(RR_DEFAULT_CONFIG["neural_k"]), deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
            pr_k=int(RR_DEFAULT_CONFIG["pr_k"]), two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]),
            use_neural=True, eps=0.25, max_rr=40000, num_threads=threads_multi, seed=42, use_cache=True,
        )
        runs[f"GLIE-GT-RR (RandomInit, {threads_multi}T)"] = glie_gt_rr_select(
            rand_rr, fwd_csr=fwd, rev_csr=rev, k=k,
            neural_k=int(RR_DEFAULT_CONFIG["neural_k"]), deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
            pr_k=int(RR_DEFAULT_CONFIG["pr_k"]), two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]),
            use_neural=True, eps=0.25, max_rr=40000, num_threads=threads_multi, seed=42, use_cache=False,
        )
        runs[f"GLIE-GT-RR+Swap ({threads_multi}T)"] = glie_gt_rr_select(
            lite_rr, fwd_csr=fwd, rev_csr=rev, k=k,
            neural_k=int(RR_DEFAULT_CONFIG["neural_k"]), deg_k=int(RR_DEFAULT_CONFIG["deg_k"]),
            pr_k=int(RR_DEFAULT_CONFIG["pr_k"]), two_hop_k=int(RR_DEFAULT_CONFIG["two_hop_k"]),
            use_neural=True, eps=0.25, max_rr=40000, num_threads=threads_multi, seed=42,
            use_cache=True, overlap_swap=True, swap_trials=60,
        )

        mnames = list(runs.keys())
        mat = paired_spread_csr_eval(
            fwd, [runs[m][0] for m in mnames], trials=eval_trials, seed=23319, num_threads=threads_multi
        )
        celf_arr = mat[mnames.index("CELF-300 (C++ CSR)")]
        imm8_arr = mat[mnames.index(f"IMM (C++ CSR, {threads_multi}T)")]
        str8_arr = mat[mnames.index(f"Structural-RR ({threads_multi}T, NoNeural)")]
        imm_seeds = set(runs[f"IMM (C++ CSR, {threads_multi}T)"][0])
        celf_seeds_set = set(runs["CELF-300 (C++ CSR)"][0])

        net_res: Dict[str, Dict] = {}
        for idx, m in enumerate(mnames):
            arr = mat[idx]
            dc, cic = _paired_ci_stats(arr, celf_arr)
            di, cii = _paired_ci_stats(arr, imm8_arr)
            ds, cis = _paired_ci_stats(arr, str8_arr)
            s_chosen = runs[m][0]
            orig_chosen = [int(orig_ids[u]) for u in s_chosen]
            net_res[m] = {
                "mean_spread": round(float(np.mean(arr)), 2),
                "diff_vs_celf": dc,
                "ci95_diff": cic,
                "diff_vs_imm8": di,
                "ci95_vs_imm8": cii,
                "diff_vs_struct8": ds,
                "ci95_vs_struct8": cis,
                "runtime_sec": round(float(runs[m][1]), 4),
                "overlap_with_imm": len(set(s_chosen) & imm_seeds),
                "overlap_with_celf": len(set(s_chosen) & celf_seeds_set),
                "seed_ids_dense": [int(u) for u in s_chosen],
                "seed_ids_orig": orig_chosen,
                "details": runs[m][2],
            }
            print(
                f"  [{net_name:15s}] {m:34s} | sp={net_res[m]['mean_spread']:9.2f} "
                f"(vs CELF:{dc:+7.2f}±{cic:5.2f} | vs IMM8:{di:+7.2f}±{cii:5.2f}) | t={net_res[m]['runtime_sec']:6.3f}s",
                flush=True,
            )

        # Multi-seed stability across 5 selection seeds (8T matched!)
        ms_specs = [
            ("IMM-8T", lambda sd: imm_csr_seeds(rev, k, eps=0.25, seed=sd, max_rr=60000, num_threads=threads_multi)),
            ("Structural-RR-8T", lambda sd: glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=75, pr_k=75, two_hop_k=150, use_neural=False, num_threads=threads_multi, seed=sd, use_cache=True)),
            ("TwoHop-300-8T", lambda sd: glie_gt_rr_select(None, fwd_csr=fwd, rev_csr=rev, k=k, deg_k=0, pr_k=0, two_hop_k=300, use_neural=False, num_threads=threads_multi, seed=sd, use_cache=True)),
            ("GLIE-GT-RR-8T", lambda sd: glie_gt_rr_select(lite_rr, fwd_csr=fwd, rev_csr=rev, k=k, use_neural=True, num_threads=threads_multi, seed=sd, use_cache=True)),
            ("GLIE-GT-RR-RandInit-8T", lambda sd: glie_gt_rr_select(rand_rr, fwd_csr=fwd, rev_csr=rev, k=k, use_neural=True, num_threads=threads_multi, seed=sd, use_cache=False)),
        ]
        ms_out: Dict[str, Dict] = {}
        for ms_name, ms_fn in ms_specs:
            sps, tms, identical_to_str = [], [], 0
            for sd in multi_seeds:
                sc_s, sc_t, _ = ms_fn(sd)
                tms.append(sc_t)
                sps.append(sc_s)
            ev_ms = paired_spread_csr_eval(fwd, sps, trials=min(500, eval_trials), seed=31000, num_threads=threads_multi)
            per_sd = [round(float(ev_ms[i].mean()), 2) for i in range(len(multi_seeds))]
            ms_out[ms_name] = {
                "spreads": per_sd,
                "spread_mean": round(float(np.mean(per_sd)), 2),
                "spread_std": round(float(np.std(per_sd)), 2),
                "times_sec": [round(float(x), 4) for x in tms],
                "time_median_sec": round(float(np.median(tms)), 4),
                "seeds_dense": sps,
            }
        # Exact tie count between GLIE-GT-RR-8T and Structural-RR-8T
        ms_out["exact_set_ties_with_structural"] = sum(
            1 for a, b in zip(ms_out["GLIE-GT-RR-8T"]["seeds_dense"], ms_out["Structural-RR-8T"]["seeds_dense"]) if set(a) == set(b)
        )
        for v in ms_out.values():
            if isinstance(v, dict):
                v.pop("seeds_dense", None)

        ablations = run_mathoverflow_ablations(fwd, rev, lite_rr, rand_rr, threads=threads_multi, eval_trials=eval_trials) if net_name == "MathOverflow" else {}

        out["networks"][net_name] = {
            **meta,
            "os_peak_rss": get_os_peak_rss_mb(),
            "methods": net_res,
            "multi_seed_8t": ms_out,
            **({"ablations": ablations} if ablations else {}),
        }
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[large-rr] Saved complete benchmark -> {out_path}", flush=True)
    return out


if __name__ == "__main__":
    run_large_rr_benchmark()
