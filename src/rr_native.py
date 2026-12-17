"""
Zero-copy C++ CSR & parallel RR coverage bindings (`src/cpp_imm/rr_solver.cpp`).
Eliminates text-file serialization and per-call process launch overhead for:
  - IMM full-graph CSR solver (`imm_csr_seeds`)
  - GLIE-GT-RR / Structural-RR candidate-pool RR coverage (`candidate_rr_seeds`)
  - Restricted Fixed-World CELF CSR solver (`celf_csr_seeds`)
  - Fast parallel shared-world IC spread evaluation (`paired_spread_csr_eval`)
"""

from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix

_CPP_DIR = Path(__file__).resolve().parent / "cpp_imm"
_CPP_SRC = _CPP_DIR / "rr_solver.cpp"
_CPP_HDR = _CPP_DIR / "refine.hpp"
_LIB_PATH = _CPP_DIR / "rr_solver.so"
_LIB: Optional[ctypes.CDLL] = None


def _ensure_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    sources = [_CPP_SRC] + ([_CPP_HDR] if _CPP_HDR.exists() else [])
    if (not _LIB_PATH.exists()) or any(s.stat().st_mtime > _LIB_PATH.stat().st_mtime for s in sources):
        cmd = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", str(_CPP_SRC), "-o", str(_LIB_PATH)]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(_LIB_PATH))

    i64p = ctypes.POINTER(ctypes.c_int64)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)

    lib.imm_csr_solve.argtypes = [
        ctypes.c_int32, i64p, i32p, f32p,
        ctypes.c_int32, ctypes.c_double, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p,
    ]
    lib.imm_csr_solve.restype = ctypes.c_int32

    lib.candidate_rr_solve.argtypes = [
        ctypes.c_int32, i64p, i32p, f32p,
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p,
    ]
    lib.candidate_rr_solve.restype = ctypes.c_int32

    lib.adaptive_rr_solve.argtypes = lib.candidate_rr_solve.argtypes + [
        ctypes.c_int32, ctypes.c_int32, i32p, f64p,
    ]
    lib.adaptive_rr_solve.restype = ctypes.c_int32

    lib.stable_rr_solve.argtypes = [
        ctypes.c_int32, i64p, i32p, f32p,
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, i32p, i32p, i32p,
    ]
    lib.stable_rr_solve.restype = ctypes.c_int32

    lib.celf_csr_solve.argtypes = [
        ctypes.c_int32, i64p, i32p, f32p,
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, i32p,
    ]
    lib.celf_csr_solve.restype = ctypes.c_int32

    lib.paired_spread_csr_eval.argtypes = [
        ctypes.c_int32, i64p, i32p, f32p,
        ctypes.c_int32, i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32, i32p,
    ]
    lib.paired_spread_csr_eval.restype = None

    lib.opim_c_csr_solve.argtypes = [
        ctypes.c_int32, i64p, i32p, f32p,
        ctypes.c_int32, ctypes.c_double, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, i32p, f64p,
    ]
    lib.opim_c_csr_solve.restype = ctypes.c_int32

    lib.confidence_rr_solve.argtypes = [
        ctypes.c_int32, i64p, i32p, f32p,
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32,
        i32p, i32p, f64p,
    ]
    lib.confidence_rr_solve.restype = ctypes.c_int32

    _LIB = lib
    return lib


def build_fwd_rev_csr(G: nx.DiGraph) -> Tuple[csr_matrix, csr_matrix]:
    """Convert contiguous DiGraph `0..n-1` into sorted `(fwd_csr, rev_csr)` float32 matrices."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    rows = np.empty(m, dtype=np.int32)
    cols = np.empty(m, dtype=np.int32)
    weights = np.empty(m, dtype=np.float32)
    for idx, (u, v, d) in enumerate(G.edges(data=True)):
        rows[idx] = int(u)
        cols[idx] = int(v)
        weights[idx] = float(d.get("weight", 0.1))
    fwd = csr_matrix((weights, (rows, cols)), shape=(n, n), dtype=np.float32)
    fwd.sort_indices()
    rev = fwd.T.tocsr().astype(np.float32)
    rev.sort_indices()
    return fwd, rev


def _csr_ptrs(mat: csr_matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indptr = np.ascontiguousarray(mat.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(mat.indices, dtype=np.int32)
    data = np.ascontiguousarray(mat.data, dtype=np.float32)
    return indptr, indices, data


def csr_weighted_degree_scores(fwd: csr_matrix) -> np.ndarray:
    """Weighted out-degree per node: sum_v p(u, v)."""
    return np.asarray(fwd.sum(axis=1)).ravel().astype(np.float64)


def csr_two_hop_scores(fwd: csr_matrix) -> np.ndarray:
    """Two-hop expected propagation reach score: w(u) + sum_v p(u, v) * w(v)."""
    w = csr_weighted_degree_scores(fwd)
    return (w + fwd @ w).astype(np.float64)


def csr_reverse_pagerank(rev: csr_matrix, alpha: float = 0.85, tol: float = 1e-7, max_iter: int = 80) -> np.ndarray:
    """Fast power-iteration PageRank on reverse probability-weighted graph."""
    n = rev.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    out_sum = np.asarray(rev.sum(axis=1)).ravel().astype(np.float64)
    inv = np.zeros(n, dtype=np.float64)
    nz = out_sum > 0
    inv[nz] = 1.0 / out_sum[nz]
    trans = rev.T.tocsr()  # column-stochastic step multiplies inv * pr
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - alpha) / n
    for _ in range(max_iter):
        dangle = alpha * float(pr[~nz].sum()) / n
        nxt = alpha * (trans @ (pr * inv)) + (teleport + dangle)
        if np.abs(nxt - pr).sum() < tol:
            pr = nxt
            break
        pr = nxt
    return pr


def imm_csr_seeds(
    rev_csr: csr_matrix,
    k: int,
    eps: float = 0.25,
    seed: int = 42,
    max_rr: int = 80000,
    num_threads: int = 1,
    fixed_rr: int = 0,
) -> Tuple[List[int], float, Dict[str, int]]:
    if isinstance(fixed_rr, bool):
        raise TypeError("fixed_rr must be an int (0 for adaptive martingale, >0 for exact sample count), not bool")
    n = int(rev_csr.shape[0])
    if n <= 0 or k <= 0:
        return [], 0.0, {"rr_sets": 0, "num_threads": int(num_threads), "fixed_rr": int(fixed_rr)}
    lib = _ensure_lib()
    indptr, indices, data = _csr_ptrs(rev_csr)
    out_arr = np.full(min(k, n), -1, dtype=np.int32)
    t0 = time.perf_counter()
    rr_used = lib.imm_csr_solve(
        n,
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(k),
        float(eps),
        int(seed),
        int(max_rr),
        int(num_threads),
        int(fixed_rr),
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    elapsed = time.perf_counter() - t0
    seeds = [int(x) for x in out_arr.tolist() if int(x) >= 0]
    return seeds, elapsed, {"rr_sets": int(rr_used), "num_threads": int(num_threads), "fixed_rr": int(fixed_rr)}


def candidate_rr_seeds(
    rev_csr: csr_matrix,
    cands: Sequence[int],
    k: int,
    eps: float = 0.25,
    seed: int = 42,
    max_rr: int = 40000,
    num_threads: int = 1,
    fixed_rr: int = 0,
) -> Tuple[List[int], float, Dict[str, int]]:
    if isinstance(fixed_rr, bool):
        raise TypeError("fixed_rr must be an int (0 for adaptive martingale, >0 for exact sample count), not bool")
    n = int(rev_csr.shape[0])
    cand_arr = np.ascontiguousarray(list(dict.fromkeys(int(c) for c in cands if 0 <= int(c) < n)), dtype=np.int32)
    if n <= 0 or k <= 0 or len(cand_arr) == 0:
        return [], 0.0, {"rr_sets": 0, "num_cands": int(len(cand_arr)), "num_threads": int(num_threads), "fixed_rr": int(fixed_rr)}
    lib = _ensure_lib()
    indptr, indices, data = _csr_ptrs(rev_csr)
    out_arr = np.full(min(k, len(cand_arr)), -1, dtype=np.int32)
    t0 = time.perf_counter()
    rr_used = lib.candidate_rr_solve(
        n,
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cand_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(len(cand_arr)),
        int(k),
        float(eps),
        int(seed),
        int(max_rr),
        int(num_threads),
        int(fixed_rr),
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    elapsed = time.perf_counter() - t0
    seeds = [int(x) for x in out_arr.tolist() if int(x) >= 0]
    return seeds, elapsed, {
        "rr_sets": int(rr_used),
        "num_cands": int(len(cand_arr)),
        "num_threads": int(num_threads),
        "fixed_rr": int(fixed_rr),
    }


def celf_csr_seeds(
    fwd_csr: csr_matrix,
    cands: Sequence[int],
    k: int,
    mc_sims: int = 100,
    seed: int = 42,
) -> Tuple[List[int], float, Dict[str, int]]:
    lib = _ensure_lib()
    n = int(fwd_csr.shape[0])
    cand_arr = np.ascontiguousarray(list(dict.fromkeys(int(c) for c in cands if 0 <= int(c) < n)), dtype=np.int32)
    indptr, indices, data = _csr_ptrs(fwd_csr)
    out_arr = np.full(min(k, len(cand_arr)), -1, dtype=np.int32)
    t0 = time.perf_counter()
    evals = lib.celf_csr_solve(
        n,
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cand_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(len(cand_arr)),
        int(k),
        int(mc_sims),
        int(seed),
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    elapsed = time.perf_counter() - t0
    return out_arr.tolist(), elapsed, {"mc_evaluations": int(evals), "num_cands": int(len(cand_arr))}


def paired_spread_csr_eval(
    fwd_csr: csr_matrix,
    seed_sets: Sequence[Sequence[int]],
    trials: int = 1000,
    seed: int = 23319,
    num_threads: int = 4,
) -> np.ndarray:
    """
    Evaluate `num_methods` seed sets over `trials` identical live-edge worlds using zero-copy C++ CSR.
    Returns int32 matrix `[num_methods, trials]`.
    """
    lib = _ensure_lib()
    n = int(fwd_csr.shape[0])
    num_m = len(seed_sets)
    k = max((len(s) for s in seed_sets), default=1)
    flat = np.full((num_m, k), -1, dtype=np.int32)
    for i, s in enumerate(seed_sets):
        for j, u in enumerate(s):
            flat[i, j] = int(u)
    indptr, indices, data = _csr_ptrs(fwd_csr)
    out = np.empty((num_m, trials), dtype=np.int32)
    lib.paired_spread_csr_eval(
        n,
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(num_m),
        flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(k),
        int(trials),
        int(seed),
        int(num_threads),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return out


def structural_shortlist(
    fwd_csr: csr_matrix,
    rev_csr: csr_matrix,
    k: int = 20,
    eligible: Optional[Sequence[int]] = None,
    adaptive_pool: bool = False,
    pool_size: Optional[int] = None,
) -> Tuple[List[int], float]:
    """
    Build unique structural candidate pool over allowed nodes:
      - `adaptive_pool=False` (V1): fixed 150 2-hop + 75 deg + 75 rev-PR quotas (300 total).
      - `adaptive_pool=True` (V2): chooses pool size in {100, 300, 600} from 2-hop tail ratio
        at rank `max(100, 5*k)` vs rank `k` (<0.25 -> 100, <0.70 -> 300, >=0.70 -> 600),
        filling 50% 2-hop, 25% deg, and 25% rev-PR.
    """
    n = int(fwd_csr.shape[0])
    if n <= 0 or k <= 0:
        return [], 0.0
    allowed = np.ones(n, dtype=bool)
    if eligible is not None:
        allowed[:] = False
        for u in eligible:
            ui = int(u)
            if 0 <= ui < n:
                allowed[ui] = True
    count = int(allowed.sum())
    if count == 0:
        return [], 0.0

    two_hop = csr_two_hop_scores(fwd_csr)
    ratio = 0.0
    if adaptive_pool:
        rank = min(count, max(100, 5 * k))
        vals_a = two_hop[allowed]
        kth = min(k, count) - 1
        rth = rank - 1
        part = np.partition(-vals_a, [kth, rth]) if kth != rth else np.partition(-vals_a, [kth])
        peak = float(-part[kth])
        tail = float(-part[rth])
        ratio = (tail / peak) if peak > 0.0 else 0.0
        target = 100 if ratio < 0.25 else (300 if ratio < 0.70 else 600)
        size = min(count, max(target, k))
        goals = [
            (two_hop, size // 2),
            (csr_weighted_degree_scores(fwd_csr), (size * 3) // 4),
            (csr_reverse_pagerank(rev_csr), size),
        ]
    else:
        target_fixed = max(k, int(pool_size)) if pool_size is not None else max(300, k)
        size = min(count, target_fixed)
        q1 = size // 2
        q2 = size // 4
        q3 = size - q1 - q2
        goals = [
            (two_hop, q1),
            (csr_weighted_degree_scores(fwd_csr), q1 + q2),
            (csr_reverse_pagerank(rev_csr), size),
        ]

    picked: Dict[int, None] = {}
    for idx_src, (scores, goal) in enumerate(goals):
        if len(picked) >= count:
            break
        target_goal = min(count, goal) if adaptive_pool or size != 300 else min(count, len(picked) + [q1, q2, q3][idx_src])
        if len(picked) >= target_goal:
            continue
        vals = np.where(allowed, scores, -np.inf)
        scan = min(count, target_goal + 64)
        top = np.argpartition(-vals, scan - 1)[:scan]
        for u in top[np.argsort(-vals[top], kind="stable")]:
            picked[int(u)] = None
            if len(picked) >= target_goal or len(picked) >= count:
                break
        if len(picked) < target_goal and scan < count:
            for u in np.argsort(-vals, kind="stable"):
                picked[int(u)] = None
                if len(picked) >= target_goal or len(picked) >= count:
                    break
    return list(picked), ratio


def adaptive_structural_rr_v1_seeds(
    fwd_csr: csr_matrix,
    rev_csr: Optional[csr_matrix] = None,
    k: int = 20,
    eligible: Optional[Sequence[int]] = None,
    eps: float = 0.25,
    seed: int = 42,
    max_rr: int = 40000,
    num_threads: int = 8,
    fixed_rr: int = 0,
    rounds: int = 2,
    min_gain: int = 2,
    adaptive_pool: bool = False,
    pool_size: Optional[int] = None,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Adaptive Structural-RR V1: zero-neural shortlist + parallel C++ CSR RR sampling
    with instant in-memory `refine.hpp` 1-for-1 RR-coverage swap refinement.
    """
    if isinstance(fixed_rr, bool):
        raise TypeError("fixed_rr must be an int (0 for adaptive martingale, >0 for exact sample count), not bool")
    if k <= 0 or min_gain < 1 or rounds < 0 or num_threads < 1 or fixed_rr < 0:
        raise ValueError("Invalid budget, min_gain, rounds, threads, or sample count")
    t0 = time.perf_counter()
    if rev_csr is None:
        rev_csr = fwd_csr.T.tocsr().astype(np.float32)
        rev_csr.sort_indices()
    t_prep0 = time.perf_counter()
    pool, _ = structural_shortlist(
        fwd_csr, rev_csr, k=k, eligible=eligible, adaptive_pool=adaptive_pool, pool_size=pool_size
    )
    prep_sec = time.perf_counter() - t_prep0
    cand_arr = np.ascontiguousarray(pool, dtype=np.int32)
    k_eff = min(k, len(cand_arr))
    if k_eff <= 0:
        return [], time.perf_counter() - t0, {"rr_sets": 0, "swaps": 0, "gain": 0, "refine_sec": 0.0, "prep_sec": prep_sec}

    lib = _ensure_lib()
    indptr, indices, data = _csr_ptrs(rev_csr)
    out_arr = np.full(2 * k_eff if rounds > 0 else k_eff, -1, dtype=np.int32)
    stats = np.zeros(3, dtype=np.int32)
    refine_sec = ctypes.c_double(0.0)
    t_rr0 = time.perf_counter()
    rr_used = lib.adaptive_rr_solve(
        int(rev_csr.shape[0]),
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cand_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(len(cand_arr)),
        int(k_eff),
        float(eps),
        int(seed),
        int(max_rr),
        int(num_threads),
        int(fixed_rr),
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(rounds),
        int(min_gain),
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(refine_sec),
    )
    rr_sec = time.perf_counter() - t_rr0
    initial = [int(x) for x in out_arr[:k_eff].tolist() if int(x) >= 0]
    chosen = [int(x) for x in out_arr[k_eff:].tolist() if int(x) >= 0] if rounds > 0 else initial
    return chosen, time.perf_counter() - t0, {
        "rr_sets": int(rr_used),
        "covered": int(stats[0]),
        "gain": int(stats[1]),
        "swaps": int(stats[2]),
        "refine_sec": float(refine_sec.value),
        "prep_sec": float(prep_sec),
        "rr_sec": float(rr_sec),
        "shortlist_size": int(len(cand_arr)),
        "initial_seeds": initial,
    }


def adaptive_structural_rr_v2_seeds(
    fwd_csr: csr_matrix,
    rev_csr: Optional[csr_matrix] = None,
    k: int = 20,
    eligible: Optional[Sequence[int]] = None,
    seed: int = 42,
    num_threads: int = 8,
    initial: int = 6000,
    step: int = 4000,
    cap: int = 22000,
    trials: int = 96,
    adaptive_pool: bool = True,
    pool_size: Optional[int] = None,
    skip_swap: bool = False,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Adaptive Structural-RR V2: configurable pool size (`adaptive_pool` or fixed `pool_size`),
    batch early stopping up to `cap` RR samples, in-store `refine.hpp` swap proposal, and
    independent 1-sided normal verification (unless `skip_swap=True`).
    """
    if not (0 < initial <= cap <= 1000000 and 1 <= step and 1 <= num_threads <= 256 and k >= 0 and (skip_swap or trials >= 2)):
        raise ValueError("Invalid Adaptive Structural-RR V2 parameters")
    t0 = time.perf_counter()
    if k == 0:
        return [], 0.0, {"pool": 0, "rr_sets": 0, "accepted": False}
    if rev_csr is None:
        rev_csr = fwd_csr.T.tocsr().astype(np.float32)
        rev_csr.sort_indices()
    t_prep0 = time.perf_counter()
    pool, ratio = structural_shortlist(
        fwd_csr, rev_csr, k=k, eligible=eligible, adaptive_pool=adaptive_pool, pool_size=pool_size
    )
    prep_sec = time.perf_counter() - t_prep0
    k_eff = min(k, len(pool))
    if k_eff == 0:
        return [], time.perf_counter() - t0, {"pool": 0, "rr_sets": 0, "accepted": False, "prep_sec": prep_sec}

    lib = _ensure_lib()
    cand_arr = np.ascontiguousarray(pool, dtype=np.int32)
    before = np.empty(k_eff, dtype=np.int32)
    after = np.empty(k_eff, dtype=np.int32)
    stats = np.zeros(3, dtype=np.int32)
    max_batches = 1 + (cap - initial + step - 1) // step
    trace = np.empty((max_batches, 5), dtype=np.int32)
    indptr, indices, data = _csr_ptrs(rev_csr)
    ip = ctypes.POINTER(ctypes.c_int32)

    t_rr0 = time.perf_counter()
    batches = lib.stable_rr_solve(
        int(rev_csr.shape[0]),
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ip),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cand_arr.ctypes.data_as(ip),
        int(len(cand_arr)),
        int(k_eff),
        int(seed),
        int(num_threads),
        int(initial),
        int(step),
        int(cap),
        before.ctypes.data_as(ip),
        after.ctypes.data_as(ip),
        stats.ctypes.data_as(ip),
        trace.ctypes.data_as(ip),
    )
    rr_sec = time.perf_counter() - t_rr0
    if batches <= 0:
        raise RuntimeError("stable_rr_solve failed with invalid pool or sampling config")

    trace_list = trace[:batches].tolist()
    verif_mean = verif_lower = None
    accepted = False
    t_ver0 = time.perf_counter()
    if (not skip_swap) and int(stats[2]) > 0:
        obs = paired_spread_csr_eval(
            fwd_csr, [before, after], trials=trials, seed=int(seed) + 9000007, num_threads=num_threads
        )
        delta = np.asarray(obs[1] - obs[0], dtype=float)
        verif_mean = float(delta.mean())
        verif_lower = float(verif_mean - 1.645 * float(delta.std(ddof=1)) / np.sqrt(len(delta)))
        accepted = bool(verif_lower > 0.0)
    verif_sec = time.perf_counter() - t_ver0
    chosen = (after if accepted else before).tolist()
    is_stable = bool(trace_list[-1][-1] >= 2)
    return chosen, time.perf_counter() - t0, {
        "pool": int(len(cand_arr)),
        "candidate_pool_size": int(len(cand_arr)),
        "ratio": float(ratio),
        "rr_sets": int(trace_list[-1][0]),
        "rr_samples_used": int(trace_list[-1][0]),
        "stable": is_stable,
        "certified": False,
        "stopped_by": "stability_converged" if is_stable else "cap_reached",
        "swap_confidence": float(verif_lower) if verif_lower is not None else 0.0,
        "history": trace_list,
        "initial_seeds": before.tolist(),
        "proposal_seeds": after.tolist(),
        "swaps": int(stats[2]),
        "gain": int(stats[1]),
        "verification_mean": verif_mean,
        "lower": verif_lower,
        "accepted": accepted,
        "prep_sec": float(prep_sec),
        "rr_sec": float(rr_sec),
        "verification_sec": float(verif_sec),
    }


def opim_c_csr_seeds(
    rev_csr: csr_matrix,
    k: int,
    eps: float = 0.15,
    seed: int = 42,
    max_rr_per_bank: int = 60000,
    num_threads: int = 8,
) -> Tuple[List[int], float, Dict[str, float]]:
    """
    OPIM-C (Tang et al., SIGMOD 2018) on zero-copy C++ CSR with two independent RR banks,
    Chernoff lower/upper bounds, and progressive (1 - 1/e - eps) stopping.
    """
    n = int(rev_csr.shape[0])
    if n <= 0 or k <= 0:
        return [], 0.0, {"rr_sets": 0, "sigma_lower": 0.0, "sigma_upper": 0.0, "ratio": 0.0}
    k_eff = min(k, n)
    lib = _ensure_lib()
    indptr, indices, data = _csr_ptrs(rev_csr)
    out_arr = np.full(k_eff, -1, dtype=np.int32)
    bounds = np.zeros(4, dtype=np.float64)
    t0 = time.perf_counter()
    rr_total = lib.opim_c_csr_solve(
        n,
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(k_eff),
        float(eps),
        int(seed),
        int(max_rr_per_bank),
        int(num_threads),
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bounds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    elapsed = time.perf_counter() - t0
    sl, su = float(bounds[2]), float(bounds[3])
    ratio_val = (sl / su) if su > 0 else 0.0
    target_val = (1.0 - float(np.exp(-1.0))) - float(eps)
    cert = bool(ratio_val >= target_val)
    return [int(x) for x in out_arr.tolist() if int(x) >= 0], elapsed, {
        "rr_sets": int(rr_total),
        "rr_samples_used": int(rr_total),
        "rr_bank1": int(bounds[0]),
        "rr_bank2": int(bounds[1]),
        "sigma_lower": sl,
        "sigma_upper": su,
        "approx_ratio": ratio_val,
        "target_ratio": target_val,
        "certified": cert,
        "stopped_by": "certified" if cert else "cap_reached",
    }


def confidence_adaptive_rr_seeds(
    fwd_csr: csr_matrix,
    rev_csr: Optional[csr_matrix] = None,
    k: int = 20,
    eligible: Optional[Sequence[int]] = None,
    eps: float = 0.15,
    seed: int = 42,
    cap_per_bank: int = 40000,
    num_threads: int = 8,
    adaptive_pool: bool = True,
    pool_size: Optional[int] = None,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Confidence-Aware Adaptive Structural-RR: uses three disjoint C++ candidate-restricted
    RR stores (`bank1` for greedy + `refine.hpp` swaps, `bank2` for uncontaminated OPIM-style
    Chernoff confidence bounds within the candidate pool, `bank3` for independent per-stage
    alpha=0.05 paired swap validation) without forward Monte Carlo sweeps.
    """
    t0 = time.perf_counter()
    if k <= 0 or fwd_csr.shape[0] <= 0:
        return [], 0.0, {"pool": 0, "rr_sets": 0}
    if rev_csr is None:
        rev_csr = fwd_csr.T.tocsr().astype(np.float32)
        rev_csr.sort_indices()
    t_prep0 = time.perf_counter()
    pool, ratio = structural_shortlist(
        fwd_csr, rev_csr, k=k, eligible=eligible, adaptive_pool=adaptive_pool, pool_size=pool_size
    )
    prep_sec = time.perf_counter() - t_prep0
    k_eff = min(k, len(pool))
    if k_eff <= 0:
        return [], time.perf_counter() - t0, {"pool": 0, "rr_sets": 0, "prep_sec": prep_sec}

    lib = _ensure_lib()
    cand_arr = np.ascontiguousarray(pool, dtype=np.int32)
    out_arr = np.full(k_eff, -1, dtype=np.int32)
    stats = np.zeros(8, dtype=np.int32)
    bounds = np.zeros(5, dtype=np.float64)
    indptr, indices, data = _csr_ptrs(rev_csr)

    t_rr0 = time.perf_counter()
    rr_total = lib.confidence_rr_solve(
        int(rev_csr.shape[0]),
        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cand_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(len(cand_arr)),
        int(k_eff),
        float(eps),
        int(seed),
        int(cap_per_bank),
        int(num_threads),
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bounds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    rr_sec = time.perf_counter() - t_rr0
    if rr_total <= 0:
        raise RuntimeError("confidence_rr_solve failed")
    cert = bool(bounds[3] >= 0.5)
    n10, n01 = int(stats[5]), int(stats[6])
    disc = n10 + n01
    if disc > 0:
        import math as _math
        if disc < 25:
            swap_p_val = float(sum(_math.comb(disc, j) * (0.5 ** disc) for j in range(n01, disc + 1)))
        else:
            z_v = (n01 - n10) / _math.sqrt(disc)
            swap_p_val = float(0.5 * _math.erfc(z_v / _math.sqrt(2.0)))
    else:
        swap_p_val = 1.0
    return [int(x) for x in out_arr.tolist() if int(x) >= 0], time.perf_counter() - t0, {
        "pool": int(len(cand_arr)),
        "candidate_pool_size": int(len(cand_arr)),
        "pool_ratio": float(ratio),
        "rr_sets": int(rr_total),
        "rr_samples_used": int(rr_total),
        "rr_bank1": int(stats[0]),
        "rr_bank2": int(stats[1]),
        "rr_bank3": int(stats[7]),
        "cap_per_bank": int(cap_per_bank),
        "max_total_rr_cap": int(3 * cap_per_bank),
        "c2_before": int(stats[2]),
        "c2_after": int(stats[3]),
        "swaps_accepted": int(stats[4]),
        "swap_discordant": [n10, n01],
        "swap_p_value": swap_p_val,
        "swap_alpha_per_stage": 0.05,
        "swap_validation": "independent_bank3_paired_test_per_stage",
        "sigma_lower": float(bounds[0]),
        "sigma_upper": float(bounds[1]),
        "approx_ratio": float(bounds[2]),
        "pool_approx_ratio": float(bounds[2]),
        "certified_within_pool": cert,
        "certified_globally": False,
        "certificate_scope": "candidate_pool",
        "certified": cert,
        "stopped_by": "certified" if cert else "cap_reached",
        "swap_confidence": float(bounds[4]),
        "prep_sec": float(prep_sec),
        "rr_sec": float(rr_sec),
    }


def degree_discount_csr_seeds(
    fwd_csr: csr_matrix,
    rev_csr: csr_matrix,
    k: int,
    eligible: Optional[Sequence[int]] = None,
) -> Tuple[List[int], float]:
    """
    Fast CSR weighted Degree Discount (Chen et al., KDD 2009 weighted extension)
    supporting million-node graphs in sub-second time.
    """
    import heapq

    t0 = time.perf_counter()
    n = int(fwd_csr.shape[0])
    if n <= 0 or k <= 0:
        return [], 0.0
    allowed = np.ones(n, dtype=bool)
    if eligible is not None:
        allowed[:] = False
        for u in eligible:
            ui = int(u)
            if 0 <= ui < n:
                allowed[ui] = True
    k_eff = min(int(k), int(allowed.sum()))
    if k_eff == 0:
        return [], 0.0

    dd = np.asarray(fwd_csr.sum(axis=1)).ravel().astype(np.float64)
    r = np.ones(n, dtype=np.float64)
    fwd_indptr, fwd_idx, fwd_p = fwd_csr.indptr, fwd_csr.indices, fwd_csr.data
    rev_indptr, rev_idx, rev_p = rev_csr.indptr, rev_csr.indices, rev_csr.data

    heap = [(-float(dd[u]), int(u)) for u in np.flatnonzero(allowed)]
    heapq.heapify(heap)
    chosen: List[int] = []
    chosen_set: set[int] = set()

    def _dec_target(v: int, old_r: float, new_r: float) -> None:
        diff = old_r - new_r
        if diff <= 1e-12:
            return
        for e in range(int(rev_indptr[v]), int(rev_indptr[v + 1])):
            pred = int(rev_idx[e])
            if allowed[pred] and pred not in chosen_set:
                dd[pred] -= float(rev_p[e]) * diff

    while len(chosen) < k_eff and heap:
        neg_val, u = heapq.heappop(heap)
        if u in chosen_set:
            continue
        if abs(-neg_val - dd[u]) > 1e-9:
            heapq.heappush(heap, (-float(dd[u]), u))
            continue
        chosen.append(u)
        chosen_set.add(u)
        if r[u] > 0.0:
            old_ru = float(r[u])
            r[u] = 0.0
            _dec_target(u, old_ru, 0.0)
        for e in range(int(fwd_indptr[u]), int(fwd_indptr[u + 1])):
            w = int(fwd_idx[e])
            if w not in chosen_set and r[w] > 0.0:
                old_rw = float(r[w])
                new_rw = old_rw * max(0.0, 1.0 - float(fwd_p[e]))
                r[w] = new_rw
                _dec_target(w, old_rw, new_rw)

    return chosen, time.perf_counter() - t0
