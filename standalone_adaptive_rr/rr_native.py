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
_LIB_PATH = _CPP_DIR / "rr_solver.so"
_LIB: Optional[ctypes.CDLL] = None


def _ensure_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if (not _LIB_PATH.exists()) or (max(_CPP_SRC.stat().st_mtime, (_CPP_DIR/"refine.hpp").stat().st_mtime) > _LIB_PATH.stat().st_mtime):
        cmd = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", str(_CPP_SRC), "-o", str(_LIB_PATH)]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(_LIB_PATH))

    i64p = ctypes.POINTER(ctypes.c_int64)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)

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
