"""
Matched Tesla T4 GPU vs. Same-VM C++ IMM & CELF Benchmark Script (run on Google Colab T4).
Measures torch.cuda.synchronize() wall-clock median/IQR across 5 reps + peak GPU MB allocated
alongside CELF (Fixed-World) and compiled C++ IMM on the exact same Linux VM.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.sparse import csr_matrix

from src.baselines import celf_seeds, degree_seeds, imm_cpp_seeds
from src.data_loader import load_static_graph
from src.ic_simulator import FastICGraph
from src.live_edges import paired_spreads
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    build_glie_gt_lite,
    glie_gt_lite_adaptive_hybrid_select,
    neural_adaptive_select,
)
from src.rr_native import (
    adaptive_structural_rr_v1_seeds,
    adaptive_structural_rr_v2_seeds,
    imm_csr_seeds,
)
from src.run_manifest import CKPT_DIR, RESULTS_DIR


def _ensure_host_cpp_binaries() -> None:
    """Compile host C++ binaries if running on a different OS (e.g., macOS bundle -> Linux Colab)."""
    cpp_dir = Path(__file__).resolve().parent / "cpp_imm"
    imm_src = cpp_dir / "imm_solver.cpp"
    imm_bin = cpp_dir / "imm_solver"
    rr_so = cpp_dir / "rr_solver.so"
    if platform.system() == "Linux":
        if rr_so.exists():
            with open(rr_so, "rb") as fh:
                if fh.read(4) != b"\x7fELF":
                    rr_so.unlink(missing_ok=True)
        if imm_bin.exists():
            with open(imm_bin, "rb") as fh:
                if fh.read(4) != b"\x7fELF":
                    imm_bin.unlink(missing_ok=True)
    if imm_src.exists() and not imm_bin.exists():
        subprocess.check_call(["g++", "-O3", "-std=c++17", "-pthread", str(imm_src), "-o", str(imm_bin)])


def _nx_to_csr(G):
    n = G.number_of_nodes()
    edges = list(G.edges(data=True))
    if not edges:
        fwd = csr_matrix((n, n), dtype=np.float32)
        return fwd, fwd.T.tocsr()
    rows = np.fromiter((int(u) for u, _, _ in edges), dtype=np.int32, count=len(edges))
    cols = np.fromiter((int(v) for _, v, _ in edges), dtype=np.int32, count=len(edges))
    vals = np.fromiter((float(d.get("weight", 0.1)) for _, _, d in edges), dtype=np.float32, count=len(edges))
    fwd = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    fwd.sort_indices()
    rev = fwd.T.tocsr()
    rev.sort_indices()
    return fwd, rev


def _gpu_time_and_mem(fn, reps: int = 5):
    times: List[float] = []
    peak_mb = 0.0
    chosen = None
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        times.append(time.perf_counter() - t0)
        chosen = out[0]
    times.sort()
    q1 = times[len(times) // 4]
    q3 = times[(3 * len(times)) // 4]
    return chosen, round(float(statistics.median(times)), 4), round(float(q3 - q1), 4), round(float(peak_mb), 2)


def main() -> None:
    _ensure_host_cpp_binaries()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-Only"
    cpu_count = int(os.cpu_count() or 1)
    cpu_threads = min(8, max(1, cpu_count))
    print(f"[colab-gpu] Device={dev} ({gpu_name}), vCPUs={cpu_count}, threads={cpu_threads}, torch={torch.__version__}", flush=True)

    glie = GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3).to(dev)
    glie.load_state_dict(torch.load(CKPT_DIR / "glie.pt", map_location=dev, weights_only=True))
    glie.eval()

    glie_gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(dev)
    glie_gt.load_state_dict(torch.load(CKPT_DIR / "glie_gt.pt", map_location=dev, weights_only=True))
    glie_gt.eval()

    glie_lite = build_glie_gt_lite().to(dev)
    glie_lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_distilled.pt", map_location=dev, weights_only=True))
    glie_lite.eval()

    # Warmup
    Gw = load_static_graph("CA-GrQc")
    for _ in range(2):
        neural_adaptive_select(glie_gt, Gw, 5, top_m_verify=4, block_size=1, device=dev)

    out_p = RESULTS_DIR / "cuda_gpu_timings_v2.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict] = {
        "device": gpu_name,
        "cpu_count": cpu_count,
        "cpu_threads": cpu_threads,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "static_wc_k20": {},
    }

    for ds_name in ("ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc", "Email-Enron", "soc-Epinions1"):
        print(f"\n[colab-gpu] Benchmarking {ds_name} ...", flush=True)
        G = load_static_graph(ds_name)
        fwd_csr, rev_csr = _nx_to_csr(G)
        ic = FastICGraph(G)
        k = 20
        is_large = G.number_of_nodes() > 20000
        is_huge = G.number_of_nodes() > 50000
        reps_nn = 2 if is_huge else (3 if is_large else 5)
        m_gt = 4 if is_huge else 8

        entry: Dict[str, Dict] = {}
        seeds_map: Dict[str, List[int]] = {}
        for label, fn, r_cnt in [
            ("Degree", lambda: degree_seeds(G, k), 5),
            ("IMM (C++ -O3)", lambda: imm_cpp_seeds(G, k, eps=0.25, seed=42, max_rr=80000), 5),
            ("IMM-CSR", lambda: imm_csr_seeds(rev_csr, k, eps=0.25, seed=42, max_rr=80000, num_threads=cpu_threads), 5),
            ("Adaptive V1", lambda: adaptive_structural_rr_v1_seeds(fwd_csr, rev_csr=rev_csr, k=k, seed=42, num_threads=cpu_threads), 5),
            ("Adaptive V2", lambda: adaptive_structural_rr_v2_seeds(fwd_csr, rev_csr=rev_csr, k=k, seed=42, num_threads=cpu_threads), 5),
            ("CELF (FW)", lambda: celf_seeds(G, k, mc_sims=60 if is_huge else (80 if is_large else 150), seed=42, candidate_limit=250), 2 if is_huge else 3),
            ("CELF (Strong)", lambda: celf_seeds(G, k, mc_sims=200 if is_huge else (300 if is_large else 500), seed=43, candidate_limit=None if not is_huge else 1000), 1 if is_huge else 2),
            ("GLIE (Adapt)", lambda: neural_adaptive_select(glie, G, k, top_m_verify=m_gt, device=dev), reps_nn),
            ("GLIE-GT (b=1)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=m_gt, block_size=1, device=dev), 2 if is_large else 3),
            ("GLIE-GT (b=4)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=m_gt, block_size=4, device=dev), reps_nn),
            ("GLIE-GT (Adapt)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=m_gt, adaptive_block=True, device=dev), reps_nn),
            ("GLIE-GT-Lite (Adapt)", lambda: neural_adaptive_select(glie_lite, G, k, top_m_verify=4, adaptive_block=True, device=dev), reps_nn),
            ("GLIE-GT-Lite (Hybrid)", lambda: glie_gt_lite_adaptive_hybrid_select(glie_lite, G, k, filter_k=100, mc_sims=60 if is_huge else (80 if is_large else 150), device=dev), 2 if is_huge else 3),
        ]:
            try:
                s, med_t, iqr_t, pk_mb = _gpu_time_and_mem(fn, reps=r_cnt)
                seeds_map[label] = s
                entry[label] = {"median_sec": med_t, "iqr_sec": iqr_t, "cuda_peak_mb": pk_mb}
            except Exception as exc:
                print(f"  [{ds_name:14s}] {label:22s}: SKIPPED ({exc})", flush=True)
                entry[label] = {"median_sec": 0.0, "iqr_sec": 0.0, "cuda_peak_mb": 0.0, "error": str(exc)}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mnames = list(seeds_map.keys())
        # Strictly independent evaluation random stream (never reuse selection seed=42!)
        sp_vals = paired_spreads(ic, [seeds_map[m] for m in mnames], trials=200 if is_large else 1000, seed=9100)
        for m, sp in zip(mnames, sp_vals):
            entry[m]["spread"] = round(float(sp), 2)
            print(f"  [{ds_name:14s}] {m:22s}: {entry[m]['spread']:8.2f} | {entry[m]['median_sec']:6.3f}s | gpu={entry[m]['cuda_peak_mb']:6.1f}MB", flush=True)

        results["static_wc_k20"][ds_name] = {
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "methods": entry,
        }
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        del G, ic
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n[colab-gpu] Saved matched T4 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
