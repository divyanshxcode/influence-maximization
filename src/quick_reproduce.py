"""
Quick (<2 min) environment check, unit test verification, and miniature end-to-end benchmark.
"""

from __future__ import annotations

import json
import sys
import time
import unittest

import numpy as np
import torch

from src.baselines import celf_seeds, degree_seeds, imm_cpp_seeds
from src.data_loader import load_static_graph
from src.evaluate import load_trained_models
from src.ic_simulator import FastICGraph
from src.models import build_glie_gt_lite, glie_gt_rr_select, neural_adaptive_select
from src.prospective_dynamic import evaluate_prospective_dataset, paired_reach_per_world
from src.run_manifest import CKPT_DIR, collect_checkpoint_inventory, collect_hardware_env, create_run_dir, write_run_manifest


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    print("=== 1. Environment & Checkpoint Inventory ===")
    hw = collect_hardware_env()
    ckpts = collect_checkpoint_inventory()
    print(f"Platform: {hw['platform']} | Python {hw['python']} | PyTorch {hw['torch_version']} | Threads={hw['torch_num_threads']}")
    for name, info in ckpts.items():
        print(f"  Checkpoint {name:16s}: params={info['params']} | sha256={info['sha256'][:12]}...")

    print("\n=== 2. Running Unit Tests (Diffusion + Temporal Causality) ===")
    suite = unittest.defaultTestLoader.discover("tests")
    res = unittest.TextTestRunner(verbosity=1).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)

    print("\n=== 3. Smoke Benchmark: CA-GrQc Static WC (k=20, 1,000 paired worlds) ===")
    glie, glie_gt, _ = load_trained_models()
    G = load_static_graph("CA-GrQc")
    ic = FastICGraph(G)
    s_deg, t_deg = degree_seeds(G, 20)
    s_celf, t_celf, _ = celf_seeds(G, 20, mc_sims=100, seed=42, candidate_limit=200)
    s_cpp, t_cpp, cpp_info = imm_cpp_seeds(G, 20, eps=0.25, seed=42, max_rr=80000)
    s_gt1, t_gt1, info_gt1 = neural_adaptive_select(glie_gt, G, 20, top_m_verify=8, block_size=1, device="cpu")
    s_gt4, t_gt4, info_gt4 = neural_adaptive_select(glie_gt, G, 20, top_m_verify=8, block_size=4, device="cpu")
    rr_path = CKPT_DIR / ("glie_gt_lite_rr.pt" if (CKPT_DIR / "glie_gt_lite_rr.pt").exists() else "glie_gt_lite.pt")
    glie_rr = build_glie_gt_lite()
    glie_rr.load_state_dict(torch.load(rr_path, map_location="cpu", weights_only=True))
    glie_rr.eval()
    s_rr, t_rr, _ = glie_gt_rr_select(glie_rr, G=G, k=20, num_threads=1, seed=42)

    arr = paired_reach_per_world(ic, [s_deg, s_celf, s_cpp, s_gt1, s_gt4, s_rr], trials=1000, seed=101)
    names = ["Degree", "CELF (Fixed-World)", "IMM (C++ -O3)", "GLIE-GT (b=1)", "GLIE-GT (b=4)", "GLIE-GT-RR (1T)"]
    times = [t_deg, t_celf, t_cpp, t_gt1, t_gt4, t_rr]
    means = arr.mean(axis=1)
    print(f"\n{'Method':22s} | {'Spread (1K paired)':18s} | {'Δ vs CELF':10s} | {'Select Time(s)':14s}")
    print("-" * 74)
    for m, sp, rt in zip(names, means, times):
        print(f"{m:22s} | {sp:18.2f} | {sp - means[1]:+10.2f} | {rt:14.4f}")

    print("\n=== 4. Prospective Dynamic Smoke: CollegeMsg (equal_events, mc=100x3) ===")
    dyn = evaluate_prospective_dataset(
        "CollegeMsg", glie, glie_gt, window_mode="equal_events", mc_worlds_per_block=100, num_blocks=3, celf_mc=80, include_ubi=False
    )
    print(f"\n{'Policy':18s} | {'Future Spread':14s} | {'Mem Diff':9s} | {'Inactive %':10s}")
    for pol, info in dyn["regime_a_per_window_refresh"]["summary"].items():
        print(
            f"{pol:18s} | {info['mean_future_spread']:14.2f} | "
            f"{info['paired_diff_glie_gt_mem_minus_method']:+9.2f} | {info['mean_inactive_pct']:9.1f}%"
        )

    run_dir = create_run_dir("quick_smoke", set_as_paper_run=False)
    (run_dir / "smoke_summary.json").write_text(
        json.dumps({"ca_grqc_means": dict(zip(names, np.round(means, 2).tolist())), "collegemsg": dyn["regime_a_per_window_refresh"]["summary"]}, indent=2),
        encoding="utf-8",
    )
    write_run_manifest(run_dir, tag="quick_smoke", datasets=["CA-GrQc", "CollegeMsg"], artifacts=["smoke_summary.json"])
    print(f"\n[quick-reproduce] Done in {time.perf_counter() - t0:.1f}s -> saved to {run_dir}")


if __name__ == "__main__":
    main()
