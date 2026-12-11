"""
Master reproducible benchmark runner storing immutable run artifacts in results/runs/<run_id>/.
Covers Groups 1, 2, 3, and Item 25 fairness extension cleanly.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

from src.convincing_benchmarks import (
    run_budget_by_block_matrix,
    run_matched_static_and_cross_regime,
    run_multi_checkpoint_variance,
    train_or_load_orig_glie_and_multi_ckpts,
)
from src.model_diagnostics import (
    measure_hop_cutoff_loss,
    run_block_overlap_and_rescoring,
    run_causal_bridge_validation,
    run_fairness_extension,
    run_hop_gate_comparison,
    run_win_loss_case_studies,
)
from src.prospective_dynamic import run_prospective_suite
from src.run_manifest import RESULTS_DIR, create_run_dir, write_run_manifest


def _save(run_dir: Path, name: str, payload: Dict) -> str:
    p = run_dir / name
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return name


def main() -> None:
    set_paper = "--no-paper-tag" not in sys.argv
    run_dir = create_run_dir("full_conference_suite", set_as_paper_run=set_paper)
    print(f"[full-benchmark] Immutable output directory: {run_dir} (set_as_paper_run={set_paper})", flush=True)
    t0 = time.perf_counter()

    train_hist_path = RESULTS_DIR / "training_history.json"
    offline_times = {"GLIE": 25.0, "GLIE-GT": 65.0}
    if train_hist_path.exists():
        th = json.loads(train_hist_path.read_text(encoding="utf-8"))
        offline_times["GLIE"] = float(th.get("GLIE", {}).get("train_time_sec", [25.0])[0])
        offline_times["GLIE-GT"] = float(th.get("GLIE-GT", {}).get("train_time_sec", [65.0])[0])

    # 1. Train / load Original GLIE + 3 independent GLIE-GT checkpoints
    ckpt_meta = train_or_load_orig_glie_and_multi_ckpts(force_retrain=False)
    artifacts = [_save(run_dir, "training_meta.json", {"offline_times": offline_times, "extra_ckpts": ckpt_meta})]

    # 2. Group 1: Prospective Dynamic Suite (equal_events & equal_duration, Regime A & B)
    prospective = run_prospective_suite(
        datasets=("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"),
        window_modes=("equal_events", "equal_duration"),
        mc_worlds_per_block=200,
    )
    artifacts.append(_save(run_dir, "prospective_dynamic.json", prospective))

    # 3. Group 2: Matched 1-thread CPU Benchmarks + Deployment Cost + Cross-Regime Paired 2K/10K
    matched = run_matched_static_and_cross_regime(offline_times, num_threads=1)
    artifacts.append(_save(run_dir, "matched_benchmarks.json", matched))

    # 4. Multi-checkpoint variance across 3 independently trained GLIE-GT seeds
    multi_ckpt = run_multi_checkpoint_variance()
    artifacts.append(_save(run_dir, "multi_checkpoint_variance.json", multi_ckpt))

    # 5. Budgets k in {5, 20, 50} x Block Sizes b in {1, 2, 4}
    budget_block = run_budget_by_block_matrix(budgets=(5, 20, 50), blocks=(1, 2, 4))
    artifacts.append(_save(run_dir, "budget_by_block.json", budget_block))

    # 6. Group 3: Diagnostics (Hop Cutoff + 2/4/6-hop training, Block Overlap, Causal Bridge, Win/Loss, Fairness)
    hop_loss = measure_hop_cutoff_loss(mc_sims=1000)
    hop_gates = run_hop_gate_comparison(force_retrain=False)
    artifacts.append(_save(run_dir, "hop_analysis.json", {"cutoff_loss": hop_loss, "gate_comparison": hop_gates}))

    block_ov = run_block_overlap_and_rescoring()
    artifacts.append(_save(run_dir, "block_overlap_rescoring.json", block_ov))

    causal_bridge = run_causal_bridge_validation()
    artifacts.append(_save(run_dir, "causal_bridge_validation.json", causal_bridge))

    win_loss = run_win_loss_case_studies()
    artifacts.append(_save(run_dir, "win_loss_dissection.json", win_loss))

    fairness = run_fairness_extension(min_group_size=20, k=20)
    artifacts.append(_save(run_dir, "fairness_extension.json", fairness))

    total_sec = round(time.perf_counter() - t0, 2)
    write_run_manifest(
        run_dir,
        tag="full_conference_suite",
        datasets=[
            "ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc",
            "CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow",
            "email-Eu-core-department-labels",
        ],
        config={
            "prospective_window_modes": ["equal_events", "equal_duration"],
            "matched_threads": 1,
            "multi_ckpt_seeds": [42, 123, 999],
            "hop_gates": [2, 4, 6],
            "budgets": [5, 20, 50],
            "blocks": [1, 2, 4],
            "fairness_min_dept_size": 20,
            "elapsed_sec": total_sec,
        },
        artifacts=artifacts,
    )
    print(f"\n[full-benchmark] All experiments & manifest saved to {run_dir} in {total_sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
