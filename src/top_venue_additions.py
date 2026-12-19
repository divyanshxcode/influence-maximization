"""
Third-Round Conference-Rigor Benchmarks (`v2.4-paper`):
  1. Tang et al. (SIGMOD'18) Official C++ OPIM-C (`tangj90/OPIM`, OPIM1.1, 1T) vs. Local C++ OPIM-C /
     Adaptive V1 quality-runtime Pareto curve (eps in {0.35, 0.25, 0.15}, matched threads, RSS, per-run
     seeds, certificate scope, & paired 95% Student-t CIs).
  2. Real-World Observed Interactions (`SNAP Higgs Twitter` 354,930 chronological RT events):
     Temporal reachability replay (non-causal held-out reachability) across 5 chronological splits
     [40%, 50%, 60%, 70%, 80%], including ALL baselines + `GLIE-GT-Lite` + `Recent-Event-Deg`.
  3. ToupleGDD (`Tripling`) Multi-Seed DeepWalkNeg (`{42, 123, 999}`, 10 epochs) Embedding Sensitivity
     with paired 95% CIs and upstream checkpoint/git SHA-256 provenance.
  4. Causal CA-GrQc Const-0.10 Shortlist Concentration & MMR-Diversity Intervention using the EXACT
     `info["shortlist"]` returned by `glie_gt_rr_select`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.stats import t as student_t

from src.baselines import degree_seeds
from src.data_loader import DATA_DIR, assign_constant_cascade_probs, load_static_graph
from src.evaluate import load_trained_models
from src.large_network_rr_benchmark import load_large_network_csr
from src.models import (
    GLIEGraphTransformer,
    build_glie_gt_lite,
    glie_gt_fast_empty_mask_rank,
    glie_gt_rr_select,
    neural_adaptive_select,
    structural_four_hop_rr_select,
)
from src.rr_native import (
    adaptive_structural_rr_v1_seeds,
    build_fwd_rev_csr,
    candidate_rr_seeds,
    celf_csr_seeds,
    confidence_adaptive_rr_seeds,
    degree_discount_csr_seeds,
    imm_csr_seeds,
    opim_c_csr_seeds,
    paired_spread_csr_eval,
)
from src.run_manifest import get_os_peak_rss_mb, sha256_file

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_DIR = ROOT_DIR / "checkpoints"
OFFICIAL_OPIM_DIR = ROOT_DIR / "external_baselines" / "OPIM1.1"
OFFICIAL_OPIM_BIN = OFFICIAL_OPIM_DIR / "OPIM1.1_bin"
TOUPLEGDD_DIR = ROOT_DIR / "external_baselines" / "ToupleGDD"


def _paired_ci_95(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    mean_d = float(diff.mean())
    if n <= 1:
        return {"mean_diff": round(mean_d, 2), "ci95_low": round(mean_d, 2), "ci95_high": round(mean_d, 2)}
    se = float(diff.std(ddof=1) / math.sqrt(n))
    tcrit = float(student_t.ppf(0.975, df=n - 1))
    return {
        "mean_diff": round(mean_d, 2),
        "ci95_low": round(mean_d - tcrit * se, 2),
        "ci95_high": round(mean_d + tcrit * se, 2),
    }


def _ensure_official_opim_binary() -> Tuple[Path, Dict[str, str]]:
    cpp_path = OFFICIAL_OPIM_DIR / "OPIM.cpp"
    alg_path = OFFICIAL_OPIM_DIR / "alg.cpp"
    if not cpp_path.exists():
        raise FileNotFoundError(
            f"Official tangj90/OPIM source not found at {cpp_path}. Clone https://github.com/tangj90/OPIM."
        )
    src_hash_path = OFFICIAL_OPIM_DIR / ".source_sha256"
    src_hash = hashlib.sha256(cpp_path.read_bytes() + alg_path.read_bytes()).hexdigest()
    need_build = (not OFFICIAL_OPIM_BIN.exists()) or (
        src_hash_path.read_text().strip() != src_hash if src_hash_path.exists() else True
    )
    if need_build:
        subprocess.run(
            ["c++", "-std=c++14", "-O3", "OPIM.cpp", "-o", OFFICIAL_OPIM_BIN.name, "-lm"],
            cwd=str(OFFICIAL_OPIM_DIR),
            check=True,
        )
        src_hash_path.write_text(src_hash + "\n", encoding="utf-8")
    meta = {
        "upstream_repo": "https://github.com/tangj90/OPIM (OPIM1.1)",
        "rng_note": "Upstream OPIM.cpp seeds dSFMT via time(nullptr) (1s spacing enforced on fast graphs)",
        "source_sha256": src_hash,
        "binary_sha256": sha256_file(OFFICIAL_OPIM_BIN),
    }
    return OFFICIAL_OPIM_BIN, meta


def _export_opim_weighted_graph(fwd_csr: Any, out_txt: Path) -> None:
    n = int(fwd_csr.shape[0])
    indptr = fwd_csr.indptr
    indices = fwd_csr.indices
    weights = fwd_csr.data
    m = int(fwd_csr.nnz)
    with out_txt.open("w", encoding="utf-8") as f:
        f.write(f"{n} {m}\n")
        for u in range(n):
            for idx in range(int(indptr[u]), int(indptr[u + 1])):
                f.write(f"{u} {int(indices[idx])} {float(weights[idx]):.8f}\n")


def _parse_opim_output(res_dir: Path, gname: str, k: int) -> Tuple[List[int], float, float, int]:
    res_file = res_dir / f"{gname}_opim-c_minBound_k{k}_load"
    seed_file = res_dir / "seed" / f"seed_{gname}_opim-c_minBound_k{k}_load"
    txt = res_file.read_text(encoding="utf-8")
    runtime = float(re.search(r"Time \(sec\):\s*([0-9eE.+\-]+)", txt).group(1))
    approx = float(re.search(r"Approx\.:\s*([0-9eE.+\-]+)", txt).group(1))
    rr_sets = int(float(re.search(r"#RR sets:\s*([0-9eE.+\-]+)", txt).group(1)))
    seeds = [int(x.strip()) for x in seed_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    return seeds, runtime, approx, rr_sets


def benchmark_official_opim() -> Dict[str, Any]:
    """
    Matched Quality-Runtime Trade-Off Study: Official `tangj90/OPIM` (1T) & Local `OPIM-C` (1T/8T)
    across eps in {0.35, 0.25, 0.15} vs. `Adaptive V1` (1T/8T) across max_rr in {4000, 12000, 40000}.
    Preserves individual seeds, IQRs, RR counts, RSS memory, certificate scope, and paired 95% CIs.
    """
    print("\n=== [Add-1] Official tangj90/OPIM vs Local OPIM-C & Adaptive V1 Quality-Runtime Curve ===", flush=True)
    bin_path, bin_meta = _ensure_official_opim_binary()
    k = 20
    configs = [
        ("CA-GrQc", "wc_clipped", False),
        ("ego-Facebook", "wc_clipped", False),
        ("AskUbuntu", "wc_clipped", True),
        ("YouTube", "wc_clipped", True),
        ("YouTube", "wc_unclipped", True),
    ]
    eps_grid = (0.35, 0.25, 0.15)
    v1_rr_grid = (4000, 12000, 40000)

    results: Dict[str, Any] = {"upstream_provenance": bin_meta, "datasets": {}}
    with tempfile.TemporaryDirectory(prefix="opim_official_") as tmp_s:
        tmp = Path(tmp_s)
        gdir = tmp / "graphInfo"
        rdir = tmp / "result"
        gdir.mkdir(parents=True, exist_ok=True)
        rdir.mkdir(parents=True, exist_ok=True)

        for ds_name, wmode, is_large in configs:
            key = f"{ds_name} ({wmode})"
            if is_large:
                fwd, rev, _, info = load_large_network_csr(ds_name, use_disk_cache=True, weight_mode=wmode)
            else:
                G = load_static_graph(ds_name)
                fwd, rev = build_fwd_rev_csr(G)
                info = {"nodes": G.number_of_nodes(), "directed_edges": G.number_of_edges()}

            gname = f"{ds_name}_{wmode}".replace("-", "_")
            txt_path = gdir / gname
            _export_opim_weighted_graph(fwd, txt_path)
            fmt_proc = subprocess.run(
                [str(bin_path), "-func=0", f"-dir={gdir}", f"-gname={gname}", "-mode=w"],
                cwd=str(tmp),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if fmt_proc.returncode not in (0, 1) or not (gdir / f"{gname}.vec.rvs.graph").exists():
                raise RuntimeError(f"OPIM-C format failed for {gname} (rc={fmt_proc.returncode})")

            arm_runs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

            # 1. Official tangj90/OPIM-C (1T) across matched epsilon grid
            for eps_v in eps_grid:
                arm_lbl = f"Official-OPIM-C (1T, eps={eps_v:.2f})"
                for r_idx in range(3):
                    t_c0 = time.perf_counter()
                    subprocess.run(
                        [
                            str(bin_path), "-func=1", f"-dir={gdir}", f"-outpath={rdir}", f"-gname={gname}",
                            "-alg=opim-c", "-mode=2", f"-seedsize={k}", f"-eps={eps_v:.2f}", "-model=IC", "-pdist=load",
                        ],
                        cwd=str(tmp), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    s_off, tm_off, ap_off, rr_off = _parse_opim_output(rdir, gname, k)
                    arm_runs[arm_lbl].append({
                        "seeds": s_off, "time": tm_off, "rr": rr_off, "approx": ap_off,
                        "certified_globally": bool(ap_off >= (1.0 - math.exp(-1.0) - eps_v)),
                        "certificate_scope": "global",
                    })
                    if r_idx < 2 and (time.perf_counter() - t_c0) < 1.02:
                        time.sleep(1.05 - (time.perf_counter() - t_c0))

            for ext in ("", ".vec.graph", ".vec.rvs.graph"):
                fp = gdir / f"{gname}{ext}"
                if fp.exists():
                    fp.unlink()

            # 2. Local OPIM-C (1T & 8T) across identical eps_grid + Adaptive V1 (1T & 8T) across rr_grid
            seeds_3 = (42, 43, 44)
            for eps_v in eps_grid:
                for nt in (1, 8):
                    arm_lbl = f"Local-OPIM-C ({nt}T, eps={eps_v:.2f})"
                    for sd in seeds_3:
                        s_op, t_op, i_op = opim_c_csr_seeds(rev, k, eps=eps_v, seed=sd, max_rr_per_bank=60000, num_threads=nt)
                        arm_runs[arm_lbl].append({
                            "seeds": s_op, "time": t_op, "rr": int(i_op["rr_sets"]),
                            "certified_globally": bool(i_op["certified"]), "certificate_scope": "global",
                        })

            for m_rr, e_lbl in zip(v1_rr_grid, eps_grid):
                for nt in (1, 8):
                    arm_lbl = f"Adaptive-V1 ({nt}T, cap={m_rr//1000}k)"
                    for sd in seeds_3:
                        s_v1, t_v1, i_v1 = adaptive_structural_rr_v1_seeds(
                            fwd, rev_csr=rev, k=k, eps=0.25, seed=sd, max_rr=m_rr, num_threads=nt
                        )
                        arm_runs[arm_lbl].append({
                            "seeds": s_v1, "time": t_v1, "rr": int(i_v1["rr_sets"]),
                            "certified_globally": False, "certificate_scope": "candidate_pool",
                        })

            # Matched single-world evaluation across all 15 arms x 3 runs
            arm_order = list(arm_runs.keys())
            flat_sets: List[List[int]] = []
            for al in arm_order:
                for run_d in arm_runs[al]:
                    flat_sets.append(run_d["seeds"])
            ev = paired_spread_csr_eval(fwd, flat_sets, trials=1000, seed=8801, num_threads=8)

            ref_lbl = "Official-OPIM-C (1T, eps=0.15)"
            ref_idx = arm_order.index(ref_lbl) * 3
            ref_world_means = np.mean([ev[ref_idx + j] for j in range(3)], axis=0)

            arms_summary: Dict[str, Any] = {}
            idx_ptr = 0
            for al in arm_order:
                runs = arm_runs[al]
                sps = [float(ev[idx_ptr + j].mean()) for j in range(3)]
                w_mean = np.mean([ev[idx_ptr + j] for j in range(3)], axis=0)
                tms = sorted(float(r["time"]) for r in runs)
                arms_summary[al] = {
                    "spread_mean": round(float(np.mean(sps)), 2),
                    "spread_std": round(float(np.std(sps, ddof=1)), 2),
                    "time_median_sec": round(tms[1], 4),
                    "time_range_sec": round(tms[2] - tms[0], 4),
                    "per_rep_times_sec": [round(float(r["time"]), 4) for r in runs],
                    "rng_mode": "time(nullptr)_upstream_seed" if "Official" in al else "deterministic_splitmix64",
                    "mean_rr": round(float(np.mean([r["rr"] for r in runs])), 1),
                    "certificate_scope": runs[0]["certificate_scope"],
                    "certified_runs": f"{sum(1 for r in runs if r['certified_globally'])}/3",
                    "ci_vs_official_opim_15": _paired_ci_95(w_mean, ref_world_means),
                    "seeds_per_run": [r["seeds"] for r in runs],
                }
                idx_ptr += 3

            results["datasets"][key] = {
                "nodes": int(info["nodes"]),
                "edges": int(info["directed_edges"]),
                "process_peak_rss_mb": get_os_peak_rss_mb()["max_peak_rss_mb"],
                "arms": arms_summary,
            }
            o15 = arms_summary["Official-OPIM-C (1T, eps=0.15)"]
            v1_1 = arms_summary["Adaptive-V1 (1T, cap=40k)"]
            v1_8 = arms_summary["Adaptive-V1 (8T, cap=40k)"]
            print(
                f"  [{key:24s}] OffOPIM(1T,.15)={o15['spread_mean']:,.1f}({o15['time_median_sec']:.3f}s) | "
                f"V1(1T,40k)={v1_1['spread_mean']:,.1f}({v1_1['time_median_sec']:.3f}s) | "
                f"V1(8T,40k)={v1_8['spread_mean']:,.1f}({v1_8['time_median_sec']:.3f}s) [Δ={v1_8['ci_vs_official_opim_15']['mean_diff']:+.1f}]",
                flush=True,
            )
    return results


def benchmark_higgs_real_cascades() -> Dict[str, Any]:
    """
    Temporal Reachability Replay on Held-Out Observed Retweet Events (`SNAP Higgs Twitter`):
      - Evaluates across 5 chronological cuts: 40%, 50%, 60% (full suite w/ GLIE-GT), 70%, 80%.
      - Clarifies explicitly: observed replay measures time-respecting reachability on observed interactions
        (NOT causal intervention effects), multiplicity weights `p = clip(1 - 0.85^c)` are a modeling
        assumption, `Recent-Event-Deg` counts outgoing events, and `non_direct_reach` = total - seed - 1hop.
    """
    print("\n=== [Add-2] SNAP Higgs Twitter: Temporal Reachability Replay Across 5 Splits (40%..80%) ===", flush=True)
    gz_path = DATA_DIR / "higgs-activity_time.txt.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"Missing {gz_path}")

    raw_events: List[Tuple[int, int, int]] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4 or parts[3] != "RT":
                continue
            actor, target, ts = int(parts[0]), int(parts[1]), int(parts[2])
            if actor != target:
                raw_events.append((ts, target, actor))
    raw_events.sort(key=lambda x: x[0])

    all_nodes = sorted({u for _, u, v in raw_events} | {v for _, u, v in raw_events})
    g2l_all = {g: i for i, g in enumerate(all_nodes)}
    n_all = len(all_nodes)

    _, glie_gt, _ = load_trained_models()
    glie_lite = build_glie_gt_lite().eval()
    glie_lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite.pt", map_location="cpu", weights_only=True))
    glie_rr = build_glie_gt_lite().eval()
    glie_rr.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_rr.pt", map_location="cpu", weights_only=True))

    k = 20
    splits_out: Dict[str, Any] = {}
    for pct in (40, 50, 60, 70, 80):
        t_cut_idx = int(len(raw_events) * (pct / 100.0))
        cut_ts = raw_events[t_cut_idx][0]
        pref_events = [(u, v, ts) for ts, u, v in raw_events if ts <= cut_ts]
        fut_events = [(u, v, ts) for ts, u, v in raw_events if ts > cut_ts]

        t_prep0 = time.perf_counter()
        pref_nodes = sorted({u for u, v, _ in pref_events} | {v for u, v, _ in pref_events})
        p_g2l = {g: i for i, g in enumerate(pref_nodes)}
        n_pref = len(pref_nodes)

        edge_cnt_pref: Counter[Tuple[int, int]] = Counter()
        recent_cut_ts = pref_events[int(len(pref_events) * 0.80)][2]
        recent_out: Counter[int] = Counter()
        for u, v, ts in pref_events:
            edge_cnt_pref[(p_g2l[u], p_g2l[v])] += 1
            if ts >= recent_cut_ts:
                recent_out[p_g2l[u]] += 1

        G_pref_emp = nx.DiGraph()
        G_pref_emp.add_nodes_from(range(n_pref))
        for (u_l, v_l), c in edge_cnt_pref.items():
            w = float(np.clip(1.0 - (1.0 - 0.15) ** float(c), 0.01, 0.50))
            G_pref_emp.add_edge(u_l, v_l, weight=w, count=c)
        fwd_pref, rev_pref = build_fwd_rev_csr(G_pref_emp)
        graph_prep_sec = time.perf_counter() - t_prep0

        edge_cnt_fut: Counter[Tuple[int, int]] = Counter()
        for u, v, _ in fut_events:
            edge_cnt_fut[(g2l_all[u], g2l_all[v])] += 1
        G_fut_emp = nx.DiGraph()
        G_fut_emp.add_nodes_from(range(n_all))
        for (u_a, v_a), c in edge_cnt_fut.items():
            w = float(np.clip(1.0 - (1.0 - 0.15) ** float(c), 0.01, 0.50))
            G_fut_emp.add_edge(u_a, v_a, weight=w, count=c)
        fwd_fut, _ = build_fwd_rev_csr(G_fut_emp)

        grouped_fut: List[Tuple[int, List[Tuple[int, int]]]] = []
        cur_ts = None
        cur_batch: List[Tuple[int, int]] = []
        for u, v, ts in fut_events:
            pair = (g2l_all[u], g2l_all[v])
            if cur_ts is None or ts != cur_ts:
                if cur_batch and cur_ts is not None:
                    grouped_fut.append((cur_ts, cur_batch))
                cur_ts = ts
                cur_batch = [pair]
            else:
                cur_batch.append(pair)
        if cur_batch and cur_ts is not None:
            grouped_fut.append((cur_ts, cur_batch))

        def _replay_reach(seeds_g: Sequence[int]) -> Tuple[int, int, int]:
            active = set(seeds_g)
            hop1_direct = set()
            for _, batch in grouped_fut:
                newly = [(ua, va) for ua, va in batch if ua in active and va not in active]
                for ua, va in newly:
                    active.add(va)
                    if ua in seeds_g:
                        hop1_direct.add(va)
            tot = len(active)
            down = tot - len(seeds_g)
            nondirect = down - len(hop1_direct)
            return tot, down, nondirect

        s_deg, t_deg = degree_seeds(G_pref_emp, k)
        t0 = time.perf_counter()
        s_rdeg = [u for u, _ in sorted(recent_out.items(), key=lambda x: (-x[1], x[0]))[:k]]
        if len(s_rdeg) < k:
            seen = set(s_rdeg)
            for u in s_deg:
                if u not in seen:
                    s_rdeg.append(u); seen.add(u)
                    if len(s_rdeg) == k:
                        break
        t_rdeg = time.perf_counter() - t0
        s_dd, t_dd = degree_discount_csr_seeds(fwd_pref, rev_pref, k)
        s_imm, t_imm, _ = imm_csr_seeds(rev_pref, k, eps=0.25, seed=42, max_rr=80000, num_threads=8)
        s_opim, t_opim, _ = opim_c_csr_seeds(rev_pref, k, eps=0.15, seed=42, max_rr_per_bank=60000, num_threads=8)
        s_v1, t_v1, _ = adaptive_structural_rr_v1_seeds(fwd_pref, rev_csr=rev_pref, k=k, eps=0.25, seed=42, max_rr=40000, num_threads=8)
        s_cf, t_cf, _ = confidence_adaptive_rr_seeds(fwd_pref, rev_csr=rev_pref, k=k, eps=0.15, seed=42, cap_per_bank=40000, num_threads=8)
        s_4h, t_4h, _ = structural_four_hop_rr_select(fwd_csr=fwd_pref, rev_csr=rev_pref, k=k, seed=42, num_threads=8, overlap_swap=True, use_cache=False)
        s_gtr, t_gtr, _ = glie_gt_rr_select(glie_rr, fwd_csr=fwd_pref, rev_csr=rev_pref, k=k, seed=42, num_threads=8, overlap_swap=True, use_cache=False)
        s_lt, t_lt, _ = neural_adaptive_select(glie_lite, G_pref_emp, k, top_m_verify=8, adaptive_block=True, device="cpu")

        raw_m = [
            ("Degree (Prefix)", s_deg, t_deg),
            ("Recent-Event-Deg (Tail20%)", s_rdeg, t_rdeg),
            ("DegreeDiscount", s_dd, t_dd),
            ("IMM-8T", s_imm, t_imm),
            ("OPIM-C-8T", s_opim, t_opim),
            ("Adaptive-V1 (8T)", s_v1, t_v1),
            ("Confidence-RR (8T)", s_cf, t_cf),
            ("4Hop-RR (8T)", s_4h, t_4h),
            ("GLIE-GT-RR (8T)", s_gtr, t_gtr),
            ("GLIE-GT-Lite (Adapt)", s_lt, t_lt),
        ]
        if pct == 60:
            s_gt, t_gt, _ = neural_adaptive_select(glie_gt, G_pref_emp, k, top_m_verify=8, adaptive_block=True, device="cpu")
            raw_m.append(("GLIE-GT (Adapt)", s_gt, t_gt))

        mapped = [[g2l_all[pref_nodes[u]] for u in s] for _, s, _ in raw_m]
        ev_fut_ic = paired_spread_csr_eval(fwd_fut, mapped, trials=1000, seed=9400 + pct, num_threads=8)
        sp_methods: Dict[str, Any] = {}
        for idx, (nm, _, tm) in enumerate(raw_m):
            tot_r, down_r, nd_r = _replay_reach(mapped[idx])
            ic_m = float(ev_fut_ic[idx].mean())
            ic_s = float(ev_fut_ic[idx].std(ddof=1) / math.sqrt(1000))
            sp_methods[nm] = {
                "replay_total_reach": int(tot_r),
                "replay_downstream": int(down_r),
                "non_direct_reach": int(nd_r),
                "future_weighted_ic": round(ic_m, 2),
                "future_weighted_se": round(ic_s, 2),
                "sel_time_sec": round(float(tm), 4),
                "prep_plus_sel_sec": round(float(graph_prep_sec + tm), 4),
            }
        splits_out[f"{pct}%"] = {
            "cut_timestamp": int(cut_ts),
            "prefix_events": len(pref_events),
            "future_events": len(fut_events),
            "prefix_nodes": n_pref,
            "graph_prep_sec": round(graph_prep_sec, 4),
            "methods": sp_methods,
        }
        best_r_m = max(sp_methods.items(), key=lambda kv: kv[1]["replay_total_reach"])
        print(
            f"  [Higgs {pct}% split] Top={best_r_m[0]} ({best_r_m[1]['replay_total_reach']:,d}) | "
            f"Deg={sp_methods['Degree (Prefix)']['replay_total_reach']:,d} | "
            f"RecEvDeg={sp_methods['Recent-Event-Deg (Tail20%)']['replay_total_reach']:,d} | "
            f"DD={sp_methods['DegreeDiscount']['replay_total_reach']:,d} | "
            f"V1={sp_methods['Adaptive-V1 (8T)']['replay_total_reach']:,d} | "
            f"Lite={sp_methods['GLIE-GT-Lite (Adapt)']['replay_total_reach']:,d} ({sp_methods['GLIE-GT-Lite (Adapt)']['sel_time_sec']:.2f}s)",
            flush=True,
        )

    return {
        "dataset": "snap-higgs-activity_time (RT)",
        "methodology_note": "Time-respecting reachability replay on held-out observed RT interactions (NOT causal intervention proof); edge probability p_uv = clip(1-0.85^c_uv, 0.01, 0.50) is a multiplicity weighting model.",
        "total_rt_events": len(raw_events),
        "future_total_nodes": n_all,
        "budget": k,
        "splits": splits_out,
        # Headline 60% backward reference fields
        "methods": splits_out["60%"]["methods"],
    }


def benchmark_touplegdd_deepwalk() -> Dict[str, Any]:
    """Multi-seed (`{42, 123, 999}`) DeepWalkNeg embedding sensitivity check for ToupleGDD (`Tripling`)."""
    print("\n=== [Add-3] ToupleGDD Multi-Seed DeepWalkNeg Sensitivity Check ===", flush=True)
    ckpt_p = TOUPLEGDD_DIR / "tripling.ckpt"
    if not ckpt_p.exists():
        return {"skipped": "ToupleGDD checkpoint missing"}

    tg_hash = subprocess.check_output(["git", "-C", str(TOUPLEGDD_DIR), "rev-parse", "HEAD"], text=True).strip()
    ckpt_sha = sha256_file(ckpt_p)

    sys.path.insert(0, str(TOUPLEGDD_DIR))
    import models as tgdd_models  # noqa: E402
    from torch_geometric.data import Batch, Data  # noqa: E402

    class _AdjWrap:
        def __init__(self, G: nx.DiGraph) -> None:
            self.num_nodes = G.number_of_nodes()
            self._adj = [list(G.successors(u)) for u in range(self.num_nodes)]

        def get_children(self, u: int) -> List[int]:
            return self._adj[u]

    device = torch.device("cpu")
    tripling = tgdd_models.Tripling(
        embed_dim=50, sgate_l1_dim=128, tgate_l1_dim=128, T=3, hidden_dims=[50, 50, 50], w_scale=0.01
    ).to(device)
    tripling.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
    tripling.eval()

    out: Dict[str, Any] = {
        "upstream_provenance": {
            "repo": "Dtrycode/ToupleGDD",
            "git_commit": tg_hash,
            "tripling_ckpt_sha256": ckpt_sha,
            "analysis_scope": "embedding_init_sensitivity_only_not_end_to_end_retraining",
        },
        "datasets": {},
    }
    dw_seeds = (42, 123, 999)
    for ds in ("CA-GrQc", "CA-HepTh", "Wiki-Vote", "ego-Facebook"):
        G = load_static_graph(ds)
        fwd, _ = build_fwd_rev_csr(G)
        edges = list(G.edges(data="weight"))
        edge_index = torch.tensor([(u, v) for u, v, _ in edges], dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor([float(w) for _, _, w in edges], dtype=torch.float32)
        n = G.number_of_nodes()

        def _select(embed_100: torch.Tensor) -> Tuple[List[int], float]:
            t0 = time.perf_counter()
            state = torch.zeros(n, dtype=torch.float32)
            seeds: List[int] = []
            with torch.no_grad():
                for _ in range(20):
                    x = torch.cat((embed_100, state.unsqueeze(dim=1)), dim=-1)
                    batch = Batch.from_data_list([Data(x=x, edge_index=edge_index, edge_weight=edge_weight)])
                    q_vals = tripling(batch).squeeze(dim=1)
                    q_vals[state > 0.5] = -1e9
                    act = int(torch.argmax(q_vals).item())
                    seeds.append(act)
                    state[act] = 1.0
            return seeds, time.perf_counter() - t0

        import random as _random
        ep0_runs = []
        dw_runs = []
        dw_times = []
        for sd in dw_seeds:
            _random.seed(sd)
            np.random.seed(sd)
            torch.manual_seed(sd)
            emb_g = torch.empty((n, 100), dtype=torch.float32)
            torch.nn.init.normal_(emb_g)
            s0, t0_sel = _select(emb_g)
            ep0_runs.append((s0, t0_sel))

            t_dw0 = time.perf_counter()
            _random.seed(sd)
            np.random.seed(sd)
            torch.manual_seed(sd)
            dw = tgdd_models.DeepWalkNeg(
                _AdjWrap(G), embedding_dim=50, walk_length=3, r_hop=5, r_hop_size=5,
                walks_per_node=20, num_negative_samples=5, restart=0.15, sparse=True,
            ).to(device)
            loader = dw.loader(batch_size=128, shuffle=True, num_workers=0)
            opt = torch.optim.SparseAdam(list(dw.parameters()), lr=0.01)
            for _ in range(10):
                dw.train()
                for pos_rw, neg_rw in loader:
                    opt.zero_grad()
                    loss = dw.loss(pos_rw, neg_rw)
                    loss.backward()
                    opt.step()
            emb_dw = dw().detach().cpu()[:, :100].clone()
            dw_times.append(time.perf_counter() - t_dw0)
            s_d, t_d = _select(emb_dw)
            dw_runs.append((s_d, t_d))

        ev = paired_spread_csr_eval(
            fwd, [r[0] for r in ep0_runs] + [r[0] for r in dw_runs], trials=1000, seed=7701, num_threads=8
        )
        ep0_means = [float(ev[i].mean()) for i in range(len(dw_seeds))]
        dw_means = [float(ev[len(dw_seeds) + i].mean()) for i in range(len(dw_seeds))]
        ep0_avg_worlds = np.mean([ev[i] for i in range(len(dw_seeds))], axis=0)
        dw_avg_worlds = np.mean([ev[len(dw_seeds) + i] for i in range(len(dw_seeds))], axis=0)
        ci_delta = _paired_ci_95(dw_avg_worlds, ep0_avg_worlds)
        out["datasets"][ds] = {
            "num_epochs_0": {
                "spread": round(float(np.mean(ep0_means)), 2),
                "spread_std": round(float(np.std(ep0_means, ddof=1)), 2),
                "sel_sec": round(float(np.median([r[1] for r in ep0_runs])), 3),
            },
            "deepwalk_10ep_3seed": {
                "spread_mean": round(float(np.mean(dw_means)), 2),
                "spread_std": round(float(np.std(dw_means, ddof=1)), 2),
                "dw_median_sec": round(float(np.median(dw_times)), 2),
                "ci_vs_ep0": ci_delta,
            },
        }
        print(
            f"  [{ds:12s}] ep=0(3-seed)={out['datasets'][ds]['num_epochs_0']['spread']:.2f}±{out['datasets'][ds]['num_epochs_0']['spread_std']:.2f} | "
            f"DW-10ep(3-seed)={out['datasets'][ds]['deepwalk_10ep_3seed']['spread_mean']:.2f}±{out['datasets'][ds]['deepwalk_10ep_3seed']['spread_std']:.2f} "
            f"(CI=[{ci_delta['ci95_low']:+.2f}, {ci_delta['ci95_high']:+.2f}])",
            flush=True,
        )
    return out


def diagnose_cagrqc_const010_collapse() -> Dict[str, Any]:
    """
    Candidate Diversity and Shortlist Recovery on CA-GrQc Const-0.10:
      - Uses EXACT `info["shortlist"]` returned by `glie_gt_rr_select`.
      - Compares Raw-300, Random-300-from-1200 (pool-size control), and MMR-Diverse-300 (ov <= 0.35)
        across ALL rankers (`Trained-GLIE-GT`, `FourHop`, `TwoHop`, `Degree`), holding `fixed_rr=24000` + `NoSwap`.
    """
    print("\n=== [Add-4] CA-GrQc Const-0.10 Candidate Diversity & Training-Free Controls ===", flush=True)
    G = assign_constant_cascade_probs(load_static_graph("CA-GrQc").copy(), p=0.10)
    fwd, rev = build_fwd_rev_csr(G)
    n = G.number_of_nodes()
    _, glie_gt, _ = load_trained_models()
    torch.manual_seed(99)
    gt_rand = GLIEGraphTransformer(6, 64, 3, 4, 0.1).eval()

    s_celf, _, _ = celf_csr_seeds(fwd, list(range(n)), 20, mc_sims=1000, seed=43)
    celf_set = set(s_celf)

    def _mmr_pool(ordered_1200: List[int]) -> List[int]:
        div_pool: List[int] = []
        deferred: List[int] = []
        cov_aud: set[int] = set()
        for u in ordered_1200:
            nbrs = set(fwd.indices[fwd.indptr[u] : fwd.indptr[u + 1]].tolist())
            ov = float(len(nbrs & cov_aud)) / max(1.0, float(len(nbrs))) if nbrs else 0.0
            if not div_pool or ov <= 0.35:
                div_pool.append(u)
                cov_aud.add(u)
                cov_aud.update(nbrs)
                if len(div_pool) == 300:
                    break
            else:
                deferred.append(u)
        if len(div_pool) < 300:
            div_pool.extend(deferred[: 300 - len(div_pool)])
        return div_pool

    raw_configs = [
        ("Degree", None, lambda k_q: dict(use_neural=False, neural_k=0, deg_k=k_q, two_hop_k=0, four_hop_k=0, pr_k=0)),
        ("TwoHop", None, lambda k_q: dict(use_neural=False, neural_k=0, deg_k=0, two_hop_k=k_q, four_hop_k=0, pr_k=0)),
        ("FourHop", None, lambda k_q: dict(use_neural=False, neural_k=0, deg_k=0, two_hop_k=0, four_hop_k=k_q, pr_k=0)),
        ("RandInit-GT", gt_rand, lambda k_q: dict(use_neural=True, neural_k=k_q, deg_k=0, two_hop_k=0, four_hop_k=0, pr_k=0)),
        ("Trained-GLIE-GT (Raw-300)", glie_gt, lambda k_q: dict(use_neural=True, neural_k=k_q, deg_k=0, two_hop_k=0, four_hop_k=0, pr_k=0)),
    ]
    rows: Dict[str, Any] = {}
    sets = [s_celf]
    pools_exact: Dict[str, List[int]] = {}
    sel_names = ["CELF-Unrest"]
    top1200_pools: Dict[str, List[int]] = {}
    for nm, mdl, kw_fn in raw_configs:
        s_rr, _, inf = glie_gt_rr_select(
            mdl, fwd_csr=fwd, rev_csr=rev, k=20, num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=False, use_cache=False, **kw_fn(300)
        )
        sets.append(s_rr)
        pools_exact[nm] = list(inf["shortlist"])
        sel_names.append(nm)
        if nm != "RandInit-GT":
            _, _, inf12 = glie_gt_rr_select(
                mdl, fwd_csr=fwd, rev_csr=rev, k=20, num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=False, use_cache=False, **kw_fn(1200)
            )
            top1200_pools[nm] = list(inf12["shortlist"])

    # Random 300 from GLIE-GT top-1200 control (universe-expansion control without MMR)
    rng_ctrl = np.random.default_rng(42)
    gt_1200 = top1200_pools["Trained-GLIE-GT (Raw-300)"]
    rand_idx = sorted(rng_ctrl.choice(len(gt_1200), size=300, replace=False).tolist())
    rand_300_pool = [gt_1200[j] for j in rand_idx]
    s_rand12, _, _ = candidate_rr_seeds(rev, rand_300_pool, k=20, fixed_rr=24000, max_rr=24000, seed=42, num_threads=4)
    sets.append(s_rand12)
    pools_exact["Trained-GLIE-GT (Rand300-from-1200)"] = rand_300_pool
    sel_names.append("Trained-GLIE-GT (Rand300-from-1200)")

    # Apply identical MMR diversification across ALL rankers (Trained-GLIE-GT + training-free controls!)
    for src_nm, out_nm in [
        ("Degree", "Degree (MMR-Diverse-300)"),
        ("TwoHop", "TwoHop (MMR-Diverse-300)"),
        ("FourHop", "FourHop (MMR-Diverse-300)"),
        ("Trained-GLIE-GT (Raw-300)", "Trained-GLIE-GT (MMR-Diverse-300)"),
    ]:
        div_p = _mmr_pool(top1200_pools[src_nm])
        s_div, _, _ = candidate_rr_seeds(rev, div_p, k=20, fixed_rr=24000, max_rr=24000, seed=42, num_threads=4)
        sets.append(s_div)
        pools_exact[out_nm] = div_p
        sel_names.append(out_nm)

    ev = paired_spread_csr_eval(fwd, sets, trials=2000, seed=777, num_threads=8)
    raw_idx = sel_names.index("Trained-GLIE-GT (Raw-300)")
    div_idx = sel_names.index("Trained-GLIE-GT (MMR-Diverse-300)")
    two_mmr_idx = sel_names.index("TwoHop (MMR-Diverse-300)")

    for i, nm in enumerate(sel_names):
        s = sets[i]
        pool = pools_exact.get(nm, [])
        reach1 = len(set().union(*[set(G.successors(u)) | {u} for u in s]))
        entry: Dict[str, Any] = {
            "spread_2000w": round(float(ev[i].mean()), 2),
            "seed_subgraph_edges": int(G.subgraph(s).number_of_edges()),
            "one_hop_union": int(reach1),
        }
        if pool:
            entry["exact_shortlist_len"] = len(pool)
            entry["celf_recall_in_300_pool"] = int(len(set(pool) & celf_set))
            entry["celf_recall_in_20_seeds"] = int(len(set(s) & celf_set))
            entry["pool_subgraph_edges"] = int(G.subgraph(pool).number_of_edges())
        rows[nm] = entry
        print(f"  [{nm:36s}] spread={entry['spread_2000w']:.2f} | pool_recall={entry.get('celf_recall_in_300_pool', '-')}/20 | pool_edges={entry.get('pool_subgraph_edges', '-')} | 1hop_union={reach1}", flush=True)

    rows["diversity_intervention_ci"] = _paired_ci_95(ev[div_idx], ev[raw_idx])
    rows["trained_mmr_minus_twohop_mmr_ci"] = _paired_ci_95(ev[div_idx], ev[two_mmr_idx])
    print(f"  [MMR Diversity (GLIE-GT)] Δ={rows['diversity_intervention_ci']} | vs TwoHop-MMR={rows['trained_mmr_minus_twohop_mmr_ci']}", flush=True)
    return rows


def main() -> None:
    import argparse
    from src.run_manifest import resolve_paper_run_dir

    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["all"], choices=["all", "opim", "higgs", "deepwalk", "mmr"])
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory to mirror external_and_real_cascade.json")
    args = parser.parse_args()
    parts = {"opim", "higgs", "deepwalk", "mmr"} if "all" in args.parts else set(args.parts)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "external_and_real_cascade.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    block_provenance: Dict[str, Any] = existing.get("block_provenance", {}) if isinstance(existing.get("block_provenance"), dict) else {}
    if "opim" in parts or "official_opim" not in existing:
        opim_res = benchmark_official_opim()
        block_provenance["official_opim"] = {
            "status": "fresh",
            "per_rep_times_recorded": True,
        }
    else:
        opim_res = existing["official_opim"]
        for dk, dv in opim_res.get("datasets", {}).items():
            for ak, av in dv.get("arms", {}).items():
                if "time_iqr_sec" in av and "time_range_sec" not in av:
                    av["time_range_sec"] = av.pop("time_iqr_sec")
                av.setdefault("rng_mode", "time(nullptr)_upstream_seed" if "Official" in ak else "deterministic_splitmix64")
        block_provenance["official_opim"] = {
            "status": "reused_from_v24",
            "per_rep_times_recorded": False,
            "note": "Aggregated 3-rep OPIM summary carried forward from v2.4; per_rep_times_sec is captured prospectively when --parts opim runs",
        }

    higgs_res = benchmark_higgs_real_cascades() if "higgs" in parts else existing["higgs_real_cascades"]
    block_provenance["higgs_real_cascades"] = {
        "status": "fresh" if "higgs" in parts else block_provenance.get("higgs_real_cascades", {}).get("status", "reused"),
        "note": "5-split Higgs temporal reachability replay under 3-bank Confidence-RR",
    }
    dw_res = benchmark_touplegdd_deepwalk() if "deepwalk" in parts else existing["touplegdd_deepwalk"]
    block_provenance["touplegdd_deepwalk"] = {
        "status": "fresh" if "deepwalk" in parts else block_provenance.get("touplegdd_deepwalk", {}).get("status", "reused"),
        "note": "Matched 3-seed embedding sensitivity (upstream random_walk uses unseeded random.Random())",
    }
    mmr_res = diagnose_cagrqc_const010_collapse() if "mmr" in parts else existing["cagrqc_const010_diagnostic"]
    block_provenance["cagrqc_const010_diagnostic"] = {
        "status": "fresh" if "mmr" in parts else block_provenance.get("cagrqc_const010_diagnostic", {}).get("status", "reused"),
        "note": "CA-GrQc Const-0.10 Rand-1200 & training-free MMR shortlist controls",
    }

    payload = {
        "block_provenance": block_provenance,
        "official_opim": opim_res,
        "higgs_real_cascades": higgs_res,
        "touplegdd_deepwalk": dw_res,
        "cagrqc_const010_diagnostic": mmr_res,
    }
    raw = json.dumps(payload, indent=2)
    out_path.write_text(raw, encoding="utf-8")
    sync_dir = Path(args.run_dir) if args.run_dir else resolve_paper_run_dir()
    if sync_dir is not None:
        from src.run_manifest import mark_run_artifact_fresh
        sync_dir.mkdir(parents=True, exist_ok=True)
        (sync_dir / "external_and_real_cascade.json").write_text(raw, encoding="utf-8")
        mark_run_artifact_fresh(sync_dir, "external_and_real_cascade.json")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
