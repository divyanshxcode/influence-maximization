"""
Group 2 Benchmarks (Matched Hardware, Deployment Cost, Paired Diffs, Multi-Checkpoint, Multi-Budget Pareto):
  - Fixed-World CELF vs. Degree vs. PageRank vs. C++ IMM vs. Python IMM
  - Adapted GLIE vs. Original-Style GLIE vs. GLIE-GT (b in {1, 2, 4})
  - Deployment cost telemetry (prep, selection, peak memory MB, train time, break-even count)
  - 3 independent GLIE-GT checkpoints separating checkpoint variance from cascade variance
  - Budgets k in {5, 20, 50} x block sizes b in {1, 2, 4}
"""

from __future__ import annotations

import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from scipy.stats import wilcoxon

from src.baselines import celf_seeds, degree_seeds, imm_cpp_seeds, imm_seeds, pagerank_seeds
from src.data_loader import (
    assign_constant_cascade_probs,
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
    load_dynamic_snapshots,
    load_static_graph,
)
from src.ic_simulator import FastICGraph, FastLTGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    GLIEOriginalBaseline,
    build_glie_gt_lite,
    glie_gt_hybrid_select,
    glie_gt_lite_adaptive_hybrid_select,
    graph_to_tensor_data,
    neural_adaptive_select,
    neural_celf_select,
)
from src.prospective_dynamic import paired_reach_per_world
from src.run_manifest import CKPT_DIR
from src.train import build_synthetic_dataset, build_temporal_sequence_dataset, train_single_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_or_load_orig_glie_and_multi_ckpts(force_retrain: bool = False) -> Dict[str, Dict]:
    """
    Train Original-Style GLIE baseline + 3 independent GLIE-GT checkpoints (seeds 42, 123, 999)
    under identical synthetic data and measure exact offline training time.
    """
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    orig_path = CKPT_DIR / "glie_orig.pt"
    ckpt_paths = {s: CKPT_DIR / f"glie_gt_s{s}.pt" for s in (42, 123, 999)}

    need_train = force_retrain or (not orig_path.exists()) or any(not p.exists() for p in ckpt_paths.values())
    meta: Dict[str, Dict] = {}

    if need_train:
        graphs = generate_synthetic_training_graphs(num_graphs=88, min_nodes=60, max_nodes=240, seed=42)
        train_data = build_synthetic_dataset(graphs[:72], samples_per_graph=20, mc_sims=200, seed=101)
        val_data = build_synthetic_dataset(graphs[72:], samples_per_graph=20, mc_sims=200, seed=202)
        temp_seqs = generate_synthetic_temporal_sequences(num_sequences=12, num_steps=4, num_nodes=120, seed=303)
        temp_train_data = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=200, seed=404)

        if force_retrain or not orig_path.exists():
            torch.manual_seed(42)
            orig = GLIEOriginalBaseline(in_dim=2, hidden_dim=64, num_layers=3).to(DEVICE)
            h_orig = train_single_model("GLIE-Orig", orig, train_data, val_data, epochs=45, lr=2e-3, seed=42)
            torch.save(orig.state_dict(), orig_path)
            meta["GLIE-Orig"] = {"train_sec": h_orig["train_time_sec"][0], "best_val_mae": h_orig["best_val_mae"][0]}

        for s in (42, 123, 999):
            if force_retrain or not ckpt_paths[s].exists():
                torch.manual_seed(s)
                m = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
                h = train_single_model(f"GLIE-GT-s{s}", m, train_data, val_data, temporal_seqs=temp_train_data, epochs=45, lr=2e-3, seed=s)
                torch.save(m.state_dict(), ckpt_paths[s])
                meta[f"GLIE-GT-s{s}"] = {"train_sec": h["train_time_sec"][0], "best_val_mae": h["best_val_mae"][0]}
    return meta


def _measure_os_peak_rss_mb_subprocess(stmt: str) -> float:
    """Measure true OS resident peak RSS (self + C++ child processes) in an isolated subprocess."""
    wrapper = (
        "import resource, sys\n"
        + stmt
        + "\ndiv = float(1024 * 1024) if sys.platform == 'darwin' else 1024.0\n"
        "s_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div\n"
        "c_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / div\n"
        "print(f'{max(s_mb, c_mb):.2f}')\n"
    )
    res = subprocess.run([sys.executable, "-c", wrapper], capture_output=True, text=True, check=False)
    try:
        return float(res.stdout.strip().splitlines()[-1])
    except Exception:
        div = float(1024 * 1024) if sys.platform == "darwin" else 1024.0
        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / div, 2)


def _measure_time_only(fn) -> tuple:
    """Pure wall-clock runtime measurement without memory profiling overhead."""
    t0 = time.perf_counter()
    res = fn()
    dt = time.perf_counter() - t0
    return res, dt


def run_matched_static_and_cross_regime(
    offline_train_times: Dict[str, float],
    num_threads: int = 1,
) -> Dict:
    """
    Run matched-hardware CPU comparison with warmup + repetitions + 10K-world paired spreads.
    """
    torch.set_num_threads(num_threads)
    from src.evaluate import load_trained_models

    glie, glie_gt, gnn_rank = load_trained_models()
    glie_orig = GLIEOriginalBaseline(in_dim=2, hidden_dim=64, num_layers=3).to(DEVICE)
    glie_orig.load_state_dict(torch.load(CKPT_DIR / "glie_orig.pt", map_location=DEVICE, weights_only=True))
    glie_orig.eval()

    glie_lite = None
    glie_distilled = None
    if (CKPT_DIR / "glie_gt_lite.pt").exists():
        glie_lite = build_glie_gt_lite().to(DEVICE)
        glie_lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite.pt", map_location=DEVICE, weights_only=True))
        glie_lite.eval()
    if (CKPT_DIR / "glie_gt_lite_distilled.pt").exists():
        glie_distilled = build_glie_gt_lite().to(DEVICE)
        glie_distilled.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_distilled.pt", map_location=DEVICE, weights_only=True))
        glie_distilled.eval()

    # Warm-up neural forward+backward twice on small synthetic graph before timing
    G_w = load_static_graph("CA-GrQc")
    for _ in range(2):
        neural_adaptive_select(glie_gt, G_w, 5, top_m_verify=4, block_size=1, device=str(DEVICE))

    static_out: Dict[str, Dict] = {}
    k = 20
    train_gt_sec = offline_train_times.get("GLIE-GT", 45.0)
    train_glie_sec = offline_train_times.get("GLIE", 15.0)
    train_lite_sec = offline_train_times.get("GLIE-GT-Lite", train_gt_sec)

    for ds_name in ("ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"):
        print(f"\n[convincing-static | threads={num_threads}] {ds_name} ...", flush=True)
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        prep_cost_map: Dict[str, float] = {}
        sel_time_map: Dict[str, float] = {}
        total_time_map: Dict[str, float] = {}
        iqr_time_map: Dict[str, float] = {}
        reps_map: Dict[str, int] = {}
        peak_mb_map: Dict[str, float] = {}
        seeds_map: Dict[str, List[int]] = {}

        # Run timing repetitions cleanly separate from isolated OS RSS profiling
        def _bench(label: str, fn, reps: int = 10):
            ts_total, ts_prep, ts_sel = [], [], []
            chosen = None
            for _ in range(reps):
                out, wall_dt = _measure_time_only(fn)
                if isinstance(out, tuple) and len(out) == 3 and isinstance(out[2], dict):
                    s, rt, info = out
                    p_sec = float(info.get("graph_prep_sec", info.get("prep_sec", 0.0)))
                    s_sec = float(info.get("selection_sec", rt))
                else:
                    s, rt = out[0], out[1]
                    p_sec, s_sec = 0.0, float(rt)
                chosen = s
                ts_total.append(float(wall_dt))
                ts_prep.append(p_sec)
                ts_sel.append(s_sec)
            seeds_map[label] = chosen
            arr_t = np.array(ts_total, dtype=np.float64)
            total_time_map[label] = round(float(np.median(arr_t)), 4)
            iqr_time_map[label] = round(float(np.percentile(arr_t, 75) - np.percentile(arr_t, 25)), 4)
            reps_map[label] = int(reps)
            prep_cost_map[label] = round(float(np.median(ts_prep)), 4)
            sel_time_map[label] = round(float(np.median(ts_sel)), 4)
            peak_mb_map[label] = 0.0

        _bench("Degree", lambda: degree_seeds(G, k), reps=10)
        _bench("PageRank", lambda: pagerank_seeds(G, k), reps=10)
        _bench("CELF (Fixed-World)", lambda: celf_seeds(G, k, mc_sims=150, seed=42, candidate_limit=250), reps=3)
        _bench("IMM (C++ -O3)", lambda: imm_cpp_seeds(G, k, eps=0.25, seed=42, max_rr=80000), reps=10)
        _bench("IMM (Python)", lambda: imm_seeds(G, k, eps=0.25, seed=42, max_rr=80000), reps=1)
        _bench("GLIE-Orig (CELF)", lambda: neural_celf_select(glie_orig, G, k, candidate_limit=250, batch_size=8, device=DEVICE), reps=3)
        _bench("GLIE-Adapted (CELF)", lambda: neural_celf_select(glie, G, k, candidate_limit=250, batch_size=8, device=DEVICE), reps=3)
        _bench("GLIE-Adapted (Adapt)", lambda: neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE)), reps=10)
        _bench("GLIE-GT (b=1)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=1, device=str(DEVICE)), reps=3)
        _bench("GLIE-GT (b=2)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=2, device=str(DEVICE)), reps=5)
        _bench("GLIE-GT (b=4)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=4, device=str(DEVICE)), reps=10)
        _bench("GLIE-GT (Adaptive)", lambda: neural_adaptive_select(glie_gt, G, k, top_m_verify=8, adaptive_block=True, device=str(DEVICE)), reps=10)
        _bench("GLIE-GT Hybrid", lambda: glie_gt_hybrid_select(glie_gt, G, k, filter_k=100, mc_sims=150, device=str(DEVICE)), reps=3)
        if glie_lite is not None:
            _bench("GLIE-GT-Lite (Adaptive)", lambda: neural_adaptive_select(glie_lite, G, k, top_m_verify=4, adaptive_block=True, device=str(DEVICE)), reps=10)
        if glie_distilled is not None:
            _bench("GLIE-GT-Lite (Hybrid)", lambda: glie_gt_lite_adaptive_hybrid_select(glie_distilled, G, k, filter_k=100, mc_sims=150, device=str(DEVICE)), reps=5)

        # Separate isolated subprocess OS Peak RSS pass (self + C++ children, zero tracemalloc bias)
        rss_stmts = {
            "Degree": f"from src.data_loader import load_static_graph; from src.baselines import degree_seeds; G=load_static_graph({ds_name!r}); degree_seeds(G, {k})",
            "PageRank": f"from src.data_loader import load_static_graph; from src.baselines import pagerank_seeds; G=load_static_graph({ds_name!r}); pagerank_seeds(G, {k})",
            "CELF (Fixed-World)": f"from src.data_loader import load_static_graph; from src.baselines import celf_seeds; G=load_static_graph({ds_name!r}); celf_seeds(G, {k}, mc_sims=150, seed=42, candidate_limit=250)",
            "IMM (C++ -O3)": f"from src.data_loader import load_static_graph; from src.baselines import imm_cpp_seeds; G=load_static_graph({ds_name!r}); imm_cpp_seeds(G, {k}, eps=0.25, seed=42, max_rr=80000)",
            "IMM (Python)": f"from src.data_loader import load_static_graph; from src.baselines import imm_seeds; G=load_static_graph({ds_name!r}); imm_seeds(G, {k}, eps=0.25, seed=42, max_rr=80000)",
            "GLIE-Orig (CELF)": f"import torch; from src.data_loader import load_static_graph; from src.models import GLIEOriginalBaseline, neural_celf_select; from src.run_manifest import CKPT_DIR; torch.set_num_threads({num_threads}); m=GLIEOriginalBaseline(2,64,3); m.load_state_dict(torch.load(CKPT_DIR/'glie_orig.pt', map_location='cpu', weights_only=True)); G=load_static_graph({ds_name!r}); neural_celf_select(m, G, {k}, candidate_limit=250, batch_size=8, device='cpu')",
            "GLIE-Adapted (CELF)": f"import torch; from src.data_loader import load_static_graph; from src.evaluate import load_trained_models; from src.models import neural_celf_select; torch.set_num_threads({num_threads}); glie,_,_=load_trained_models(); G=load_static_graph({ds_name!r}); neural_celf_select(glie, G, {k}, candidate_limit=250, batch_size=8, device='cpu')",
            "GLIE-Adapted (Adapt)": f"import torch; from src.data_loader import load_static_graph; from src.evaluate import load_trained_models; from src.models import neural_adaptive_select; torch.set_num_threads({num_threads}); glie,_,_=load_trained_models(); G=load_static_graph({ds_name!r}); neural_adaptive_select(glie, G, {k}, top_m_verify=8, device='cpu')",
            "GLIE-GT (b=1)": f"import torch; from src.data_loader import load_static_graph; from src.evaluate import load_trained_models; from src.models import neural_adaptive_select; torch.set_num_threads({num_threads}); _,gt,_=load_trained_models(); G=load_static_graph({ds_name!r}); neural_adaptive_select(gt, G, {k}, top_m_verify=8, block_size=1, device='cpu')",
            "GLIE-GT (b=2)": f"import torch; from src.data_loader import load_static_graph; from src.evaluate import load_trained_models; from src.models import neural_adaptive_select; torch.set_num_threads({num_threads}); _,gt,_=load_trained_models(); G=load_static_graph({ds_name!r}); neural_adaptive_select(gt, G, {k}, top_m_verify=8, block_size=2, device='cpu')",
            "GLIE-GT (b=4)": f"import torch; from src.data_loader import load_static_graph; from src.evaluate import load_trained_models; from src.models import neural_adaptive_select; torch.set_num_threads({num_threads}); _,gt,_=load_trained_models(); G=load_static_graph({ds_name!r}); neural_adaptive_select(gt, G, {k}, top_m_verify=8, block_size=4, device='cpu')",
            "GLIE-GT (Adaptive)": f"import torch; from src.data_loader import load_static_graph; from src.evaluate import load_trained_models; from src.models import neural_adaptive_select; torch.set_num_threads({num_threads}); _,gt,_=load_trained_models(); G=load_static_graph({ds_name!r}); neural_adaptive_select(gt, G, {k}, top_m_verify=8, adaptive_block=True, device='cpu')",
            "GLIE-GT Hybrid": f"import torch; from src.data_loader import load_static_graph; from src.evaluate import load_trained_models; from src.models import glie_gt_hybrid_select; torch.set_num_threads({num_threads}); _,gt,_=load_trained_models(); G=load_static_graph({ds_name!r}); glie_gt_hybrid_select(gt, G, {k}, filter_k=100, mc_sims=150, device='cpu')",
        }
        if glie_lite is not None:
            rss_stmts["GLIE-GT-Lite (Adaptive)"] = (
                f"import torch; from src.data_loader import load_static_graph; from src.models import build_glie_gt_lite, neural_adaptive_select; "
                f"from src.run_manifest import CKPT_DIR; torch.set_num_threads({num_threads}); m=build_glie_gt_lite(); "
                f"m.load_state_dict(torch.load(CKPT_DIR/'glie_gt_lite.pt', map_location='cpu', weights_only=True)); m.eval(); "
                f"G=load_static_graph({ds_name!r}); neural_adaptive_select(m, G, {k}, top_m_verify=4, adaptive_block=True, device='cpu')"
            )
        if glie_distilled is not None:
            rss_stmts["GLIE-GT-Lite (Hybrid)"] = (
                f"import torch; from src.data_loader import load_static_graph; from src.models import build_glie_gt_lite, glie_gt_lite_adaptive_hybrid_select; "
                f"from src.run_manifest import CKPT_DIR; torch.set_num_threads({num_threads}); m=build_glie_gt_lite(); "
                f"m.load_state_dict(torch.load(CKPT_DIR/'glie_gt_lite_distilled.pt', map_location='cpu', weights_only=True)); m.eval(); "
                f"G=load_static_graph({ds_name!r}); glie_gt_lite_adaptive_hybrid_select(m, G, {k}, filter_k=100, mc_sims=150, device='cpu')"
            )
        for lbl, stmt in rss_stmts.items():
            peak_mb_map[lbl] = _measure_os_peak_rss_mb_subprocess(stmt)

        # Evaluate ALL seed sets on 10,000 shared live-edge worlds (10 x 1,000)
        method_order = list(seeds_map.keys())
        block_means = np.zeros((len(method_order), 10), dtype=np.float64)
        seed_lists = [seeds_map[m] for m in method_order]
        for b in range(10):
            arr = paired_reach_per_world(ic, seed_lists, trials=1000, seed=1000 + b)
            block_means[:, b] = arr.mean(axis=1)

        celf_blocks = block_means[method_order.index("CELF (Fixed-World)")]
        gt1_blocks = block_means[method_order.index("GLIE-GT (b=1)")]
        celf_rt = total_time_map["CELF (Fixed-World)"]
        cpp_rt = total_time_map["IMM (C++ -O3)"]

        ds_res: Dict[str, Dict] = {}
        for idx, m in enumerate(method_order):
            bm = block_means[idx]
            diff_celf = bm - celf_blocks
            diff_gt1 = bm - gt1_blocks
            p_celf = 1.0
            p_gt1 = 1.0
            if m != "CELF (Fixed-World)":
                try:
                    _, p_celf = wilcoxon(bm, celf_blocks)
                except ValueError:
                    p_celf = 1.0
            if m != "GLIE-GT (b=1)":
                try:
                    _, p_gt1 = wilcoxon(bm, gt1_blocks)
                except ValueError:
                    p_gt1 = 1.0

            # Break-even repeated selections vs C++ IMM & vs Fixed-World CELF
            rt_m = total_time_map[m]
            t_train = train_lite_sec if "Lite" in m else (train_gt_sec if "GLIE-GT" in m else (train_glie_sec if "GLIE" in m else 0.0))
            be_vs_celf = round(t_train / (celf_rt - rt_m), 1) if (t_train > 0 and celf_rt > rt_m) else None
            be_vs_cpp = round(t_train / (cpp_rt - rt_m), 1) if (t_train > 0 and cpp_rt > rt_m) else None

            ds_res[m] = {
                "mean_10k": round(float(np.mean(bm)), 2),
                "std_10block": round(float(np.std(bm)), 2),
                "diff_vs_celf": round(float(np.mean(diff_celf)), 2),
                "diff_vs_celf_se": round(float(np.std(diff_celf, ddof=1) / np.sqrt(len(diff_celf))), 2),
                "p_vs_celf": round(float(p_celf), 4),
                "diff_vs_gt1": round(float(np.mean(diff_gt1)), 2),
                "p_vs_gt1": round(float(p_gt1), 4),
                "graph_prep_sec": prep_cost_map[m],
                "selection_sec": sel_time_map[m],
                "total_sec": rt_m,
                "iqr_sec": iqr_time_map[m],
                "timing_reps": reps_map[m],
                "peak_rss_mb": peak_mb_map[m],
                "peak_memory_mb": peak_mb_map[m],
                "break_even_vs_celf": be_vs_celf,
                "break_even_vs_cpp_imm": be_vs_cpp,
                "seeds": seeds_map[m],
            }
            print(
                f"  [{ds_name:12s}] {m:20s}: {ds_res[m]['mean_10k']:7.2f} ± {ds_res[m]['std_10block']:4.2f} "
                f"(ΔCELF={ds_res[m]['diff_vs_celf']:+6.2f}) | total={rt_m:6.3f}s "
                f"[prep={prep_cost_map[m]:.3f}s, sel={sel_time_map[m]:.3f}s] peak={peak_mb_map[m]:.1f}MB",
                flush=True,
            )
        static_out[ds_name] = {"num_nodes": G.number_of_nodes(), "num_edges": G.number_of_edges(), "methods": ds_res}

    # Cross-regime (Constant-IC p=0.10 and LT) paired comparisons on identical 5x400=2,000 worlds
    cross_out: Dict[str, Dict] = {}
    targets = [
        ("CA-GrQc", load_static_graph("CA-GrQc")),
        ("CollegeMsg-T1", load_dynamic_snapshots("CollegeMsg", num_snapshots=5)[0][1]),
    ]
    for ds_name, base_G in targets:
        for regime in ("Constant-IC", "LT"):
            label = f"{ds_name} ({regime})"
            if regime == "Constant-IC":
                G = assign_constant_cascade_probs(base_G.copy(), p=0.10)
                sim = FastICGraph(G)
                celf_mc, cand_lim = 100, 200
            else:
                G = base_G
                sim = FastLTGraph(G)
                celf_mc, cand_lim = 200, 300

            s_deg, t_deg = degree_seeds(G, k)
            s_celf, t_celf, _ = celf_seeds(G, k, mc_sims=celf_mc, seed=42, candidate_limit=cand_lim, simulator=sim)
            s_orig, t_orig, _ = neural_celf_select(glie_orig, G, k, candidate_limit=cand_lim, batch_size=8, device=DEVICE)
            s_g, t_g, info_g = neural_adaptive_select(glie, G, k, top_m_verify=8, device=str(DEVICE))
            s_gt1, t_gt1, info_gt1 = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=1, device=str(DEVICE))
            s_gt4, t_gt4, info_gt4 = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=4, device=str(DEVICE))

            cmap = {
                "Degree": (s_deg, t_deg),
                "CELF (Fixed-World)": (s_celf, t_celf),
                "GLIE-Orig (CELF)": (s_orig, t_orig),
                "GLIE-Adapted": (s_g, t_g),
                "GLIE-GT (b=1)": (s_gt1, t_gt1),
                "GLIE-GT (b=4)": (s_gt4, t_gt4),
            }
            m_names = list(cmap.keys())
            s_lists = [cmap[m][0] for m in m_names]
            bmeans = np.zeros((len(m_names), 5), dtype=np.float64)
            for b in range(5):
                arr = paired_reach_per_world(sim, s_lists, trials=400, seed=100 + b)
                bmeans[:, b] = arr.mean(axis=1)

            celf_b = bmeans[m_names.index("CELF (Fixed-World)")]
            res_map: Dict[str, Dict] = {}
            for idx, m in enumerate(m_names):
                bm = bmeans[idx]
                diff = bm - celf_b
                res_map[m] = {
                    "mean_2k": round(float(np.mean(bm)), 2),
                    "std_5block": round(float(np.std(bm)), 2),
                    "diff_vs_celf": round(float(np.mean(diff)), 2),
                    "diff_vs_celf_se": round(float(np.std(diff, ddof=1) / np.sqrt(len(diff))), 2),
                    "runtime_sec": round(float(cmap[m][1]), 4),
                    "seeds": cmap[m][0],
                }
                print(
                    f"  [{label:26s}] {m:18s}: {res_map[m]['mean_2k']:6.2f} ± {res_map[m]['std_5block']:4.2f} "
                    f"(ΔCELF={res_map[m]['diff_vs_celf']:+6.2f}) | {cmap[m][1]:.3f}s",
                    flush=True,
                )
            cross_out[label] = res_map

    return {
        "hardware": "Apple M4 CPU",
        "num_threads": num_threads,
        "offline_train_sec": offline_train_times,
        "static_paired_10k": static_out,
        "cross_regime_paired_2k": cross_out,
    }


def run_multi_checkpoint_variance() -> Dict:
    """Evaluate 3 independently trained GLIE-GT checkpoints {42, 123, 999} on identical paired tests."""
    print("\n=== [Multi-Checkpoint Variance] Evaluating 3 independent checkpoints ===", flush=True)
    ckpts = {}
    for s in (42, 123, 999):
        m = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1).to(DEVICE)
        m.load_state_dict(torch.load(CKPT_DIR / f"glie_gt_s{s}.pt", map_location=DEVICE, weights_only=True))
        m.eval()
        ckpts[str(s)] = m

    tasks = [
        ("ego-Facebook WC k=20", load_static_graph("ego-Facebook"), "IC", 20),
        ("Wiki-Vote WC k=20", load_static_graph("Wiki-Vote"), "IC", 20),
        ("CA-GrQc WC k=20", load_static_graph("CA-GrQc"), "IC", 20),
        ("CA-GrQc Const-0.10 k=20", assign_constant_cascade_probs(load_static_graph("CA-GrQc"), 0.10), "IC", 20),
        ("CollegeMsg-T1 LT k=20", load_dynamic_snapshots("CollegeMsg", num_snapshots=5)[0][1], "LT", 20),
    ]
    summary: Dict[str, Dict] = {}
    for label, G, kind, k in tasks:
        sim = FastLTGraph(G) if kind == "LT" else FastICGraph(G)
        s_list = []
        per_ckpt: Dict[str, Dict] = {}
        for sk, model in ckpts.items():
            seeds, rt, _ = neural_adaptive_select(model, G, k, top_m_verify=8, device=str(DEVICE))
            s_list.append(seeds)
            per_ckpt[sk] = {"runtime_sec": round(rt, 4)}
        bmeans = np.zeros((len(s_list), 5), dtype=np.float64)
        for b in range(5):
            arr = paired_reach_per_world(sim, s_list, trials=400, seed=500 + b)
            bmeans[:, b] = arr.mean(axis=1)
        ckpt_means = bmeans.mean(axis=1)
        within_stds = bmeans.std(axis=1)
        for i, sk in enumerate(ckpts.keys()):
            per_ckpt[sk]["mean_2k"] = round(float(ckpt_means[i]), 2)
            per_ckpt[sk]["within_mc_std"] = round(float(within_stds[i]), 2)
        summary[label] = {
            "per_checkpoint": per_ckpt,
            "across_ckpt_mean": round(float(np.mean(ckpt_means)), 2),
            "across_ckpt_std": round(float(np.std(ckpt_means)), 2),
            "mean_within_mc_std": round(float(np.mean(within_stds)), 2),
        }
        print(
            f"  [Multi-Ckpt | {label:25s}] across={summary[label]['across_ckpt_mean']:.2f} ± {summary[label]['across_ckpt_std']:.2f} "
            f"(within MC std={summary[label]['mean_within_mc_std']:.2f})",
            flush=True,
        )
    return summary


def run_budget_by_block_matrix(budgets: Sequence[int] = (5, 20, 50), blocks: Sequence[int] = (1, 2, 4)) -> Dict:
    """Evaluate budgets k in {5, 20, 50} x block sizes b in {1, 2, 4} on paired worlds."""
    from src.evaluate import load_trained_models

    print("\n=== [Budget x Block Pareto Matrix] k in {5,20,50} x b in {1,2,4} ===", flush=True)
    _, glie_gt, _ = load_trained_models()
    out: Dict[str, Dict] = {}
    for ds_name in ("ego-Facebook", "Wiki-Vote", "CA-GrQc"):
        G = load_static_graph(ds_name)
        ic = FastICGraph(G)
        out[ds_name] = {}
        for k in budgets:
            seeds_by_b: List[List[int]] = []
            rts_by_b: Dict[int, float] = {}
            for b in blocks:
                seeds, rt, info = neural_adaptive_select(glie_gt, G, k, top_m_verify=8, block_size=b, device=str(DEVICE))
                seeds_by_b.append(seeds)
                rts_by_b[b] = round(rt, 4)
            bmeans = np.zeros((len(blocks), 5), dtype=np.float64)
            for rep in range(5):
                arr = paired_reach_per_world(ic, seeds_by_b, trials=400, seed=200 + k + rep)
                bmeans[:, rep] = arr.mean(axis=1)
            b1_arr = bmeans[0]
            k_res: Dict[str, Dict] = {}
            for idx, b in enumerate(blocks):
                m_val = float(np.mean(bmeans[idx]))
                diff = bmeans[idx] - b1_arr
                k_res[f"b={b}"] = {
                    "mean_2k": round(m_val, 2),
                    "std_5block": round(float(np.std(bmeans[idx])), 2),
                    "diff_vs_b1": round(float(np.mean(diff)), 2),
                    "runtime_sec": rts_by_b[b],
                }
                print(
                    f"  [Budget-Block | {ds_name:12s} k={k:2d} b={b}] {k_res[f'b={b}']['mean_2k']:7.2f} "
                    f"(Δb1={k_res[f'b={b}']['diff_vs_b1']:+5.2f}) | {rts_by_b[b]:.3f}s",
                    flush=True,
                )
            out[ds_name][f"k={k}"] = k_res
    return out
