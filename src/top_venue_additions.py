"""
Additional Conference-Rigor Benchmarks:
  1. Tang et al. (SIGMOD'18) Official C++ OPIM-C (`OPIM1.1`) vs Local C++ OPIM-C / IMM / Adaptive V1.
  2. Real-World Observed Cascade Diffusion (`SNAP Higgs Twitter` 354,930 chronological RT events):
     strict causal prefix empirical graph -> held-out future observed cascade rollout + empirical IC.
  3. ToupleGDD (`Tripling`) trained DeepWalkNeg (10 epochs) vs `runner.py` num_epochs=0 initialization.
  4. Mechanistic CA-GrQc Const-0.10 `Candidate-RR` shortlist concentration diagnostic.
"""

from __future__ import annotations

import gzip
import json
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

from src.baselines import degree_seeds
from src.data_loader import DATA_DIR, assign_constant_cascade_probs, load_static_graph
from src.evaluate import load_trained_models
from src.large_network_rr_benchmark import load_large_network_csr
from src.models import (
    GLIEGraphTransformer,
    build_glie_gt_lite,
    four_hop_marginal_rank,
    glie_gt_fast_empty_mask_rank,
    glie_gt_rr_select,
    neural_adaptive_select,
    structural_four_hop_rr_select,
)
from src.rr_native import (
    adaptive_structural_rr_v1_seeds,
    build_fwd_rev_csr,
    celf_csr_seeds,
    confidence_adaptive_rr_seeds,
    degree_discount_csr_seeds,
    imm_csr_seeds,
    opim_c_csr_seeds,
    paired_spread_csr_eval,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_DIR = ROOT_DIR / "checkpoints"
OFFICIAL_OPIM_DIR = ROOT_DIR / "external_baselines" / "OPIM1.1"
OFFICIAL_OPIM_BIN = OFFICIAL_OPIM_DIR / "OPIM1.1_bin"
TOUPLEGDD_DIR = ROOT_DIR / "external_baselines" / "ToupleGDD"


def _ensure_official_opim_binary() -> Path:
    if OFFICIAL_OPIM_BIN.exists():
        return OFFICIAL_OPIM_BIN
    cpp_path = OFFICIAL_OPIM_DIR / "OPIM.cpp"
    if not cpp_path.exists():
        raise FileNotFoundError(
            f"Official tangj90/OPIM source not found at {cpp_path}. "
            "Clone https://github.com/tangj90/OPIM into external_baselines/."
        )
    subprocess.run(
        ["c++", "-std=c++14", "-O3", "OPIM.cpp", "-o", OFFICIAL_OPIM_BIN.name, "-lm"],
        cwd=str(OFFICIAL_OPIM_DIR),
        check=True,
    )
    return OFFICIAL_OPIM_BIN


def _export_opim_weighted_graph(fwd_csr: Any, out_txt: Path) -> None:
    """Export CSR forward adjacency in official OPIM `-func=0 -mode=w` format."""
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


def _parse_opim_output(work_dir: Path, res_dir: Path, gname: str, k: int) -> Tuple[List[int], float, float, int]:
    res_file = res_dir / f"{gname}_opim-c_minBound_k{k}_load"
    seed_file = res_dir / "seed" / f"seed_{gname}_opim-c_minBound_k{k}_load"
    txt = res_file.read_text(encoding="utf-8")
    runtime = float(re.search(r"Time \(sec\):\s*([0-9eE.+\-]+)", txt).group(1))
    approx = float(re.search(r"Approx\.:\s*([0-9eE.+\-]+)", txt).group(1))
    rr_sets = int(float(re.search(r"#RR sets:\s*([0-9eE.+\-]+)", txt).group(1)))
    seeds = [int(x.strip()) for x in seed_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    return seeds, runtime, approx, rr_sets


def benchmark_official_opim() -> Dict[str, Any]:
    """Compare tangj90/OPIM (SIGMOD'18 official C++ OPIM-C, 1T) vs local C++ OPIM-C / IMM / V1."""
    print("\n=== [Add-1] Official tangj90/OPIM (SIGMOD'18 C++) vs Local C++ Solvers ===", flush=True)
    bin_path = _ensure_official_opim_binary()
    k = 20
    configs = [
        ("CA-GrQc", "wc_clipped", False),
        ("ego-Facebook", "wc_clipped", False),
        ("AskUbuntu", "wc_clipped", True),
        ("YouTube", "wc_clipped", True),
        ("YouTube", "wc_unclipped", True),
    ]
    results: Dict[str, Any] = {}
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

            # Run Official OPIM-C 3 times (>=1s apart when fast so time(nullptr) seeds differ)
            off_runs = []
            for r_idx in range(3):
                t_call0 = time.perf_counter()
                subprocess.run(
                    [
                        str(bin_path),
                        "-func=1",
                        f"-dir={gdir}",
                        f"-outpath={rdir}",
                        f"-gname={gname}",
                        "-alg=opim-c",
                        "-mode=2",
                        f"-seedsize={k}",
                        "-eps=0.15",
                        "-model=IC",
                        "-pdist=load",
                    ],
                    cwd=str(tmp),
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                s_off, tm_off, approx_off, rr_off = _parse_opim_output(tmp, rdir, gname, k)
                off_runs.append((s_off, tm_off, approx_off, rr_off))
                if r_idx < 2 and (time.perf_counter() - t_call0) < 1.02:
                    time.sleep(1.05 - (time.perf_counter() - t_call0))

            # Clean serialized binary graph files immediately to save /tmp space
            for ext in ("", ".vec.graph", ".vec.rvs.graph"):
                fp = gdir / f"{gname}{ext}"
                if fp.exists():
                    fp.unlink()

            # Matched local solvers on 3 seeds
            seeds_3 = [42, 43, 44]
            loc_op1, loc_op8, loc_im1, loc_v1_1, loc_v1_8 = [], [], [], [], []
            for sd in seeds_3:
                loc_op1.append(opim_c_csr_seeds(rev, k, eps=0.15, seed=sd, max_rr_per_bank=60000, num_threads=1))
                loc_op8.append(opim_c_csr_seeds(rev, k, eps=0.15, seed=sd, max_rr_per_bank=60000, num_threads=8))
                loc_im1.append(imm_csr_seeds(rev, k, eps=0.25, seed=sd, max_rr=80000, num_threads=1))
                loc_v1_1.append(adaptive_structural_rr_v1_seeds(fwd, rev_csr=rev, k=k, eps=0.25, seed=sd, max_rr=40000, num_threads=1))
                loc_v1_8.append(adaptive_structural_rr_v1_seeds(fwd, rev_csr=rev, k=k, eps=0.25, seed=sd, max_rr=40000, num_threads=8))

            all_sets = (
                [x[0] for x in off_runs]
                + [x[0] for x in loc_op1]
                + [x[0] for x in loc_op8]
                + [x[0] for x in loc_im1]
                + [x[0] for x in loc_v1_1]
                + [x[0] for x in loc_v1_8]
            )
            ev = paired_spread_csr_eval(fwd, all_sets, trials=1000, seed=8801, num_threads=8)

            def _agg(offset: int, runs: Sequence[Any], is_off: bool = False) -> Dict[str, Any]:
                sps = [float(ev[offset + i].mean()) for i in range(3)]
                tms = [float(runs[i][1]) for i in range(3)]
                rrs = [int(runs[i][3] if is_off else runs[i][2]["rr_sets"]) for i in range(3)]
                out = {
                    "spread_mean": round(float(np.mean(sps)), 2),
                    "spread_std": round(float(np.std(sps, ddof=1)), 2),
                    "time_median_sec": round(float(np.median(tms)), 4),
                    "mean_rr": round(float(np.mean(rrs)), 1),
                }
                if is_off:
                    out["mean_approx"] = round(float(np.mean([runs[i][2] for i in range(3)])), 4)
                return out

            summary = {
                "nodes": int(info["nodes"]),
                "edges": int(info["directed_edges"]),
                "Official-OPIM-C (tangj90, 1T)": _agg(0, off_runs, is_off=True),
                "Local-OPIM-C (1T)": _agg(3, loc_op1),
                "Local-OPIM-C (8T)": _agg(6, loc_op8),
                "Local-IMM (1T)": _agg(9, loc_im1),
                "Adaptive-V1 (1T)": _agg(12, loc_v1_1),
                "Adaptive-V1 (8T)": _agg(15, loc_v1_8),
            }
            results[key] = summary
            o = summary["Official-OPIM-C (tangj90, 1T)"]
            l1 = summary["Local-OPIM-C (1T)"]
            v8 = summary["Adaptive-V1 (8T)"]
            print(
                f"  [{key:24s}] Official-OPIM(1T)={o['spread_mean']:,.1f}({o['time_median_sec']:.3f}s) | "
                f"Local-OPIM(1T)={l1['spread_mean']:,.1f}({l1['time_median_sec']:.3f}s) | "
                f"V1(8T)={v8['spread_mean']:,.1f}({v8['time_median_sec']:.3f}s)",
                flush=True,
            )
    return results


def benchmark_higgs_real_cascades() -> Dict[str, Any]:
    """
    Real-World Observed Cascade Diffusion Benchmark (`SNAP Higgs Twitter`):
      - Loads `data/higgs-activity_time.txt.gz`, keeping directed RT events (`target retweeted src => src -> target`).
      - Splits chronologically at exact tie-safe 60% cut `t_cut`:
          * Prefix (`<= t_cut`): empirical multiplicity graph G_pref (observed before cut) + recent 20% window.
          * Future (`> t_cut`): BOTH (a) 100% Real Deterministic Chronological Causal Cascade Reachability
            (synchronous per exact timestamp `ts`) AND (b) Empirical Future Transition-Rate IC (`1,000` paired worlds).
    """
    print("\n=== [Add-2] Real-World Observed Cascades: SNAP Higgs Twitter (RT Stream) ===", flush=True)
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
            if actor == target:
                continue
            # target -> actor is information flow direction (confirmed on higgs-retweet_network)
            raw_events.append((ts, target, actor))

    raw_events.sort(key=lambda x: x[0])
    # Snap split cleanly so identical timestamps never straddle t_cut
    raw_idx = int(len(raw_events) * 0.60)
    cut_ts = raw_events[raw_idx][0]
    pref_events = [(u, v, ts) for ts, u, v in raw_events if ts <= cut_ts]
    fut_events = [(u, v, ts) for ts, u, v in raw_events if ts > cut_ts]

    # Map active users across full stream cleanly while tracking prefix-known eligibility!
    all_nodes = sorted({u for _, u, v in raw_events} | {v for _, u, v in raw_events})
    g2l_all = {g: i for i, g in enumerate(all_nodes)}
    n_all = len(all_nodes)

    pref_nodes = sorted({u for u, v, _ in pref_events} | {v for u, v, _ in pref_events})
    eligible_pref = [g2l_all[g] for g in pref_nodes]
    pref_set = set(eligible_pref)

    # Empirical prefix graph (embedded cleanly over full indexed node set or remapped active prefix graph!)
    # Remap prefix graph tightly onto compact 0..N_pref-1 for neural / C++ RR selectors, then map back to global!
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

    # Future empirical transition graph on [0..n_all-1]
    edge_cnt_fut: Counter[Tuple[int, int]] = Counter()
    for u, v, _ in fut_events:
        edge_cnt_fut[(g2l_all[u], g2l_all[v])] += 1
    G_fut_emp = nx.DiGraph()
    G_fut_emp.add_nodes_from(range(n_all))
    for (u_a, v_a), c in edge_cnt_fut.items():
        w = float(np.clip(1.0 - (1.0 - 0.15) ** float(c), 0.01, 0.50))
        G_fut_emp.add_edge(u_a, v_a, weight=w, count=c)
    fwd_fut, _ = build_fwd_rev_csr(G_fut_emp)

    # Pre-group future events chronologically by exact timestamp for deterministic synchronous real cascade eval
    grouped_fut: List[Tuple[int, List[Tuple[int, int]]]] = []
    cur_ts = None
    cur_batch: List[Tuple[int, int]] = []
    for u, v, ts in fut_events:
        pair = (g2l_all[u], g2l_all[v])
        if cur_ts is None or ts != cur_ts:
            if cur_batch:
                grouped_fut.append((cur_ts, cur_batch))
            cur_ts = ts
            cur_batch = [pair]
        else:
            cur_batch.append(pair)
    if cur_batch and cur_ts is not None:
        grouped_fut.append((cur_ts, cur_batch))

    def _eval_real_observed_cascade(seeds_global_idx: Sequence[int]) -> Tuple[int, int, int]:
        active = set(seeds_global_idx)
        hop1_direct = set()
        for _, batch in grouped_fut:
            newly = []
            for u_a, v_a in batch:
                if u_a in active and v_a not in active:
                    newly.append((u_a, v_a))
            for u_a, v_a in newly:
                active.add(v_a)
                if u_a in seeds_global_idx:
                    hop1_direct.add(v_a)
        total = len(active)
        downstream = total - len(seeds_global_idx)
        multihop = downstream - len(hop1_direct)
        return total, downstream, multihop

    _, glie_gt, _ = load_trained_models()
    glie_lite = build_glie_gt_lite().eval()
    glie_lite.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite.pt", map_location="cpu", weights_only=True))
    glie_rr = build_glie_gt_lite().eval()
    glie_rr.load_state_dict(torch.load(CKPT_DIR / "glie_gt_lite_rr.pt", map_location="cpu", weights_only=True))

    k = 20
    # 1. Degree
    s_deg, t_deg = degree_seeds(G_pref_emp, k)
    # 2. Recent-Deg (last 20% of prefix)
    t0 = time.perf_counter()
    s_rdeg = [u for u, _ in sorted(recent_out.items(), key=lambda x: (-x[1], x[0]))[:k]]
    if len(s_rdeg) < k:
        seen = set(s_rdeg)
        for u in s_deg:
            if u not in seen:
                s_rdeg.append(u)
                seen.add(u)
                if len(s_rdeg) == k:
                    break
    t_rdeg = time.perf_counter() - t0
    # 3. Degree Discount
    s_dd, t_dd = degree_discount_csr_seeds(fwd_pref, rev_pref, k)
    # 4. IMM (8T)
    s_imm, t_imm, _ = imm_csr_seeds(rev_pref, k, eps=0.25, seed=42, max_rr=80000, num_threads=8)
    # 5. OPIM-C (8T)
    s_opim, t_opim, _ = opim_c_csr_seeds(rev_pref, k, eps=0.15, seed=42, max_rr_per_bank=60000, num_threads=8)
    # 6. Adaptive V1 (8T)
    s_v1, t_v1, _ = adaptive_structural_rr_v1_seeds(fwd_pref, rev_csr=rev_pref, k=k, eps=0.25, seed=42, max_rr=40000, num_threads=8)
    # 7. Confidence-RR (8T)
    s_cf, t_cf, _ = confidence_adaptive_rr_seeds(fwd_pref, rev_csr=rev_pref, k=k, eps=0.15, seed=42, cap_per_bank=40000, num_threads=8)
    # 8. 4Hop-RR (8T)
    s_4h, t_4h, _ = structural_four_hop_rr_select(fwd_csr=fwd_pref, rev_csr=rev_pref, k=k, seed=42, num_threads=8, overlap_swap=True, use_cache=False)
    # 9. GLIE-GT-RR (8T)
    s_gtr, t_gtr, _ = glie_gt_rr_select(glie_rr, fwd_csr=fwd_pref, rev_csr=rev_pref, k=k, seed=42, num_threads=8, overlap_swap=True, use_cache=False)
    # 10. GLIE-GT-Lite (Adapt)
    s_lt, t_lt, _ = neural_adaptive_select(glie_lite, G_pref_emp, k, top_m_verify=8, adaptive_block=True, device="cpu")
    # 11. GLIE-GT (Adapt)
    s_gt, t_gt, _ = neural_adaptive_select(glie_gt, G_pref_emp, k, top_m_verify=8, adaptive_block=True, device="cpu")

    raw_methods = [
        ("Degree (Prefix)", s_deg, t_deg),
        ("Recent-Deg (Tail20%)", s_rdeg, t_rdeg),
        ("DegreeDiscount", s_dd, t_dd),
        ("IMM-8T", s_imm, t_imm),
        ("OPIM-C-8T", s_opim, t_opim),
        ("Adaptive-V1 (8T)", s_v1, t_v1),
        ("Confidence-RR (8T)", s_cf, t_cf),
        ("4Hop-RR (8T)", s_4h, t_4h),
        ("GLIE-GT-RR (8T)", s_gtr, t_gtr),
        ("GLIE-GT-Lite (Adapt)", s_lt, t_lt),
        ("GLIE-GT (Adapt)", s_gt, t_gt),
    ]
    mapped_sets = [[g2l_all[pref_nodes[u]] for u in s] for _, s, _ in raw_methods]
    ev_fut_ic = paired_spread_csr_eval(fwd_fut, mapped_sets, trials=1000, seed=9401, num_threads=8)

    out_methods: Dict[str, Any] = {}
    for idx, (nm, _, tm) in enumerate(raw_methods):
        tot_obs, down_obs, mh_obs = _eval_real_observed_cascade(mapped_sets[idx])
        ic_mean = float(ev_fut_ic[idx].mean())
        ic_se = float(ev_fut_ic[idx].std(ddof=1) / np.sqrt(1000))
        out_methods[nm] = {
            "observed_total_reach": int(tot_obs),
            "observed_downstream": int(down_obs),
            "observed_multihop": int(mh_obs),
            "future_empirical_ic": round(ic_mean, 2),
            "future_empirical_se": round(ic_se, 2),
            "time_sec": round(float(tm), 4),
        }
        print(
            f"  [{nm:20s}] ObservedCascade={tot_obs:,d} (+{down_obs:,d} downstream, {mh_obs:,d} >=2-hop) | "
            f"FutEmp-IC={ic_mean:,.2f}±{ic_se:.2f} | t={tm:.3f}s",
            flush=True,
        )

    return {
        "dataset": "snap-higgs-activity_time (RT)",
        "total_rt_events": len(raw_events),
        "prefix_events": len(pref_events),
        "future_events": len(fut_events),
        "cut_timestamp": int(cut_ts),
        "prefix_nodes": n_pref,
        "prefix_unique_edges": len(edge_cnt_pref),
        "future_total_nodes": n_all,
        "future_unique_edges": len(edge_cnt_fut),
        "budget": k,
        "methods": out_methods,
    }


def benchmark_touplegdd_deepwalk() -> Dict[str, Any]:
    """Compare ToupleGDD (`Tripling`) with official `num_epochs=0` init vs trained `DeepWalkNeg` (`num_epochs=10`)."""
    print("\n=== [Add-3] ToupleGDD (`Tripling`) Trained DeepWalkNeg vs num_epochs=0 ===", flush=True)
    if not (TOUPLEGDD_DIR / "tripling.ckpt").exists():
        return {"skipped": "ToupleGDD checkpoint missing"}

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
    tripling.load_state_dict(torch.load(TOUPLEGDD_DIR / "tripling.ckpt", map_location=device, weights_only=True))
    tripling.eval()

    out: Dict[str, Any] = {}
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

        # 1. Official runner.py num_epochs=0 Gaussian init
        torch.manual_seed(123)
        emb_g = torch.empty((n, 100), dtype=torch.float32)
        torch.nn.init.normal_(emb_g)
        s0, t0_sel = _select(emb_g)

        # 2. Actual trained DeepWalkNeg (num_epochs=10, walk_length=3, walks_per_node=20, num_workers=0)
        t_dw0 = time.perf_counter()
        torch.manual_seed(123)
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
        t_dw = time.perf_counter() - t_dw0
        s1, t1_sel = _select(emb_dw)

        ev = paired_spread_csr_eval(fwd, [s0, s1], trials=1000, seed=7701, num_threads=8)
        m0, se0 = float(ev[0].mean()), float(ev[0].std(ddof=1) / np.sqrt(1000))
        m1, se1 = float(ev[1].mean()), float(ev[1].std(ddof=1) / np.sqrt(1000))
        out[ds] = {
            "num_epochs_0": {"spread": round(m0, 2), "se": round(se0, 2), "sel_sec": round(t0_sel, 3)},
            "deepwalk_10ep": {"spread": round(m1, 2), "se": round(se1, 2), "dw_sec": round(t_dw, 2), "sel_sec": round(t1_sel, 3)},
            "delta_deepwalk_minus_ep0": round(m1 - m0, 2),
        }
        print(
            f"  [{ds:12s}] Tripling(ep=0)={m0:.2f}±{se0:.2f} ({t0_sel:.2f}s) | "
            f"Tripling(DeepWalk-10ep)={m1:.2f}±{se1:.2f} (dw={t_dw:.2f}s + sel={t1_sel:.2f}s, Δ={m1-m0:+.2f})",
            flush=True,
        )
    return out


def diagnose_cagrqc_const010_collapse() -> Dict[str, Any]:
    """Quantify why one-shot s=0 300-node pools collapse on CA-GrQc Const-0.10 while Sequential escapes."""
    G = assign_constant_cascade_probs(load_static_graph("CA-GrQc").copy(), p=0.10)
    fwd, rev = build_fwd_rev_csr(G)
    n = G.number_of_nodes()
    _, glie_gt, _ = load_trained_models()
    torch.manual_seed(99)
    gt_rand = GLIEGraphTransformer(6, 64, 3, 4, 0.1).eval()

    s_celf, _, _ = celf_csr_seeds(fwd, list(range(n)), 20, mc_sims=1000, seed=43)
    celf_set = set(s_celf)
    deg_scores = np.array([G.out_degree(u) for u in range(n)], dtype=float)
    indptr, indices, wts = fwd.indptr, fwd.indices, fwd.data
    row_sums = np.asarray(fwd.sum(axis=1)).ravel()
    two_hop_scores = np.array(
        [wts[indptr[u]:indptr[u+1]].sum() + float((wts[indptr[u]:indptr[u+1]] * row_sums[indices[indptr[u]:indptr[u+1]]]).sum()) for u in range(n)],
        dtype=float,
    )
    pools = {
        "Degree": np.argsort(-deg_scores, kind="mergesort")[:300].tolist(),
        "TwoHop": np.argsort(-two_hop_scores, kind="mergesort")[:300].tolist(),
        "FourHop": np.argsort(-four_hop_marginal_rank(fwd), kind="mergesort")[:300].tolist(),
        "RandInit-GT": np.argsort(-glie_gt_fast_empty_mask_rank(gt_rand, fwd), kind="mergesort")[:300].tolist(),
        "Trained-GLIE-GT": np.argsort(-glie_gt_fast_empty_mask_rank(glie_gt, fwd), kind="mergesort")[:300].tolist(),
    }
    configs = [
        ("Degree", None, dict(use_neural=False, neural_k=0, deg_k=300, two_hop_k=0, four_hop_k=0, pr_k=0)),
        ("TwoHop", None, dict(use_neural=False, neural_k=0, deg_k=0, two_hop_k=300, four_hop_k=0, pr_k=0)),
        ("FourHop", None, dict(use_neural=False, neural_k=0, deg_k=0, two_hop_k=0, four_hop_k=300, pr_k=0)),
        ("RandInit-GT", gt_rand, dict(use_neural=True, neural_k=300, deg_k=0, two_hop_k=0, four_hop_k=0, pr_k=0)),
        ("Trained-GLIE-GT", glie_gt, dict(use_neural=True, neural_k=300, deg_k=0, two_hop_k=0, four_hop_k=0, pr_k=0)),
    ]
    rows: Dict[str, Any] = {}
    sets = [s_celf]
    sel_names = ["CELF-Unrest"]
    for nm, mdl, kw in configs:
        s_rr, _, _ = glie_gt_rr_select(mdl, fwd_csr=fwd, rev_csr=rev, k=20, num_threads=4, seed=42, fixed_rr=24000, max_rr=24000, overlap_swap=True, use_cache=False, **kw)
        sets.append(s_rr)
        sel_names.append(nm)
    ev = paired_spread_csr_eval(fwd, sets, trials=2000, seed=777, num_threads=8)
    for i, nm in enumerate(sel_names):
        s = sets[i]
        pool = pools.get(nm, [])
        reach1 = len(set().union(*[set(G.successors(u)) | {u} for u in s]))
        entry = {
            "spread_2000w": round(float(ev[i].mean()), 2),
            "seed_subgraph_edges": int(G.subgraph(s).number_of_edges()),
            "one_hop_union": int(reach1),
        }
        if pool:
            entry["celf_recall_in_300_pool"] = int(len(set(pool) & celf_set))
            entry["celf_recall_in_20_seeds"] = int(len(set(s) & celf_set))
            entry["pool_subgraph_edges"] = int(G.subgraph(pool).number_of_edges())
        rows[nm] = entry
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "official_opim": benchmark_official_opim(),
        "higgs_real_cascades": benchmark_higgs_real_cascades(),
        "touplegdd_deepwalk": benchmark_touplegdd_deepwalk(),
        "cagrqc_const010_diagnostic": diagnose_cagrqc_const010_collapse(),
    }
    out_path = RESULTS_DIR / "external_and_real_cascade.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
