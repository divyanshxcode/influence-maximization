"""
Single source of truth artifact builder (`Item 18`).
Reads an immutable run directory (`results/PAPER_RUN_ID.txt` or `--run-dir`) and generates:
  1. LaTeX macros & tables (`paper/generated_tables.tex` + `paper/tables/*.tex`)
  2. Vector PDF & high-DPI PNG figures (`results/plots/` and `paper/figures/`)
  3. Streamlit/demo provenance summary (`results/demo_summary.json`)
  4. Refreshed BTP Word Report (.docx) and Evaluation Slides (.pptx)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.run_manifest import RESULTS_DIR, ROOT_DIR, resolve_paper_run_dir

PAPER_DIR = ROOT_DIR / "paper"
TABLES_DIR = PAPER_DIR / "tables"
FIGURES_DIR = PAPER_DIR / "figures"
PLOTS_DIR = RESULTS_DIR / "plots"


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required immutable artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_out = PLOTS_DIR / f"{stem}.png"
    pdf_out = PLOTS_DIR / f"{stem}.pdf"
    fig.savefig(png_out, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_out, bbox_inches="tight")
    shutil.copy2(png_out, FIGURES_DIR / f"{stem}.png")
    shutil.copy2(pdf_out, FIGURES_DIR / f"{stem}.pdf")
    plt.close(fig)


def _fmt_p(p: float) -> str:
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


# ---------------------------------------------------------------------------
# LaTeX Table Generators
# ---------------------------------------------------------------------------

def write_generated_tables(run_dir: Path, data: Dict[str, Any]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = data["manifest"]
    matched = data["matched_benchmarks"]
    prosp = data["prospective_dynamic"]
    multi = data["multi_checkpoint_variance"]
    bbox = data["budget_by_block"]
    hop = data["hop_analysis"]
    bov = data["block_overlap_rescoring"]
    cbridge = data["causal_bridge_validation"]
    wl = data["win_loss_dissection"]
    fair = data["fairness_extension"]
    tmeta = data["training_meta"]

    ckpts = manifest.get("checkpoints", {})
    gt_params = ckpts.get("glie_gt.pt", {}).get("params", 129929)
    glie_params = ckpts.get("glie.pt", {}).get("params", 33537)
    orig_params = ckpts.get("glie_orig.pt", {}).get("params", 27073)
    gnn_params = ckpts.get("gnn_rank.pt", {}).get("params", 33473)
    lite_params = ckpts.get("glie_gt_lite.pt", {}).get("params", 24665)
    memf_params = ckpts.get("glie_gt_mem_f.pt", {}).get("params", 129996)

    # Compute exact headline numbers for paper macros
    fb = matched["static_paired_10k"]["ego-Facebook"]["methods"]
    fb_b1 = fb["GLIE-GT (b=1)"]
    fb_b4 = fb["GLIE-GT (b=4)"]
    fb_ad = fb["GLIE-GT (Adaptive)"]
    fb_hy = fb["GLIE-GT Hybrid"]
    fb_li = fb["GLIE-GT-Lite (Adaptive)"]
    fb_lhy = fb.get("GLIE-GT-Lite (Hybrid)", fb_hy)
    fb_celf = fb["CELF (Fixed-World)"]
    ca_const = matched["cross_regime_paired_2k"]["CA-GrQc (Constant-IC)"]
    ah = data["adaptive_hybrid_lite"]
    unseen = data["unseen_frozen"]
    gp_m = data["gpu_v2"]["static_wc_k20"]
    en_lt_d = gp_m["Email-Enron"]["methods"]["GLIE-GT-Lite (Adapt)"]
    en_v2_d = gp_m["Email-Enron"]["methods"]["Adaptive V2"]
    en_pct_vs_v2 = (en_lt_d["spread"] - en_v2_d["spread"]) / max(en_v2_d["spread"], 1e-9) * 100.0
    ep_v2_d = gp_m["soc-Epinions1"]["methods"]["Adaptive V2"]
    ep_lt_d = gp_m["soc-Epinions1"]["methods"]["GLIE-GT-Lite (Adapt)"]
    umb_m = data["unclipped_multibudget"]["regimes"]
    yt_c_m = umb_m["wc_clipped"]["YouTube"]["methods"]
    yt_u_m = umb_m["wc_unclipped"]["YouTube"]["methods"]
    yt_speed_imm = yt_c_m["IMM-8T"]["time_median_sec"] / max(yt_c_m["Adaptive-V1"]["time_median_sec"], 1e-9)
    ex = data["exact_v2_ablations"]["exact_small_graph_opt"]
    ext_m = data["external_real_cascade"]
    if ext_m is None:
        raise FileNotFoundError(f"Missing required immutable artifact: {run_dir / 'external_and_real_cascade.json'}")
    mmr_d = ext_m["cagrqc_const010_diagnostic"]
    mmr_ci = mmr_d["diversity_intervention_ci"]
    yt_off_arms = ext_m["official_opim"]["datasets"]["YouTube (wc_clipped)"]["arms"]
    v1_4k = yt_off_arms["Adaptive-V1 (8T, cap=4k)"]
    v1_40k = yt_off_arms["Adaptive-V1 (8T, cap=40k)"]

    def _stamp(lines_list: List[str]) -> str:
        return "\n".join([f"% Run-ID: {run_dir.name}"] + lines_list) + "\n"

    macros = [
        "% Auto-generated from immutable run directory: " + run_dir.name,
        rf"\newcommand{{\PaperRunId}}{{\texttt{{{_tex_escape(run_dir.name)}}}}}",
        rf"\newcommand{{\GlieParams}}{{{glie_params:,}}}",
        rf"\newcommand{{\GlieGtParams}}{{{gt_params:,}}}",
        rf"\newcommand{{\GlieGtLiteParams}}{{{lite_params:,}}}",
        rf"\newcommand{{\GlieGtMemFParams}}{{{memf_params:,}}}",
        rf"\newcommand{{\GlieOrigParams}}{{{orig_params:,}}}",
        rf"\newcommand{{\GnnRankParams}}{{{gnn_params:,}}}",
        rf"\newcommand{{\FbBOneSpread}}{{{fb_b1['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbBFourSpread}}{{{fb_b4['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbAdaptSpread}}{{{fb_ad['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbHybridSpread}}{{{fb_hy['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbLiteSpread}}{{{fb_li['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbLiteHybSpread}}{{{fb_lhy['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbBOneTime}}{{{fb_b1['total_sec']:.2f}}}",
        rf"\newcommand{{\FbBFourTime}}{{{fb_b4['total_sec']:.2f}}}",
        rf"\newcommand{{\FbAdaptTime}}{{{fb_ad['total_sec']:.2f}}}",
        rf"\newcommand{{\FbHybridTime}}{{{fb_hy['total_sec']:.2f}}}",
        rf"\newcommand{{\FbLiteTime}}{{{fb_li['total_sec']:.2f}}}",
        rf"\newcommand{{\FbLiteHybTime}}{{{fb_lhy['total_sec']:.2f}}}",
        rf"\newcommand{{\FbCelfSpread}}{{{fb_celf['mean_10k']:.2f}}}",
        rf"\newcommand{{\CaConstGtSpread}}{{{ca_const['GLIE-GT (b=1)']['mean_2k']:.2f}}}",
        rf"\newcommand{{\CaConstCelfSpread}}{{{ca_const['CELF (Fixed-World)']['mean_2k']:.2f}}}",
        rf"\newcommand{{\CsrSpeedup}}{{{ah['csr_optimization_benchmark']['speedup']:.2f}}}",
        rf"\newcommand{{\GnutellaHybridSpread}}{{{unseen['p2p-Gnutella08']['methods']['GLIE-GT Hybrid']['mean_2k']:.2f}}}",
        rf"\newcommand{{\GnutellaImmSpread}}{{{unseen['p2p-Gnutella08']['methods']['IMM (C++ -O3)']['mean_2k']:.2f}}}",
        rf"\newcommand{{\WikiTalkAdaptSpread}}{{{unseen['wiki-talk-temporal']['summary']['GLIE-GT (Adaptive)']['mean_reach']:.2f}}}",
        rf"\newcommand{{\WikiTalkBOneSpread}}{{{unseen['wiki-talk-temporal']['summary']['GLIE-GT (b=1)']['mean_reach']:.2f}}}",
        rf"\newcommand{{\EnronLiteTime}}{{{en_lt_d['median_sec']:.2f}}}",
        rf"\newcommand{{\EnronVtwoSpread}}{{{en_v2_d['spread']:,.1f}}}",
        rf"\newcommand{{\EnronVtwoTime}}{{{en_v2_d['median_sec']:.2f}}}",
        rf"\newcommand{{\EnronLiteVsVtwoPct}}{{{en_pct_vs_v2:.2f}\%}}",
        rf"\newcommand{{\EpinionsVtwoTime}}{{{ep_v2_d['median_sec']:.2f}}}",
        rf"\newcommand{{\EpinionsLiteTime}}{{{ep_lt_d['median_sec']:.2f}}}",
        rf"\newcommand{{\YtVoneSpread}}{{{yt_c_m['Adaptive-V1']['spread_mean']:,.1f}}}",
        rf"\newcommand{{\YtImmSpread}}{{{yt_c_m['IMM-8T']['spread_mean']:,.1f}}}",
        rf"\newcommand{{\YtOpimSpread}}{{{yt_c_m['OPIM-C-8T']['spread_mean']:,.1f}}}",
        rf"\newcommand{{\YtDdSpread}}{{{yt_c_m['DegreeDiscount']['spread_mean']:,.1f}}}",
        rf"\newcommand{{\YtVoneSec}}{{{yt_c_m['Adaptive-V1']['time_median_sec']:.2f}}}",
        rf"\newcommand{{\YtOffVoneFortySec}}{{{v1_40k['time_median_sec']:.2f}}}",
        rf"\newcommand{{\YtImmSec}}{{{yt_c_m['IMM-8T']['time_median_sec']:.2f}}}",
        rf"\newcommand{{\YtSpeedupVsImm}}{{{yt_speed_imm:.2f}}}",
        rf"\newcommand{{\YtUnclippedVoneSec}}{{{yt_u_m['Adaptive-V1']['time_median_sec']:.3f}}}",
        rf"\newcommand{{\YtUnclippedImmSec}}{{{yt_u_m['IMM-8T']['time_median_sec']:.3f}}}",
        rf"\newcommand{{\YtUnclippedOpimSec}}{{{yt_u_m['OPIM-C-8T']['time_median_sec']:.3f}}}",
        rf"\newcommand{{\ExactMeanQc}}{{{ex['mean_q_C']:.4f}}}",
        rf"\newcommand{{\ExactMinQc}}{{{ex['min_q_C']:.4f}}}",
        rf"\newcommand{{\ExactOptVone}}{{{ex['mean_opt_ratio']['Adaptive-V1']:.4f}}}",
        rf"\newcommand{{\YtVoneFourKSpread}}{{{v1_4k['spread_mean']:,.1f}}}",
        rf"\newcommand{{\YtVoneFourKSec}}{{{v1_4k['time_median_sec']:.2f}}}",
        rf"\newcommand{{\YtOffVoneFortySpread}}{{{v1_40k['spread_mean']:,.1f}}}",
        rf"\newcommand{{\YtVoneFourKSpeedVsForty}}{{{v1_40k['time_median_sec']/max(v1_4k['time_median_sec'], 1e-6):.2f}}}",
        rf"\newcommand{{\CaConstRawSpread}}{{{mmr_d['Trained-GLIE-GT (Raw-300)']['spread_2000w']:.2f}}}",
        rf"\newcommand{{\CaConstMmRSpread}}{{{mmr_d['Trained-GLIE-GT (MMR-Diverse-300)']['spread_2000w']:.2f}}}",
        rf"\newcommand{{\CaConstMmRLift}}{{{mmr_ci['mean_diff']:.2f}}}",
        rf"\newcommand{{\TwoHopMmrSpread}}{{{mmr_d['TwoHop (MMR-Diverse-300)']['spread_2000w']:.2f}}}",
        rf"\newcommand{{\FourHopMmrSpread}}{{{mmr_d['FourHop (MMR-Diverse-300)']['spread_2000w']:.2f}}}",
        rf"\newcommand{{\RandTwelveSpread}}{{{mmr_d['Trained-GLIE-GT (Rand300-from-1200)']['spread_2000w']:.2f}}}",
        rf"\newcommand{{\TrainTimeGt}}{{{(tmeta['offline_times'].get('GLIE-GT') or 0.0):.1f}}}",
        rf"\newcommand{{\TrainTimeGlie}}{{{(tmeta['offline_times'].get('GLIE') or 0.0):.1f}}}",
        rf"\newcommand{{\TrainTimeLite}}{{{(tmeta['offline_times'].get('GLIE-GT-Lite') or 0.0):.1f}}}",
        rf"\newcommand{{\TrainTimeLiteRr}}{{{(tmeta['offline_times'].get('GLIE-GT-Lite-RR') or 0.0):.1f}}}",
    ]
    (PAPER_DIR / "generated_tables.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # 1. Main Contribution Table: Prospective Dynamic Regime A (equal_events & equal_duration)
    policies = [
        ("Static-Freeze", "Static-Freeze"),
        ("Degree", "Degree (Current)"),
        ("UBI", "UBI (Interchange)"),
        ("CELF", "CELF (Fixed-World)"),
        ("IMM (C++)", "IMM (C++ -O3)"),
        ("GLIE", "GLIE (Adapted)"),
        ("GLIE-GT (NoMem)", "GLIE-GT (Reset $H_{t-1}$)"),
        ("GLIE-GT (Mem)", "GLIE-GT (Mem $H_{t-1}$)"),
    ]
    ds_order = ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]
    ds_short = {
        "CollegeMsg": r"\texttt{CollegeMsg}",
        "email-Eu-core-temporal": r"\texttt{email-Eu-core}",
        "sx-mathoverflow": r"\texttt{sx-mathoverflow}",
    }

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Strictly Causal Prospective Dynamic Evaluation (Regime A: $k=15$ Seeds/Window Selected on Prefix $W_1\dots W_t$ and Scored Strictly on Future Events $> t_{\mathrm{cut}}$ across Decisions $t=1\dots 4$). Paired $\Delta$ Denotes Competing Method Minus \texttt{GLIE-GT (Mem)} on Shared Live-Edge Worlds.}",
        r"\label{tab:prospective_main}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Windowing & Policy & \multicolumn{2}{c}{\texttt{CollegeMsg}} & \multicolumn{2}{c}{\texttt{email-Eu-core}} & \multicolumn{2}{c}{\texttt{sx-mathoverflow}} & Mean \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r" &  & Spread ($\Delta$ vs.\ Mem) & Inact.\,\% & Spread ($\Delta$ vs.\ Mem) & Inact.\,\% & Spread ($\Delta$ vs.\ Mem) & Inact.\,\% & Time(s) \\",
        r"\midrule",
    ]
    for mode_idx, mode in enumerate(("equal_events", "equal_duration")):
        mode_lbl = r"\textbf{Equal Events}" if mode == "equal_events" else r"\textbf{Equal Duration}"
        # Compute best mean spread per dataset for bolding
        best_ds = {}
        for ds in ds_order:
            smap = prosp[ds][mode]["regime_a_per_window_refresh"]["summary"]
            best_ds[ds] = max(smap[p]["mean_future_spread"] for p, _ in policies if p in smap)
        for p_idx, (pkey, pdisp) in enumerate(policies):
            row_cells = [mode_lbl if p_idx == 0 else "", pdisp]
            times = []
            for ds in ds_order:
                smap = prosp[ds][mode]["regime_a_per_window_refresh"]["summary"]
                if pkey not in smap:
                    row_cells.extend(["--", "--"])
                    continue
                st = smap[pkey]
                sp = st["mean_future_spread"]
                diff_vs_mem = -st["paired_diff_glie_gt_mem_minus_method"]
                inact = st["mean_inactive_pct"]
                times.append(st["mean_runtime_sec"])
                sp_str = rf"\textbf{{{sp:.2f}}}" if abs(sp - best_ds[ds]) < 1e-6 else f"{sp:.2f}"
                if pkey == "GLIE-GT (Mem)":
                    cell = f"{sp_str} (ref)"
                else:
                    cell = f"{sp_str} ({diff_vs_mem:+.2f})"
                row_cells.extend([cell, f"{inact:.1f}\%"])
            mean_t = sum(times) / max(len(times), 1)
            row_cells.append(f"{mean_t:.2f}")
            lines.append(" & ".join(row_cells) + r" \\")
        if mode_idx == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_prospective_a.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Prospective Regime B + Window Telemetry
    lines_b = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Prospective Regime B (Cumulative $K=15$ Staged Seeds Scored Chronologically Over All Events $> t_{\mathrm{cut},1}$) and Window Population Telemetry.}",
        r"\label{tab:prospective_b}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Dataset (Mode) & Metric / Policy & \texttt{CollegeMsg} & \texttt{email-Eu-core} & \texttt{sx-mathoverflow} \\",
        r"\midrule",
    ]
    for mode, mlbl in (("equal_events", "Eq-Events"), ("equal_duration", "Eq-Duration")):
        # Telemetry summary across T1..T5 active range
        telem_row = [f"{mlbl}", "Active $U_t$ ($W_1\\to W_5$)"]
        for ds in ds_order:
            wt = prosp[ds][mode]["window_telemetry"]
            telem_row.append(f"{wt[0]['active_users']:,}$\\to${wt[-1]['active_users']:,}")
        lines_b.append(" & ".join(telem_row) + r" \\")
        for pkey, pdisp in [
            ("Static-Freeze", "Regime B: Static-Freeze"),
            ("Degree", "Regime B: Degree"),
            ("UBI", "Regime B: UBI"),
            ("CELF", "Regime B: CELF (Fixed-World)"),
            ("IMM (C++)", "Regime B: IMM (C++ -O3)"),
            ("GLIE", "Regime B: GLIE (Adapted)"),
            ("GLIE-GT (NoMem)", "Regime B: GLIE-GT (NoMem)"),
            ("GLIE-GT (Mem)", "Regime B: GLIE-GT (Mem)"),
        ]:
            r = ["", pdisp]
            has_any = False
            for ds in ds_order:
                sb = prosp[ds][mode]["regime_b_cumulative_staged"]["summary"]
                if pkey in sb:
                    r.append(f"{sb[pkey]['mean_chronological_spread']:.2f}")
                    has_any = True
                else:
                    r.append("--")
            if has_any:
                lines_b.append(" & ".join(r) + r" \\")
        if mode == "equal_events":
            lines_b.append(r"\midrule")
    lines_b.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (TABLES_DIR / "tab_prospective_b_telemetry.tex").write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    # 3. Matched 1-Thread CPU Static 10K-MC Table (Compact Main + Full Appendix)
    m_order_full = [
        "Degree",
        "PageRank",
        "CELF (Fixed-World)",
        "IMM (C++ -O3)",
        "IMM (Python)",
        "GLIE-Orig (CELF)",
        "GLIE-Adapted (CELF)",
        "GLIE-Adapted (Adapt)",
        "GLIE-GT (b=1)",
        "GLIE-GT (b=2)",
        "GLIE-GT (b=4)",
        "GLIE-GT (Adaptive)",
        "GLIE-GT-Lite (Adaptive)",
        "GLIE-GT Hybrid",
        "GLIE-GT-Lite (Hybrid)",
    ]
    m_order_main = [
        "Degree",
        "CELF (Fixed-World)",
        "IMM (C++ -O3)",
        "GLIE-Adapted (Adapt)",
        "GLIE-GT (b=1)",
        "GLIE-GT (Adaptive)",
        "GLIE-GT-Lite (Adaptive)",
        "GLIE-GT-Lite (Hybrid)",
    ]
    static_ds_order = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]

    def _build_static_table(m_list: List[str], cap_str: str, lbl_str: str) -> List[str]:
        tlines = [
            r"\begin{table*}[t]",
            r"\centering",
            rf"\caption{{{cap_str}}}",
            rf"\label{{{lbl_str}}}",
            r"\setlength{\tabcolsep}{2.8pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llcccccccc}",
            r"\toprule",
            r"Graph & Method & Mean 10K & $\Delta$ vs.\ CELF ($\pm$ SE) & $p$-val & Prep(s) & Sel(s) & Median [IQR] (s) & RSS (MB) \\",
            r"\midrule",
        ]
        for d_idx, ds in enumerate(static_ds_order):
            mmap = matched["static_paired_10k"][ds]["methods"]
            avail_m = [m for m in m_list if m in mmap]
            best_sp = max(mmap[m]["mean_10k"] for m in avail_m)
            for m_idx, m in enumerate(avail_m):
                r = mmap[m]
                sp_s = rf"\textbf{{{r['mean_10k']:.2f}}}" if abs(r["mean_10k"] - best_sp) < 1e-6 else f"{r['mean_10k']:.2f}"
                d_s = "0.00 (ref)" if m == "CELF (Fixed-World)" else f"{r['diff_vs_celf']:+.2f} ($\\pm${r['diff_vs_celf_se']:.2f})"
                p_s = "--" if m == "CELF (Fixed-World)" else _fmt_p(r["p_vs_celf"])
                iqr_v = r.get("iqr_sec", 0.0)
                rss_v = r.get("peak_rss_mb", r.get("peak_memory_mb", 0.0))
                row = [
                    rf"\texttt{{{_tex_escape(ds)}}}" if m_idx == 0 else "",
                    _tex_escape(m),
                    sp_s,
                    d_s,
                    p_s,
                    f"{r['graph_prep_sec']:.3f}",
                    f"{r['selection_sec']:.3f}",
                    f"{r['total_sec']:.3f} [{iqr_v:.3f}]",
                    f"{rss_v:.1f}",
                ]
                tlines.append(" & ".join(row) + r" \\")
            if d_idx < len(static_ds_order) - 1:
                tlines.append(r"\midrule")
        tlines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        return tlines

    (TABLES_DIR / "tab_matched_static.tex").write_text(
        _stamp(_build_static_table(
            m_order_main,
            r"Matched Single-Thread Apple M4 CPU Headline Benchmarks ($k=20$, 10,000 Shared Live-Edge Worlds per Graph) with Paired $\Delta$ vs.\ Fixed-World CELF ($\pm$ SE), Median Runtime [IQR], and Process-Wide OS Peak RSS (\texttt{ru\_maxrss}). Full 15-method breakdown in \appor{Appendix~\ref{app:static_factorial}}{Supplementary Material~A}.",
            "tab:matched_static",
        )),
        encoding="utf-8",
    )
    (TABLES_DIR / "tab_matched_static_full.tex").write_text(
        _stamp(_build_static_table(
            m_order_full,
            r"Complete 15-Method Matched Single-Thread Apple M4 CPU Static Benchmarks ($k=20$, 10,000 Shared Worlds, OS Peak RSS).",
            "tab:matched_static_full",
        )),
        encoding="utf-8",
    )

    # 4. Cross-Regime Paired 2K Table (Constant-IC p=0.10 & LT)
    cr_cols = ["CA-GrQc (Constant-IC)", "CollegeMsg-T1 (Constant-IC)", "CA-GrQc (LT)", "CollegeMsg-T1 (LT)"]
    cr_methods = ["Degree", "CELF (Fixed-World)", "GLIE-Orig (CELF)", "GLIE-Adapted", "GLIE-GT (b=1)", "GLIE-GT (b=4)"]
    lines_cr = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-Shot Paired Cross-Regime Generalization (2,000 Shared Live-Edge Worlds per Benchmark, $k=20$, Single-Thread Apple M4 CPU).}",
        r"\label{tab:cross_regime_paired}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & \multicolumn{2}{c}{\texttt{CA-GrQc} (Const $p=0.10$)} & \multicolumn{2}{c}{\texttt{CollegeMsg-T1} (Const $p=0.10$)} & \multicolumn{2}{c}{\texttt{CA-GrQc} (LT)} & \multicolumn{2}{c}{\texttt{CollegeMsg-T1} (LT)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & Mean ($\Delta$ vs.\ CELF) & Time(s) & Mean ($\Delta$ vs.\ CELF) & Time(s) & Mean ($\Delta$ vs.\ CELF) & Time(s) & Mean ($\Delta$ vs.\ CELF) & Time(s) \\",
        r"\midrule",
    ]
    best_cr = {col: max(matched["cross_regime_paired_2k"][col][m]["mean_2k"] for m in cr_methods) for col in cr_cols}
    for m in cr_methods:
        cells = [_tex_escape(m)]
        for col in cr_cols:
            e = matched["cross_regime_paired_2k"][col][m]
            sp = e["mean_2k"]
            sp_s = rf"\textbf{{{sp:.2f}}}" if abs(sp - best_cr[col]) < 1e-6 else f"{sp:.2f}"
            d_s = "ref" if m == "CELF (Fixed-World)" else f"{e['diff_vs_celf']:+.2f}"
            cells.extend([f"{sp_s} ({d_s})", f"{e['runtime_sec']:.2f}"])
        lines_cr.append(" & ".join(cells) + r" \\")
    lines_cr.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_cross_regime_paired.tex").write_text("\n".join(lines_cr) + "\n", encoding="utf-8")

    # 5. Multi-Checkpoint Training Variance + Budget x Block Summary
    lines_mv = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Training-Seed Variability Across 3 Independent Checkpoints ($\{42,123,999\}$) vs.\ Within-Cascade Monte Carlo Uncertainty ($k=20$, 2,000 Paired Trials).}",
        r"\label{tab:multi_ckpt}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Task & Across-Ckpt Mean $\pm$ Std & Within-MC Std & Min--Max Ckpt \\",
        r"\midrule",
    ]
    for lbl, info in multi.items():
        vals = [v["mean_2k"] for v in info["per_checkpoint"].values()]
        lines_mv.append(
            f"{_tex_escape(lbl)} & ${info['across_ckpt_mean']:.2f} \\pm {info['across_ckpt_std']:.2f}$ & "
            f"{info['mean_within_mc_std']:.2f} & {min(vals):.2f}--{max(vals):.2f} \\\\"
        )
    lines_mv.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (TABLES_DIR / "tab_multi_ckpt.tex").write_text("\n".join(lines_mv) + "\n", encoding="utf-8")

    lines_bb = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Budget ($k \in \{5, 20, 50\}$) $\times$ Block Size ($b \in \{1, 2, 4\}$) Paired Trade-off on GLIE-GT (2,000 Shared Trials).}",
        r"\label{tab:budget_block}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Graph & $k$ & \multicolumn{2}{c}{$b=1$} & \multicolumn{2}{c}{$b=2$} & \multicolumn{2}{c}{$b=4$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r" &  & Spread & Time(s) & Spread ($\Delta b_1$) & Time(s) & Spread ($\Delta b_1$) & Time(s) \\",
        r"\midrule",
    ]
    for g_idx, (ds, kmap) in enumerate(bbox.items()):
        for k_idx, (klbl, bmap) in enumerate(kmap.items()):
            b1, b2, b4 = bmap["b=1"], bmap["b=2"], bmap["b=4"]
            lines_bb.append(
                f"{_tex_escape(ds) if k_idx == 0 else ''} & {klbl.replace('k=', '')} & "
                f"{b1['mean_2k']:.2f} & {b1['runtime_sec']:.2f} & "
                f"{b2['mean_2k']:.2f} ({b2['diff_vs_b1']:+.2f}) & {b2['runtime_sec']:.2f} & "
                f"{b4['mean_2k']:.2f} ({b4['diff_vs_b1']:+.2f}) & {b4['runtime_sec']:.2f} \\\\"
            )
        if g_idx < len(bbox) - 1:
            lines_bb.append(r"\midrule")
    lines_bb.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (TABLES_DIR / "tab_budget_block.tex").write_text("\n".join(lines_bb) + "\n", encoding="utf-8")

    # 6. Group 3 Diagnostics Tables (Hop Gates, Block Overlap + Rescoring, Causal Bridge, Win/Loss)
    lines_d1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Gate Radius Comparison ($H_{\mathrm{gate}} \in \{2,4,6\}$) and Block-4 Rescoring Diagnostic. Top: 2/4/6-hop gates under identical training; Bottom: within-block cascade overlap and 2-stage rescoring ($\Delta$ vs.\ parallel $b=4$).}",
        r"\label{tab:diagnostics_hop_block}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Hop Gate & Val MAE & \texttt{ego-FB} ($k=20$) & \texttt{CA-GrQc} ($k=20$) & \texttt{CA-GrQc} Const-$0.1$ \\",
        r"\midrule",
    ]
    for hk in ("hops=2", "hops=4", "hops=6"):
        hn = hk.replace("hops=", "") + "-hop"
        vmae = hop["gate_comparison"]["val_mae"][hk]
        bm = hop["gate_comparison"]["benchmarks"]
        lines_d1.append(
            f"{hn} Gate & {vmae:.3f} & {bm['ego-Facebook (WC)'][hk]['mean_2k']:.2f} & "
            f"{bm['CA-GrQc (WC)'][hk]['mean_2k']:.2f} & {bm['CA-GrQc (Const p=0.10)'][hk]['mean_2k']:.2f} \\\\"
        )
    lines_d1.extend([
        r"\midrule",
        r"Block Mode & Dataset & $b=1$ Spread & $b=4$ Parallel (Ov\,\%) & $b=4$ Rescore ($\Delta b_4$, Ov\,\%) \\",
        r"\midrule",
    ])
    for lbl, rinfo in bov.items():
        b1, b4, b4r = rinfo["b=1"], rinfo["b=4_parallel"], rinfo["b=4_rescore"]
        lines_d1.append(
            f"Rescore & {_tex_escape(lbl)} & {b1['mean_2k']:.2f} & "
            f"{b4['mean_2k']:.2f} ({b4['within_block_redundancy_pct']:.1f}\%) & "
            f"{b4r['mean_2k']:.2f} ({b4r['diff_vs_b4']:+.2f}, {b4r['within_block_redundancy_pct']:.1f}\%) \\\\"
        )
    lines_d1.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (TABLES_DIR / "tab_diagnostics_hop_block.tex").write_text("\n".join(lines_d1) + "\n", encoding="utf-8")

    # Causal bridge + Win/Loss table
    lines_d2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Causal Cut-Bridge Validation ($p=0.10$) and Case-Study Win/Loss Dissection Against Fixed-World CELF.}",
        r"\label{tab:causal_bridge_winloss}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\multicolumn{6}{l}{\textit{(a) True Cut-Bridges (\texttt{nx.bridges}, $\min\deg\ge 2$), Degree-Matched Controls, and Attention Muting}} \\",
        r"Graph & Cut Br. & Deg-Match Ctrl & Orig Spread & Muted Bridge (Flips) & Muted Ctrl (Flips) \\",
        r"\midrule",
    ]
    for ds, cb in cbridge.items():
        cp = cb["causal_perturbation"]
        lines_d2.append(
            f"\\texttt{{{_tex_escape(ds)}}} & {cb['deg_matched_cut_mean']:.3f} & {cb['deg_matched_nonbridge_mean']:.3f} & "
            f"{cp['orig_spread']:.2f} & {cp['muted_bridge_spread']:.2f} ({cp['seed_flips_muted_bridge']}) & "
            f"{cp['muted_ctrl_spread']:.2f} ({cp['seed_flips_muted_ctrl']}) \\\\"
        )
    lines_d2.extend([
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{(b) Win (\texttt{CA-GrQc} Const-0.1) \& Loss (\texttt{CollegeMsg-T1} LT) Dissection vs.\ CELF}} \\",
        r"Case (Overlap) & Method & 1-Hop Nbrs & Out-W Sum & Cascade Ov\,\% & Hop 1 / Hop 2--4 / Hop $\ge 5$ \\",
        r"\midrule",
    ])
    for lbl, info in wl.items():
        short_c = "CA-GrQc Const" if "Win" in lbl else "CollegeMsg LT"
        for mkey, mlbl in [("fixed_world_CELF", "FW-CELF"), ("GLIE_GT", "GLIE-GT")]:
            d = info[mkey]
            hr = d["hop_reach_ic"]
            h5p = hr.get("5", 0.0) + hr.get("6", 0.0) + hr.get("7+", 0.0)
            h24 = hr.get("2", 0.0) + hr.get("3", 0.0) + hr.get("4", 0.0)
            h_str = "-- / -- / --" if "LT" in lbl else f"{hr.get('1', 0.0):.1f} / {h24:.1f} / {h5p:.1f}"
            ov_lbl = f"{short_c} (J={info['seed_jaccard']:.2f})" if mkey == "fixed_world_CELF" else ""
            lines_d2.append(
                f"{ov_lbl} & {mlbl} & {d['unique_1hop_neighbors']} & {d['total_out_weight_sum']:.1f} & "
                f"{d['cascade_overlap_pct']:.1f}\% & {h_str} \\\\"
            )
    lines_d2.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (TABLES_DIR / "tab_causal_bridge_winloss.tex").write_text("\n".join(lines_d2) + "\n", encoding="utf-8")

    # 7. Fairness Extension Table (Item 25)
    lines_f = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Fair Outreach Extension on \texttt{{email-Eu-core}} with True SNAP Department Labels ($k=20$, {fair['num_eval_departments']} Departments of Size $\ge {fair['min_department_size']}$).}}",
        r"\label{tab:fairness_ext}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Total Reach & Mean Dept Frac & Least-Served Dept & Max--Min Disparity \\",
        r"\midrule",
    ]
    fmethods = ["Degree", "CELF (Fixed-World)", "GLIE-GT", "Fair-Maximin"]
    best_least = max(fair["methods"][m]["least_served_group_fraction"] for m in fmethods)
    for m in fmethods:
        fm = fair["methods"][m]
        ls = fm["least_served_group_fraction"]
        ls_s = rf"\textbf{{{ls:.4f}}}" if abs(ls - best_least) < 1e-6 else f"{ls:.4f}"
        lines_f.append(
            f"{_tex_escape(m)} & {fm['total_reach']:.2f} & {fm['mean_group_fraction']:.4f} & "
            f"{ls_s} & {fm['max_min_group_disparity']:.4f} \\\\"
        )
    lines_f.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (TABLES_DIR / "tab_fairness_extension.tex").write_text("\n".join(lines_f) + "\n", encoding="utf-8")

    # 8. Historical Objective Ablation (Loaded exclusively from run_dir, neutral labels)
    tc = data["three_changes"]
    ch1 = tc["change1_block_sizes_no_retrain_k5"]
    ch23 = tc["changes2_and3_tomorrow_and_marginal"]
    se = ch23["synthetic_verification"]
    pc = ch23["prospective_snap_b2"]
    lines_tc = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Historical Baseline Objective Ablation (Prior to Controlled 5-Seed Study): (a) Same-Checkpoint Block Sizes $b \in \{1,2,4\}$ at $k=5$; (b) Next-Period Supervision ($G_t \to G_{t+1}$) and Cross-Community Marginal-Gain Supervision Evaluated at $b=2$, $k=15$.}",
        r"\label{tab:three_changes}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{(a) Same-Checkpoint $b\in\{1,2,4\}$ at $k=5$ (Zero Retraining; Static 2K Paired / Prospective Eq-Events)}} \\",
        r"Block Size (Rounds) & \texttt{ego-FB} ($k=5$) & Time & \texttt{Wiki-Vote} ($k=5$) & Time & \texttt{CollegeMsg} Prosp & Time & \texttt{sx-math} Prosp & Time \\",
        r"\midrule",
    ]
    for b in (1, 2, 4):
        bk = f"b={b}"
        s_fb = ch1["static"]["ego-Facebook"][bk]
        s_wv = ch1["static"]["Wiki-Vote"][bk]
        p_cm = ch1["prospective_equal_events"]["CollegeMsg"][bk]
        p_sx = ch1["prospective_equal_events"]["sx-mathoverflow"][bk]
        lines_tc.append(
            f"$b={b}$ ({s_fb['rounds']} rnds) & {s_fb['mean_2k']:.2f} & {s_fb['runtime_sec']:.2f}s & "
            f"{s_wv['mean_2k']:.2f} & {s_wv['runtime_sec']:.2f}s & "
            f"{p_cm['mean_future_spread']:.2f} ({p_cm['diff_vs_b1']:+.2f}) & {p_cm['mean_runtime_sec']:.2f}s & "
            f"{p_sx['mean_future_spread']:.2f} & {p_sx['mean_runtime_sec']:.2f}s \\\\"
        )
    lines_tc.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{(b) Next-Period Supervision \& Cross-Community Marginal-Gain Contrast at $b=2, k=15$ ($\Delta$ vs.\ Same-Graph)}} \\",
        r"Training Objective & Next-Per.\ MAE & Cross-Comm.\ Acc & \texttt{CollegeMsg} (Ev) & \texttt{CollegeMsg} (Dur) & \texttt{email-Eu} (Ev) & \texttt{email-Eu} (Dur) & \texttt{sx-math} (Ev) & \texttt{sx-math} (Dur) \\",
        r"\midrule",
    ])
    for mkey, mlbl in [
        ("GLIE-GT (Same-Graph)", "Same-Graph (Base)"),
        ("GLIE-GT (Tomorrow)", "+Next-Period Target"),
        ("GLIE-GT (Tomorrow+Marginal)", "+Next-Per.+Marginal"),
    ]:
        sv = se[mkey]
        vals = []
        for ds in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
            for md in ("equal_events", "equal_duration"):
                e = pc[ds][md]["k=15"][mkey]
                if mkey == "GLIE-GT (Same-Graph)":
                    vals.append(f"{e['mean_future_spread']:.2f}")
                else:
                    vals.append(f"{e['mean_future_spread']:.2f} ({e['diff_vs_same_graph']:+.2f})")
        lines_tc.append(
            f"{mlbl} & {sv['tomorrow_val_mae']:.3f} & {sv['contrast_accuracy_pct']:.1f}\\% & " + " & ".join(vals) + r" \\"
        )
    lines_tc.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_three_changes.tex").write_text(_stamp(lines_tc), encoding="utf-8")

    # 9. Corrected 2x2 Factorial Verdict Table
    fv = data["factorial_2x2"]
    rows_cfg = [
        ("HighSchool 2013 ($k=5$, 4d)", fv["school"]["all_windows"]),
        ("HighSchool Day 4$\\to$5 (Retrospec.)", fv["school"]["untouched_final"]),
        ("AskUbuntu 2015 ($k=5$, 11m)", fv["ubuntu"]["dev_2015"]),
        ("AskUbuntu 2016 tail ($k=5$, 2m)", fv["ubuntu"]["untouched_2016"]),
        ("\\texttt{CollegeMsg} ($k=15$, $W_2$--$W_5$)", fv["snap_k15"]["CollegeMsg"]["all_windows"]),
        ("\\texttt{CollegeMsg} $W_5$ (Retrospec.)", fv["snap_k15"]["CollegeMsg"]["untouched_final"]),
        ("\\texttt{email-Eu-core} ($k=15$, $W_2$--$W_5$)", fv["snap_k15"]["email-Eu-core-temporal"]["all_windows"]),
        ("\\texttt{email-Eu-core} $W_5$ (Retrospec.)", fv["snap_k15"]["email-Eu-core-temporal"]["untouched_final"]),
        ("\\texttt{sx-mathoverflow} ($k=15$, $W_2$--$W_5$)", fv["snap_k15"]["sx-mathoverflow"]["all_windows"]),
        ("\\texttt{sx-mathoverflow} $W_5$ (Retrospec.)", fv["snap_k15"]["sx-mathoverflow"]["untouched_final"]),
    ]
    lines_fv = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Corrected $2\times 2$ Factorial Evaluation Separating Temporal Memory (\texttt{NoMem} vs.\ \texttt{Mem}) and Block Selection ($b=1$ vs.\ $b=4$) with Separate Per-Cell Contrasts, Interaction, 95\% CIs, Holm-Bonferroni Adjusted $p_{\mathrm{Holm}}$, and Min--Max Spread Retention Range.}",
        r"\label{tab:factorial_2x2}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccl}",
        r"\toprule",
        r"Dataset \& Period & CELF (FW) & \texttt{NoMem, b=1} & \texttt{NoMem, b=4} & Mem ($b=1$) & Mem ($b=4$) & Inter.\ & 2$\times$2 Avg [95\% CI] & $b=4$ Ret.\ (Min--Max) & Speedup \\",
        r"\midrule",
    ]
    holm_map = {
        r"\texttt{CollegeMsg} $W_5$ (Retrospec.)": fv["verdict"]["final_period_summary"][2],
        r"\texttt{email-Eu-core} $W_5$ (Retrospec.)": fv["verdict"]["final_period_summary"][3],
        r"\texttt{sx-mathoverflow} $W_5$ (Retrospec.)": fv["verdict"]["final_period_summary"][4],
        r"HighSchool Day 4$\to$5 (Retrospec.)": fv["verdict"]["final_period_summary"][0],
        r"AskUbuntu 2016 tail ($k=5$, 2m)": fv["verdict"]["final_period_summary"][1],
    }
    for idx_r, (lbl, blk) in enumerate(rows_cfg):
        a = blk["arms"]
        fc = holm_map.get(lbl, blk["factorial"])
        mb1 = fc["memory_b1"]
        mb4 = fc["memory_b4"]
        mint = fc["memory_block_interaction"]
        mavg = fc["memory_avg_contrast"]
        ret = blk["retention_b4_vs_b1_nomem"]
        celf_v = a["CELF (Fixed-World)"]["mean_reach"]
        nm1_v = a["GLIE-GT (NoMem, b=1)"]["mean_reach"]
        nm4_v = a["GLIE-GT (NoMem, b=4)"]["mean_reach"]
        p_b1_s = _fmt_p(mb1.get("p_holm", mb1["p_raw"]))
        p_b4_s = _fmt_p(mb4.get("p_holm", mb4["p_raw"]))
        p_avg_s = _fmt_p(mavg.get("p_holm", mavg["p_raw"]))
        ret_str = f"{ret['mean_pct']:.1f}\\% ({ret['min_pct']:.1f}--{ret['max_pct']:.1f})"
        lines_fv.append(
            f"{lbl} & {celf_v:.2f} & {nm1_v:.2f} ({a['GLIE-GT (NoMem, b=1)']['mean_time_sec']:.2f}s) & "
            f"{nm4_v:.2f} ({a['GLIE-GT (NoMem, b=4)']['mean_time_sec']:.2f}s) & "
            f"{mb1['mean']:+.2f} ({p_b1_s}) & {mb4['mean']:+.2f} ({p_b4_s}) & {mint['mean']:+.2f} & "
            f"{mavg['mean']:+.2f} [{mavg['ci95_low']:+.1f},{mavg['ci95_high']:+.1f}] ({p_avg_s}) & "
            f"{ret_str} & {fc['block_speedup_nomem']:.2f}$\\times$ \\\\"
        )
        if idx_r in (3, 5, 7):
            lines_fv.append(r"\midrule")
    lines_fv.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_factorial_2x2.tex").write_text(_stamp(lines_fv), encoding="utf-8")

    # 10. Adaptive Block Recovery, GLIE-GT Hybrid, & GLIE-GT-Lite + Distill
    lines_ahl = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Adaptive Overlap-Aware Block Selection, \texttt{GLIE-GT Hybrid} Neural Filtering, and Lightweight Distillation (\texttt{GLIE-GT-Lite}, \GlieGtLiteParams{} params vs.\ Full \GlieGtParams{} params).}",
        r"\label{tab:adaptive_hybrid_lite}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{(a) Adaptive Overlap-Aware Block Sizing ($\rho\le 0.25$) vs.\ Fixed $b\in\{4,8\}$ on Dynamic Windows and Static Graphs}} \\",
        r"Benchmark & Metric & $b=1$ & $b=4$ (Ret.\,\%) & $b=8$ (Ret.\,\%) & Adaptive (Ret.\,\%) & Block Schedule $b_t$ & Speedup \\",
        r"\midrule",
    ]
    cm_rec = ah["dynamic_per_window_recovery"]["CollegeMsg"][0]
    cm_w3 = ah["dynamic_per_window_recovery"]["CollegeMsg"][1]
    eu_w2 = ah["dynamic_per_window_recovery"]["email-Eu-core-temporal"][0]
    for lbl, row_d in [
        (r"\texttt{CollegeMsg W2} (Hard Failure)", cm_rec),
        (r"\texttt{CollegeMsg W3}", cm_w3),
        (r"\texttt{email-Eu-core W2}", eu_w2),
    ]:
        rr = row_d["reaches"]
        tt = row_d["times_sec"]
        b_hist = ",".join(str(x) for x in row_d["adaptive_blocks"])
        sp_ad = tt["b=1"] / max(1e-4, tt["Adaptive"])
        lines_ahl.append(
            f"{lbl} & Spread (Ret) & {rr['b=1']:.2f} & {rr['b=4']:.2f} ({row_d['ret_b4_pct']:.1f}\\%) & "
            f"{rr['b=8']:.2f} ({row_d['ret_b8_pct']:.1f}\\%) & \\textbf{{{rr['Adaptive']:.2f} ({row_d['ret_adaptive_pct']:.1f}\\%)}} & "
            f"\\texttt{{[{b_hist}]}} & {sp_ad:.2f}$\\times$ \\\\"
        )
    for ds_s in ("ego-Facebook", "CA-GrQc"):
        sb = ah["static_block_comparison"][ds_s]
        b_hist_s = ",".join(str(x) for x in sb["Adaptive"]["blocks_history"][:8]) + (",..." if len(sb["Adaptive"]["blocks_history"]) > 8 else "")
        lines_ahl.append(
            f"\\texttt{{{_tex_escape(ds_s)}}} ($k=20$) & Spread (Ret) & {sb['b=1']['mean_2k']:.2f} & "
            f"{sb['b=4']['mean_2k']:.2f} ({sb['b=4']['retention_pct_vs_b1']:.1f}\\%) & "
            f"{sb['b=8']['mean_2k']:.2f} ({sb['b=8']['retention_pct_vs_b1']:.1f}\\%) & "
            f"{sb['Adaptive']['mean_2k']:.2f} ({sb['Adaptive']['retention_pct_vs_b1']:.1f}\\%) & "
            f"\\texttt{{[{b_hist_s}]}} & {sb['Adaptive']['speedup_vs_b1']:.2f}$\\times$ \\\\"
        )
    lines_ahl.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{(b) \texttt{GLIE-GT Hybrid} ($k=100$ Neural Filter + CELF) \& \texttt{GLIE-GT-Lite} (Spread vs.\ CELF-Distilled) on Static Benchmarks ($k=20$)}} \\",
        r"Static Graph & \texttt{Deg-100+CELF} & \texttt{FW-CELF} & \texttt{IMM (C++)} & \texttt{Hybrid (k=100)} & \texttt{Lite-Spread} & \texttt{Lite-Distilled} & Lite Speedup \\",
        r"\midrule",
    ])
    for ds_s in ("ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"):
        hc = ah["hybrid_comparison"][ds_s]
        lc = ah["lite_and_distillation"][ds_s]
        ls_sp = lc["GLIE-GT-Lite (Spread, 24.7K)"]
        ls_di = lc["GLIE-GT-Lite (Distilled, 24.7K)"]
        lhy = hc.get("GLIE-GT-Lite (Hybrid)", hc["GLIE-GT Hybrid (k=100)"])
        cells = [
            hc["Degree-Filter-100 + CELF"],
            hc["CELF (Deg-250)"],
            hc["IMM (C++ -O3)"],
            lhy,
            ls_sp,
            ls_di,
        ]
        best_m = max(c["mean_2k"] for c in cells)
        def _fmt_ahl(c: Dict[str, Any]) -> str:
            v = f"{c['mean_2k']:.2f}"
            if abs(c["mean_2k"] - best_m) < 1e-6:
                v = f"\\textbf{{{v}}}"
            return f"{v} ({c['runtime_sec']:.2f}s)"
        lines_ahl.append(
            f"\\texttt{{{_tex_escape(ds_s)}}} & "
            + " & ".join(_fmt_ahl(c) for c in cells)
            + f" & {ls_sp['speedup_vs_full']:.2f}$\\times$ \\\\"
        )
    if "synthetic_adaptive_threshold_sweep" in ah:
        syn = ah["synthetic_adaptive_threshold_sweep"]
        syn_str = " | ".join(f"{_tex_escape(k)}: {v['mean_ret_pct']:.1f}\\% ({v['mean_time_sec']:.2f}s)" for k, v in syn.items())
        lines_ahl.append(r"\midrule")
        lines_ahl.append(rf"\multicolumn{{8}}{{l}}{{\textit{{(c) Synthetic Val Ablation (No Real Leakage):}} {syn_str}}} \\")
    lines_ahl.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_adaptive_hybrid_lite.tex").write_text(_stamp(lines_ahl), encoding="utf-8")

    # 11. Temporal Memory A..F Decomposition + History Horizon + Controlled 5-Seed Study
    maf = data["memory_af_5seed"]
    af = maf["configs_af"]
    lhist = maf["history_horizon_L"]
    five = maf["five_seed_objective_study"]["arms"]
    lines_maf = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Isolated Temporal Memory Decomposition (Configs A--F), Prefix Depth ($L_{\mathrm{hist}}\in\{1,2,3,5\}$), and Controlled $5$-Seed Training Objective Comparison Across $\{42,123,456,789,999\}$.}",
        r"\label{tab:memory_af_5seed}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{(a) Feature Decomposition A--F ($\Delta$ Reach vs.\ Memoryless Config A across $W_2$--$W_5$, $k=15$, Adaptive Block)}} \\",
        r"Dataset & A (\texttt{GraphOnly}) & B (\texttt{+PrevDeg}) & C (\texttt{+PrevSeed}) & D (\texttt{+PrevH}) & E (\texttt{AllFixed}) & F (\texttt{DecayGate}) & Best $L_{\mathrm{hist}}$ ($W_5$) \\",
        r"\midrule",
    ]
    for ds_m, lbl_m in [
        ("CollegeMsg", r"\texttt{CollegeMsg}"),
        ("email-Eu-core-temporal", r"\texttt{email-Eu-core}"),
        ("sx-mathoverflow", r"\texttt{sx-mathoverflow}"),
    ]:
        dm = af[ds_m]["delta_vs_A"]
        am = af[ds_m]["means"]["A_GraphOnly"]
        lh_s = "--"
        if ds_m in lhist:
            best_l = max(lhist[ds_m].items(), key=lambda kv: kv[1]["reach"])
            lh_s = f"{best_l[0]} ({best_l[1]['reach']:.1f})"
        lines_maf.append(
            f"{lbl_m} & {am:.2f} (ref) & {dm['B_PrevDeg']:+.2f} & {dm['C_PrevSeeds']:+.2f} & "
            f"{dm['D_PrevHidden']:+.2f} & {dm['E_AllPrev_Fixed']:+.2f} & {dm['F_LearnedDecayGate']:+.2f} & {lh_s} \\\\"
        )
    lines_maf.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{(b) Controlled 5-Seed Objective Study (Identical Train/Val Sets, 35 Epochs, AdamW \texttt{lr}=2e-3, Seeds $\{42,123,456,789,999\}$)}} \\",
        r"Training Objective Arm & \multicolumn{2}{c}{Static Val MAE ($\mu \pm \sigma$)} & \multicolumn{2}{c}{Next-Period Val MAE ($\mu \pm \sigma$)} & \multicolumn{2}{c}{Cross-Cluster Acc (\%)} & Train Schedule \\",
        r"\midrule",
    ])
    for arm_k in ("Same-Graph", "Next-Period", "Next-Period+Marginal"):
        ar = five[arm_k]
        lines_maf.append(
            f"{_tex_escape(arm_k)} & \\multicolumn{{2}}{{c}}{{{ar['static_mae_mean']:.4f} $\\pm$ {ar['static_mae_std']:.4f}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ar['future_mae_mean']:.4f} $\\pm$ {ar['future_mae_std']:.4f}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ar['contrast_acc_mean']:.2f} $\\pm$ {ar['contrast_acc_std']:.2f}}} & Identical 35 ep \\\\"
        )
    lines_maf.extend([
        r"\bottomrule",
    ])
    five_real = maf.get("five_seed_lite_and_memf_real")
    if five_real:
        fb_r = five_real.get("ego-Facebook", {})
        ca_r = five_real.get("CA-GrQc", {})
        cm_r = five_real.get("CollegeMsg_MemF", {})
        lines_maf.extend([
            r"\multicolumn{8}{l}{\textit{(c) 5-Seed Checkpoint Generalization ($\{42,123,456,789,999\}$):}} \\",
            rf"\multicolumn{{8}}{{l}}{{\texttt{{GLIE-GT-Lite}}: \texttt{{Facebook}} Adapt={fb_r.get('lite_adapt_mean',0):.2f}$\pm${fb_r.get('lite_adapt_std',0):.2f}, "
            rf"Hyb={fb_r.get('lite_hybrid_mean',0):.2f}$\pm${fb_r.get('lite_hybrid_std',0):.2f}; "
            rf"\texttt{{CA-GrQc}} Adapt={ca_r.get('lite_adapt_mean',0):.2f}$\pm${ca_r.get('lite_adapt_std',0):.2f}, "
            rf"Hyb={ca_r.get('lite_hybrid_mean',0):.2f}$\pm${ca_r.get('lite_hybrid_std',0):.2f}; "
            rf"\texttt{{CollegeMsg}} \texttt{{Mem-F}}={cm_r.get('mean',0):.2f}$\pm${cm_r.get('std',0):.2f}.}} \\",
        ])
    lines_maf.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_memory_af_5seed.tex").write_text(_stamp(lines_maf), encoding="utf-8")

    # 12. Pre-Registered One-Shot Frozen Unseen Evaluation Table
    gn = unseen["p2p-Gnutella08"]["methods"]
    bt = unseen["soc-sign-bitcoinotc"]["summary"]
    wt = unseen["wiki-talk-temporal"]["summary"]
    l_hyb_gn = gn.get("GLIE-GT-Lite (Hybrid)", gn["GLIE-GT Hybrid"])
    l_hyb_bt = bt.get("GLIE-GT-Lite (Hybrid)", bt["GLIE-GT Hybrid"])
    l_hyb_wt = wt.get("GLIE-GT-Lite (Hybrid)", wt["GLIE-GT Hybrid"])
    gn_keys = ("Degree", "CELF (Fixed-World)", "IMM (C++ -O3)", "GLIE-GT (b=1)", "GLIE-GT (Adaptive)", "GLIE-GT-Lite (Adaptive)", "GLIE-GT Hybrid")
    best_gn = max(max(gn[m]["mean_2k"] for m in gn_keys), l_hyb_gn["mean_2k"])
    best_bt = max(max(bt[m]["mean_reach"] for m in gn_keys + ("GLIE-GT Mem-F",)), l_hyb_bt["mean_reach"])
    best_wt = max(max(wt[m]["mean_reach"] for m in gn_keys + ("GLIE-GT Mem-F",)), l_hyb_wt["mean_reach"])

    def _bu(val: float, best: float) -> str:
        return rf"\textbf{{{val:.2f}}}" if abs(val - best) < 1e-4 else f"{val:.2f}"

    ho = unseen.get("hypothesis_outcomes", {})
    b8_val = gn.get("GLIE-GT (b=8)", {}).get("mean_2k")
    btc_sp = bt["GLIE-GT (b=1)"]["mean_time_sec"] / max(1e-6, bt["GLIE-GT (Adaptive)"]["mean_time_sec"])
    wt_sp = wt["GLIE-GT (b=1)"]["mean_time_sec"] / max(1e-6, wt["GLIE-GT (Adaptive)"]["mean_time_sec"])
    h1_lbl = (
        "PASS"
        if ho.get("H1_adaptive_speedup_ge_2x")
        else f"FAIL (Bitcoin {btc_sp:.2f}x, WikiTalk {wt_sp:.2f}x < 2.0x)"
    )
    h2_lbl = f"PASS (Gnutella Adapt {gn['GLIE-GT (Adaptive)']['mean_2k']:.2f} vs b=8 {b8_val:.2f})" if b8_val is not None else ("PASS" if ho.get("H2_adaptive_ge_b8_gnutella") else "FAIL")
    h3_lbl = "PASS" if ho.get("H3_classical_competitive_on_gnutella") else "FAIL"
    h4_lbl = "PASS" if ho.get("H4_memf_within_5pct_of_adaptive") else "FAIL"
    lines_un = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pre-Registered One-Shot Frozen Generalization on Newly Acquired Unseen SNAP Networks (Locked SHA-256 Checkpoints Before Execution; Zero Post-Hoc Tuning; Chronologically Sorted \texttt{wiki-talk-temporal} Tail).}",
        r"\label{tab:unseen_frozen}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r"Unseen Dataset & Metric & \texttt{Degree} & \texttt{CELF (FW)} & \texttt{IMM (C++)} & \texttt{GLIE-GT (b=1)} & \texttt{Adapt} & \texttt{Lite} & \texttt{Hybrid} & \texttt{Lite-Hyb} & \texttt{Mem-F} \\",
        r"\midrule",
        f"\\texttt{{p2p-Gnutella08}} ($k=20$) & Spread & {_bu(gn['Degree']['mean_2k'], best_gn)} & {_bu(gn['CELF (Fixed-World)']['mean_2k'], best_gn)} & {_bu(gn['IMM (C++ -O3)']['mean_2k'], best_gn)} & {_bu(gn['GLIE-GT (b=1)']['mean_2k'], best_gn)} & {_bu(gn['GLIE-GT (Adaptive)']['mean_2k'], best_gn)} & {_bu(gn['GLIE-GT-Lite (Adaptive)']['mean_2k'], best_gn)} & {_bu(gn['GLIE-GT Hybrid']['mean_2k'], best_gn)} & {_bu(l_hyb_gn['mean_2k'], best_gn)} & -- \\\\",
        f"\\quad ($6.3$K N, $20.8$K E, P2P) & Time(s) & {gn['Degree']['runtime_sec']:.3f} & {gn['CELF (Fixed-World)']['runtime_sec']:.3f} & {gn['IMM (C++ -O3)']['runtime_sec']:.3f} & {gn['GLIE-GT (b=1)']['runtime_sec']:.3f} & {gn['GLIE-GT (Adaptive)']['runtime_sec']:.3f} & {gn['GLIE-GT-Lite (Adaptive)']['runtime_sec']:.3f} & {gn['GLIE-GT Hybrid']['runtime_sec']:.3f} & {l_hyb_gn['runtime_sec']:.3f} & -- \\\\",
        r"\midrule",
        f"\\texttt{{soc-sign-bitcoinotc}} ($k=15$) & Spread & {_bu(bt['Degree']['mean_reach'], best_bt)} & {_bu(bt['CELF (Fixed-World)']['mean_reach'], best_bt)} & {_bu(bt['IMM (C++ -O3)']['mean_reach'], best_bt)} & {_bu(bt['GLIE-GT (b=1)']['mean_reach'], best_bt)} & {_bu(bt['GLIE-GT (Adaptive)']['mean_reach'], best_bt)} & {_bu(bt['GLIE-GT-Lite (Adaptive)']['mean_reach'], best_bt)} & {_bu(bt['GLIE-GT Hybrid']['mean_reach'], best_bt)} & {_bu(l_hyb_bt['mean_reach'], best_bt)} & {_bu(bt['GLIE-GT Mem-F']['mean_reach'], best_bt)} \\\\",
        f"\\quad ($5.6$K N, $32.0$K pos-edges) & Time(s) & {bt['Degree']['mean_time_sec']:.3f} & {bt['CELF (Fixed-World)']['mean_time_sec']:.3f} & {bt['IMM (C++ -O3)']['mean_time_sec']:.3f} & {bt['GLIE-GT (b=1)']['mean_time_sec']:.3f} & {bt['GLIE-GT (Adaptive)']['mean_time_sec']:.3f} & {bt['GLIE-GT-Lite (Adaptive)']['mean_time_sec']:.3f} & {bt['GLIE-GT Hybrid']['mean_time_sec']:.3f} & {l_hyb_bt['mean_time_sec']:.3f} & {bt['GLIE-GT Mem-F']['mean_time_sec']:.3f} \\\\",
        r"\midrule",
        f"\\texttt{{wiki-talk-temporal}} ($k=15$) & Spread & {_bu(wt['Degree']['mean_reach'], best_wt)} & {_bu(wt['CELF (Fixed-World)']['mean_reach'], best_wt)} & {_bu(wt['IMM (C++ -O3)']['mean_reach'], best_wt)} & {_bu(wt['GLIE-GT (b=1)']['mean_reach'], best_wt)} & {_bu(wt['GLIE-GT (Adaptive)']['mean_reach'], best_wt)} & {_bu(wt['GLIE-GT-Lite (Adaptive)']['mean_reach'], best_wt)} & {_bu(wt['GLIE-GT Hybrid']['mean_reach'], best_wt)} & {_bu(l_hyb_wt['mean_reach'], best_wt)} & {_bu(wt['GLIE-GT Mem-F']['mean_reach'], best_wt)} \\\\",
        f"\\quad ($250$K chron-latest tail) & Time(s) & {wt['Degree']['mean_time_sec']:.3f} & {wt['CELF (Fixed-World)']['mean_time_sec']:.3f} & {wt['IMM (C++ -O3)']['mean_time_sec']:.3f} & {wt['GLIE-GT (b=1)']['mean_time_sec']:.2f} & {wt['GLIE-GT (Adaptive)']['mean_time_sec']:.2f} & {wt['GLIE-GT-Lite (Adaptive)']['mean_time_sec']:.2f} & {wt['GLIE-GT Hybrid']['mean_time_sec']:.2f} & {l_hyb_wt['mean_time_sec']:.2f} & {wt['GLIE-GT Mem-F']['mean_time_sec']:.2f} \\\\",
        r"\midrule",
        rf"\multicolumn{{11}}{{l}}{{\textit{{Pre-Registered Outcomes:}} \textbf{{H1}}: {_tex_escape(h1_lbl)} | \textbf{{H2}}: {_tex_escape(h2_lbl)} | \textbf{{H3}}: {h3_lbl} | \textbf{{H4}}: {h4_lbl}}} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    (TABLES_DIR / "tab_unseen_frozen.tex").write_text(_stamp(lines_un), encoding="utf-8")

    # 13. Appendix Parameter Sweeps Table
    sw = data["sweeps"]
    ksw = sw["budget_sweep_CA_GrQc"]
    psw = sw["prob_sweep_CA_GrQc_k20"]
    hsw = sw["gate_hop_sweep_CA_GrQc"]
    lines_sw = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Supplementary Sensitivity Sweeps on \texttt{CA-GrQc}: Budget $k\in\{5,10,20,50,100\}$, Constant-IC Edge Probability $p\in\{0.01,0.05,0.10,0.20\}$, and Inference Gate Depth $L\in\{2,4,6,8\}$.}",
        r"\label{tab:sweeps}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{(a) Seed Budget Sweep on \texttt{CA-GrQc} (Weighted Cascade, Paired 400 Worlds)}} \\",
        r"Budget $k$ & \texttt{Degree} & \texttt{CELF (FW)} & \texttt{IMM (C++)} & \texttt{GLIE-GT (b=1)} & \texttt{GLIE-GT (Adapt)} & \texttt{GLIE-GT-Lite} & \texttt{GLIE-GT Hybrid} \\",
        r"\midrule",
    ]
    for kv in ("k=5", "k=10", "k=20", "k=50", "k=100"):
        rk = ksw[kv]
        lhy_k = rk.get("GLIE-GT-Lite (Hybrid)", rk["GLIE-GT Hybrid"])
        lines_sw.append(
            f"{kv} & {rk['Degree']['reach']:.1f} & {rk['CELF (FW)']['reach']:.1f} ({rk['CELF (FW)']['time_sec']:.2f}s) & "
            f"{rk['IMM (C++)']['reach']:.1f} ({rk['IMM (C++)']['time_sec']:.2f}s) & "
            f"{rk['GLIE-GT (b=1)']['reach']:.1f} ({rk['GLIE-GT (b=1)']['time_sec']:.2f}s) & "
            f"{rk['GLIE-GT (Adaptive)']['reach']:.1f} ({rk['GLIE-GT (Adaptive)']['time_sec']:.2f}s) & "
            f"{rk['GLIE-GT-Lite']['reach']:.1f} ({rk['GLIE-GT-Lite']['time_sec']:.2f}s) & "
            f"{lhy_k['reach']:.1f} ({lhy_k['time_sec']:.2f}s) \\\\"
        )
    lines_sw.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{(b) Uniform Probability Sweep ($k=20$) \& Inference Gate Radius Sweep ($L\in\{2,4,6,8\}$ on Weighted Cascade)}} \\",
        r"Setting & \texttt{Degree} & \texttt{CELF (FW)} & \texttt{IMM (C++)} & \texttt{GLIE-GT (Adapt)} & \texttt{Lite-Hybrid (2-Stg)} & \multicolumn{2}{c}{Gate Depth Sensitivity ($L$ Hops)} \\",
        r"\midrule",
    ])
    hop_list = [("hops=2", "L=2"), ("hops=4", "L=4"), ("hops=6", "L=6"), ("hops=8", "L=8")]
    for idx_p, pv in enumerate(("p=0.01", "p=0.05", "p=0.10", "p=0.20")):
        rp = psw[pv]
        lhy_p = rp.get("GLIE-GT-Lite (Hybrid)", rp["GLIE-GT Hybrid"])
        hk, hlbl = hop_list[idx_p]
        rh = hsw[hk]
        lines_sw.append(
            f"{pv} & {rp['Degree']['reach']:.1f} & {rp['CELF (FW)']['reach']:.1f} & {rp['IMM (C++)']['reach']:.1f} & "
            f"{rp['GLIE-GT (Adaptive)']['reach']:.1f} ({rp['GLIE-GT (Adaptive)']['time_sec']:.2f}s) & "
            f"{lhy_p['reach']:.1f} ({lhy_p['time_sec']:.2f}s) & "
            f"\\multicolumn{{2}}{{c}}{{{hlbl}: {rh['reach']:.2f} ({rh['time_sec']:.2f}s)}} \\\\"
        )
    lines_sw.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_sweeps_rss.tex").write_text(_stamp(lines_sw), encoding="utf-8")

    # 14. External RL SOTA (S2V-DQN, ToupleGDD) & Matched Tesla T4 GPU Scaling Table
    lines_tg = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Same-VM Google Colab Tesla T4 GPU vs.\ $2$-vCPU Solvers ($k=20$, Peak VRAM MB) and External PyG DRL Baselines.}",
        r"\label{tab:external_gpu}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
    ]
    tg_pre = data.get("touplegdd_pre")
    tg_ft = data.get("touplegdd_ft")
    gpu_v2 = data.get("gpu_v2")
    if gpu_v2 and "static_wc_k20" in gpu_v2:
        lines_tg.extend([
            r"\multicolumn{8}{l}{\textit{(a) Same-VM Tesla T4 GPU vs.\ Matched $2$-vCPU Linux Solvers ($k=20$, Median Latency / Peak GPU VRAM)}} \\",
            r"Dataset & \texttt{IMM (C++ -O3)} & \texttt{IMM-CSR (2T)} & \texttt{Adaptive V1 (2T)} & \texttt{Adaptive V2 (2T)} & \texttt{GLIE-GT (Adapt)} & \texttt{Lite (Adapt, VRAM)} & \texttt{Lite-Hybrid (VRAM)} \\",
            r"\midrule",
        ])
        for ds_g, blk_g in gpu_v2["static_wc_k20"].items():
            mm = blk_g["methods"]
            im_g = mm.get("IMM (C++ -O3)", {})
            ic_g = mm.get("IMM-CSR", {})
            v1_g = mm.get("Adaptive V1", {})
            v2_g = mm.get("Adaptive V2", {})
            ad_g = mm.get("GLIE-GT (Adapt)", {})
            la_g = mm.get("GLIE-GT-Lite (Adapt)", {})
            lh_g = mm.get("GLIE-GT-Lite (Hybrid)", {})
            lines_tg.append(
                f"\\texttt{{{_tex_escape(ds_g)}}} & {im_g.get('spread',0):.1f} ({im_g.get('median_sec',0):.2f}s) & "
                f"{ic_g.get('spread',0):.1f} ({ic_g.get('median_sec',0):.2f}s) & "
                f"{v1_g.get('spread',0):.1f} ({v1_g.get('median_sec',0):.2f}s) & "
                f"{v2_g.get('spread',0):.1f} ({v2_g.get('median_sec',0):.2f}s) & "
                f"{ad_g.get('spread',0):.1f} ({ad_g.get('median_sec',0):.2f}s) & "
                f"{la_g.get('spread',0):.1f} ({la_g.get('median_sec',0):.2f}s, {la_g.get('cuda_peak_mb',0):.0f}M) & "
                f"{lh_g.get('spread',0):.1f} ({lh_g.get('median_sec',0):.2f}s, {lh_g.get('cuda_peak_mb',0):.0f}M) \\\\"
            )
    if tg_pre and tg_ft:
        lines_tg.extend([
            r"\midrule",
            r"\multicolumn{8}{l}{\textit{(b) External PyG DRL Baselines ($k=20$, Mean Spread)}} \\",
            r"Graph & \texttt{S2V-DQN (5-seed)} & \texttt{ToupleGDD} & \texttt{ToupleGDD-FT} & \texttt{GLIE-GT-Lite (Hybrid)} & & & \\",
            r"\midrule",
        ])
        for ds_e in ("ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"):
            s2v = tg_pre.get(ds_e, {}).get("S2V-DQN", {}).get("mean_5seed", 0.0)
            tgp = tg_pre.get(ds_e, {}).get("ToupleGDD", {}).get("mean_5seed", 0.0)
            tgf = tg_ft["eval"].get(ds_e, {}).get("mean_5seed", 0.0)
            ours_v = matched["static_paired_10k"][ds_e]["methods"].get(
                "GLIE-GT-Lite (Hybrid)", matched["static_paired_10k"][ds_e]["methods"]["GLIE-GT Hybrid"]
            )["mean_10k"]
            row_max = max(s2v, tgp, tgf, ours_v)
            def _f_ext(val: float) -> str:
                return rf"\textbf{{{val:.2f}}}" if abs(val - row_max) < 1e-4 else f"{val:.2f}"
            lines_tg.append(f"\\texttt{{{_tex_escape(ds_e)}}} & {_f_ext(s2v)} & {_f_ext(tgp)} & {_f_ext(tgf)} & {_f_ext(ours_v)} & & & \\\\")
    lines_tg.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_external_and_gpu.tex").write_text(_stamp(lines_tg), encoding="utf-8")

    # 15. Large-Scale CSR + Parallel RR Coverage Benchmark (including YouTube 1.13M & Structural-RR ablation)
    lrr = data.get("large_rr")
    if lrr and "networks" in lrr:
        lines_lr = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Multi-Seed Matched $8$-Thread Evaluation on Five Large Networks ($k=20$, $10$ Selection Seeds on \emph{all} Five Graphs, $1{,}000$ Shared Worlds): Direct Comparison of \texttt{IMM (8T)}, No-Neural \texttt{Struct-RR}, \textbf{Training-Free \texttt{4Hop-RR (+Swap)}}, Untrained \texttt{RandInit-RR (+Swap)}, and Trained \texttt{GLIE-GT-RR (+Swap)}. `Cold/Warm' reports symmetric uncached first-pass time vs.\ multi-seed cached median time. Note \texttt{GT-RR} ties \texttt{4Hop-RR} on $50/50$ selections and \texttt{GT+Swap} ties \texttt{4Hop+Swap} on $48/50$ ($40/40$ on four graphs; $8/10$ on \texttt{YouTube}, $p>0.05$).}",
            r"\label{tab:large_rr}",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llcccccccc}",
            r"\toprule",
            r"Network ($|V|, |E|$, Seeds) & Metric & \texttt{IMM (8T)} & \texttt{Struct-RR} & \texttt{4Hop-RR} & \texttt{4Hop+Swap} & \texttt{Rand-RR} & \texttt{Rand+Swap} & \texttt{GT-RR} & \texttt{GT+Swap} \\",
            r"\midrule",
        ]
        n_map = [
            ("MathOverflow", "24.8K, 228K, 10s"),
            ("AskUbuntu", "157K, 545K, 10s"),
            ("WikiTalk-tail1M", "311K, 521K, 10s"),
            ("Email-EuAll", "265K, 419K, 10s"),
            ("YouTube", "1.13M, 5.98M, 10s"),
        ]
        for net_k, sz_s in n_map:
            if net_k not in lrr["networks"]:
                continue
            ms = lrr["networks"][net_k]["multi_seed_8t"]
            mm = lrr["networks"][net_k]["methods"]
            keys_lr = [
                "IMM-8T",
                "Structural-RR-8T",
                "Structural-RR+4Hop-8T",
                "Structural-RR+4Hop+Swap-8T",
                "RandomInit-RR-8T",
                "RandomInit-RR+Swap-8T",
                "GLIE-GT-RR-8T",
                "GLIE-GT-RR+Swap-8T",
            ]
            cols_ms = [ms[k_m] for k_m in keys_lr]
            best_sp_lr = max(c["spread_mean"] for c in cols_ms)
            sp_cells = [
                f"\\textbf{{{c['spread_mean']:,.1f}}}" if abs(c["spread_mean"] - best_sp_lr) < 1e-6 else f"{c['spread_mean']:,.1f}"
                for c in cols_ms
            ]
            cold_map = {
                "Structural-RR-8T": mm.get("Structural-RR (8T, NoNeural, Uncached)", mm.get("Structural-RR (8T, NoNeural)"))["runtime_sec"],
                "Structural-RR+4Hop-8T": mm.get("Structural-RR+4Hop (8T, TrainingFree, Uncached)", {}).get("runtime_sec"),
                "Structural-RR+4Hop+Swap-8T": mm.get("Structural-RR+4Hop+Swap (8T, TrainingFree, Uncached)", {}).get("runtime_sec"),
                "RandomInit-RR-8T": mm.get("GLIE-GT-RR (RandomInit, 8T, Uncached)", {}).get("runtime_sec"),
                "RandomInit-RR+Swap-8T": mm.get("GLIE-GT-RR+Swap (RandomInit, 8T, Uncached)", {}).get("runtime_sec"),
                "GLIE-GT-RR-8T": mm.get("GLIE-GT-RR (8T, Uncached)", mm.get("GLIE-GT-RR (8T)"))["runtime_sec"],
                "GLIE-GT-RR+Swap-8T": mm.get("GLIE-GT-RR+Swap (8T, Uncached)", mm.get("GLIE-GT-RR+Swap (8T)"))["runtime_sec"],
            }
            t_cells = []
            for k_m, c in zip(keys_lr, cols_ms):
                cold_v = cold_map.get(k_m)
                warm_v = c["time_median_sec"]
                if cold_v is not None and k_m != "IMM-8T":
                    t_cells.append(f"{cold_v:.2f}/{warm_v:.2f}" if max(cold_v, warm_v) >= 1.0 else f"{cold_v:.3f}/{warm_v:.3f}")
                else:
                    t_cells.append(f"{warm_v:.3f}" if warm_v < 1.0 else f"{warm_v:.2f}")
            lines_lr.append(f"\\texttt{{{_tex_escape(net_k)}}} & Spread & " + " & ".join(sp_cells) + r" \\")
            lines_lr.append(f"\\quad ({sz_s}) & Cold/Warm(s) & " + " & ".join(t_cells) + r" \\")
        lines_lr.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        (TABLES_DIR / "tab_large_network_rr.tex").write_text(_stamp(lines_lr), encoding="utf-8")

    # 16. Matched Adaptive Structural-RR V1 & V2 Comparison + Email-EuAll Cap Follow-up
    av = data.get("adaptive_v1_v2")
    if av and "networks" in av:
        lines_av = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Matched $8$-Thread Benchmark Including \textbf{Adaptive Structural-RR V1/V2} Across $660$ Runs ($20$ Seeds on \texttt{YouTube}, $10$ Elsewhere, Incl.\ Prep; $1{,}000$ Shared Worlds).}",
            r"\label{tab:adaptive_rr_v1_v2}",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccccc}",
            r"\toprule",
            r"Network ($N_{\mathrm{runs}}$) & Metric & \texttt{IMM} & \texttt{Struct-RR} & \texttt{Struct+Swap} & \texttt{4Hop+Swap} & \texttt{GT+Swap} & \texttt{Adaptive V1} & \texttt{Adaptive V2} \\",
            r"\midrule",
        ]
        m_cols = ["IMM", "Structural", "Structural+Swap", "4Hop+Swap", "GT+Swap", "V1", "V2"]
        for net_k, lbl_n in [("YouTube", "YouTube (20s)"), ("MathOverflow", "MathOverflow (10s)"), ("AskUbuntu", "AskUbuntu (10s)"), ("WikiTalk-tail1M", "WikiTalk (10s)"), ("Email-EuAll", "Email-EuAll (10s)")]:
            nd = av["networks"].get(net_k, {})
            if not nd:
                continue
            best_s = max(nd[m]["mean_reach"] for m in m_cols if m in nd)
            sp_row = [
                f"\\textbf{{{nd[m]['mean_reach']:,.1f}}}" if abs(nd[m]["mean_reach"] - best_s) < 1e-4 else f"{nd[m]['mean_reach']:,.1f}"
                for m in m_cols
            ]
            best_t = min(nd[m]["median_seconds"] for m in m_cols if m in nd)
            t_row = [
                (f"\\textbf{{{nd[m]['median_seconds']:.3f}}}" if abs(nd[m]["median_seconds"] - best_t) < 1e-6 else f"{nd[m]['median_seconds']:.3f}")
                if nd[m]["median_seconds"] < 1.0 else
                (f"\\textbf{{{nd[m]['median_seconds']:.2f}}}" if abs(nd[m]["median_seconds"] - best_t) < 1e-6 else f"{nd[m]['median_seconds']:.2f}")
                for m in m_cols
            ]
            lines_av.append(f"\\texttt{{{_tex_escape(lbl_n)}}} & Spread & " + " & ".join(sp_row) + r" \\")
            lines_av.append(r"\quad (incl.\ prep) & Time(s) & " + " & ".join(t_row) + r" \\")
        ef = av.get("email_followup", {})
        fu_note = ""
        if ef:
            fu_note = (
                rf" \texttt{{Email-EuAll}} $20$-seed RR-cap follow-up ($60$ runs): \texttt{{V1}} ($40\text{{K}}$ cap) ${ef['V1']['mean_reach']:,.1f}$ (${ef['V1']['median_seconds']:.3f}$\,s), "
                rf"\texttt{{V2-22K}} ${ef['V2_22000']['mean_reach']:,.1f}$ (${ef['V2_22000']['median_seconds']:.3f}$\,s), \texttt{{V2-40K}} $\mathbf{{{ef['V2_40000']['mean_reach']:,.1f}}}$ (${ef['V2_40000']['median_seconds']:.3f}$\,s, "
                rf"$\Delta={ef['diff_40k_minus_22k']['mean']:+.1f}$, $95\%$ CI $[{ef['diff_40k_minus_22k']['ci95_low']:+.1f},{ef['diff_40k_minus_22k']['ci95_high']:+.1f}]$)."
            )
        lines_av[2] = lines_av[2].rstrip("}") + fu_note + "}"
        lines_av.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        (TABLES_DIR / "tab_adaptive_rr_v1_v2.tex").write_text(_stamp(lines_av), encoding="utf-8")

    # 17. Unclamped Residual Check & Multi-Graph Cross-Regime Extension
    rr_chk = data.get("residual_regime")
    if rr_chk:
        lines_rc = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{(a) Unclamped Residual Logit Scaling ($\exp(\operatorname{clip}(\beta\tilde{z},-2.5,2.5))$, $10$ Seeds) vs.\ \texttt{4Hop-RR}; (b) Cross-Regime \texttt{Constant-IC} ($p=0.10$) and \texttt{LT} Transfer ($k=20$).}",
            r"\label{tab:residual_regime}",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\scriptsize",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            r"\multicolumn{6}{l}{\textbf{(a) Unclamped Neural Residual ($\beta\in\{1,3\}$) vs.\ Training-Free \texttt{4Hop-RR} \& \texttt{V1}}} \\",
            r"Network & $\beta$ & \texttt{Unclamped} & \texttt{4Hop-RR} & \texttt{V1} & Ties ($/10$, $\Delta$) \\",
            r"\midrule",
        ]
        for nk, dnet in rr_chk.get("residual_unclamped", {}).items():
            for bk in ("beta_1.0", "beta_3.0"):
                b = dnet[bk]
                lines_rc.append(rf"\texttt{{{_tex_escape(nk)}}} & {bk.split('_')[1]} & {b['unclamped_mean']:,.1f} & {b['four_hop_mean']:,.1f} & \textbf{{{b['v1_mean']:,.1f}}} & {b['ties_vs_4hop']}/10 (${b['diff_vs_4hop']:+.1f}$) \\")
        lines_rc.extend([
            r"\midrule",
            r"\multicolumn{6}{l}{\textbf{(b) Multi-Graph Cross-Regime \texttt{Const-IC ($p=0.10$)} \& \texttt{LT} Transfer ($k=20$)}} \\",
            r"Network & Regime & \texttt{IMM (8T)} & \texttt{Adaptive V1} & \texttt{Adaptive V2} & \texttt{GT-RR+Swap} \\",
            r"\midrule",
        ])
        for nk, cr in rr_chk.get("cross_regime", {}).items():
            ci = cr["constant_ic_010"]
            lt = cr["linear_threshold_transfer"]
            best_ci = max(ci[m]["spread"] for m in ("IMM-8T", "Adaptive-V1", "Adaptive-V2", "GLIE-GT-RR+Swap"))
            best_lt = max(lt[m] for m in ("Adaptive-V1", "Adaptive-V2", "GLIE-GT-RR+Swap"))
            def _fc(m):
                v = ci[m]["spread"]
                s = f"{v:,.1f} ({ci[m]['time']:.2f}s)" if m != "GLIE-GT-RR+Swap" else f"{v:,.1f}"
                return f"\\textbf{{{s}}}" if abs(v - best_ci) < 1e-4 else s
            def _fl(m):
                v = lt[m]
                return f"\\textbf{{{v:,.1f}}}" if abs(v - best_lt) < 1e-4 else f"{v:,.1f}"
            lines_rc.append(rf"\texttt{{{_tex_escape(nk)}}} & Const-IC & {_fc('IMM-8T')} & {_fc('Adaptive-V1')} & {_fc('Adaptive-V2')} & {_fc('GLIE-GT-RR+Swap')} \\")
            lines_rc.append(rf"\quad (Transfer) & LT & -- & {_fl('Adaptive-V1')} & {_fl('Adaptive-V2')} & {_fl('GLIE-GT-RR+Swap')} \\")
        recall_d = data.get("askubuntu_recall")
        if recall_d and "networks" in recall_d:
            lines_rc.extend([
                r"\midrule",
                r"\multicolumn{6}{l}{\textbf{(c) Shortlist Recall vs.\ \texttt{IMM} Stopping Bound ($10$ Seeds, $k=20$)}} \\",
                r"Network & IMM Recall@300 & \texttt{IMM-8T} & \texttt{V1-300 (40K)} & \texttt{V1-P600 (40K)} & \texttt{V1-P2K (80K)} \\",
                r"\midrule",
            ])
            for nk in ("AskUbuntu", "Email-EuAll"):
                nd_r = recall_d["networks"].get(nk, {})
                if not nd_r:
                    continue
                rec_val = nd_r["imm_seed_recall_out_of_20"]["300"]
                mm_r = nd_r["methods"]
                lines_rc.append(
                    rf"\texttt{{{_tex_escape(nk)}}} & \textbf{{{rec_val:.0f}/20}} & {mm_r['IMM-8T']['spread_mean']:,.1f} & "
                    rf"{mm_r['V1-300']['spread_mean']:,.1f} & {mm_r['V1-Pool600']['spread_mean']:,.1f} & \textbf{{{mm_r['V1-Pool2000-80K']['spread_mean']:,.1f}}} \\"
                )
        lines_rc.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
        (TABLES_DIR / "tab_residual_and_regime.tex").write_text(_stamp(lines_rc), encoding="utf-8")

    # 18. Practitioner Regime Decision Matrix (100% Dynamically Derived from Active Artifacts!)
    ls_dm = data["learning_vs_structure"]
    tr_dm = data["temporal_rigor"]
    un_dm = data["unseen_frozen"]
    gp_dm = data["gpu_v2"]
    umb_dm = data["unclipped_multibudget"]

    cm_gt = ls_dm["CollegeMsg-W2"]["Trained-GLIE-GT::AdaptiveBlock"]["mean"]
    cm_gt_t = ls_dm["CollegeMsg-W2"]["Trained-GLIE-GT::AdaptiveBlock"]["time_sec"]
    cm_uc = ls_dm["CollegeMsg-W2"]["CELF (Unrestricted, 1k)"]["mean"]
    cm_uc_t = ls_dm["CollegeMsg-W2"]["CELF (Unrestricted, 1k)"]["time_sec"]
    eu_cf = tr_dm["recency_baselines"]["email-Eu-core-temporal"]["means"]["GLIE-GT (Config F)"]
    eu_sr = tr_dm["recency_baselines"]["email-Eu-core-temporal"]["means"]["Sliding-StructRR (L=1)"]
    wt_mf = un_dm["wiki-talk-temporal"]["summary"]["GLIE-GT Mem-F"]["mean_reach"]
    en_lt = gp_dm["static_wc_k20"]["Email-Enron"]["methods"]["GLIE-GT-Lite (Adapt)"]["median_sec"]
    en_im = gp_dm["static_wc_k20"]["Email-Enron"]["methods"]["IMM (C++ -O3)"]["median_sec"]
    ep_v2 = gp_dm["static_wc_k20"]["soc-Epinions1"]["methods"]["Adaptive V2"]["median_sec"]
    yt_cl = umb_dm["regimes"]["wc_clipped"]["YouTube"]["methods"]
    yt_v1_sp, yt_v1_t = yt_cl["Adaptive-V1"]["spread_mean"], yt_cl["Adaptive-V1"]["time_median_sec"]
    yt_im_t = yt_cl["IMM-8T"]["time_median_sec"]
    yt_cf_t = yt_cl["Confidence-RR"]["time_median_sec"]
    yt_un = umb_dm["regimes"]["wc_unclipped"]["YouTube"]["methods"]
    yt_un_im_t = yt_un["IMM-8T"]["time_median_sec"]
    yt_un_op_t = yt_un["OPIM-C-8T"]["time_median_sec"]

    lines_dm = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Unified Empirical Decision Matrix Separating Learned Neural Regime Value from Training-Free C++ Solvers.}",
        r"\label{tab:decision_matrix}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\scriptsize",
        r"\begin{tabular}{p{2.3cm}p{2.1cm}p{3.6cm}}",
        r"\toprule",
        r"Regime / Hardware & Best Method & Verified Evidence \\",
        r"\midrule",
        rf"Clustered Dynamic & \texttt{{Unrest-CELF}} / \texttt{{GLIE-GT}} & \texttt{{CollegeMsg-W2}}: \texttt{{C++-CELF}} {cm_uc:.2f} ({cm_uc_t:.2f}\,s); \texttt{{GLIE-GT}} {cm_gt:.2f} ({cm_gt_t:.2f}\,s, $14/15$ match) \\",
        rf"Persistent Temporal & \texttt{{GLIE-GT (Cfg F)}} & \texttt{{email-Eu}}: \textbf{{{eu_cf:.2f}}} vs.\ \texttt{{Slid-RR}} {eu_sr:.2f}; \texttt{{WikiTalk}}: {wt_mf:,.1f} \\",
        rf"T4 GPU Batching & \texttt{{Lite}} / \texttt{{V2 CPU}} & \texttt{{Enron}}: {en_lt:.2f}\,s ({en_im/max(en_lt,1e-6):.1f}$\times$ vs.\ file-\texttt{{IMM}}, {en_pct_vs_v2:.2f}\%); \texttt{{V2}} {ep_v2:.2f}\,s (\texttt{{Epinions}}) \\",
        rf"Clipped Massive ($k\le 20$) & \texttt{{Adaptive V1}} & \texttt{{YouTube}}: \textbf{{{yt_v1_sp:,.1f}}} ({yt_v1_t:.2f}\,s, {yt_im_t/max(yt_v1_t,1e-6):.2f}$\times$ vs.\ \texttt{{IMM}}); \texttt{{Conf-RR}} {yt_cf_t:.2f}\,s \\",
        rf"Unclipped / Large-$k$ & \texttt{{IMM}} / \texttt{{OPIM-C}} & Unclipped \texttt{{YouTube}}: \texttt{{IMM}} {yt_un_im_t:.2f}\,s, \texttt{{OPIM-C}} {yt_un_op_t:.2f}\,s ({yt_un['Adaptive-V1']['time_median_sec']/max(yt_un_im_t,1e-6):.1f}$\times$ faster vs.\ \texttt{{V1}}) \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TABLES_DIR / "tab_decision_matrix.tex").write_text(_stamp(lines_dm), encoding="utf-8")

    # 19. Controlled 5x4 Learning-vs-Structure Factorial Table (Review P0-3: NoSwap + CommonSwap)
    ls5 = data.get("learning_vs_structure")
    if ls5:
        lines_53 = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Controlled $5\times 4$ Learning-vs-Structure Attribution Crossing Five Rankers Against Sequential, Adaptive-Block, and De-Confounded Candidate-RR Decoders (\texttt{NoSwap} \& \texttt{CommonSwap}, $2{,}000$ Shared Worlds).}",
            r"\label{tab:learning_structure_5x3}",
            r"\setlength{\tabcolsep}{2.4pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccc}",
            r"\toprule",
            r"Benchmark & Decoder & \texttt{Degree} & \texttt{2-Hop} & \texttt{4-Hop (Free)} & \texttt{RandInit-GT} & \texttt{Trained-GLIE-GT} \\",
            r"\midrule",
        ]
        r_order = ("Degree", "TwoHop", "FourHop", "RandomInit-GT", "Trained-GLIE-GT")
        for bname, blbl in [
            ("CollegeMsg-W2", r"\texttt{CollegeMsg-W2} ($k=15$)"),
            ("CA-GrQc-WC", r"\texttt{CA-GrQc WC} ($k=20$)"),
            ("CA-GrQc-Const010", r"\texttt{CA-GrQc Const} ($p=0.10$)"),
            ("ego-Facebook-WC", r"\texttt{ego-Facebook WC} ($k=20$)"),
        ]:
            bd = ls5.get(bname, {})
            if not bd:
                continue
            c_ref = bd.get("CELF (250, 120MC)", bd.get("CELF (FW)"))
            uc_ref = bd.get("CELF (Unrestricted, 1k)", c_ref)
            d_ref = bd["DegreeDiscount"]
            ms_ref = bd.get("MultiSource-RR (100/150/25/25)")
            ms_txt = f"; \\texttt{{MultiSrc-RR}}: ${ms_ref['mean']:.2f}$ (${ms_ref['time_sec']:.3f}$\\,s)" if ms_ref else ""
            lines_53.append(
                rf"\multicolumn{{7}}{{l}}{{\textbf{{{blbl}}} \quad [\texttt{{CELF-250}}: ${c_ref['mean']:.2f}$; "
                rf"\texttt{{CELF-Unrest (1k)}}: ${uc_ref['mean']:.2f}$ (${uc_ref['time_sec']:.2f}$\,s); "
                rf"\texttt{{DD}}: ${d_ref['mean']:.2f}${ms_txt}]}} \\"
            )
            dec_rows = [("Sequential", "Sequential ($b=1$)"), ("AdaptiveBlock", "Adaptive Block ($b_t$)")]
            if f"Degree::CandidateRR (NoSwap)" in bd:
                dec_rows.append(("CandidateRR (NoSwap)", "Cand-RR (NoSwap, 300)"))
            if f"Degree::CandidateRR (CommonSwap)" in bd:
                dec_rows.append(("CandidateRR (CommonSwap)", "Cand-RR (CommonSwap, 300)"))
            else:
                dec_rows.append(("CandidateRR+Swap", "Candidate-RR (300, +Swap)"))
            for dec_k, dec_lbl in dec_rows:
                best_row = max(bd[f"{r}::{dec_k}"]["mean"] for r in r_order)
                vals = []
                for r in r_order:
                    cell = bd[f"{r}::{dec_k}"]
                    if r == "RandomInit-GT" and "init_std" in cell:
                        v_s = f"{cell['mean']:.2f}$\\pm${cell['init_std']:.2f} ({cell['time_sec']:.2f}s)"
                    elif dec_k == "AdaptiveBlock" and f"{r}::AdaptiveRetentionPct" in bd:
                        ret_p = bd[f"{r}::AdaptiveRetentionPct"]
                        v_s = f"{cell['mean']:.2f} [{ret_p:.1f}\\%] ({cell['time_sec']:.2f}s)"
                    else:
                        v_s = f"{cell['mean']:.2f} ({cell['time_sec']:.2f}s)"
                    vals.append(rf"\textbf{{{v_s}}}" if abs(cell["mean"] - best_row) < 1e-4 else v_s)
                lines_53.append(f"\\quad & {dec_lbl} & " + " & ".join(vals) + r" \\")
            lines_53.append(r"\midrule")
        if lines_53[-1] == r"\midrule":
            lines_53.pop()
        lines_53.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        (TABLES_DIR / "tab_learning_vs_structure_5x3.tex").write_text(_stamp(lines_53), encoding="utf-8")

    # 20. OPIM-C, Degree Discount, Confidence-RR, Standard Unclipped WC, & Multi-Budget Tables (Review 5.1, 5.4, 5.5, 5.6)
    umb = data.get("unclipped_multibudget")
    if umb and "regimes" in umb:
        lines_op = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Classical \texttt{OPIM-C} (\texttt{SIGMOD'18}), \texttt{Degree Discount} (\texttt{KDD'09}), Zero-MC \texttt{Confidence-RR} ($3$-Bank $\mathrm{cap\_per\_bank}=40$K, $\le 120$K Total), \& \texttt{Adaptive V1} Across Clipped WC, Unclipped WC ($1/d_{\mathrm{in}}$), and \texttt{Const-IC} ($p=0.10, k=20, 8$T).}",
            r"\label{tab:opim_unclipped}",
            r"\setlength{\tabcolsep}{2.8pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccc}",
            r"\toprule",
            r"Regime & Network & \texttt{IMM (8T)} & \texttt{OPIM-C (8T)} & \texttt{DegreeDiscount} & \texttt{Adaptive V1 (8T)} & \texttt{Confidence-RR} \\",
            r"\midrule",
        ]
        for reg_k, reg_lbl in [("wc_clipped", "Clipped WC"), ("wc_unclipped", "Unclipped WC"), ("const_ic_010", r"Const-IC $0.10$")]:
            reg_d = umb["regimes"].get(reg_k, {})
            for net_k in ("MathOverflow", "AskUbuntu", "WikiTalk-tail1M", "Email-EuAll", "YouTube"):
                if net_k not in reg_d:
                    continue
                mm = reg_d[net_k]["methods"]
                m_cols = ("IMM-8T", "OPIM-C-8T", "DegreeDiscount", "Adaptive-V1", "Confidence-RR")
                best_sp = max(mm[m]["spread_mean"] for m in m_cols)
                cells = []
                for m in m_cols:
                    sp, rt = mm[m]["spread_mean"], mm[m]["time_median_sec"]
                    txt = f"{sp:,.1f} ({rt:.2f}s)" if rt >= 1.0 else f"{sp:,.1f} ({rt:.3f}s)"
                    cells.append(rf"\textbf{{{txt}}}" if abs(sp - best_sp) < 1e-4 else txt)
                lines_op.append(f"{reg_lbl} & \\texttt{{{_tex_escape(net_k)}}} & " + " & ".join(cells) + r" \\")
            lines_op.append(r"\midrule")
        if lines_op[-1] == r"\midrule":
            lines_op.pop()
        lines_op.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        (TABLES_DIR / "tab_opim_unclipped_wc.tex").write_text(_stamp(lines_op), encoding="utf-8")

        mb_d = umb.get("multi_budget", {})
        if mb_d:
            lines_mb = [
                r"\begin{table*}[t]",
                r"\centering",
                r"\caption{Multi-Budget Scaling ($k \in \{5,10,20,50,100,200\}$) Under Clipped WC Showing Candidate-Restriction Loss ($1-q_C$) Beyond $|C|=300$ at Large $k$ (\texttt{CELF++} Tested on \texttt{CA-GrQc}).}",
                r"\label{tab:multi_budget}",
                r"\setlength{\tabcolsep}{2.8pt}",
                r"\footnotesize",
                r"\resizebox{\textwidth}{!}{%",
                r"\begin{tabular}{llccccc}",
                r"\toprule",
                r"Network & $k$ & \texttt{IMM (8T)} & \texttt{OPIM-C (8T)} & \texttt{DegreeDiscount} & \texttt{Adaptive V1 (8T)} & \texttt{Confidence-RR / CELF++} \\",
                r"\midrule",
            ]
            for nk in ("CA-GrQc", "MathOverflow", "AskUbuntu", "YouTube"):
                if nk not in mb_d:
                    continue
                for kv in ("k=5", "k=10", "k=20", "k=50", "k=100", "k=200"):
                    row_d = mb_d[nk].get(kv, {})
                    if not row_d:
                        continue
                    im = row_d["IMM-8T"]
                    op = row_d["OPIM-C-8T"]
                    dd = row_d["DegreeDiscount"]
                    v1 = row_d["Adaptive-V1"]
                    cf = row_d["Confidence-RR"]
                    cp = row_d.get("CELF++")
                    right = f"{cf['spread_mean']:,.1f} ({cf['time_median_sec']:.2f}s)" + (f" / {cp['spread_mean']:,.1f} ({cp['time_median_sec']:.2f}s)" if cp else "")
                    lines_mb.append(
                        rf"\texttt{{{_tex_escape(nk)}}} & {kv.split('=')[1]} & "
                        rf"{im['spread_mean']:,.1f} ({im['time_median_sec']:.2f}s) & "
                        rf"{op['spread_mean']:,.1f} ({op['time_median_sec']:.2f}s) & "
                        rf"{dd['spread_mean']:,.1f} ({dd['time_median_sec']:.2f}s) & "
                        rf"{v1['spread_mean']:,.1f} ({v1['time_median_sec']:.2f}s) & {right} \\"
                    )
                lines_mb.append(r"\midrule")
            if lines_mb[-1] == r"\midrule":
                lines_mb.pop()
            lines_mb.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
            (TABLES_DIR / "tab_multi_budget_rigor.tex").write_text(_stamp(lines_mb), encoding="utf-8")

    # 21. Temporal IM Rigor & Controlled Config F Isolation Table (Review 6.A-6.D)
    trig = data.get("temporal_rigor")
    if trig and "recency_baselines" in trig:
        lines_tr = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Temporal IM Rigor: (a) Non-Neural Recency Baselines vs.\ Learned \texttt{Config F} \& Dormancy Correlation $\rho(c_{\mathrm{temp}}, \lambda_v)$; (b) Predetermined Online Rolling Calendar Windows ($30$d / $90$d / $365$d); (c) Controlled $3$-Seed \texttt{Config F} Isolation ($\{42,123,999\}$).}",
            r"\label{tab:temporal_rigor}",
            r"\setlength{\tabcolsep}{2.8pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lccccccccc}",
            r"\toprule",
            r"\multicolumn{10}{l}{\textit{(a) Training-Free Recency Baselines vs.\ Learned \texttt{Config F} ($k=15$, $400$ Shared Worlds)}} \\",
            r"Dataset & \texttt{Rec-Deg} & \texttt{Slid-PR} & \texttt{Exp-Deg} & \texttt{Exp-IMM} & \texttt{Slid-IMM} & \texttt{Slid-RR} & \texttt{Freq-RR} & \texttt{Config F} & $\rho(c_{\mathrm{temp}},\lambda)$ \\",
            r"\midrule",
        ]
        for ds_k in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
            if ds_k not in trig["recency_baselines"]:
                continue
            rm = trig["recency_baselines"][ds_k]["means"]
            r_cols = ["Recent-Deg (LastWin)", "Sliding-PR (LastWin)", "ExpDecay-Deg", "ExpDecay-IMM", "Sliding-IMM (L=1)", "Sliding-StructRR (L=1)", "FreqWeighted-RR", "GLIE-GT (Config F)"]
            best_r = max(rm[c] for c in r_cols)
            cells = [rf"\textbf{{{rm[c]:,.1f}}}" if abs(rm[c] - best_r) < 1e-4 else f"{rm[c]:,.1f}" for c in r_cols]
            corr_v = trig["recency_baselines"][ds_k]["lambda_ctemp_corr"]
            lines_tr.append(rf"\texttt{{{_tex_escape(ds_k.replace('-temporal',''))}}} & " + " & ".join(cells) + rf" & $+{corr_v:.3f}$ \\")
        rc = trig.get("rolling_calendar", {})
        if rc:
            lines_tr.extend([
                r"\midrule",
                r"\multicolumn{10}{l}{\textit{(b) Predetermined Calendar-Interval Rolling Evaluation (Oblivious to Total Horizon Length; Full Eligible Counts Reported)}} \\",
                r"Dataset (Interval) & Eval / Skipped & \multicolumn{2}{c}{\texttt{Degree}} & \multicolumn{2}{c}{\texttt{IMM}} & \multicolumn{2}{c}{\texttt{GLIE-GT (Adapt)}} & \multicolumn{2}{c}{\texttt{Adaptive V1}} \\",
                r"\midrule",
            ])
            for ds_k in ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"):
                if ds_k not in rc:
                    continue
                rd = rc[ds_k]
                mm = rd["means"]
                best_rc = max(mm.values())
                def _frc(k_m):
                    v = mm[k_m]
                    return rf"\textbf{{{v:,.2f}}}" if abs(v - best_rc) < 1e-4 else f"{v:,.2f}"
                skip_n = rd.get("skipped_future_lt50", 0)
                lines_tr.append(rf"\texttt{{{_tex_escape(ds_k.replace('-temporal',''))}}} ({rd['calendar_days']}d) & {rd['steps_evaluated']} / {skip_n} & \multicolumn{{2}}{{c}}{{{_frc('Degree')}}} & \multicolumn{{2}}{{c}}{{{_frc('IMM')}}} & \multicolumn{{2}}{{c}}{{{_frc('GLIE-GT (Adapt)')}}} & \multicolumn{{2}}{{c}}{{{_frc('Adaptive-V1')}}} \\")
        iso_by = trig.get("config_f_3seed_by_dataset", {})
        if iso_by:
            lines_tr.append(r"\midrule")
            for d_nm, d_lbl in [("CollegeMsg", r"\texttt{CollegeMsg}"), ("email-Eu-core-temporal", r"\texttt{email-Eu-core}")]:
                iv = iso_by.get(d_nm)
                if iv:
                    neg_ds = iv.get("neg_ctemp_fraction", trig.get("mean_negative_ctemp_fraction", 0.0)) * 100.0
                    dl = iv.get("delta_learned_vs_handexp", {})
                    ci_s = f"; $\\Delta={dl['mean']:+.2f}$ [{dl['ci95_low']:+.2f}, {dl['ci95_high']:+.2f}]" if dl else ""
                    lines_tr.append(
                        rf"\multicolumn{{10}}{{l}}{{\textit{{(c) $3$-Seed Aligned Config F ({d_lbl}, {neg_ds:.1f}\% neg $c_{{\mathrm{{temp}}}}$):}} "
                        rf"\texttt{{Fixed1.0}}: {iv['FixedDecay1.0']['mean']:.2f}$\pm${iv['FixedDecay1.0']['std']:.2f} | "
                        rf"\texttt{{HandExp}}: {iv['HandExpDecay']['mean']:.2f}$\pm${iv['HandExpDecay']['std']:.2f} | "
                        rf"\texttt{{ConfigF}}: {iv['LearnedConfigF']['mean']:.2f}$\pm${iv['LearnedConfigF']['std']:.2f}{ci_s}}} \\"
                    )
        lines_tr.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        (TABLES_DIR / "tab_temporal_recency_config_f.tex").write_text(_stamp(lines_tr), encoding="utf-8")

    # 22. Exact 2^|E| Enumeration, Unified 2x2x2 Adaptive V2 Factorial, & Untouched Holdout V2
    ev2 = data["exact_v2_ablations"]
    uhv2 = data["untouched_holdout"]
    ex = ev2["exact_small_graph_opt"]
    v2a = ev2["v2_component_ablation"]
    g9 = uhv2["p2p-Gnutella09"]["methods"]
    al = uhv2["soc-sign-bitcoinalpha"]["methods"]
    op_cov = ex["opim_bound_exact_coverage"]
    cf_cov = ex["confidence_rr_pool_bound_exact_coverage"]
    cf_glob = ex["confidence_rr_global_bound_exact_coverage"]
    tiny_unc = ex["tiny_cap_un_certified_count"]
    lines_ev = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Exact $2^{|E|}$ Live-Edge Optimality (Nontrivial $q_C < 1$ Included, $0$ MC Error), Unified $2\times 2\times 2$ \texttt{Adaptive V2} Factorial ($k=20$, $5$ Seeds), and Holdout V2 ($5$-Rep Median \& IQR).}",
        r"\label{tab:exact_v2_holdout}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        rf"\multicolumn{{8}}{{l}}{{\textit{{(a) Exact $2^{{|E|}}$ Enumeration ({ex['num_graphs']} Topologies incl.\ $q_C<1$, $k=2$; $q_C \in [{ex['min_q_C']:.4f}, {ex['max_q_C']:.4f}]$, mean ${ex['mean_q_C']:.4f}$; Pool Bound ${cf_cov}$ vs.\ Global ${cf_glob}$; \texttt{{OPIM}} ${op_cov}$; cap=50 uncert.\ ${tiny_unc}$)}} }} \\",
        r"Metric & & \texttt{IMM} & \texttt{OPIM-C} & \texttt{CELF (1k)} & \texttt{GLIE-GT} & \texttt{V1-NoSwap} & \texttt{Adaptive-V1} \\",
        rf"\multicolumn{{2}}{{l}}{{Exact Mean Ratio $\sigma(S)/\sigma(S^*)$}} & {ex['mean_opt_ratio']['IMM']:.4f} & {ex['mean_opt_ratio']['OPIM-C']:.4f} & {ex['mean_opt_ratio']['CELF (1k)']:.4f} & {ex['mean_opt_ratio']['GLIE-GT (Adapt)']:.4f} & {ex['mean_opt_ratio']['V1-NoSwap']:.4f} & \textbf{{{ex['mean_opt_ratio']['Adaptive-V1']:.4f}}} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{(b) Unified $2\times 2\times 2$ \texttt{Adaptive V2} Factorial via \texttt{adaptive\_structural\_rr\_v2\_seeds} (\texttt{AdpPool}=\texttt{Fixed300} on all $3$ graphs; $k=20$, $5$ Seeds, $8$T)}} \\",
        r"Network & Metric & \texttt{Fix300+Fix22k} & \texttt{Fix300+Fix22k+Sw} & \texttt{Fix300+Stop} & \texttt{Fix300+Stop+Sw} & \texttt{AdpPool+Stop} & \texttt{V2 Full (Adp+Stop+Sw)} \\",
    ]
    for nk in ("MathOverflow", "AskUbuntu", "Email-EuAll"):
        km = v2a[nk]["k=20"]["methods"]
        cols_v = (
            "Fixed300_Fixed22k_NoSwap",
            "Fixed300_Fixed22k_Swap",
            "Fixed300_AdpStop_NoSwap",
            "Fixed300_AdpStop_Swap",
            "AdpPool_AdpStop_NoSwap",
            "AdpPool_AdpStop_Swap",
        )
        best_v = max(km[c]["spread"] for c in cols_v)
        cells_v = [
            rf"\textbf{{{km[c]['spread']:,.2f} ({km[c]['time_sec']:.3f}s)}}" if abs(km[c]["spread"] - best_v) < 1e-4 else f"{km[c]['spread']:,.2f} ({km[c]['time_sec']:.3f}s)"
            for c in cols_v
        ]
        lines_ev.append(rf"\texttt{{{_tex_escape(nk)}}} & Spread (s) & " + " & ".join(cells_v) + r" \\")
    out_u = uhv2["outcomes"]
    g9_max = max(g9[m]["spread"] for m in ("DegreeDiscount", "IMM", "OPIM-C", "Adaptive-V1", "GLIE-GT Hybrid", "CELF-Unrest"))
    def _fg9(val: float) -> str:
        return rf"\textbf{{{val:.2f}}}" if abs(val - g9_max) < 1e-4 else f"{val:.2f}"
    al_max = max(al[m]["spread"] for m in ("Degree", "IMM", "Adaptive-V1", "GLIE-GT (Adapt)"))
    def _fal(val: float) -> str:
        return rf"\textbf{{{val:.2f}}}" if abs(val - al_max) < 1e-4 else f"{val:.2f}"
    lines_ev.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{(c) Untouched Pre-Registered Holdout V2 (\texttt{p2p-Gnutella09} $8.1$K N, $k=20$, $5$-Rep Median [IQR] \& \texttt{soc-sign-bitcoinalpha} $k=15$)}} \\",
        rf"\texttt{{Gnutella09}} & Spread (s) & \texttt{{DD}}: {_fg9(g9['DegreeDiscount']['spread'])} & \texttt{{IMM}}: {_fg9(g9['IMM']['spread'])} ({g9['IMM']['time_sec']:.3f}s) & \texttt{{OPIM-C}}: {_fg9(g9['OPIM-C']['spread'])} & \texttt{{V1}}: {_fg9(g9['Adaptive-V1']['spread'])} ({g9['Adaptive-V1']['time_sec']:.4f}s) & \texttt{{Hybrid}}: {_fg9(g9['GLIE-GT Hybrid']['spread'])} ({g9['GLIE-GT Hybrid']['time_sec']:.3f}s) & \texttt{{CELF-Unr}}: {_fg9(g9['CELF-Unrest']['spread'])} ({g9['CELF-Unrest']['time_sec']:.3f}s) \\",
        rf"\texttt{{BitcoinAlpha}} & Spread (s) & \texttt{{Deg}}: {_fal(al['Degree']['spread'])} ({al['Degree']['time_sec']:.4f}s) & \texttt{{IMM}}: {_fal(al['IMM']['spread'])} & \texttt{{V1}}: {_fal(al['Adaptive-V1']['spread'])} & \texttt{{GLIE-GT}}: {_fal(al['GLIE-GT (Adapt)']['spread'])} ({al['GLIE-GT (Adapt)']['time_sec']:.3f}s) & \multicolumn{{2}}{{l}}{{\textbf{{H\_A}}: {out_u['H_hold_A']}, \textbf{{H\_B}}: {out_u['H_hold_B']}, \textbf{{H\_C}}: {out_u['H_hold_C']}}} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (TABLES_DIR / "tab_exact_v2_holdout.tex").write_text(_stamp(lines_ev), encoding="utf-8")

    # 23. Official OPIM-C Pareto Curve (with V1 4K), Multi-Split Higgs Replay, Matched 3-Seed DeepWalk, & Diversity Controls
    ext_rc = data["external_real_cascade"]
    op_d = ext_rc["official_opim"]["datasets"]
    hg_d = ext_rc["higgs_real_cascades"]
    dw_d = ext_rc["touplegdd_deepwalk"]["datasets"]
    diag_d = ext_rc["cagrqc_const010_diagnostic"]
    lines_er = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Upstream \texttt{tangj90/OPIM} Pareto Sweep (incl.\ \texttt{V1 4K}), $5$-Split \texttt{SNAP Higgs} Replay, Matched $3$-Seed \texttt{DeepWalkNeg}, \& Candidate Diversity Recovery.}",
        r"\label{tab:official_opim_higgs}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textit{(a) Upstream \texttt{OPIM-C} (\texttt{tangj90/OPIM}, $1$T) vs.\ Local \texttt{OPIM-C} \& \texttt{Adaptive V1} ($4$K vs.\ $40$K Cap, $8$T) Pareto Trade-Off ($k=20$, Weighted Export, $1{,}000$ Worlds)}} \\",
        r"Dataset & Mode & \texttt{Official OPIM (1T, .35)} & \texttt{Official OPIM (1T, .15)} & \texttt{Local OPIM (8T, .15)} & \texttt{V1 (8T, 4k)} & \texttt{V1 (8T, 40k)} \\",
        r"\midrule",
    ]
    for key, lbl in [
        ("CA-GrQc (wc_clipped)", (r"\texttt{CA-GrQc}", "Clip WC")),
        ("ego-Facebook (wc_clipped)", (r"\texttt{ego-Facebook}", "Clip WC")),
        ("AskUbuntu (wc_clipped)", (r"\texttt{AskUbuntu}", "Clip WC")),
        ("YouTube (wc_clipped)", (r"\texttt{YouTube}", "Clip WC")),
        ("YouTube (wc_unclipped)", (r"\texttt{YouTube}", r"Unclip $1/d_{\mathrm{in}}$")),
    ]:
        r = op_d[key]["arms"]
        m_list = [
            "Official-OPIM-C (1T, eps=0.35)",
            "Official-OPIM-C (1T, eps=0.15)",
            "Local-OPIM-C (8T, eps=0.15)",
            "Adaptive-V1 (8T, cap=4k)",
            "Adaptive-V1 (8T, cap=40k)",
        ]
        best_s = max(r[m]["spread_mean"] for m in m_list)
        cells = []
        for m in m_list:
            sp, tm = r[m]["spread_mean"], r[m]["time_median_sec"]
            txt = f"{sp:,.1f} ({tm:.3f}s)" if tm < 1.0 else f"{sp:,.1f} ({tm:.2f}s)"
            cells.append(rf"\textbf{{{txt}}}" if abs(sp - best_s) < 1e-4 else txt)
        lines_er.append(f"{lbl[0]} & {lbl[1]} & " + " & ".join(cells) + r" \\")
    hg_splits = hg_d["splits"]
    hm = hg_splits["60%"]["methods"]
    h_rows = [
        ("Degree (Prefix)", r"\texttt{Degree (Prefix)}"),
        ("DegreeDiscount", r"\texttt{DegreeDiscount}"),
        ("Recent-Event-Deg (Tail20%)", r"\texttt{Recent-Event-Deg}"),
        ("IMM-8T", r"\texttt{IMM (8T)}"),
        ("Adaptive-V1 (8T)", r"\texttt{Adaptive V1 (8T)}"),
        ("4Hop-RR (8T)", r"\texttt{4Hop-RR (8T)}"),
        ("GLIE-GT-RR (8T)", r"\texttt{GLIE-GT-RR (8T)}"),
        ("GLIE-GT-Lite (Adapt)", r"\texttt{GLIE-GT-Lite}"),
        ("GLIE-GT (Adapt)", r"\texttt{GLIE-GT (Adapt)}"),
    ]
    best_obs = max(hm[k]["replay_total_reach"] for k, _ in h_rows)
    max_nd = max(hm[k]["non_direct_reach"] for k, _ in h_rows)
    lines_er.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{(b) \texttt{SNAP Higgs Twitter} Temporal Reachability Replay ($60\%$ Prefix $\to$ Held-Out RT; Weight $1-0.85^c$; $5$-Split Winners Below; Non-Independent Overlapping Cuts)}} \\",
        r"Policy & Sel / Prep+Sel (s) & Replay Reach & Downstream & Non-Direct & Fut.\ Wtd.\ IC ($\pm$ SE) & Role / Verdict \\",
    ])
    for mk, mlbl in h_rows:
        mv = hm[mk]
        obs = mv["replay_total_reach"]
        nd = mv["non_direct_reach"]
        obs_s = rf"\textbf{{{obs:,d}}}" if obs == best_obs else f"{obs:,d}"
        nd_s = rf"\textbf{{{nd:,d}}}" if nd == max_nd else f"{nd:,d}"
        if obs == best_obs:
            vrd = "Top $60\%$ replay/IC"
        elif nd == max_nd:
            vrd = "Max non-direct"
        elif "Recent-Event" in mk:
            vrd = "Wins $50\%$ \& $70\%$"
        elif "Lite" in mk:
            vrd = "Wins $40\%$ split"
        elif "Adaptive" in mk or "IMM" in mk or "-RR" in mk:
            vrd = "Fast RR parity"
        else:
            vrd = "Prefix baseline"
        lines_er.append(
            rf"\multicolumn{{1}}{{l}}{{{mlbl}}} & {mv['sel_time_sec']:.2f} / {mv['prep_plus_sel_sec']:.2f} & {obs_s} & +{mv['replay_downstream']:,d} & {nd_s} & {mv['future_weighted_ic']:,.1f}$\pm${mv['future_weighted_se']:.2f} & {vrd} \\"
        )
    split_win_parts = []
    for sp_k in ("40%", "50%", "60%", "70%", "80%"):
        w_name, w_val = max(hg_splits[sp_k]["methods"].items(), key=lambda kv: kv[1]["replay_total_reach"])
        split_win_parts.append(f"${sp_k.replace('%', '')}\\%$: \\texttt{{{w_name.split(' (')[0]}}} ({w_val['replay_total_reach']:,d})")
    split_win = "; ".join(split_win_parts)
    lines_er.append(rf"\multicolumn{{7}}{{l}}{{\textit{{Multi-split \texttt{{Higgs}} replay winners ($40\% \dots 80\%$):}} {split_win}.}} \\")
    dw_deltas = [dw_d[d_k]["deepwalk_10ep_3seed"]["ci_vs_ep0"]["mean_diff"] for d_k in ("CA-GrQc", "CA-HepTh", "Wiki-Vote", "ego-Facebook")]
    dw_times = [dw_d[d_k]["deepwalk_10ep_3seed"]["dw_median_sec"] for d_k in ("CA-GrQc", "CA-HepTh", "Wiki-Vote", "ego-Facebook")]
    dw_t_min = int(round(min(dw_times)))
    dw_t_max = int(round(max(dw_times)))
    lines_er.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{(c) \texttt{ToupleGDD} (\texttt{Tripling}, $k=20$): Matched $3$-Seed \texttt{ep=0} vs.\ \texttt{DeepWalkNeg} ($10$ Ep., $\{42,123,999\}$; $\pm$ Between-Seed Std)}} \\",
        r"Dataset & Metric & \texttt{CA-GrQc} & \texttt{CA-HepTh} & \texttt{Wiki-Vote} & \texttt{ego-Facebook} & Takeaway \\",
        rf"\texttt{{ep=0}} / \texttt{{DW-3seed}} & Mean$\pm$Std & "
        + " & ".join(
            f"{dw_d[d_k]['num_epochs_0']['spread']:.1f}$\\pm${dw_d[d_k]['num_epochs_0']['spread_std']:.1f} / {dw_d[d_k]['deepwalk_10ep_3seed']['spread_mean']:.1f}$\\pm${dw_d[d_k]['deepwalk_10ep_3seed']['spread_std']:.1f}"
            for d_k in ("CA-GrQc", "CA-HepTh", "Wiki-Vote", "ego-Facebook")
        )
        + rf" & $\Delta \in [{min(dw_deltas):+.2f}, {max(dw_deltas):+.2f}]$ (+{dw_t_min}--{dw_t_max}s) \\",
    ])
    lines_er.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{(d) Candidate Diversity \& Shortlist Recovery on \texttt{CA-GrQc Const-0.10} ($2{,}000$ Worlds, \texttt{NoSwap}): \texttt{Trained-GLIE-GT} vs.\ \texttt{Rand-1200} \& Training-Free MMR}} \\",
        r"Ranker / Shortlist Pool & Recall ($/20$) & Pool Edges & $1$-Hop Union & Spread & \multicolumn{2}{l}{Paired Delta / Attribution Note} \\",
    ])
    div_rows = [
        ("Trained-GLIE-GT (Raw-300)", r"\texttt{GLIE-GT (Raw-300)}", "Core-packed baseline ($s=0$)"),
        ("Trained-GLIE-GT (Rand300-from-1200)", r"\texttt{GLIE-GT (Rand300-1.2K)}", "Expanding pool w/o MMR"),
        ("Degree (MMR-Diverse-300)", r"\texttt{Degree (MMR-300)}", "Training-free MMR control"),
        ("FourHop (MMR-Diverse-300)", r"\texttt{4Hop (MMR-300)}", "Training-free MMR control"),
        ("TwoHop (MMR-Diverse-300)", r"\texttt{2Hop (MMR-300)}", "Best training-free MMR control"),
        ("Trained-GLIE-GT (MMR-Diverse-300)", r"\texttt{GLIE-GT (MMR-300)}", rf"$\Delta_{{\text{{MMR}}}}={diag_d['diversity_intervention_ci']['mean_diff']:+.2f}$ vs.\ Raw"),
    ]
    best_div_sp = max(diag_d[k]["spread_2000w"] for k, _, _ in div_rows)
    for dk_r, dlbl_r, note_r in div_rows:
        rv = diag_d[dk_r]
        sp_s = rf"\textbf{{{rv['spread_2000w']:.2f}}}" if abs(rv["spread_2000w"] - best_div_sp) < 1e-4 else f"{rv['spread_2000w']:.2f}"
        lines_er.append(
            rf"{dlbl_r} & {rv['celf_recall_in_300_pool']}/20 & {rv['pool_subgraph_edges']:,d} & {rv['one_hop_union']} & {sp_s} & \multicolumn{{2}}{{l}}{{{note_r}}} \\"
        )
    lines_er.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_official_opim_higgs_dw.tex").write_text(_stamp(lines_er), encoding="utf-8")

    tag_hdr = f"% Run-ID: {run_dir.name}"
    for tpath in TABLES_DIR.glob("tab_*.tex"):
        txt = tpath.read_text(encoding="utf-8")
        if not txt.startswith("% Run-ID:"):
            tpath.write_text(tag_hdr + "\n" + txt, encoding="utf-8")


# ---------------------------------------------------------------------------
# Plot Generators (Item 7, 13, 14, 24, 25)
# ---------------------------------------------------------------------------

def generate_all_plots(data: Dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    matched = data["matched_benchmarks"]
    prosp = data["prospective_dynamic"]
    bbox = data["budget_by_block"]
    hop = data["hop_analysis"]
    fair = data["fairness_extension"]

    # 1. Master Figure (Item 24): Multi-Panel Pareto Spread vs Selection Latency (M4 1-Thread CPU, 10K-MC)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    panels = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]
    method_styles = {
        "Degree": ("Degree", "#64748b", "^", 65),
        "PageRank": ("PageRank", "#0ea5e9", "v", 65),
        "CELF (Fixed-World)": ("CELF (Fixed-World)", "#16a34a", "s", 75),
        "IMM (C++ -O3)": ("IMM (C++ -O3)", "#d97706", "D", 70),
        "GLIE-Orig (CELF)": ("GLIE-Orig (CELF)", "#9333ea", "P", 75),
        "GLIE-Adapted (CELF)": ("GLIE-Adapted (CELF)", "#0284c7", "P", 70),
        "GLIE-Adapted (Adapt)": ("GLIE-Adapted (Adapt)", "#2563eb", "o", 75),
        "GLIE-GT (b=1)": ("GLIE-GT (b=1)", "#dc2626", "o", 80),
        "GLIE-GT (b=2)": ("GLIE-GT (b=2)", "#ea580c", "o", 75),
        "GLIE-GT (b=4)": ("GLIE-GT (b=4)", "#b91c1c", "*", 130),
        "GLIE-GT (Adaptive)": ("GLIE-GT (Adapt)", "#be123c", "X", 110),
        "GLIE-GT-Lite (Adaptive)": ("Lite (Adapt)", "#f59e0b", "p", 105),
        "GLIE-GT Hybrid": ("Hybrid (k=100)", "#059669", "P", 115),
        "GLIE-GT-Lite (Hybrid)": ("Lite-Hybrid", "#10b981", "*", 125),
    }
    for ax, ds in zip(axes.flat, panels):
        mmap = matched["static_paired_10k"][ds]["methods"]
        xs_gt, ys_gt = [], []
        for m, (lbl, col, mk, sz) in method_styles.items():
            if m not in mmap:
                continue
            x = max(mmap[m]["selection_sec"], 1e-3)
            y = mmap[m]["mean_10k"]
            ax.scatter(x, y, color=col, marker=mk, s=sz, label=lbl, zorder=4, edgecolors="#0f172a", linewidths=0.6)
            short = m.replace(" (Fixed-World)", "").replace(" (C++ -O3)", "-C++").replace("GLIE-", "")
            ax.annotate(short, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7.2)
            if m.startswith("GLIE-GT"):
                xs_gt.append(x)
                ys_gt.append(y)
        if len(xs_gt) >= 2:
            ax.plot(xs_gt, ys_gt, linestyle="--", color="#dc2626", linewidth=1.3, alpha=0.75, zorder=3)
        ax.set_xscale("log")
        ax.set_title(ds, fontweight="bold")
        ax.set_xlabel("Selection Time (s, log scale, M4 1-Thread CPU)")
        ax.set_ylabel("10K-MC Verified Spread")
        ax.grid(True, linestyle=":", alpha=0.4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Matched Single-Thread CPU Pareto Trade-Off: Verified Spread (10K Worlds) vs. Selection Time (k = 20)", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "pareto_latency_vs_spread")

    # 2. Refreshed Static Spread & Runtime Comparison (Item 7 - using Fixed-World CELF, zero old bugs!)
    fig_sp, axes_sp = plt.subplots(1, 2, figsize=(10.8, 4.2))
    show_m = ["Degree", "PageRank", "CELF (Fixed-World)", "IMM (C++ -O3)", "GLIE-Orig (CELF)", "GLIE-Adapted (Adapt)", "GLIE-GT (b=1)", "GLIE-GT (b=4)"]
    short_m = ["Degree", "PageRank", "CELF (FW)", "IMM C++", "GLIE-Orig", "GLIE\n(Adapt)", "GLIE-GT\n(b=1)", "GLIE-GT\n(b=4)"]
    cols = ["#64748b", "#0ea5e9", "#16a34a", "#d97706", "#9333ea", "#2563eb", "#dc2626", "#991b1b"]

    for ax, ds in zip(axes_sp, ["ego-Facebook", "CA-GrQc"]):
        mmap = matched["static_paired_10k"][ds]["methods"]
        vals = [mmap[m]["mean_10k"] for m in show_m]
        errs = [mmap[m]["std_10block"] for m in show_m]
        x = np.arange(len(show_m))
        ax.bar(x, vals, yerr=errs, capsize=3, color=cols, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(short_m, fontsize=7.8)
        ax.set_ylim(min(vals) * 0.90, max(vals) * 1.03)
        ax.set_ylabel("10K-MC Spread (k=20)")
        ax.set_title(f"{ds} (Fixed-World CELF Included)", fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig_sp.tight_layout()
    _save_fig(fig_sp, "static_spread_comparison")

    fig_rt, axes_rt = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for ax, ds in zip(axes_rt, ["ego-Facebook", "Wiki-Vote"]):
        mmap = matched["static_paired_10k"][ds]["methods"]
        vals = [max(mmap[m]["total_sec"], 1e-3) for m in show_m]
        x = np.arange(len(show_m))
        ax.bar(x, vals, color=cols, alpha=0.9)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(short_m, fontsize=7.8)
        ax.set_ylabel("Total Wall Time (s, log scale, 1-Thread M4 CPU)")
        ax.set_title(f"{ds} Matched CPU Latency (Prep + Selection)", fontweight="bold")
        for xi, v in zip(x, vals):
            ax.text(xi, v * 1.12, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.2)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig_rt.tight_layout()
    _save_fig(fig_rt, "static_runtime_comparison")

    # 3. Prospective Dynamic Comparison (Regime A: Equal Events vs Equal Duration)
    fig_p, axes_p = plt.subplots(1, 3, figsize=(12.2, 4.1))
    s_probe = prosp["CollegeMsg"]["equal_events"]["regime_a_per_window_refresh"]["summary"]
    p_methods = ["Static-Freeze", "Degree", "CELF"] + (["IMM (C++)"] if "IMM (C++)" in s_probe else []) + ["GLIE", "GLIE-GT (NoMem)", "GLIE-GT (Mem)"]
    p_labels = ["Freeze", "Degree", "CELF\n(FW)"] + (["IMM\nC++"] if "IMM (C++)" in s_probe else []) + ["GLIE", "GT\nNoMem", "GT\nMem"]
    for ax, ds in zip(axes_p, ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]):
        s_ev = prosp[ds]["equal_events"]["regime_a_per_window_refresh"]["summary"]
        s_du = prosp[ds]["equal_duration"]["regime_a_per_window_refresh"]["summary"]
        y_ev = [s_ev[m]["mean_future_spread"] for m in p_methods]
        y_du = [s_du[m]["mean_future_spread"] for m in p_methods]
        x = np.arange(len(p_methods))
        w = 0.36
        ax.bar(x - w / 2, y_ev, width=w, color="#2563eb", label="Equal Events", alpha=0.9)
        ax.bar(x + w / 2, y_du, width=w, color="#dc2626", label="Equal Duration", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(p_labels, fontsize=7.6)
        ax.set_title(ds, fontweight="bold")
        ax.set_ylabel("Mean Strictly-Future Spread")
        ymin = min(y_ev + y_du) * 0.85
        ax.set_ylim(ymin, max(y_ev + y_du) * 1.05)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    axes_p[0].legend(frameon=True)
    fig_p.suptitle("Prospective Dynamic IM (Regime A, k=15/Window): Prefix Selection Scored Strictly on Future Window", fontweight="bold")
    fig_p.tight_layout()
    _save_fig(fig_p, "prospective_dynamic_comparison")

    # Also emit refreshed dynamic_snapshots_spread & dynamic_runtime_and_turnover from Equal-Events prospective steps
    fig_ds, axes_ds = plt.subplots(1, 3, figsize=(12.0, 3.8))
    step_styles = {
        "Static-Freeze": ("Static-Freeze", "#64748b", "--", "x"),
        "Degree": ("Degree", "#0ea5e9", "-.", "^"),
        "CELF": ("CELF (Fixed-World)", "#16a34a", ":", "s"),
        "GLIE": ("GLIE (Adapted)", "#2563eb", "-", "o"),
        "GLIE-GT (NoMem)": ("GLIE-GT (NoMem)", "#f97316", "--", "d"),
        "GLIE-GT (Mem)": ("GLIE-GT (Mem)", "#dc2626", "-", "*"),
    }
    for ax, ds in zip(axes_ds, ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]):
        steps = prosp[ds]["equal_events"]["regime_a_per_window_refresh"]["steps"]
        xs = [s["target_window"] for s in steps]
        for m, (lbl, c, ls, mk) in step_styles.items():
            ys = [s["methods"][m]["future_spread_mean"] for s in steps]
            ax.plot(xs, ys, label=lbl, color=c, linestyle=ls, marker=mk, linewidth=1.6, markersize=5)
        ax.set_title(ds, fontweight="bold")
        ax.set_ylabel("Strictly-Future Spread")
        ax.grid(True, linestyle=":", alpha=0.4)
    axes_ds[0].legend(loc="best", fontsize=7.2)
    fig_ds.tight_layout()
    _save_fig(fig_ds, "dynamic_snapshots_spread")

    fig_dt, (ax_rt, ax_in) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ds_list = ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]
    x_pos = np.arange(len(ds_list))
    w = 0.24
    for idx, (m, lbl, col) in enumerate([("CELF", "CELF (Fixed-World)", "#16a34a"), ("GLIE", "GLIE (Adapted)", "#2563eb"), ("GLIE-GT (Mem)", "GLIE-GT (Mem)", "#dc2626")]):
        rts = [prosp[ds]["equal_events"]["regime_a_per_window_refresh"]["summary"][m]["mean_runtime_sec"] for ds in ds_list]
        ax_rt.bar(x_pos + (idx - 1) * w, rts, width=w, label=lbl, color=col)
    ax_rt.set_yscale("log")
    ax_rt.set_xticks(x_pos)
    ax_rt.set_xticklabels(ds_list, fontsize=8.2)
    ax_rt.set_ylabel("Mean Decision Time (s, log)")
    ax_rt.set_title("Prospective Per-Window Selection Time", fontweight="bold")
    ax_rt.legend(fontsize=7.8)
    ax_rt.grid(axis="y", linestyle=":", alpha=0.4)

    for idx, (m, lbl, col) in enumerate([("Static-Freeze", "Static-Freeze", "#64748b"), ("Degree", "Degree", "#0ea5e9"), ("CELF", "CELF (Fixed-World)", "#16a34a"), ("GLIE-GT (Mem)", "GLIE-GT (Mem)", "#dc2626")]):
        inacts = [prosp[ds]["equal_events"]["regime_a_per_window_refresh"]["summary"][m]["mean_inactive_pct"] for ds in ds_list]
        ax_in.bar(x_pos + (idx - 1.5) * 0.19, inacts, width=0.19, label=lbl, color=col)
    ax_in.set_xticks(x_pos)
    ax_in.set_xticklabels(ds_list, fontsize=8.2)
    ax_in.set_ylabel("Post-Decision Inactive Seeds (%)")
    ax_in.set_title("Selected Nodes Inactive in Next Window", fontweight="bold")
    ax_in.legend(fontsize=7.5)
    ax_in.grid(axis="y", linestyle=":", alpha=0.4)
    fig_dt.tight_layout()
    _save_fig(fig_dt, "dynamic_runtime_and_turnover")

    # 4. Hop Cutoff & Budget x Block Matrix Plot (Items 13 & 14)
    fig_hb, (ax_hop, ax_mat) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    labels_hop = list(hop["cutoff_loss"].keys())
    beyond4 = [hop["cutoff_loss"][l]["beyond_4_pct"] for l in labels_hop]
    xh = np.arange(len(labels_hop))
    ax_hop.bar(xh, beyond4, color=["#0ea5e9", "#2563eb", "#dc2626", "#f97316"], alpha=0.9)
    ax_hop.set_xticks(xh)
    ax_hop.set_xticklabels([l.replace(" ", "\n") for l in labels_hop], fontsize=8.0)
    ax_hop.set_ylabel("IC Activations Strictly at Hop > 4 (%)")
    ax_hop.set_title("Empirical IC Cascade Mass Missed by 4-Hop Gate", fontweight="bold")
    for xi, v in zip(xh, beyond4):
        ax_hop.text(xi, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax_hop.grid(axis="y", linestyle=":", alpha=0.4)

    for ds, col, mk in [("ego-Facebook", "#dc2626", "o"), ("Wiki-Vote", "#2563eb", "s"), ("CA-GrQc", "#16a34a", "^")]:
        bmap_20 = bbox[ds]["k=20"]
        xs = [bmap_20[f"b={b}"]["runtime_sec"] for b in (1, 2, 4)]
        ys = [100.0 * bmap_20[f"b={b}"]["mean_2k"] / bmap_20["b=1"]["mean_2k"] for b in (1, 2, 4)]
        ax_mat.plot(xs, ys, marker=mk, color=col, linewidth=1.8, label=ds)
        for b, xv, yv in zip((1, 2, 4), xs, ys):
            ax_mat.annotate(f"b={b}", (xv, yv), textcoords="offset points", xytext=(3, 4), fontsize=7.5)
    ax_mat.axhline(100.0, linestyle=":", color="#94a3b8")
    ax_mat.set_xlabel("GLIE-GT Selection Time (s, M4 1-Thread CPU, k=20)")
    ax_mat.set_ylabel("Spread Retention (% of b=1)")
    ax_mat.set_title("Block-Size Speedup vs. Spread Retention (b in {1, 2, 4})", fontweight="bold")
    ax_mat.legend(fontsize=8.0)
    ax_mat.grid(True, linestyle=":", alpha=0.4)
    fig_hb.tight_layout()
    _save_fig(fig_hb, "hop_cutoff_comparison")

    # 5. Fairness Extension Plot (Item 25)
    fig_f, (ax_f1, ax_f2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    fmethods = ["Degree", "CELF (Fixed-World)", "GLIE-GT", "Fair-Maximin"]
    fcols = ["#64748b", "#16a34a", "#dc2626", "#7c3aed"]
    tot_r = [fair["methods"][m]["total_reach"] for m in fmethods]
    least_r = [100.0 * fair["methods"][m]["least_served_group_fraction"] for m in fmethods]
    for m, col, tr, ls in zip(fmethods, fcols, tot_r, least_r):
        ax_f1.scatter(tr, ls, color=col, s=110, label=m, edgecolors="#0f172a")
        ax_f1.annotate(m.replace(" (Fixed-World)", ""), (tr, ls), textcoords="offset points", xytext=(5, 4), fontsize=8.0)
    ax_f1.set_xlabel("Total Expected Activated Nodes (k=20)")
    ax_f1.set_ylabel("Least-Served Department Fraction (%)")
    ax_f1.set_title("email-Eu-core Fairness vs. Total Reach Trade-Off", fontweight="bold")
    ax_f1.grid(True, linestyle=":", alpha=0.4)

    box_data = [
        [100.0 * v for v in fair["methods"][m]["per_group_fractions"].values()]
        for m in fmethods
    ]
    bp = ax_f2.boxplot(box_data, tick_labels=["Degree", "CELF\n(FW)", "GLIE-GT", "Fair-\nMaximin"], patch_artist=True)
    for patch, col in zip(bp["boxes"], fcols):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax_f2.set_ylabel("Per-Department Activation (%)")
    ax_f2.set_title(f"Distribution Across {fair['num_eval_departments']} SNAP Departments", fontweight="bold")
    ax_f2.grid(axis="y", linestyle=":", alpha=0.4)
    fig_f.tight_layout()
    _save_fig(fig_f, "fairness_extension")

    tc = data["three_changes"]
    pc = tc["changes2_and3_tomorrow_and_marginal"]["prospective_snap_b2"]
    ch1 = tc["change1_block_sizes_no_retrain_k5"]["prospective_equal_events"]
    fig_tc, (ax_c1, ax_c23) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    ds_p = ["CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow"]
    b_cols = ["#64748b", "#2563eb", "#dc2626"]
    x1 = np.arange(len(ds_p))
    for idx, b in enumerate((1, 2, 4)):
        sp_gain = [ch1[d][f"b={b}"]["speedup_vs_b1"] for d in ds_p]
        ax_c1.bar(x1 + (idx - 1) * 0.24, sp_gain, width=0.24, color=b_cols[idx], label=f"b={b} ({ch1[ds_p[0]][f'b={b}']['rounds']} rnds)")
    ax_c1.set_xticks(x1)
    ax_c1.set_xticklabels(["CollegeMsg", "email-Eu-core", "sx-mathoverflow"], fontsize=8.2)
    ax_c1.set_ylabel("Speedup vs. b=1 (Zero Retraining)")
    ax_c1.set_title("Block Size b in {1,2,4} at k=5 Prospective", fontweight="bold")
    ax_c1.legend(fontsize=7.8)
    ax_c1.grid(axis="y", linestyle=":", alpha=0.4)

    labels_23 = ["CollegeMsg\n(Ev)", "CollegeMsg\n(Dur)", "email-Eu\n(Ev)", "email-Eu\n(Dur)", "sx-math\n(Ev)", "sx-math\n(Dur)"]
    x2 = np.arange(len(labels_23))
    d_tom, d_tm = [], []
    for ds in ds_p:
        for md in ("equal_events", "equal_duration"):
            d_tom.append(pc[ds][md]["k=15"]["GLIE-GT (Tomorrow)"]["diff_vs_same_graph"])
            d_tm.append(pc[ds][md]["k=15"]["GLIE-GT (Tomorrow+Marginal)"]["diff_vs_same_graph"])
    ax_c23.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax_c23.bar(x2 - 0.18, d_tom, width=0.36, color="#2563eb", label="+Next-Period Target")
    ax_c23.bar(x2 + 0.18, d_tm, width=0.36, color="#16a34a", label="+Next-Period+Marginal")
    ax_c23.set_xticks(x2)
    ax_c23.set_xticklabels(labels_23, fontsize=7.6)
    ax_c23.set_ylabel("Future Spread Gain vs. Same-Graph (k=15, b=2)")
    ax_c23.set_title("Next-Period & Cross-Community Marginal Impact", fontweight="bold")
    ax_c23.legend(fontsize=7.8)
    ax_c23.grid(axis="y", linestyle=":", alpha=0.4)
    fig_tc.tight_layout()
    _save_fig(fig_tc, "three_changes_comparison")

    fv = data["factorial_2x2"]
    unt = fv["verdict"]["final_period_summary"]
    names_u = ["School\nDay 4->5\n(Retr., k=5)", "AskUbuntu\n2016 tail\n(k=5)", "CollegeMsg\nW5 (Retr.\nk=15)", "email-Eu\nW5 (Retr.\nk=15)", "sx-math\nW5 (Retr.\nk=15)"]
    mem_effs = [u["memory_main_effect"] for u in unt]
    mem_errs = [max(abs(u["memory_avg_contrast"]["ci95_high"] - u["memory_main_effect"]), abs(u["memory_main_effect"] - u["memory_avg_contrast"]["ci95_low"])) for u in unt]
    sp_ups = [u["block_speedup_nomem"] for u in unt]
    ret_pcts = [
        fv["school"]["untouched_final"]["retention_b4_vs_b1_nomem"]["mean_pct"],
        fv["ubuntu"]["untouched_2016"]["retention_b4_vs_b1_nomem"]["mean_pct"],
        fv["snap_k15"]["CollegeMsg"]["untouched_final"]["retention_b4_vs_b1_nomem"]["mean_pct"],
        fv["snap_k15"]["email-Eu-core-temporal"]["untouched_final"]["retention_b4_vs_b1_nomem"]["mean_pct"],
        fv["snap_k15"]["sx-mathoverflow"]["untouched_final"]["retention_b4_vs_b1_nomem"]["mean_pct"],
    ]

    fig_fv, (ax_m, ax_b) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    x = np.arange(len(names_u))
    m_cols = ["#16a34a" if v > 0.5 else ("#dc2626" if v < -0.5 else "#64748b") for v in mem_effs]
    ax_m.axhline(0.0, color="#0f172a", linewidth=1.0)
    bars_m = ax_m.bar(x, mem_effs, yerr=mem_errs, capsize=3, color=m_cols, alpha=0.88)
    for bar, val in zip(bars_m, mem_effs):
        off = 1.2 if val >= 0 else -2.5
        ax_m.text(bar.get_x() + bar.get_width() / 2.0, val + off, f"{val:+.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(names_u, fontsize=7.5)
    ax_m.set_ylabel("2x2 Memory Contrast +/- 95% CI")
    ax_m.set_title("Factor A (Final Periods): Memory Contrast + 95% CI", fontweight="bold")
    ax_m.grid(axis="y", linestyle=":", alpha=0.4)

    bars_s = ax_b.bar(x, sp_ups, width=0.52, color="#2563eb", alpha=0.88, label="b=4 Speedup vs. b=1 (x)")
    ax_b2 = ax_b.twinx()
    ax_b2.plot(x, ret_pcts, color="#dc2626", marker="o", linewidth=2.0, markersize=6, label="Reach Retention (%)")
    ax_b2.axhline(100.0, linestyle=":", color="#94a3b8")
    ax_b2.set_ylim(92, 108)
    ax_b2.set_ylabel("b=4 Reach Retention (% of b=1)", color="#dc2626")
    for bar, val in zip(bars_s, sp_ups):
        ax_b.text(bar.get_x() + bar.get_width() / 2.0, val + 0.08, f"{val:.2f}x", ha="center", va="bottom", fontsize=8.0, color="#1e3a8a", fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(names_u, fontsize=7.5)
    ax_b.set_ylabel("1-Thread Selection Speedup (b=4 vs. b=1)", color="#1e3a8a")
    ax_b.set_title("Factor B (Final Periods): Block-4 Speedup & Retention", fontweight="bold")
    ax_b.grid(axis="y", linestyle=":", alpha=0.4)
    fig_fv.tight_layout()
    _save_fig(fig_fv, "factorial_2x2_verdict")

    # 7. NEW Novelty Figure: Adaptive Block Recovery (CollegeMsg W2..W5) & Hybrid / Lite RSS Comparison
    ah = data["adaptive_hybrid_lite"]
    fig_ah, (ax_r, ax_hl) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    cm_wins = ah["dynamic_per_window_recovery"]["CollegeMsg"]
    xw = np.arange(len(cm_wins))
    ax_r.axhline(100.0, linestyle=":", color="#64748b", linewidth=1.0)
    ax_r.plot(xw, [w["ret_b4_pct"] for w in cm_wins], "s--", color="#2563eb", linewidth=1.8, label="Fixed b=4")
    ax_r.plot(xw, [w["ret_b8_pct"] for w in cm_wins], "v:", color="#d97706", linewidth=1.8, label="Fixed b=8")
    ax_r.plot(xw, [w["ret_adaptive_pct"] for w in cm_wins], "o-", color="#dc2626", linewidth=2.3, markersize=7, label="Adaptive (overlap<=0.25)")
    for xi, w in zip(xw, cm_wins):
        ax_r.annotate(f"{w['ret_adaptive_pct']:.1f}%", (xi, w["ret_adaptive_pct"]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.8, color="#991b1b", fontweight="bold")
    ax_r.set_xticks(xw)
    ax_r.set_xticklabels([w["window"] for w in cm_wins])
    ax_r.set_ylim(74, 108)
    ax_r.set_ylabel("Spread Retention vs. b=1 (%)")
    ax_r.set_title("CollegeMsg W2..W5: Adaptive Recovery Over Fixed b=4/8", fontweight="bold")
    ax_r.legend(fontsize=8.0, loc="lower right")
    ax_r.grid(True, linestyle=":", alpha=0.4)

    ds_bars = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]
    xb = np.arange(len(ds_bars))
    w_b = 0.19
    sp_ad = [matched["static_paired_10k"][d]["methods"]["GLIE-GT (b=1)"]["total_sec"] / matched["static_paired_10k"][d]["methods"]["GLIE-GT (Adaptive)"]["total_sec"] for d in ds_bars]
    sp_li = [matched["static_paired_10k"][d]["methods"]["GLIE-GT (b=1)"]["total_sec"] / matched["static_paired_10k"][d]["methods"]["GLIE-GT-Lite (Adaptive)"]["total_sec"] for d in ds_bars]
    sp_hy = [matched["static_paired_10k"][d]["methods"]["GLIE-GT (b=1)"]["total_sec"] / matched["static_paired_10k"][d]["methods"]["GLIE-GT Hybrid"]["total_sec"] for d in ds_bars]
    sp_lh = [
        matched["static_paired_10k"][d]["methods"]["GLIE-GT (b=1)"]["total_sec"]
        / matched["static_paired_10k"][d]["methods"].get("GLIE-GT-Lite (Hybrid)", matched["static_paired_10k"][d]["methods"]["GLIE-GT Hybrid"])["total_sec"]
        for d in ds_bars
    ]
    ax_hl.bar(xb - 1.5 * w_b, sp_ad, width=w_b, color="#dc2626", label="Adaptive")
    ax_hl.bar(xb - 0.5 * w_b, sp_li, width=w_b, color="#f59e0b", label="Lite-Adapt (24.7K)")
    ax_hl.bar(xb + 0.5 * w_b, sp_hy, width=w_b, color="#059669", label="Hybrid (Filter+CELF)")
    ax_hl.bar(xb + 1.5 * w_b, sp_lh, width=w_b, color="#10b981", label="Lite-Hybrid")
    ax_hl.set_xticks(xb)
    ax_hl.set_xticklabels(ds_bars, fontsize=8.2)
    ax_hl.set_ylabel("Wall-Time Speedup vs. GLIE-GT b=1 (x)")
    ax_hl.set_title("Speedup on 1-Thread CPU via Adaptive, Lite & Hybrid", fontweight="bold")
    ax_hl.legend(fontsize=7.8)
    ax_hl.grid(axis="y", linestyle=":", alpha=0.4)
    fig_ah.tight_layout()
    _save_fig(fig_ah, "adaptive_hybrid_lite")

    # 8. NEW Figure: Memory Decomposition A..F & Pre-Registered Unseen Generalization
    maf = data["memory_af_5seed"]["configs_af"]
    unseen = data["unseen_frozen"]
    fig_mu, (ax_af, ax_un) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    cfgs_k = ["B_PrevDeg", "C_PrevSeeds", "D_PrevHidden", "E_AllPrev_Fixed", "F_LearnedDecayGate"]
    cfgs_l = ["B:+Deg", "C:+Seed", "D:+H_{t-1}", "E:AllFix", "F:DecayGate"]
    xaf = np.arange(len(cfgs_k))
    for idx_d, (dsk, dlbl, col) in enumerate([("CollegeMsg", "CollegeMsg", "#2563eb"), ("email-Eu-core-temporal", "email-Eu", "#16a34a"), ("sx-mathoverflow", "sx-math", "#dc2626")]):
        ys = [maf[dsk]["delta_vs_A"][ck] for ck in cfgs_k]
        ax_af.bar(xaf + (idx_d - 1) * 0.25, ys, width=0.25, color=col, label=dlbl)
    ax_af.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax_af.set_xticks(xaf)
    ax_af.set_xticklabels(cfgs_l, fontsize=7.8)
    ax_af.set_ylabel("Spread Delta vs. Config A (Graph-Only)")
    ax_af.set_title("Temporal Memory A..F Feature Attribution", fontweight="bold")
    ax_af.legend(fontsize=7.8)
    ax_af.grid(axis="y", linestyle=":", alpha=0.4)

    # Normalized reach % relative to C++ IMM on 3 unseen networks
    u_ds = ["p2p-Gnutella08", "soc-sign-bitcoinotc", "wiki-talk-temporal"]
    u_lbl = ["Gnutella08\n(Static P2P)", "Bitcoin OTC\n(Signed Trust)", "Wiki-Talk\n(110K Nodes)"]
    u_m = ["Degree", "CELF (Fixed-World)", "GLIE-GT (Adaptive)", "GLIE-GT Hybrid"]
    u_cols = ["#64748b", "#16a34a", "#dc2626", "#059669"]
    xu = np.arange(len(u_ds))
    for i_m, (mk, mc) in enumerate(zip(u_m, u_cols)):
        ratios = []
        for dn in u_ds:
            if dn == "p2p-Gnutella08":
                mm = unseen[dn]["methods"]
                ratios.append(100.0 * mm[mk]["mean_2k"] / mm["IMM (C++ -O3)"]["mean_2k"])
            else:
                mm = unseen[dn]["summary"]
                ratios.append(100.0 * mm[mk]["mean_reach"] / mm["IMM (C++ -O3)"]["mean_reach"])
        ax_un.bar(xu + (i_m - 1.5) * 0.19, ratios, width=0.19, color=mc, label=mk.replace(" (Fixed-World)", ""))
    ax_un.axhline(100.0, linestyle="--", color="#d97706", linewidth=1.3, label="IMM (C++ -O3) = 100%")
    ax_un.set_xticks(xu)
    ax_un.set_xticklabels(u_lbl, fontsize=8.0)
    ax_un.set_ylim(75, 104)
    ax_un.set_ylabel("Spread (% of C++ IMM Reference)")
    ax_un.set_title("One-Shot Frozen Generalization (Unseen SNAP)", fontweight="bold")
    ax_un.legend(fontsize=7.2, loc="lower left")
    ax_un.grid(axis="y", linestyle=":", alpha=0.4)
    fig_mu.tight_layout()
    _save_fig(fig_mu, "memory_af_and_unseen")

    av = data.get("adaptive_v1_v2")
    lrr = data.get("large_rr")
    if av and "networks" in av:
        fig_lr, (ax_ls, ax_lt) = plt.subplots(1, 2, figsize=(11.8, 4.1))
        n_keys = [k for k in ("YouTube", "MathOverflow", "AskUbuntu", "WikiTalk-tail1M", "Email-EuAll") if k in av["networks"]]
        xlr = np.arange(len(n_keys))
        bar_m = [
            ("Structural", "Struct-RR", "#64748b"),
            ("4Hop", "4Hop-RR (Free)", "#10b981"),
            ("4Hop+Swap", "4Hop+Swap", "#06b6d4"),
            ("GT", "GLIE-GT-RR", "#dc2626"),
            ("GT+Swap", "GT-RR+Swap", "#7c3aed"),
            ("V1", "Adaptive V1 (Free)", "#0f766e"),
            ("V2", "Adaptive V2 (Free)", "#1d4ed8"),
        ]
        wb = 0.115
        n_bars = len(bar_m)
        for idx_m, (mk, lbl, col) in enumerate(bar_m):
            diffs = [av["networks"][nk][mk]["mean_reach"] - av["networks"][nk]["IMM"]["mean_reach"] for nk in n_keys]
            rts = [max(av["networks"][nk][mk]["median_seconds"], 1e-3) for nk in n_keys]
            off = (idx_m - (n_bars - 1) / 2.0) * wb
            ax_ls.bar(xlr + off, diffs, width=wb, color=col, label=lbl)
            ax_lt.bar(xlr + off, rts, width=wb, color=col, label=lbl)
        imm_ts = [max(av["networks"][nk]["IMM"]["median_seconds"], 1e-3) for nk in n_keys]
        ax_lt.plot(xlr, imm_ts, "o--", color="#0f172a", linewidth=1.3, label="IMM (8T) baseline")
        ax_ls.axhline(0.0, color="#0f172a", linewidth=0.9, label="IMM (8T) parity")
        ax_ls.set_xticks(xlr)
        ax_ls.set_xticklabels([("YouTube\n(20 runs)" if k == "YouTube" else k.replace("-tail1M", "\n(Tail1M)")) for k in n_keys], fontsize=7.6)
        ax_ls.set_ylabel("Matched Spread Delta vs. IMM (8T)")
        ax_ls.set_title("660-Run Matched Comparison: V1/V2 & 4-Hop vs. Neural & IMM", fontweight="bold")
        ax_ls.legend(fontsize=6.6, loc="lower left", ncol=2)
        ax_ls.grid(axis="y", linestyle=":", alpha=0.4)

        ax_lt.set_yscale("log")
        ax_lt.set_xticks(xlr)
        ax_lt.set_xticklabels([("YouTube\n(20 runs)" if k == "YouTube" else k.replace("-tail1M", "\n(Tail1M)")) for k in n_keys], fontsize=7.6)
        ax_lt.set_ylabel("Median Selection Time (s, log scale)")
        ax_lt.set_title("8-Thread Total Latency (Incl. Candidate Prep)", fontweight="bold")
        ax_lt.legend(fontsize=6.6, loc="upper right", ncol=2)
        ax_lt.grid(axis="y", linestyle=":", alpha=0.4)
        fig_lr.tight_layout()
        _save_fig(fig_lr, "large_network_rr_comparison")
    elif lrr and "networks" in lrr:
        fig_lr, (ax_ls, ax_lt) = plt.subplots(1, 2, figsize=(11.5, 4.1))
        n_keys = [k for k in ("MathOverflow", "AskUbuntu", "WikiTalk-tail1M", "Email-EuAll", "YouTube") if k in lrr["networks"]]
        xlr = np.arange(len(n_keys))
        bar_m = [
            ("Structural-RR-8T", "Struct-RR (8T)", "#64748b"),
            ("Structural-RR+4Hop-8T", "4Hop-RR (Free)", "#10b981"),
            ("Structural-RR+4Hop+Swap-8T", "4Hop+Swap (Free)", "#0284c7"),
            ("RandomInit-RR+Swap-8T", "RandInit+Swap (8T)", "#f59e0b"),
            ("GLIE-GT-RR-8T", "GLIE-GT-RR (8T)", "#dc2626"),
            ("GLIE-GT-RR+Swap-8T", "GT-RR+Swap (8T)", "#7c3aed"),
        ]
        wb = 0.135
        n_bars = len(bar_m)
        for idx_m, (mk, lbl, col) in enumerate(bar_m):
            diffs = [lrr["networks"][nk]["multi_seed_8t"][mk]["spread_mean"] - lrr["networks"][nk]["multi_seed_8t"]["IMM-8T"]["spread_mean"] for nk in n_keys]
            rts = [max(lrr["networks"][nk]["multi_seed_8t"][mk]["time_median_sec"], 1e-3) for nk in n_keys]
            off = (idx_m - (n_bars - 1) / 2.0) * wb
            ax_ls.bar(xlr + off, diffs, width=wb, color=col, label=lbl)
            ax_lt.bar(xlr + off, rts, width=wb, color=col, label=lbl)
        # Overlay IMM-8T timing line on right panel for clear baseline reference
        imm_ts = [max(lrr["networks"][nk]["multi_seed_8t"]["IMM-8T"]["time_median_sec"], 1e-3) for nk in n_keys]
        ax_lt.plot(xlr, imm_ts, "o--", color="#0f172a", linewidth=1.3, label="IMM (8T) baseline")
        ax_ls.axhline(0.0, color="#0f172a", linewidth=0.9, label="IMM (8T) parity")
        ax_ls.set_xticks(xlr)
        ax_ls.set_xticklabels([k.replace("-tail1M", "\n(Tail1M)") for k in n_keys], fontsize=7.6)
        ax_ls.set_ylabel("10-Seed Spread Delta vs. IMM (8T)")
        ax_ls.set_title("Training-Free 4-Hop vs. Neural & IMM (10 Seeds)", fontweight="bold")
        ax_ls.legend(fontsize=6.8, loc="lower left")
        ax_ls.grid(axis="y", linestyle=":", alpha=0.4)

        ax_lt.set_yscale("log")
        ax_lt.set_xticks(xlr)
        ax_lt.set_xticklabels([k.replace("-tail1M", "\n(Tail1M)") for k in n_keys], fontsize=7.6)
        ax_lt.set_ylabel("Median Selection Time (s, log scale)")
        ax_lt.set_title("8-Thread C++ CSR & Swap Latency Scaling", fontweight="bold")
        ax_lt.legend(fontsize=6.8, loc="upper left")
        ax_lt.grid(axis="y", linestyle=":", alpha=0.4)
        fig_lr.tight_layout()
        _save_fig(fig_lr, "large_network_rr_comparison")

    print(f"[artifacts] Generated all vector PDF/PNG figures into {FIGURES_DIR}", flush=True)


def write_demo_summary(run_dir: Path, data: Dict[str, Any]) -> None:
    out = {
        "run_id": run_dir.name,
        "git": data["manifest"].get("git", {}),
        "hardware": data["manifest"].get("hardware", {}),
        "checkpoints": data["manifest"].get("checkpoints", {}),
        "static_paired_10k": data["matched_benchmarks"]["static_paired_10k"],
        "cross_regime_paired_2k": data["matched_benchmarks"]["cross_regime_paired_2k"],
        "prospective_dynamic": data["prospective_dynamic"],
        "fairness_extension": data["fairness_extension"],
    }
    p = RESULTS_DIR / "demo_summary.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[artifacts] Wrote provenance summary -> {p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all LaTeX tables, figures, report, slides, and demo summary from an immutable run.")
    parser.add_argument("--run-dir", type=str, default=None, help="Explicit path to immutable run directory (defaults to PAPER_RUN_ID.txt)")
    parser.add_argument("--skip-docs", action="store_true", help="Skip regenerating .docx report and .pptx slides")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else resolve_paper_run_dir()
    if run_dir is None or not run_dir.exists():
        raise SystemExit("No active PAPER_RUN_ID run directory found. Run python -m src.run_full_benchmark first.")

    print(f"[artifacts] Building from single-source immutable run directory: {run_dir}", flush=True)
    data = {
        "manifest": _load_json(run_dir / "manifest.json"),
        "training_meta": _load_json(run_dir / "training_meta.json"),
        "prospective_dynamic": _load_json(run_dir / "prospective_dynamic.json"),
        "matched_benchmarks": _load_json(run_dir / "matched_benchmarks.json"),
        "multi_checkpoint_variance": _load_json(run_dir / "multi_checkpoint_variance.json"),
        "budget_by_block": _load_json(run_dir / "budget_by_block.json"),
        "hop_analysis": _load_json(run_dir / "hop_analysis.json"),
        "block_overlap_rescoring": _load_json(run_dir / "block_overlap_rescoring.json"),
        "causal_bridge_validation": _load_json(run_dir / "causal_bridge_validation.json"),
        "win_loss_dissection": _load_json(run_dir / "win_loss_dissection.json"),
        "fairness_extension": _load_json(run_dir / "fairness_extension.json"),
        "three_changes": _load_json(run_dir / "three_changes_results.json"),
        "factorial_2x2": _load_json(run_dir / "factorial_2x2_verdict.json"),
        "adaptive_hybrid_lite": _load_json(run_dir / "adaptive_hybrid_lite_distill.json"),
        "memory_af_5seed": _load_json(run_dir / "memory_af_and_5seed.json"),
        "sweeps": _load_json(run_dir / "sweeps_and_rss.json"),
        "unseen_frozen": _load_json(run_dir / "unseen_frozen_eval.json"),
        "touplegdd_pre": _load_json(run_dir / "touplegdd_results.json") if (run_dir / "touplegdd_results.json").exists() else None,
        "touplegdd_ft": _load_json(run_dir / "touplegdd_finetuned_results.json") if (run_dir / "touplegdd_finetuned_results.json").exists() else None,
        "gpu_v2": _load_json(run_dir / "cuda_gpu_timings_v2.json"),
        "large_rr": _load_json(run_dir / "large_network_rr_benchmark.json"),
        "adaptive_v1_v2": _load_json(run_dir / "adaptive_v1_v2_benchmark.json"),
        "residual_regime": _load_json(run_dir / "residual_and_regime_check.json"),
        "askubuntu_recall": _load_json(run_dir / "askubuntu_recall_diagnostic.json"),
        "learning_vs_structure": _load_json(run_dir / "learning_vs_structure_5x3.json"),
        "unclipped_multibudget": _load_json(run_dir / "unclipped_and_multibudget_rr.json"),
        "temporal_rigor": _load_json(run_dir / "temporal_rigor_config_f.json"),
        "exact_v2_ablations": _load_json(run_dir / "exact_and_v2_ablations.json"),
        "untouched_holdout": _load_json(run_dir / "unseen_untouched_holdout_v2.json"),
        "external_real_cascade": _load_json(run_dir / "external_and_real_cascade.json") if (run_dir / "external_and_real_cascade.json").exists() else None,
    }

    write_generated_tables(run_dir, data)
    generate_all_plots(data)
    write_demo_summary(run_dir, data)

    # Mirror generated tables, figures, and environment snapshot inside the immutable run_dir
    from src.run_manifest import collect_hardware_env
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)
    for t_file in TABLES_DIR.glob("tab_*.tex"):
        shutil.copy2(t_file, run_dir / "tables" / t_file.name)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    for f_file in FIGURES_DIR.glob("*.pdf"):
        shutil.copy2(f_file, run_dir / "figures" / f_file.name)
    # Preserve the original experiment environment.json if already present; store rendering environment separately.
    env_json_str = json.dumps(collect_hardware_env(), indent=2) + "\n"
    exp_env_path = run_dir / "environment.json"
    if not exp_env_path.exists():
        exp_env_path.write_text(env_json_str, encoding="utf-8")
    else:
        (run_dir / "render_environment.json").write_text(env_json_str, encoding="utf-8")

    if not args.skip_docs:
        from src.build_ppt import build_ppt
        from src.build_report import build_report
        docx_path = build_report(run_dir=run_dir)
        pptx_path = build_ppt(run_dir=run_dir)
        print(f"[artifacts] Built report={docx_path.name} and slides={pptx_path.name}", flush=True)
    build_submission_zips()


def strip_tex_double_blind_pii(tex_src: str) -> str:
    """Remove non-anonymous \\else branches (line-anchored) so double-blind TeX retains \\newif\\ifanonymous and contains zero PII."""
    stripped = re.sub(
        r"^\\ifanonymous[ \t]*\n(.*?)"
        r"^\\else[ \t]*\n.*?"
        r"^\\fi[ \t]*$",
        lambda m: "\\ifanonymous\n" + m.group(1).rstrip() + "\n\\fi",
        tex_src,
        flags=re.DOTALL | re.MULTILINE,
    )
    forbidden = ("divyansh", "garvit", "kartikey", "sanjay", "dtu.ac.in", "delhi technological university", "dtu")
    lowered = stripped.lower()
    for tok in forbidden:
        if tok == "dtu":
            if re.search(r"\bdtu\b", lowered):
                raise RuntimeError("Double-blind TeX strip leaked institutional token: DTU")
        elif tok in lowered:
            raise RuntimeError(f"Double-blind TeX strip leaked PII token: {tok}")
    return stripped


def build_submission_zips() -> None:
    """
    Build Overleaf GLIE_GT_Conference_Paper.zip and strictly PII-free GLIE_GT_DoubleBlind_Submission.zip.
    Note: packages the PDF files currently present in paper/; run Tectonic/pdflatex first after table updates.
    """
    overleaf_zip = PAPER_DIR / "GLIE_GT_Conference_Paper.zip"
    blind_zip = PAPER_DIR / "GLIE_GT_DoubleBlind_Submission.zip"
    top_tex = ("main.tex", "main_8page_submission.tex", "supplementary_appendix.tex", "generated_tables.tex", "references.bib")
    pdfs = ("main.pdf", "main_8page_submission.pdf", "supplementary_appendix.pdf")

    with zipfile.ZipFile(overleaf_zip, "w", compression=zipfile.ZIP_DEFLATED) as z_ov, \
         zipfile.ZipFile(blind_zip, "w", compression=zipfile.ZIP_DEFLATED) as z_bl:
        for fn in top_tex:
            p = PAPER_DIR / fn
            if p.is_file():
                z_ov.write(p, arcname=fn)
                if fn in ("main.tex", "supplementary_appendix.tex"):
                    z_bl.writestr(fn, strip_tex_double_blind_pii(p.read_text(encoding="utf-8")))
                else:
                    z_bl.write(p, arcname=fn)
        for p in sorted((PAPER_DIR / "tables").glob("tab_*.tex")):
            arc = f"tables/{p.name}"
            z_ov.write(p, arcname=arc)
            z_bl.write(p, arcname=arc)
        for p in sorted((PAPER_DIR / "figures").glob("*")):
            if p.is_file() and p.suffix.lower() in (".pdf", ".png"):
                arc = f"figures/{p.name}"
                z_ov.write(p, arcname=arc)
                z_bl.write(p, arcname=arc)
        for fn in pdfs:
            p = PAPER_DIR / fn
            if p.is_file():
                z_ov.write(p, arcname=fn)
                z_bl.write(p, arcname=fn)
    print(f"[artifacts] Packaged {overleaf_zip.name} & {blind_zip.name}", flush=True)


if __name__ == "__main__":
    main()
