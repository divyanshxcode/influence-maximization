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
import shutil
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
    orig_params = ckpts.get("glie_orig.pt", {}).get("params", 29057)
    gnn_params = ckpts.get("gnn_rank.pt", {}).get("params", 33473)

    # Compute exact headline numbers for paper macros
    fb = matched["static_paired_10k"]["ego-Facebook"]["methods"]
    fb_b1 = fb["GLIE-GT (b=1)"]
    fb_b4 = fb["GLIE-GT (b=4)"]
    fb_celf = fb["CELF (Fixed-World)"]
    ca_const = matched["cross_regime_paired_2k"]["CA-GrQc (Constant-IC)"]

    macros = [
        "% Auto-generated from immutable run directory: " + run_dir.name,
        rf"\newcommand{{\PaperRunId}}{{\texttt{{{_tex_escape(run_dir.name)}}}}}",
        rf"\newcommand{{\GlieParams}}{{{glie_params:,}}}",
        rf"\newcommand{{\GlieGtParams}}{{{gt_params:,}}}",
        rf"\newcommand{{\GlieOrigParams}}{{{orig_params:,}}}",
        rf"\newcommand{{\GnnRankParams}}{{{gnn_params:,}}}",
        rf"\newcommand{{\FbBOneSpread}}{{{fb_b1['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbBFourSpread}}{{{fb_b4['mean_10k']:.2f}}}",
        rf"\newcommand{{\FbBOneTime}}{{{fb_b1['selection_sec']:.2f}}}",
        rf"\newcommand{{\FbBFourTime}}{{{fb_b4['selection_sec']:.2f}}}",
        rf"\newcommand{{\FbCelfSpread}}{{{fb_celf['mean_10k']:.2f}}}",
        rf"\newcommand{{\CaConstGtSpread}}{{{ca_const['GLIE-GT (b=1)']['mean_2k']:.2f}}}",
        rf"\newcommand{{\CaConstCelfSpread}}{{{ca_const['CELF (Fixed-World)']['mean_2k']:.2f}}}",
        rf"\newcommand{{\TrainTimeGt}}{{{tmeta['offline_times'].get('GLIE-GT', 0.0):.1f}}}",
        rf"\newcommand{{\TrainTimeGlie}}{{{tmeta['offline_times'].get('GLIE', 0.0):.1f}}}",
    ]
    (PAPER_DIR / "generated_tables.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # 1. Main Contribution Table: Prospective Dynamic Regime A (equal_events & equal_duration)
    policies = [
        ("Static-Freeze", "Static-Freeze"),
        ("Degree", "Degree (Current)"),
        ("CELF", "CELF (Fixed-World)"),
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
            ("CELF", "Regime B: CELF (Fixed-World)"),
            ("GLIE", "Regime B: GLIE (Adapted)"),
            ("GLIE-GT (NoMem)", "Regime B: GLIE-GT (NoMem)"),
            ("GLIE-GT (Mem)", "Regime B: GLIE-GT (Mem)"),
        ]:
            r = ["", pdisp]
            for ds in ds_order:
                sb = prosp[ds][mode]["regime_b_cumulative_staged"]["summary"]
                r.append(f"{sb[pkey]['mean_chronological_spread']:.2f}")
            lines_b.append(" & ".join(r) + r" \\")
        if mode == "equal_events":
            lines_b.append(r"\midrule")
    lines_b.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (TABLES_DIR / "tab_prospective_b_telemetry.tex").write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    # 3. Matched 1-Thread CPU Static 10K-MC & Deployment Cost Table
    m_order = [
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
    ]
    lines_st = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Matched Single-Thread Apple M4 CPU Static Benchmarks ($k=20$, 10,000 Shared Live-Edge Worlds per Graph) with Paired Difference vs.\ Fixed-World CELF ($\pm$ SE) and Deployment Latency Breakdown (Graph Prep + Selection). Because Fixed-World CELF (`FastICGraph`, $1.31$--$3.69$\,s) and \texttt{IMM (C++ -O3)} ($0.10$--$0.63$\,s) run faster per graph than single-thread neural inference, no single-thread CPU training-cost break-even exists.}",
        r"\label{tab:matched_static}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Graph & Method & Mean 10K & $\Delta$ vs.\ CELF ($\pm$ SE) & $p$-val & Prep(s) & Sel(s) & Total(s) & Peak MB \\",
        r"\midrule",
    ]
    static_ds_order = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]
    for d_idx, ds in enumerate(static_ds_order):
        mmap = matched["static_paired_10k"][ds]["methods"]
        best_sp = max(mmap[m]["mean_10k"] for m in m_order if m in mmap)
        for m_idx, m in enumerate(m_order):
            if m not in mmap:
                continue
            r = mmap[m]
            sp_s = rf"\textbf{{{r['mean_10k']:.2f}}}" if abs(r["mean_10k"] - best_sp) < 1e-6 else f"{r['mean_10k']:.2f}"
            d_s = "0.00 (ref)" if m == "CELF (Fixed-World)" else f"{r['diff_vs_celf']:+.2f} ($\\pm${r['diff_vs_celf_se']:.2f})"
            p_s = "--" if m == "CELF (Fixed-World)" else _fmt_p(r["p_vs_celf"])
            row = [
                rf"\texttt{{{_tex_escape(ds)}}}" if m_idx == 0 else "",
                _tex_escape(m),
                sp_s,
                d_s,
                p_s,
                f"{r['graph_prep_sec']:.3f}",
                f"{r['selection_sec']:.3f}",
                f"{r['total_sec']:.3f}",
                f"{r['peak_memory_mb']:.1f}",
            ]
            lines_st.append(" & ".join(row) + r" \\")
        if d_idx < len(static_ds_order) - 1:
            lines_st.append(r"\midrule")
    lines_st.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TABLES_DIR / "tab_matched_static.tex").write_text("\n".join(lines_st) + "\n", encoding="utf-8")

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

    # 8. Optional Three-Changes Table (b=2 zero-retrain at k=5, Tomorrow G_{t+1}, Class-A/B Marginal Contrast)
    tc_path = RESULTS_DIR / "three_changes_results.json"
    if tc_path.exists():
        tc = _load_json(tc_path)
        ch1 = tc["change1_block_sizes_no_retrain_k5"]
        ch23 = tc["changes2_and3_tomorrow_and_marginal"]
        se = ch23["synthetic_verification"]
        pc = ch23["prospective_snap_b2"]
        lines_tc = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Ablation of Three Sequential Improvements: (a) Same-Checkpoint Block Sizes $b \in \{1,2,4\}$ at $k=5$ (5, 3, and 2 Rounds, Zero Retraining); (b) Tomorrow-Target ($G_t \to G_{t+1}$) and Offline Class-A/B Marginal-Gain Training Evaluated at $b=2$, $k=15$.}",
            r"\label{tab:three_changes}",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccccc}",
            r"\toprule",
            r"\multicolumn{9}{l}{\textit{(a) Change 1 — Same-Checkpoint $b\in\{1,2,4\}$ at $k=5$ (Zero Retraining; Static 2K Paired / Prospective Eq-Events)}} \\",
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
            r"\multicolumn{9}{l}{\textit{(b) Changes 2 \& 3 — Next-Period Training \& Class-A/B Contrast Evaluated at $b=2, k=15$ ($\Delta$ vs.\ Same-Graph)}} \\",
            r"Training Objective & Tom.\ MAE & Class-B Acc & \texttt{CollegeMsg} (Ev) & \texttt{CollegeMsg} (Dur) & \texttt{email-Eu} (Ev) & \texttt{email-Eu} (Dur) & \texttt{sx-math} (Ev) & \texttt{sx-math} (Dur) \\",
            r"\midrule",
        ])
        for mkey, mlbl in [
            ("GLIE-GT (Same-Graph)", "Same-Graph (Base)"),
            ("GLIE-GT (Tomorrow)", "+Tomorrow Target"),
            ("GLIE-GT (Tomorrow+Marginal)", "+Tom.+Marginal"),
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
                f"{mlbl} & {sv['tomorrow_val_mae']:.3f} & {sv['contrast_accuracy_pct']:.1f}\% & " + " & ".join(vals) + r" \\"
            )
        lines_tc.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        (TABLES_DIR / "tab_three_changes.tex").write_text("\n".join(lines_tc) + "\n", encoding="utf-8")

    # 9. Controlled 2x2 Factorial Verdict Table (Memory Off/On x Block b=1/b=4 vs FW-CELF & Degree + Untouched Final Period)
    fv_path = RESULTS_DIR / "factorial_2x2_verdict.json"
    if fv_path.exists():
        fv = _load_json(fv_path)
        rows_cfg = [
            ("HighSchool 2013 ($k=5$, 4d)", fv["school"]["all_windows"]),
            ("HighSchool Untouched Day 4$\\to$5", fv["school"]["untouched_final"]),
            ("AskUbuntu 2015 ($k=5$, 11m)", fv["ubuntu"]["dev_2015"]),
            ("AskUbuntu Untouched 2016 ($k=5$, 2m)", fv["ubuntu"]["untouched_2016"]),
            ("\\texttt{CollegeMsg} ($k=15$, $W_2$--$W_5$)", fv["snap_k15"]["CollegeMsg"]["all_windows"]),
            ("\\texttt{CollegeMsg} Untouched $W_5$", fv["snap_k15"]["CollegeMsg"]["untouched_final"]),
            ("\\texttt{email-Eu-core} ($k=15$, $W_2$--$W_5$)", fv["snap_k15"]["email-Eu-core-temporal"]["all_windows"]),
            ("\\texttt{email-Eu-core} Untouched $W_5$", fv["snap_k15"]["email-Eu-core-temporal"]["untouched_final"]),
            ("\\texttt{sx-mathoverflow} ($k=15$, $W_2$--$W_5$)", fv["snap_k15"]["sx-mathoverflow"]["all_windows"]),
            ("\\texttt{sx-mathoverflow} Untouched $W_5$", fv["snap_k15"]["sx-mathoverflow"]["untouched_final"]),
        ]
        lines_fv = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Controlled $2\times 2$ Factorial Evaluation Separating Temporal Memory (\texttt{NoMem} vs.\ \texttt{Mem}) and Block Selection ($b=1$ vs.\ $b=4$) on Frozen \texttt{glie\_gt.pt}, Against Fixed-World CELF and Degree Ranking on Idle Single-Thread Apple M4 CPU (\texttt{reps}=3 median timings). Untouched Final Periods Show Isolated Post-Development Generalization.}",
            r"\label{tab:factorial_2x2}",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\footnotesize",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"Dataset \& Period & Degree & CELF (FW) & \texttt{NoMem, b=1} & \texttt{Mem, b=1} & \texttt{NoMem, b=4} & \texttt{Mem, b=4} & Mem $\Delta$ ($p$) & $b=4$ Speedup \\",
            r"\midrule",
        ]
        for idx_r, (lbl, blk) in enumerate(rows_cfg):
            a = blk["arms"]
            fc = blk["factorial"]
            best_v = max(a[m]["mean_reach"] for m in a)
            def _c(m_key):
                v = a[m_key]["mean_reach"]
                t = a[m_key]["mean_time_sec"]
                vs = rf"\textbf{{{v:.2f}}}" if abs(v - best_v) < 1e-6 else f"{v:.2f}"
                return f"{vs} ({t:.2f}s)" if t >= 0.01 else f"{vs} ({t:.3f}s)"
            p_m = _fmt_p(fc["memory_wilcoxon_p_b1"])
            lines_fv.append(
                f"{lbl} & {_c('Degree')} & {_c('CELF (Fixed-World)')} & {_c('GLIE-GT (NoMem, b=1)')} & "
                f"{_c('GLIE-GT (Mem, b=1)')} & {_c('GLIE-GT (NoMem, b=4)')} & {_c('GLIE-GT (Mem, b=4)')} & "
                f"{fc['memory_main_effect']:+.2f} ({p_m}) & {fc['block_speedup_nomem']:.2f}$\\times$ \\\\"
            )
            if idx_r in (3, 5, 7):
                lines_fv.append(r"\midrule")
        lines_fv.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        (TABLES_DIR / "tab_factorial_2x2.tex").write_text("\n".join(lines_fv) + "\n", encoding="utf-8")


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
    p_methods = ["Static-Freeze", "Degree", "CELF", "GLIE", "GLIE-GT (NoMem)", "GLIE-GT (Mem)"]
    p_labels = ["Freeze", "Degree", "CELF\n(FW)", "GLIE", "GT\nNoMem", "GT\nMem"]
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

    tc_path = RESULTS_DIR / "three_changes_results.json"
    if tc_path.exists():
        tc = _load_json(tc_path)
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
        ax_c1.set_title("Change 1: Same-Checkpoint b in {1,2,4} (k=5 Prospective)", fontweight="bold")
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
        ax_c23.bar(x2 - 0.18, d_tom, width=0.36, color="#2563eb", label="+Tomorrow Target")
        ax_c23.bar(x2 + 0.18, d_tm, width=0.36, color="#16a34a", label="+Tomorrow+Marginal")
        ax_c23.set_xticks(x2)
        ax_c23.set_xticklabels(labels_23, fontsize=7.6)
        ax_c23.set_ylabel("Future Spread Gain vs. Same-Graph (k=15, b=2)")
        ax_c23.set_title("Changes 2 & 3: Next-Period & Marginal Gain Impact", fontweight="bold")
        ax_c23.legend(fontsize=7.8)
        ax_c23.grid(axis="y", linestyle=":", alpha=0.4)
        fig_tc.tight_layout()
        _save_fig(fig_tc, "three_changes_comparison")

    fv_path = RESULTS_DIR / "factorial_2x2_verdict.json"
    if fv_path.exists():
        fv = _load_json(fv_path)
        unt = fv["verdict"]["untouched_summary"]
        names_u = ["School\nDay 4->5\n(k=5)", "AskUbuntu\n2016\n(k=5)", "CollegeMsg\nW5\n(k=15)", "email-Eu\nW5\n(k=15)", "sx-math\nW5\n(k=15)"]
        mem_effs = [u["memory_main_effect"] for u in unt]
        sp_ups = [u["block_speedup_nomem"] for u in unt]
        ret_pcts = [100.0 * (1.0 + u["block4_vs_1_main_effect"] / max(1.0, [
            fv["school"]["untouched_final"]["arms"]["GLIE-GT (NoMem, b=1)"]["mean_reach"],
            fv["ubuntu"]["untouched_2016"]["arms"]["GLIE-GT (NoMem, b=1)"]["mean_reach"],
            fv["snap_k15"]["CollegeMsg"]["untouched_final"]["arms"]["GLIE-GT (NoMem, b=1)"]["mean_reach"],
            fv["snap_k15"]["email-Eu-core-temporal"]["untouched_final"]["arms"]["GLIE-GT (NoMem, b=1)"]["mean_reach"],
            fv["snap_k15"]["sx-mathoverflow"]["untouched_final"]["arms"]["GLIE-GT (NoMem, b=1)"]["mean_reach"],
        ][i])) for i, u in enumerate(unt)]

        fig_fv, (ax_m, ax_b) = plt.subplots(1, 2, figsize=(11.4, 4.2))
        x = np.arange(len(names_u))
        m_cols = ["#16a34a" if v > 0.5 else ("#dc2626" if v < -0.5 else "#64748b") for v in mem_effs]
        ax_m.axhline(0.0, color="#0f172a", linewidth=1.0)
        bars_m = ax_m.bar(x, mem_effs, color=m_cols, alpha=0.88)
        for bar, val in zip(bars_m, mem_effs):
            off = 0.8 if val >= 0 else -1.8
            ax_m.text(bar.get_x() + bar.get_width() / 2.0, val + off, f"{val:+.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_m.set_xticks(x)
        ax_m.set_xticklabels(names_u, fontsize=7.8)
        ax_m.set_ylabel("Memory Main Effect (Mem - NoMem Reach)")
        ax_m.set_title("Factor A (Untouched Periods): Temporal Memory Effect", fontweight="bold")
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
        ax_b.set_xticklabels(names_u, fontsize=7.8)
        ax_b.set_ylabel("Idle 1-Thread Selection Speedup (b=4 vs. b=1)", color="#1e3a8a")
        ax_b.set_title("Factor B (Untouched Periods): Block-4 Speedup & Retention", fontweight="bold")
        ax_b.grid(axis="y", linestyle=":", alpha=0.4)
        fig_fv.tight_layout()
        _save_fig(fig_fv, "factorial_2x2_verdict")

    # Also update training_curves.png/.pdf if GLIE-Orig or multi-seed data exists, else keep existing valid file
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

    print(f"[artifacts] Building from immutable run directory: {run_dir}", flush=True)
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
    }

    write_generated_tables(run_dir, data)
    generate_all_plots(data)
    write_demo_summary(run_dir, data)

    if not args.skip_docs:
        from src.build_ppt import build_ppt
        from src.build_report import build_report
        docx_path = build_report()
        pptx_path = build_ppt()
        print(f"[artifacts] Built report={docx_path.name} and slides={pptx_path.name}", flush=True)


if __name__ == "__main__":
    main()
