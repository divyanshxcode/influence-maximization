"""
Generate a crisp 10-slide (<10 min) B.Tech Phase-1 Evaluation Presentation (.pptx)
populated with actual benchmark tables and generated high-DPI figures.
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
OUT_PPTX = ROOT_DIR / "BTP_Phase1_Presentation_GP067.pptx"

NAVY = RGBColor(15, 23, 42)
ACCENT = RGBColor(220, 38, 38)
MUTED = RGBColor(71, 85, 105)
DARK = RGBColor(30, 41, 59)


def _add_run(paragraph, text: str, size_pt: int, bold: bool = False, color: RGBColor = DARK) -> None:
    r = paragraph.add_run()
    r.text = text
    r.font.size = Pt(size_pt)
    r.font.bold = bold
    r.font.color.rgb = color


def _add_header(slide, title: str, subtitle: str = "") -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    _add_run(p, title, 24, bold=True, color=NAVY)
    if subtitle:
        p2 = tf.add_paragraph()
        _add_run(p2, subtitle, 12.5, bold=False, color=MUTED)


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: list[str], font_pt: int = 15) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        if ":" in item and item.index(":") < 38:
            head, tail = item.split(":", 1)
            _add_run(p, "• " + head + ":", font_pt, bold=True, color=DARK)
            _add_run(p, tail, font_pt, bold=False, color=DARK)
        else:
            _add_run(p, "• " + item, font_pt, bold=False, color=DARK)


def _add_notes(slide, notes: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes


def build_ppt() -> Path:
    train_hist = json.loads((RESULTS_DIR / "training_history.json").read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.2), Inches(11.5), Inches(5.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    _add_run(p0, "DELHI TECHNOLOGICAL UNIVERSITY\nDepartment of Computer Science & Engineering\n\n", 16, bold=True, color=ACCENT)

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    _add_run(
        p1,
        "Dynamic Influence Maximization in Social Networks\nusing Graph Neural Networks and Graph Transformers\n\n",
        29,
        bold=True,
        color=NAVY,
    )

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    _add_run(
        p2,
        "B.Tech Phase-I Evaluation   |   Group ID: DTU/CSE/BTP/GP067 (A3)\n"
        "Divyansh Singh (23/CS/147)  •  Garvit Gandhi (23/CS/153)  •  Kartikey Jindal (23/CS/216)\n"
        "Supervisor: Dr. Sanjay Kumar",
        15,
        bold=False,
        color=MUTED,
    )
    _add_notes(s1, "0:00-0:35: Introduce project title, group GP067, and guide Dr. Sanjay Kumar.")

    # Slide 2: Problem & Motivation
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Problem Statement & Motivation", "Why classical and static GNN influence maximization fall short")
    _add_bullets(s2, 0.7, 1.4, 11.8, 5.2, [
        "Influence Maximization (IM): Select k seed users maximizing expected cascade under Independent Cascade (IC).",
        "Computational Bottleneck: Exact spread is #P-hard; greedy / CELF need hundreds of Monte Carlo simulations per candidate.",
        "GNN Surrogates (GLIE): Learn IC upper bounds on tiny graphs (60–180N) and generalize inductively to large networks.",
        "Two Key Gaps: (1) Plain GNNs sum neighbor messages uniformly, double-counting overlapping cluster paths; (2) real networks evolve dynamically across time.",
        "Our Approach (GLIE-GT): Integrate Sparse Multi-Head Graph Transformer Attention + temporal snapshot context into GLIE.",
    ], font_pt=17)
    _add_notes(s2, "0:35-1:30: Define IM, Monte Carlo bottleneck in CELF, GLIE inductive idea, and the two gaps we target.")

    # Slide 3: End-to-End Pipeline
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "End-to-End Methodology Pipeline", "Unified static + temporal snapshot benchmarking framework")
    s3.shapes.add_picture(str(PLOTS_DIR / "system_pipeline_diagram.png"), Inches(0.6), Inches(1.45), width=Inches(12.1))
    _add_bullets(s3, 0.7, 5.85, 11.8, 1.2, [
        "Fair Evaluation Protocol: All methods share identical Weighted Cascade probabilities p(u,v) = clip(1/in_deg(v), 0.01, 0.5) and 200-trial IC verification.",
    ], font_pt=14)
    _add_notes(s3, "1:30-2:20: Walk through the 5 pipeline stages + offline inductive training + cross-snapshot carry-over.")

    # Slide 4: Architecture GLIE vs GLIE-GT
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Architecture: Base GLIE vs Proposed GLIE-GT", "Edge-conditioned sparse multi-head attention + diffusion gate")
    s4.shapes.add_picture(str(PLOTS_DIR / "architecture_comparison.png"), Inches(0.65), Inches(1.35), width=Inches(12.0))
    _add_notes(s4, "2:20-3:30: Explain why GLIE-GT uses O(|E|) sparse attention conditioned on p(u,v) plus a gated diffusion stream.")

    # Slide 5: Experimental Setup & Datasets
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Datasets & Inductive Training Setup", "Trained on synthetic graphs (60–180N), tested zero-shot on SNAP benchmarks")
    _add_bullets(s5, 0.7, 1.35, 5.6, 5.4, [
        f"Training Data: {train_hist['train_graphs']} train + {train_hist['val_graphs']} val synthetic graphs + 12 temporal sequences.",
        f"Labels: {train_hist['samples_per_graph']} seed sets/graph, {train_hist['mc_sims']} MC trials each, SmoothL1 + Ranking Loss.",
        f"GLIE Best Val MAE: {train_hist['GLIE']['best_val_mae'][0]:.3f} nodes.",
        f"GLIE-GT Best Val MAE: {train_hist['GLIE-GT']['best_val_mae'][0]:.3f} nodes ({min(train_hist['GLIE-GT']['val_mape']):.1f}% MAPE).",
        "Static SNAP: ego-Facebook, Wiki-Vote, CA-HepTh (9,875N) & CA-GrQc (5,241N), budgets k = 5..20.",
        "Dynamic SNAP: CollegeMsg, email-Eu-core-temporal & sx-mathoverflow (5 snapshots each, k = 15).",
    ], font_pt=14.0)
    s5.shapes.add_picture(str(PLOTS_DIR / "training_curves.png"), Inches(6.4), Inches(1.75), width=Inches(6.4))
    _add_notes(s5, "3:30-4:30: Highlight inductive generalization and unseen-graph MAE curves.")

    # Slide 6: Static Results - Spread
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Static Benchmark: Influence Spread vs Seed Budget", "ego-Facebook and Wiki-Vote (200 MC verification runs)")
    s6.shapes.add_picture(str(PLOTS_DIR / "static_spread_comparison.png"), Inches(0.65), Inches(1.4), width=Inches(12.0))
    _add_notes(s6, "4:30-5:30: Compare Random/Degree/PageRank vs CELF vs GLIE vs GLIE-GT across k=5..20 honestly.")

    # Slide 7: Static Results - Runtime Speedup
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Static Benchmark: Runtime Speedup", "ego-Facebook: GLIE 5.26s (20.1x faster), GLIE-GT 16.48s (6.4x faster) vs CELF 105.70s (M=8)")
    s7.shapes.add_picture(str(PLOTS_DIR / "static_runtime_comparison.png"), Inches(1.4), Inches(1.35), width=Inches(10.5))
    _add_notes(s7, "5:30-6:20: Highlight wall-clock speedup of GLIE and GLIE-GT compared to Monte Carlo CELF.")

    # Slide 8: Dynamic Snapshots Results
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Dynamic Snapshots: CollegeMsg & email-Eu-core-temporal", "Per-snapshot spread adaptation over chronological windows T1–T5 (k = 15)")
    s8.shapes.add_picture(str(PLOTS_DIR / "dynamic_snapshots_spread.png"), Inches(0.6), Inches(1.4), width=Inches(12.1))
    _add_notes(s8, "6:20-7:20: Show how network spread fluctuates across time snapshots T1..T5 and how neural models beat/match CELF.")

    # Slide 9: Dynamic Runtime & Seed Retention + Live Demo Note
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "Dynamic Runtime, Seed Turnover & Live Streamlit Demo", "Low Jaccard seed retention proves static seeds go stale across time windows")
    s9.shapes.add_picture(str(PLOTS_DIR / "dynamic_runtime_and_turnover.png"), Inches(0.6), Inches(1.35), width=Inches(12.0))
    _add_bullets(s9, 0.7, 5.95, 11.8, 1.1, [
        "Live Demo (Streamlit): Interactive seed selection, 2-hop cascade graph, and GLIE-GT edge-attention visualization.",
    ], font_pt=14.5)
    _add_notes(s9, "7:20-8:30: Explain seed turnover, 4x-18x dynamic speedup, and switch to Streamlit app for 60-sec live demo.")

    # Slide 10: Conclusion & Conference Readiness
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "Conclusion, Ablations & Conference Manuscript", "From BTP prototype to complete IEEE conference package")
    _add_bullets(s10, 0.7, 1.45, 11.8, 5.2, [
        "Delivered: PyTorch GLIE, GLIE-GT (4-hop reachability mask + H_{t-1}->H_t), GNN-Rank, IMM, UBI, Static-Freeze, CELF, 7 SNAP benchmarks.",
        "Static, Const-IC & LT: GLIE-GT hits 455.31 on Wiki-Vote, 458.87 under Const-IC p=0.10, and #1 (394.06) on CollegeMsg-T1 LT.",
        "Dynamic Adaptation: +84.7% spread over Static-Freeze at T5 on sx-mathoverflow (16.6x faster than CELF, 52.0x faster than UBI).",
        "Confounder-Free Interpretability: 25.6x bridge-vs-triangle attention selectivity under equal-prob Const-IC (p=0.10) on ego-Facebook.",
        "Conference Ready: Audited IEEEtran LaTeX draft + full verified BibTeX + vector PDF figures in paper/GLIE_GT_Conference_Paper.zip.",
    ], font_pt=15.0)
    _add_notes(s10, "8:30-9:20: Summarize Phase-I achievements and clear Phase-II milestones. Finish under 10 mins.")

    prs.save(OUT_PPTX)
    return OUT_PPTX


if __name__ == "__main__":
    out = build_ppt()
    print(f"[ppt] Generated {out}")
