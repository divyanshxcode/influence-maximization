"""Generate clean architecture and pipeline diagrams for the report and presentation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

PLOTS_DIR = Path(__file__).resolve().parent.parent / "results" / "plots"


def _draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#eff6ff", edgecolor="#2563eb"):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.8, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")


def _arrow(ax, x1, y1, x2, y2, color="#334155"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=13),
    )


def generate_system_pipeline_diagram() -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.93,
        "End-to-End Pipeline: Dynamic Influence Maximization (GLIE vs GLIE-GT)",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
    )

    _draw_box(ax, 0.02, 0.52, 0.17, 0.27, "1. SNAP Data Loader", "4 Static + 3 Temporal\nSnapshots G1...GT", "#f0fdf4", "#16a34a")
    _draw_box(ax, 0.23, 0.52, 0.17, 0.27, "2. Scale-Inv. Features", "Weighted Cascade p(u,v)\nLog Structural + H_{t-1}", "#eff6ff", "#2563eb")
    _draw_box(ax, 0.44, 0.52, 0.20, 0.27, "3. Neural Estimator", "GLIE vs GLIE-GT\n(Sparse GT + 4-Hop UB)", "#fef2f2", "#dc2626")
    _draw_box(ax, 0.68, 0.52, 0.15, 0.27, "4. Seed Selection", "Gradient Adaptive O(k)\n& Batched Neural CELF", "#fff7ed", "#ea580c")
    _draw_box(ax, 0.86, 0.52, 0.12, 0.27, "5. Evaluation", "IMM/CELF/UBI\nAblations + UI", "#faf5ff", "#9333ea")

    _arrow(ax, 0.195, 0.655, 0.225, 0.655)
    _arrow(ax, 0.405, 0.655, 0.435, 0.655)
    _arrow(ax, 0.645, 0.655, 0.675, 0.655)
    _arrow(ax, 0.835, 0.655, 0.855, 0.655)

    # Bottom inductive training + temporal carry-over track
    _draw_box(ax, 0.23, 0.11, 0.30, 0.24, "Inductive Training (Offline)", "72 Static + 12 Temporal Seqs (60-240N)\nSmoothL1 + Pairwise Ranking Loss", "#f8fafc", "#475569")
    _draw_box(ax, 0.58, 0.11, 0.28, 0.24, "Cross-Snapshot State (T_t -> T_{t+1})", "Gated Hidden State H_{t-1} -> H_t\nGlobal Node ID Alignment", "#fefce8", "#ca8a04")

    _arrow(ax, 0.38, 0.355, 0.50, 0.515, color="#475569")
    _arrow(ax, 0.72, 0.355, 0.33, 0.515, color="#ca8a04")

    out_path = PLOTS_DIR / "system_pipeline_diagram.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "system_pipeline_diagram.pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_architecture_comparison_diagram() -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "Architectural Comparison: Base GLIE vs Proposed GLIE-GT (Graph Transformer)",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
    )

    # Left: Base GLIE
    rect_l = patches.FancyBboxPatch((0.02, 0.06), 0.45, 0.80, boxstyle="round,pad=0.015", facecolor="#fff7ed", edgecolor="#f97316", linewidth=1.5)
    ax.add_patch(rect_l)
    ax.text(0.245, 0.82, "Base Paper: GLIE Estimator", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#9a3412")
    _draw_box(ax, 0.06, 0.63, 0.37, 0.12, "Input: [Seed Mask, Log Structural Features]", "", "#ffffff", "#fb923c")
    _draw_box(ax, 0.06, 0.43, 0.37, 0.14, "3x Weighted Message Passing", "H^(l+1) = ReLU([H^(l), A_in H^(l)] W^(l))", "#ffffff", "#fb923c")
    _draw_box(ax, 0.06, 0.25, 0.37, 0.12, "Uniform Neighbour Aggregation", "Sums p(u,v) * h_u equally across cycles", "#ffedd5", "#ea580c")
    _draw_box(ax, 0.06, 0.09, 0.37, 0.11, "Readout: |S| + Sum u^(4) * Sigmoid(MLP)", "", "#ffffff", "#fb923c")
    _arrow(ax, 0.245, 0.625, 0.245, 0.575, "#ea580c")
    _arrow(ax, 0.245, 0.425, 0.245, 0.375, "#ea580c")
    _arrow(ax, 0.245, 0.245, 0.245, 0.205, "#ea580c")

    # Right: Proposed GLIE-GT
    rect_r = patches.FancyBboxPatch((0.53, 0.06), 0.45, 0.80, boxstyle="round,pad=0.015", facecolor="#fef2f2", edgecolor="#dc2626", linewidth=1.5)
    ax.add_patch(rect_r)
    ax.text(0.755, 0.82, "Proposed: GLIE-GT (Graph Transformer)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#991b1b")
    _draw_box(ax, 0.57, 0.63, 0.37, 0.12, "Input: [Seed, Log Struct] + Temporal Gate(H_{t-1})", "", "#ffffff", "#ef4444")
    _draw_box(ax, 0.57, 0.43, 0.37, 0.14, "3x Sparse 4-Head Graph Transformer", "Edge-Bias/Gate Q-K-V Attn + LayerNorm + FFN", "#ffffff", "#ef4444")
    _draw_box(ax, 0.57, 0.25, 0.37, 0.12, "Gated Diffusion Skip Stream", "Gate(H_GT, A_in H) suppresses cycle overlap", "#fee2e2", "#dc2626")
    _draw_box(ax, 0.57, 0.09, 0.37, 0.11, "Readout: |S| + Sum u^(4) * Sigmoid(MLP)", "4-Hop Union UB Mask = 0 on unreachable nodes", "#ffffff", "#ef4444")
    _arrow(ax, 0.755, 0.625, 0.755, 0.575, "#dc2626")
    _arrow(ax, 0.755, 0.425, 0.755, 0.375, "#dc2626")
    _arrow(ax, 0.755, 0.245, 0.755, 0.205, "#dc2626")

    out_path = PLOTS_DIR / "architecture_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "architecture_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = generate_system_pipeline_diagram()
    p2 = generate_architecture_comparison_diagram()
    print("Generated diagrams:", p1, p2)
