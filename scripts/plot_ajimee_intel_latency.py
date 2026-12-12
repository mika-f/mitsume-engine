#!/usr/bin/env python3
"""Generate AJIMEE Bench Accuracy vs. Intel CPU Latency Pareto chart.

Matches the visual design of assets/ajimee_bench_pareto.png.
All data points are measured on Intel Core Ultra 7 265F (CPU, 8 threads)
over the 200-item AJIMEE Bench (JWTD_v2/v1), warm p50 per-conversion latency.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Match existing ajimee_bench_pareto.png palette
BG_FIG = "#0d1117"
BG_AX = "#12171f"
GRID_MAJOR = "#212834"
GRID_MINOR = "#191f2a"
BORDER = "#2b3443"
TEXT_MAIN = "#f0f4f8"
TEXT_SUB = "#8b949e"
TEXT_LABEL = "#d0d7de"
PARETO_LINE = "#9aa4b2"
QUAD_FILL = "#12352c"
QUAD_EDGE = "#1f6b56"
QUAD_TEXT = "#4ade80"

FAMILY_COLORS = {
    "mitsume-v1": "#f5b027",
    "sweet-zenz": "#f472b6",
    "zenz": "#3b82f6",
    "nagamochi": "#a78bfa",
    "kanakanji-edge": "#2dd4bf",
    "jinen": "#fb923c",
    "shuntelligence": "#4ade80",
}

# Measured on Intel Core Ultra 7 265F (CPU, 8 threads), AJIMEE Bench (200 items)
# Format: (name, family, p50_ms, acc1_pct, quant_note, dx_pts, dy_pts, ha, va)
MODELS = [
    # mitsume-v1 (mitsume-ggml-eval --device cpu --threads 8, lossless F16C AVX2+FMA)
    ("mitsume-v1-nano\n(90.0%, 8.1 ms)",   "mitsume-v1",  8.10, 90.0, "F16",  0,  14, "center", "bottom"),
    ("mitsume-v1-xsmall\n(89.0%, 13.7 ms)","mitsume-v1", 13.69, 89.0, "F16",  0, -14, "center", "top"),
    ("mitsume-v1-small\n(90.5%, 21.9 ms)", "mitsume-v1", 21.86, 90.5, "F16", -12, 14, "center", "bottom"),
    ("mitsume-v1-medium (95.5%, 41.3 ms)", "mitsume-v1", 41.27, 95.5, "F16",  0,  15, "center", "bottom"),

    # jinen (llama.cpp CPU 8t, official Q8_0 GGUF)
    ("jinen-v2-xsmall", "jinen", 13.69, 74.0, "Q8_0", -10, 4, "right", "center"),
    ("jinen-v2-small",  "jinen", 40.04, 80.0, "Q8_0", -10, -2, "right", "center"),

    # sweet-zenz (llama.cpp CPU 8t, official Q8_0 GGUF)
    ("sweet-zenz-v1.2-xsmall", "sweet-zenz", 16.44, 72.5, "Q8_0", 10, 4, "left", "center"),
    ("sweet-zenz-v1.2-small",  "sweet-zenz", 68.43, 88.5, "Q8_0", 10, 3, "left", "center"),

    # zenz (llama.cpp CPU 8t, official Q5_K_M / Q8_0 GGUF)
    ("zenz-v3.2-xsmall", "zenz", 16.96, 68.0, "Q5_K_M", 10, 4, "left", "bottom"),
    ("zenz-v3.1-xsmall", "zenz", 17.04, 68.0, "Q5_K_M", -10, -2, "right", "center"),
    ("zenz-v3.2-small",  "zenz", 48.75, 84.5, "Q5_K_M", 10, 3, "left", "center"),
    ("zenz-v3.1-small",  "zenz", 48.57, 82.5, "Q5_K_M", 10, -4, "left", "center"),
    ("zenz-v2.5-medium", "zenz", 219.08, 88.5, "Q8_0", 0, 12, "center", "bottom"),

    # kanakanji-edge (llama.cpp CPU 8t, official Q8_0 GGUF)
    ("kanakanji-edge-33m", "kanakanji-edge", 23.88, 81.0, "Q8_0", 10, 0, "left", "center"),

    # shuntelligence (official v6 C++ AVX2 engine, 8t, clean lex)
    ("shuntelligence-M5", "shuntelligence", 31.37, 77.5, "C++ AVX2", 10, 0, "left", "center"),

    # nagamochi (llama.cpp CPU 8t, official Q5_K_M GGUF)
    ("nagamochi-v1 (stage2)", "nagamochi", 119.03, 86.0, "Q5_K_M", 0, -14, "center", "top"),
]


def main():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=200)
    fig.patch.set_facecolor(BG_FIG)
    ax.set_facecolor(BG_AX)

    # Attractive Quadrant: <= 25 ms p50, >= 88% Acc@1
    x_min, x_max = 5.6, 310.0
    y_min, y_max = 65.5, 98.8
    quad_x_hi = 25.0
    quad_y_lo = 88.0

    ax.add_patch(Rectangle(
        (x_min, quad_y_lo), quad_x_hi - x_min, y_max - quad_y_lo,
        facecolor=QUAD_FILL, edgecolor="none", alpha=0.45, zorder=1
    ))
    ax.plot([quad_x_hi, quad_x_hi], [quad_y_lo, y_max], color=QUAD_EDGE, lw=1.1, zorder=2)
    ax.plot([x_min, quad_x_hi], [quad_y_lo, quad_y_lo], color=QUAD_EDGE, lw=1.1, zorder=2)
    ax.text(
        6.1, 97.3, "Attractive Quadrant  (≤ 25 ms p50 · ≥ 88% Acc@1)",
        color=QUAD_TEXT, fontsize=10.5, fontweight="medium", va="top", ha="left", zorder=4
    )

    # Vertical reference lines
    for rx, rlabel in [(25.0, "25 ms"), (100.0, "100 ms")]:
        ax.axvline(rx, color=BORDER, linestyle=":", linewidth=1.0, zorder=1)
        ax.text(rx * 1.03, y_min + 0.7, rlabel, color=TEXT_SUB, fontsize=9, va="bottom", ha="left", zorder=3)

    # Compute Pareto frontier (lower latency, higher accuracy)
    pts_sorted = sorted([(m[2], m[3]) for m in MODELS], key=lambda t: (t[0], -t[1]))
    pareto = []
    best_y = -1.0
    for x, y in pts_sorted:
        if y > best_y:
            pareto.append((x, y))
            best_y = y

    px = [p[0] for p in pareto]
    py = [p[1] for p in pareto]
    ax.plot(px, py, linestyle=(0, (6, 5)), color=PARETO_LINE, linewidth=1.8, zorder=3)

    # Scatter points
    for name, fam, x, y, q, dx, dy, ha, va in MODELS:
        col = FAMILY_COLORS[fam]
        if fam == "mitsume-v1":
            # Halo + white ring + golden fill matching ajimee_bench_pareto.png
            ax.scatter([x], [y], s=260, color=col, alpha=0.22, edgecolors="none", zorder=5)
            ax.scatter([x], [y], s=115, color=col, edgecolors="#ffffff", linewidths=2.2, zorder=6)
            ax.annotate(
                name, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                color="#fcd34d", fontsize=10.5, fontweight="bold", ha=ha, va=va, zorder=7
            )
        else:
            ax.scatter([x], [y], s=68, color=col, edgecolors=BG_AX, linewidths=0.8, zorder=5)
            ax.annotate(
                name, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                color=TEXT_LABEL, fontsize=9.8, fontweight="normal", ha=ha, va=va, zorder=6
            )

    # Scales & ticks
    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    xticks = [7, 10, 15, 20, 30, 50, 100, 200, 300]
    ax.set_xticks(xticks)
    ax.get_xaxis().set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)} ms"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())

    yticks = [70, 75, 80, 85, 90, 95]
    ax.set_yticks(yticks)
    ax.get_yaxis().set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}%"))

    ax.tick_params(axis="both", which="major", colors=TEXT_SUB, labelsize=10.5, length=5, pad=6)
    ax.tick_params(axis="both", which="minor", colors=BORDER, length=3)

    ax.grid(True, which="major", color=GRID_MAJOR, linewidth=0.8, zorder=0)
    ax.grid(True, which="minor", axis="x", color=GRID_MINOR, linewidth=0.5, zorder=0)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color(BORDER)
        ax.spines[spine].set_linewidth(1.0)

    ax.set_xlabel("Intel CPU Warm Latency p50 (ms, log scale)", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("AJIMEE Bench Accuracy (Acc@1)", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", labelpad=10)

    # Title & subtitle
    fig.text(
        0.075, 0.935,
        "Japanese Kana-Kanji Conversion — AJIMEE Bench Accuracy vs. Intel CPU Latency",
        color=TEXT_MAIN, fontsize=16.5, fontweight="bold", ha="left"
    )
    fig.text(
        0.075, 0.895,
        "Exact sentence-level Acc@1 vs. warm p50 latency on Intel Core Ultra 7 265F (CPU, 8 threads) · Dashed line indicates the Pareto frontier",
        color=TEXT_SUB, fontsize=10.5, ha="left"
    )

    # Legend (top horizontal row matching ajimee_bench_pareto.png)
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAMILY_COLORS["mitsume-v1"],
               markeredgecolor="#ffffff", markeredgewidth=1.8, markersize=9.5, label="mitsume-v1"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAMILY_COLORS["sweet-zenz"],
               markersize=7.5, label="sweet-zenz"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAMILY_COLORS["zenz"],
               markersize=7.5, label="zenz"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAMILY_COLORS["nagamochi"],
               markersize=7.5, label="nagamochi"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAMILY_COLORS["kanakanji-edge"],
               markersize=7.5, label="kanakanji-edge"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAMILY_COLORS["jinen"],
               markersize=7.5, label="jinen"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAMILY_COLORS["shuntelligence"],
               markersize=7.5, label="shuntelligence"),
        Line2D([0], [0], color=PARETO_LINE, linestyle=(0, (5, 4)), linewidth=1.8, label="Pareto Frontier"),
    ]
    leg = ax.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(-0.005, 1.075),
        ncol=8, frameon=False, fontsize=9.8, handletextpad=0.45, columnspacing=1.25
    )
    for txt in leg.get_texts():
        txt.set_color(TEXT_LABEL)

    # Footnote (2 lines so it never clips)
    fig.text(
        0.075, 0.012,
        "Measured on Intel Core Ultra 7 265F (CPU, 8 threads, AJIMEE Bench 200 items, top-1 / greedy): mitsume-v1 via mitsume-ggml-eval (lossless F16C AVX2+FMA);\n"
        "zenz / sweet-zenz / nagamochi / kanakanji-edge / jinen via llama.cpp (native AVX2/FMA, official Q5_K_M / Q8_0 GGUF); shuntelligence-M5 via official C++ v6 AVX2 engine.",
        color=TEXT_SUB, fontsize=8.0, ha="left", va="bottom", linespacing=1.35
    )

    plt.subplots_adjust(left=0.075, right=0.975, top=0.82, bottom=0.145)

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "ajimee_bench_latency_intel.png")
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
