#!/usr/bin/env python3
"""Compose the 2x2 post-cutoff 2024-2025 PyMOL + benchmark figure
(fig_pymol_postcutoff.png) matching compose_pymol_figures.py exactly:
  a: 8TK3 (Aug 2024, VHR + I2X)
  b: 9HFH (Nov 2025, TRF1 + A1ITZ)
  c: 9RED (Dec 2025, PKA + A1JEV)
  d: 2024-2025 multi-pocket wins vs rigid single-site zero-false-positive controls
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(REPO, "figures", "pymol_raw")
OUT = os.path.join(REPO, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 0.0,
})

C_TEAL = "#1F8A80"
C_TERRA = "#D96B38"
C_PURPLE = "#8B3EA8"
C_STEEL = "#4E79A7"
C_SLATE = "#5B6B7C"
C_LIGHT_SLATE = "#C2CCD6"
C_BORDER = "#D0D9E2"
C_SUB = "#52606D"


def add_callout(ax, xy_frac, text_frac, label, color, ha="center"):
    """Draw thin leader line + small halo dot + crisp white pill callout."""
    x0, y0 = xy_frac
    xt, yt = text_frac
    ax.plot(
        [x0, xt], [y0, yt],
        transform=ax.transAxes,
        color=color, lw=1.25, alpha=0.92, zorder=6,
    )
    ax.scatter(
        [x0], [y0],
        transform=ax.transAxes,
        s=28, facecolor=color, edgecolor="white", linewidth=1.1, zorder=7,
    )
    ax.text(
        xt, yt, label,
        transform=ax.transAxes,
        ha=ha, va="center",
        fontsize=9.3, fontweight="semibold", color=color,
        bbox=dict(
            boxstyle="round,pad=0.33,rounding_size=0.22",
            facecolor="white", edgecolor="#D8E1EA", linewidth=0.95, alpha=0.96,
        ),
        zorder=8,
    )


def style_card(ax, img_path, letter, title, subtitle, callouts, legend_items):
    img = np.asarray(Image.open(img_path).convert("RGB"))
    ax.imshow(img, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    rect = patches.FancyBboxPatch(
        (0.005, 0.005), 0.99, 0.99,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        transform=ax.transAxes,
        facecolor="none", edgecolor=C_BORDER, linewidth=1.3, zorder=10,
        clip_on=False,
    )
    ax.add_patch(rect)

    ax.text(
        0.0, 1.075, letter,
        transform=ax.transAxes, fontsize=13.5, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.052, 1.075, title,
        transform=ax.transAxes, fontsize=11.5, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.052, 1.022, subtitle,
        transform=ax.transAxes, fontsize=9.1,
        color=C_SUB, ha="left", va="bottom",
    )

    for xy, txt_xy, label, col, ha in callouts:
        add_callout(ax, xy, txt_xy, label, col, ha=ha)

    if legend_items:
        n = len(legend_items)
        xs = np.linspace(0.03, 0.76, n) if n > 1 else [0.03]
        for x0, (col, txt) in zip(xs, legend_items):
            sw = patches.FancyBboxPatch(
                (x0, -0.088), 0.038, 0.036,
                boxstyle="round,pad=0.0,rounding_size=0.008",
                transform=ax.transAxes,
                facecolor=col, edgecolor="none", clip_on=False,
            )
            ax.add_patch(sw)
            ax.text(
                x0 + 0.050, -0.070, txt,
                transform=ax.transAxes, fontsize=8.6, color="#334155",
                ha="left", va="center", clip_on=False,
            )


def draw_panel_d(ax):
    """Panel d: 2024-2025 post-cutoff bar chart (3 wins vs 3 rigid controls)."""
    labels = [
        "8TK3 (Aug 2024)\nVHR · Mode 1-Auto <5 Å",
        "9HFH (Nov 2025)\nTRF1 · Mode 1-Auto <5 Å",
        "9RED (Dec 2025)\nPKA · Mode 1-Auto <5 Å",
        "9BT4 (Oct 2024)\nRigid · Mode 2 <2 Å",
        "8RCW (Apr 2024)\nRigid · Mode 2 <2 Å",
        "8U8K (Mar 2024)\nRigid · Mode 2 <2 Å",
    ]
    base_vals = [0, 0, 0, 100, 100, 100]
    steer_vals = [73.3, 43.3, 13.3, 100, 100, 100]
    steer_colors = [C_TERRA, C_TERRA, C_TERRA, C_TEAL, C_TEAL, C_TEAL]
    notes = [
        ("73% (<5 Å) · 1.06 Å clean", C_TERRA),
        ("43% (<5 Å) · 0.83 Å clean", C_TERRA),
        ("13% (<5 Å) · 3.70 Å (0/30 <2 Å; 43% cl.)", C_TERRA),
        ("100% true · 0% FP (b145: 20% cl.)", C_TEAL),
        ("100% true · 0% FP", C_TEAL),
        ("100% true · 0% FP", C_TEAL),
    ]

    y = np.arange(len(labels))[::-1]
    h = 0.34

    # Draw subtle rounded border card around Panel d for visual symmetry
    ax.set_facecolor("white")
    for sp in ["top", "right", "left", "bottom"]:
        ax.spines[sp].set_visible(False)

    ax.barh(y + h / 2, base_vals, height=h, color=C_LIGHT_SLATE, edgecolor="none", label="Unsteered baseline", zorder=3)
    ax.barh(y - h / 2, steer_vals, height=h, color=steer_colors, edgecolor="none", zorder=3)

    # Dashed separator between 2nd-pocket wins and rigid controls
    ax.axhline(2.5, color="#CBD5E1", lw=1.1, ls="--", zorder=2)

    # Value annotations
    for yi, bv, sv, (note, ncol) in zip(y, base_vals, steer_vals, notes):
        if bv == 0:
            ax.text(2.0, yi + h / 2, "0%", va="center", ha="left", fontsize=8.4, color=C_SLATE)
        ax.text(sv + 2.5, yi - h / 2 if bv == 0 else yi, note, va="center", ha="left", fontsize=8.8, fontweight="bold", color=ncol)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color="#1F2937")
    ax.set_xlim(0, 188)
    ax.set_ylim(-0.65, 5.65)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=9.0, color="#334155")
    ax.set_xlabel("Target-pocket recovery (%)", fontsize=9.6, fontweight="semibold", color="#1F2937", labelpad=5)
    ax.xaxis.grid(True, linestyle=":", color="#CBD5E1", alpha=0.85, zorder=0)
    ax.tick_params(axis="y", length=3, color="#94A3B8")
    ax.tick_params(axis="x", length=3, color="#94A3B8")

    # Header matching Panels a, b, c (aligned vertically with Panel c and horizontally with Panel b)
    ax.text(
        -0.333, 1.135, "d",
        transform=ax.transAxes, fontsize=13.5, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        -0.265, 1.135, "Post-cutoff 2nd-pocket wins & Mode 2 rigid controls",
        transform=ax.transAxes, fontsize=11.0, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        -0.265, 1.080, "Top 3: Mode 1-Auto (<5 Å) · Bottom 3: Mode 2 (<2 Å; M1-Auto stress-test queued)",
        transform=ax.transAxes, fontsize=8.4,
        color=C_SUB, ha="left", va="bottom",
    )

    # Bottom clean color swatches aligned with Panels a-c
    leg_items = [
        (C_LIGHT_SLATE, "Unsteered"),
        (C_TERRA, "Steered (2nd pocket)"),
        (C_TEAL, "Steered (rigid control)"),
    ]
    xs = [-0.22, 0.10, 0.54]
    for x0, (col, txt) in zip(xs, leg_items):
        sw = patches.FancyBboxPatch(
            (x0, -0.195), 0.045, 0.038,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            transform=ax.transAxes,
            facecolor=col, edgecolor="none", clip_on=False,
        )
        ax.add_patch(sw)
        ax.text(
            x0 + 0.058, -0.176, txt,
            transform=ax.transAxes, fontsize=8.6, color="#334155",
            ha="left", va="center", clip_on=False,
        )


def main():
    fig = plt.figure(figsize=(14.0, 11.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Manual axes placement with generous vertical breathing room between Row 1 legend and Row 2 titles
    ax_a = fig.add_axes([0.025, 0.560, 0.455, 0.365])
    ax_b = fig.add_axes([0.520, 0.560, 0.455, 0.365])
    ax_c = fig.add_axes([0.025, 0.065, 0.455, 0.365])
    ax_d = fig.add_axes([0.635, 0.100, 0.345, 0.338])

    common_legend = [
        (C_TERRA, "Steered"),
        (C_PURPLE, "Crystal pose"),
        (C_TEAL, "Target pocket"),
        (C_SLATE, "Unsteered"),
    ]

    # Panel a: 8TK3 (Aug 2024, VHR + I2X)
    style_card(
        ax_a,
        os.path.join(RAW, "panel_8tk3.png"),
        letter="a",
        title="VHR + I2X (8TK3, Aug 2024)",
        subtitle="Iterative pocket blocking unlocks hidden allosteric Pocket 1 (1.06 Å clean)",
        callouts=[
            ((0.52, 0.65), (0.21, 0.85), "Crystal pose (8TK3)", C_PURPLE, "center"),
            ((0.56, 0.63), (0.81, 0.83), "Steered Pocket 1", C_TERRA, "center"),
            ((0.46, 0.56), (0.19, 0.52), "Pocket 1 wall", C_TEAL, "center"),
            ((0.50, 0.35), (0.79, 0.19), "Unsteered baseline\n(locked in Pocket 2)", C_SLATE, "center"),
        ],
        legend_items=common_legend,
    )

    # Panel b: 9HFH (Nov 2025, TRF1 + A1ITZ)
    style_card(
        ax_b,
        os.path.join(RAW, "panel_9hfh.png"),
        letter="b",
        title="Human TRF1 + A1ITZ (9HFH, Nov 2025)",
        subtitle="Iterative pocket blocking unlocks Site B 17 Å away (0.83 Å clean)",
        callouts=[
            ((0.48, 0.62), (0.25, 0.84), "Unsteered baseline\n(17 Å away, Site A)", C_SLATE, "center"),
            ((0.55, 0.45), (0.22, 0.17), "Crystal Site B (9HFH)", C_PURPLE, "center"),
            ((0.60, 0.38), (0.78, 0.17), "Steered Site B (0.83 Å)", C_TERRA, "center"),
            ((0.64, 0.37), (0.82, 0.52), "Site B pocket wall", C_TEAL, "center"),
        ],
        legend_items=common_legend,
    )

    # Panel c: 9RED (Dec 2025, PKA + A1JEV)
    style_card(
        ax_c,
        os.path.join(RAW, "panel_9red.png"),
        letter="c",
        title="PKA + A1JEV (9RED, Dec 2025)",
        subtitle="Mode 1-Auto reaches Site A ~29 Å away (3.70 Å best; 0/30 <2 Å; 43% arm clash)",
        callouts=[
            ((0.36, 0.54), (0.24, 0.84), "Unsteered baseline\n(~29 Å away, Site B)", C_SLATE, "center"),
            ((0.63, 0.46), (0.80, 0.82), "Site A pocket wall", C_TEAL, "center"),
            ((0.61, 0.39), (0.37, 0.14), "Steered Site A (3.70 Å;\n0/30 <2 Å)", C_TERRA, "center"),
            ((0.66, 0.37), (0.81, 0.17), "Crystal Site A (9RED)", C_PURPLE, "center"),
        ],
        legend_items=common_legend,
    )

    # Panel d: 2024-2025 benchmark summary bar chart
    draw_panel_d(ax_d)

    out_path = os.path.join(OUT, "fig_pymol_postcutoff.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
