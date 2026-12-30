#!/usr/bin/env python3
"""Compose the 1x2 2026 large-backbone-rearrangement PyMOL figure
(fig_pymol_backbone_2026.png) matching compose_pymol_postcutoff.py:
  a: 9PRE (Mar 2026, E. coli DsbA + A1CJH, 6.4 A cryptic flap — 100% blind Top-1)
  b: 9MJU (Jan 2026, Human WRN helicase + A1BL1, 17.1 A N/C-lobe hinge)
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
C_SLATE = "#5B6B7C"
C_ICE = "#557A9E"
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


def style_card(ax, img_path, letter, title, subtitle, callouts, legend_items, curved_arrow=None):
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
        0.0, 1.095, letter,
        transform=ax.transAxes, fontsize=14.0, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.048, 1.095, title,
        transform=ax.transAxes, fontsize=11.6, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.048, 1.032, subtitle,
        transform=ax.transAxes, fontsize=9.1,
        color=C_SUB, ha="left", va="bottom",
    )

    if curved_arrow is not None:
        p0, p1, rad, col = curved_arrow
        arr = patches.FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=4",
            transform=ax.transAxes,
            color=col, lw=1.8, alpha=0.90, zorder=7,
        )
        ax.add_patch(arr)

    for xy, txt_xy, label, col, ha in callouts:
        add_callout(ax, xy, txt_xy, label, col, ha=ha)

    if legend_items:
        n = len(legend_items)
        xs = np.linspace(0.025, 0.77, n) if n > 1 else [0.025]
        for x0, (col, txt) in zip(xs, legend_items):
            sw = patches.FancyBboxPatch(
                (x0, -0.105), 0.036, 0.042,
                boxstyle="round,pad=0.0,rounding_size=0.008",
                transform=ax.transAxes,
                facecolor=col, edgecolor="none", clip_on=False,
            )
            ax.add_patch(sw)
            ax.text(
                x0 + 0.047, -0.084, txt,
                transform=ax.transAxes, fontsize=8.6, color="#334155",
                ha="left", va="center", clip_on=False,
            )


def main():
    fig = plt.figure(figsize=(14.4, 6.6), dpi=300)
    fig.patch.set_facecolor("white")

    ax_a = fig.add_axes([0.022, 0.115, 0.465, 0.745])
    ax_b = fig.add_axes([0.513, 0.115, 0.465, 0.745])

    # Panel a: 9PRE (Mar 2026, E. coli DsbA + A1CJH — zoomed right into cryptic flap & pocket!)
    style_card(
        ax_a,
        os.path.join(RAW, "panel_9pre_2026.png"),
        letter="a",
        title="DsbA + A1CJH (9PRE, Mar 2026 — 6.4 Å cryptic flap)",
        subtitle="Zoomed into cryptic flap (res 24–38, 160–178) · blind Top-1 pose (1.12 Å, 0 clashes)",
        callouts=[
            ((0.33, 0.68), (0.77, 0.87), "Blind Top-1 steered\n(1.12 Å, 0 clashes)", C_TERRA, "center"),
            ((0.29, 0.78), (0.22, 0.89), "Crystal pose (9PRE)", C_PURPLE, "center"),
            ((0.38, 0.59), (0.79, 0.68), "Gating Phe36 / Glu24\n(swings open)", C_TEAL, "center"),
            ((0.62, 0.28), (0.81, 0.14), "Opened holo flap\n(~3.0 Å Ser169 shift)", C_TEAL, "center"),
            ((0.67, 0.41), (0.82, 0.48), "Closed apo flap\n(1FVK)", C_SLATE, "center"),
            ((0.44, 0.43), (0.23, 0.14), "Unsteered baseline\n(stuck 11.7 Å away)", C_SLATE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered ligand"),
            (C_PURPLE, "Crystal pose"),
            (C_TEAL, "Opened flap"),
            (C_SLATE, "Closed apo / unsteered"),
        ],
        curved_arrow=((0.67, 0.37), (0.64, 0.27), -0.22, C_TEAL),
    )

    # Panel b: 9MJU (Jan 2026, Human WRN helicase + A1BL1 — with Unsteered A1BL1 in closed trap)
    style_card(
        ax_b,
        os.path.join(RAW, "panel_9mju_2026.png"),
        letter="b",
        title="WRN helicase + A1BL1 (9MJU, Jan 2026 — 17.1 Å hinge)",
        subtitle="Inter-lobe softening swings C-lobe ~12 Å (2/30 <2 Å, 0.97 Å best; Top-1 6.34 Å, 0% clash)",
        callouts=[
            ((0.60, 0.72), (0.80, 0.88), "Anchored N-lobe\n(rigid, 1.0 Å)", C_ICE, "center"),
            ((0.26, 0.56), (0.18, 0.87), "Swung holo C-lobe\n(intact, 1.5 Å)", C_TEAL, "center"),
            ((0.66, 0.24), (0.81, 0.13), "Closed apo C-lobe\n(6YHR)", C_SLATE, "center"),
            ((0.52, 0.44), (0.80, 0.48), "Unsteered A1BL1\n(closed trap, 5.31 Å)", C_SLATE, "center"),
            ((0.44, 0.49), (0.20, 0.14), "Steered A1BL1\n(0.97 Å, 2/30 <2 Å)", C_TERRA, "center"),
            ((0.45, 0.51), (0.50, 0.88), "Crystal pose (9MJU)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered A1BL1"),
            (C_PURPLE, "Crystal 9MJU"),
            (C_TEAL, "Swung C-lobe"),
            (C_SLATE, "Closed apo / unsteered"),
        ],
        curved_arrow=((0.49, 0.24), (0.31, 0.30), -0.25, C_TEAL),
    )
    ax_b.text(
        0.41, 0.205, "~12 Å swing",
        transform=ax_b.transAxes, ha="center", va="center",
        fontsize=8.6, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=8,
    )

    out_path = os.path.join(OUT, "fig_pymol_backbone_2026.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
