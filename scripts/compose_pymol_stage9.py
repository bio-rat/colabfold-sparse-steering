#!/usr/bin/env python3
"""Compose the two 2x2 publication-grade Stage 9 PyMOL figures matching our
Nature rounded-card aesthetic (compose_pymol_backbone_2026.py):

1. fig_pymol_stage9_competition.png (Figure 7):
   a: HSP90a — 1.7 nM Luminespib (2GJ) vs 20 uM ADP (6LTI / 1BYQ)
   b: DHFR — Reversible 30/30 toggle: 5 pM MTX vs 180-deg flipped 40 nM FOL (1U72 / 2W3M)
   c: ABL1 — Two drugs in two pockets 28 A apart: Nilotinib + Asciminib (5MO4)
   d: PPARg — Cooperative 2x T2384 dual-ligand stacking in one pocket (3K8S)

2. fig_pymol_stage9_switches_ab.png (Figure 8):
   a: EGFR (36JV, Dec 2026) — aC-in (9PMZ) -> aC-out switch + A1DJT (14x clean boost)
   b: KRas G12V + Nanobody 84 (8BE3) — 100% blind antibody-antigen rescue (DockQ 0.541)
   c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026) — Neomorphic molecular glue (DockQ 0.815)
   d: Arf1-Sec7-GDP + Brefeldin A (1S9D) — Interfacial uncompetitive wedge (0.78 A)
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
        fontsize=9.0, fontweight="semibold", color=color,
        bbox=dict(
            boxstyle="round,pad=0.32,rounding_size=0.22",
            facecolor="white", edgecolor="#D8E1EA", linewidth=0.95, alpha=0.96,
        ),
        zorder=8,
    )


def style_card(ax, img_path, letter, title, subtitle, callouts, legend_items, curved_arrow=None, arrow_label=None):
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
        0.0, 1.092, letter,
        transform=ax.transAxes, fontsize=14.0, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.044, 1.092, title,
        transform=ax.transAxes, fontsize=11.3, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.044, 1.030, subtitle,
        transform=ax.transAxes, fontsize=8.9,
        color=C_SUB, ha="left", va="bottom",
    )

    if curved_arrow is not None:
        p0, p1, rad, col = curved_arrow
        arr = patches.FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=4.2",
            transform=ax.transAxes,
            color=col, lw=2.0, alpha=0.92, zorder=7,
        )
        ax.add_patch(arr)
        if arrow_label is not None:
            lx, ly, ltxt = arrow_label
            ax.text(
                lx, ly, ltxt,
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.18", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=8,
            )

    for xy, txt_xy, label, col, ha in callouts:
        add_callout(ax, xy, txt_xy, label, col, ha=ha)

    if legend_items:
        n = len(legend_items)
        xs = np.linspace(0.02, 0.76, n) if n > 1 else [0.02]
        for x0, (col, txt) in zip(xs, legend_items):
            sw = patches.FancyBboxPatch(
                (x0, -0.095), 0.034, 0.038,
                boxstyle="round,pad=0.0,rounding_size=0.008",
                transform=ax.transAxes,
                facecolor=col, edgecolor="none", clip_on=False,
            )
            ax.add_patch(sw)
            ax.text(
                x0 + 0.044, -0.076, txt,
                transform=ax.transAxes, fontsize=8.3, color="#334155",
                ha="left", va="center", clip_on=False,
            )


def make_grid_axes(fig):
    """2x2 grid with generous vertical breathing room for titles + legend bars."""
    w, h = 0.465, 0.375
    x_left, x_right = 0.022, 0.513
    y_top, y_bot = 0.555, 0.055
    return (
        fig.add_axes([x_left, y_top, w, h]),
        fig.add_axes([x_right, y_top, w, h]),
        fig.add_axes([x_left, y_bot, w, h]),
        fig.add_axes([x_right, y_bot, w, h]),
    )


def compose_fig7():
    fig = plt.figure(figsize=(14.6, 12.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax_a, ax_b, ax_c, ax_d = make_grid_axes(fig)

    # Panel a: HSP90a (6LTI / 1BYQ)
    style_card(
        ax_a,
        os.path.join(RAW, "panel_s9_hsp90.png"),
        letter="a",
        title="HSP90α: Luminespib (1.7 nM) vs ADP (20 µM) (6LTI / 1BYQ)",
        subtitle="ADP-only steering rescues 10,000× tighter drug 30/30 (0.43 Å, pLDDT 71 → 94, 0% LL clash)",
        callouts=[
            ((0.35, 0.56), (0.21, 0.87), "Unsteered Luminespib\n(ejected, 0/30)", C_SLATE, "center"),
            ((0.51, 0.49), (0.22, 0.14), "Unsteered ADP\n(memorized, 20/30)", C_TEAL, "center"),
            ((0.61, 0.58), (0.81, 0.86), "Steered Luminespib\n(0.43 Å, 30/30)", C_TERRA, "center"),
            ((0.57, 0.44), (0.81, 0.14), "Crystal pose (6LTI)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered 2GJ"),
            (C_PURPLE, "Crystal 6LTI"),
            (C_TEAL, "Unsteered ADP"),
            (C_SLATE, "Ejected 2GJ"),
        ],
    )

    # Panel b: DHFR (1U72 / 2W3M) — with unsteered ejected FOL shown!
    style_card(
        ax_b,
        os.path.join(RAW, "panel_s9_dhfr.png"),
        letter="b",
        title="DHFR: Reversible MTX vs FOL Toggle (1U72 / 2W3M)",
        subtitle="30/30 toggle (0% clash); note ConfidenceHead ranks weaker FOL > MTX (0.920 vs 0.897)",
        callouts=[
            ((0.34, 0.59), (0.20, 0.87), "Native NADPH\n(untouched cofactor)", C_ICE, "center"),
            ((0.64, 0.72), (0.81, 0.87), "Unsteered FOL\n(ejected, 13.8 Å)", C_SLATE, "center"),
            ((0.52, 0.44), (0.21, 0.14), "Steered MTX (0.32 Å)\n& 180° FOL (0.23 Å)", C_TERRA, "center"),
            ((0.62, 0.35), (0.80, 0.14), "Crystals 1U72 / 2W3M", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered MTX"),
            (C_TEAL, "Steered FOL"),
            (C_SLATE, "Unsteered FOL"),
            (C_PURPLE, "Crystal poses"),
        ],
    )

    # Panel c: ABL1 (7N9G — true dual-pocket steering win!)
    style_card(
        ax_c,
        os.path.join(RAW, "panel_s9_abl1.png"),
        letter="c",
        title="ABL1: Dasatinib + Imatinib (7N9G, True Dual-Pocket Win)",
        subtitle="Steered Imatinib relocates ~26.5 Å into myristoyl site (COM 1.00 Å, pLDDT 48.8 → 74.2)",
        callouts=[
            ((0.40, 0.57), (0.20, 0.86), "ATP pocket: Dasatinib\n(1N1, native 0.60 Å)", C_TEAL, "center"),
            ((0.65, 0.69), (0.81, 0.86), "Steered Imatinib (STI)\n+ Crystal 7N9G (2.33 Å)", C_TERRA, "center"),
            ((0.52, 0.63), (0.81, 0.47), "~26.5 Å pocket\nseparation", C_SLATE, "center"),
            ((0.45, 0.28), (0.21, 0.15), "Unsteered Imatinib\n(jammed off-pocket)", C_SLATE, "center"),
        ],
        legend_items=[
            (C_TEAL, "Dasatinib (ATP)"),
            (C_TERRA, "Steered STI (Myr)"),
            (C_SLATE, "Unsteered STI"),
            (C_PURPLE, "Crystal 7N9G"),
        ],
    )

    # Panel d: PPARg (3K8S) — honest stoichiometry lesson!
    style_card(
        ax_d,
        os.path.join(RAW, "panel_s9_pparg.png"),
        letter="d",
        title="PPARγ + 2× T2384 (3K8S) — Stoichiometry Lesson (Not Steering)",
        subtitle="2:1 stoichiometry (unsteered 6/30, 0.67 Å) unlocks siteB — beats steered (5/30) & 1:1 (0/30)",
        callouts=[
            ((0.39, 0.50), (0.21, 0.87), "2:1 Copy 2: siteB omega\n(unsteered 6/30, 0.67 Å)", C_TERRA, "center"),
            ((0.57, 0.57), (0.80, 0.87), "2:1 Copy 1: siteA arm\n(cooperative stack)", C_TEAL, "center"),
            ((0.58, 0.45), (0.80, 0.14), "1:1 Unsteered baseline\n(Site A only; 0/30 siteB)", C_SLATE, "center"),
            ((0.26, 0.53), (0.22, 0.14), "Crystal 3K8S Chain B\n(both Z27 copies)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "2:1 Copy 2 (siteB)"),
            (C_TEAL, "2:1 Copy 1 (siteA)"),
            (C_SLATE, "1:1 Unsteered"),
            (C_PURPLE, "Crystal 3K8S"),
        ],
    )

    out_path = os.path.join(OUT, "fig_pymol_stage9_competition.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


def compose_fig8():
    fig = plt.figure(figsize=(14.6, 12.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax_a, ax_b, ax_c, ax_d = make_grid_axes(fig)

    # Panel a: EGFR 36JV (Dec 2026) — ACTUAL unsteered OpenBind-0 baseline!
    style_card(
        ax_a,
        os.path.join(RAW, "panel_s9_egfr.png"),
        letter="a",
        title="EGFR + A1DJT (36JV, Dec 2026 — αC-Helix Sharpening)",
        subtitle="Unsteered already 25/30 αC-out (2.56 Å); steering sharpens to 1.34 Å & 14/30 <2 Å (53% arm clash)",
        callouts=[
            ((0.54, 0.58), (0.80, 0.87), "Steered αC-out helix\n(1.34 Å mean, 30/30)", C_TEAL, "center"),
            ((0.57, 0.39), (0.80, 0.14), "Unsteered OpenBind-0 αC\n(already 25/30 αC-out)", C_SLATE, "center"),
            ((0.40, 0.57), (0.21, 0.87), "Steered A1DJT (0.95 Å;\n53% arm clash)", C_TERRA, "center"),
            ((0.43, 0.45), (0.21, 0.14), "Unsteered A1DJT (2.46 Å\nmean) & Crystal 36JV", C_SLATE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered A1DJT"),
            (C_SLATE, "Unsteered OB0"),
            (C_TEAL, "Steered αC-out"),
            (C_PURPLE, "Crystal 36JV"),
        ],
    )

    # Panel b: KRas G12V + Nanobody 84 (8BE3)
    style_card(
        ax_b,
        os.path.join(RAW, "panel_s9_8be3.png"),
        letter="b",
        title="KRas G12V + Nanobody 84 (8BE3) — Blind Rescue (1/30 Pose)",
        subtitle="1/30 blind Medium CAPRI (DockQ 0.541); blind Top-1 stays Incorrect (0.136)",
        callouts=[
            ((0.33, 0.50), (0.18, 0.86), "Unsteered Nb84\n(decoy, DockQ 0.009)", C_SLATE, "center"),
            ((0.50, 0.57), (0.50, 0.87), "KRas G12V + GDP\n(intact, 1.0 Å)", C_ICE, "center"),
            ((0.64, 0.57), (0.81, 0.86), "Blind steered Nb84\n(1/30 Med DockQ 0.541)", C_TEAL, "center"),
            ((0.64, 0.44), (0.78, 0.14), "Crystal 8BE3 Nb84\n(Switch-I epitope)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TEAL, "Blind steered Nb84"),
            (C_PURPLE, "Crystal Nb84"),
            (C_SLATE, "Unsteered decoy"),
            (C_ICE, "KRas G12V + GDP"),
        ],
        curved_arrow=((0.34, 0.36), (0.62, 0.36), 0.26, C_TEAL),
        arrow_label=(0.48, 0.24, "~59 Å (1/30)"),
    )

    # Panel c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026 — Marginal/Exploratory)
    style_card(
        ax_c,
        os.path.join(RAW, "panel_s9_36jm.png"),
        letter="c",
        title="KRAS Q61H + CypA + A1AOL (36JM — Exploratory)",
        subtitle="Unsteered already 0.682 / 1.45 Å (3/30 clean); steered 1/30 High (0.815), 2/30 clean",
        callouts=[
            ((0.30, 0.56), (0.20, 0.87), "Cyclophilin A (CypA)", C_TEAL, "center"),
            ((0.72, 0.54), (0.80, 0.87), "KRAS Q61H + GNP", C_ICE, "center"),
            ((0.46, 0.52), (0.21, 0.14), "Steered A1AOL (1.24 Å)\n& Crystal 36JM", C_TERRA, "center"),
            ((0.48, 0.46), (0.79, 0.14), "Unsteered A1AOL\n(already 1.45 Å, 3/30)", C_SLATE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered A1AOL"),
            (C_SLATE, "Unsteered A1AOL"),
            (C_PURPLE, "Crystal 36JM"),
            (C_TEAL, "CypA / KRAS"),
        ],
    )

    # Panel d: Arf1-Sec7-GDP + Brefeldin A (1S9D — Marginal/Exploratory)
    style_card(
        ax_d,
        os.path.join(RAW, "panel_s9_1s9d.png"),
        letter="d",
        title="Arf1–Sec7–GDP + Brefeldin A (1S9D — Exploratory)",
        subtitle="Unsteered already 1.18 Å (3/30, 63% clash) vs steered 0.78 Å (4/30, 37% clash)",
        callouts=[
            ((0.31, 0.56), (0.20, 0.87), "Sec7 domain", C_TEAL, "center"),
            ((0.67, 0.58), (0.81, 0.87), "Arf1 + native GDP", C_ICE, "center"),
            ((0.54, 0.45), (0.21, 0.14), "Steered AFB (0.78 Å)\n& Crystal 1S9D", C_TERRA, "center"),
            ((0.54, 0.42), (0.79, 0.14), "Unsteered AFB\n(already 1.18 Å, 3/30)", C_SLATE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered AFB"),
            (C_SLATE, "Unsteered AFB"),
            (C_PURPLE, "Crystal 1S9D"),
            (C_TEAL, "Sec7 / Arf1"),
        ],
    )

    out_path = os.path.join(OUT, "fig_pymol_stage9_switches_ab.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


def main():
    compose_fig7()
    compose_fig8()


if __name__ == "__main__":
    main()
