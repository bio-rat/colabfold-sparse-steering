#!/usr/bin/env python3
"""Compose ray-traced PyMOL 3D cartoon + stick panels into publication-style
card-bordered figures with flat white pill callouts, thin leader lines, and
clean bottom color legends (matching Nature/Science visual standards).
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
C_CHAR = "#4A5568"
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
        fontsize=9.5, fontweight="semibold", color=color,
        bbox=dict(
            boxstyle="round,pad=0.34,rounding_size=0.22",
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

    # Subtle rounded border frame matching the reference cards
    rect = patches.FancyBboxPatch(
        (0.005, 0.005), 0.99, 0.99,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        transform=ax.transAxes,
        facecolor="none", edgecolor=C_BORDER, linewidth=1.3, zorder=10,
        clip_on=False,
    )
    ax.add_patch(rect)

    # Header above card (exact reference style: bold letter + bold title + subtle gray subtitle)
    ax.text(
        0.0, 1.075, letter,
        transform=ax.transAxes, fontsize=13.5, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.055, 1.075, title,
        transform=ax.transAxes, fontsize=11.5, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.055, 1.022, subtitle,
        transform=ax.transAxes, fontsize=9.2,
        color=C_SUB, ha="left", va="bottom",
    )

    if curved_arrow is not None:
        p0, p1, rad, col = curved_arrow
        arr = patches.FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.8",
            transform=ax.transAxes,
            color=col, lw=1.8, alpha=0.92, zorder=7,
        )
        ax.add_patch(arr)

    for xy, txt_xy, label, col, ha in callouts:
        add_callout(ax, xy, txt_xy, label, col, ha=ha)

    # Bottom clean color-swatch legend
    if legend_items:
        n = len(legend_items)
        xs = np.linspace(0.02, 0.76, n) if n == 4 else (np.linspace(0.04, 0.72, n) if n > 1 else [0.04])
        fs_leg = 8.3 if n == 4 else 8.8
        for x0, (col, txt) in zip(xs, legend_items):
            sw = patches.FancyBboxPatch(
                (x0, -0.088), 0.038, 0.036,
                boxstyle="round,pad=0.0,rounding_size=0.008",
                transform=ax.transAxes,
                facecolor=col, edgecolor="none", clip_on=False,
            )
            ax.add_patch(sw)
            ax.text(
                x0 + 0.048, -0.070, txt,
                transform=ax.transAxes, fontsize=fs_leg, color="#334155",
                ha="left", va="center", clip_on=False,
            )


def make_pockets_3x2():
    fig, axes = plt.subplots(3, 2, figsize=(13.6, 16.8), dpi=300)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.03, right=0.97, top=0.945, bottom=0.045, wspace=0.08, hspace=0.27)

    # Panel a: 1PZO Cryptic Pocket Opening (Attention Softening — single run, no masks)
    style_card(
        axes[0, 0],
        os.path.join(RAW, "panel_1pzo.png"),
        letter="a",
        title="TEM-1 + CBT (cryptic pocket opening)",
        subtitle="Attention softening (single run) · Pro194 shifts 8.3 Å (H11–H12 +3.06 Å)",
        callouts=[
            ((0.52, 0.45), (0.80, 0.87), "Closed apo H11\n(blocks pocket)", C_CHAR, "center"),
            ((0.56, 0.35), (0.80, 0.14), "Opened H11\n(Pro194 8.3 Å; +3.1 Å)", C_TEAL, "center"),
            ((0.49, 0.55), (0.20, 0.87), "Steered CBT", C_TERRA, "center"),
            ((0.43, 0.55), (0.19, 0.65), "Crystal 1PZO", C_PURPLE, "center"),
            ((0.26, 0.43), (0.22, 0.14), "Unsteered CBT\n(outside core)", C_SLATE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered CBT"),
            (C_PURPLE, "Crystal 1PZO"),
            (C_TEAL, "Opened H11"),
            (C_SLATE, "Unsteered / closed"),
        ],
        curved_arrow=((0.45, 0.47), (0.49, 0.31), 0.18, C_TEAL),
    )

    # Panel b: 2BXE 3-Pocket Walk (Iterative Pocket Blocking)
    style_card(
        axes[0, 1],
        os.path.join(RAW, "panel_2bxe.png"),
        letter="b",
        title="HSA + Diflunisal (3-pocket discovery)",
        subtitle="Iterative pocket blocking · mask found pocket(s) and re-run",
        callouts=[
            ((0.37, 0.41), (0.21, 0.25), "1st run (unsteered)\nSudlow II", C_STEEL, "center"),
            ((0.59, 0.46), (0.78, 0.64), "2nd run (mask site 1)\nSudlow I", C_TEAL, "center"),
            ((0.55, 0.32), (0.77, 0.18), "3rd run (mask 1+2)\nSite FA6", C_TERRA, "center"),
        ],
        legend_items=[
            (C_STEEL, "1st run (site 1)"),
            (C_TEAL, "2nd run (site 2)"),
            (C_TERRA, "3rd run (site 3)"),
        ],
    )

    # Panel c: 2OTY Same-Cavity Dipole Flip (Attention Softening — single run, no masks)
    style_card(
        axes[1, 0],
        os.path.join(RAW, "panel_2oty.png"),
        letter="c",
        title="T4 Lysozyme + 1,2-DCB (same-cavity flip)",
        subtitle="Attention softening (single run, no masks) · flips Cl dipole, zero clashes",
        callouts=[
            ((0.49, 0.64), (0.22, 0.85), "Unsteered · altLoc A", C_STEEL, "center"),
            ((0.61, 0.56), (0.79, 0.83), "Steered flip · altLoc C", C_TERRA, "center"),
            ((0.20, 0.36), (0.25, 0.13), "Pocket-lining sidechains", C_TEAL, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered altLoc C"),
            (C_STEEL, "Unsteered altLoc A"),
            (C_TEAL, "Pocket sidechains"),
        ],
    )

    # Panel d: 1VRT HIV-1 RT Cryptic NNRTI (Coupled Protein + Ligand Steering)
    style_card(
        axes[1, 1],
        os.path.join(RAW, "panel_1vrt.png"),
        letter="d",
        title="HIV-1 RT + Nevirapine (cryptic pocket)",
        subtitle="Coupled protein + ligand steering · opens deep NNRTI cavity",
        callouts=[
            ((0.48, 0.76), (0.23, 0.87), "Unsteered (displaced)", C_SLATE, "center"),
            ((0.47, 0.52), (0.20, 0.52), "Steered NVP", C_TERRA, "center"),
            ((0.52, 0.45), (0.81, 0.50), "Crystal pose", C_PURPLE, "center"),
            ((0.57, 0.58), (0.80, 0.80), "Cryptic pocket cavity", C_TEAL, "center"),
            ((0.64, 0.39), (0.78, 0.14), "Pocket sidechains", C_CHAR, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered NVP"),
            (C_PURPLE, "Crystal 1VRT"),
            (C_TEAL, "Cryptic cavity"),
            (C_CHAR, "Sidechains"),
        ],
    )

    # Panel e: 3PXQ CDK2 + Allosteric ANS (Coupled Protein + Ligand Steering)
    style_card(
        axes[2, 0],
        os.path.join(RAW, "panel_3pxq.png"),
        letter="e",
        title="CDK2 + Allosteric ANS (3PXQ)",
        subtitle="Coupled protein + ligand steering · unlocks allosteric Pocket B2",
        callouts=[
            ((0.46, 0.79), (0.22, 0.87), "Unsteered ANS\n(stuck in ATP cleft)", C_SLATE, "center"),
            ((0.56, 0.61), (0.80, 0.86), "Steered ANS\n(allosteric Pocket B2)", C_TERRA, "center"),
            ((0.57, 0.50), (0.82, 0.52), "Crystal 3PXQ\n(Pocket B2)", C_PURPLE, "center"),
            ((0.61, 0.31), (0.80, 0.14), "C-helix / pocket wall", C_TEAL, "center"),
            ((0.28, 0.52), (0.19, 0.20), "Shifted DFG / A-loop", C_TEAL, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered ANS"),
            (C_PURPLE, "Crystal 3PXQ"),
            (C_SLATE, "Unsteered"),
            (C_TEAL, "Pocket B2"),
        ],
    )

    # Panel f: 4W57 T4 Lysozyme L99A + n-butylbenzene (Coupled Protein + Ligand Steering)
    style_card(
        axes[2, 1],
        os.path.join(RAW, "panel_4w57.png"),
        letter="f",
        title="T4 Lysozyme L99A + n-butylbenzene (4W57)",
        subtitle="Coupled protein + ligand steering · opens F-helix & flips altB → altA (0% clash)",
        callouts=[
            ((0.51, 0.35), (0.22, 0.16), "Steered n-butylbenzene\n(opened alt A, 0.76 Å)", C_TERRA, "center"),
            ((0.54, 0.37), (0.80, 0.52), "Crystal 4W57 (alt A)", C_PURPLE, "center"),
            ((0.55, 0.31), (0.79, 0.16), "Unsteered N4B\n(closed alt B)", C_SLATE, "center"),
            ((0.48, 0.45), (0.21, 0.52), "Val111 gate shift", C_TEAL, "center"),
            ((0.40, 0.57), (0.77, 0.85), "Opened F-helix\n(2.6 Å shift)", C_TEAL, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered alt A"),
            (C_PURPLE, "Crystal 4W57"),
            (C_TEAL, "Opened F-helix"),
            (C_SLATE, "Unsteered alt B"),
        ],
        curved_arrow=((0.49, 0.56), (0.42, 0.60), 0.18, C_TEAL),
    )

    out_path = os.path.join(OUT, "fig_pymol_pockets.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


def make_serca_panel():
    serca_raw = os.path.join(RAW, "panel_serca.png")
    if not os.path.exists(serca_raw):
        print("SKIP serca (not ready yet)")
        return
    # Side-by-side: PyMOL 3D SERCA E1 vs E2 cartoon + clean SERCA dial chart!
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.14, wspace=0.14)

    style_card(
        ax_l,
        serca_raw,
        letter="a",
        title="SERCA Ca²⁺ pump: open E1 → closed E2",
        subtitle="Sparse attention unlocks the hidden E2 state (aligned on TM helices)",
        callouts=[
            ((0.33, 0.52), (0.22, 0.86), "Conserved TM core", C_TEAL, "center"),
            ((0.66, 0.65), (0.79, 0.86), "Closed E2 (sparse)", C_TERRA, "center"),
            ((0.65, 0.24), (0.79, 0.14), "Open E1 (dense)", C_STEEL, "center"),
        ],
        legend_items=[
            (C_TERRA, "Closed E2 (A/N)"),
            (C_STEEL, "Open E1"),
            (C_TEAL, "TM core"),
        ],
    )

    # Panel b: Clean lean SERCA dial curve matching reference chart style!
    thr8 = [0, 75, 90, 95, 105, 115, 120]
    e2_8 = [6.7, 26.7, 66.7, 53.3, 80.0, 86.7, 93.3]
    thr16 = [0, 60, 75, 90, 105, 120]
    e2_16 = [0.0, 33.3, 66.7, 66.7, 93.3, 100.0]

    ax_r.axvspan(55, 97, color="#E8F5F3", alpha=0.8, zorder=0, label="8-bit safe zone (≤95)")
    ax_r.axvline(60, color=C_TERRA, ls=":", lw=1.4, alpha=0.85, label="16-bit Pareto limit (60)")
    ax_r.plot(thr8, e2_8, "-o", color=C_STEEL, lw=2.4, ms=7.5, mfc=C_STEEL, mec="white", mew=1.2, label="8-bit Pairformer")
    ax_r.plot(thr16, e2_16, "--s", color=C_TERRA, lw=2.4, ms=7.0, mfc=C_TERRA, mec="white", mew=1.2, label="16-bit Pairformer")
    ax_r.set_xlim(-6, 128)
    ax_r.set_ylim(-5, 108)
    ax_r.set_xticks([0, 60, 75, 90, 95, 105, 120])
    ax_r.set_xticklabels(["Dense", "60", "75", "90", "95", "105", "120"])
    ax_r.set_xlabel("Sparsity threshold THR (%) [co-varied FLOOR 70→50]", fontsize=9.6, fontweight="semibold", color="#1F2937")
    ax_r.set_ylabel("SERCA E2 conformation share (%)", fontsize=10, fontweight="semibold", color="#1F2937")
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.spines["left"].set_color("#94A3B8")
    ax_r.spines["bottom"].set_color("#94A3B8")
    ax_r.grid(axis="y", ls=":", color="#CBD5E1", alpha=0.8)
    ax_r.legend(frameon=False, loc="upper left", fontsize=8.6)
    ax_r.text(-0.12, 1.075, "b", transform=ax_r.transAxes, fontsize=13.5, fontweight="bold", color="#111827")
    ax_r.text(-0.04, 1.075, "Sparsity acts as a continuous dial", transform=ax_r.transAxes, fontsize=11.5, fontweight="bold", color="#111827")
    ax_r.text(-0.04, 1.022, "Smooth E1 → E2 shift (8-bit dips at 95; 16-bit cliff past 60)", transform=ax_r.transAxes, fontsize=8.8, color=C_SUB)

    out_path = os.path.join(OUT, "fig_pymol_serca.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


if __name__ == "__main__":
    make_pockets_3x2()
    make_serca_panel()
