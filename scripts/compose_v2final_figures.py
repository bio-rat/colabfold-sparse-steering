#!/usr/bin/env python3
"""Compose all 5 publication-grade Nature-style figures for colabfold-sparse-steering
from fresh Steer v2-Final PyMOL renders (figures/pymol_raw_v2final/) and exact JSON metrics
(data/unified_v2final_results.json, altpose_bench/results/sparse_limit_map.json,
altpose_bench/results/serca_controls/genie_rand_serca_scores.json).

Prerequisites:
  - Python: numpy, matplotlib, pillow
  - Raw 3D PyMOL renders in figures/pymol_raw_v2final/ (generated via scripts/render_pymol_v2final.py)

Outputs in colabfold-sparse-steering/figures/:
  - fig1_conformational_ensembles.png
  - fig2_cryptic_allosteric_pockets.png
  - fig3_complexes_glue_abag_pmhc.png
  - fig4_casp16_blind_headtohead.png
  - fig5_transfer_safety_controls.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO.parent
RAW = REPO / "figures" / "pymol_raw_v2final"
OUT = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)

_REPO_UNIFIED = REPO / "data" / "unified_v2final_results.json"
_EXT_UNIFIED = ROOT / "altpose_bench/ligand_steering/stage15_final/unified_rerun/unified_v2final_results.json"
UNIFIED_JSON = _REPO_UNIFIED if _REPO_UNIFIED.exists() else _EXT_UNIFIED
LMAP_JSON = REPO / "altpose_bench/results/sparse_limit_map.json"
GENIE_JSON = REPO / "altpose_bench/results/serca_controls/genie_rand_serca_scores.json"

# Consistent Nature + Okabe-Ito colorblind-safe palette
C_TEAL = "#0F8B8D"      # Steer v2-Final
C_GOLD = "#C88A0E"      # Crystal GT (darker amber for crisp text legibility on white)
C_GOLD_SW = "#D99E1B"   # Crystal GT swatch
C_CORAL = "#D65A5A"     # Unsteered baseline
C_STEEL = "#4A78A8"     # Secondary crystal state / AF3-Server
C_BLUE = "#0072B2"      # Okabe-Ito Blue
C_LIGHT_BLUE = "#93C5FD"  # Unsteered 9BT4 bar
C_LIGHT_TEAL = "#99D5D6"  # Unsteered 2BXG bar
C_ORANGE = "#E69F00"    # Okabe-Ito Orange
C_VERM = "#D55E00"      # Okabe-Ito Vermilion
C_GREEN = "#009E73"     # Okabe-Ito Bluish Green
C_PURPLE = "#7E57C2"    # CASP16 Rank #1
C_SLATE = "#475569"
C_SUB = "#52606D"
C_BORDER = "#CBD5E1"
C_DARK = "#0F172A"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.6,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def style_3d_card(ax, img_path, letter, title, subtitle, legend_items=None):
    """Render a clean borderless-badge 3D PyMOL card with matched-tier header and swatches."""
    img = np.asarray(Image.open(img_path).convert("RGB"))
    ax.imshow(img, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    rect = patches.FancyBboxPatch(
        (0.004, 0.004), 0.992, 0.992,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        transform=ax.transAxes,
        facecolor="none", edgecolor=C_BORDER, linewidth=1.25, zorder=10,
        clip_on=False,
    )
    ax.add_patch(rect)

    # Panel header above card (zero redundant boxed pill badges inside the 3D view)
    ax.text(
        0.0, 1.085, letter,
        transform=ax.transAxes, fontsize=13.5, fontweight="bold",
        color=C_DARK, ha="left", va="bottom",
    )
    ax.text(
        0.055, 1.085, title,
        transform=ax.transAxes, fontsize=10.8, fontweight="bold",
        color=C_DARK, ha="left", va="bottom",
    )
    ax.text(
        0.055, 1.022, subtitle,
        transform=ax.transAxes, fontsize=8.3,
        color=C_SUB, ha="left", va="bottom",
    )

    if legend_items:
        n = len(legend_items)
        xs = np.linspace(0.02, 0.74, n) if n == 4 else (np.linspace(0.04, 0.68, n) if n > 1 else [0.04])
        fs_leg = 8.1 if n == 4 else 8.5
        for x0, (col, txt) in zip(xs, legend_items):
            sw = patches.FancyBboxPatch(
                (x0, -0.088), 0.036, 0.034,
                boxstyle="round,pad=0.0,rounding_size=0.007",
                transform=ax.transAxes,
                facecolor=col, edgecolor="none", clip_on=False,
            )
            ax.add_patch(sw)
            ax.text(
                x0 + 0.046, -0.071, txt,
                transform=ax.transAxes, fontsize=fs_leg, color="#334155",
                ha="left", va="center", clip_on=False,
            )


def add_fig_title(fig, title, subtitle=None, y=0.985):
    fig_h = fig.get_figheight()
    fig.text(0.025, y, title, fontsize=14.0, fontweight="bold", color=C_DARK, ha="left", va="top")
    if subtitle:
        dy = 0.30 / fig_h
        fig.text(0.025, y - dy, subtitle, fontsize=9.4, color=C_SUB, ha="left", va="top")


# ---------------------------------------------------------------------------
# FIGURE 1: CONFORMATIONAL ENSEMBLES (3-PANEL: SERCA 3D + ABL1 3D + DIAL/CONTROLS)
# ---------------------------------------------------------------------------

def make_fig1():
    lmap = json.loads(LMAP_JSON.read_text())
    genie = json.loads(GENIE_JSON.read_text())
    by_arm = {r["arm"]: r for r in lmap["8a2"] + lmap["16a2"]}

    fig = plt.figure(figsize=(16.8, 5.9), dpi=300)
    fig.patch.set_facecolor("white")
    add_fig_title(
        fig,
        "Figure 1. Conformational Ensembles Without MSA Subsampling",
        "Full-MSA attention steering shifts conformational sampling toward hidden crystal states with 0% Cα clashes; matched-popcount random masking collapses the fold.",
        y=0.98,
    )

    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.18], left=0.025, right=0.985, top=0.80, bottom=0.14, wspace=0.15)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    style_3d_card(
        ax_a,
        RAW / "p1a_serca.png",
        letter="a",
        title="SERCA Ca²⁺-ATPase (1SU4 E1 → 3B9B E2)",
        subtitle="Unst TM_ens 0.737 → conf d=0.5 0.767 / thr50 0.785 (E2 TM 0.823, 0% Cα clash)",
        legend_items=[
            (C_STEEL, "Crystal E1"),
            (C_GOLD_SW, "Crystal E2"),
            (C_CORAL, "Unsteered"),
            (C_TEAL, "Steered (thr50)"),
        ],
    )

    style_3d_card(
        ax_b,
        RAW / "p1b_abl1.png",
        letter="b",
        title="ABL1 Kinase (2GQG DFG-in ↔ 1IEP DFG-out)",
        subtitle="Unst 1.14 / 3.56 Å (29/0 <3 Å) → conf d=0.5 1.11 / 1.72 Å (28/1 <3 Å, 0% clash)",
        legend_items=[
            (C_STEEL, "2GQG DFG-in"),
            (C_GOLD_SW, "1IEP DFG-out"),
            (C_CORAL, "Unsteered"),
            (C_TEAL, "Steer conf d=0.5"),
        ],
    )

    # Panel c: SERCA Conformational Switching vs Matched-Popcount Random-Mask Collapse
    arms8 = [
        ("dense8", "Dense"),
        ("c358_8", "(70, 75)"),
        ("sp8_f70_t90", "(70, 90)"),
        ("sp8_f65_t95", "(65, 95)"),
        ("sp8_f60_t105", "(60, 105)"),
        ("sp8_f55_t115", "(55, 115)"),
    ]
    def e2_pct(k):
        a, b = map(int, by_arm[k]["serca_e1_e2"].split(":"))
        return 100.0 * b / (a + b)

    x8 = np.arange(len(arms8), dtype=float)
    y8 = np.array([e2_pct(k) for k, _ in arms8])

    ax_c.axvspan(0.65, 3.35, color=C_TEAL, alpha=0.10, label="Safe sparse window (N=15/arm)")
    ax_c.plot(x8, y8, "-o", color=C_TEAL, lw=2.4, ms=7.0, label="Steered E2 state share (%)", zorder=4)
    for xi, yi in zip(x8, y8):
        off = -7.5 if (xi == 3 or yi >= 84) else 4.5
        ax_c.text(xi, yi + off, f"{yi:.0f}%", ha="center", va="bottom" if off > 0 else "top",
                  fontsize=8.0, fontweight="bold", color=C_TEAL)

    rand_plddt = 0.5 * (genie["c358_rand1"]["combined_60"]["mean_plddt"] + genie["c358_rand2"]["combined_60"]["mean_plddt"])
    rand_clash = 0.5 * (genie["c358_rand1"]["combined_60"]["mean_clashes"] + genie["c358_rand2"]["combined_60"]["mean_clashes"])

    # Matched-popcount control callout using matching heavy-atom clashes/fold units (c358_live: 3.0 vs random: 10.8)
    ax_c.text(
        0.03, 0.96,
        f"Matched-Popcount Control (N=60, same keep ratio):\n"
        f"  • c358_live sparse: pLDDT 84.7 · 3.0 clashes/fold\n"
        f"  • Random mask:     pLDDT {rand_plddt:.1f} · {rand_clash:.1f} clashes/fold",
        transform=ax_c.transAxes, ha="left", va="top",
        fontsize=7.3, fontweight="semibold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor=C_VERM, lw=0.9, alpha=0.96),
        zorder=6,
    )

    ax_c.set_xlabel("C358 Sparse (FLOOR, THR) Setting")
    ax_c.set_ylabel("SERCA E2 State Share (% of folds)", color=C_TEAL)
    ax_c.set_ylim(-4, 104)
    ax_c.set_xlim(-0.35, 5.4)
    ax_c.set_xticks(x8)
    ax_c.set_xticklabels([lbl for _, lbl in arms8], fontsize=8.1)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    despine(ax_c)
    ax_c.grid(axis="y", ls="--", alpha=0.25)

    ax_c.text(-0.08, 1.085, "c", transform=ax_c.transAxes, fontsize=13.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_c.text(-0.01, 1.085, "Conformational Switching vs Random-Mask Collapse", transform=ax_c.transAxes, fontsize=10.4, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_c.text(-0.01, 1.022, "Selective weak-contact pruning (3.0 heavy-atom clashes) vs random collapse (10.8)", transform=ax_c.transAxes, fontsize=8.0, color=C_SUB, ha="left", va="bottom")
    ax_c.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.95)

    out_path = OUT / "fig1_conformational_ensembles.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[FIG1] Saved {out_path}")


# ---------------------------------------------------------------------------
# FIGURE 2: CRYPTIC & ALLOSTERIC POCKETS (2x2 PYMOL COMPOSITE)
# ---------------------------------------------------------------------------

def make_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.8), dpi=300)
    fig.patch.set_facecolor("white")
    add_fig_title(
        fig,
        "Figure 2. Cryptic and Allosteric Pocket Rescue (Steer v2-Final)",
        "Crystal GT (gold), Unsteered baseline (coral), and Steer v2-Final (teal) with matched rank tiers from data/unified_v2final_results.json.",
        y=0.985,
    )
    plt.subplots_adjust(left=0.03, right=0.97, top=0.885, bottom=0.06, wspace=0.09, hspace=0.28)

    leg = [
        (C_GOLD_SW, "Crystal GT"),
        (C_CORAL, "Unsteered decoy"),
        (C_TEAL, "Steer v2-Final"),
    ]

    style_3d_card(
        axes[0, 0],
        RAW / "p2a_8c1e.png",
        letter="a",
        title="8C1E — Aurora-A Allosteric Pocket vs ATP Decoy",
        subtitle="Unst M1 22.21 / B5 1.37 Å (2/30 <2 Å) → pocket r2 B5 0.98 / B30 0.55 Å (16/30, 0% clash)",
        legend_items=leg,
    )

    style_3d_card(
        axes[0, 1],
        RAW / "p2b_8tk3.png",
        letter="b",
        title="8TK3 — Post-Cutoff Cryptic Pocket",
        subtitle="Unst B5 13.88 Å (0/30 <2 Å) → auto B5 1.53 / B30 0.88 Å (6/30 <2 Å; M1 16.88→28.77 Å)",
        legend_items=leg,
    )

    style_3d_card(
        axes[1, 0],
        RAW / "p2c_1s9d.png",
        letter="c",
        title="1S9D — Arf1–Sec7 Brefeldin-A Interfacial Wedge",
        subtitle="Unst M1 10.93 Å (63.3% clash) → pocket r2 M1 1.09 Å (10/30 <2 Å, 0.0% clash)",
        legend_items=leg,
    )

    style_3d_card(
        axes[1, 1],
        RAW / "p2d_1vrt.png",
        letter="d",
        title="1VRT — HIV-1 RT Nevirapine Cryptic Pocket",
        subtitle="Unst B30 4.38 Å (76.7% clash, 0/30) → auto B30 1.81 Å (33.3% clash, −43.4 pp)",
        legend_items=leg,
    )

    out_path = OUT / "fig2_cryptic_allosteric_pockets.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[FIG2] Saved {out_path}")


# ---------------------------------------------------------------------------
# FIGURE 3: COMPLEXES — MOLECULAR GLUE, EGFR, AB-AG, KRAS pMHC (2x2 PYMOL)
# ---------------------------------------------------------------------------

def make_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.8), dpi=300)
    fig.patch.set_facecolor("white")
    add_fig_title(
        fig,
        "Figure 3. Molecular Glues, Multi-Ligand Kinases, Antibody–Antigen, and KRAS pMHC",
        "Crystal GT (gold), Unsteered baseline (coral), and Steer v2-Final (teal) with single-arm metrics and matched rank tiers.",
        y=0.985,
    )
    plt.subplots_adjust(left=0.03, right=0.97, top=0.885, bottom=0.06, wspace=0.09, hspace=0.28)

    leg_lig = [
        (C_GOLD_SW, "Crystal GT"),
        (C_CORAL, "Unsteered"),
        (C_TEAL, "Steer v2-Final"),
    ]

    style_3d_card(
        axes[0, 0],
        RAW / "p3a_8vl9.png",
        letter="a",
        title="8VL9 — VHL–EloBC–CDO1 Molecular Glue",
        subtitle="Unst M1 1.90 / B30 1.00 Å (13.3% clash) → auto M1 1.14 / B30 0.57 Å (18/30, 3.3% clash)",
        legend_items=leg_lig,
    )

    style_3d_card(
        axes[0, 1],
        RAW / "p3b_36jv.png",
        letter="b",
        title="36JV — EGFR αC-Out Multi-Ligand Kinase",
        subtitle="Unst B30 1.94 Å (10.0% clash; v1 56.7%) → auto 1.40 Å (3.3%) / multiligand 1.89 Å (0.0%)",
        legend_items=leg_lig,
    )

    style_3d_card(
        axes[1, 0],
        RAW / "p3c_8be3.png",
        letter="c",
        title="8BE3 — KRAS–Nb84 Antibody–Antigen Rescue",
        subtitle="Unst B30 0.217 (0/100 Acc) → interface B30 0.619 (Medium; blind B5 = 0.011 ranking gap)",
        legend_items=[
            (C_GOLD_SW, "Crystal Nb84"),
            (C_CORAL, "Unsteered Nb84 (decoy)"),
            (C_TEAL, "Steer v2-Final Nb84"),
        ],
    )

    style_3d_card(
        axes[1, 1],
        RAW / "p3d_7ow6.png",
        letter="d",
        title="7OW6 — KRAS G12D pMHC–TCR Peptide Register",
        subtitle="Unst M1 1.88 / B5 0.30 Å → interface M1 0.31 / B5 0.31 Å (sub-Ångström M1 lock)",
        legend_items=[
            (C_GOLD_SW, "Crystal G12D pep"),
            (C_CORAL, "Unsteered M1 (1.88 Å)"),
            (C_TEAL, "Steer v2-Final M1 (0.31 Å)"),
        ],
    )

    out_path = OUT / "fig3_complexes_glue_abag_pmhc.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[FIG3] Saved {out_path}")


# ---------------------------------------------------------------------------
# FIGURE 4: CASP16 BLIND HEAD-TO-HEAD (4 PYMOL PANELS + 1 BAR CHART)
# ---------------------------------------------------------------------------

def make_fig4():
    data = json.loads(UNIFIED_JSON.read_text())["suite_e_casp16"]

    fig = plt.figure(figsize=(15.4, 15.8), dpi=300)
    fig.patch.set_facecolor("white")
    add_fig_title(
        fig,
        "Figure 4. 100% Blind CASP16 Head-to-Head vs AF3-Server and Rank #1",
        "Default Steer v2-Final (auto d=0.5, zero tuning): beats AF3-Server on 7/10 unique targets (8/12 runs) & Rank #1 on 2/10; unsteered edges steered on L4004 B5, T1214 & L1015 M1.",
        y=0.988,
    )

    gs = gridspec.GridSpec(3, 2, height_ratios=[1.0, 1.0, 0.94], left=0.04, right=0.97, top=0.915, bottom=0.075, wspace=0.09, hspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, :])

    leg_lig = [(C_GOLD_SW, "Crystal GT"), (C_CORAL, "Unsteered"), (C_TEAL, "Steer v2-Final (auto)")]

    style_3d_card(
        ax_a,
        RAW / "p4a_l4026.png",
        letter="a",
        title="L4026 / 9RJ8 — Hard Ligand (Beats CASP16 #1)",
        subtitle="Unst M1 0.833 → Blind Steer M1 0.936 (0.51 Å) > Rank #1 (0.757) & AF3 (0.630)",
        legend_items=leg_lig,
    )

    style_3d_card(
        ax_b,
        RAW / "p4b_l4004.png",
        letter="b",
        title="L4004 / 9RI0 — Hard Ligand (0/25 Groups ≤2 Å)",
        subtitle="Unst M1 0.339 / B5 0.735 → Blind Steer M1 0.389 / B5 0.535 (Rank #1 B5 0.557)",
        legend_items=leg_lig,
    )

    style_3d_card(
        ax_c,
        RAW / "p4c_h1204.png",
        letter="c",
        title="H1204 / 8VYL — Hard Antibody–Antigen",
        subtitle="Unst B30 0.053 → Blind Steer B30 0.286 (Acceptable; blind B5 = 0.009 ranking gap)",
        legend_items=[(C_GOLD_SW, "Crystal Nb"), (C_CORAL, "Unst B30 (0.053)"), (C_TEAL, "Steer B30 (0.286)")],
    )

    style_3d_card(
        ax_d,
        RAW / "p4d_t1228.png",
        letter="d",
        title="T1228 / 9DXH — 2-State Conformational Ensemble",
        subtitle="Unst B5 96.7 → Blind Steer B5 109.3 (+12.6 GDT_TS > unsteered, > AF3 104.6)",
        legend_items=[(C_GOLD_SW, "Crystal V1"), (C_CORAL, "Unsteered B5"), (C_TEAL, "Steer v2-Final B5")],
    )

    # Panel e: Apples-to-apples Blind B5 bar chart across 10 unique CASP16 targets
    targets_e = [
        ("L1015", "L1015\n(Lig)", "lig"),
        ("L4026", "L4026\n(Lig)", "lig"),
        ("L4004", "L4004\n(Lig)", "lig"),
        ("H1223", "H1223\n(Ab-Ag)", "abag"),
        ("H1225", "H1225\n(Ab-Ag)", "abag"),
        ("H1232", "H1232\n(Ab-Ag)", "abag"),
        ("H1204_apo", "H1204*\n(Ab-Ag)", "abag"),
        ("T1228", "T1228\n(Ens/200)", "ens"),
        ("T1239", "T1239\n(Ens/200)", "ens"),
        ("T1214_holo", "T1214†\n(Ens/200)", "ens_s4"),
    ]

    vals_un, vals_st, vals_af3, vals_r1 = [], [], [], []
    for k, _, kind in targets_e:
        u = data[k]["unsteered"]
        s = data[k]["auto_d050"]
        if kind == "lig":
            vals_un.append(u["B5_lddt_pli"])
            vals_st.append(s["B5_lddt_pli"])
            vals_af3.append(s["af3_official"]["lddt_pli"])
            vals_r1.append(s["casp16_rank1"]["best5_lddt_pli"])
        elif kind == "abag":
            vals_un.append(u["B5_dockq"])
            vals_st.append(s["B5_dockq"])
            vals_af3.append(s["af3_official"].get("best5_abag_dockq", s["af3_official"].get("abag_dockq", 0)))
            vals_r1.append(s["casp16_rank1"]["abag_dockq"])
        else:
            vals_un.append(u["B5_two_state_gdt"] / 200.0)
            vals_st.append(s["B5_two_state_gdt"] / 200.0)
            if "two_state_gdt_ts" in s["af3_official"]:
                vals_af3.append(s["af3_official"]["two_state_gdt_ts"] / 200.0)
                vals_r1.append(s["casp16_rank1"]["two_state_gdt_ts"] / 200.0)
            else:
                vals_af3.append(s["af3_official"]["sigma4"] / 100.0)
                vals_r1.append(s["casp16_rank1"]["sigma4"] / 100.0)

    x = np.arange(len(targets_e))
    w = 0.20
    ax_e.bar(x - 1.5 * w, vals_un, w, color=C_CORAL, alpha=0.88, edgecolor="white", lw=0.6, label="Unsteered OpenBind-0 (B5)")
    ax_e.bar(x - 0.5 * w, vals_st, w, color=C_TEAL, edgecolor="white", lw=0.6, label="Steer v2-Final auto d=0.5 (100% Blind B5)")
    ax_e.bar(x + 0.5 * w, vals_af3, w, color=C_STEEL, alpha=0.85, edgecolor="white", lw=0.6, label="Official AF3-Server (TS304)")
    ax_e.bar(x + 1.5 * w, vals_r1, w, color=C_GOLD_SW, alpha=0.85, edgecolor="white", lw=0.6, label="CASP16 Rank #1")

    ax_e.axvline(2.5, color="#CBD5E1", ls="--", lw=1.1)
    ax_e.axvline(6.5, color="#CBD5E1", ls="--", lw=1.1)
    ax_e.text(1.0, 1.07, "Hard Ligands (LDDT-PLI)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_SLATE)
    ax_e.text(4.5, 1.07, "Hard Antibody–Antigen (DockQ)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_SLATE)
    ax_e.text(8.0, 1.07, "Conformational Ensembles (2-State GDT_TS / 200)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_SLATE)

    for i, ((_, _, kind), vs, va, vr) in enumerate(zip(targets_e, vals_st, vals_af3, vals_r1)):
        if kind == "ens_s4":
            mark = ""  # Different official metric scale (sigma4/100); do not mark ▲
        else:
            mark = "★" if vs > vr else ("▲" if vs > va else "")
        ax_e.text(
            x[i] - 0.5 * w, vs + 0.018,
            f"{vs:.2f}{mark}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL,
        )

    ax_e.set_xticks(x)
    ax_e.set_xticklabels([lbl for _, lbl, _ in targets_e], fontsize=8.8)
    ax_e.set_ylabel("Blind Top-5 Score (Normalized 0–1)")
    ax_e.set_ylim(0, 1.32)
    despine(ax_e)
    ax_e.grid(axis="y", ls="--", alpha=0.25)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=8.2, frameon=True, framealpha=0.96)

    ax_e.text(0.0, 1.11, "e", transform=ax_e.transAxes, fontsize=13.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_e.text(0.025, 1.11, "Apples-to-Apples Blind CASP16 Leaderboard (▲ beats AF3-Server; ★ beats Rank #1 on L1015 & L4026)",
              transform=ax_e.transAxes, fontsize=10.2, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_e.text(
        0.005, -0.21,
        "*H1204 reaches Acceptable DockQ 0.286 in B30 (vs 0.053 unsteered); blind B5 remains 0.009.  "
        "†T1214_holo is plotted as 2-state GDT_TS/200 (0.938 unsteered vs 0.935 steered; T1214_apo 0.932 vs 0.928) alongside official CASP16 sigma4/100 (0.839 AF3 / 0.944 #1).\n"
        "Note: Unsteered edges steered on L4004 B5 (0.735 vs 0.535), T1214 (0.938 vs 0.935), and L1015 M1 (0.975 vs 0.971; B5 tied 0.977).",
        transform=ax_e.transAxes, fontsize=7.6, color=C_SUB, ha="left", va="top",
    )

    out_path = OUT / "fig4_casp16_blind_headtohead.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[FIG4] Saved {out_path}")


# ---------------------------------------------------------------------------
# FIGURE 5: 6-MODEL SAFETY, CLASH ANNIHILATION, FP CONTROLS + FUNNEL PROBE
# ---------------------------------------------------------------------------

def make_fig5():
    u = json.loads(UNIFIED_JSON.read_text())

    fig = plt.figure(figsize=(17.0, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    add_fig_title(
        fig,
        "Figure 5. Cross-Architecture Zero-Drift Safety, Steric Clash Elimination, and False-Positive Controls",
        "All metrics from data/unified_v2final_results.json & stage14_v2_scores.json (30 models/arm; PoseBusters 0.6.5 unified / 0.7.1 smoke gate).",
        y=0.985,
    )

    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.05, 1.15], left=0.045, right=0.985, top=0.80, bottom=0.19, wspace=0.24)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # --- Panel a: 6-Model Cross-Architecture Zero-Drift Safety (Unsteered vs Steer v2-Final, clean_lt2) ---
    models = [
        ("openbind0", "OpenBind-0"),
        ("boltz2", "Boltz-2"),
        ("rosettafold3", "RF3"),
        ("chai1", "Chai-1"),
        ("protenix2", "Protenix-2"),
        ("intellifold2", "IntelliFold-2"),
    ]
    mm = u["suite_b_ligands"]["multimodel"]
    def clean_pct(tgt, m, arm):
        return 100.0 * int(mm[tgt][m][arm]["clean_lt2"].split("/")[0]) / 30.0

    un_9bt4 = [clean_pct("9bt4", m, "unsteered") for m, _ in models]
    st_9bt4 = [clean_pct("9bt4", m, "auto_d050") for m, _ in models]
    un_2bxg = [clean_pct("2bxg", m, "unsteered") for m, _ in models]
    st_2bxg = [clean_pct("2bxg", m, "auto_d050") for m, _ in models]

    x = np.arange(len(models))
    w = 0.19
    ax_a.bar(x - 1.5 * w, un_9bt4, w, color=C_LIGHT_BLUE, edgecolor="#3B82F6", lw=0.6, label="9BT4 Unsteered (30/30)")
    ax_a.bar(x - 0.5 * w, st_9bt4, w, color=C_BLUE, edgecolor="white", lw=0.5, label="9BT4 Steer v2-Final (30/30, 0% clash)")
    ax_a.bar(x + 0.5 * w, un_2bxg, w, color=C_CORAL, alpha=0.82, edgecolor="white", lw=0.5, label="2BXG Unsteered")
    ax_a.bar(x + 1.5 * w, st_2bxg, w, color=C_TEAL, edgecolor="white", lw=0.5, label="2BXG Steer v2-Final")

    # Annotate Boltz-2 M1 sharpening cleanly
    ax_a.annotate(
        "Boltz-2 M1\n1.69→1.04 Å",
        xy=(1 + 1.5 * w, st_2bxg[1] + 1.0),
        xytext=(1.75, 113),
        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in models], rotation=20, ha="right", fontsize=8.3)
    ax_a.set_ylabel("Clean <2 Å Success Rate (%)")
    ax_a.set_ylim(0, 134)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    despine(ax_a)
    ax_a.grid(axis="y", ls="--", alpha=0.25)
    ax_a.legend(loc="lower right", ncol=2, fontsize=6.8, frameon=True, framealpha=0.95)
    ax_a.text(0.02, 0.97, "12/12 model–target pairs preserved\n(eliminates v1 RF3 0/30 collapse)", transform=ax_a.transAxes,
              ha="left", va="top", fontsize=7.2, fontweight="bold", color=C_DARK,
              bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor=C_BORDER, lw=0.8))

    ax_a.text(-0.10, 1.09, "a", transform=ax_a.transAxes, fontsize=13.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_a.text(-0.02, 1.09, "Cross-Architecture Zero-Drift Safety", transform=ax_a.transAxes, fontsize=10.6, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_a.text(-0.02, 1.025, "Unsteered vs Steer v2-Final (auto d=0.5, clean <2 Å) across 6 models", transform=ax_a.transAxes, fontsize=8.1, color=C_SUB, ha="left", va="bottom")

    # --- Panel b: Visually split v1 -> v2-Final vs High-Clash Unsteered -> v2-Final ---
    v1_group = [
        ("36JV", 56.7, u["suite_c_complexes"]["multiligand"]["36jv"]["multiligand_d050"]["clash_pct"],
         u["suite_c_complexes"]["multiligand"]["36jv"]["unsteered"]["clash_pct"]),
        ("9RED", 43.3, u["suite_b_ligands"]["core"]["9red"]["pocket_r2_d050"]["clash_pct"],
         u["suite_b_ligands"]["core"]["9red"]["unsteered"]["clash_pct"]),
        ("3PXQ", 46.7, u["suite_b_ligands"]["core"]["3pxq"]["pocket_r2_d050"]["clash_pct"],
         u["suite_b_ligands"]["core"]["3pxq"]["unsteered"]["clash_pct"]),
    ]
    un_group = [
        ("1S9D", u["suite_b_ligands"]["core"]["1s9d"]["unsteered"]["clash_pct"], u["suite_b_ligands"]["core"]["1s9d"]["pocket_r2_d050"]["clash_pct"]),
        ("8TSD", u["suite_d_rebuttal"]["8tsd"]["unsteered"]["clash_pct"], u["suite_d_rebuttal"]["8tsd"]["pocket_r2_d050"]["clash_pct"]),
        ("9ZL6", u["suite_c_complexes"]["multiligand"]["9zl6"]["unsteered"]["clash_pct"], u["suite_c_complexes"]["multiligand"]["9zl6"]["multiligand_d050"]["clash_pct"]),
        ("2V0M", u["suite_c_complexes"]["multiligand"]["2v0m"]["unsteered"]["clash_pct"], u["suite_c_complexes"]["multiligand"]["2v0m"]["multiligand_d050"]["clash_pct"]),
    ]

    x_v1 = np.array([0.0, 1.0, 2.0])
    x_un = np.array([3.3, 4.3, 5.3, 6.3])
    wb = 0.35

    ax_b.bar(x_v1 - wb / 2, [t[1] for t in v1_group], wb, color=C_ORANGE, alpha=0.90, edgecolor="white", lw=0.6, label="v1 Steer prototype")
    ax_b.bar(x_v1 + wb / 2, [t[2] for t in v1_group], wb, color=C_GREEN, edgecolor="white", lw=0.6, label="Steer v2-Final (0–10%)")
    ax_b.scatter(x_v1 - wb / 2, [t[3] for t in v1_group], marker="D", s=26, color=C_DARK, zorder=6, label="Unsteered baseline (v1 set)")

    ax_b.bar(x_un - wb / 2, [t[1] for t in un_group], wb, color=C_CORAL, alpha=0.90, edgecolor="white", lw=0.6, label="High-Clash Unsteered")
    ax_b.bar(x_un + wb / 2, [t[2] for t in un_group], wb, color=C_GREEN, edgecolor="white", lw=0.6)

    for xi, (_, cb, ca, _) in zip(x_v1, v1_group):
        ax_b.text(xi - wb / 2, cb + 1.8, f"{cb:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#B45309")
        ax_b.text(xi + wb / 2, ca + 1.8, f"{ca:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_GREEN)
    for xi, (_, cb, ca) in zip(x_un, un_group):
        ax_b.text(xi - wb / 2, cb + 1.8, f"{cb:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_CORAL)
        ax_b.text(xi + wb / 2, ca + 1.8, f"{ca:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_GREEN)

    ax_b.axvline(2.65, color="#94A3B8", ls="--", lw=1.1)
    ax_b.text(1.0, 82, "v1 → v2-Final", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#B45309")
    ax_b.text(4.8, 82, "High-Clash Unst → v2-Final", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_CORAL)

    ax_b.set_xticks(np.concatenate([x_v1, x_un]))
    ax_b.set_xticklabels([t[0] for t in v1_group] + [t[0] for t in un_group], fontsize=8.3)
    ax_b.set_ylabel("Steric Clash Rate (% of N=30)")
    ax_b.set_ylim(0, 95)
    despine(ax_b)
    ax_b.grid(axis="y", ls="--", alpha=0.25)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=6.9, frameon=True, framealpha=0.95)

    ax_b.text(-0.12, 1.09, "b", transform=ax_b.transAxes, fontsize=13.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_b.text(-0.04, 1.09, "Steric Clash Elimination", transform=ax_b.transAxes, fontsize=10.6, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_b.text(-0.04, 1.025, "v1 regressions (43–57%) & high-clash unsteered (27–73%) → 0–10%", transform=ax_b.transAxes, fontsize=8.0, color=C_SUB, ha="left", va="bottom")

    # --- Panel c: 8 Rigid Single-Site FP Controls + Funnel Probe Honest Boundary Inset ---
    fpc = u["suite_b_ligands"]["fp_controls"]
    ctrl_keys = [
        ("9bt4-assembly1", "9BT4"),
        ("8rcw-assembly1", "8RCW"),
        ("8u8k-assembly1", "8U8K"),
        ("8q34_brd4_ix4", "8Q34"),
        ("8okj_ca9_vri", "8OKJ"),
        ("8pb2_vim1_xq5", "8PB2"),
        ("8tr4_pks13_k6c", "8TR4"),
        ("8wkg_pde5_wdb", "8WKG"),
    ]
    xc = np.arange(len(ctrl_keys))
    wc = 0.36
    un_m1 = [fpc[k]["unsteered"]["M1"] for k, _ in ctrl_keys]
    st_m1 = [fpc[k]["pocket_r2_d050"]["M1"] for k, _ in ctrl_keys]

    ax_c.bar(xc - wc / 2, un_m1, wc, color=C_STEEL, alpha=0.80, edgecolor="white", lw=0.6, label="Unsteered M1 RMSD (Å)")
    ax_c.bar(xc + wc / 2, st_m1, wc, color=C_TEAL, edgecolor="white", lw=0.6, label="Steer v2-Final M1 RMSD (Å)")
    ax_c.axhline(2.0, color="#64748B", ls="--", lw=1.0, label="2.0 Å native threshold")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in ctrl_keys], rotation=22, ha="right", fontsize=8.3)
    ax_c.set_ylabel("Primary-Site M1 RMSD (Å)")
    ax_c.set_ylim(0, 3.85)
    despine(ax_c)
    ax_c.grid(axis="y", ls="--", alpha=0.25)
    ax_c.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.95)

    ax_c.text(
        0.02, 0.72,
        "0/8 False Positives · AUROC = 1.000\nAlt ipTM = 0.000 (all 8 controls)",
        transform=ax_c.transAxes, ha="left", va="top",
        fontsize=7.3, fontweight="bold", color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor=C_GREEN, lw=0.95),
    )

    ax_in = ax_c.inset_axes([0.55, 0.57, 0.43, 0.34])
    fp_names = ["8UP2", "7PB2", "9S9E S2"]
    fp_dq = [0.175, 0.142, 0.102]
    ax_in.bar(np.arange(3), fp_dq, 0.55, color=C_ORANGE, edgecolor="white", lw=0.5)
    ax_in.axhline(0.23, color=C_VERM, ls="--", lw=1.0)
    ax_in.text(2.45, 0.242, "Acc 0.23", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=C_VERM)
    for i, v in enumerate(fp_dq):
        ax_in.text(i, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_DARK)
    ax_in.set_xticks(np.arange(3))
    ax_in.set_xticklabels(fp_names, fontsize=6.5)
    ax_in.set_ylim(0, 0.32)
    ax_in.set_yticks([0, 0.15, 0.30])
    ax_in.tick_params(axis="y", labelsize=6.5)
    ax_in.set_title("Funnel Probe (No Basin)", fontsize=7.3, fontweight="bold", color=C_DARK, pad=3)
    ax_in.set_facecolor("#FFFBEB")
    despine(ax_in)

    ax_c.text(-0.10, 1.09, "c", transform=ax_c.transAxes, fontsize=13.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_c.text(-0.02, 1.09, "Rigid FP Controls & Basin Boundary", transform=ax_c.transAxes, fontsize=10.6, fontweight="bold", color=C_DARK, ha="left", va="bottom")
    ax_c.text(-0.02, 1.025, "0/8 hallucinated pockets (AUROC 1.000) + honest funnel probe", transform=ax_c.transAxes, fontsize=8.1, color=C_SUB, ha="left", va="bottom")

    out_path = OUT / "fig5_transfer_safety_controls.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[FIG5] Saved {out_path}")


def main():
    wanted = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4", "5"}
    if "1" in wanted:
        make_fig1()
    if "2" in wanted:
        make_fig2()
    if "3" in wanted:
        make_fig3()
    if "4" in wanted:
        make_fig4()
    if "5" in wanted:
        make_fig5()


if __name__ == "__main__":
    main()
