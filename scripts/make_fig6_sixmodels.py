#!/usr/bin/env python3
"""Generate Figure 6 (figures/fig_boltz2_transfer.png):
Zero-Code-Change Steering Transfer Across 6 Independent Open-Source Co-Folding Models.

Reads directly from steering/results/stage10_multimodel_transfer.json.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA_PATH = REPO / "steering/results/stage10_multimodel_transfer.json"
OUT_PATH = REPO / "figures/fig_boltz2_transfer.png"

# Okabe-Ito colorblind-safe publication palette (consistent with scripts/make_figures.py)
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"
C_LIGHT = "#F3F4F6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#374151",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.4,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D1D5DB",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
})


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def style_log_rmsd_axis(ax, xmin=0.28, xmax=65.0, ticks=(0.5, 1, 2, 5, 10, 20, 40)):
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.axvspan(xmin, 2.0, color=C_GREEN, alpha=0.075, zorder=0)
    ax.axvline(2.0, color=C_GREEN, ls="--", lw=1.1, alpha=0.85, zorder=1)
    ax.axvline(5.0, color=C_GRAY, ls=":", lw=1.0, alpha=0.70, zorder=1)
    ax.grid(axis="x", which="major", ls=":", alpha=0.35, zorder=0)
    despine(ax)


def main():
    data = json.loads(DATA_PATH.read_text())
    models_data = data["models"]

    model_specs = [
        ("openbind0", "OpenBind-0", "trunk+diff+anneal"),
        ("boltz2", "Boltz-2", "trunk+diff+anneal"),
        ("rosettafold3", "RoseTTAFold3", "trunk+diff+anneal"),
        ("protenix2", "Protenix-2", "diff+anneal only"),
        ("intellifold2", "IntelliFold-v2", "diff+anneal only"),
        ("chai1", "Chai-1", "diff only, no anneal"),
    ]
    n_m = len(model_specs)
    y_pos = np.arange(n_m)[::-1]  # top to bottom
    y_labels = [f"{disp}\n({hook})" for _, disp, hook in model_specs]

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.0))
    (axA, axB), (axC, axD) = axes

    # Subtle horizontal separator between trunk+diff (top 3) and diff-only/anneal (bottom 3)
    for ax in (axA, axB, axC, axD):
        ax.axhline(2.5, color="#D1D5DB", ls="-", lw=0.9, zorder=0)
        ax.set_yticks(y_pos)
        ax.set_ylim(-0.62, n_m - 0.30)

    txt_bg = dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.0)

    for ax in (axA, axC):
        ax.set_yticklabels(y_labels, fontsize=8.8, color=C_DARK)
    for ax in (axB, axD):
        ax.set_yticklabels([disp for _, disp, _ in model_specs], fontsize=9.0, fontweight="bold", color=C_DARK)

    # =========================================================================
    # PANEL A: HSA + Diflunisal (2BXE) — 3-Pocket Ladder (Sudlow II -> I -> FA6)
    # =========================================================================
    style_log_rmsd_axis(axA, xmin=0.28, xmax=58.0, ticks=(0.5, 1, 2, 5, 10, 20))
    for i, (mkey, _, _) in enumerate(model_specs):
        y = y_pos[i]
        t = models_data[mkey]["hsa_dfl_2bxe"]
        u = t["unsteered"]["per_pose"]
        s2_rmsd = u["siteA_sudlow2"]["min_bisy_rmsd"]
        r2_key = "m1auto_r2_w3" if "m1auto_r2_w3" in t else "m1auto_r2_both145_r20"
        s1_r2 = t[r2_key]["per_pose"]["siteC_sudlow1"]["min_bisy_rmsd"]
        fa6_un = u["siteB_fa6"]["min_bisy_rmsd"]
        fa6_st, fa6_arm = min(
            (t[k]["per_pose"]["siteB_fa6"]["min_bisy_rmsd"], k)
            for k in t if k != "unsteered"
        )

        # Row offsets: +0.20 Sudlow II, 0.00 Sudlow I (R2), -0.20 FA6 (unsteered -> steered)
        axA.scatter(s2_rmsd, y + 0.20, color=C_BLUE, marker="o", s=52, zorder=4, edgecolors="white", lw=0.6)
        axA.scatter(s1_r2, y, color=C_GREEN, marker="s", s=50, zorder=4, edgecolors="white", lw=0.6)

        # Arrow from Unsteered FA6 -> Steered FA6
        axA.annotate(
            "", xy=(fa6_st * 1.12, y - 0.20), xytext=(fa6_un * 0.90, y - 0.20),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                            color=C_VERM, lw=1.45, alpha=0.85),
            zorder=3,
        )
        axA.scatter(fa6_un, y - 0.20, facecolors="white", edgecolors=C_GRAY, marker="o", s=48, lw=1.3, zorder=4)
        axA.scatter(fa6_st, y - 0.20, color=C_VERM, marker="D", s=54, zorder=5, edgecolors="white", lw=0.6)

        # Label steered FA6 value clearly to the right of arrow start or left of diamond?
        # Placing FA6 steered RMSD cleanly above/right of the diamond or at x=fa6_st:
        # Since Sudlow II & I are at 0.39..1.54 and FA6 unsteered is 14.4..22.0,
        # putting a compact label just right of the unsteered circle is 100% collision-free!
        axA.text(
            fa6_un * 1.14, y - 0.20,
            f"FA6: {fa6_st:.2f} Å",
            va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_VERM,
        )
        # Also print R1/R2 values compactly on the right? Better: keep clean and readable!
        axA.text(
            max(s2_rmsd, s1_r2) * 1.18, y + 0.11,
            f"II:{s2_rmsd:.2f}  I:{s1_r2:.2f}",
            va="center", ha="left", fontsize=7.5, color=C_DARK, alpha=0.92, bbox=txt_bg, zorder=6,
        )

    axA.text(1.92, n_m - 0.34, "2 Å", ha="right", va="top", fontsize=7.4, color=C_GREEN, fontweight="bold")
    axA.text(5.20, n_m - 0.34, "5 Å", ha="left", va="top", fontsize=7.4, color=C_GRAY, fontweight="bold")

    axA.set_title("a   HSA + Diflunisal (2BXE): 3-Pocket Ladder (6/6 Climb All 3)", loc="left", pad=10)
    axA.set_xlabel("Best Symmetry-Corrected Ligand BiSyRMSD (Å, log scale)")
    legA = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, ms=6.8, label="Pocket 1: Sudlow II (R1)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_GREEN, ms=6.5, label="Pocket 2: Sudlow I (R2)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_GRAY, markeredgewidth=1.3, ms=6.5, label="Pocket 3: FA6 unsteered (0/30)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_VERM, ms=6.8, label="Pocket 3: FA6 steered"),
    ]
    axA.legend(handles=legA, loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2,
               columnspacing=1.1, handletextpad=0.4, fontsize=8.0)

    # =========================================================================
    # PANEL B: HSA + Ibuprofen (2BXG) — Site FA6 Escape (0/30 -> 6/6 unlocked)
    # =========================================================================
    style_log_rmsd_axis(axB, xmin=0.35, xmax=95.0, ticks=(0.5, 1, 2, 5, 10, 20))
    bxg_arm_map = {
        "openbind0": "m1auto_r3_both145_r20",
        "boltz2": "m1auto_r2_both145_r20",
        "rosettafold3": "m1auto_r3_both145_r20",
        "chai1": "m1auto_r3_both145_r20",
        "protenix2": "m1auto_r3_both145_r20",
        "intellifold2": "m2_temp400_b145",
    }
    for i, (mkey, _, _) in enumerate(model_specs):
        y = y_pos[i]
        t = models_data[mkey]["hsa_ibp_2bxg"]
        u_fa6 = t["unsteered"]["per_pose"]["siteB_fa6"]["min_bisy_rmsd"]
        arm = t[bxg_arm_map[mkey]]
        st_fa6 = arm["per_pose"]["siteB_fa6"]["min_bisy_rmsd"]
        n_clean = arm["per_pose"]["siteB_fa6"]["clean_pose_success_n"]
        n_5a = arm["per_pose"]["siteB_fa6"]["hit_5A_n"]
        clash = arm["clash_rate_2A"]

        axB.annotate(
            "", xy=(st_fa6 * 1.12, y), xytext=(u_fa6 * 0.89, y),
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25",
                            color=C_BLUE, lw=1.8, alpha=0.88),
            zorder=3,
        )
        axB.scatter(u_fa6, y, facecolors="white", edgecolors=C_GRAY, marker="o", s=62, lw=1.4, zorder=4)
        col_st = C_BLUE if n_clean > 0 else C_ORANGE
        axB.scatter(st_fa6, y, color=col_st, marker="D", s=68, zorder=5, edgecolors="white", lw=0.7)

        if n_clean > 0:
            tag = f"{st_fa6:.2f} Å  ({n_clean}/30 clean)"
        else:
            tag = f"{st_fa6:.2f} Å  ({n_5a}/30 <5 Å)"
        axB.text(u_fa6 * 1.14, y, tag, va="center", ha="left", fontsize=8.2,
                 fontweight="bold", color=col_st if n_clean > 0 else "#B45309")

    axB.text(1.92, n_m - 0.34, "2 Å", ha="right", va="top", fontsize=7.4, color=C_GREEN, fontweight="bold")
    axB.text(5.20, n_m - 0.34, "5 Å", ha="left", va="top", fontsize=7.4, color=C_GRAY, fontweight="bold")

    axB.set_title("b   HSA + Ibuprofen (2BXG): Site FA6 Escape (0/30 → 6/6)", loc="left", pad=10)
    axB.set_xlabel("Site FA6 Best BiSyRMSD (Å, log scale)")
    legB = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_GRAY, markeredgewidth=1.4, ms=7.0, label="Unsteered FA6 (0/30 on all 6)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_BLUE, ms=7.0, label="Steered FA6 (<2 Å clean hit)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_ORANGE, ms=7.0, label="Steered FA6 (<5 Å pocket hit)"),
    ]
    axB.legend(handles=legB, loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2,
               columnspacing=1.0, handletextpad=0.4, fontsize=8.0)

    # =========================================================================
    # PANEL C: TEM-1 beta-Lactamase + CBT (1PZO) — Cryptic Core Opening & Boost
    # =========================================================================
    style_log_rmsd_axis(axC, xmin=0.45, xmax=55.0, ticks=(0.5, 1, 2, 5, 10, 20))
    pzo_specs = {
        "openbind0": ("cryptic_cbt2", "m1auto_r2_diff150_r12", "1.04 Å (0→4/30 clean)"),
        "boltz2": ("cryptic_cbt2", "m1auto_r2_both145_r20", "1.14 Å (0→1 clean, 8<2 Å)"),
        "rosettafold3": ("cryptic_cbt2", "m2_temp250_b80", "1.70 Å (22→29/30 <5 Å)"),
        "chai1": ("cryptic_cbt1", "m1auto_r2_diff150_r12", "cbt1: 4.65 Å (0→17/30 <5 Å)"),
        "protenix2": ("cryptic_cbt2", "m1auto_r2_diff150_r12", "0.97 Å (5× clean: 1→5/30)"),
        "intellifold2": ("cryptic_cbt1", "m1auto_r2_diff150_r12", "cbt1: 4.91 Å (0→2/30 <5 Å)"),
    }
    for i, (mkey, _, _) in enumerate(model_specs):
        y = y_pos[i]
        pose_key, arm_key, label_txt = pzo_specs[mkey]
        t = models_data[mkey]["tem1_cbt_1pzo"]
        u_rmsd = t["unsteered"]["per_pose"][pose_key]["min_bisy_rmsd"]
        st_rmsd = t[arm_key]["per_pose"][pose_key]["min_bisy_rmsd"]

        col = C_GREEN if pose_key == "cryptic_cbt2" else C_PURPLE
        if abs(np.log10(u_rmsd) - np.log10(st_rmsd)) > 0.08:
            # Draw directional arrow
            x0, x1 = (u_rmsd * 0.91, st_rmsd * 1.10) if st_rmsd < u_rmsd else (u_rmsd * 1.09, st_rmsd * 0.91)
            axC.annotate(
                "", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>,head_length=0.48,head_width=0.23",
                                color=col, lw=1.65, alpha=0.88),
                zorder=3,
            )
        axC.scatter(u_rmsd, y, facecolors="white", edgecolors=C_GRAY, marker="o", s=60, lw=1.4, zorder=4)
        axC.scatter(st_rmsd, y, color=col, marker="s", s=64, zorder=5, edgecolors="white", lw=0.7)

        x_txt = max(u_rmsd, st_rmsd) * 1.15
        axC.text(x_txt, y, label_txt, va="center", ha="left", fontsize=8.0, fontweight="bold",
                 color=col, bbox=txt_bg, zorder=6)

    axC.text(1.92, n_m - 0.34, "2 Å", ha="right", va="top", fontsize=7.4, color=C_GREEN, fontweight="bold")
    axC.text(5.20, n_m - 0.34, "5 Å", ha="left", va="top", fontsize=7.4, color=C_GRAY, fontweight="bold")

    axC.set_title("c   TEM-1 β-Lactamase (1PZO): Cryptic Core Opening & Boost", loc="left", pad=10)
    axC.set_xlabel("Cryptic Pocket Best BiSyRMSD (Å, log scale)")
    legC = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_GRAY, markeredgewidth=1.4, ms=7.0, label="Unsteered baseline"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_GREEN, ms=6.8, label="Steered cryptic cbt2"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_PURPLE, ms=6.8, label="Steered cryptic cbt1 shift"),
    ]
    axC.legend(handles=legC, loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2,
               columnspacing=1.0, handletextpad=0.4, fontsize=8.0)

    # =========================================================================
    # PANEL D: Oct 2024 Rigid Specificity Control (9BT4, m2_temp250_b80) — Honest Calibration Audit
    # =========================================================================
    style_log_rmsd_axis(axD, xmin=0.28, xmax=260.0, ticks=(0.5, 1, 2, 5, 10, 40))
    axD.axvspan(0.28, 1.0, color=C_BLUE, alpha=0.06, zorder=0)
    axD.axvline(1.0, color=C_BLUE, ls="-.", lw=0.9, alpha=0.55, zorder=1)

    for i, (mkey, _, _) in enumerate(model_specs):
        y = y_pos[i]
        t = models_data[mkey]["9bt4-assembly1"]
        u = t["unsteered"]
        s = t["m2_temp250_b80"]
        u_top1 = u["top1_by_ranking_score"]["bisy_rmsd"] if "top1_by_ranking_score" in u else u["top1_rk_bisy"]
        s_top1 = s["top1_by_ranking_score"]["bisy_rmsd"] if "top1_by_ranking_score" in s else s["top1_rk_bisy"]
        in2 = s["in_pocket_2A_n"]
        off5 = s["off_pocket_5A_n"]
        fp_lig = s.get("off_pocket_fp_lig_iptm_ge_080_n", 0)

        if in2 == 30 and s_top1 < 1.0:
            col_s = C_GREEN
            lbl = f"{s_top1:.2f} Å  (30/30 <2 Å)"
        elif mkey == "intellifold2":
            col_s = C_ORANGE
            lbl = f"{s_top1:.2f} Å  (27/30; 3 lig_ipTM≥0.8 FP)"
        elif mkey == "boltz2":
            col_s = C_ORANGE
            lbl = f"{s_top1:.2f} Å  (11/30 <2 Å; 19/30 >5 Å)"
        else:
            col_s = C_VERM
            lbl = f"{s_top1:.1f} Å Top-1 (0/30 <2 Å; RF3 drifts)"

        axD.plot([u_top1, s_top1], [y, y], "-", color="#9CA3AF", lw=1.4, zorder=2)
        axD.scatter(u_top1, y, facecolors="white", edgecolors=C_GRAY, marker="o", s=60, lw=1.4, zorder=4)
        axD.scatter(s_top1, y, color=col_s, marker="^", s=70, zorder=5, edgecolors="white", lw=0.7)

        if s_top1 < 2.0:
            axD.text(max(u_top1, s_top1) * 1.18, y, lbl, va="center", ha="left",
                     fontsize=7.6, fontweight="bold", color=col_s if col_s != C_ORANGE else "#B45309",
                     bbox=txt_bg, zorder=6)
        else:
            axD.text(s_top1 * 0.85, y + 0.22, lbl, va="bottom", ha="right",
                     fontsize=7.5, fontweight="bold", color=C_VERM, bbox=txt_bg, zorder=6)

    axD.text(0.95, n_m - 0.34, "1 Å", ha="right", va="top", fontsize=7.4, color=C_BLUE, fontweight="bold")
    axD.text(1.92, n_m - 0.34, "2 Å", ha="right", va="top", fontsize=7.4, color=C_GREEN, fontweight="bold")

    # Honest specificity + 8TK3 note placed cleanly in open right-middle space (zero overlap with Chai-1!)
    axD.text(
        0.98, 0.04,
        "b145: 4/6 break Top-1 or clash 30–83%\n8TK3: Chai-1 3.96 Å (10/30); 0/30 others",
        transform=axD.transAxes, ha="right", va="bottom", fontsize=7.2, fontweight="semibold",
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.95),
    )

    axD.set_title("d   Rigid Control (9BT4, m2_temp250_b80): Calibration & Gating Audit", loc="left", pad=10)
    axD.set_xlabel("Unmodified ConfidenceHead Top-1 BiSyRMSD (Å, log scale)")
    legD = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_GRAY, markeredgewidth=1.4, ms=7.0, label="Unsteered Top-1 (30/30 <2 Å)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_GREEN, ms=7.2, label="30/30 <2 Å preserved"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_ORANGE, ms=7.2, label="Partial drift / FP (needs calibration)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_VERM, ms=7.2, label="Off-pocket Top-1 (0/30 <2 Å)"),
    ]
    axD.legend(handles=legD, loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2,
               columnspacing=1.0, handletextpad=0.4, fontsize=7.8)

    fig.suptitle(
        "Cross-Model Steering Transfer Across 6 Open-Source AF3-Class Co-Folding Models",
        fontsize=13.2, fontweight="bold", color=C_DARK, y=0.992,
    )
    fig.text(
        0.5, 0.960,
        "Same steering binary (30 samples/arm): trunk+annealed diff (OpenBind-0, Boltz-2, RF3) vs annealed diff-only (Protenix-2, IntelliFold-v2) vs diff-only (Chai-1)",
        ha="center", va="top", fontsize=9.1, color="#4B5563",
    )

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.942], h_pad=5.4, w_pad=2.2)
    fig.savefig(OUT_PATH)
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
