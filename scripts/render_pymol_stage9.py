# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Render ray-traced PyMOL 3D panels for Stage 9 (Figures 7 & 8):
Figure 7 (Direct Affinity Competition & Dual-Ligand Stacking):
  a: HSP90a (6LTI / 1BYQ) — 1.7 nM Luminespib (2GJ) vs 20 uM ADP
  b: DHFR (1U72 / 2W3M) — Reversible 5 pM MTX vs 40 nM FOL (180-deg flip)
  c: ABL1 (5MO4) — Two drugs in two pockets (Nilotinib ATP + Asciminib myristoyl)
  d: PPARg (3K8S) — Cooperative 2x T2384 stacking in one Y-shaped pocket

Figure 8 (2026 State Switch, Antibody-Antigen Rescue, Molecular Glue & Wedge):
  a: EGFR (36JV, Dec 2026) — aC-in (9PMZ) -> aC-out switch + A1DJT
  b: KRas G12V + Nanobody 84 (8BE3) — 100% blind Ab-Ag rescue (DockQ 0.541)
  c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026) — Neomorphic molecular glue (DockQ 0.815)
  d: Arf1-Sec7-GDP + Brefeldin A (1S9D) — Interfacial uncompetitive wedge (0.78 A)
"""

import os
import sys

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # pytype: disable=import-error

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # pytype: disable=import-error

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(REPO, ".."))
S9 = os.path.join(ROOT, "altpose_bench", "ligand_steering", "stage9_drugmech")
RUNS = os.path.join(S9, "runs")
GT = os.path.join(S9, "gt")
OUT_RAW = os.path.join(REPO, "figures", "pymol_raw")
OUT_PSE = os.path.join(REPO, "figures", "pymol_sessions")
os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_PSE, exist_ok=True)

COLORS = {
    "ice_cartoon": [0.69, 0.78, 0.87],      # translucent ice-blue scaffold
    "slate_closed": [0.46, 0.54, 0.64],     # slate unsteered / closed baseline
    "teal_open": [0.15, 0.55, 0.52],        # rich teal opened helix / Nb84 / partner
    "soft_teal": [0.32, 0.68, 0.65],        # soft teal partner protein (CypA, Sec7)
    "mint_cav": [0.48, 0.84, 0.78],         # translucent mint-teal pocket cavity
    "terra_steer": [0.85, 0.42, 0.22],      # terracotta-orange steered ligand
    "purple_cryst": [0.545, 0.243, 0.659],  # royal purple (#8B3EA8) crystal pose
    "cofactor_gray": [0.62, 0.69, 0.77],    # muted blue-gray for native cofactors (NADPH, GDP, GNP)
}


def setup_scene():
    cmd.reinitialize()
    for name, rgb in COLORS.items():
        cmd.set_color(name, rgb)
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.08)
    cmd.set("ray_trace_color", "0x556070")
    cmd.set("ambient", 0.48)
    cmd.set("direct", 0.52)
    cmd.set("spec_reflect", 0.12)
    cmd.set("spec_power", 40)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("cartoon_oval_length", 1.25)
    cmd.set("cartoon_oval_width", 0.26)
    cmd.set("stick_radius", 0.20)
    cmd.set("stick_h_scale", 0.6)
    cmd.set("valence", 1)
    cmd.set("depth_cue", 0)
    cmd.set("fog", 0)


def load_checked(path, name):
    if not os.path.exists(path):
        print(f"ERROR: missing file {path}", flush=True)
        cmd.quit()
        sys.exit(1)
    cmd.load(path, name)
    n = cmd.count_atoms(name)
    if n == 0:
        print(f"ERROR: 0 atoms loaded for {name} from {path}", flush=True)
        cmd.quit()
        sys.exit(1)
    if cmd.count_atoms(f"{name} and name CA") == n:
        cmd.set("cartoon_trace_atoms", 1, name)
    cmd.remove(f"{name} and hydro")
    cmd.remove(f"{name} and resn HOH")
    return n


def color_sticks_cpk(sel, carbon_color):
    cmd.color(carbon_color, f"({sel}) and elem C")
    cmd.color("0x3050F8", f"({sel}) and elem N")
    cmd.color("0xE03030", f"({sel}) and elem O")
    cmd.color("0xE6B800", f"({sel}) and elem S")
    cmd.color("0x22A845", f"({sel}) and elem Cl")
    cmd.color("0x45C4B0", f"({sel}) and elem F")
    cmd.color("0xFF8000", f"({sel}) and elem P")


def com_dist(sel1, sel2):
    c1 = cmd.centerofmass(sel1)
    c2 = cmd.centerofmass(sel2)
    return sum((a - b) ** 2 for a, b in zip(c1, c2)) ** 0.5


def save_panel(stem, width=1500, height=1150):
    out_png = os.path.join(OUT_RAW, f"{stem}.png")
    out_pse = os.path.join(OUT_PSE, f"{stem}.pse")
    cmd.png(out_png, width=width, height=height, dpi=300, ray=1)
    cmd.save(out_pse)
    print(f"OK {stem} -> {out_png}", flush=True)


# =============================================================================
# FIGURE 7: Direct Affinity Competition & Dual-Ligand Stacking
# =============================================================================

def render_hsp90():
    """Fig 7a: HSP90a — 1.7 nM Luminespib (2GJ) vs 20 uM ADP (6LTI / 1BYQ)."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "hsp90_6lti_1byq_adp_2gj/w3_2GJ_wins_steerADP_b80/hsp90_6lti_1byq_adp_2gj_seed52_sample2.cif")
    base_cif = os.path.join(RUNS, "hsp90_6lti_1byq_adp_2gj/arm0_unsteered/hsp90_6lti_1byq_adp_2gj_seed55_sample4.cif")
    cryst_2gj = os.path.join(GT, "6LTI.cif")

    load_checked(steer_cif, "steer")
    load_checked(base_cif, "base")
    load_checked(cryst_2gj, "cryst")

    r_b = cmd.align("base and chain A and name CA", "steer and chain A and name CA")
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain A and name CA")
    print(f"[HSP90] align: base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Ice-blue translucent cartoon
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.56, "steer and chain A")

    # Mint-teal ATP/drug pocket cavity around steered 2GJ
    cmd.create("pock_cav", "steer and chain A and (byres (steer and resn 2GJ around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Unsteered ADP hijacking the pocket (soft translucent teal-slate sticks)
    cmd.select("base_adp", "base and resn ADP")
    cmd.show("sticks", "base_adp")
    cmd.set("stick_radius", 0.17, "base_adp")
    cmd.set("stick_transparency", 0.35, "base_adp")
    color_sticks_cpk("base_adp", "teal_open")

    # Unsteered 2GJ ejected outside the pocket (bold slate sticks)
    cmd.select("base_2gj", "base and resn 2GJ")
    cmd.show("sticks", "base_2gj")
    cmd.set("stick_radius", 0.25, "base_2gj")
    color_sticks_cpk("base_2gj", "slate_closed")

    # Steered 2GJ snapped right into the pocket (terracotta bold sticks)
    cmd.select("steer_2gj", "steer and resn 2GJ")
    cmd.show("sticks", "steer_2gj")
    cmd.set("stick_radius", 0.28, "steer_2gj")
    color_sticks_cpk("steer_2gj", "terra_steer")

    # Crystal 6LTI 2GJ (royal purple)
    cmd.select("cryst_2gj", "cryst and resn 2GJ")
    cmd.show("sticks", "cryst_2gj")
    cmd.set("stick_radius", 0.19, "cryst_2gj")
    cmd.color("purple_cryst", "cryst_2gj")

    print(f"[HSP90] COM(steer_2gj-cryst_2gj)={com_dist('steer_2gj','cryst_2gj'):.2f} A, COM(steer_2gj-base_2gj)={com_dist('steer_2gj','base_2gj'):.2f} A", flush=True)

    cmd.orient("steer_2gj or base_2gj or base_adp")
    cmd.turn("y", 25)
    cmd.turn("x", -15)
    cmd.zoom("steer_2gj or base_2gj or base_adp", buffer=5.2)
    cmd.clip("slab", 65)
    save_panel("panel_s9_hsp90")


def render_dhfr():
    """Fig 7b: DHFR — Reversible 30/30 toggle between MTX (1U72) and 180-deg flipped FOL (2W3M),
    showing unsteered ejected FOL (13.8 A away, slate sticks) vs steered FOL & MTX."""
    setup_scene()
    base_cif = os.path.join(RUNS, "dhfr_1u72_2w3m_fol_mtx/arm0_unsteered/dhfr_1u72_2w3m_fol_mtx_seed50_sample0.cif")
    mtx_cif = os.path.join(RUNS, "dhfr_1u72_2w3m_fol_mtx/w3_MTX_wins_steerFOL_b80/dhfr_1u72_2w3m_fol_mtx_seed53_sample2.cif")
    fol_cif = os.path.join(RUNS, "dhfr_1u72_2w3m_fol_mtx/w3_FOL_wins_steerMTX_b80/dhfr_1u72_2w3m_fol_mtx_seed52_sample2.cif")
    cryst_mtx = os.path.join(GT, "1U72.cif")
    cryst_fol = os.path.join(GT, "2W3M.cif")

    load_checked(base_cif, "base")
    load_checked(mtx_cif, "run_mtx")
    load_checked(fol_cif, "run_fol")
    load_checked(cryst_mtx, "c_mtx")
    load_checked(cryst_fol, "c_fol")

    r_b = cmd.align("base and chain A and name CA", "run_mtx and chain A and name CA")
    r_f = cmd.align("run_fol and chain A and name CA", "run_mtx and chain A and name CA")
    r_cm = cmd.align("c_mtx and chain A and polymer and name CA", "run_mtx and chain A and name CA")
    r_cf = cmd.align("c_fol and chain A and polymer and name CA", "run_mtx and chain A and name CA")
    print(f"[DHFR] align: base={r_b[0]:.2f} A, run_fol={r_f[0]:.2f} A, 1U72={r_cm[0]:.2f} A, 2W3M={r_cf[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Ice-blue translucent DHFR cartoon
    cmd.show("cartoon", "run_mtx and chain A")
    cmd.color("ice_cartoon", "run_mtx and chain A")
    cmd.set("cartoon_transparency", 0.62, "run_mtx and chain A")

    # Mint-teal cleft cavity around MTX/FOL
    cmd.create("pock_cav", "run_mtx and chain A and (byres (run_mtx and resn MTX around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.76, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Native NADPH cofactor untouched in background (muted blue-gray sticks)
    cmd.select("cof_ndp", "run_mtx and resn NDP")
    cmd.show("sticks", "cof_ndp")
    cmd.set("stick_radius", 0.16, "cof_ndp")
    cmd.set("stick_transparency", 0.25, "cof_ndp")
    color_sticks_cpk("cof_ndp", "cofactor_gray")

    # Unsteered ejected FOL (13.8 A away, bold slate sticks!)
    cmd.select("base_fol", "base and resn FOL")
    cmd.show("sticks", "base_fol")
    cmd.set("stick_radius", 0.24, "base_fol")
    color_sticks_cpk("base_fol", "slate_closed")

    # Steered MTX (terracotta-orange)
    cmd.select("lig_mtx", "run_mtx and resn MTX")
    cmd.show("sticks", "lig_mtx")
    cmd.set("stick_radius", 0.26, "lig_mtx")
    color_sticks_cpk("lig_mtx", "terra_steer")

    # Steered FOL (rich teal — 180-deg flipped pteridine ring!)
    cmd.select("lig_fol", "run_fol and resn FOL")
    cmd.show("sticks", "lig_fol")
    cmd.set("stick_radius", 0.26, "lig_fol")
    color_sticks_cpk("lig_fol", "teal_open")

    # Crystal MTX (1U72) and Crystal FOL (2W3M chain A) in royal purple
    cmd.select("cryst_mtx", "c_mtx and resn MTX")
    cmd.show("sticks", "cryst_mtx")
    cmd.set("stick_radius", 0.17, "cryst_mtx")
    cmd.color("purple_cryst", "cryst_mtx")

    cmd.select("cryst_fol", "c_fol and chain A and resn FOL")
    cmd.show("sticks", "cryst_fol")
    cmd.set("stick_radius", 0.17, "cryst_fol")
    cmd.color("purple_cryst", "cryst_fol")

    print(
        f"[DHFR] COM(mtx-c_mtx)={com_dist('lig_mtx','cryst_mtx'):.2f} A, "
        f"COM(fol-c_fol)={com_dist('lig_fol','cryst_fol'):.2f} A, "
        f"COM(base_fol-c_fol)={com_dist('base_fol','cryst_fol'):.2f} A",
        flush=True,
    )

    cmd.orient("lig_mtx or lig_fol or base_fol or cof_ndp")
    cmd.turn("y", -18)
    cmd.turn("x", 15)
    cmd.zoom("lig_mtx or lig_fol or base_fol or cof_ndp", buffer=4.0)
    cmd.clip("slab", 65)
    save_panel("panel_s9_dhfr")


def render_abl1():
    """Fig 7c: ABL1 (7N9G, Post-OB0) — Dasatinib (ATP) + Imatinib (Myristoyl, 26.5 A apart).
    Shows unsteered baseline where Imatinib (STI) fails to dock cleanly into the myristoyl pocket
    vs steered STI relocating 26.5 A into the myristoyl pocket (COM 1.00 A, pLDDT 48.8 -> 74.2)."""
    setup_scene()
    base_cif = os.path.join(RUNS, "abl1_7n9g_das_ima/arm0_unsteered/abl1_7n9g_das_ima_seed50_sample0.cif")
    steer_cif = os.path.join(RUNS, "abl1_7n9g_das_ima/w3_steerSTI_maskATP_ppT14_b80/abl1_7n9g_das_ima_seed54_sample4.cif")
    cryst_cif = os.path.join(GT, "7N9G.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    r_b = cmd.align("base and chain A and name CA", "steer and chain A and name CA")
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain A and name CA")
    print(f"[ABL1 7N9G] align base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Full kinase scale: translucent ice-blue cartoon
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.52, "steer and chain A")

    # Subtle mint-teal pocket surfaces around BOTH pockets
    cmd.create("pock_atp", "steer and chain A and (byres (steer and resn 1N1 around 4.5))")
    cmd.hide("everything", "pock_atp")
    cmd.show("surface", "pock_atp")
    cmd.color("mint_cav", "pock_atp")
    cmd.set("transparency", 0.68, "pock_atp")

    cmd.create("pock_myr", "steer and chain A and (byres (steer and resn STI around 4.5))")
    cmd.hide("everything", "pock_myr")
    cmd.show("surface", "pock_myr")
    cmd.color("mint_cav", "pock_myr")
    cmd.set("transparency", 0.68, "pock_myr")

    # Unsteered Imatinib (STI) jammed outside/off-pocket (bold slate sticks)
    cmd.select("base_sti", "base and resn STI")
    cmd.show("sticks", "base_sti")
    cmd.set("stick_radius", 0.30, "base_sti")
    color_sticks_cpk("base_sti", "slate_closed")

    # ATP-site Dasatinib (1N1): teal bold sticks + subtle spheres
    cmd.select("steer_1n1", "steer and resn 1N1")
    cmd.show("sticks", "steer_1n1")
    cmd.set("stick_radius", 0.32, "steer_1n1")
    cmd.show("spheres", "steer_1n1")
    cmd.set("sphere_scale", 0.24, "steer_1n1")
    color_sticks_cpk("steer_1n1", "teal_open")

    # Myristoyl-site steered Imatinib (STI): terracotta bold sticks + subtle spheres
    cmd.select("steer_sti", "steer and resn STI")
    cmd.show("sticks", "steer_sti")
    cmd.set("stick_radius", 0.34, "steer_sti")
    cmd.show("spheres", "steer_sti")
    cmd.set("sphere_scale", 0.26, "steer_sti")
    color_sticks_cpk("steer_sti", "terra_steer")

    # Crystal 7N9G 1N1 & STI (royal purple bold sticks)
    cmd.select("cryst_1n1", "cryst and chain A and resn 1N1")
    if cmd.count_atoms("cryst_1n1") == 0:
        cmd.select("cryst_1n1", "cryst and resn 1N1")
    cmd.show("sticks", "cryst_1n1")
    cmd.set("stick_radius", 0.22, "cryst_1n1")
    cmd.color("purple_cryst", "cryst_1n1")

    cmd.select("cryst_sti", "cryst and chain A and resn STI")
    if cmd.count_atoms("cryst_sti") == 0:
        cmd.select("cryst_sti", "cryst and resn STI")
    cmd.show("sticks", "cryst_sti")
    cmd.set("stick_radius", 0.22, "cryst_sti")
    cmd.color("purple_cryst", "cryst_sti")

    # Dashed line connecting the two pockets (~26.5 A)
    c1 = cmd.centerofmass("steer_1n1")
    c2 = cmd.centerofmass("steer_sti")
    cmd.pseudoatom("pa_1n1", pos=c1)
    cmd.pseudoatom("pa_sti", pos=c2)
    cmd.distance("d_pockets", "pa_1n1", "pa_sti")
    cmd.hide("labels", "d_pockets")
    cmd.color("slate_closed", "d_pockets")
    cmd.set("dash_radius", 0.14, "d_pockets")
    cmd.set("dash_gap", 0.45, "d_pockets")

    print(
        f"[ABL1 7N9G] COM(1N1-cryst)={com_dist('steer_1n1','cryst_1n1'):.2f} A, "
        f"COM(STI-cryst)={com_dist('steer_sti','cryst_sti'):.2f} A, "
        f"COM(base_STI-cryst)={com_dist('base_sti','cryst_sti'):.2f} A, "
        f"pocket_sep={com_dist('steer_1n1','steer_sti'):.2f} A",
        flush=True,
    )

    cmd.orient("steer and chain A")
    cmd.turn("y", 20)
    cmd.turn("x", -10)
    cmd.zoom("(steer and chain A) or base_sti", buffer=2.5)
    save_panel("panel_s9_abl1")


def render_pparg():
    """Fig 7d: PPARg (3K8S) + 2x T2384 (Z27) — Stoichiometry lesson:
    single-ligand unsteered (slate, Site A only, 0/30 siteB) vs 2:1 unsteered cooperative stack (6/30 dual clean)."""
    setup_scene()
    base1_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage3_blind/pparg_t2384_3k8s/baseline/pparg_t2384_3k8s_seed50_sample0.cif")
    dual_cif = os.path.join(RUNS, "pparg_3k8s_2x_t2384/arm0_unsteered/pparg_3k8s_2x_t2384_seed50_sample0.cif")
    cryst_cif = os.path.join(GT, "3K8S.cif")

    load_checked(base1_cif, "base1")
    load_checked(dual_cif, "steer")
    load_checked(cryst_cif, "cryst")

    r_b = cmd.align("base1 and chain A and name CA", "steer and chain A and name CA")
    # Crystal 3K8S Chain B has both Z27 copies (resi 1 and 2)
    r_c = cmd.align("cryst and chain B and polymer and name CA", "steer and chain A and name CA")
    print(f"[PPARg 3K8S] align base1={r_b[0]:.2f} A, cryst chain B={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Ice-blue translucent PPARg LBD cartoon
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.58, "steer and chain A")

    # Mint-teal Y-shaped pocket cavity around BOTH Z27 copies
    cmd.create("pock_cav", "steer and chain A and (byres (steer and resn Z27 around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.74, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Single-ligand 1:1 unsteered baseline Z27 (slate sticks — locked in Site A, siteB empty!)
    cmd.select("lig_base1", "base1 and resn Z27")
    cmd.show("sticks", "lig_base1")
    cmd.set("stick_radius", 0.22, "lig_base1")
    cmd.set("stick_transparency", 0.25, "lig_base1")
    color_sticks_cpk("lig_base1", "slate_closed")

    # Copy 1 (siteA) in teal, Copy 2 (siteB_omega) in terracotta
    d_b1 = com_dist("steer and chain B", "cryst and chain B and resn Z27 and resi 1")
    d_b2 = com_dist("steer and chain B", "cryst and chain B and resn Z27 and resi 2")
    if d_b1 < d_b2:
        ch_a, ch_b = "B", "C"
    else:
        ch_a, ch_b = "C", "B"
    print(f"[PPARg 3K8S] siteA=chain {ch_a}, siteB_omega=chain {ch_b}", flush=True)

    cmd.select("lig_siteA", f"steer and chain {ch_a}")
    cmd.show("sticks", "lig_siteA")
    cmd.set("stick_radius", 0.26, "lig_siteA")
    color_sticks_cpk("lig_siteA", "teal_open")

    cmd.select("lig_siteB", f"steer and chain {ch_b}")
    cmd.show("sticks", "lig_siteB")
    cmd.set("stick_radius", 0.28, "lig_siteB")
    color_sticks_cpk("lig_siteB", "terra_steer")

    # Both Crystal 3K8S Chain B Z27 copies in royal purple
    cmd.select("cryst_z27", "cryst and chain B and resn Z27")
    cmd.show("sticks", "cryst_z27")
    cmd.set("stick_radius", 0.18, "cryst_z27")
    cmd.color("purple_cryst", "cryst_z27")

    print(
        f"[PPARg 3K8S] COM(siteA-c1)={com_dist('lig_siteA','cryst and chain B and resn Z27 and resi 1'):.2f} A, "
        f"COM(siteB-c2)={com_dist('lig_siteB','cryst and chain B and resn Z27 and resi 2'):.2f} A",
        flush=True,
    )

    cmd.orient("lig_siteA or lig_siteB or lig_base1")
    cmd.turn("y", -25)
    cmd.turn("x", 15)
    cmd.zoom("lig_siteA or lig_siteB or lig_base1", buffer=5.0)
    cmd.clip("slab", 60)
    save_panel("panel_s9_pparg")


# =============================================================================
# FIGURE 8: 2026 State Switch, Antibody-Antigen Rescue, Molecular Glue & Wedge
# =============================================================================

def render_egfr():
    """Fig 8a: EGFR (36JV, Dec 2026) — ACTUAL unsteered OpenBind-0 prediction (base_cif: already
    partial aC-out, A1DJT mean 2.46 A) vs surgically sharpened aC-out + A1DJT (0.95 A)."""
    setup_scene()
    base_cif = os.path.join(RUNS, "egfr_36jv_a1djt_acout/arm0_unsteered/egfr_36jv_a1djt_acout_seed50_sample0.cif")
    steer_cif = os.path.join(RUNS, "egfr_36jv_a1djt_acout/w4_surg_aC_ppT30_plNat_b50/egfr_36jv_a1djt_acout_seed51_sample3.cif")
    cryst_out = os.path.join(GT, "36JV.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_out, "c_out")

    # Align kinase core excluding aC-helix (753-768 in auth numbering -> 56-75 in 1-based pred)
    r_b = cmd.align("base and chain A and not resi 56-75 and name CA", "steer and chain A and not resi 56-75 and name CA")
    r_co = cmd.align("c_out and chain A and polymer and not resi 753-768 and name CA", "steer and chain A and not resi 56-75 and name CA")
    print(f"[EGFR 36JV] core align: base={r_b[0]:.2f} A, 36JV={r_co[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Translucent ice-blue EGFR kinase scaffold (hide disordered N/C tails)
    cmd.show("cartoon", "steer and chain A and resi 12-310")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.62, "steer and chain A")

    # Steered sharpened aC-out helix (steer resi 57-73) in rich opaque teal
    cmd.select("ac_out", "steer and chain A and resi 57-73")
    cmd.color("teal_open", "ac_out")
    cmd.set("cartoon_transparency", 0.04, "ac_out")

    # ACTUAL unsteered OpenBind-0 aC-helix (base resi 57-73) in slate
    cmd.select("ac_base", "base and chain A and resi 57-73")
    cmd.show("cartoon", "ac_base")
    cmd.color("slate_closed", "ac_base")
    cmd.set("cartoon_transparency", 0.12, "ac_base")

    # Mint-teal back-pocket cavity around A1DJT
    cmd.create("pock_cav", "steer and chain A and (byres (steer and resn A1DJT around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")

    # ACTUAL unsteered OpenBind-0 A1DJT (bold slate sticks)
    cmd.select("lig_base", "base and resn A1DJT")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.24, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Steered A1DJT (terracotta bold sticks)
    cmd.select("lig_steer", "steer and resn A1DJT")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.27, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 36JV A1DJT (chain A, royal purple)
    cmd.select("lig_cryst", "c_out and chain A and resn A1DJT")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.19, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    print(
        f"[EGFR 36JV] COM(steer-cryst)={com_dist('lig_steer','lig_cryst'):.2f} A, "
        f"COM(base-cryst)={com_dist('lig_base','lig_cryst'):.2f} A, "
        f"aC-helix COM shift(base->steer)={com_dist('ac_out','ac_base'):.2f} A",
        flush=True,
    )

    cmd.orient("ac_out or ac_base or lig_steer or lig_base")
    cmd.turn("y", -30)
    cmd.turn("x", 15)
    cmd.zoom("ac_out or ac_base or lig_steer or lig_base", buffer=5.5)
    cmd.clip("slab", 62)
    save_panel("panel_s9_egfr")


def render_kras_nb84():
    """Fig 8b: KRas G12V + Nanobody 84 (8BE3) — 100% blind Ab-Ag rescue (DockQ 0.541)."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "ab_8be3_kras_nb84/w3_blind_ppT25_b80/ab_8be3_kras_nb84_seed54_sample0.cif")
    base_cif = os.path.join(RUNS, "ab_8be3_kras_nb84/arm0_unsteered/ab_8be3_kras_nb84_seed55_sample3.cif")
    cryst_cif = os.path.join(GT, "8BE3.cif")

    load_checked(steer_cif, "steer")
    load_checked(base_cif, "base")
    load_checked(cryst_cif, "cryst")

    # Align unsteered and crystal strictly on KRas antigen (chain B in pred, chain A in 8BE3)
    # In 8BE3: chain A (KRas) pairs with chain A00A (Nb84); chain R (KRas) pairs with AA0A (Nb84)
    r_b = cmd.align("base and chain B and name CA", "steer and chain B and name CA")
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain B and name CA")
    print(f"[8BE3] KRas align: base={r_b[0]:.2f} A, cryst(A)={r_c[0]:.2f} A", flush=True)

    # Check which Nb84 chain in 8BE3 is closest to chain A (KRas)
    d_a00a = com_dist("cryst and chain A00A", "steer and chain A")
    d_aa0a = com_dist("cryst and chain AA0A", "steer and chain A")
    nb_ch = "A00A" if d_a00a < d_aa0a else "AA0A"
    print(f"[8BE3] cryst Nb84 chain={nb_ch} (d_A00A={d_a00a:.2f} A, d_AA0A={d_aa0a:.2f} A)", flush=True)

    cmd.hide("everything")

    # KRas antigen (steer chain B, structured core resi 1-166) in ice-blue
    cmd.show("cartoon", "steer and chain B and resi 1-166")
    cmd.color("ice_cartoon", "steer and chain B")
    cmd.set("cartoon_transparency", 0.32, "steer and chain B")

    # Native GDP in KRas (bold sticks)
    cmd.select("kras_gdp", "steer and resn GDP")
    cmd.show("sticks", "kras_gdp")
    cmd.set("stick_radius", 0.24, "kras_gdp")
    color_sticks_cpk("kras_gdp", "terra_steer")

    # Unsteered Nb84 stuck ~60 A away on wrong decoy face (slate cartoon, structured core 1-112)
    cmd.show("cartoon", "base and chain A and resi 1-112")
    cmd.color("slate_closed", "base and chain A")
    cmd.set("cartoon_transparency", 0.20, "base and chain A")

    # 100% Blind steered Nb84 at Switch-I epitope (rich teal cartoon, structured core 1-112)
    cmd.show("cartoon", "steer and chain A and resi 1-112")
    cmd.color("teal_open", "steer and chain A")
    cmd.set("cartoon_transparency", 0.08, "steer and chain A")

    # Crystal 8BE3 Nb84 (translucent royal-purple cartoon)
    cmd.show("cartoon", f"cryst and chain {nb_ch} and resi 1-112")
    cmd.color("purple_cryst", f"cryst and chain {nb_ch}")
    cmd.set("cartoon_transparency", 0.40, f"cryst and chain {nb_ch}")

    print(
        f"[8BE3] COM(steer_Nb-cryst_Nb)={com_dist('steer and chain A and resi 1-112', f'cryst and chain {nb_ch} and resi 1-112'):.2f} A, "
        f"COM(steer_Nb-base_Nb)={com_dist('steer and chain A and resi 1-112', 'base and chain A and resi 1-112'):.2f} A",
        flush=True,
    )

    core_sel = "(steer and chain B and resi 1-166) or (steer and chain A and resi 1-112) or (base and chain A and resi 1-112)"
    cmd.orient(core_sel)
    cmd.turn("y", 12)
    cmd.turn("x", -10)
    cmd.zoom(core_sel, buffer=2.4)
    save_panel("panel_s9_8be3")


def render_kras_36jm():
    """Fig 8c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026) — Neomorphic molecular glue,
    showing ACTUAL unsteered A1AOL (1.45 A, slate sticks) alongside steered (1.24 A) & crystal."""
    setup_scene()
    base_cif = os.path.join(RUNS, "kras_cypa_36jm_a1aol/arm0_unsteered/kras_cypa_36jm_a1aol_seed51_sample4.cif")
    steer_cif = os.path.join(RUNS, "kras_cypa_36jm_a1aol/w3_gentle_ppT135_plT13_b80/kras_cypa_36jm_a1aol_seed51_sample4.cif")
    cryst_cif = os.path.join(GT, "36JM.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align unsteered and crystal KRAS (chain A) onto steer KRAS (chain A)
    r_b = cmd.align("base and chain A and name CA", "steer and chain A and name CA")
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain A and name CA")
    print(f"[36JM] KRAS align: base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # KRAS Q61H (ice-blue cartoon)
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.48, "steer and chain A")

    # CypA (soft teal cartoon)
    cmd.show("cartoon", "steer and chain B")
    cmd.color("soft_teal", "steer and chain B")
    cmd.set("cartoon_transparency", 0.44, "steer and chain B")

    # Native GNP cofactor in KRAS (muted blue-gray sticks)
    cmd.select("kras_gnp", "steer and resn GNP")
    cmd.show("sticks", "kras_gnp")
    cmd.set("stick_radius", 0.18, "kras_gnp")
    color_sticks_cpk("kras_gnp", "cofactor_gray")

    # Mint-teal interfacial glue pocket surface
    cmd.create("pock_cav", "steer and polymer and (byres (steer and resn A1AOL around 4.2))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.74, "pock_cav")

    # Unsteered baseline A1AOL (slate sticks — already near pocket at 1.45 A!)
    cmd.select("lig_base", "base and resn A1AOL")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.24, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Steered molecular glue A1AOL (terracotta bold sticks)
    cmd.select("lig_steer", "steer and resn A1AOL")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.28, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 36JM A1AOL (pick the exact crystal copy matching steered A1AOL, royal purple)
    d_c = com_dist("cryst and chain C and resn A1AOL", "lig_steer")
    d_d = com_dist("cryst and chain D and resn A1AOL", "lig_steer")
    glue_ch = "C" if d_c < d_d else "D"
    print(f"[36JM] cryst A1AOL chain={glue_ch} (d_C={d_c:.2f} A, d_D={d_d:.2f} A)", flush=True)
    cmd.select("lig_cryst", f"cryst and chain {glue_ch} and resn A1AOL")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.20, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    print(
        f"[36JM] COM(steer-cryst)={com_dist('lig_steer','lig_cryst'):.2f} A, "
        f"COM(base-cryst)={com_dist('lig_base','lig_cryst'):.2f} A",
        flush=True,
    )

    cmd.orient("steer and (chain A or chain B)")
    cmd.turn("y", -18)
    cmd.turn("x", 15)
    cmd.zoom("steer and (chain A or chain B)", buffer=2.2)
    save_panel("panel_s9_36jm")


def render_arf1_1s9d():
    """Fig 8d: Arf1-Sec7-GDP + Brefeldin A (1S9D) — Interfacial wedge,
    showing ACTUAL unsteered AFB (slate sticks, 1.74 A / best 1.18 A) alongside steered (0.78 A) & crystal."""
    setup_scene()
    base_cif = os.path.join(RUNS, "arf1_sec7_1s9d_bfa/arm0_unsteered/arf1_sec7_1s9d_bfa_seed51_sample2.cif")
    steer_cif = os.path.join(RUNS, "arf1_sec7_1s9d_bfa/w3_gentle_ppT15_plT14_b80/arf1_sec7_1s9d_bfa_seed52_sample0.cif")
    cryst_cif = os.path.join(GT, "1S9D.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align unsteered and crystal Arf1 (chain A) + Sec7 (chain E) onto steer (A=Arf1, B=Sec7)
    r_b = cmd.align("base and (chain A or chain B) and name CA", "steer and (chain A or chain B) and name CA")
    r_c = cmd.align("cryst and (chain A or chain E) and polymer and name CA", "steer and (chain A or chain B) and name CA")
    print(f"[1S9D] complex align: base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Arf1 (ice-blue cartoon)
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.50, "steer and chain A")

    # Sec7 (soft teal cartoon)
    cmd.show("cartoon", "steer and chain B")
    cmd.color("soft_teal", "steer and chain B")
    cmd.set("cartoon_transparency", 0.45, "steer and chain B")

    # Native GDP in Arf1 (muted blue-gray sticks)
    cmd.select("arf_gdp", "steer and resn GDP")
    cmd.show("sticks", "arf_gdp")
    cmd.set("stick_radius", 0.20, "arf_gdp")
    color_sticks_cpk("arf_gdp", "cofactor_gray")

    # Mint-teal interfacial wedge pocket
    cmd.create("pock_cav", "steer and polymer and (byres (steer and resn AFB around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.74, "pock_cav")

    # Unsteered baseline Brefeldin A (AFB, slate sticks)
    cmd.select("lig_base", "base and resn AFB")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.25, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Steered Brefeldin A (AFB, terracotta bold sticks)
    cmd.select("lig_steer", "steer and resn AFB")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.30, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 1S9D AFB (royal purple)
    cmd.select("lig_cryst", "cryst and resn AFB")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.21, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    print(
        f"[1S9D] COM(steer-cryst)={com_dist('lig_steer','lig_cryst'):.2f} A, "
        f"COM(base-cryst)={com_dist('lig_base','lig_cryst'):.2f} A",
        flush=True,
    )

    cmd.orient("steer and (chain A or chain B)")
    cmd.turn("y", 18)
    cmd.turn("x", -12)
    cmd.zoom("steer and (chain A or chain B)", buffer=2.2)
    save_panel("panel_s9_1s9d")


def main():
    funcs = {
        "hsp90": render_hsp90,
        "dhfr": render_dhfr,
        "abl1": render_abl1,
        "pparg": render_pparg,
        "egfr": render_egfr,
        "8be3": render_kras_nb84,
        "36jm": render_kras_36jm,
        "1s9d": render_arf1_1s9d,
    }
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(funcs.keys())
    for t in targets:
        funcs[t]()
    cmd.quit()


if __name__ == "__main__":
    main()
