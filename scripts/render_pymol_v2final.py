# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Render all 14 Nature-style ray-traced 3D PyMOL panels (1800x1400, 300 DPI)
for Figures 1-4 of colabfold-sparse-steering using fresh Steer v2-Final CIFs.

Palette (consistent across all figures):
  - Protein scaffold cartoon : light slate/silver-blue (#B8CCE0, translucent)
  - Crystal ground truth     : rich gold/amber (#D49B1A) [second state: steel-blue #4E79A7]
  - Unsteered baseline       : muted coral/salmon (#D96B6B) -- ALWAYS VISIBLE
  - Steer v2-Final pose      : vibrant Nature teal (#0F8B8D)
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
UR = os.path.join(ROOT, "altpose_bench", "ligand_steering", "stage15_final", "unified_rerun")
OUT_RAW = os.path.join(REPO, "figures", "pymol_raw_v2final")
OUT_PSE = os.path.join(REPO, "figures", "pymol_sessions_v2final")
os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_PSE, exist_ok=True)

COLORS = {
    "ice_cartoon":  [0.72, 0.80, 0.88],   # clean light slate/silver-blue scaffold
    "ice_partner":  [0.82, 0.86, 0.90],   # paler ice-gray second chain
    "gold_gt":      [0.85, 0.62, 0.10],   # rich gold/amber crystal ground truth
    "steel_gt2":    [0.29, 0.47, 0.66],   # steel-blue secondary crystal state
    "coral_un":     [0.85, 0.40, 0.40],   # muted coral/salmon unsteered baseline
    "teal_steer":   [0.06, 0.56, 0.56],   # vibrant Nature teal Steer v2-Final
    "mint_cav":     [0.52, 0.84, 0.80],   # soft translucent pocket cavity
    "char_side":    [0.32, 0.37, 0.44],   # charcoal cofactor/sidechain accent
    "faint_atp":    [0.55, 0.58, 0.64],   # muted gray ATP/GDP reference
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
    cmd.set("ambient", 0.50)
    cmd.set("direct", 0.50)
    cmd.set("spec_reflect", 0.10)
    cmd.set("spec_power", 40)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("cartoon_oval_length", 1.25)
    cmd.set("cartoon_oval_width", 0.26)
    cmd.set("stick_radius", 0.22)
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


def save_panel(name):
    png_path = os.path.join(OUT_RAW, f"{name}.png")
    pse_path = os.path.join(OUT_PSE, f"{name}.pse")
    cmd.png(png_path, width=1800, height=1400, dpi=300, ray=1)
    cmd.save(pse_path)
    print(f"[SAVED] {png_path} ({os.path.getsize(png_path)//1024} KB)", flush=True)


def pick_closest_copy(obj, resn, ref_sel, out_sel):
    """If an object has multiple copies of ligand `resn`, pick the single copy closest to `ref_sel`."""
    # Get unique (chain, resi) pairs
    seen = []
    cmd.iterate(f"{obj} and resn {resn}", "seen.append((chain, resi))", space={"seen": seen})
    pairs = sorted(set(seen))
    if not pairs:
        cmd.select(out_sel, "none")
        return None
    best_pair = pairs[0]
    best_d = 1e9
    ref_com = cmd.centerofmass(ref_sel)
    for ch, ri in pairs:
        s = f"{obj} and chain {ch} and resi {ri} and resn {resn}"
        c = cmd.centerofmass(s)
        d = sum((a - b) ** 2 for a, b in zip(c, ref_com)) ** 0.5
        if d < best_d:
            best_d = d
            best_pair = (ch, ri)
    ch, ri = best_pair
    cmd.select(out_sel, f"{obj} and chain {ch} and resi {ri} and resn {resn}")
    return best_d


# ---------------------------------------------------------------------------
# FIGURE 1: CONFORMATIONAL ENSEMBLES
# ---------------------------------------------------------------------------

def render_p1a_serca():
    """Fig 1a: SERCA (1SU4 open E1 vs 3B9B closed E2) — unsteered vs Steer v2-Final."""
    setup_scene()
    gt_e1 = os.path.join(ROOT, "altpose_bench/ground_truth/1SU4.cif")
    gt_e2 = os.path.join(ROOT, "altpose_bench/ground_truth/3B9B.cif")
    un_cif = os.path.join(UR, "suite_a_conf/serca/unsteered/arm_conformation_r1/serca_e1_e2_seed54_sample4.cif")
    st_cif = os.path.join(UR, "suite_a_conf/serca/thr50/serca_e1_e2_seed54_sample3.cif")

    load_checked(gt_e1, "gt_e1")
    load_checked(gt_e2, "gt_e2")
    load_checked(un_cif, "un")
    load_checked(st_cif, "st")

    # Align on TM helices so cytosolic A/N/P domain swing is dramatic and unambiguous
    tm = "polymer and name CA and (resi 55-110 or resi 250-310 or resi 750-980)"
    r1 = cmd.align(f"gt_e1 and chain A and {tm}", f"gt_e2 and chain A and {tm}")
    r2 = cmd.align(f"un and {tm}", f"gt_e2 and chain A and {tm}")
    r3 = cmd.align(f"st and {tm}", f"gt_e2 and chain A and {tm}")
    print(f"[SERCA] TM align: e1={r1[0]:.2f}, un={r2[0]:.2f}, st={r3[0]:.2f}", flush=True)

    cmd.hide("everything")
    # Translucent TM base from steered
    cmd.show("cartoon", "st and polymer")
    cmd.color("ice_cartoon", "st and polymer")
    cmd.set("cartoon_transparency", 0.65, "st and polymer")

    # Cytosolic actuator/nucleotide headgroup (resi 1-245 and 340-740)
    head = "polymer and (resi 1-245 or resi 340-740)"
    # Crystal E1 (open) — translucent steel-blue reference
    cmd.show("cartoon", f"gt_e1 and chain A and {head}")
    cmd.color("steel_gt2", f"gt_e1 and chain A and {head}")
    cmd.set("cartoon_transparency", 0.55, f"gt_e1 and chain A and {head}")

    # Crystal E2 (closed) — rich gold reference
    cmd.show("cartoon", f"gt_e2 and chain A and {head}")
    cmd.color("gold_gt", f"gt_e2 and chain A and {head}")
    cmd.set("cartoon_transparency", 0.25, f"gt_e2 and chain A and {head}")

    # Unsteered (E1-locked) — muted coral/salmon
    cmd.show("cartoon", f"un and {head}")
    cmd.color("coral_un", f"un and {head}")
    cmd.set("cartoon_transparency", 0.15, f"un and {head}")

    # Steer v2-Final (shifted toward E2) — vibrant teal
    cmd.color("teal_steer", f"st and {head}")
    cmd.set("cartoon_transparency", 0.0, f"st and {head}")

    cmd.orient("st and polymer")
    cmd.turn("y", 25)
    cmd.turn("x", -10)
    cmd.zoom("st and polymer or gt_e1 and chain A", buffer=4.0)
    save_panel("p1a_serca")


def render_p1b_abl1():
    """Fig 1b: ABL1 Kinase (2GQG DFG-in vs 1IEP DFG-out, Full MSA) — hits BOTH states <2 A."""
    setup_scene()
    gt_in = os.path.join(ROOT, "altpose_bench/ligand_steering/stage12_falsification/gt/2GQG.cif")
    gt_out = os.path.join(ROOT, "altpose_bench/ligand_steering/stage12_falsification/gt/1IEP.cif")
    un_cif = os.path.join(UR, "suite_a_conf/abl1_2gqg_1iep/unsteered/arm_conformation_r1/abl1_2gqg_1iep_seed50_sample4.cif")
    st_out = os.path.join(UR, "suite_a_conf/abl1_2gqg_1iep/conf_d050/arm_conformation_r1/abl1_2gqg_1iep_seed54_sample1.cif")

    load_checked(gt_in, "gt_in")
    load_checked(gt_out, "gt_out")
    load_checked(un_cif, "un")
    load_checked(st_out, "st_out")

    # Align strictly on C-lobe (resi 145-265 in pred; use align on polymer CA)
    r1 = cmd.align("gt_in and chain A and polymer and name CA", "st_out and polymer and name CA")
    r2 = cmd.align("gt_out and chain A and polymer and name CA", "st_out and polymer and name CA")
    r3 = cmd.align("un and polymer and name CA", "st_out and polymer and name CA")
    print(f"[ABL1] align: gt_in={r1[0]:.2f}, gt_out={r2[0]:.2f}, un={r3[0]:.2f}", flush=True)

    cmd.hide("everything")
    # Translucent light slate scaffold
    cmd.show("cartoon", "st_out and polymer")
    cmd.color("ice_cartoon", "st_out and polymer")
    cmd.set("cartoon_transparency", 0.65, "st_out and polymer")

    # Activation loop + DFG motif: in ABL1 pred (274 aa, starts at ~229 in 2GQG/1IEP), DFG is ~resi 152-154 (381-383 in PDB)
    # Highlight activation loop (pred resi 148-180, PDB resi 377-409)
    aloop_p = "polymer and resi 148-180"
    aloop_g = "chain A and polymer and resi 377-409"

    cmd.show("cartoon", f"gt_in and {aloop_g}")
    cmd.color("steel_gt2", f"gt_in and {aloop_g}")
    cmd.set("cartoon_transparency", 0.40, f"gt_in and {aloop_g}")

    cmd.show("cartoon", f"gt_out and {aloop_g}")
    cmd.color("gold_gt", f"gt_out and {aloop_g}")
    cmd.set("cartoon_transparency", 0.05, f"gt_out and {aloop_g}")

    cmd.show("cartoon", f"un and {aloop_p}")
    cmd.color("coral_un", f"un and {aloop_p}")
    cmd.set("cartoon_transparency", 0.05, f"un and {aloop_p}")

    cmd.color("teal_steer", f"st_out and {aloop_p}")
    cmd.set("cartoon_transparency", 0.0, f"st_out and {aloop_p}")

    # Show DFG Phe sidechain as sticks (pred resi 153, PDB resi 382)
    for obj, rsel, col in [
        ("gt_in", "chain A and resi 382", "steel_gt2"),
        ("gt_out", "chain A and resi 382", "gold_gt"),
        ("un", "resi 153", "coral_un"),
        ("st_out", "resi 153", "teal_steer"),
    ]:
        sel = f"{obj} and {rsel} and not name C+O+N"
        if cmd.count_atoms(sel) > 0:
            cmd.show("sticks", sel)
            cmd.set("stick_radius", 0.22, sel)
            cmd.color(col, sel)

    cmd.orient(f"st_out and {aloop_p}")
    cmd.turn("y", 20)
    cmd.turn("x", -15)
    cmd.zoom(f"(st_out and {aloop_p}) or (gt_out and {aloop_g}) or (un and {aloop_p})", buffer=7.0)
    save_panel("p1b_abl1")


# ---------------------------------------------------------------------------
# FIGURE 2: CRYPTIC & ALLOSTERIC POCKETS
# ---------------------------------------------------------------------------

def render_lig_panel(
    panel_name,
    gt_cif,
    un_cif,
    st_cif,
    lig_resn,
    gt_chain="A",
    st_chain=None,
    extra_gt_lig=None,
    rot_y=0,
    rot_x=0,
    zoom_buf=8.5,
    two_chain_partner=False,
):
    """Generic clean Nature-style protein-ligand panel with GT (gold), Unsteered (coral), Steer v2-Final (teal)."""
    setup_scene()
    load_checked(gt_cif, "gt")
    load_checked(un_cif, "un")
    load_checked(st_cif, "st")

    # Align on polymer CA (chain-specific when heteromer/complex)
    gt_align_sel = f"gt and chain {gt_chain} and polymer and name CA" if gt_chain else "gt and polymer and name CA"
    st_align_sel = f"st and chain {st_chain} and polymer and name CA" if st_chain else "st and polymer and name CA"
    un_align_sel = f"un and chain {st_chain} and polymer and name CA" if st_chain else "un and polymer and name CA"
    r_gt = cmd.align(gt_align_sel, st_align_sel)
    r_un = cmd.align(un_align_sel, st_align_sel)
    print(f"[{panel_name}] align: gt={r_gt[0]:.2f} A, un={r_un[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Translucent light slate-blue protein scaffold (steered)
    if two_chain_partner:
        cmd.show("cartoon", "st and polymer")
        cmd.color("ice_cartoon", "st and chain A and polymer")
        cmd.color("ice_partner", "st and not chain A and polymer")
        cmd.set("cartoon_transparency", 0.50, "st and polymer")
    else:
        cmd.show("cartoon", "st and polymer")
        cmd.color("ice_cartoon", "st and polymer")
        cmd.set("cartoon_transparency", 0.55, "st and polymer")

    # Steered ligand (vibrant teal bold sticks)
    cmd.select("lig_st_all", f"st and resn {lig_resn}")
    # If homomer / multiple copies, pick closest to GT
    cmd.select("lig_gt_all", f"gt and resn {lig_resn}" + (f" and chain {gt_chain}" if gt_chain else ""))
    if cmd.count_atoms("lig_gt_all") == 0:
        cmd.select("lig_gt_all", f"gt and resn {lig_resn}")

    # Pick single matching copy of st and gt
    pick_closest_copy("st", lig_resn, "lig_gt_all", "lig_st")
    d_st = pick_closest_copy("gt", lig_resn, "lig_st", "lig_gt")
    d_un = pick_closest_copy("un", lig_resn, "lig_gt", "lig_un")
    print(f"[{panel_name}] atoms: gt={cmd.count_atoms('lig_gt')}, un={cmd.count_atoms('lig_un')}, st={cmd.count_atoms('lig_st')} | COM dist: st={d_st:.2f} A, un={d_un:.2f} A", flush=True)

    # Optional faint cofactor/ATP reference in GT
    if extra_gt_lig:
        cmd.select("extra_lig", f"gt and resn {extra_gt_lig}" + (f" and chain {gt_chain}" if gt_chain else ""))
        if cmd.count_atoms("extra_lig") > 0:
            cmd.show("sticks", "extra_lig")
            cmd.set("stick_radius", 0.13, "extra_lig")
            color_sticks_cpk("extra_lig", "faint_atp")

    # Crystal GT ligand — rich gold sticks
    cmd.show("sticks", "lig_gt")
    cmd.set("stick_radius", 0.21, "lig_gt")
    color_sticks_cpk("lig_gt", "gold_gt")

    # Unsteered baseline ligand — muted coral/salmon bold sticks (ALWAYS VISIBLE!)
    cmd.show("sticks", "lig_un")
    cmd.set("stick_radius", 0.24, "lig_un")
    color_sticks_cpk("lig_un", "coral_un")

    # Steer v2-Final ligand — vibrant teal bold sticks
    cmd.show("sticks", "lig_st")
    cmd.set("stick_radius", 0.25, "lig_st")
    color_sticks_cpk("lig_st", "teal_steer")

    # Soft translucent pocket cavity around steered ligand
    cmd.create("pock_cav", "st and polymer and (byres (lig_st around 4.8))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.78, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Orient on union of all three ligands so unsteered is NEVER clipped!
    cmd.select("focus_ligs", "lig_gt or lig_un or lig_st")
    cmd.orient("focus_ligs")
    if rot_y:
        cmd.turn("y", rot_y)
    if rot_x:
        cmd.turn("x", rot_x)
    cmd.zoom("focus_ligs", buffer=zoom_buf)
    save_panel(panel_name)


def render_p2a_8c1e():
    render_lig_panel(
        "p2a_8c1e",
        gt_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage11_rebuttal/gt/8C1E.cif"),
        un_cif=os.path.join(UR, "suite_d_rebuttal/8c1e/unsteered/arm_coupled_r1/8c1e_aurka_t0x_seed53_sample4.cif"),
        st_cif=os.path.join(UR, "suite_d_rebuttal/8c1e/pocket_r2_d050/arm_pocket_r2/8c1e_aurka_t0x_seed55_sample0.cif"),
        lig_resn="T0X",
        gt_chain="A",
        extra_gt_lig="ATP",
        rot_y=15,
        rot_x=-10,
        zoom_buf=9.0,
    )


def render_p2b_8tk3():
    render_lig_panel(
        "p2b_8tk3",
        gt_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage6_postcutoff/gt/8TK3.cif"),
        un_cif=os.path.join(UR, "suite_b_ligands/core/8tk3/unsteered/arm_coupled_r1/vhr_8tk3_2024_seed51_sample3.cif"),
        st_cif=os.path.join(UR, "suite_b_ligands/core/8tk3/auto_d050/arm2_high/vhr_8tk3_2024_seed55_sample4.cif"),
        lig_resn="I2X",
        gt_chain="A",
        rot_y=-20,
        rot_x=15,
        zoom_buf=9.0,
    )


def render_p2c_1s9d():
    render_lig_panel(
        "p2c_1s9d",
        gt_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage9_drugmech/gt/1S9D.cif"),
        un_cif=os.path.join(UR, "suite_b_ligands/core/1s9d/unsteered/arm_coupled_r1/arf1_sec7_1s9d_bfa_seed51_sample0.cif"),
        st_cif=os.path.join(UR, "suite_b_ligands/core/1s9d/pocket_r2_d050/arm_pocket_r1/arf1_sec7_1s9d_bfa_seed51_sample2.cif"),
        lig_resn="AFB",
        gt_chain=None,
        extra_gt_lig="GDP",
        rot_y=20,
        rot_x=-10,
        zoom_buf=9.5,
        two_chain_partner=True,
    )


def render_p2d_1vrt():
    """Fig 2d: 1VRT HIV-1 RT Nevirapine — align strictly on p66 NNRTI palm/fingers domain (resi 90-240)."""
    setup_scene()
    gt_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/ground_truth/1VRT.cif")
    un_cif = os.path.join(UR, "suite_b_ligands/core/1vrt/unsteered/arm_coupled_r1/hiv1_rt_nvp_seed52_sample1.cif")
    st_cif = os.path.join(UR, "suite_b_ligands/core/1vrt/auto_d050/arm2_high/hiv1_rt_nvp_seed54_sample0.cif")
    load_checked(gt_cif, "gt")
    load_checked(un_cif, "un")
    load_checked(st_cif, "st")

    # Align strictly on NNRTI pocket region (resi 90-240): GT chain A onto ST chain B (where NVP binds in this homomer-equivalent subunit)
    r_gt = cmd.super("gt and chain A and polymer and name CA and resi 90-240", "st and chain B and polymer and name CA and resi 90-240")
    r_un = cmd.super("un and chain A and polymer and name CA and resi 90-240", "st and chain B and polymer and name CA and resi 90-240")
    print(f"[p2d_1vrt] NNRTI-pocket super (onto st chain B): gt={r_gt[0]:.2f} A, un={r_un[0]:.2f} A", flush=True)

    cmd.hide("everything")
    cmd.show("cartoon", "st and polymer")
    cmd.color("ice_cartoon", "st and chain A and polymer")
    cmd.color("ice_partner", "st and chain B and polymer")
    cmd.set("cartoon_transparency", 0.55, "st and polymer")

    cmd.select("lig_gt", "gt and chain A and resn NVP")
    cmd.select("lig_un", "un and resn NVP")
    cmd.select("lig_st", "st and resn NVP")
    d_st = sum((a - b) ** 2 for a, b in zip(cmd.centerofmass("lig_st"), cmd.centerofmass("lig_gt"))) ** 0.5
    d_un = sum((a - b) ** 2 for a, b in zip(cmd.centerofmass("lig_un"), cmd.centerofmass("lig_gt"))) ** 0.5
    print(f"[p2d_1vrt] atoms: gt={cmd.count_atoms('lig_gt')}, un={cmd.count_atoms('lig_un')}, st={cmd.count_atoms('lig_st')} | COM dist: st={d_st:.2f} A, un={d_un:.2f} A", flush=True)

    cmd.show("sticks", "lig_gt")
    cmd.set("stick_radius", 0.21, "lig_gt")
    color_sticks_cpk("lig_gt", "gold_gt")

    cmd.show("sticks", "lig_un")
    cmd.set("stick_radius", 0.24, "lig_un")
    color_sticks_cpk("lig_un", "coral_un")

    cmd.show("sticks", "lig_st")
    cmd.set("stick_radius", 0.25, "lig_st")
    color_sticks_cpk("lig_st", "teal_steer")

    cmd.create("pock_cav", "st and polymer and (byres (lig_st around 4.8))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.78, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    cmd.select("focus_ligs", "lig_gt or lig_un or lig_st")
    cmd.orient("focus_ligs")
    cmd.turn("y", 20)
    cmd.turn("x", -15)
    cmd.zoom("focus_ligs", buffer=8.5)
    save_panel("p2d_1vrt")


# ---------------------------------------------------------------------------
# FIGURE 3: MOLECULAR GLUE, MULTI-LIGAND EGFR, AB-AG, KRAS pMHC
# ---------------------------------------------------------------------------

def render_p3a_8vl9():
    render_lig_panel(
        "p3a_8vl9",
        gt_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage11_rebuttal/gt/8VL9.cif"),
        un_cif=os.path.join(UR, "suite_d_rebuttal/8vl9/unsteered/arm_multiligand_r1/8vl9_vhl_elobc_cdo1_a1aci_seed54_sample1.cif"),
        st_cif=os.path.join(UR, "suite_d_rebuttal/8vl9/auto_d050/arm0_stock/8vl9_vhl_elobc_cdo1_a1aci_seed51_sample2.cif"),
        lig_resn="A1ACI",
        gt_chain="A",
        st_chain="A",
        rot_y=15,
        rot_x=10,
        zoom_buf=7.5,
        two_chain_partner=True,
    )


def render_p3b_36jv():
    render_lig_panel(
        "p3b_36jv",
        gt_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage9_drugmech/gt/36JV.cif"),
        un_cif=os.path.join(UR, "suite_c_complexes/multiligand/36jv/unsteered/arm_coupled_r1/egfr_36jv_a1djt_acout_seed54_sample3.cif"),
        st_cif=os.path.join(UR, "suite_c_complexes/multiligand/36jv/auto_d050/arm1_mid/egfr_36jv_a1djt_acout_seed52_sample2.cif"),
        lig_resn="A1DJT",
        gt_chain="A",
        rot_y=-20,
        rot_x=10,
        zoom_buf=7.5,
    )


def render_p3c_8be3():
    """Fig 3c: 8BE3 KRAS-Nb84 Ab-Ag — align on KRAS, show GT Nb84 (gold), Unsteered Nb84 (coral), Steered Nb84 (teal)."""
    setup_scene()
    gt_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage9_drugmech/gt/8BE3.cif")
    un_cif = os.path.join(UR, "suite_c_complexes/abag_pmhc/8be3/unsteered/arm_interface_r1/ab_8be3_kras_nb84_seed52_sample2.cif")
    st_cif = os.path.join(UR, "suite_c_complexes/abag_pmhc/8be3/interface_d050/arm_interface_r2/ab_8be3_kras_nb84_seed54_sample2.cif")

    load_checked(gt_cif, "gt")
    load_checked(un_cif, "un")
    load_checked(st_cif, "st")

    # Pred: chain B is KRAS (190 aa), chain A is Nb84 (122 aa).
    # GT: chain A is KRAS (164 aa), check which Nb84 chain (AA0A or A00A) is closest to GT chain A.
    r_gt = cmd.align("gt and chain A and polymer and name CA", "st and chain B and polymer and name CA")
    r_un = cmd.align("un and chain B and polymer and name CA", "st and chain B and polymer and name CA")
    d_aa = sum((a - b) ** 2 for a, b in zip(cmd.centerofmass("gt and chain AA0A"), cmd.centerofmass("gt and chain A"))) ** 0.5
    d_a0 = sum((a - b) ** 2 for a, b in zip(cmd.centerofmass("gt and chain A00A"), cmd.centerofmass("gt and chain A"))) ** 0.5
    gt_nb = "AA0A" if d_aa < d_a0 else "A00A"
    print(f"[8BE3] align KRAS: gt={r_gt[0]:.2f}, un={r_un[0]:.2f} | gt_nb={gt_nb} (d_aa={d_aa:.1f}, d_a0={d_a0:.1f})", flush=True)

    cmd.hide("everything")
    # KRAS antigen in opaque light slate-blue
    cmd.show("cartoon", "st and chain B and polymer")
    cmd.color("ice_cartoon", "st and chain B and polymer")
    cmd.set("cartoon_transparency", 0.15, "st and chain B and polymer")
    if cmd.count_atoms("st and resn GDP") > 0:
        cmd.show("sticks", "st and resn GDP")
        cmd.set("stick_radius", 0.16, "st and resn GDP")
        color_sticks_cpk("st and resn GDP", "faint_atp")

    # Crystal Nb84 — rich gold
    cmd.show("cartoon", f"gt and chain {gt_nb} and polymer")
    cmd.color("gold_gt", f"gt and chain {gt_nb} and polymer")
    cmd.set("cartoon_transparency", 0.20, f"gt and chain {gt_nb} and polymer")

    # Unsteered Nb84 (decoy on opposite face!) — muted coral/salmon
    cmd.show("cartoon", "un and chain A and polymer")
    cmd.color("coral_un", "un and chain A and polymer")
    cmd.set("cartoon_transparency", 0.08, "un and chain A and polymer")

    # Steer v2-Final Nb84 (DockQ 0.619!) — vibrant teal
    cmd.show("cartoon", "st and chain A and polymer")
    cmd.color("teal_steer", "st and chain A and polymer")
    cmd.set("cartoon_transparency", 0.0, "st and chain A and polymer")

    focus = f"(st and polymer) or (gt and chain {gt_nb}) or (un and chain A)"
    cmd.orient(focus)
    cmd.turn("y", 20)
    cmd.turn("x", -10)
    cmd.zoom(focus, buffer=4.5)
    save_panel("p3c_8be3")


def render_p3d_7ow6():
    """Fig 3d: 7OW6 KRAS G12D pMHC-TCR — align on MHC-I chain A, show peptide C (gold GT, coral unsteered, teal steered)."""
    setup_scene()
    gt_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage10_pmhc/pdb/7OW6.cif")
    un_cif = os.path.join(UR, "suite_c_complexes/abag_pmhc/tcr7ow6_g12d/unsteered/arm_interface_r1/tcr7ow6_g12d_seed51_sample2.cif")
    st_cif = os.path.join(UR, "suite_c_complexes/abag_pmhc/tcr7ow6_g12d/interface_d050/arm_interface_r2/tcr7ow6_g12d_seed54_sample1.cif")

    load_checked(gt_cif, "gt")
    load_checked(un_cif, "un")
    load_checked(st_cif, "st")

    r_gt = cmd.align("gt and chain A and polymer and name CA", "st and chain A and polymer and name CA")
    r_un = cmd.align("un and chain A and polymer and name CA", "st and chain A and polymer and name CA")
    print(f"[7OW6] align MHC-I A: gt={r_gt[0]:.2f}, un={r_un[0]:.2f}", flush=True)

    cmd.hide("everything")
    # MHC-I binding groove (chain A resi 1-180) in translucent light slate-blue
    cmd.show("cartoon", "st and chain A and resi 1-180")
    cmd.color("ice_cartoon", "st and chain A and resi 1-180")
    cmd.set("cartoon_transparency", 0.50, "st and chain A and resi 1-180")

    # Crystal G12D peptide (chain C) — rich gold cartoon + sticks
    cmd.show("cartoon", "gt and chain C")
    cmd.show("sticks", "gt and chain C and not name O")
    cmd.color("gold_gt", "gt and chain C")
    cmd.set("stick_radius", 0.16, "gt and chain C")

    # Unsteered G12D peptide (M1 1.88 A) — muted coral/salmon cartoon + sticks
    cmd.show("cartoon", "un and chain C")
    cmd.show("sticks", "un and chain C and not name O")
    cmd.color("coral_un", "un and chain C")
    cmd.set("stick_radius", 0.17, "un and chain C")

    # Steer v2-Final G12D peptide (M1 0.31 A!) — vibrant teal cartoon + sticks
    cmd.show("cartoon", "st and chain C")
    cmd.show("sticks", "st and chain C and not name O")
    cmd.color("teal_steer", "st and chain C")
    cmd.set("stick_radius", 0.18, "st and chain C")

    focus = "(gt and chain C) or (un and chain C) or (st and chain C)"
    cmd.orient(focus)
    cmd.turn("x", -25)
    cmd.turn("y", 10)
    cmd.zoom(focus, buffer=6.5)
    save_panel("p3d_7ow6")


# ---------------------------------------------------------------------------
# FIGURE 4: CASP16 BLIND HEAD-TO-HEAD
# ---------------------------------------------------------------------------

def render_p4a_l4026():
    render_lig_panel(
        "p4a_l4026",
        gt_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage13_casp16/gt/9RJ8.cif"),
        un_cif=os.path.join(UR, "suite_e_casp16/L4026/unsteered/arm_multiligand_r1/l4026_9rj8_seed54_sample1.cif"),
        st_cif=os.path.join(UR, "suite_e_casp16/L4026/auto_d050/arm0_stock/l4026_9rj8_seed50_sample1.cif"),
        lig_resn="A1JGT",
        gt_chain="A",
        rot_y=15,
        rot_x=-10,
        zoom_buf=7.0,
        two_chain_partner=True,
    )


def render_p4b_l4004():
    render_lig_panel(
        "p4b_l4004",
        gt_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage13_casp16/gt/9RI0.cif"),
        un_cif=os.path.join(UR, "suite_e_casp16/L4004/unsteered/arm_multiligand_r1/l4004_9ri0_seed54_sample2.cif"),
        st_cif=os.path.join(UR, "suite_e_casp16/L4004/auto_d050/arm2_high/l4004_9ri0_seed55_sample4.cif"),
        lig_resn="A1JGF",
        gt_chain="A",
        rot_y=-15,
        rot_x=15,
        zoom_buf=7.5,
        two_chain_partner=True,
    )


def render_p4c_h1204():
    """Fig 4c: CASP16 H1204/8VYL hard Ab-Ag — align on antigen dimer A+B, show nanobody (gold GT, coral unsteered, teal steered)."""
    setup_scene()
    gt_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage13_casp16/gt/8VYL.cif")
    un_cif = os.path.join(UR, "suite_e_casp16/H1204_apo/unsteered/arm_interface_r1/h1204_8vyl_apo_seed53_sample4.cif")
    st_cif = os.path.join(UR, "suite_e_casp16/H1204_apo/auto_d050/arm1_mid/h1204_8vyl_apo_seed53_sample4.cif")

    load_checked(gt_cif, "gt")
    load_checked(un_cif, "un")
    load_checked(st_cif, "st")

    # Align antigen dimer (pred A+B onto GT A+B)
    r_gt = cmd.align("gt and (chain A or chain B) and polymer and name CA", "st and (chain A or chain B) and polymer and name CA")
    r_un = cmd.align("un and (chain A or chain B) and polymer and name CA", "st and (chain A or chain B) and polymer and name CA")
    # GT nanobody contacting A+B is E (check E vs F)
    d_e = sum((a - b) ** 2 for a, b in zip(cmd.centerofmass("gt and chain E"), cmd.centerofmass("gt and (chain A or chain B)"))) ** 0.5
    d_f = sum((a - b) ** 2 for a, b in zip(cmd.centerofmass("gt and chain F"), cmd.centerofmass("gt and (chain A or chain B)"))) ** 0.5
    gt_nb = "E" if d_e < d_f else "F"
    print(f"[H1204] align ag: gt={r_gt[0]:.2f}, un={r_un[0]:.2f} | gt_nb={gt_nb}", flush=True)

    cmd.hide("everything")
    # Antigen dimer in light slate-blue
    cmd.show("cartoon", "st and (chain A or chain B) and polymer")
    cmd.color("ice_cartoon", "st and chain A and polymer")
    cmd.color("ice_partner", "st and chain B and polymer")
    cmd.set("cartoon_transparency", 0.25, "st and (chain A or chain B) and polymer")

    # Crystal nanobody — rich gold
    cmd.show("cartoon", f"gt and chain {gt_nb} and polymer")
    cmd.color("gold_gt", f"gt and chain {gt_nb} and polymer")
    cmd.set("cartoon_transparency", 0.20, f"gt and chain {gt_nb} and polymer")

    # Unsteered nanobody (DockQ 0.053) — muted coral/salmon
    cmd.show("cartoon", "un and chain C and polymer")
    cmd.color("coral_un", "un and chain C and polymer")
    cmd.set("cartoon_transparency", 0.08, "un and chain C and polymer")

    # Steer v2-Final nanobody (DockQ 0.286) — vibrant teal
    cmd.show("cartoon", "st and chain C and polymer")
    cmd.color("teal_steer", "st and chain C and polymer")
    cmd.set("cartoon_transparency", 0.0, "st and chain C and polymer")

    focus = f"(st and polymer) or (gt and chain {gt_nb}) or (un and chain C)"
    cmd.orient(focus)
    cmd.turn("y", 25)
    cmd.turn("x", -10)
    cmd.zoom(focus, buffer=4.5)
    save_panel("p4c_h1204")


def render_p4d_t1228():
    """Fig 4d: CASP16 T1228/9DXH conformational ensemble — GT V1 (gold), Unsteered M1 (coral), Steer v2-Final B5 (teal)."""
    setup_scene()
    gt_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage13_casp16/gt/9DXH.cif")
    un_cif = os.path.join(UR, "suite_e_casp16/T1228/unsteered/arm_conformation_r1/t1228_9dxh_full_seed54_sample3.cif")
    st_cif = os.path.join(UR, "suite_e_casp16/T1228/auto_d050/arm0_stock/t1228_9dxh_full_seed50_sample2.cif")

    load_checked(gt_cif, "gt")
    load_checked(un_cif, "un")
    load_checked(st_cif, "st")

    # Align on N-terminal core (resi 1-250) so domain hinge improvement (+12.6 GDT_TS) is crystal clear
    r_gt = cmd.align("gt and chain A and polymer and name CA and resi 1-260", "st and polymer and name CA and resi 1-260")
    r_un = cmd.align("un and polymer and name CA and resi 1-260", "st and polymer and name CA and resi 1-260")
    print(f"[T1228] core align: gt_v1={r_gt[0]:.2f}, un={r_un[0]:.2f}", flush=True)

    cmd.hide("everything")
    # Shared core in translucent slate-blue
    cmd.show("cartoon", "st and polymer")
    cmd.color("ice_cartoon", "st and polymer and resi 1-260")
    cmd.set("cartoon_transparency", 0.55, "st and polymer and resi 1-260")

    # Mobile C-terminal domain (resi 261-545)
    cmd.show("cartoon", "gt and chain A and polymer and resi 261-545")
    cmd.color("gold_gt", "gt and chain A and polymer and resi 261-545")
    cmd.set("cartoon_transparency", 0.25, "gt and chain A and polymer and resi 261-545")

    cmd.show("cartoon", "un and polymer and resi 261-545")
    cmd.color("coral_un", "un and polymer and resi 261-545")
    cmd.set("cartoon_transparency", 0.12, "un and polymer and resi 261-545")

    cmd.color("teal_steer", "st and polymer and resi 261-545")
    cmd.set("cartoon_transparency", 0.0, "st and polymer and resi 261-545")

    focus = "(st and polymer) or (gt and chain A and polymer) or (un and polymer and resi 261-545)"
    cmd.orient(focus)
    cmd.turn("y", 15)
    cmd.turn("x", -15)
    cmd.zoom(focus, buffer=4.5)
    save_panel("p4d_t1228")


PANELS = {
    "p1a_serca": render_p1a_serca,
    "p1b_abl1": render_p1b_abl1,
    "p2a_8c1e": render_p2a_8c1e,
    "p2b_8tk3": render_p2b_8tk3,
    "p2c_1s9d": render_p2c_1s9d,
    "p2d_1vrt": render_p2d_1vrt,
    "p3a_8vl9": render_p3a_8vl9,
    "p3b_36jv": render_p3b_36jv,
    "p3c_8be3": render_p3c_8be3,
    "p3d_7ow6": render_p3d_7ow6,
    "p4a_l4026": render_p4a_l4026,
    "p4b_l4004": render_p4b_l4004,
    "p4c_h1204": render_p4c_h1204,
    "p4d_t1228": render_p4d_t1228,
}


def main():
    wanted = sys.argv[1:] if len(sys.argv) > 1 else list(PANELS.keys())
    for k in wanted:
        if k not in PANELS:
            print(f"Unknown panel: {k}", flush=True)
            continue
        print(f"=== Rendering {k} ===", flush=True)
        PANELS[k]()
    cmd.quit()


if __name__ == "__main__":
    main()
