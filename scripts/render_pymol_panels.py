# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Render publication-style ray-traced PyMOL 3D cartoon + stick panels
matching the clean Nature/Science reference aesthetic (translucent slate-blue
scaffold cartoon, teal key/opened residues, terracotta-orange steered ligands,
steel-blue baseline/crystal ligands, pure white background, soft ambient shading).
"""

import glob
import os
import sys

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # pytype: disable=import-error

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # pytype: disable=import-error

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(REPO, ".."))
SHOW = os.path.join(REPO, "steering", "showcase_structures")
GT_LIG = os.path.join(ROOT, "altpose_bench", "ligand_steering", "ground_truth")
GT_ALT = os.path.join(ROOT, "altpose_bench", "ground_truth")
OUT_RAW = os.path.join(REPO, "figures", "pymol_raw")
OUT_PSE = os.path.join(REPO, "figures", "pymol_sessions")
os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_PSE, exist_ok=True)

# Exact palette matching the uploaded Nature/Science reference (panels c & d)
COLORS = {
    "ice_cartoon": [0.69, 0.78, 0.87],      # soft translucent slate-blue scaffold
    "slate_closed": [0.46, 0.54, 0.64],     # closed/baseline cartoon & unsteered ligand
    "teal_open": [0.15, 0.55, 0.52],        # opened helix / key pocket residues / R2
    "mint_cav": [0.48, 0.84, 0.78],         # translucent mint-teal cryptic pocket cavity
    "terra_steer": [0.85, 0.42, 0.22],      # terracotta-orange steered ligand
    "steel_base": [0.30, 0.48, 0.68],       # steel-blue baseline / site 1
    "purple_cryst": [0.545, 0.243, 0.659],  # royal purple (#8B3EA8) crystal reference
    "char_side": [0.30, 0.35, 0.42],        # charcoal pocket sidechains
    "dash_dark": [0.20, 0.24, 0.30],        # dark charcoal measurement dashes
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


def render_1pzo():
    """Panel A: TEM-1 beta-lactamase + CBT (1PZO) — unambiguous H11–H12 cryptic wedge opening."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage2_localize/tem1_cbt_1pzo/unsteered/tem1_cbt_1pzo_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "1pzo_cryptic_opened_diff150.cif")
    cryst_cif = os.path.join(GT_LIG, "1PZO.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align strictly on conserved core (resi 1-180) so H11 (191-201) & H12 (245-262) opening is exact!
    r_b = cmd.align("base and polymer and name CA and resi 1-180", "steer and polymer and name CA and resi 1-180")
    r_c = cmd.align("cryst and chain A and polymer and name CA and resi 1-180", "steer and polymer and name CA and resi 1-180")
    print(f"[1PZO] core(1-180) align RMSD: base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")
    # Translucent ice-blue conserved scaffold (steered)
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.62, "steer and polymer")

    # Opened H11 (190-202) and H12 (245-262) in rich opaque teal
    cmd.select("h11_open", "steer and polymer and resi 190-202")
    cmd.select("h12_open", "steer and polymer and resi 245-262")
    cmd.color("teal_open", "h11_open or h12_open")
    cmd.set("cartoon_transparency", 0.04, "h11_open or h12_open")

    # Closed apo H11 (190-202) in bold opaque dark-slate — sits directly across/blocking the CBT pocket (0.7 A clash!)
    cmd.select("h11_closed", "base and polymer and resi 190-202")
    cmd.show("cartoon", "h11_closed")
    cmd.color("char_side", "h11_closed")
    cmd.set("cartoon_transparency", 0.0, "h11_closed")

    # Translucent mint-teal cryptic pocket cavity surface (excluding H11 so closed/opened H11 ribbons stay razor-sharp!)
    cmd.create("pock_cav", "steer and polymer and (byres (steer and resn CBT around 5.0)) and not resi 190-202")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Key clashing/gating H11 sidechains (Leu195, Leu196, Pro194) in closed dark-slate vs opened teal
    cmd.select("gate_closed", "base and polymer and resi 194+195+196 and not name C+O+N")
    cmd.show("sticks", "gate_closed")
    cmd.set("stick_radius", 0.16, "gate_closed")
    color_sticks_cpk("gate_closed", "char_side")

    cmd.select("gate_open", "steer and polymer and resi 194+195+196 and not name C+O+N")
    cmd.show("sticks", "gate_open")
    cmd.set("stick_radius", 0.15, "gate_open")
    color_sticks_cpk("gate_open", "teal_open")

    # Steered CBT (terracotta-orange bold sticks)
    cmd.select("lig_steer", "steer and resn CBT")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.25, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 1PZO CBT reference — ONLY the single copy matching lig_steer (within 1.8 A, royal purple!)
    cmd.select("lig_cryst", "cryst and chain A and resn CBT and (byres (cryst and chain A and resn CBT within 1.8 of lig_steer))")
    if cmd.count_atoms("lig_cryst") == 0:
        cmd.select("lig_cryst", "cryst and chain A and resn CBT and (byres (cryst and chain A and resn CBT within 3.0 of lig_steer))")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.17, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    # Unsteered baseline CBT (slate sticks stuck outside on surface)
    cmd.select("lig_base", "base and resn CBT")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.20, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Dashed distance line between closed Pro194 CA and opened Pro194 CA (8.3 A outward opening)
    cmd.distance("h11_shift", "base and polymer and resi 194 and name CA", "steer and polymer and resi 194 and name CA")
    cmd.hide("labels", "h11_shift")
    cmd.color("teal_open", "h11_shift")
    cmd.set("dash_radius", 0.12, "h11_shift")
    cmd.set("dash_gap", 0.30, "h11_shift")

    # Orient looking directly into the wedge between H11 (190-202) and H12 (245-262)
    cmd.orient("h11_closed or h11_open or h12_open or lig_steer")
    cmd.turn("x", 18)
    cmd.turn("y", -10)
    cmd.turn("z", 12)
    cmd.zoom("h11_closed or h11_open or h12_open or lig_steer or lig_base", buffer=4.0)

    cmd.png(os.path.join(OUT_RAW, "panel_1pzo.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_1pzo.pse"))
    print("OK panel_1pzo", flush=True)


def render_3pxq():
    """Panel E: CDK2 + Allosteric ANS (3PXQ) — coupled steering unlocking allosteric Pocket B2."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage2_localize/cdk2_ans_3pxq/unsteered/cdk2_ans_3pxq_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "3pxq_m3_alloB2.cif")
    cryst_cif = os.path.join(GT_LIG, "3PXQ.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    r_b = cmd.align("base and polymer and name CA", "steer and polymer and name CA")
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and polymer and name CA")
    print(f"[3PXQ] align RMSD: base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")
    # Translucent ice-blue scaffold
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.58, "steer and polymer")

    # Highlight C-helix (45-58) and shifted activation/DFG pocket wall (144-162) in teal vs closed slate
    cmd.select("chelix", "steer and polymer and resi 45-58")
    cmd.select("aloop_open", "steer and polymer and resi 144-162")
    cmd.color("teal_open", "chelix or aloop_open")
    cmd.set("cartoon_transparency", 0.08, "chelix or aloop_open")

    cmd.select("aloop_closed", "base and polymer and resi 144-162")
    cmd.show("cartoon", "aloop_closed")
    cmd.color("slate_closed", "aloop_closed")
    cmd.set("cartoon_transparency", 0.30, "aloop_closed")

    # Translucent mint-teal cavity surface around allosteric Pocket B2
    cmd.create("b2_cav", "steer and polymer and (byres (steer and resn 2AN around 4.8))")
    cmd.hide("everything", "b2_cav")
    cmd.show("surface", "b2_cav")
    cmd.color("mint_cav", "b2_cav")
    cmd.set("transparency", 0.68, "b2_cav")
    cmd.set("surface_quality", 1, "b2_cav")

    # Key Pocket B2 sidechains (charcoal sticks, matching 1VRT)
    cmd.select("pock_res", "steer and polymer and (byres (steer and resn 2AN around 4.2)) and not name C+O+N")
    cmd.show("sticks", "pock_res")
    cmd.set("stick_radius", 0.13, "pock_res")
    color_sticks_cpk("pock_res", "char_side")

    # Steered ANS in allosteric Pocket B2 (terracotta-orange bold sticks)
    cmd.select("lig_steer", "steer and resn 2AN")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.26, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 3PXQ allosteric Pocket B2 ANS (resi 302, royal purple)
    cmd.select("lig_cryst", "cryst and chain A and resn 2AN and resi 302")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.18, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    # Unsteered baseline ANS stuck in ATP cleft (slate sticks)
    cmd.select("lig_base", "base and resn 2AN")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.24, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    cmd.orient("lig_steer or lig_base or chelix or aloop_open")
    cmd.turn("y", -24)
    cmd.turn("x", 16)
    cmd.zoom("lig_steer or lig_base or chelix or aloop_open", buffer=3.5)

    cmd.png(os.path.join(OUT_RAW, "panel_3pxq.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_3pxq.pse"))
    print("OK panel_3pxq", flush=True)


def render_4w57():
    """Panel F: T4 Lysozyme L99A + n-butylbenzene (4W57) — coupled steering opening F-helix cavity."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage3_blind/t4l_nbb_4w57/baseline/t4l_nbb_4w57_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "4w57_m3_altA.cif")
    cryst_cif = os.path.join(GT_LIG, "4W57.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align on conserved core (1-104) so F-helix (108-115) opening is exact!
    r_b = cmd.align("base and polymer and name CA and resi 1-104", "steer and polymer and name CA and resi 1-104")
    r_c = cmd.align("cryst and chain A and polymer and name CA and resi 1-104 and (alt ''+A)", "steer and polymer and name CA and resi 1-104")
    print(f"[4W57] core(1-104) align RMSD: base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")
    # Translucent ice-blue scaffold
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.58, "steer and polymer")

    # Opened F-helix (107-116) in rich teal vs closed unsteered F-helix in slate
    cmd.select("fhelix_open", "steer and polymer and resi 107-116")
    cmd.color("teal_open", "fhelix_open")
    cmd.set("cartoon_transparency", 0.05, "fhelix_open")

    cmd.select("fhelix_closed", "base and polymer and resi 107-116")
    cmd.show("cartoon", "fhelix_closed")
    cmd.color("slate_closed", "fhelix_closed")
    cmd.set("cartoon_transparency", 0.22, "fhelix_closed")

    # Translucent mint-teal cavity surface around n-butylbenzene (excluding F-helix so F-helix shift stays razor-sharp!)
    cmd.create("nbb_cav", "steer and polymer and (byres (steer and resn N4B around 4.6)) and not resi 107-116")
    cmd.hide("everything", "nbb_cav")
    cmd.show("surface", "nbb_cav")
    cmd.color("mint_cav", "nbb_cav")
    cmd.set("transparency", 0.76, "nbb_cav")
    cmd.set("surface_quality", 1, "nbb_cav")

    # Key F-helix / Val111 gating sidechains in opened teal vs closed slate
    cmd.select("val_open", "steer and polymer and resi 109+111+112+114 and not name C+O+N")
    cmd.show("sticks", "val_open")
    cmd.set("stick_radius", 0.16, "val_open")
    color_sticks_cpk("val_open", "teal_open")

    cmd.select("val_closed", "base and polymer and resi 109+111+112+114 and not name C+O+N")
    cmd.show("sticks", "val_closed")
    cmd.set("stick_radius", 0.15, "val_closed")
    color_sticks_cpk("val_closed", "char_side")

    # Steered n-butylbenzene (terracotta-orange bold sticks)
    cmd.select("lig_steer", "steer and resn N4B")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.26, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 4W57 n-butylbenzene alt A (royal purple sticks right on steered N4B!)
    cmd.select("lig_cryst", "cryst and chain A and resn N4B and alt 'A'")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.18, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    # Unsteered baseline n-butylbenzene (bold slate sticks + subtle spheres so it pops clearly vs steered alt A!)
    cmd.select("lig_base", "base and resn N4B")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.25, "lig_base")
    cmd.show("spheres", "lig_base")
    cmd.set("sphere_scale", 0.22, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Dashed shift indicator on Ala112 CA (2.55 A F-helix shift)
    cmd.distance("fhelix_shift", "base and polymer and resi 112 and name CA", "steer and polymer and resi 112 and name CA")
    cmd.hide("labels", "fhelix_shift")
    cmd.color("teal_open", "fhelix_shift")
    cmd.set("dash_radius", 0.10, "fhelix_shift")
    cmd.set("dash_gap", 0.28, "fhelix_shift")

    cmd.orient("fhelix_open or fhelix_closed or lig_steer or lig_base")
    cmd.turn("x", 22)
    cmd.turn("y", -38)
    cmd.zoom("fhelix_open or fhelix_closed or lig_steer or lig_base", buffer=5.2)
    cmd.clip("slab", 48)

    cmd.png(os.path.join(OUT_RAW, "panel_4w57.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_4w57.pse"))
    print("OK panel_4w57", flush=True)


def render_2bxe():
    """Panel B: HSA + Diflunisal (2BXE) — Mode 1-Auto walking all 3 crystal pockets."""
    setup_scene()
    r1 = os.path.join(SHOW, "2bxe_r1_sudlow2.cif")
    r2 = os.path.join(SHOW, "2bxe_r2_sudlow1.cif")
    r3 = os.path.join(SHOW, "2bxe_r3_fa6.cif")

    load_checked(r1, "r1")
    load_checked(r2, "r2")
    load_checked(r3, "r3")

    cmd.align("r2 and polymer and name CA", "r1 and polymer and name CA")
    cmd.align("r3 and polymer and name CA", "r1 and polymer and name CA")

    cmd.hide("everything")
    cmd.show("cartoon", "r1 and polymer")
    cmd.color("ice_cartoon", "r1 and polymer")
    cmd.set("cartoon_transparency", 0.50, "r1 and polymer")

    # Highlight pocket sidechains around all 3 sites softly
    for obj, col in [("r1", "steel_base"), ("r2", "teal_open"), ("r3", "terra_steer")]:
        sel_lig = f"{obj} and resn 1FL"
        sel_pock = f"r1 and polymer and (byres ({sel_lig} around 4.0)) and not name C+O+N"
        cmd.show("sticks", sel_pock)
        cmd.set("stick_radius", 0.11, sel_pock)
        color_sticks_cpk(sel_pock, col)
        cmd.show("sticks", sel_lig)
        cmd.set("stick_radius", 0.34, sel_lig)
        color_sticks_cpk(sel_lig, col)
        # Also show subtle spheres on ligand heavy atoms so all 3 pockets POP at full-protein scale!
        cmd.show("spheres", sel_lig)
        cmd.set("sphere_scale", 0.42, sel_lig)

    cmd.orient("r1 and polymer")
    cmd.turn("z", -15)
    cmd.turn("y", 10)
    cmd.zoom("r1 and polymer", buffer=2.0)

    cmd.png(os.path.join(OUT_RAW, "panel_2bxe.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_2bxe.pse"))
    print("OK panel_2bxe", flush=True)


def render_2oty():
    """Panel C: T4 Lysozyme L99A + 1,2-DCB (2OTY) — Blind Mode 2 @ step 145 dipole flip."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage3_blind/t4l_dcb_2oty/baseline/t4l_dcb_2oty_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "2oty_blind_altC.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    cmd.align("base and polymer and name CA", "steer and polymer and name CA")

    cmd.hide("everything")
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.56, "steer and polymer")

    # Cavity-lining residues (teal sticks, matching reference panels c & d!)
    cmd.select("cav", "steer and polymer and (byres (steer and resn YAN around 4.8)) and not name C+O+N")
    cmd.show("sticks", "cav")
    cmd.set("stick_radius", 0.15, "cav")
    color_sticks_cpk("cav", "teal_open")

    # Baseline altLoc A (steel-blue carbons, green Cl)
    cmd.select("lig_a", "base and resn YAN")
    cmd.show("sticks", "lig_a")
    cmd.set("stick_radius", 0.21, "lig_a")
    color_sticks_cpk("lig_a", "steel_base")

    # Blind Mode 2 @ step 145 flipped altLoc C (terracotta-orange carbons, bright green Cl!)
    cmd.select("lig_c", "steer and resn YAN")
    cmd.show("sticks", "lig_c")
    cmd.set("stick_radius", 0.25, "lig_c")
    color_sticks_cpk("lig_c", "terra_steer")
    # Highlight chlorine atoms with crisp small spheres so the 180-deg Cl dipole flip pops!
    cmd.show("spheres", "(lig_a or lig_c) and elem Cl")
    cmd.set("sphere_scale", 0.34, "(lig_a or lig_c) and elem Cl")

    cmd.orient("lig_c or cav")
    cmd.turn("x", 18)
    cmd.turn("y", -22)
    cmd.zoom("lig_c or lig_a", buffer=5.2)

    cmd.png(os.path.join(OUT_RAW, "panel_2oty.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_2oty.pse"))
    print("OK panel_2oty", flush=True)


def render_1vrt():
    """Panel D: HIV-1 RT + Nevirapine (1VRT) — Mode 3 coupled cryptic NNRTI pocket (0.54 A)."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage3_blind/hiv1_rt_nvp/baseline/hiv1_rt_nvp_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "1vrt_m3_nnrti.cif")
    cryst_cif = os.path.join(GT_LIG, "1VRT.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align on p66 palm/NNRTI region around NVP
    cmd.align("base and chain A and name CA and resi 90-240", "steer and chain A and name CA and resi 90-240")
    cmd.align("cryst and chain A and name CA and resi 90-240", "steer and chain A and name CA and resi 90-240")

    cmd.hide("everything")
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.56, "steer and polymer")

    # Key NNRTI pocket lining residues (Tyr181, Tyr188, Trp229, Lys101, Val106, etc.)
    cmd.select("nnrti_res", "steer and polymer and (byres (steer and resn NVP around 4.3)) and not name C+O+N")
    cmd.show("sticks", "nnrti_res")
    cmd.set("stick_radius", 0.15, "nnrti_res")
    color_sticks_cpk("nnrti_res", "teal_open")

    # Steered Mode 3 NVP (terracotta-orange)
    cmd.select("lig_s", "steer and resn NVP")
    cmd.show("sticks", "lig_s")
    cmd.set("stick_radius", 0.24, "lig_s")
    color_sticks_cpk("lig_s", "terra_steer")

    # Crystal 1VRT NVP (steel-blue overlay — 0.54 A match!)
    cmd.select("lig_c", "cryst and resn NVP")
    cmd.show("sticks", "lig_c")
    cmd.set("stick_radius", 0.16, "lig_c")
    color_sticks_cpk("lig_c", "steel_base")

    # Baseline unsteered NVP (slate-gray)
    cmd.select("lig_b", "base and resn NVP")
    cmd.show("sticks", "lig_b")
    cmd.set("stick_radius", 0.18, "lig_b")
    color_sticks_cpk("lig_b", "slate_closed")

    cmd.orient("lig_s or nnrti_res")
    cmd.turn("y", 28)
    cmd.turn("x", -12)
    cmd.zoom("lig_s or lig_b or nnrti_res", buffer=3.5)

    cmd.png(os.path.join(OUT_RAW, "panel_1vrt.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_1vrt.pse"))
    print("OK panel_1vrt", flush=True)


def render_serca():
    """Bonus Panel: SERCA Ca2+-ATPase — E1 (open) vs Sparse-Steered E2 (closed, 3.32 A)."""
    setup_scene()
    e1_cif = os.path.join(GT_ALT, "1SU4.cif")
    e2_pred = os.path.join(SHOW, "serca_e2_c358_sparse.cif")
    e2_cryst = os.path.join(GT_ALT, "3B9B.cif")

    load_checked(e1_cif, "e1")
    load_checked(e2_pred, "e2_steer")
    load_checked(e2_cryst, "e2_cryst")

    # Align strictly on transmembrane (TM) helices (res 750-990) so the massive cytosolic A/N-domain swing pops!
    cmd.align("e1 and chain A and name CA and resi 750-980", "e2_steer and polymer and name CA and resi 750-980")
    cmd.align("e2_cryst and chain A and name CA and resi 750-980", "e2_steer and polymer and name CA and resi 750-980")

    cmd.hide("everything")
    # Transmembrane base (shared soft slate-gray) + E1 open cytosolic domains (translucent steel-blue)
    cmd.show("cartoon", "e1 and chain A and polymer")
    cmd.color("ice_cartoon", "e1 and chain A and polymer")
    cmd.set("cartoon_transparency", 0.58, "e1 and chain A and polymer")

    # Sparse-steered E2 prediction (rich teal transmembrane/P-domain + terracotta-orange swung A/N domains!)
    cmd.show("cartoon", "e2_steer and polymer")
    cmd.color("teal_open", "e2_steer and polymer")
    cmd.color("terra_steer", "e2_steer and polymer and (resi 1-240 or resi 360-600)")
    cmd.set("cartoon_transparency", 0.05, "e2_steer and polymer")

    # Crystal E2 subtle thin ribbon accent on A/N domains to show 3.32 A match
    cmd.show("ribbon", "e2_cryst and chain A and polymer and (resi 1-240 or resi 360-600)")
    cmd.color("steel_base", "e2_cryst and chain A and polymer")
    cmd.set("ribbon_width", 2.2)

    cmd.orient("e2_steer and polymer")
    cmd.turn("y", 20)
    cmd.zoom("e1 or e2_steer", buffer=2.5)

    cmd.png(os.path.join(OUT_RAW, "panel_serca.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_serca.pse"))
    print("OK panel_serca", flush=True)


if __name__ == "__main__":
    funcs = {
        "1pzo": render_1pzo,
        "2bxe": render_2bxe,
        "2oty": render_2oty,
        "1vrt": render_1vrt,
        "3pxq": render_3pxq,
        "4w57": render_4w57,
        "serca": render_serca,
    }
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["1pzo", "2bxe", "2oty", "1vrt", "3pxq", "4w57", "serca"]
    for t in targets:
        funcs[t]()
    cmd.quit()
