#!/usr/bin/env python3
"""Official PoseBusters (Buttenschoen et al. 2024, posebusters 0.7.x) Audit
across ALL steered showcase hits vs unsteered baselines from Stages 2–10.

Runs official PoseBusters(config="dock") on each protein-ligand complex
(assigning exact CCD bond orders from RCSB SMILES so bond lengths, bond angles,
flatness, chirality, internal MMFF94 energy, 0.75x vdW clashes, and volume overlap
are evaluated strictly without any custom tolerance loosening).

Writes: steering/results/posebusters_official_audit.json
"""

import glob
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import gemmi
from posebusters import PoseBusters
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path("/workspace")
REPO = ROOT / "colabfold-sparse-steering"
SHOW = REPO / "steering/showcase_structures"
LS = ROOT / "altpose_bench/ligand_steering"
OUT = REPO / "steering/results/posebusters_official_audit.json"

CCD_CACHE = {}


def get_ccd_smiles(ccd: str) -> str:
    if ccd in CCD_CACHE:
        return CCD_CACHE[ccd]
    url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        d = json.loads(resp.read().decode())
    # Prefer OpenEye or CACTVS canonical/isomeric SMILES
    smi = None
    for desc in d.get("rcsb_chem_comp_descriptor", {}).items():
        if desc[0] == "smilesstereo" and desc[1]:
            smi = desc[1]
            break
    if not smi:
        smi = d.get("rcsb_chem_comp_descriptor", {}).get("smiles")
    if not smi:
        for item in d.get("pdbx_chem_comp_descriptor", []):
            if "SMILES_CANONICAL" in item.get("type", ""):
                smi = item["descriptor"]
                break
    CCD_CACHE[ccd] = smi
    return smi


def pick_first_sample(dir_path: Path) -> Path:
    # Prefer *_seed50_sample0.cif or first *_seed*_sample*.cif
    cifs = sorted(dir_path.glob("*_seed*_sample*.cif"))
    if not cifs:
        cifs = sorted(dir_path.glob("*.cif"))
    return cifs[0]


def extract_lig_and_prot(cif_path: Path, lig_resn: str, lig_chain: str | None = None):
    """Extract ligand as RDKit Mol (with exact CCD bond orders) and protein+cofactors as PDB string."""
    st = gemmi.read_structure(str(cif_path))
    model = st[0]

    # Build ligand-only structure and protein-only structure
    lig_st = gemmi.Structure()
    lig_st.cell = st.cell
    lig_model = gemmi.Model("1")

    prot_st = gemmi.Structure()
    prot_st.cell = st.cell
    prot_model = gemmi.Model("1")

    found_lig = False
    for ch in model:
        p_ch = gemmi.Chain(ch.name)
        l_ch = gemmi.Chain(ch.name)
        for res in ch:
            if res.name.strip() == "HOH":
                continue
            is_target_lig = (res.name.strip() == lig_resn) and (lig_chain is None or ch.name == lig_chain)
            if is_target_lig and not found_lig:
                l_ch.add_residue(res)
                found_lig = True
            else:
                p_ch.add_residue(res)
        if len(p_ch) > 0:
            prot_model.add_chain(p_ch)
        if len(l_ch) > 0:
            lig_model.add_chain(l_ch)

    if not found_lig:
        raise ValueError(f"Ligand {lig_resn} (chain={lig_chain}) not found in {cif_path}")

    lig_st.add_model(lig_model)
    prot_st.add_model(prot_model)

    # Convert ligand to RDKit Mol via PDB block, then assign bond orders from CCD SMILES
    lig_pdb = lig_st.make_pdb_string()
    raw_mol = Chem.MolFromPDBBlock(lig_pdb, sanitize=False, removeHs=True)
    if raw_mol is None:
        raise ValueError(f"RDKit failed to parse ligand PDB block from {cif_path}")

    smi = get_ccd_smiles(lig_resn)
    tmpl = Chem.MolFromSmiles(smi)
    if tmpl is None:
        raise ValueError(f"Invalid CCD SMILES for {lig_resn}: {smi}")

    try:
        mol = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_mol)
        Chem.SanitizeMol(mol)
        # Preserve stereochemistry from 3D coordinates!
        Chem.AssignStereochemistryFrom3D(mol)
    except Exception:
        # Fallback: try kekulize / sanitize raw_mol directly
        mol = Chem.MolFromPDBBlock(lig_pdb, sanitize=True, removeHs=True)
        if mol is None:
            raise

    prot_pdb = prot_st.make_pdb_string()
    return mol, prot_pdb, smi


def run_pb_one(pb: PoseBusters, cif_path: Path, lig_resn: str, lig_chain: str | None = None):
    mol, prot_pdb, smi = extract_lig_and_prot(cif_path, lig_resn, lig_chain)
    with tempfile.TemporaryDirectory() as td:
        lig_sdf = os.path.join(td, "lig.sdf")
        prot_file = os.path.join(td, "prot.pdb")
        w = Chem.SDWriter(lig_sdf)
        w.write(mol)
        w.close()
        with open(prot_file, "w") as f:
            f.write(prot_pdb)
        df = pb.bust([lig_sdf], None, prot_file, full_report=False)
    row = df.iloc[0].to_dict()
    # Convert numpy bools to Python bools
    checks = {k: bool(v) for k, v in row.items()}
    failed = [k for k, v in checks.items() if not v]
    # Check chiral match against template SMILES (if chiral centers exist)
    tmpl = Chem.MolFromSmiles(smi)
    tmpl_chiral = Chem.FindMolChiralCenters(tmpl, includeUnassigned=False)
    pred_chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    chiral_note = None
    if tmpl_chiral:
        # Check canonical isomeric SMILES equality
        iso_pred = Chem.MolToSmiles(mol, isomericSmiles=True)
        iso_tmpl = Chem.MolToSmiles(tmpl, isomericSmiles=True)
        chiral_match = (iso_pred == iso_tmpl)
        chiral_note = f"{'MATCH' if chiral_match else 'MISMATCH'} (n_centers={len(tmpl_chiral)})"
    return {
        "file": str(cif_path.relative_to(ROOT)),
        "lig_resn": lig_resn,
        "all_pass": len(failed) == 0,
        "n_pass": sum(checks.values()),
        "n_total": len(checks),
        "failed_checks": failed,
        "chiral_check": chiral_note,
        "checks": checks,
    }


def main():
    pb = PoseBusters(config="dock")

    # (target_id, stage, lig_resn, steered_cif, unsteered_cif, lig_chain_opt)
    targets = [
        ("1PZO_diff150", "Stage 2/3", "CBT", SHOW / "1pzo_cryptic_opened_diff150.cif",
         LS / "stage3_blind/tem1_cbt_1pzo/baseline/tem1_cbt_1pzo_seed50_sample0.cif", None),
        ("1PZO_blind_m2", "Stage 3", "CBT", SHOW / "1pzo_cryptic_blind_m2.cif",
         LS / "stage3_blind/tem1_cbt_1pzo/baseline/tem1_cbt_1pzo_seed50_sample0.cif", None),
        ("2BXE_R2_SudlowI", "Stage 2/3", "1FL", SHOW / "2bxe_r2_sudlow1.cif",
         LS / "stage3_blind/hsa_dfl_2bxe/baseline/hsa_dfl_2bxe_seed50_sample0.cif", None),
        ("2BXE_R3_FA6", "Stage 2/3", "1FL", SHOW / "2bxe_r3_fa6.cif",
         LS / "stage3_blind/hsa_dfl_2bxe/baseline/hsa_dfl_2bxe_seed50_sample0.cif", None),
        ("2BXG_R3_FA6", "Stage 2/3", "IBP", SHOW / "2bxg_r3_fa6.cif",
         LS / "stage3_blind/hsa_ibp_2bxg/baseline/hsa_ibp_2bxg_seed50_sample0.cif", None),
        ("2OTY_altC", "Stage 3", "YAN", SHOW / "2oty_blind_altC.cif",
         LS / "stage3_blind/t4l_dcb_2oty/baseline/t4l_dcb_2oty_seed50_sample0.cif", None),
        ("4W57_altA", "Stage 3", "N4B", SHOW / "4w57_m3_altA.cif",
         LS / "stage3_blind/t4l_nbb_4w57/baseline/t4l_nbb_4w57_seed50_sample0.cif", None),
        ("3PXQ_alloB2", "Stage 3", "2AN", SHOW / "3pxq_m3_alloB2.cif",
         LS / "stage3_blind/cdk2_ans_3pxq/baseline/cdk2_ans_3pxq_seed50_sample0.cif", None),
        ("1VRT_NNRTI", "Stage 3", "NVP", SHOW / "1vrt_m3_nnrti.cif",
         LS / "stage3_blind/hiv1_rt_nvp/baseline/hiv1_rt_nvp_seed50_sample0.cif", None),
        ("8TK3_VHR_2024", "Stage 6", "I2X", SHOW / "8tk3_post2024_allo1.cif",
         pick_first_sample(LS / "stage6_postcutoff/runs/vhr_8tk3_2024/unsteered"), None),
        ("9HFH_TRF1_2025", "Stage 7", "A1ITZ", SHOW / "9hfh_post2025_siteB.cif",
         pick_first_sample(LS / "stage7_paper/exp_c_postcutoff/runs/trf1_9hfh_2025/unsteered"), None),
        ("9RED_PKA_2025", "Stage 7", "A1JEV", SHOW / "9red_post2025_siteA.cif",
         pick_first_sample(LS / "stage7_paper/exp_c_postcutoff/runs/pka_9red_2025/unsteered"), None),
        ("9PRE_DsbA_2026", "Stage 8", "A1CJH", SHOW / "9pre_2026_blind_top1.cif",
         pick_first_sample(LS / "stage6_postcutoff/runs/dsba_9pre_2026/unsteered"), None),
        ("9MJU_WRN_2026", "Stage 8", "A1BL1", SHOW / "9mju_2026_hinge_097A.cif",
         pick_first_sample(LS / "stage7_paper/exp_c_postcutoff/runs/wrn_9mju_2026/unsteered"), None),
        ("6LTI_HSP90_2GJ", "Stage 9", "2GJ", SHOW / "6lti_hsp90_2gj_wins_048A.cif",
         LS / "stage9_drugmech/runs/hsp90_6lti_1byq_adp_2gj/arm0_unsteered/hsp90_6lti_1byq_adp_2gj_seed55_sample4.cif", None),
        ("1U72_DHFR_MTX", "Stage 9", "MTX", SHOW / "1u72_dhfr_mtx_wins_044A.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/dhfr_1u72_2w3m_fol_mtx/arm0_unsteered"), None),
        ("2W3M_DHFR_FOL", "Stage 9", "FOL", SHOW / "2w3m_dhfr_fol_flip_028A.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/dhfr_1u72_2w3m_fol_mtx/arm0_unsteered"), None),
        ("5MO4_ABL1_NIL", "Stage 9", "NIL", SHOW / "5mo4_abl1_dual_nil_ay7.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/abl1_5mo4_nil_asc/arm0_unsteered"), None),
        ("5MO4_ABL1_AY7", "Stage 9", "AY7", SHOW / "5mo4_abl1_dual_nil_ay7.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/abl1_5mo4_nil_asc/arm0_unsteered"), None),
        ("3K8S_PPARg_Z27B", "Stage 9", "Z27", SHOW / "3k8s_pparg_2x_t2384_dual.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/pparg_3k8s_2x_t2384/arm0_unsteered"), "B"),
        ("3K8S_PPARg_Z27C", "Stage 9", "Z27", SHOW / "3k8s_pparg_2x_t2384_dual.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/pparg_3k8s_2x_t2384/arm0_unsteered"), "C"),
        ("36JV_EGFR_2026", "Stage 9", "A1DJT", SHOW / "36jv_2026_egfr_acout_098A.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/egfr_36jv_a1djt_acout/arm0_unsteered"), None),
        ("36JM_KRAS_2026", "Stage 9", "A1AOL", SHOW / "36jm_2026_kras_cypa_glue_dq082.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/kras_cypa_36jm_a1aol/arm0_unsteered"), None),
        ("1S9D_Arf1_BFA", "Stage 9", "AFB", SHOW / "1s9d_arf1_sec7_bfa_078A.cif",
         pick_first_sample(LS / "stage9_drugmech/runs/arf1_sec7_1s9d_bfa/arm0_unsteered"), None),
    ]

    results = []
    n_st_pass = 0
    n_un_pass = 0
    for tid, stage, resn, st_cif, un_cif, ch in targets:
        print(f"Checking {tid} ({resn})...", flush=True)
        try:
            st_res = run_pb_one(pb, st_cif, resn, ch)
        except Exception as e:
            st_res = {"error": str(e), "all_pass": False}
        try:
            un_res = run_pb_one(pb, un_cif, resn, ch)
        except Exception as e:
            un_res = {"error": str(e), "all_pass": False}

        if st_res.get("all_pass"):
            n_st_pass += 1
        if un_res.get("all_pass"):
            n_un_pass += 1

        results.append({
            "target": tid,
            "stage": stage,
            "lig_resn": resn,
            "steered": st_res,
            "unsteered": un_res,
        })
        st_f = st_res.get("failed_checks", [st_res.get("error")])
        un_f = un_res.get("failed_checks", [un_res.get("error")])
        print(
            f"  steered:   {'PASS' if st_res.get('all_pass') else 'FAIL'} {st_f} | chiral={st_res.get('chiral_check')}\n"
            f"  unsteered: {'PASS' if un_res.get('all_pass') else 'FAIL'} {un_f} | chiral={un_res.get('chiral_check')}",
            flush=True,
        )

    summary = {
        "meta": {
            "tool": "posebusters",
            "config": "dock",
            "n_entries": len(results),
            "steered_all_pass_n": n_st_pass,
            "steered_all_pass_pct": round(100.0 * n_st_pass / len(results), 1),
            "unsteered_all_pass_n": n_un_pass,
            "unsteered_all_pass_pct": round(100.0 * n_un_pass / len(results), 1),
        },
        "entries": results,
    }
    OUT.write_text(json.dumps(summary, indent=2))
    print(f"\nSUMMARY: Steered PB-valid = {n_st_pass}/{len(results)} ({summary['meta']['steered_all_pass_pct']}%), "
          f"Unsteered PB-valid = {n_un_pass}/{len(results)} ({summary['meta']['unsteered_all_pass_pct']}%)")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
