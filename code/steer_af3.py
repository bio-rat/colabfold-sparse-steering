#!/usr/bin/env python3
"""Unified AF3-Class Attention Steering CLI (`autosteer` + legacy flag mode).

Subcommands (recommended for AI-agent closed-loop & blind automatic steering):
  - `steer_af3.py auto --job job.json --out out_dir [--spec base.yaml]`
      Blind automatic basin peeling (`auto_peel`), or guided peeling when `--spec` is supplied.
  - `steer_af3.py init --job job.json --out out_dir [--seeds 42,43,44]`
      Run unsteered T0 baseline, initialize persisted `session_state.json`, emit `steer_diagnostics.json`.
  - `steer_af3.py step --out out_dir --spec spec.yaml [--use-cumulative-excl]`
      Compile biological priors / exclusions / hypothesis branches and run one steering round.
  - `steer_af3.py refine --out out_dir --basins H2_loopB [--seeds 61,62,63]`
      Multi-seed gentle (+3.0) unbiased self-refinement on selected clash-free basins.
  - `steer_af3.py rank --out out_dir`
      Run universal clash-free trunk-consensus + EVT parsimony + Rg-scaled B5 ranker.

Legacy flag mode (`steer_af3.py --job ... --out ... --steer auto --dial 0.5`) remains
fully backwards-compatible.
"""
import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SUPPORTED_MODELS = (
    "openbind0",
    "af3",
    "openfold3",
    "boltz2",
    "protenix2",
    "esmfold2",
    "rosettafold3",
    "chai1",
    "intellifold2",
)

DEFAULT_RECYCLES = {
    "openbind0": 10,
    "af3": 10,
    "openfold3": 10,
    "boltz2": 10,
    "protenix2": 10,
    "esmfold2": 10,
    "rosettafold3": 10,
    "intellifold2": 10,
    "chai1": 3,
}

COFACTOR_CCDS = {
    "MG", "ZN", "CA", "MN", "FE", "NA", "K", "CL",
    "HEM", "HEC", "ATP", "ADP", "GTP", "GDP", "GNP",
    "NAD", "NAP", "NDP", "FAD", "FMN",
}


# ---------------------------------------------------------------------------
# 1. Portable Binary & Bundle Resolution
# ---------------------------------------------------------------------------
def resolve_model_name(model_arg: str, bundle_arg: str) -> str:
    if model_arg != "auto":
        return model_arg
    if bundle_arg:
        low = bundle_arg.lower()
        for m in SUPPORTED_MODELS:
            if m in low:
                return m
    return "openbind0"


def resolve_binary(binary_arg: str) -> str:
    if binary_arg:
        return str(Path(binary_arg).expanduser())
    env_bin = os.environ.get("CF_AF3_BIN", "").strip()
    if env_bin:
        return str(Path(env_bin).expanduser())
    for cand in ("cf-af3-sp", "af3"):
        found = shutil.which(cand)
        if found:
            return found
    return "cf-af3-sp"


def resolve_bundle(bundle_arg: str, model: str) -> str:
    if bundle_arg:
        return str(Path(bundle_arg).expanduser())
    env_bundle = os.environ.get("CF_AF3_BUNDLE", "").strip()
    if env_bundle:
        return str(Path(env_bundle).expanduser())
    return str(Path("~/.cache/localfold").expanduser() / f"af3am-{model}")


# ---------------------------------------------------------------------------
# 2. Pre-flight Ontology & Job Inspection
# ---------------------------------------------------------------------------
def parse_job_ontology(
    job_path: Path,
    explicit_lig_chains: Optional[List[str]] = None,
    flip_flag: bool = False,
) -> Dict[str, Any]:
    data = json.loads(job_path.read_text())
    name = data.get("name", job_path.stem)
    polymers: List[Dict[str, Any]] = []
    ligands: List[Dict[str, Any]] = []
    has_nucleic = False
    chain_order: List[str] = []

    for entry in data.get("sequences", []):
        if "protein" in entry:
            p = entry["protein"]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            seq = p.get("sequence", "")
            for cid in ids:
                polymers.append({"id": str(cid), "kind": "protein", "length": len(seq), "seq": seq})
                chain_order.append(str(cid))
        elif "rna" in entry or "dna" in entry:
            has_nucleic = True
            kind = "rna" if "rna" in entry else "dna"
            p = entry[kind]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            seq = p.get("sequence", "")
            for cid in ids:
                polymers.append({"id": str(cid), "kind": kind, "length": len(seq), "seq": seq})
                chain_order.append(str(cid))
        elif "ligand" in entry:
            l = entry["ligand"]
            ids = l["id"] if isinstance(l["id"], list) else [l["id"]]
            ccds = [str(c).upper() for c in (l.get("ccdCodes") or [])]
            smiles = l.get("smiles") or ""
            is_cof = (len(ccds) == 1 and ccds[0] in COFACTOR_CCDS)
            for cid in ids:
                ligands.append({"id": str(cid), "ccd": tuple(ccds), "smiles": smiles, "is_cofactor": is_cof})
                chain_order.append(str(cid))

    # Auto-cofactor protection
    non_cof_ligs = [l for l in ligands if not l["is_cofactor"]]
    if explicit_lig_chains:
        steered_ligs = [l for l in ligands if l["id"] in explicit_lig_chains]
        cofactors = [l for l in ligands if l["id"] not in explicit_lig_chains]
    elif flip_flag and ligands:
        steered_ligs = non_cof_ligs if non_cof_ligs else ligands
        cofactors = [l for l in ligands if l not in steered_ligs]
    else:
        if non_cof_ligs:
            steered_ligs = non_cof_ligs
            cofactors = [l for l in ligands if l["is_cofactor"]]
        elif len(polymers) >= 2:
            # Binder + receptor + cofactor: protect cofactor by default
            steered_ligs = []
            cofactors = list(ligands)
        else:
            # Single polymer + only cofactor(s) (e.g., kinase + ATP alone)
            steered_ligs = list(ligands)
            cofactors = []

    identical_ligs = False
    if len(steered_ligs) >= 2:
        sig0 = (steered_ligs[0]["ccd"], steered_ligs[0]["smiles"])
        identical_ligs = all((l["ccd"], l["smiles"]) == sig0 for l in steered_ligs[1:])

    # Mobile binder selection for interface mode (shortest polymer or Ab H+L pair)
    mobile_binders: List[str] = []
    if len(polymers) >= 2:
        prots = [p for p in polymers if p["kind"] == "protein"]
        if len(prots) >= 3:
            sorted_p = sorted(prots, key=lambda x: x["length"])
            if (
                90 <= sorted_p[0]["length"] <= 260
                and 90 <= sorted_p[1]["length"] <= 260
                and abs(sorted_p[0]["length"] - sorted_p[1]["length"]) <= 60
            ):
                mobile_binders = [sorted_p[0]["id"], sorted_p[1]["id"]]
            else:
                mobile_binders = [sorted_p[0]["id"]]
        elif prots:
            mobile_binders = [min(prots, key=lambda x: x["length"])["id"]]
        else:
            mobile_binders = [min(polymers, key=lambda x: x["length"])["id"]]

    total_tokens = sum(p["length"] for p in polymers) + len(ligands) * 20

    return {
        "name": name,
        "chain_order": chain_order,
        "polymers": polymers,
        "ligands": ligands,
        "steered_ligs": steered_ligs,
        "cofactors": cofactors,
        "identical_ligs": identical_ligs,
        "mobile_binders": mobile_binders,
        "has_nucleic": has_nucleic,
        "total_tokens": total_tokens,
    }


def route_topology(onto: Dict[str, Any]) -> Tuple[str, bool]:
    """Return (mode, auto_oligomer) for --steer=auto."""
    n_lig = len(onto["steered_ligs"])
    n_poly = len(onto["polymers"])
    if n_lig >= 2:
        return "multiligand", (n_poly >= 2)
    if n_lig == 1 and n_poly >= 1:
        return "coupled", (n_poly >= 2)
    if n_poly >= 2:
        return "interface", False
    return "conformation", False


def make_shallow_msa_job(job_path: Path, out_dir: Path, max_seqs: int = 16) -> Path:
    data = json.loads(job_path.read_text())

    def trim_a3m(txt: str) -> str:
        if not txt:
            return txt
        lines = txt.splitlines()
        out, n_seq = [], 0
        for ln in lines:
            if ln.startswith(">"):
                n_seq += 1
                if n_seq > max_seqs:
                    break
            out.append(ln)
        return "\n".join(out) + ("\n" if out else "")

    for entry in data.get("sequences", []):
        if "protein" in entry:
            p = entry["protein"]
            if p.get("unpairedMsa"):
                p["unpairedMsa"] = trim_a3m(p["unpairedMsa"])
            if p.get("pairedMsa"):
                p["pairedMsa"] = trim_a3m(p["pairedMsa"])
    dst = out_dir / f"{job_path.stem}_shallow{max_seqs}.json"
    dst.write_text(json.dumps(data))
    return dst


# ---------------------------------------------------------------------------
# 3. Exact Steer v2-Final Parameter Mapping
# ---------------------------------------------------------------------------
def build_steer_env(
    mode: str,
    dial: float,
    onto: Dict[str, Any],
    model: str,
    recycles: int,
    focus_res: str = "",
    exclude_res: str = "",
    flip: bool = False,
    loop: str = "",
    oligomer: bool = False,
    nucleic: bool = False,
    round_idx: int = 1,
    r2_mask_res: str = "",
) -> Dict[str, str]:
    d = max(0.0, min(1.0, float(dial)))
    if d <= 1e-6:
        return {}

    env: Dict[str, str] = {}

    # Hard anti-compound veto (disable approximate shortcuts while steering)
    env["AF3_TOK_SP"] = "0"
    env["AF3_ATOM_TOMA"] = "0"
    env["AF3_I8_TRIM"] = "0"
    env["AF3_TRUNK_COARSE_I8"] = "0"

    # Steer v2-Final clean backbone
    env["AF3_STEER_UNTIL_SIGMA"] = "2.8"
    env["AF3_STEER_MID_SIGMA"] = "8.2"
    env["AF3_STEER_TRUNK_BLKS"] = "4:42"
    env["AF3_STEER_TRUNK_MAXPASS"] = "5"
    env["AF3_STEER_SKIP_DIFF_B78"] = "1"
    env["AF3_STEER_CHIRAL_FIX"] = "0" if model == "rosettafold3" else "1"
    env["AF3_STEER_ATOM_TP"] = "1"
    env["AF3_STEER_COORD_VDW"] = "1"
    env["AF3_STEER_CONF_NEUTRAL"] = "1"
    env["AF3_STEER_CONF_ALPHA"] = f"{0.25 - 0.15 * d:.3f}"
    env["AF3_STEER_HEAD_CAP"] = "4.5"
    env["AF3_STEER_TOP_CAP"] = "1"
    env["AF3_STEER_NONPOLY_CLASH"] = "1"

    # Auto-cofactor protection
    if onto["steered_ligs"]:
        env["AF3_STEER_LIG_ASYM"] = ",".join(l["id"] for l in onto["steered_ligs"])
    elif mode == "interface":
        env["AF3_STEER_LIG_ASYM"] = "NONE"

    # Mode-specific mappings
    if mode == "pocket":
        env["AF3_STEER_WHERE"] = "2" if d <= 0.35 else "3"
        env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.6 * d:.3f}"
        env["AF3_STEER_DIFF_TEMP"] = f"{1.0 + 2.4 * d:.3f}"
        env["AF3_STEER_PL_TOP_SUPPRESS"] = f"{0.15 * d:.3f}"
        if d >= 0.5:
            env["AF3_STEER_PL_DROP"] = f"{0.20 * d:.3f}"
        if round_idx >= 2 and r2_mask_res:
            env["AF3_STEER_MASK_RES"] = r2_mask_res
            env["AF3_STEER_REPEL"] = f"{10.0 + 14.0 * d:.2f}"

    elif mode == "conformation":
        env["AF3_STEER_WHERE"] = "3"
        if not focus_res and not loop:
            env["AF3_STEER_AUTO_HINGE"] = "1"
        env["AF3_STEER_PP_XOR"] = "1"
        env["AF3_STEER_PP_MINSEP"] = "32"
        env["AF3_STEER_OPM_GAMMA"] = f"{1.0 - 0.85 * d:.3f}"
        env["AF3_STEER_TRIMUL_GAMMA"] = f"{1.0 - 0.75 * d:.3f}"
        env["AF3_STEER_PP_TEMP"] = f"{1.0 + 2.5 * d:.3f}"
        if d >= 0.7 and onto["total_tokens"] >= 769:
            env["AF3_FL_SP_MODE"] = "2"
            env["AF3_FL_SP_FLOOR"] = "70"
            env["AF3_FL_SP_THR"] = "75"

    elif mode == "coupled":
        env["AF3_STEER_WHERE"] = "3"
        if not focus_res and not loop:
            env["AF3_STEER_AUTO_HINGE"] = "1"
        env["AF3_STEER_PP_MINSEP"] = "32"
        env["AF3_STEER_OPM_GAMMA"] = f"{1.0 - 0.65 * d:.3f}"
        env["AF3_STEER_TRIMUL_GAMMA"] = f"{1.0 - 0.50 * d:.3f}"
        env["AF3_STEER_PP_TEMP"] = f"{1.0 + 1.6 * d:.3f}"
        env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.5 * d:.3f}"
        env["AF3_STEER_DIFF_TEMP"] = f"{1.0 + 2.0 * d:.3f}"
        env["AF3_STEER_PL_TOP_SUPPRESS"] = f"{0.12 * d:.3f}"
        if round_idx >= 2 and r2_mask_res:
            env["AF3_STEER_MASK_RES"] = r2_mask_res
            env["AF3_STEER_REPEL"] = f"{10.0 + 14.0 * d:.2f}"

    elif mode == "multiligand":
        env["AF3_STEER_COORD_LL"] = "1"
        env["AF3_STEER_COORD_LL_K"] = f"{1.0 + 1.0 * d:.3f}"
        env["AF3_STEER_COORD_LL_R"] = "3.4"
        env["AF3_STEER_LL_REPEL"] = f"{4.0 + 8.0 * d:.2f}"
        if onto["identical_ligs"]:
            env["AF3_STEER_WHERE"] = "2"
            if round_idx >= 2 and r2_mask_res:
                env["AF3_STEER_MASK_RES"] = r2_mask_res
                env["AF3_STEER_REPEL"] = f"{8.0 + 10.0 * d:.2f}"
        else:
            gd = 0.6 * d
            env["AF3_STEER_WHERE"] = "3"
            env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.5 * gd:.3f}"
            env["AF3_STEER_DIFF_TEMP"] = f"{1.0 + 2.0 * gd:.3f}"
            env["AF3_STEER_PL_TOP_SUPPRESS"] = f"{0.12 * gd:.3f}"

    elif mode == "interface":
        env["AF3_STEER_LIG_ASYM"] = "NONE"
        env["AF3_STEER_WHERE"] = "2" if d <= 0.6 else "3"
        if d > 0.6:
            env["AF3_STEER_TRUNK_TEMP"] = f"{1.0 + 0.35 * d:.3f}"
        env["AF3_STEER_PP_XOR"] = "1"
        env["AF3_STEER_PP_TOP_SUPPRESS"] = f"{0.06 + 0.14 * d:.3f}"
        env["AF3_STEER_PP_TEMP"] = f"{1.0 + 1.8 * d:.3f}"
        if onto["mobile_binders"] and not focus_res:
            env["AF3_STEER_PP_RES"] = ",".join(f"{cid}:*" for cid in onto["mobile_binders"])
        if round_idx >= 2 and r2_mask_res:
            env["AF3_STEER_PP_RES_B"] = r2_mask_res
            env["AF3_STEER_PP_REPEL"] = f"{8.0 + 10.0 * d:.2f}"
            env["AF3_STEER_PP_GLOBAL_TEMP"] = "1"

    # Orthogonal CLI modifiers
    if focus_res:
        if mode in ("pocket", "coupled", "multiligand") and onto["steered_ligs"]:
            env["AF3_STEER_ATTRACT_RES"] = focus_res
            env["AF3_STEER_ATTRACT"] = f"{4.0 + 6.0 * d:.2f}"
        else:
            env["AF3_STEER_PP_RES"] = focus_res

    if exclude_res:
        if mode == "interface":
            env["AF3_STEER_PP_RES_B"] = exclude_res
            env["AF3_STEER_PP_REPEL"] = f"{8.0 + 10.0 * d:.2f}"
        else:
            env["AF3_STEER_MASK_RES"] = exclude_res
            env["AF3_STEER_REPEL"] = f"{10.0 + 14.0 * d:.2f}"

    if flip:
        env["AF3_STEER_WHERE"] = "2"
        env["AF3_STEER_PL_TOP_SUPPRESS"] = "0.20"
        env["AF3_STEER_PL_DROP"] = "0.25"
        env["AF3_STEER_PATCH_SIZE"] = "8"
        env["AF3_STEER_DROP_PER_BLOCK"] = "1"

    if loop:
        env["AF3_STEER_PP_RES"] = loop
        env["AF3_STEER_PP_XOR"] = "1"
        env["AF3_STEER_PP_MINSEP"] = "8"
        env.pop("AF3_STEER_AUTO_HINGE", None)
        env.pop("AF3_STEER_OPM_GAMMA", None)
        env.pop("AF3_STEER_TRIMUL_GAMMA", None)

    if oligomer and mode != "interface":
        env["AF3_STEER_PP_SAME_CHAIN_ONLY"] = "1"

    if nucleic or onto["has_nucleic"]:
        env.pop("AF3_STEER_OPM_GAMMA", None)
        env.pop("AF3_STEER_TRIMUL_GAMMA", None)
        env["AF3_STEER_WHERE"] = "2"
        env["AF3_ATOM_LATE_SIGMA"] = "4.0"

    # Cross-model calibration
    if model == "rosettafold3":
        env["AF3_STEER_WHERE"] = "2"
        env["AF3_STEER_CHIRAL_FIX"] = "0"
        env["AF3_ROWCOL8"] = "0"
        env["AF3_ROWCOL1"] = "0"
    elif model == "boltz2":
        env["AF3_STEER_SKIP_DIFF_B0"] = "1"
        env.setdefault("AF3_ATOM_LATE_SIGMA", "4.0")
        env["AF3_ROWCOL8"] = "0"
        env["AF3_ROWCOL1"] = "0"
    elif model in ("chai1", "protenix2", "intellifold2"):
        env["AF3_STEER_TRUNK_MAXPASS"] = str(min(5, max(1, recycles // 2)))
        env["AF3_ROWCOL8"] = "0"
        env["AF3_ROWCOL1"] = "0"
        if model == "protenix2":
            env.setdefault("AF3_ATOM_LATE_SIGMA", "1.0")

    return env


# ---------------------------------------------------------------------------
# 4. Minimal Fast mmCIF Parser, Kabsch (P @ R + t), Clash & Contact Helpers
# ---------------------------------------------------------------------------
def parse_cif_atoms(cif_path: Path) -> List[Dict[str, Any]]:
    atoms: List[Dict[str, Any]] = []
    cols: List[str] = []
    in_loop = False
    idx: Dict[str, int] = {}
    with cif_path.open() as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s == "loop_":
                cols = []
                in_loop = False
                idx = {}
                continue
            if s.startswith("_atom_site."):
                in_loop = True
                col = s.split()[0].split(".", 1)[1]
                idx[col] = len(cols)
                cols.append(col)
                continue
            if s.startswith("_"):
                in_loop = False
                continue
            if not in_loop or not (s.startswith("ATOM ") or s.startswith("HETATM ")):
                continue
            toks = s.split()
            if len(toks) < len(cols):
                continue
            elem = toks[idx["type_symbol"]].upper() if "type_symbol" in idx else ""
            if elem in ("H", "D"):
                continue
            chain = toks[idx["label_asym_id"]] if "label_asym_id" in idx else toks[idx["auth_asym_id"]]
            seq_s = toks[idx["label_seq_id"]] if "label_seq_id" in idx else toks[idx.get("auth_seq_id", 0)]
            seq = int(seq_s) if seq_s.lstrip("-").isdigit() else 0
            raw_an = toks[idx["label_atom_id"]] if "label_atom_id" in idx else ""
            aname = (
                raw_an[1:-1]
                if (len(raw_an) >= 2 and raw_an[0] == raw_an[-1] and raw_an[0] in ("\"", "'"))
                else raw_an
            )
            x = float(toks[idx["Cartn_x"]])
            y = float(toks[idx["Cartn_y"]])
            z = float(toks[idx["Cartn_z"]])
            b = float(toks[idx["B_iso_or_equiv"]]) if "B_iso_or_equiv" in idx else 0.0
            atoms.append({
                "group": toks[0], "chain": chain, "seq": seq, "name": aname,
                "elem": elem, "xyz": (x, y, z), "b": b,
            })
    return atoms


def kabsch_transform(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute R, t such that P @ R + t aligns P onto Q."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    t = cQ - cP @ R
    return R, t


def extract_contact_residues(
    cif_path: Path,
    focal_chains: List[str],
    partner_chains: List[str],
    cutoff: float = 6.0,
) -> str:
    """Return AF3_STEER_MASK_RES spec (e.g. A:10,A:12,...) of partner residues < cutoff A from focal chains."""
    atoms = parse_cif_atoms(cif_path)
    f_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in focal_chains], dtype=np.float64)
    p_atoms = [a for a in atoms if a["chain"] in partner_chains and a["group"] == "ATOM"]
    if len(f_xyz) == 0 or not p_atoms:
        return ""
    p_xyz = np.array([a["xyz"] for a in p_atoms], dtype=np.float64)
    d2 = np.sum((p_xyz[:, None, :] - f_xyz[None, :, :]) ** 2, axis=-1)
    min_d2 = d2.min(axis=1)
    hit = sorted({
        (p_atoms[i]["chain"], p_atoms[i]["seq"])
        for i in np.where(min_d2 <= cutoff * cutoff)[0]
        if p_atoms[i]["seq"] > 0
    })
    return ",".join(f"{c}:{r}" for c, r in hit)


# ---------------------------------------------------------------------------
# 5. Unified Clash-Aware Focal-pAE Score & 3.0 A Medoid Clusterer
# ---------------------------------------------------------------------------
def score_model_focal(cif_path: Path, onto: Dict[str, Any], mode: str) -> Dict[str, Any]:
    sum_path = cif_path.with_name(cif_path.stem + "_summary_confidences.json")
    conf = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    atoms = parse_cif_atoms(cif_path)

    chain_ids = [str(c) for c in conf.get("chain_ids", onto["chain_order"])]
    c2i = {c: i for i, c in enumerate(chain_ids)}
    ptm = float(conf.get("ptm", 0.0) or 0.0)
    iptm_global = float(conf.get("iptm", 0.0) or 0.0)
    mean_plddt = float(conf.get("mean_plddt", 0.0) or 0.0)
    poly_clash = bool(float(conf.get("has_clash", 0.0) or 0.0) > 0.5)

    if onto["steered_ligs"]:
        focal_chains = [l["id"] for l in onto["steered_ligs"]]
        partner_chains = [p["id"] for p in onto["polymers"]] + [c["id"] for c in onto["cofactors"]]
    elif len(onto["polymers"]) >= 2:
        focal_chains = list(onto["mobile_binders"])
        partner_chains = [p["id"] for p in onto["polymers"] if p["id"] not in focal_chains]
    else:
        focal_chains = [p["id"] for p in onto["polymers"]]
        partner_chains = []

    # Heavy-atom clash count < 2.0 A between focal & partner
    n_clash_2a = 0
    if focal_chains and partner_chains:
        f_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in focal_chains], dtype=np.float64)
        p_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in partner_chains], dtype=np.float64)
        if len(f_xyz) > 0 and len(p_xyz) > 0:
            d2 = np.sum((f_xyz[:, None, :] - p_xyz[None, :, :]) ** 2, axis=-1)
            n_clash_2a = int(np.sum(d2 < 4.0))

    # Focal submatrix ipTM & min pAE
    iptm_focal = iptm_global
    pae_min_focal = 15.0
    cp_iptm = conf.get("chain_pair_iptm")
    cp_pae = conf.get("chain_pair_pae_min")

    if partner_chains and cp_iptm and cp_pae:
        iptm_vals, pae_vals = [], []
        for fc in focal_chains:
            for pc in partner_chains:
                if fc in c2i and pc in c2i:
                    fi, pi = c2i[fc], c2i[pc]
                    v_ip = cp_iptm[fi][pi]
                    if v_ip is not None:
                        iptm_vals.append(float(v_ip))
                    for vp in (cp_pae[fi][pi], cp_pae[pi][fi]):
                        if vp is not None:
                            pae_vals.append(float(vp))
        if iptm_vals:
            iptm_focal = float(np.mean(iptm_vals))
        if pae_vals:
            pae_min_focal = float(np.min(pae_vals))

    cn_max = 1.33
    if not partner_chains:
        c_atoms = {(a["chain"], a["seq"]): np.array(a["xyz"]) for a in atoms if a["name"] == "C"}
        n_atoms = {(a["chain"], a["seq"]): np.array(a["xyz"]) for a in atoms if a["name"] == "N"}
        cn_dists = [
            float(np.linalg.norm(c_xyz - n_atoms[(ch, sq + 1)]))
            for (ch, sq), c_xyz in c_atoms.items()
            if (ch, sq + 1) in n_atoms
        ]
        if cn_dists:
            cn_max = max(cn_dists)
        s_focal = (
            0.75 * ptm
            + 0.25 * (mean_plddt / 100.0)
            - (100.0 if (poly_clash or cn_max >= 1.60 or mean_plddt < 70.0) else 0.0)
        )
    else:
        s_focal = (
            0.55 * iptm_focal
            + 0.25 * (1.0 - min(31.75, pae_min_focal) / 31.75)
            + 0.20 * ptm
            - 2.0 * n_clash_2a
            - (100.0 if poly_clash else 0.0)
        )

    anchor_ca = np.array(
        [a["xyz"] for a in atoms if a["name"] == "CA" and a["chain"] in (partner_chains or focal_chains)],
        dtype=np.float64,
    )
    focal_xyz = np.array(
        [a["xyz"] for a in atoms if a["chain"] in focal_chains and (onto["steered_ligs"] or a["name"] == "CA")],
        dtype=np.float64,
    )

    return {
        "cif": str(cif_path),
        "s_focal": round(float(s_focal), 5),
        "iptm_focal": round(float(iptm_focal), 4),
        "pae_min_focal": round(float(pae_min_focal), 3),
        "ptm": round(float(ptm), 4),
        "mean_plddt": round(float(mean_plddt), 2),
        "n_clash_2a": int(n_clash_2a),
        "poly_clash": bool(poly_clash),
        "cn_max": round(float(cn_max), 3),
        "_anchor_ca": anchor_ca,
        "_focal_xyz": focal_xyz,
        "focal_chains": focal_chains,
        "partner_chains": partner_chains,
    }


def average_linkage_clusters(dist_mat: np.ndarray, threshold: float) -> List[List[int]]:
    n = dist_mat.shape[0]
    if n == 0:
        return []
    clusters = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_d = 1e18
        best_pair = (-1, -1)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                sub = dist_mat[np.ix_(clusters[a], clusters[b])]
                d = float(np.mean(sub))
                if d < best_d:
                    best_d = d
                    best_pair = (a, b)
        if best_d > threshold:
            break
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)
    return clusters


def cluster_and_rank(records: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"M1": None, "B5": [], "clusters": [], "models": []}

    is_conf = (len(records[0]["partner_chains"]) == 0)
    thresh = 3.5 if is_conf else 3.0

    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        Ai, Fi = records[i]["_anchor_ca"], records[i]["_focal_xyz"]
        for j in range(i + 1, n):
            Aj, Fj = records[j]["_anchor_ca"], records[j]["_focal_xyz"]
            if len(Ai) >= 3 and len(Ai) == len(Aj) and len(Fi) > 0 and len(Fi) == len(Fj):
                R, t = kabsch_transform(Ai, Aj)
                Fi_al = Fi @ R + t
                rmsd = float(np.sqrt(np.mean(np.sum((Fi_al - Fj) ** 2, axis=-1))))
            else:
                rmsd = 0.0
            dist[i, j] = dist[j, i] = rmsd

    clusters = average_linkage_clusters(dist, thresh)

    cluster_objs = []
    for cid, members in enumerate(clusters):
        members_sorted = sorted(members, key=lambda idx: records[idx]["s_focal"], reverse=True)
        rep = members_sorted[0]
        c_size = len(members_sorted)
        for idx in members_sorted:
            records[idx]["cluster_id"] = cid
            records[idx]["cluster_size"] = c_size
            records[idx]["s_m1"] = round(records[idx]["s_focal"] + 0.02 * math.log(1.0 + c_size), 5)
        cluster_objs.append({
            "cluster_id": cid,
            "size": c_size,
            "medoid_cif": records[rep]["cif"],
            "medoid_s_focal": records[rep]["s_focal"],
            "members": [records[m]["cif"] for m in members_sorted],
        })

    cluster_objs.sort(key=lambda c: c["medoid_s_focal"], reverse=True)

    clash_free = [r for r in records if r["n_clash_2a"] == 0 and not r["poly_clash"]]
    pool_m1 = clash_free if clash_free else records
    m1_rec = max(pool_m1, key=lambda r: r["s_m1"])

    b5_recs = []
    used_cifs = set()
    for c in cluster_objs:
        c_members = [records[idx] for idx in range(n) if records[idx]["cluster_id"] == c["cluster_id"]]
        cf_m = [r for r in c_members if r["n_clash_2a"] == 0 and not r["poly_clash"]]
        best_m = max(cf_m if cf_m else c_members, key=lambda r: r["s_focal"])
        if best_m["cif"] not in used_cifs:
            b5_recs.append(best_m)
            used_cifs.add(best_m["cif"])
        if len(b5_recs) == 5:
            break
    if len(b5_recs) < 5:
        for r in sorted(records, key=lambda x: x["s_focal"], reverse=True):
            if r["cif"] not in used_cifs:
                b5_recs.append(r)
                used_cifs.add(r["cif"])
            if len(b5_recs) == 5:
                break

    def strip_rec(r: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in r.items() if not k.startswith("_")}

    return {
        "M1": strip_rec(m1_rec),
        "B5": [strip_rec(r) for r in b5_recs],
        "clusters": cluster_objs,
        "models": [strip_rec(r) for r in sorted(records, key=lambda x: x["s_focal"], reverse=True)],
    }


# ---------------------------------------------------------------------------
# 6. Portable Execution Engine
# ---------------------------------------------------------------------------
def parse_seeds(seeds_str: str) -> List[int]:
    out: List[int] = []
    for tok in seeds_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def build_cf_command(
    binary: str,
    bundle: str,
    model: str,
    job_path: Path,
    out_cif: Path,
    seeds: List[int],
    samples: int,
    recycles: int,
    steps: int,
    no_fp8: bool = False,
) -> List[str]:
    cmd = [
        binary,
        f"--model={model}",
        f"--bundle={bundle}",
        f"--job={job_path}",
        f"--recycles={recycles}",
        f"--samples={samples}",
        f"--steps={steps}",
        f"--seeds={','.join(str(s) for s in seeds)}",
    ]
    if no_fp8:
        cmd.append("--no-fp8")
    cmd.extend(["--approx=2", f"--out={out_cif}"])
    return cmd


def clean_steer_env(base_env: Dict[str, str], steer_env: Dict[str, str], model: str) -> Dict[str, str]:
    prefixes = (
        "AF3_STEER_", "AF3_FL_SP_", "AF3_TOK_SP", "AF3_ATOM_TOMA",
        "AF3_I8_TRIM", "AF3_TRUNK_COARSE_I8", "AF3_ROWCOL", "AF3_ATOM_LATE_SIGMA",
    )
    env = {k: v for k, v in base_env.items() if not k.startswith(prefixes)}
    env.update(steer_env)
    if model != "openbind0":
        env.setdefault("AF3_ROWCOL8", "0")
        env.setdefault("AF3_ROWCOL1", "0")
    return env


def run_cf_arm(
    binary: str,
    bundle: str,
    model: str,
    job_path: Path,
    arm_dir: Path,
    tname: str,
    seeds: List[int],
    samples: int,
    recycles: int,
    steps: int,
    env_vars: Dict[str, str],
    no_fp8: bool = False,
) -> Tuple[List[Path], float]:
    arm_dir.mkdir(parents=True, exist_ok=True)

    def expected_cifs(seed_list: List[int]) -> List[Path]:
        if len(seed_list) == 1:
            return [arm_dir / f"{tname}_sample{k}.cif" for k in range(samples)]
        return [arm_dir / f"{tname}_seed{s}_sample{k}.cif" for s in seed_list for k in range(samples)]

    missing = [] if all(p.exists() and p.stat().st_size > 100 for p in expected_cifs(seeds)) else list(seeds)
    dt = 0.0
    if missing:
        out_cif = arm_dir / f"{tname}.cif"
        cmd = build_cf_command(binary, bundle, model, job_path, out_cif, missing, samples, recycles, steps, no_fp8)
        run_env = clean_steer_env(dict(os.environ), env_vars, model)
        log_path = arm_dir / "fold.log"
        t0 = time.monotonic()
        with log_path.open("w") as lf:
            proc = subprocess.run(cmd, env=run_env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            log_tail = log_path.read_text(errors="ignore")[-800:] if log_path.exists() else ""
            raise RuntimeError(
                f"Engine command failed in {arm_dir} (rc={proc.returncode}): {' '.join(shlex.quote(c) for c in cmd)}\n"
                f"LOG:\n{log_tail}"
            )

    cifs = [p for p in expected_cifs(seeds) if p.exists()]
    if not cifs:
        cifs = sorted(arm_dir.glob(f"{tname}*_sample*.cif"))
    return cifs, dt


SUBCOMMANDS = (
    "auto",
    "init",
    "step",
    "refine",
    "rank",
    "probe-bio",
    "search-lit",
    "expand-t0",
    "scan-basins",
    "escape-scan",
    "scan-knobs",
    "steer-hypotheses",
    "exclude-region",
    "steer-conformation",
    "score-physics",
    "cross-model",
    "adjudicate",
)


def _parse_csv_list(val: str) -> List[str]:
    return [x.strip() for x in (val or "").split(",") if x.strip()]


def _parse_msa_depths(val: str) -> List[Optional[int]]:
    out: List[Optional[int]] = []
    for tok in _parse_csv_list(val):
        low = tok.lower()
        if low in ("full", "none", "all", "0"):
            out.append(None)
        else:
            out.append(int(tok))
    return out or [None]


def _run_subcommand(argv: List[str]) -> None:
    code_dir = str(Path(__file__).resolve().parent)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from autosteer import SteerSession, auto_peel, guided_peel  # type: ignore
    from autosteer.geometry import (  # type: ignore
        build_chain_component_map,
        build_token_grid,
        parse_job_ontology as _parse_onto,
    )
    from autosteer.ranker import score_model_record as _score_rec  # type: ignore

    ap = argparse.ArgumentParser(
        prog="steer_af3.py",
        description="Unified AF3-class attention steering engine (Toolbelt v2 CLI & blind auto-peel).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_engine_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="auto", choices=("auto",) + SUPPORTED_MODELS, help="Target AF3-class model")
        p.add_argument("--bundle", default="", help="Weight bundle directory (default: $CF_AF3_BUNDLE or ~/.cache/localfold/af3am-<model>)")
        p.add_argument("--binary", default="", help="AF3 engine binary path (default: $CF_AF3_BIN or PATH lookup)")
        p.add_argument("--steps", type=int, default=200, help="Diffusion steps (default: 200)")
        p.add_argument("--no-fp8", action="store_true", help="Disable FP8 kernels")
        p.add_argument("--lig-chains", default="", help="Explicit comma-separated ligand chain IDs")
        p.add_argument("--focal-chains", default="", help="Explicit comma-separated focal polymer/ligand chain IDs")

    # 1. auto
    p_auto = sub.add_parser("auto", help="Run blind automatic basin peeling (or guided peeling with --spec)")
    p_auto.add_argument("--job", required=True, help="Input AF3-format job JSON")
    p_auto.add_argument("--out", required=True, help="Output session directory")
    p_auto.add_argument("--spec", default="", help="Optional YAML/JSON biological prior spec for guided_peel")
    p_auto.add_argument("--max-rounds", type=int, default=12, help="Maximum peeling rounds (default: 12)")
    p_auto.add_argument("--t0-seeds", default="42,43,44", help="Unsteered baseline seeds (default: 42,43,44)")
    p_auto.add_argument("--samples", type=int, default=5, help="Diffusion samples per refine/T0 seed (default: 5)")
    p_auto.add_argument("--no-strong-lock", action="store_true", help="Disable early stopping on high-confidence basin lock")
    p_auto.add_argument("--max-wall-sec", type=float, default=0.0, help="Optional wall-clock budget in seconds")
    p_auto.add_argument("--dry-run", action="store_true", help="Print resolved session & routing metadata without folding")
    _add_engine_opts(p_auto)

    # 2. init
    p_init = sub.add_parser("init", help="Initialize session by running unsteered T0 baseline and emitting steer_diagnostics.json")
    p_init.add_argument("--job", required=True, help="Input AF3-format job JSON")
    p_init.add_argument("--out", required=True, help="Output session directory")
    p_init.add_argument("--seeds", default="42,43,44", help="T0 seeds (default: 42,43,44)")
    p_init.add_argument("--samples", type=int, default=5, help="Diffusion samples per seed (default: 5)")
    p_init.add_argument("--recycles", type=int, default=0, help="Trunk recycles (0 = model default)")
    p_init.add_argument("--dry-run", action="store_true", help="Print resolved topology and T0 command plan")
    _add_engine_opts(p_init)

    # 3. step
    p_step = sub.add_parser("step", help="Compile a SteerSpec YAML/JSON and run one steering round (supports hypothesis branching)")
    p_step.add_argument("--out", required=True, help="Initialized session directory")
    p_step.add_argument("--spec", required=True, help="Path to SteerSpec YAML or JSON file")
    p_step.add_argument("--use-cumulative-excl", action="store_true", help="Layer spec exclusions onto session cumulative exclusion mask")
    p_step.add_argument("--strict-overmask", action="store_true", help="Raise error instead of auto-clipping when masked surface > 35%%")
    p_step.add_argument("--dry-run", action="store_true", help="Compile spec and print branch summary without running GPU folds")

    # 4. refine
    p_ref = sub.add_parser("refine", help="Run multi-seed gentle (+3.0) unbiased self-refinement on selected basins")
    p_ref.add_argument("--out", required=True, help="Initialized session directory")
    p_ref.add_argument("--basins", required=True, help="Comma-separated basin IDs (e.g. H2_loopB,H1_zn_site)")
    p_ref.add_argument("--seeds", default="61,62,63", help="Fresh refinement seeds (default: 61,62,63)")
    p_ref.add_argument("--samples", type=int, default=5, help="Diffusion samples per seed (default: 5)")
    p_ref.add_argument("--peak", type=float, default=3.0, help="Gaussian seed peak (clamped <= 3.5, default: 3.0)")
    p_ref.add_argument("--recycles", type=int, default=32, help="Max adaptive thermostat recycles (default: 32)")
    p_ref.add_argument(
        "--release-mode",
        default="auto",
        choices=("auto", "adaptive", "warmup_hold"),
        help="Release schedule (auto|adaptive|warmup_hold, default: auto)",
    )
    p_ref.add_argument(
        "--hold-passes",
        type=int,
        default=6,
        help="Warmup hold passes before >=12 clean tail recycles (default: 6)",
    )
    p_ref.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Optional warmup-only exclusion selector expression (auto-zeroed in >=12 clean tail; repeatable)",
    )
    p_ref.add_argument(
        "--latch-exclude",
        action="append",
        default=[],
        help="Optional warmup-only intramolecular/inter-domain latch exclusion 'ChainA:s-e,ChainB:s-e' (zeroed in >=12 clean tail; repeatable)",
    )
    p_ref.add_argument(
        "--dial",
        type=float,
        default=0.0,
        help="Optional warmup-only perturbation dial in [0, 1] (active only on passes 0:hold_passes; clean tail untouched)",
    )

    # 5. rank
    p_rank = sub.add_parser("rank", help="Run universal ranker and write clusters.json + steer_summary.json")
    p_rank.add_argument("--out", required=True, help="Initialized session directory")

    # 6. probe-bio
    p_pb = sub.add_parser("probe-bio", help="Probe target biology, motifs, TM topology, pockets, and regime classification")
    p_pb.add_argument("--job", default="", help="Input AF3-format job JSON (optional if --out has session_state.json)")
    p_pb.add_argument("--out", default="", help="Optional initialized session directory")
    p_pb.add_argument("--online", action="store_true", help="Allow online UniProt/PDB/InterPro enrichment")
    p_pb.add_argument("--blind-eval", action="store_true", help="Enable benchmark leakage guard (opt-in)")
    p_pb.add_argument("--exclude-ids", default="", help="Comma-separated PDB/benchmark IDs to filter under --blind-eval")
    p_pb.add_argument("--cutoff-date", default="", help="ISO cutoff date YYYY-MM-DD under --blind-eval")

    # 7. search-lit
    p_sl = sub.add_parser("search-lit", help="Search public literature & functional annotations")
    p_sl.add_argument("--query", default="", help="Free-text literature query")
    p_sl.add_argument("--job", default="", help="Optional AF3-format job JSON")
    p_sl.add_argument("--out", default="", help="Optional initialized session directory")
    p_sl.add_argument("--uniprot", default="", help="Comma-separated UniProt accessions")
    p_sl.add_argument("--max-results", type=int, default=10, help="Max results (default: 10)")
    p_sl.add_argument("--blind-eval", action="store_true", help="Enable benchmark leakage guard (opt-in)")
    p_sl.add_argument("--exclude-ids", default="", help="Comma-separated IDs to exclude under --blind-eval")
    p_sl.add_argument("--cutoff-date", default="", help="ISO cutoff date YYYY-MM-DD under --blind-eval")

    # 8. expand-t0
    p_exp = sub.add_parser("expand-t0", help="Expand unsteered T0 seeds (Regime I stochastic bifurcation)")
    p_exp.add_argument("--out", required=True, help="Initialized session directory")
    p_exp.add_argument("--seeds", default="45-52", help="Extra T0 seeds or range (default: 45-52)")
    p_exp.add_argument("--samples", type=int, default=5, help="Diffusion samples per seed (default: 5)")
    p_exp.add_argument("--recycles", type=int, default=0, help="Trunk recycles (0 = model default)")

    # 9. scan-basins
    p_sb = sub.add_parser("scan-basins", help="Active basin & gravity-well scan (scoped peeling, PCA octants, or --dial escape)")
    p_sb.add_argument("--out", required=True, help="Initialized session directory")
    p_sb.add_argument("--rounds", type=int, default=3, help="Number of scan rounds (default: 3)")
    p_sb.add_argument("--exclude", action="append", default=[], help="Exclusion selector expression (non-permanent by default unless framework/tm_belt/signal_peptide or --permanent-exclude)")
    p_sb.add_argument("--permanent-exclude", action="store_true", help="Pin --exclude selectors permanently into session pinned_excl.fp16")
    p_sb.add_argument("--surface-scan", default="none", choices=("none", "pca_octants"), help="Surface scan mode")
    p_sb.add_argument("--msa-max-seqs", type=int, default=0, help="Optional shallow MSA cap (0 = full MSA; novel shallow basins auto-validate on full MSA)")
    p_sb.add_argument("--no-auto-full-msa", action="store_true", help="Skip automatic full-MSA re-validation of novel shallow-MSA discoveries")
    p_sb.add_argument("--hold-passes", type=int, default=4, help="Warmup hold passes for PCA / escape refine (default: 4)")
    p_sb.add_argument("--dial", type=float, default=0.0, help="Optional perturbation escape dial in [0, 1] (auto-promotes top 3D pDockQ/enclosure novel basins to unbiased self_refine)")

    # 9b. escape-scan
    p_es = sub.add_parser("escape-scan", help="First-class trunk+diffusion perturbation escape scan + 3D pDockQ/enclosure -> unbiased self-refine")
    p_es.add_argument("--out", required=True, help="Initialized session directory")
    p_es.add_argument("--dials", default="0.45,0.75", help="Comma-separated perturbation dials (default: 0.45,0.75)")
    p_es.add_argument("--rounds", type=int, default=2, help="Iterative contact-masked escape rounds (default: 2)")
    p_es.add_argument("--samples", type=int, default=5, help="Diffusion samples per escape arm (default: 5)")
    p_es.add_argument("--exclude", action="append", default=[], help="Optional non-permanent exclusion selector expression (repeatable)")
    p_es.add_argument("--auto-refine-top-k", type=int, default=2, help="Auto-promote top-k novel 3D pDockQ/enclosure basins to unbiased self-refine (default: 2)")
    p_es.add_argument("--refine-seeds", default="61,62", help="Seeds for automatic unbiased self-refine (default: 61,62)")
    p_es.add_argument("--refine-samples", type=int, default=5, help="Samples per seed during automatic unbiased self-refine (default: 5)")
    p_es.add_argument("--hold-passes", type=int, default=6, help="Warmup hold passes during automatic unbiased self-refine (default: 6)")
    p_es.add_argument("--msa-max-seqs", type=int, default=0, help="Optional shallow MSA cap during escape arms (0 = full MSA)")

    # 10. scan-knobs
    p_sk = sub.add_parser("scan-knobs", help="Fast micro-probe sensitivity scan across MSA/release/dial/peak knobs")
    p_sk.add_argument("--out", required=True, help="Initialized session directory")
    p_sk.add_argument("--basin", default="", help="Registered basin ID (e.g. t0_m1, scout_H1)")
    p_sk.add_argument("--spec", default="", help="Path to SteerSpec YAML/JSON")
    p_sk.add_argument("--msa-depths", default="full,64,32", help="Comma-separated MSA depths (default: full,64,32)")
    p_sk.add_argument("--release-modes", default="adaptive,warmup_hold:4,warmup_hold:8", help="Comma-separated release modes")
    p_sk.add_argument("--dials", default="0.0,0.5", help="Comma-separated dial values (default: 0.0,0.5)")
    p_sk.add_argument("--peaks", default="2.2,3.0", help="Comma-separated peak values (default: 2.2,3.0)")
    p_sk.add_argument("--samples", type=int, default=1, help="Samples per micro-probe (default: 1)")
    p_sk.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Optional warmup-only exclusion selector expression (repeatable)",
    )

    # 11. steer-hypotheses
    p_sh = sub.add_parser("steer-hypotheses", help="Execute multi-hypothesis SteerSpec round")
    p_sh.add_argument("--out", required=True, help="Initialized session directory")
    p_sh.add_argument("--spec", required=True, help="Path to SteerSpec YAML/JSON")
    p_sh.add_argument("--use-cumulative-excl", action="store_true", help="Layer onto cumulative exclusion mask")
    p_sh.add_argument("--dry-run", action="store_true", help="Compile spec without running folds")

    # 12. exclude-region
    p_ex = sub.add_parser("exclude-region", help="Pin/apply a region exclusion and step one steering round")
    p_ex.add_argument("--out", required=True, help="Initialized session directory")
    p_ex.add_argument("--select", required=True, help="Symbolic selector or residue span to exclude")
    p_ex.add_argument("--weight", type=float, default=-10.0, help="Exclusion bias weight (default: -10.0)")
    p_ex.add_argument("--sustained", action="store_true", help="Sustained pure-exclusion mode (ADAPT_RELEASE=0)")
    p_ex.add_argument("--no-permanent", action="store_true", help="Do not persist into session pinned_excl_mat")
    p_ex.add_argument("--round-tag", default="excl_step", help="Round tag (default: excl_step)")

    # 13. steer-conformation
    p_sc = sub.add_parser("steer-conformation", help="Run conformational / hinge-switching steering round")
    p_sc.add_argument("--out", required=True, help="Initialized session directory")
    p_sc.add_argument("--dial", type=float, default=0.6, help="Conformation dial in [0, 1] (default: 0.6)")
    p_sc.add_argument("--domains", default="", help="Comma-separated domain spans (e.g. A:1-140,A:141-290)")
    p_sc.add_argument("--hinge-loop", default="", help="Explicit hinge loop span (e.g. A:135-145)")
    p_sc.add_argument("--latch-exclude", type=float, default=-8.0, help="Closed-state latch exclusion weight (default: -8.0)")
    p_sc.add_argument("--round-tag", default="conf_step", help="Round tag (default: conf_step)")

    # 14. score-physics
    p_sp = sub.add_parser("score-physics", help="Score interface physics (ipSAE, iLIS, pDockQ, PB-lite) on CIF or directory")
    p_sp.add_argument("--job", required=True, help="Input AF3-format job JSON")
    p_sp.add_argument("--cif", required=True, help="Path to a .cif file or directory of .cif files")

    # 15. cross-model
    p_xm = sub.add_parser("cross-model", help="Probe installed co-folding models, import external CIFs, and compute consensus")
    p_xm.add_argument("--out", default="", help="Initialized session directory (required unless --probe only)")
    p_xm.add_argument("--probe", action="store_true", help="Probe locally installed AF3-tier models/bundles")
    p_xm.add_argument("--import-model", action="append", default=[], help="Import external predictions as <model_name>=<path> (repeatable)")
    p_xm.add_argument("--refine-orthogonal", action="store_true", help="Automatically self-refine top orthogonal external-model macro-basins on primary engine")
    p_xm.add_argument("--refine-top-k", type=int, default=3, help="Max orthogonal basins to self-refine with --refine-orthogonal (default: 3)")
    p_xm.add_argument("--refine-seeds", default="61,62", help="Seeds for --refine-orthogonal (default: 61,62)")
    p_xm.add_argument("--binary", default="", help="Optional engine binary hint for --probe")
    p_xm.add_argument("--bundle-root", default="", help="Optional bundle cache directory hint for --probe")

    # 16. adjudicate
    p_adj = sub.add_parser("adjudicate", help="Adjudicate basins with ipSAE/iLIS/pDockQ + biophysical vetting + trunk consensus")
    p_adj.add_argument("--out", required=True, help="Initialized session directory")
    p_adj.add_argument("--auto-match-seeds", action="store_true", help="Automatically self-refine under-sampled top contenders")
    p_adj.add_argument("--refine-seeds", default="71,72", help="Seeds used when --auto-match-seeds triggers (default: 71,72)")

    args = ap.parse_args(argv)

    # Standalone / job-optional commands
    if args.cmd == "probe-bio":
        excl_ids = tuple(_parse_csv_list(args.exclude_ids))
        cutoff = args.cutoff_date.strip() or None
        if args.out and (Path(args.out) / SteerSession.STATE_FILE).exists():
            sess = SteerSession.load(args.out)
            dossier = sess.probe_biology(
                online=args.online, blind_eval=args.blind_eval, exclude_ids=excl_ids, cutoff_date=cutoff
            )
            print(json.dumps(dossier, indent=2))
            return
        if not args.job:
            ap.error("probe-bio requires --job or an initialized --out directory")
        try:
            from autosteer.bio_tools import probe_biology as _pb  # type: ignore

            dossier = _pb(
                Path(args.job), online=args.online, blind_eval=args.blind_eval,
                exclude_ids=excl_ids, cutoff_date=cutoff,
            )
        except Exception:
            out_tmp = Path(args.out) if args.out else Path(args.job).parent
            sess = SteerSession(job_path=args.job, out_dir=out_tmp)
            dossier = sess.probe_biology(
                online=args.online, blind_eval=args.blind_eval, exclude_ids=excl_ids, cutoff_date=cutoff
            )
        print(json.dumps(dossier, indent=2))
        return

    if args.cmd == "search-lit":
        excl_ids = tuple(_parse_csv_list(args.exclude_ids))
        uniprots = _parse_csv_list(args.uniprot) or None
        cutoff = args.cutoff_date.strip() or None
        if args.out and (Path(args.out) / SteerSession.STATE_FILE).exists():
            sess = SteerSession.load(args.out)
            res = sess.search_literature(
                query=args.query, uniprot_ids=uniprots, max_results=args.max_results,
                blind_eval=args.blind_eval, exclude_ids=excl_ids, cutoff_date=cutoff,
            )
            print(json.dumps(res, indent=2))
            return
        try:
            from autosteer.lit_search import search_literature as _sl  # type: ignore

            res = _sl(
                query=args.query,
                uniprot_ids=uniprots,
                job_path=Path(args.job) if args.job else None,
                max_results=args.max_results,
                blind_eval=args.blind_eval,
                exclude_ids=excl_ids,
                cutoff_date=cutoff,
            )
        except Exception as exc:
            res = {"query": args.query, "hits": [], "status": f"lit_search_unavailable: {exc}"}
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "score-physics":
        jp = Path(args.job).expanduser().resolve()
        onto = _parse_onto(jp)
        cif_arg = Path(args.cif).expanduser().resolve()
        cifs = [cif_arg] if cif_arg.is_file() else sorted(cif_arg.rglob("*.cif"))
        results: List[Dict[str, Any]] = []
        for cp in cifs:
            tok_c, tok_r, _ = build_token_grid(cp, onto)
            cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [[p["id"]] for p in onto["polymers"]])
            rec = _score_rec(cp, onto, chain_comp=cmap, tok_chains=tok_c, tok_res=tok_r)
            clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
            results.append(clean_rec)
        if cif_arg.is_file() and results:
            print(json.dumps(results[0], indent=2))
        else:
            results.sort(key=lambda r: (float(r.get("ipsae") or 0.0), float(r.get("s_focal", 0.0))), reverse=True)
            print(json.dumps({"target": onto["name"], "count": len(results), "models": results}, indent=2))
        return

    if args.cmd == "cross-model":
        out_payload: Dict[str, Any] = {}
        if args.probe:
            try:
                from autosteer.cross_model import probe_models  # type: ignore

                out_payload["installed_models"] = probe_models(
                    binary_hint=args.binary, bundle_root=args.bundle_root
                )
            except Exception:
                out_payload["installed_models"] = {
                    "supported_models": list(SUPPORTED_MODELS),
                    "binary": resolve_binary(args.binary),
                    "bundle_root": args.bundle_root or str(Path("~/.cache/localfold").expanduser()),
                }
        if args.out:
            sess = SteerSession.load(args.out)
            imported: List[Dict[str, Any]] = []
            for spec_im in args.import_model:
                if "=" not in spec_im:
                    ap.error(f"--import-model expects <model_name>=<path>, got {spec_im!r}")
                mname, mpath = spec_im.split("=", 1)
                imported.append(sess.import_cross_model(mname.strip(), mpath.strip()))
            if imported:
                out_payload["imported"] = imported
            if args.refine_orthogonal:
                ref_orth = sess.refine_orthogonal_models(
                    top_k=args.refine_top_k,
                    seeds=parse_seeds(args.refine_seeds),
                )
                out_payload["refined_orthogonal_basins"] = ref_orth["refined_orthogonal_basins"]
                out_payload["consensus"] = ref_orth["consensus"]
            else:
                out_payload["consensus"] = sess.cross_model_consensus()
        elif not args.probe:
            ap.error("cross-model requires --probe and/or --out")
        print(json.dumps(out_payload, indent=2))
        return

    if args.cmd in ("auto", "init"):
        explicit_ligs = [c.strip() for c in args.lig_chains.split(",") if c.strip()] if args.lig_chains else None
        explicit_focals = [c.strip() for c in args.focal_chains.split(",") if c.strip()] if args.focal_chains else None
        sess = SteerSession(
            job_path=args.job,
            out_dir=args.out,
            model=args.model,
            binary=args.binary,
            bundle=args.bundle,
            steps=args.steps,
            no_fp8=args.no_fp8,
            explicit_lig_chains=explicit_ligs,
            explicit_focal_chains=explicit_focals,
        )
        if args.dry_run:
            print(json.dumps({
                "cmd": args.cmd,
                "target": sess.tname,
                "model": sess.model,
                "binary": sess.binary,
                "bundle": sess.bundle,
                "mode": sess.mode,
                "focal": sess.onto["focal_chains"],
                "partner": sess.onto["partner_chains"],
                "cofactors_protected": [c["id"] for c in sess.onto["cofactors"]],
                "spec": getattr(args, "spec", ""),
            }, indent=2))
            return

        if args.cmd == "init":
            seeds = parse_seeds(args.seeds)
            diag = sess.init_t0(
                seeds=seeds,
                samples=args.samples,
                recycles=(args.recycles if args.recycles > 0 else None),
            )
            print(json.dumps(diag, indent=2))
            return

        # args.cmd == "auto"
        t0_seeds = parse_seeds(args.t0_seeds)
        if args.spec:
            summary = guided_peel(
                sess,
                base_spec=args.spec,
                max_rounds=args.max_rounds,
                t0_seeds=t0_seeds,
                t0_samples=args.samples,
            )
        else:
            summary = auto_peel(
                sess,
                max_rounds=args.max_rounds,
                t0_seeds=t0_seeds,
                t0_samples=args.samples,
                refine_samples=args.samples,
                strong_lock=not args.no_strong_lock,
                max_wall_sec=args.max_wall_sec,
            )
        m1 = summary.get("M1")
        if m1:
            print(
                f"[steer_af3 auto] DONE {sess.tname} -> M1={Path(m1['cif']).name} "
                f"(S={m1['s_m1']:.3f}, ipTM={m1['iptm_focal']:.3f}, pAE={m1['pae_min_focal']:.2f})",
                flush=True,
            )
        return

    sess = SteerSession.load(args.out)
    if args.cmd == "step":
        res = sess.step_round(
            args.spec,
            use_cumulative_excl=args.use_cumulative_excl,
            strict_overmask=args.strict_overmask,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "refine":
        basins = [b.strip() for b in args.basins.split(",") if b.strip()]
        seeds = parse_seeds(args.seeds)
        diag = sess.refine(
            basins=basins,
            seeds=seeds,
            samples=args.samples,
            peak=args.peak,
            recycles=args.recycles,
            release_mode=args.release_mode,
            hold_passes=args.hold_passes,
            exclude=args.exclude or None,
            latch_exclude=args.latch_exclude or None,
            dial=args.dial,
        )
        print(json.dumps(diag, indent=2))
    elif args.cmd == "rank":
        summary = sess.rank_and_finalize()
        print(json.dumps({
            "target": summary["target"],
            "M1": summary["M1"],
            "B5_count": len(summary["B5"]),
            "clusters": len(summary["clusters"]),
            "delta_evt": summary["delta_evt"],
        }, indent=2))
    elif args.cmd == "expand-t0":
        seeds = parse_seeds(args.seeds)
        diag = sess.expand_t0(
            seeds=seeds,
            samples=args.samples,
            recycles=(args.recycles if args.recycles > 0 else None),
        )
        print(json.dumps(diag, indent=2))
    elif args.cmd == "scan-basins":
        res = sess.scan_basins(
            rounds=args.rounds,
            exclude=args.exclude or None,
            surface_scan=args.surface_scan,
            msa_max_seqs=(args.msa_max_seqs if args.msa_max_seqs > 0 else None),
            hold_passes=args.hold_passes,
            dial=args.dial,
            permanent_exclude=args.permanent_exclude,
            auto_full_msa_validate=(not args.no_auto_full_msa),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "escape-scan":
        dials = [float(x) for x in _parse_csv_list(args.dials)] or [0.45, 0.75]
        res = sess.escape_scan(
            dials=dials,
            rounds=args.rounds,
            samples=args.samples,
            exclude=args.exclude or None,
            auto_refine_top_k=args.auto_refine_top_k,
            refine_seeds=parse_seeds(args.refine_seeds),
            refine_samples=args.refine_samples,
            hold_passes=args.hold_passes,
            msa_max_seqs=(args.msa_max_seqs if args.msa_max_seqs > 0 else None),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "scan-knobs":
        target_sb = args.spec or args.basin
        if not target_sb:
            ap.error("scan-knobs requires --basin <id> or --spec <yaml>")
        res = sess.scan_knobs(
            spec_or_basin=target_sb,
            msa_depths=_parse_msa_depths(args.msa_depths),
            release_modes=_parse_csv_list(args.release_modes),
            dials=[float(x) for x in _parse_csv_list(args.dials)],
            peaks=[float(x) for x in _parse_csv_list(args.peaks)],
            samples=args.samples,
            exclude=args.exclude or None,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "steer-hypotheses":
        res = sess.steer_hypotheses(
            args.spec,
            use_cumulative_excl=args.use_cumulative_excl,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "exclude-region":
        res = sess.exclude_region(
            select=args.select,
            weight=args.weight,
            sustained=args.sustained,
            permanent=not args.no_permanent,
            round_tag=args.round_tag,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "steer-conformation":
        domains = _parse_csv_list(args.domains) or None
        res = sess.steer_conformation(
            dial=args.dial,
            domains=domains,
            hinge_loop=args.hinge_loop,
            latch_exclude=args.latch_exclude,
            round_tag=args.round_tag,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "adjudicate":
        ref_seeds = parse_seeds(args.refine_seeds)
        res = sess.adjudicate(
            auto_match_seeds=args.auto_match_seeds,
            refine_seeds=ref_seeds,
        )
        print(json.dumps({
            "target": sess.tname,
            "M1": res["M1"],
            "B5_count": len(res["B5"]),
            "recommend_self_refine": res["recommend_self_refine"],
            "evidence_ledger": res["evidence_ledger"],
        }, indent=2))


def main(argv: Optional[List[str]] = None) -> None:
    eff_argv = list(argv) if argv is not None else sys.argv[1:]
    if eff_argv and eff_argv[0] in SUBCOMMANDS:
        _run_subcommand(eff_argv)
        return
    if argv is not None:
        old_argv = sys.argv
        try:
            sys.argv = ["steer_af3.py"] + eff_argv
            _legacy_main()
        finally:
            sys.argv = old_argv
        return
    _legacy_main()


def _legacy_main() -> None:
    ap = argparse.ArgumentParser(
        description="Steer v2-Final Portable Plug-and-Play Runner & Clash-Aware Focal-pAE Medoid Ranker"
    )
    ap.add_argument("--job", required=True, help="Input AF3-format job JSON")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument(
        "--steer",
        default="auto",
        choices=["auto", "conformation", "pocket", "coupled", "multiligand", "interface"],
        help="Steering mode (default: auto adaptive 3-dial ensemble)",
    )
    ap.add_argument("--dial", type=float, default=0.5, help="Steering strength dial in [0.0, 1.0] (default: 0.5; 0.0 = bit-exact stock)")
    ap.add_argument("--rounds", default="auto", choices=["auto", "1", "2", "3"], help="Iterative blocking rounds (default: auto)")
    ap.add_argument("--focus-res", default="", help="Residues/chains to focus or attract (e.g. A:45-60)")
    ap.add_argument("--exclude-res", default="", help="Residues/chains to mask or repel (e.g. A:100-120)")
    ap.add_argument("--lig-chains", default="", help="Explicit comma-separated ligand chain IDs (overrides auto-cofactor protection)")
    ap.add_argument("--flip", action="store_true", help="Same-pocket 180-deg pose flip modifier")
    ap.add_argument("--loop", default="", help="Local loop/flap breathing residue spec (e.g. A:160-178)")
    ap.add_argument("--oligomer", action="store_true", help="Protect inter-subunit receptor interfaces")
    ap.add_argument("--nucleic", action="store_true", help="Nucleic-acid NA_GUARD modifier")
    ap.add_argument("--msa", default="full", choices=["full", "shallow"], help="MSA depth mode (full or shallow=16 seqs)")
    ap.add_argument(
        "--model",
        default="auto",
        choices=("auto",) + SUPPORTED_MODELS,
        help="Target AF3-class model preset (default: auto)",
    )
    ap.add_argument("--bundle", default="", help="Weight bundle directory (default: $CF_AF3_BUNDLE or ~/.cache/localfold/af3am-<model>)")
    ap.add_argument("--binary", default="", help="AF3 engine binary path (default: $CF_AF3_BIN or PATH lookup)")
    ap.add_argument("--seeds", default="50,51,52,53,54,55", help="Comma-separated seeds or ranges (e.g. 50-55)")
    ap.add_argument("--samples", type=int, default=5, help="Diffusion samples per seed (default: 5)")
    ap.add_argument("--recycles", type=int, default=0, help="Trunk recycles (0 = model default: 10, or 3 for chai1)")
    ap.add_argument("--steps", type=int, default=200, help="Diffusion steps (default: 200)")
    ap.add_argument("--no-fp8", action="store_true", help="Disable FP8 kernels")
    ap.add_argument("--dry-run", action="store_true", help="Print exact env vars and commands without launching GPU folds")
    args = ap.parse_args()

    job_path = Path(args.job).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    model = resolve_model_name(args.model, args.bundle)
    binary = resolve_binary(args.binary)
    bundle = resolve_bundle(args.bundle, model)
    recycles = args.recycles if args.recycles > 0 else DEFAULT_RECYCLES[model]
    seeds = parse_seeds(args.seeds)

    explicit_ligs = [c.strip() for c in args.lig_chains.split(",") if c.strip()] if args.lig_chains else None
    onto = parse_job_ontology(job_path, explicit_lig_chains=explicit_ligs, flip_flag=args.flip)
    tname = onto["name"]

    if args.steer == "auto":
        routed_mode, auto_olig = route_topology(onto)
        oligomer = args.oligomer or auto_olig
    else:
        routed_mode = args.steer
        oligomer = args.oligomer

    if args.steer == "auto" and args.dial > 0.0:
        scale = args.dial / 0.5
        d1 = min(1.0, 0.45 * scale)
        d2 = min(1.0, 0.85 * scale)
        n_s = len(seeds)
        s0 = seeds[: max(1, n_s // 3)]
        s1 = seeds[len(s0) : len(s0) + max(1, (n_s - len(s0)) // 2)]
        s2 = seeds[len(s0) + len(s1) :] or seeds[-1:]
        arms_spec = [
            ("arm0_stock", 0.0, s0, 1),
            ("arm1_mid", d1, s1, 1),
            ("arm2_high", d2, s2, 2 if args.rounds in ("auto", "2", "3") else 1),
        ]
    else:
        n_rounds = 1 if args.rounds == "1" else (2 if args.rounds in ("auto", "2") else 3)
        if args.dial <= 0.0 or n_rounds == 1:
            arms_spec = [(f"arm_{routed_mode}_r1", args.dial, seeds, 1)]
        else:
            chunk = max(1, len(seeds) // n_rounds)
            arms_spec = []
            for r_i in range(n_rounds):
                sl = seeds[r_i * chunk : (r_i + 1) * chunk if r_i < n_rounds - 1 else len(seeds)]
                if sl:
                    arms_spec.append((f"arm_{routed_mode}_r{r_i + 1}", args.dial, sl, r_i + 1))

    if args.dry_run:
        plan_arms = []
        for nm, dl, sl, r_i in arms_spec:
            env_vars = build_steer_env(
                routed_mode, dl, onto, model, recycles,
                focus_res=args.focus_res, exclude_res=args.exclude_res,
                flip=args.flip, loop=args.loop, oligomer=oligomer,
                nucleic=args.nucleic, round_idx=r_i,
            )
            arm_job = (out_dir / f"{job_path.stem}_shallow16.json") if args.msa == "shallow" else job_path
            cmd = build_cf_command(
                binary, bundle, model, arm_job, out_dir / nm / f"{tname}.cif",
                sl, args.samples, recycles, args.steps, args.no_fp8,
            )
            env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
            cmd_str = " ".join(shlex.quote(c) for c in cmd)
            plan_arms.append({
                "arm": nm,
                "dial": round(dl, 3),
                "round": r_i,
                "seeds": sl,
                "env": env_vars,
                "command": f"{env_prefix} {cmd_str}".strip(),
            })
        print(json.dumps({
            "target": tname,
            "model": model,
            "binary": binary,
            "bundle": bundle,
            "steer": args.steer,
            "routed_mode": routed_mode,
            "dial": args.dial,
            "rounds": args.rounds,
            "msa": args.msa,
            "oligomer": oligomer,
            "nucleic": args.nucleic or onto["has_nucleic"],
            "steered_ligs": [l["id"] for l in onto["steered_ligs"]],
            "cofactors_protected": [c["id"] for c in onto["cofactors"]],
            "mobile_binders": onto["mobile_binders"],
            "arms": plan_arms,
        }, indent=2))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.msa == "shallow":
        job_path = make_shallow_msa_job(job_path, out_dir, max_seqs=16)

    all_records: List[Dict[str, Any]] = []
    arm_logs: List[Dict[str, Any]] = []
    prior_best_iptm = 1.0
    r2_mask = ""

    for arm_name, arm_dial, arm_seeds, r_idx in arms_spec:
        eff_r_idx = r_idx
        eff_mask = ""
        if r_idx >= 2:
            trigger_r2 = (args.rounds in ("2", "3")) or (args.rounds == "auto" and prior_best_iptm < 0.82)
            if trigger_r2 and r2_mask:
                eff_mask = r2_mask
            else:
                eff_r_idx = 1

        env_vars = build_steer_env(
            routed_mode, arm_dial, onto, model, recycles,
            focus_res=args.focus_res, exclude_res=args.exclude_res,
            flip=args.flip, loop=args.loop, oligomer=oligomer,
            nucleic=args.nucleic, round_idx=eff_r_idx, r2_mask_res=eff_mask,
        )
        cifs, dt = run_cf_arm(
            binary, bundle, model, job_path, out_dir / arm_name, tname,
            arm_seeds, args.samples, recycles, args.steps, env_vars, no_fp8=args.no_fp8,
        )
        arm_recs = []
        for cp in cifs:
            rec = score_model_focal(cp, onto, routed_mode)
            rec["arm"] = arm_name
            rec["dial"] = round(arm_dial, 3)
            rec["round"] = eff_r_idx
            arm_recs.append(rec)
            all_records.append(rec)

        if arm_recs:
            cf = [r for r in arm_recs if r["n_clash_2a"] == 0 and not r["poly_clash"]]
            top_r = max(cf if cf else arm_recs, key=lambda r: r["s_focal"])
            if arm_name == "arm0_stock" or r_idx == 1:
                prior_best_iptm = top_r["iptm_focal"]
                if top_r["partner_chains"] and routed_mode in ("pocket", "coupled", "interface", "multiligand"):
                    cut = 5.0 if routed_mode == "interface" else (4.5 if routed_mode == "multiligand" else 6.0)
                    r2_mask = extract_contact_residues(Path(top_r["cif"]), top_r["focal_chains"], top_r["partner_chains"], cutoff=cut)

        arm_logs.append({
            "arm": arm_name, "dial": round(arm_dial, 3), "round": eff_r_idx,
            "seeds": arm_seeds, "n_models": len(arm_recs), "elapsed_s": round(dt, 2),
            "r2_mask_used": bool(eff_mask), "env": env_vars,
        })
        print(f"[steer_af3] {tname} {arm_name} (d={arm_dial:.2f}, r={eff_r_idx}) n={len(arm_recs)} {dt:.1f}s", flush=True)

    ranked = cluster_and_rank(all_records, routed_mode)
    summary = {
        "target": tname,
        "model": model,
        "steer": args.steer,
        "routed_mode": routed_mode,
        "dial": args.dial,
        "rounds": args.rounds,
        "oligomer": oligomer,
        "nucleic": args.nucleic or onto["has_nucleic"],
        "steered_ligs": [l["id"] for l in onto["steered_ligs"]],
        "cofactors_protected": [c["id"] for c in onto["cofactors"]],
        "arms": arm_logs,
        **ranked,
    }
    clusters_out = out_dir / "clusters.json"
    summary_out = out_dir / "steer_summary.json"
    clusters_out.write_text(json.dumps({
        "target": tname,
        "M1": ranked["M1"],
        "B5": ranked["B5"],
        "clusters": ranked["clusters"],
    }, indent=2))
    summary_out.write_text(json.dumps(summary, indent=2))

    m1 = ranked["M1"]
    if m1:
        print(
            f"[steer_af3] DONE {tname} -> M1={Path(m1['cif']).name} "
            f"(S={m1['s_focal']:.3f}, ipTM={m1['iptm_focal']:.3f}, pAE={m1['pae_min_focal']:.2f}, "
            f"clash2A={m1['n_clash_2a']}) | {len(ranked['clusters'])} clusters | {clusters_out}",
            flush=True,
        )


if __name__ == "__main__":
    main()
