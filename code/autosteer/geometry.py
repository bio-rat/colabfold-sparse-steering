"""Shared structural, ontology, token-grid, SASA, and geometry helpers for autosteer.

Zero external dependencies beyond NumPy and the Python standard library.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

# Standard physiological cofactors, common glycans, and AF3 SI Table 10 crystallization additives
COFACTOR_CCDS: Set[str] = {
    "MG", "ZN", "CA", "MN", "FE", "NA", "K", "CL",
    "HEM", "HEC", "ATP", "ADP", "GTP", "GDP", "GNP",
    "NAD", "NAP", "NDP", "FAD", "FMN",
    "FE2", "CU", "CU1", "NI", "CO", "SF4", "FES", "F3S",
    "SAH", "SAM", "MPO", "TLA",
    "NAG", "MAN", "BMA", "FUC",
    "144", "15P", "1PE", "2F2", "2JC", "3HR", "3SY", "7N5", "7PE", "9JE",
    "AAE", "ABA", "ACE", "ACN", "ACT", "ACY", "AZI", "BAM", "BCN", "BCT",
    "BDN", "BEN", "BME", "BO3", "BTB", "BTC", "BU1", "C8E", "CAD", "CAQ",
    "CBM", "CCN", "CIT", "CLR", "CM", "CMO", "CO3", "CPT", "CXS", "D10",
    "DEP", "DIO", "DMS", "DN", "DOD", "DOX", "EDO", "EEE", "EGL", "EOH",
    "EOX", "EPE", "ETF", "FCY", "FJO", "FLC", "FMT", "FW5", "GOL", "GSH",
    "GTT", "GYF", "HED", "IHP", "IHS", "IMD", "IOD", "IPA", "IPH", "LDA",
    "MB3", "MEG", "MES", "MLA", "MLI", "MOH", "MPD", "MRD", "MSE", "MYR",
    "N", "NH2", "NH4", "NHE", "NO3", "O4B", "OHE", "OLA", "OLC", "OMB",
    "OME", "OXA", "P6G", "PE3", "PE4", "PEG", "PEO", "PEP", "PG0", "PG4",
    "PGE", "PGR", "PLM", "PO4", "POL", "POP", "PVO", "SAR", "SCN", "SEO",
    "SEP", "SIN", "SO4", "SPD", "SPM", "SR", "STE", "STO", "STU", "TAR",
    "TBU", "TME", "TPO", "TRS", "UNK", "UNL", "UNX", "UPL", "URE",
}

# Conserved Ig V-domain motif (covers VH, VL, and long VHH CDR3s)
IG_V_DOMAIN_RE = re.compile(r"C.{8,22}W.{40,85}C.{5,28}[WFY]G.G")

# Tien et al. (2013) theoretical max solvent-accessible surface area (A^2) per amino acid
MAX_ASA_TIEN: Dict[str, float] = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
    "SEP": 195.0, "TPO": 210.0, "PTR": 295.0, "ALY": 265.0, "MLY": 260.0,
    "M3L": 275.0, "CSO": 185.0, "KCX": 270.0, "HYP": 175.0, "MSE": 230.0,
}

# Canonical 1-token polymer residue codes in AF3-family featurisers
STANDARD_POLYMER_COMPS: Set[str] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "A", "C", "G", "U", "DA", "DC", "DG", "DT",
}

# Verified PDB CCD non-leaving heavy-atom counts for modified polymer residues (PTMs)
_PTM_INTERNAL_HEAVY_ATOMS: Dict[str, int] = {
    "SEP": 10, "TPO": 11, "PTR": 16, "NEP": 14, "HIP": 14,
    "ALY": 12, "MLY": 11, "M3L": 12, "MLZ": 10,
    "CSO": 7, "CSD": 8, "OCS": 9, "CME": 10, "CSS": 7, "CYX": 6,
    "KCX": 12, "LLP": 24, "HYP": 8, "MSE": 8, "PCA": 8,
    "SAC": 9, "CGU": 12, "FME": 10, "ACE": 3, "NME": 2,
    "PSU": 20, "5MC": 21, "5MU": 21, "OMC": 21, "OMG": 24,
    "OMU": 21, "A2M": 23, "2MG": 24, "M2G": 25, "7MG": 24,
    "1MA": 23, "6MZ": 23, "H2U": 20,
}

# Verified PDB CCD total heavy-atom counts for common non-polymer cofactors/ligands
_CCD_LIGAND_HEAVY_ATOMS: Dict[str, int] = {
    "MG": 1, "ZN": 1, "CA": 1, "MN": 1, "FE": 1, "FE2": 1, "CU": 1, "CU1": 1,
    "NI": 1, "CO": 1, "NA": 1, "K": 1, "CL": 1, "SR": 1, "CD": 1, "HG": 1,
    "ATP": 31, "ADP": 27, "AMP": 23, "GTP": 32, "GDP": 28, "GNP": 32,
    "HEM": 43, "HEC": 43, "NAD": 44, "NAP": 48, "NDP": 48, "FAD": 53, "FMN": 31,
    "SAH": 26, "SAM": 27, "NAG": 15, "MAN": 12, "BMA": 12, "FUC": 11,
    "PO4": 5, "SO4": 5, "GOL": 6, "EDO": 4, "ACT": 4, "CIT": 13,
}

_CCD_ATOM_COUNT_CACHE: Dict[Tuple[str, bool], Optional[int]] = {}


def _lookup_ccd_heavy_atoms(code: str, drop_leaving: bool = True) -> Optional[int]:
    """Count heavy atoms from local CCD `<CODE>.cif` (`$CF_CCD_DIR` or `~/.cache/localfold/ccd`)."""
    cc = (code or "").strip().upper()
    if cc.startswith("CCD_"):
        cc = cc[4:]
    if not cc:
        return None
    cache_key = (cc, bool(drop_leaving))
    if cache_key in _CCD_ATOM_COUNT_CACHE:
        return _CCD_ATOM_COUNT_CACHE[cache_key]

    search_dirs: List[Path] = []
    env_dir = os.environ.get("CF_CCD_DIR", "").strip()
    if env_dir:
        search_dirs.append(Path(env_dir).expanduser())
    search_dirs.append(Path("~/.cache/localfold/ccd").expanduser())

    cif_p: Optional[Path] = None
    for d in search_dirs:
        cand = d / f"{cc}.cif"
        if cand.exists():
            cif_p = cand
            break
    if cif_p is None:
        _CCD_ATOM_COUNT_CACHE[cache_key] = None
        return None

    try:
        in_atom = False
        cols: List[str] = []
        n_heavy = 0
        with cif_p.open() as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                if s == "loop_":
                    in_atom = False
                    cols = []
                    continue
                if s.startswith("_chem_comp_atom."):
                    in_atom = True
                    cols.append(s.split(".", 1)[1].split()[0])
                    continue
                if in_atom and (s.startswith("#") or s.startswith("_")):
                    if n_heavy > 0:
                        break
                    in_atom = False
                    continue
                if in_atom:
                    toks = shlex.split(s)
                    if len(toks) < len(cols):
                        continue
                    row = dict(zip(cols, toks))
                    if row.get("type_symbol", "").upper() in ("H", "D"):
                        continue
                    if drop_leaving and row.get("pdbx_leaving_atom_flag", "N").upper() == "Y":
                        continue
                    n_heavy += 1
        val = n_heavy if n_heavy > 0 else None
    except Exception:
        val = None
    _CCD_ATOM_COUNT_CACHE[cache_key] = val
    return val


def ptm_heavy_atom_count(ptm_code: str) -> int:
    """Return per-residue heavy-atom token count for an AF3 modified polymer residue."""
    cc = (ptm_code or "").strip().upper()
    if cc.startswith("CCD_"):
        cc = cc[4:]
    if cc in _PTM_INTERNAL_HEAVY_ATOMS:
        return _PTM_INTERNAL_HEAVY_ATOMS[cc]
    looked = _lookup_ccd_heavy_atoms(cc, drop_leaving=True)
    if looked is not None and looked > 0:
        return looked
    return 10  # safe fallback for unknown modified amino acid


def _ligand_token_count_estimate(ccds: Sequence[str], smiles: str) -> int:
    if ccds:
        tot = 0
        for raw_c in ccds:
            cc = str(raw_c).strip().upper()
            if cc.startswith("CCD_"):
                cc = cc[4:]
            if cc in _CCD_LIGAND_HEAVY_ATOMS:
                # Glycan multi-CCD chains drop O1 linking oxygen per glycosidic bond
                tot += _CCD_LIGAND_HEAVY_ATOMS[cc]
            else:
                looked = _lookup_ccd_heavy_atoms(cc, drop_leaving=(len(ccds) > 1))
                tot += looked if (looked is not None and looked > 0) else 20
        if len(ccds) > 1:
            tot = max(len(ccds), tot - (len(ccds) - 1))
        return max(1, tot)
    if smiles:
        # Count heavy-atom tokens in SMILES (excluding H, digits, bond/ring/branch punctuation)
        s = re.sub(r"\[H\d*\]", "", smiles)
        elems = re.findall(r"Cl|Br|Si|Se|Na|Mg|Zn|Ca|Fe|Mn|Cu|Ni|Co|[BCNOFPSIbcno]", s)
        if elems:
            return len(elems)
    return 20


def _parse_polymer_modifications(body: Dict[str, Any], seq_len: int) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    """Extract 1-based `(modifications_list, {pos: ccd_code})` from AF3 `protein`/`rna`/`dna` dict."""
    raw_mods = body.get("modifications") or []
    mods_out: List[Dict[str, Any]] = []
    mod_map: Dict[int, str] = {}
    if not isinstance(raw_mods, list):
        return mods_out, mod_map
    for m in raw_mods:
        if not isinstance(m, dict):
            continue
        raw_t = m.get("ptmType") if m.get("ptmType") is not None else m.get("modificationType")
        raw_p = m.get("ptmPosition") if m.get("ptmPosition") is not None else m.get("basePosition")
        if raw_t is None or raw_p is None:
            continue
        code = str(raw_t).strip().upper()
        if code.startswith("CCD_"):
            code = code[4:]
        try:
            pos = int(raw_p)
        except (TypeError, ValueError):
            continue
        if code and (seq_len <= 0 or 1 <= pos <= seq_len):
            mods_out.append({"position": pos, "code": code})
            mod_map[pos] = code
    return mods_out, mod_map

VDW_RADII: Dict[str, float] = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90,
    "MG": 1.73, "ZN": 1.39, "CA": 2.00, "FE": 1.60, "MN": 1.60,
}


def seq_asym_id(idx: int) -> str:
    """Sequential mmCIF asym_id (0->A .. 25->Z, 26->AA ..)."""
    out: List[str] = []
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def detect_ig_v_domain(seq: str) -> Optional[Tuple[int, int]]:
    """Return 1-indexed (v_start, v_end) if seq contains a conserved Ig V-domain motif."""
    if not seq or len(seq) < 80:
        return None
    m = IG_V_DOMAIN_RE.search(seq)
    if not m:
        return None
    return (1, min(len(seq), m.end() + 12))


def parse_job_ontology(
    job_path: Path,
    explicit_lig_chains: Optional[List[str]] = None,
    flip_flag: bool = False,
    explicit_focal_chains: Optional[List[str]] = None,
    model: str = "",
) -> Dict[str, Any]:
    """Parse an AF3-format input JSON into a canonical topology/ontology dictionary."""
    data = json.loads(Path(job_path).read_text())
    name = data.get("name", Path(job_path).stem)
    polymers: List[Dict[str, Any]] = []
    ligands: List[Dict[str, Any]] = []
    has_nucleic = False
    chain_order: List[str] = []
    raw_to_seq: Dict[str, str] = {}
    expand_ptm = str(model or "").strip().lower() != "boltz2"

    for entry in data.get("sequences", []):
        if "protein" in entry:
            p = entry["protein"]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            seq = p.get("sequence", "")
            unpaired_msa = p.get("unpairedMsa", "") or ""
            mods_list, mod_map = _parse_polymer_modifications(p, len(seq))
            tok_cnt = (
                len(seq) + sum(max(1, ptm_heavy_atom_count(c)) - 1 for c in mod_map.values())
                if expand_ptm
                else len(seq)
            )
            for cid in ids:
                sid = seq_asym_id(len(chain_order))
                raw_to_seq[str(cid)] = sid
                polymers.append({
                    "id": sid, "raw_id": str(cid), "kind": "protein",
                    "length": len(seq), "seq": seq, "has_msa": bool(unpaired_msa),
                    "modifications": list(mods_list), "mod_map": dict(mod_map),
                    "token_count": tok_cnt,
                })
                chain_order.append(sid)
        elif "rna" in entry or "dna" in entry:
            has_nucleic = True
            kind = "rna" if "rna" in entry else "dna"
            p = entry[kind]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            seq = p.get("sequence", "")
            mods_list, mod_map = _parse_polymer_modifications(p, len(seq))
            tok_cnt = (
                len(seq) + sum(max(1, ptm_heavy_atom_count(c)) - 1 for c in mod_map.values())
                if expand_ptm
                else len(seq)
            )
            for cid in ids:
                sid = seq_asym_id(len(chain_order))
                raw_to_seq[str(cid)] = sid
                polymers.append({
                    "id": sid, "raw_id": str(cid), "kind": kind,
                    "length": len(seq), "seq": seq, "has_msa": False,
                    "modifications": list(mods_list), "mod_map": dict(mod_map),
                    "token_count": tok_cnt,
                })
                chain_order.append(sid)
        elif "ligand" in entry:
            l = entry["ligand"]
            ids = l["id"] if isinstance(l["id"], list) else [l["id"]]
            ccds = [str(c).upper() for c in (l.get("ccdCodes") or [])]
            smiles = l.get("smiles") or ""
            is_cof = (len(ccds) == 1 and ccds[0] in COFACTOR_CCDS)
            for cid in ids:
                sid = seq_asym_id(len(chain_order))
                raw_to_seq[str(cid)] = sid
                ligands.append({
                    "id": sid, "raw_id": str(cid), "ccd": tuple(ccds),
                    "smiles": smiles, "is_cofactor": is_cof,
                })
                chain_order.append(sid)

    non_cof_ligs = [l for l in ligands if not l["is_cofactor"]]
    if explicit_lig_chains:
        exp_set = set(explicit_lig_chains)
        steered_ligs = [l for l in ligands if l["id"] in exp_set or l.get("raw_id") in exp_set]
        cofactors = [l for l in ligands if l not in steered_ligs]
    elif flip_flag and ligands:
        steered_ligs = non_cof_ligs if non_cof_ligs else list(ligands)
        cofactors = [l for l in ligands if l not in steered_ligs]
    else:
        if non_cof_ligs:
            steered_ligs = non_cof_ligs
            cofactors = [l for l in ligands if l["is_cofactor"]]
        elif len(polymers) >= 2:
            steered_ligs = []
            cofactors = list(ligands)
        else:
            steered_ligs = list(ligands)
            cofactors = []

    identical_ligs = False
    if len(steered_ligs) >= 2:
        sig0 = (steered_ligs[0]["ccd"], steered_ligs[0]["smiles"])
        identical_ligs = all((l["ccd"], l["smiles"]) == sig0 for l in steered_ligs[1:])

    prots = [p for p in polymers if p["kind"] == "protein"]
    seq_counts = Counter(p["seq"] for p in prots if p["seq"])
    n_homomer_subunits = max(seq_counts.values(), default=1)

    ab_v_doms: Dict[str, Tuple[int, int]] = {}
    for p in prots:
        vr = detect_ig_v_domain(p["seq"])
        if vr is not None:
            ab_v_doms[p["id"]] = vr

    ab_chains = [p["id"] for p in prots if p["id"] in ab_v_doms]
    ag_chains = [p["id"] for p in polymers if p["id"] not in ab_v_doms]
    ab_v_dom_spec = ""

    pep_chains = [p["id"] for p in prots if p["length"] < 35]
    non_pep_prots = [p for p in prots if p["length"] >= 35]

    na_chains = [p["id"] for p in polymers if p["kind"] in ("rna", "dna")]
    mobile_binders: List[str] = []
    if len(polymers) >= 2:
        if has_nucleic and not steered_ligs and na_chains and prots:
            # Protein-nucleic-acid cut: nucleic acid is focal, all protein subunits are partner
            mobile_binders = list(na_chains)
        elif pep_chains and non_pep_prots and not ab_chains:
            mobile_binders = list(pep_chains)
        elif ab_chains and ag_chains:
            mobile_binders = list(ab_chains)
            ab_v_dom_spec = ",".join(f"{cid}:{ab_v_doms[cid][0]}-{ab_v_doms[cid][1]}" for cid in ab_chains)
        elif prots:
            unique_prots = [p for p in prots if seq_counts[p["seq"]] == 1]
            multi_prots = [p for p in prots if seq_counts[p["seq"]] >= 2]
            if multi_prots and unique_prots:
                mobile_binders = [p["id"] for p in unique_prots]
            elif len(prots) >= 3:
                sorted_p = sorted(prots, key=lambda x: x["length"])
                if (
                    90 <= sorted_p[0]["length"] <= 260
                    and 90 <= sorted_p[1]["length"] <= 260
                    and abs(sorted_p[0]["length"] - sorted_p[1]["length"]) <= 60
                ):
                    mobile_binders = [sorted_p[0]["id"], sorted_p[1]["id"]]
                else:
                    mobile_binders = [sorted_p[0]["id"]]
            else:
                mobile_binders = [min(prots, key=lambda x: x["length"])["id"]]
        else:
            mobile_binders = [min(polymers, key=lambda x: x["length"])["id"]]

    poly_len_map = {p["id"]: p["length"] for p in polymers}
    poly_seq_map = {p["id"]: p["seq"] for p in polymers}
    min_focal_len = min((poly_len_map[c] for c in mobile_binders if c in poly_len_map), default=200)
    is_peptide = (not steered_ligs and len(polymers) >= 2 and min_focal_len < 35 and not has_nucleic)

    if explicit_focal_chains:
        valid_ids = {p["id"] for p in polymers} | {l["id"] for l in steered_ligs}
        cof_ids = {c["id"] for c in cofactors}
        resolved_f: List[str] = []
        for fc_raw in explicit_focal_chains:
            fc_s = str(fc_raw).strip()
            mapped = raw_to_seq.get(fc_s, fc_s)
            if mapped in valid_ids and mapped not in resolved_f:
                resolved_f.append(mapped)
        if resolved_f:
            focal_chains = resolved_f
            fset_exp = set(focal_chains)
            partner_chains = [p["id"] for p in polymers if p["id"] not in fset_exp and p["id"] not in cof_ids]
            mobile_binders = [c for c in focal_chains if c in poly_len_map] or mobile_binders
            min_focal_len = min((poly_len_map[c] for c in mobile_binders if c in poly_len_map), default=min_focal_len)
        else:
            focal_chains = [l["id"] for l in steered_ligs] if steered_ligs else list(mobile_binders or [p["id"] for p in polymers])
            partner_chains = [p["id"] for p in polymers if p["id"] not in set(focal_chains)]
    elif steered_ligs:
        focal_chains = [l["id"] for l in steered_ligs]
        partner_chains = [p["id"] for p in polymers]
    elif len(polymers) >= 2:
        focal_chains = list(mobile_binders)
        partner_chains = [p["id"] for p in polymers if p["id"] not in focal_chains]
    else:
        focal_chains = [p["id"] for p in polymers]
        partner_chains = []

    total_tokens = sum(int(p.get("token_count", p["length"])) for p in polymers) + sum(
        _ligand_token_count_estimate(l.get("ccd") or (), str(l.get("smiles") or ""))
        for l in ligands
    )

    return {
        "name": name,
        "chain_order": chain_order,
        "raw_to_seq": raw_to_seq,
        "polymers": polymers,
        "poly_len_map": poly_len_map,
        "poly_seq_map": poly_seq_map,
        "ligands": ligands,
        "steered_ligs": steered_ligs,
        "cofactors": cofactors,
        "identical_ligs": identical_ligs,
        "n_homomer_subunits": n_homomer_subunits,
        "ab_chains": ab_chains,
        "ag_chains": ag_chains,
        "ab_v_doms": ab_v_doms,
        "ab_v_dom_spec": ab_v_dom_spec,
        "mobile_binders": mobile_binders,
        "focal_chains": focal_chains,
        "partner_chains": partner_chains,
        "min_focal_len": min_focal_len,
        "is_peptide": is_peptide,
        "has_nucleic": has_nucleic,
        "total_tokens": total_tokens,
    }


def route_topology(onto: Dict[str, Any]) -> Tuple[str, bool]:
    """Return (mode, auto_oligomer) for automatic topology routing."""
    n_lig = len(onto["steered_ligs"])
    n_poly = len(onto["polymers"])
    if n_lig >= 2:
        return "multiligand", (n_poly >= 2)
    if n_lig == 1 and n_poly >= 1:
        return "coupled", (n_poly >= 2)
    if n_poly >= 2:
        return "interface", False
    return "conformation", False


def parse_cif_atoms(cif_path: Path) -> List[Dict[str, Any]]:
    """Fast minimal mmCIF heavy-atom parser."""
    atoms: List[Dict[str, Any]] = []
    cols: List[str] = []
    in_loop = False
    idx: Dict[str, int] = {}
    with Path(cif_path).open() as fh:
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
            comp = toks[idx["label_comp_id"]].upper() if "label_comp_id" in idx else ""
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
                "group": toks[0], "chain": chain, "seq": seq, "comp": comp,
                "name": aname, "elem": elem, "xyz": (x, y, z), "b": b,
            })
    return atoms


def kabsch_transform(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute R, t such that P @ R + t aligns P onto Q."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    if not np.isfinite(H).all():
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    try:
        U, _, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    t = cQ - cP @ R
    return R, t


def _paired_folded_ca(
    m1: Dict[Tuple[str, int], Tuple[Tuple[float, float, float], float]],
    m2: Dict[Tuple[str, int], Tuple[Tuple[float, float, float], float]],
) -> Tuple[np.ndarray, np.ndarray]:
    by_chain: Dict[str, List[Tuple[str, int]]] = {}
    for k in m1:
        if k in m2:
            by_chain.setdefault(k[0], []).append(k)
    sel: List[Tuple[str, int]] = []
    for _, keys in by_chain.items():
        core = [k for k in keys if m1[k][1] >= 50.0 and m2[k][1] >= 50.0]
        sel.extend(core if len(core) >= 5 else keys)
    if not sel:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return (
        np.array([m1[k][0] for k in sel], dtype=np.float64),
        np.array([m2[k][0] for k in sel], dtype=np.float64),
    )


def focal_rmsd_between(r1: Dict[str, Any], r2: Dict[str, Any], is_conf: bool = False) -> float:
    """Compute anchor-aligned focal RMSD (A) between two scored model records."""
    if r1.get("_anchor_ca_map") is not None and r2.get("_anchor_ca_map") is not None:
        A1, A2 = _paired_folded_ca(r1["_anchor_ca_map"], r2["_anchor_ca_map"])
    else:
        A1 = np.asarray(r1.get("_anchor_ca", np.empty((0, 3))), dtype=np.float64)
        A2 = np.asarray(r2.get("_anchor_ca", np.empty((0, 3))), dtype=np.float64)
        if len(A1) != len(A2):
            return 99.0
    if len(A1) < 3:
        return 99.0
    if is_conf:
        R, t = kabsch_transform(A1, A2)
        return float(np.sqrt(np.mean(np.sum((A1 @ R + t - A2) ** 2, axis=-1))))
    if r1.get("_focal_ca_map") is not None and r2.get("_focal_ca_map") is not None:
        F1, F2 = _paired_folded_ca(r1["_focal_ca_map"], r2["_focal_ca_map"])
    else:
        F1 = np.asarray(r1.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
        F2 = np.asarray(r2.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
    if len(F1) > 0 and len(F1) == len(F2):
        R, t = kabsch_transform(A1, A2)
        return float(np.sqrt(np.mean(np.sum((F1 @ R + t - F2) ** 2, axis=-1))))
    return 99.0


def _paired_folded_ca_permuted(
    m1: Dict[Tuple[str, int], Tuple[Tuple[float, float, float], float]],
    m2: Dict[Tuple[str, int], Tuple[Tuple[float, float, float], float]],
    chain_map: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Pair folded CA coordinates between m1 and m2 under a partner chain permutation."""
    by_chain: Dict[str, List[Tuple[Tuple[str, int], Tuple[str, int]]]] = {}
    for k1 in m1:
        c2 = chain_map.get(k1[0], k1[0])
        k2 = (c2, k1[1])
        if k2 in m2:
            by_chain.setdefault(k1[0], []).append((k1, k2))
    sel: List[Tuple[Tuple[str, int], Tuple[str, int]]] = []
    for _, pairs in by_chain.items():
        core = [(k1, k2) for k1, k2 in pairs if m1[k1][1] >= 50.0 and m2[k2][1] >= 50.0]
        sel.extend(core if len(core) >= 5 else pairs)
    if not sel:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return (
        np.array([m1[k1][0] for k1, _ in sel], dtype=np.float64),
        np.array([m2[k2][0] for _, k2 in sel], dtype=np.float64),
    )


def _bounded_index_perms(k: int, max_perms: int = 24) -> List[Tuple[int, ...]]:
    idx = list(range(k))
    if k <= 4:
        return list(itertools.permutations(idx))[:max_perms]
    perms: List[Tuple[int, ...]] = [tuple(idx)]
    for sh in range(1, k):
        perms.append(tuple(idx[sh:] + idx[:sh]))
    for i in range(k):
        for j in range(i + 1, k):
            if len(perms) >= max_perms:
                break
            sw = list(idx)
            sw[i], sw[j] = sw[j], sw[i]
            t_sw = tuple(sw)
            if t_sw not in perms:
                perms.append(t_sw)
    return perms[:max_perms]


def _build_chain_group_maps(
    chains: Sequence[str],
    sym_groups: Sequence[Sequence[str]],
    max_perms: int = 24,
) -> List[Dict[str, str]]:
    """Build chain-label permutations prioritizing synchronized lockstep rotations across equal-size groups."""
    if not sym_groups:
        return []
    maps: List[Dict[str, str]] = []
    seen_sigs: Set[Tuple[Tuple[str, str], ...]] = set()

    def _add_map(cmap: Dict[str, str]) -> None:
        sig = tuple(sorted(cmap.items()))
        if sig not in seen_sigs and len(maps) < max_perms:
            seen_sigs.add(sig)
            maps.append(cmap)

    # 1. Identity first
    _add_map({ch: ch for ch in chains})

    # 2. Lockstep permutations across equal-cardinality groups (captures C_k / D_k on A_k B_k heterooligomers)
    by_size: Dict[int, List[Sequence[str]]] = {}
    for grp in sym_groups:
        by_size.setdefault(len(grp), []).append(grp)
    size_perm_lists: List[Tuple[List[Sequence[str]], List[Tuple[int, ...]]]] = [
        (grps, _bounded_index_perms(sz, max_perms=max_perms))
        for sz, grps in sorted(by_size.items())
    ]
    for idx_combo in itertools.product(*(plist for _, plist in size_perm_lists)):
        cmap = {ch: ch for ch in chains}
        for (grps, _), perm_idx in zip(size_perm_lists, idx_combo):
            for grp in grps:
                for src, p_i in zip(grp, perm_idx):
                    cmap[src] = grp[p_i]
        _add_map(cmap)
        if len(maps) >= max_perms:
            return maps

    # 3. Remaining independent group cross-products up to max_perms
    group_perms: List[List[Tuple[str, ...]]] = [
        [tuple(grp[i] for i in p_idx) for p_idx in _bounded_index_perms(len(grp), max_perms=max_perms)]
        for grp in sym_groups
    ]
    for combo in itertools.product(*group_perms):
        cmap = {ch: ch for ch in chains}
        for grp, perm in zip(sym_groups, combo):
            for src, dst in zip(grp, perm):
                cmap[src] = dst
        _add_map(cmap)
        if len(maps) >= max_perms:
            break
    return maps


def _equivalent_partner_chain_maps(
    onto: Optional[Dict[str, Any]],
    max_perms: int = 24,
) -> List[Dict[str, str]]:
    """Generate chain-label permutations across identical-sequence partner chains."""
    if not onto:
        return []
    partner_chains = list(onto.get("partner_chains") or [])
    if len(partner_chains) < 2:
        return []
    seq_map: Dict[str, str] = dict(onto.get("poly_seq_map") or {})
    if not seq_map:
        for p in onto.get("polymers") or []:
            if p.get("id") and p.get("seq"):
                seq_map[str(p["id"])] = str(p["seq"])

    groups_by_seq: Dict[str, List[str]] = {}
    for ch in partner_chains:
        sq = seq_map.get(ch, "")
        if sq:
            groups_by_seq.setdefault(sq, []).append(ch)
    sym_groups = [chs for chs in groups_by_seq.values() if len(chs) >= 2]
    return _build_chain_group_maps(partner_chains, sym_groups, max_perms=max_perms)


def _equivalent_focal_chain_maps(
    onto: Optional[Dict[str, Any]],
    max_perms: int = 24,
) -> List[Dict[str, str]]:
    """Generate chain-label permutations across identical-sequence focal polymers or identical ligands."""
    if not onto:
        return []
    focal_chains = list(onto.get("focal_chains") or [])
    if len(focal_chains) < 2:
        return []

    steered_ligs = list(onto.get("steered_ligs") or [])
    if steered_ligs:
        groups_by_lig: Dict[Tuple[Any, str], List[str]] = {}
        for l in steered_ligs:
            lid = str(l.get("id", ""))
            if lid in focal_chains:
                sig = (tuple(l.get("ccd") or ()), str(l.get("smiles") or ""))
                groups_by_lig.setdefault(sig, []).append(lid)
        sym_groups = [chs for chs in groups_by_lig.values() if len(chs) >= 2]
        return _build_chain_group_maps(focal_chains, sym_groups, max_perms=max_perms)

    seq_map: Dict[str, str] = dict(onto.get("poly_seq_map") or {})
    if not seq_map:
        for p in onto.get("polymers") or []:
            if p.get("id") and p.get("seq"):
                seq_map[str(p["id"])] = str(p["seq"])
    groups_by_seq: Dict[str, List[str]] = {}
    for ch in focal_chains:
        sq = seq_map.get(ch, "")
        if sq:
            groups_by_seq.setdefault(sq, []).append(ch)
    sym_groups = [chs for chs in groups_by_seq.values() if len(chs) >= 2]
    return _build_chain_group_maps(focal_chains, sym_groups, max_perms=max_perms)


def _focal_pairs_for_maps(
    r1: Dict[str, Any],
    r2: Dict[str, Any],
    focal_maps: Sequence[Dict[str, str]],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build `(F1, F2)` coordinate pairs across equivalent focal chain permutations."""
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    fm1 = r1.get("_focal_ca_map")
    fm2 = r2.get("_focal_ca_map")
    lm1 = r1.get("_focal_lig_map")
    lm2 = r2.get("_focal_lig_map")

    if fm1 is not None and fm2 is not None:
        maps_eff = list(focal_maps) if focal_maps else [{}]
        for fmap in maps_eff:
            F1, F2 = (_paired_folded_ca_permuted(fm1, fm2, fmap) if fmap else _paired_folded_ca(fm1, fm2))
            if len(F1) > 0 and len(F1) == len(F2):
                out.append((F1, F2))
        return out

    if isinstance(lm1, dict) and isinstance(lm2, dict) and lm1 and lm2 and focal_maps:
        f_order = [c for c in (r1.get("focal_chains") or list(lm1.keys())) if c in lm1]
        for fmap in focal_maps:
            p1_list: List[np.ndarray] = []
            p2_list: List[np.ndarray] = []
            ok = True
            for c1 in f_order:
                c2 = fmap.get(c1, c1)
                arr1 = lm1.get(c1)
                arr2 = lm2.get(c2)
                if arr1 is None or arr2 is None or len(arr1) != len(arr2) or len(arr1) == 0:
                    ok = False
                    break
                p1_list.append(np.asarray(arr1, dtype=np.float64))
                p2_list.append(np.asarray(arr2, dtype=np.float64))
            if ok and p1_list:
                out.append((np.concatenate(p1_list, axis=0), np.concatenate(p2_list, axis=0)))
        if out:
            return out

    F1 = np.asarray(r1.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
    F2 = np.asarray(r2.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
    if len(F1) > 0 and len(F1) == len(F2):
        out.append((F1, F2))
    return out


def focal_rmsd_between_symmetric(
    r1: Dict[str, Any],
    r2: Dict[str, Any],
    onto: Optional[Dict[str, Any]] = None,
    is_conf: bool = False,
) -> float:
    """Symmetry-aware anchor-aligned focal RMSD across physically symmetric partner & focal copies."""
    base = focal_rmsd_between(r1, r2, is_conf=is_conf)
    if is_conf or onto is None:
        return base
    m1 = r1.get("_anchor_ca_map")
    m2 = r2.get("_anchor_ca_map")
    perm_maps = _equivalent_partner_chain_maps(onto)
    focal_maps = _equivalent_focal_chain_maps(onto)
    if len(perm_maps) <= 1 and len(focal_maps) <= 1:
        return base

    focal_coord_pairs = _focal_pairs_for_maps(r1, r2, focal_maps)
    if not focal_coord_pairs:
        return base

    # Compute baseline identity anchor alignment & anchor self-RMSD
    if m1 and m2:
        A1_id, A2_id = _paired_folded_ca(m1, m2)
    else:
        A1_id = np.asarray(r1.get("_anchor_ca", np.empty((0, 3))), dtype=np.float64)
        A2_id = np.asarray(r2.get("_anchor_ca", np.empty((0, 3))), dtype=np.float64)
    if len(A1_id) < 3 or len(A1_id) != len(A2_id):
        return base
    R_id, t_id = kabsch_transform(A1_id, A2_id)
    base_anchor_rmsd = float(np.sqrt(np.mean(np.sum((A1_id @ R_id + t_id - A2_id) ** 2, axis=-1))))
    # Physical symmetry gate: reject partner permutations that break quaternary assembly geometry
    max_sym_anchor_rmsd = max(3.0, 1.75 * base_anchor_rmsd)

    best = base
    for F1, F2 in focal_coord_pairs:
        d_id = float(np.sqrt(np.mean(np.sum((F1 @ R_id + t_id - F2) ** 2, axis=-1))))
        if d_id < best:
            best = d_id

    if not m1 or not m2 or len(perm_maps) <= 1:
        return best

    for cmap in perm_maps:
        if all(k == v for k, v in cmap.items()):
            continue
        A1, A2 = _paired_folded_ca_permuted(m1, m2, cmap)
        if len(A1) < 3:
            continue
        R, t = kabsch_transform(A1, A2)
        perm_anchor_rmsd = float(np.sqrt(np.mean(np.sum((A1 @ R + t - A2) ** 2, axis=-1))))
        if perm_anchor_rmsd > max_sym_anchor_rmsd:
            continue
        for F1, F2 in focal_coord_pairs:
            d = float(np.sqrt(np.mean(np.sum((F1 @ R + t - F2) ** 2, axis=-1))))
            if d < best:
                best = d
    return best


def pairwise_focal_rmsd_matrix(
    recs: Sequence[Dict[str, Any]],
    onto: Optional[Dict[str, Any]] = None,
    is_conf: bool = False,
    anchor_rigid_tol: float = 1.0,
) -> np.ndarray:
    """Compute (n, n) symmetric anchor-aligned focal RMSD matrix across scored records.

    For small ensembles (n <= 48), computes exact pairwise `focal_rmsd_between_symmetric`.
    For large ensembles (n > 48, e.g. M = 300..1000), pre-aligns all rigid-anchor records
    (`anchor_rmsd <= anchor_rigid_tol` against a common reference anchor core) in O(n) SVDs
    and evaluates pairwise RMSDs via vectorized BLAS matrix multiplications (including any
    physical partner/focal symmetry permutations), falling back to exact pairwise
    `focal_rmsd_between_symmetric` for flexible-anchor or variable-length outliers.
    """
    n = len(recs)
    dist = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return dist

    if n <= 48:
        for i in range(n):
            for j in range(i + 1, n):
                d = focal_rmsd_between_symmetric(recs[i], recs[j], onto=onto, is_conf=is_conf)
                dist[i, j] = dist[j, i] = d
        return dist

    # Identify reference record (highest s_focal / ranking_score with valid anchor & focal coords)
    ref_idx = max(
        range(n),
        key=lambda i: (
            1 if (float(recs[i].get("has_clash", 0.0) or 0.0) <= 0.5 and int(recs[i].get("n_clash_eff", 0) or 0) == 0) else 0,
            float(recs[i].get("s_focal", recs[i].get("ranking_score", 0.0)) or 0.0),
        ),
    )
    r_ref = recs[ref_idx]

    # Build common anchor key set & common focal key set (if map-backed)
    ref_amap = r_ref.get("_anchor_ca_map")
    common_akeys: Optional[List[Tuple[str, int]]] = None
    if isinstance(ref_amap, dict) and len(ref_amap) >= 3:
        core_keys = [k for k, v in ref_amap.items() if float(v[1]) >= 50.0]
        cand_akeys = core_keys if len(core_keys) >= 5 else list(ref_amap.keys())
        # Keep keys present in >= 90% of records that carry _anchor_ca_map
        map_recs = [r["_anchor_ca_map"] for r in recs if isinstance(r.get("_anchor_ca_map"), dict)]
        if len(map_recs) >= max(2, int(0.8 * n)):
            min_pres = max(1, int(0.9 * len(map_recs)))
            kept = [k for k in cand_akeys if sum(1 for m in map_recs if k in m) >= min_pres]
            if len(kept) >= 3:
                common_akeys = kept

    ref_fmap = r_ref.get("_focal_ca_map")
    common_fkeys: Optional[List[Tuple[str, int]]] = None
    if not is_conf and isinstance(ref_fmap, dict) and len(ref_fmap) >= 1:
        fcore = [k for k, v in ref_fmap.items() if float(v[1]) >= 50.0]
        cand_fkeys = fcore if len(fcore) >= 5 else list(ref_fmap.keys())
        fmap_recs = [r["_focal_ca_map"] for r in recs if isinstance(r.get("_focal_ca_map"), dict)]
        if len(fmap_recs) >= max(2, int(0.8 * n)):
            min_fpres = max(1, int(0.9 * len(fmap_recs)))
            fkept = [k for k in cand_fkeys if sum(1 for m in fmap_recs if k in m) >= min_fpres]
            if len(fkept) >= 1:
                common_fkeys = fkept

    def _extract_af(rec: Dict[str, Any]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if common_akeys is not None:
            am = rec.get("_anchor_ca_map")
            if not isinstance(am, dict) or not all(k in am for k in common_akeys):
                return None, None
            A = np.array([am[k][0] for k in common_akeys], dtype=np.float64)
        else:
            A = np.asarray(rec.get("_anchor_ca", np.empty((0, 3))), dtype=np.float64)
            if len(A) < 3:
                return None, None
        if is_conf:
            return A, A
        if common_fkeys is not None:
            fm = rec.get("_focal_ca_map")
            if not isinstance(fm, dict) or not all(k in fm for k in common_fkeys):
                return None, None
            F = np.array([fm[k][0] for k in common_fkeys], dtype=np.float64)
        else:
            F = np.asarray(rec.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
            if len(F) == 0:
                return None, None
        return A, F

    A_ref, F_ref = _extract_af(r_ref)
    if A_ref is None or F_ref is None or len(A_ref) < 3 or len(F_ref) == 0:
        for i in range(n):
            for j in range(i + 1, n):
                d = focal_rmsd_between_symmetric(recs[i], recs[j], onto=onto, is_conf=is_conf)
                dist[i, j] = dist[j, i] = d
        return dist

    n_a = len(A_ref)
    n_f = len(F_ref)
    fast_indices: List[int] = []
    aligned_focal: List[np.ndarray] = []
    anchor_rmsds: List[float] = []

    for i in range(n):
        Ai, Fi = _extract_af(recs[i])
        if Ai is None or Fi is None or len(Ai) != n_a or len(Fi) != n_f:
            continue
        Ri, ti = kabsch_transform(Ai, A_ref)
        a_rmsd = float(np.sqrt(np.mean(np.sum((Ai @ Ri + ti - A_ref) ** 2, axis=-1))))
        if not is_conf and a_rmsd > anchor_rigid_tol:
            continue
        fast_indices.append(i)
        aligned_focal.append(Fi @ Ri + ti)
        anchor_rmsds.append(a_rmsd)

    if len(fast_indices) < max(16, n // 2):
        for i in range(n):
            for j in range(i + 1, n):
                d = focal_rmsd_between_symmetric(recs[i], recs[j], onto=onto, is_conf=is_conf)
                dist[i, j] = dist[j, i] = d
        return dist

    m_fast = len(fast_indices)
    X = np.stack(aligned_focal, axis=0)  # (m_fast, n_f, 3)
    Z = X.reshape(m_fast, n_f * 3)
    sq = np.sum(Z * Z, axis=1)
    d2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)) / float(n_f)
    d_fast = np.sqrt(d2)
    np.fill_diagonal(d_fast, 0.0)

    # Apply physical partner & focal symmetry permutations in common reference frame if present
    if not is_conf and onto is not None:
        perm_maps = _equivalent_partner_chain_maps(onto)
        focal_maps = _equivalent_focal_chain_maps(onto)
        if len(perm_maps) > 1 or len(focal_maps) > 1:
            sym_rts: List[Tuple[np.ndarray, np.ndarray]] = [
                (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
            ]
            if len(perm_maps) > 1 and isinstance(ref_amap, dict):
                base_med = float(np.median(anchor_rmsds)) if anchor_rmsds else 0.2
                max_sym_a = max(3.0, 1.75 * base_med)
                for cmap in perm_maps:
                    if all(k == v for k, v in cmap.items()):
                        continue
                    Ap1, Ap2 = _paired_folded_ca_permuted(ref_amap, ref_amap, cmap)
                    if len(Ap1) >= 3:
                        Rs, ts = kabsch_transform(Ap1, Ap2)
                        pa_rmsd = float(np.sqrt(np.mean(np.sum((Ap1 @ Rs + ts - Ap2) ** 2, axis=-1))))
                        if pa_rmsd <= max_sym_a:
                            sym_rts.append((Rs, ts))

            # Build focal row-index permutations matching focal_maps
            focal_row_perms: List[Optional[np.ndarray]] = [None]
            if len(focal_maps) > 1:
                if common_fkeys is not None:
                    key_to_row = {k: idx for idx, k in enumerate(common_fkeys)}
                    for fmap in focal_maps:
                        if all(k == v for k, v in fmap.items()):
                            continue
                        perm_rows = [key_to_row.get((fmap.get(c, c), r), -1) for c, r in common_fkeys]
                        if all(pr >= 0 for pr in perm_rows):
                            focal_row_perms.append(np.asarray(perm_rows, dtype=np.int32))
                elif isinstance(r_ref.get("_focal_lig_map"), dict):
                    lm_ref = r_ref["_focal_lig_map"]
                    f_order = [c for c in (r_ref.get("focal_chains") or list(lm_ref.keys())) if c in lm_ref]
                    offsets: Dict[str, Tuple[int, int]] = {}
                    cur = 0
                    ok_off = True
                    for c in f_order:
                        ln = len(lm_ref[c])
                        offsets[c] = (cur, cur + ln)
                        cur += ln
                    if cur == n_f:
                        for fmap in focal_maps:
                            if all(k == v for k, v in fmap.items()):
                                continue
                            rows_l: List[int] = []
                            for c1 in f_order:
                                c2 = fmap.get(c1, c1)
                                s2, e2 = offsets.get(c2, (0, 0))
                                s1, e1 = offsets[c1]
                                if (e2 - s2) != (e1 - s1):
                                    ok_off = False
                                    break
                                rows_l.extend(range(s2, e2))
                            if ok_off and len(rows_l) == n_f:
                                focal_row_perms.append(np.asarray(rows_l, dtype=np.int32))

            for Rs, ts in sym_rts:
                is_id_rt = np.allclose(Rs, np.eye(3)) and np.allclose(ts, 0.0)
                X_rt = X if is_id_rt else (np.einsum("mfi,ij->mfj", X, Rs) + ts[None, None, :])
                for rperm in focal_row_perms:
                    if is_id_rt and rperm is None:
                        continue
                    X_sym = X[:, rperm, :] if rperm is not None else X
                    Z_rt = X_rt.reshape(m_fast, n_f * 3)
                    Z_sym = X_sym.reshape(m_fast, n_f * 3)
                    sq_rt = np.sum(Z_rt * Z_rt, axis=1)
                    sq_sym = np.sum(Z_sym * Z_sym, axis=1)
                    d2_s = np.maximum(0.0, sq_rt[:, None] + sq_sym[None, :] - 2.0 * (Z_rt @ Z_sym.T)) / float(n_f)
                    d_s = np.sqrt(d2_s)
                    d_sym_mat = np.minimum(d_s, d_s.T)
                    np.fill_diagonal(d_sym_mat, 0.0)
                    d_fast = np.minimum(d_fast, d_sym_mat)

    idx_arr = np.asarray(fast_indices, dtype=np.int32)
    dist[np.ix_(idx_arr, idx_arr)] = d_fast

    fast_set = set(fast_indices)
    outliers = [i for i in range(n) if i not in fast_set]
    for oi in outliers:
        for j in range(n):
            if oi == j:
                continue
            if j in outliers and j < oi:
                continue
            d = focal_rmsd_between_symmetric(recs[oi], recs[j], onto=onto, is_conf=is_conf)
            dist[oi, j] = dist[j, oi] = d

    return dist


def compute_focal_rg(rec: Dict[str, Any]) -> float:
    """Compute focal Radius of Gyration (A)."""
    if rec.get("focal_rg") is not None:
        return float(rec["focal_rg"])
    pts = rec.get("_focal_xyz")
    if pts is None or len(pts) < 2:
        pts = rec.get("_anchor_ca")
    if pts is None or len(pts) < 2:
        return 10.0
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=-1))))


def average_linkage_clusters(dist_mat: np.ndarray, threshold: float) -> List[List[int]]:
    """Exact UPGMA average-linkage clustering in O(n^2) vectorized sum-matrix updates."""
    n = int(dist_mat.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    clusters: List[Optional[List[int]]] = [[i] for i in range(n)]
    sum_mat = np.array(dist_mat, dtype=np.float64, copy=True)
    sizes = np.ones(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    inf_mask = np.tri(n, n, k=0, dtype=bool)  # lower triangle + diagonal masked to +inf

    n_active = n
    while n_active > 1:
        denom = sizes[:, None] * sizes[None, :]
        avg_mat = sum_mat / np.maximum(denom, 1.0)
        inactive_2d = (~active[:, None]) | (~active[None, :]) | inf_mask
        avg_mat[inactive_2d] = np.inf

        flat_idx = int(np.argmin(avg_mat))
        a, b = divmod(flat_idx, n)
        best_d = float(avg_mat[a, b])
        if not math.isfinite(best_d) or best_d > threshold:
            break

        # Merge cluster b into cluster a (a < b guaranteed by inf_mask)
        assert clusters[a] is not None and clusters[b] is not None
        clusters[a].extend(clusters[b])
        clusters[b] = None
        sum_mat[a, :] += sum_mat[b, :]
        sum_mat[:, a] = sum_mat[a, :]
        sizes[a] += sizes[b]
        active[b] = False
        n_active -= 1

    return [c for c in clusters if c is not None]


def infer_rigid_components(top_cif: Path, onto: Dict[str, Any]) -> Tuple[List[List[str]], str, float]:
    """Spectral-gap subunit graph from T0 A_ij = ipTM_ij * exp(-pAE_min_ij / 6.0)."""
    poly_ids = [p["id"] for p in onto["polymers"]]
    if len(poly_ids) < 2:
        return [[c] for c in poly_ids], ";".join(poly_ids), 0.0
    sp = Path(top_cif).with_name(Path(top_cif).stem + "_summary_confidences.json")
    if not sp.exists():
        return [[c] for c in poly_ids], ";".join(poly_ids), 0.0
    conf = json.loads(sp.read_text())
    cids = [str(c) for c in conf.get("chain_ids", onto["chain_order"])]
    c2i = {c: i for i, c in enumerate(cids)}
    cp_ip = conf.get("chain_pair_iptm") or []
    cp_pae = conf.get("chain_pair_pae_min") or []

    edges: List[Tuple[float, str, str]] = []
    for i, a in enumerate(poly_ids):
        for b in poly_ids[i + 1:]:
            if a not in c2i or b not in c2i:
                continue
            ia, ib = c2i[a], c2i[b]
            ip = float(cp_ip[ia][ib]) if (cp_ip and cp_ip[ia][ib] is not None) else 0.0
            p1 = float(cp_pae[ia][ib]) if (cp_pae and cp_pae[ia][ib] is not None) else 31.75
            p2 = float(cp_pae[ib][ia]) if (cp_pae and cp_pae[ib][ia] is not None) else 31.75
            aff = max(0.0, ip) * math.exp(-min(p1, p2) / 6.0)
            edges.append((aff, a, b))

    if len(poly_ids) == 2:
        mc = edges[0][0] if edges else 0.0
        return [[poly_ids[0]], [poly_ids[1]]], f"{poly_ids[0]};{poly_ids[1]}", mc

    vals = sorted((e[0] for e in edges), reverse=True)
    tau_gap = 0.18
    best_lgap = 0.35
    for k in range(len(vals) - 1):
        hi, lo = vals[k], vals[k + 1]
        if 0.08 <= hi <= 0.55:
            lgap = math.log((hi + 0.02) / (lo + 0.02))
            if lgap > best_lgap:
                best_lgap = lgap
                tau_gap = 0.5 * (hi + lo)

    edges.sort(key=lambda x: -x[0])
    focal_set = set(onto.get("focal_chains", []))
    partner_set = set(onto.get("partner_chains", []))
    parent = {c: c for c in poly_ids}
    n_comp = len(poly_ids)

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _is_cross_role(x: str, y: str) -> bool:
        if not focal_set or not partner_set:
            return False
        return (x in focal_set and y in partner_set) or (x in partner_set and y in focal_set)

    # Recompute spectral-gap threshold on same-role edges when >=2 same-role edges exist
    sr_vals = sorted((e[0] for e in edges if not _is_cross_role(e[1], e[2])), reverse=True)
    if len(sr_vals) >= 2:
        tau_gap = 0.18
        best_lgap = 0.35
        for k in range(len(sr_vals) - 1):
            hi, lo = sr_vals[k], sr_vals[k + 1]
            if 0.08 <= hi <= 0.55:
                lgap = math.log((hi + 0.02) / (lo + 0.02))
                if lgap > best_lgap:
                    best_lgap = lgap
                    tau_gap = 0.5 * (hi + lo)
    elif sr_vals:
        tau_gap = 0.18

    for aff, a, b in edges:
        if _is_cross_role(a, b):
            continue
        if aff < tau_gap or n_comp <= 2:
            break
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            n_comp -= 1

    groups_d: Dict[str, List[str]] = {}
    for c in poly_ids:
        groups_d.setdefault(find(c), []).append(c)
    groups = list(groups_d.values())
    comp_spec = ";".join(",".join(g) for g in groups)
    max_cross = max((aff for aff, a, b in edges if find(a) != find(b)), default=0.0)
    return groups, comp_spec, float(max_cross)


def build_chain_component_map(
    focal_ch: Sequence[str],
    partner_ch: Sequence[str],
    comp_groups: Sequence[Sequence[str]],
) -> Dict[str, int]:
    """Assign rigid component IDs preserving disconnected partner AND focal subunits.

    - Obligate partner assemblies merged in `comp_groups` (e.g. `[['A', 'B'], ['C']]`) share ID `0`,
      while focal gets `1`.
    - Disconnected partner subunits in `>= 3`-chain complexes (e.g. `[['A'], ['B'], ['C']]` where
      `A` and `B` are unbound at `T0`) receive distinct IDs `0, 1, ...` and focal gets `2, ...`,
      so `A <-> B`, `A <-> C`, and `B <-> C` priors and Gaussian refinement seeds all remain active.
    """
    fset = set(focal_ch)
    pset = set(partner_ch)
    cmap: Dict[str, int] = {}
    next_id = 0

    used_p = False
    for g in comp_groups:
        pg = [c for c in g if c in pset]
        if pg:
            for c in pg:
                cmap[c] = next_id
            next_id += 1
            used_p = True

    if not used_p and partner_ch:
        for ch in partner_ch:
            cmap[ch] = 0
        next_id = 1
    else:
        for ch in partner_ch:
            if ch not in cmap:
                cmap[ch] = 0 if next_id == 0 else next_id
                next_id = max(next_id, cmap[ch] + 1)

    if next_id == 0:
        next_id = 1

    used_f = False
    for g in comp_groups:
        fg = [c for c in g if c in fset]
        if fg:
            for c in fg:
                cmap[c] = next_id
            next_id += 1
            used_f = True
    if not used_f:
        for ch in focal_ch:
            if ch not in cmap:
                cmap[ch] = next_id
                next_id += 1
    for ch in focal_ch:
        if ch not in cmap:
            cmap[ch] = next_id
            next_id += 1
    return cmap


def build_token_grid_from_atoms(
    atoms: Sequence[Dict[str, Any]],
    onto: Dict[str, Any],
    expand_ptm_atoms: bool = True,
    model: str = "",
) -> Tuple[List[str], List[int], List[str]]:
    """Build AF3 token grid `(tok_chains, tok_res, tok_comps)` from parsed heavy atoms.

    Standard polymer residues emit 1 token per residue (`1..length`). Modified polymer
    residues (`protein`/`rna`/`dna` `modifications`, e.g. `SEP`, `TPO`, `PTR`, `ALY`,
    or non-standard mmCIF residue components) expand into per-heavy-atom tokens matching
    AF3 / OpenBind-0 / Protenix-2 / RF3 featurisation, UNLESS `expand_ptm_atoms=False`
    or `model == 'boltz2'` (which keeps modified polymer residues at 1 token per residue).
    Non-polymer ligand/cofactor chains always emit 1 token per heavy atom in mmCIF order.
    """
    do_expand_ptm = bool(expand_ptm_atoms) and (str(model or "").strip().lower() != "boltz2")
    poly_map = {p["id"]: p for p in onto.get("polymers", [])}
    atoms_by_chain: Dict[str, List[Dict[str, Any]]] = {}
    for a in atoms:
        atoms_by_chain.setdefault(a["chain"], []).append(a)

    chain_order = list(onto.get("chain_order") or [])
    if not chain_order:
        seen: Set[str] = set()
        for a in atoms:
            if a["chain"] not in seen:
                seen.add(a["chain"])
                chain_order.append(a["chain"])

    tok_chains: List[str] = []
    tok_res: List[int] = []
    tok_comps: List[str] = []

    for cid in chain_order:
        if cid in poly_map:
            p = poly_map[cid]
            ch_atoms = atoms_by_chain.get(cid, [])
            atoms_by_seq: Dict[int, List[Dict[str, Any]]] = {}
            res_comp: Dict[int, str] = {}
            for a in ch_atoms:
                sq = int(a.get("seq", 0))
                if sq > 0:
                    atoms_by_seq.setdefault(sq, []).append(a)
                    if sq not in res_comp and a.get("comp"):
                        res_comp[sq] = str(a["comp"]).upper()

            mod_map: Dict[int, str] = {}
            if isinstance(p.get("mod_map"), dict):
                for k_pos, v_code in p["mod_map"].items():
                    mod_map[int(k_pos)] = str(v_code).upper()
            elif isinstance(p.get("modifications"), list):
                for m_it in p["modifications"]:
                    if isinstance(m_it, dict) and m_it.get("position") and m_it.get("code"):
                        mod_map[int(m_it["position"])] = str(m_it["code"]).upper()

            seq_str = p.get("seq", "")
            L = max(int(p.get("length", 0)), max(res_comp.keys(), default=0))
            for r in range(1, L + 1):
                cif_comp = res_comp.get(r, "")
                decl_mod = mod_map.get(r, "")
                is_nonstd_cif = bool(
                    cif_comp
                    and len(cif_comp) >= 2
                    and cif_comp not in STANDARD_POLYMER_COMPS
                    and cif_comp != "UNK"
                )
                if (decl_mod or is_nonstd_cif) and do_expand_ptm:
                    eff_code = decl_mod or cif_comp
                    r_atoms = atoms_by_seq.get(r, [])
                    # When mmCIF has the actual modified residue heavy atoms, use exact mmCIF atom count
                    if r_atoms and (cif_comp == eff_code or not decl_mod):
                        n_rtoks = len(r_atoms)
                    else:
                        n_rtoks = ptm_heavy_atom_count(eff_code)
                    for _ in range(max(1, n_rtoks)):
                        tok_chains.append(cid)
                        tok_res.append(r)
                        tok_comps.append(eff_code)
                else:
                    tok_chains.append(cid)
                    tok_res.append(r)
                    comp = decl_mod or cif_comp or (seq_str[r - 1] if 0 <= r - 1 < len(seq_str) else "UNK")
                    tok_comps.append(comp)
        else:
            ch_atoms = atoms_by_chain.get(cid, [])
            if ch_atoms:
                for idx_a, a in enumerate(ch_atoms, start=1):
                    tok_chains.append(cid)
                    tok_res.append(idx_a)
                    tok_comps.append(a.get("comp", "LIG"))
            else:
                lig_map = {str(l["id"]): l for l in (onto.get("ligands") or []) if l.get("id")}
                l_info = lig_map.get(cid)
                n_est = (
                    _ligand_token_count_estimate(l_info.get("ccd") or (), str(l_info.get("smiles") or ""))
                    if l_info
                    else 1
                )
                l_comp = (l_info["ccd"][0] if (l_info and l_info.get("ccd")) else "LIG")
                for idx_a in range(1, max(1, n_est if l_info else 1) + 1):
                    tok_chains.append(cid)
                    tok_res.append(idx_a)
                    tok_comps.append(l_comp)
    return tok_chains, tok_res, tok_comps


def build_token_grid(
    cif_path: Path,
    onto: Dict[str, Any],
    expand_ptm_atoms: bool = True,
    model: str = "",
) -> Tuple[List[str], List[int], List[str]]:
    """Build AF3 token grid `(tok_chains, tok_res, tok_comps)` in `chain_order`."""
    atoms = parse_cif_atoms(cif_path) if (cif_path and Path(cif_path).exists()) else []
    return build_token_grid_from_atoms(atoms, onto, expand_ptm_atoms=expand_ptm_atoms, model=model)


def map_atoms_to_tokens(
    atoms: Sequence[Dict[str, Any]],
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stoichiometry-driven atom -> token map (handles standard 1-tok residues, per-atom PTMs, and ligands)."""
    ch_to_toks: Dict[str, List[int]] = {}
    ch_res_to_toks: Dict[Tuple[str, int], List[int]] = {}
    for tidx, (c, r) in enumerate(zip(tok_chains, tok_res)):
        ch_to_toks.setdefault(c, []).append(tidx)
        ch_res_to_toks.setdefault((c, int(r)), []).append(tidx)
    ch_atom_cnt: Dict[str, int] = {}
    for a in atoms:
        ch_atom_cnt[a["chain"]] = ch_atom_cnt.get(a["chain"], 0) + 1

    atom_tok = np.full(len(atoms), -1, dtype=np.int32)
    ch_seen: Dict[str, int] = {}
    res_seen: Dict[Tuple[str, int], int] = {}
    xyz = np.empty((len(atoms), 3), dtype=np.float32)
    plddt = np.empty(len(atoms), dtype=np.float32)
    for k, a in enumerate(atoms):
        c = a["chain"]
        xyz[k] = a["xyz"]
        plddt[k] = float(a.get("b", 0.0))
        tlist = ch_to_toks.get(c, [])
        if not tlist:
            continue
        loc = ch_seen.get(c, 0)
        ch_seen[c] = loc + 1
        if len(tlist) == ch_atom_cnt[c]:
            atom_tok[k] = tlist[loc]
        else:
            r_key = (c, int(a["seq"]))
            rtoks = ch_res_to_toks.get(r_key)
            if rtoks:
                if len(rtoks) == 1:
                    atom_tok[k] = rtoks[0]
                else:
                    rloc = res_seen.get(r_key, 0)
                    res_seen[r_key] = rloc + 1
                    atom_tok[k] = rtoks[min(rloc, len(rtoks) - 1)]
            else:
                atom_tok[k] = tlist[min(loc, len(tlist) - 1)]
    return xyz, plddt, atom_tok


def compute_token_rep_xyz(
    atoms: Sequence[Dict[str, Any]],
    atom_tok: np.ndarray,
    n_tok: int,
) -> np.ndarray:
    """AF3 distogram representative-atom coordinates per token (CB > C4' > C2 > CA > first)."""
    prio = {"CB": 4, "C4'": 3, "C2": 2, "CA": 1}
    best_p = np.full(n_tok, -1, dtype=np.int32)
    rep = np.full((n_tok, 3), np.nan, dtype=np.float32)
    for k, a in enumerate(atoms):
        ti = int(atom_tok[k])
        if ti < 0 or ti >= n_tok:
            continue
        p = prio.get(a.get("name", ""), 0)
        if p > best_p[ti]:
            best_p[ti] = p
            rep[ti] = a["xyz"]
    return rep


def compute_token_plddt(
    atoms: Sequence[Dict[str, Any]],
    atom_tok: np.ndarray,
    n_tok: int,
) -> np.ndarray:
    """Mean heavy-atom pLDDT per token."""
    sums = np.zeros(n_tok, dtype=np.float64)
    cnts = np.zeros(n_tok, dtype=np.int32)
    for k, a in enumerate(atoms):
        ti = int(atom_tok[k])
        if 0 <= ti < n_tok:
            sums[ti] += float(a.get("b", 0.0))
            cnts[ti] += 1
    out = np.zeros(n_tok, dtype=np.float32)
    mask = cnts > 0
    out[mask] = (sums[mask] / cnts[mask]).astype(np.float32)
    return out


def _fibonacci_sphere(n_points: int = 64) -> np.ndarray:
    """Generate quasi-uniform points on the unit sphere (Fibonacci lattice)."""
    i = np.arange(n_points, dtype=np.float64)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (i + 0.5) / n_points
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * i
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=-1)


def compute_relative_sasa(
    atoms: Sequence[Dict[str, Any]],
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    tok_comps: Optional[Sequence[str]] = None,
    polymer_chains: Optional[Set[str]] = None,
    focal_chains: Optional[Set[str]] = None,
    probe_radius: float = 1.4,
    n_sphere: int = 64,
) -> np.ndarray:
    """Compute per-token relative SASA in [0, 1] using Shrake-Rupley on heavy atoms.

    Non-polymer (ligand/cofactor) tokens receive 1.0. When `focal_chains` is provided,
    polymer heavy atoms are grouped into two role assemblies (`focal_assembly` vs
    `partner_assembly`) so obligate multi-subunit partner cores are accurately buried,
    exposed quaternary grooves stay exposed, and a docked focal binder/ligand at T0
    never artificially buries its own receptor pocket.
    """
    n_tok = len(tok_chains)
    rel_sasa = np.ones(n_tok, dtype=np.float32)
    if not atoms or n_tok == 0:
        return rel_sasa

    xyz, _, atom_tok = map_atoms_to_tokens(atoms, tok_chains, tok_res)
    sphere = _fibonacci_sphere(n_sphere)
    # Group heavy atoms by role assembly (focal vs partner) when focal_chains is provided,
    # otherwise fall back to per-chain isolation.
    chain_atoms: Dict[str, List[int]] = {}
    for k, a in enumerate(atoms):
        c = a["chain"]
        if polymer_chains is None or c in polymer_chains:
            grp_ok = (
                a.get("group", "ATOM") in ("ATOM", "HETATM")
                if (polymer_chains is not None and c in polymer_chains)
                else a.get("group", "ATOM") == "ATOM"
            )
            if grp_ok:
                if focal_chains is not None:
                    grp = "focal" if c in focal_chains else "partner"
                else:
                    grp = c
                chain_atoms.setdefault(grp, []).append(k)

    tok_asa = np.zeros(n_tok, dtype=np.float64)
    tok_seen = np.zeros(n_tok, dtype=bool)

    for _, idxs in chain_atoms.items():
        if not idxs:
            continue
        arr = np.asarray(idxs, dtype=np.int32)
        c_xyz = xyz[arr].astype(np.float64)
        c_rad = np.array(
            [VDW_RADII.get(atoms[k].get("elem", "C").upper(), 1.70) + probe_radius for k in idxs],
            dtype=np.float64,
        )
        m = len(idxs)
        # Precompute neighbor pairs within (r_i + r_j)
        max_r = float(c_rad.max())
        cut2 = (2.0 * max_r) ** 2
        for a_i in range(m):
            pos_i = c_xyz[a_i]
            r_i = c_rad[a_i]
            diff = c_xyz - pos_i
            d2 = np.sum(diff * diff, axis=-1)
            nbrs = np.where((d2 > 1e-6) & (d2 <= cut2))[0]
            if nbrs.size == 0:
                exposed_frac = 1.0
            else:
                # Filter strictly by (r_i + r_j)^2
                r_sum = r_i + c_rad[nbrs]
                nbrs = nbrs[d2[nbrs] < r_sum * r_sum]
                if nbrs.size == 0:
                    exposed_frac = 1.0
                else:
                    pts = pos_i[None, :] + r_i * sphere  # [S, 3]
                    n_xyz = c_xyz[nbrs]                  # [M, 3]
                    n_r2 = (c_rad[nbrs] ** 2)[None, :]   # [1, M]
                    pd2 = np.sum((pts[:, None, :] - n_xyz[None, :, :]) ** 2, axis=-1)
                    occluded = np.any(pd2 < n_r2, axis=-1)
                    exposed_frac = float(np.mean(~occluded))
            asa = exposed_frac * 4.0 * math.pi * (r_i * r_i)
            ti = int(atom_tok[idxs[a_i]])
            if 0 <= ti < n_tok:
                tok_asa[ti] += asa
                tok_seen[ti] = True

    res_tok_groups: Dict[Tuple[str, int], List[int]] = {}
    for ti in range(n_tok):
        if polymer_chains is None or tok_chains[ti] in polymer_chains:
            res_tok_groups.setdefault((tok_chains[ti], int(tok_res[ti])), []).append(ti)

    for ti in range(n_tok):
        if not tok_seen[ti]:
            continue
        comp = tok_comps[ti].upper() if tok_comps and ti < len(tok_comps) else "ALA"
        max_asa = MAX_ASA_TIEN.get(comp, 180.0)
        rtoks = res_tok_groups.get((tok_chains[ti], int(tok_res[ti])))
        if rtoks and len(rtoks) > 1:
            # Multi-token atomized PTM residue: normalize total residue SASA by residue MAX_ASA
            res_asa = float(sum(tok_asa[t] for t in rtoks))
            res_rel = float(np.clip(res_asa / max_asa, 0.0, 1.0))
            atom_rel = float(np.clip(tok_asa[ti] / max(20.0, max_asa / float(len(rtoks))), 0.0, 1.0))
            rel_sasa[ti] = float(np.clip(max(res_rel, 0.5 * res_rel + 0.5 * atom_rel), 0.0, 1.0))
        else:
            rel_sasa[ti] = float(np.clip(tok_asa[ti] / max_asa, 0.0, 1.0))
    return rel_sasa


def compute_msa_conservation(job_path: Path, onto: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Compute per-residue Shannon-entropy conservation in [0, 1] from unpairedMsa."""
    data = json.loads(Path(job_path).read_text())
    cons_map: Dict[str, np.ndarray] = {}
    chain_idx = 0
    for entry in data.get("sequences", []):
        if "protein" in entry:
            p = entry["protein"]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            seq = p.get("sequence", "")
            L = len(seq)
            msa = p.get("unpairedMsa", "") or ""
            aligned: List[str] = []
            if msa:
                cur: List[str] = []
                for ln in msa.splitlines():
                    if ln.startswith(">"):
                        if cur:
                            s_clean = "".join(c for c in "".join(cur) if not c.islower())
                            if len(s_clean) == L:
                                aligned.append(s_clean)
                            cur = []
                        if len(aligned) >= 256:
                            break
                    else:
                        cur.append(ln.strip())
                if cur and len(aligned) < 256:
                    s_clean = "".join(c for c in "".join(cur) if not c.islower())
                    if len(s_clean) == L:
                        aligned.append(s_clean)
            if len(aligned) >= 2 and L > 0:
                cons = np.zeros(L, dtype=np.float32)
                log20 = math.log(20.0)
                for pos in range(L):
                    col = [s[pos] for s in aligned if s[pos] not in ("-", "X", "U", "B", "Z", "O")]
                    if not col:
                        continue
                    cnt = Counter(col)
                    tot = float(len(col))
                    ent = -sum((v / tot) * math.log(v / tot) for v in cnt.values())
                    occ = len(col) / float(len(aligned))
                    cons[pos] = float(np.clip((1.0 - ent / log20) * occ, 0.0, 1.0))
            else:
                cons = np.full(L, 0.5, dtype=np.float32)
            for _ in ids:
                sid = seq_asym_id(chain_idx)
                cons_map[sid] = cons.copy()
                chain_idx += 1
        elif "rna" in entry or "dna" in entry:
            kind = "rna" if "rna" in entry else "dna"
            ids = entry[kind]["id"]
            ids = ids if isinstance(ids, list) else [ids]
            L = len(entry[kind].get("sequence", ""))
            for _ in ids:
                sid = seq_asym_id(chain_idx)
                cons_map[sid] = np.full(L, 0.5, dtype=np.float32)
                chain_idx += 1
        elif "ligand" in entry:
            ids = entry["ligand"]["id"]
            ids = ids if isinstance(ids, list) else [ids]
            chain_idx += len(ids)
    return cons_map


def extract_exact2d_pairs(
    cif_path: Path,
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    chain_comp: Dict[str, int],
    cutoff: float = 5.0,
) -> Set[Tuple[int, int]]:
    """Extract cross-component contacting token pairs within heavy-atom cutoff (A) across all component pairs."""
    atoms = parse_cif_atoms(cif_path)
    xyz, _, atom_tok = map_atoms_to_tokens(atoms, tok_chains, tok_res)
    tok_comp = np.array([chain_comp.get(c, 0) for c in tok_chains], dtype=np.int32)
    valid = np.where(atom_tok >= 0)[0]
    if valid.size == 0:
        return set()
    v_comps = tok_comp[atom_tok[valid]]
    comp_ids = sorted(set(v_comps.tolist()))
    if len(comp_ids) < 2:
        return set()

    pairs: Set[Tuple[int, int]] = set()
    c2 = float(cutoff * cutoff)
    xyz64 = xyz.astype(np.float64, copy=False)
    by_comp = {cid: valid[v_comps == cid] for cid in comp_ids}
    for idx_a, ca in enumerate(comp_ids):
        a_idx = by_comp[ca]
        if a_idx.size == 0:
            continue
        ax_all = xyz64[a_idx]
        for cb in comp_ids[idx_a + 1 :]:
            b_idx = by_comp[cb]
            if b_idx.size == 0:
                continue
            bx_all = xyz64[b_idx]
            # Fast AABB bounding-box prefilter before BLAS distance evaluation
            b_lo = bx_all.min(axis=0) - cutoff
            b_hi = bx_all.max(axis=0) + cutoff
            a_keep = np.all((ax_all >= b_lo) & (ax_all <= b_hi), axis=1)
            if not np.any(a_keep):
                continue
            a_sub = a_idx[a_keep]
            ax = ax_all[a_keep]
            a_lo = ax.min(axis=0) - cutoff
            a_hi = ax.max(axis=0) + cutoff
            b_keep = np.all((bx_all >= a_lo) & (bx_all <= a_hi), axis=1)
            if not np.any(b_keep):
                continue
            b_sub = b_idx[b_keep]
            bx = bx_all[b_keep]
            bx_sq = np.sum(bx * bx, axis=1)
            for s0 in range(0, len(a_sub), 1024):
                ac = ax[s0 : s0 + 1024]
                ac_idx = a_sub[s0 : s0 + 1024]
                d2 = np.maximum(0.0, np.sum(ac * ac, axis=1)[:, None] + bx_sq[None, :] - 2.0 * (ac @ bx.T))
                hf, hp = np.where(d2 <= c2)
                for fi, pi in zip(hf.tolist(), hp.tolist()):
                    ti = int(atom_tok[ac_idx[fi]])
                    tj = int(atom_tok[b_sub[pi]])
                    if ti != tj and abs(ti - tj) > 4:
                        pairs.add((ti, tj) if ti < tj else (tj, ti))
    return pairs


def build_smooth_gaussian_bias(
    cif_path: Path,
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    chain_comp: Dict[str, int],
    peak: float = 3.0,
    d0: float = 3.0,
    dmax: float = 8.0,
    sigma: float = 1.8,
    drep_max: float = 8.5,
) -> Tuple[np.ndarray, int, int]:
    """Smooth gentle +3.0 Gaussian seed bias across all distinct rigid components (`tok_comp[i] != tok_comp[j]`)."""
    peak = float(np.clip(peak, 0.0, 3.5))
    n = len(tok_chains)
    mat = np.zeros((n, n), dtype=np.float32)
    atoms = parse_cif_atoms(cif_path)
    xyz, _, atom_tok = map_atoms_to_tokens(atoms, tok_chains, tok_res)
    rep_xyz = compute_token_rep_xyz(atoms, atom_tok, n)
    tok_comp = np.array([chain_comp.get(c, 0) for c in tok_chains], dtype=np.int32)
    valid = np.where(atom_tok >= 0)[0]
    if valid.size == 0:
        return mat, 0, 0
    v_comps = tok_comp[atom_tok[valid]]
    comp_ids = sorted(set(v_comps.tolist()))
    if len(comp_ids) < 2:
        return mat, 0, 0

    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    dm2 = float(dmax * dmax)
    drep2 = float(drep_max * drep_max)
    xyz64 = xyz.astype(np.float64, copy=False)
    by_comp = {cid: valid[v_comps == cid] for cid in comp_ids}

    for idx_a, ca in enumerate(comp_ids):
        a_idx = by_comp[ca]
        if a_idx.size == 0:
            continue
        ax_all = xyz64[a_idx]
        for cb in comp_ids[idx_a + 1 :]:
            b_idx = by_comp[cb]
            if b_idx.size == 0:
                continue
            bx_all = xyz64[b_idx]
            b_lo = bx_all.min(axis=0) - dmax
            b_hi = bx_all.max(axis=0) + dmax
            a_keep = np.all((ax_all >= b_lo) & (ax_all <= b_hi), axis=1)
            if not np.any(a_keep):
                continue
            a_sub = a_idx[a_keep]
            ax = ax_all[a_keep]
            a_lo = ax.min(axis=0) - dmax
            a_hi = ax.max(axis=0) + dmax
            b_keep = np.all((bx_all >= a_lo) & (bx_all <= a_hi), axis=1)
            if not np.any(b_keep):
                continue
            b_sub = b_idx[b_keep]
            bx = bx_all[b_keep]
            bx_sq = np.sum(bx * bx, axis=1)
            for s0 in range(0, len(a_sub), 1024):
                ac = ax[s0 : s0 + 1024]
                ac_idx = a_sub[s0 : s0 + 1024]
                d2 = np.maximum(0.0, np.sum(ac * ac, axis=1)[:, None] + bx_sq[None, :] - 2.0 * (ac @ bx.T))
                hf, hp = np.where(d2 <= dm2)
                for fi, pi in zip(hf.tolist(), hp.tolist()):
                    ti = int(atom_tok[ac_idx[fi]])
                    tj = int(atom_tok[b_sub[pi]])
                    if tok_comp[ti] == tok_comp[tj] or abs(ti - tj) <= 4:
                        continue
                    ri, rj = rep_xyz[ti], rep_xyz[tj]
                    if not (np.isfinite(ri[0]) and np.isfinite(rj[0])):
                        continue
                    if float(np.sum((ri - rj) ** 2)) > drep2:
                        continue
                    d = math.sqrt(float(d2[fi, pi]))
                    dd = max(0.0, d - d0)
                    w = float(peak * math.exp(-(dd * dd) * inv_2sig2))
                    if w > mat[ti, tj]:
                        mat[ti, tj] = mat[tj, ti] = w
    idx = np.arange(n)
    mat[np.abs(idx[:, None] - idx[None, :]) <= 4] = 0.0
    n_pos = int(np.sum(np.triu(mat, k=1) > 0.0))
    n_pos_03 = int(np.sum(np.triu(mat, k=1) > 0.3))
    return mat, n_pos, n_pos_03


def write_fp16_matrix(mat: np.ndarray, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(mat, dtype=np.float16)
    arr.tofile(path)
    return path


def read_fp16_matrix(path: Path, n: int) -> np.ndarray:
    arr = np.fromfile(Path(path), dtype=np.float16)
    return arr.reshape((n, n)).astype(np.float32)


def contact_jaccard(pa: Set[Tuple[int, int]], pb: Set[Tuple[int, int]]) -> float:
    if not pa and not pb:
        return 1.0
    u = len(pa | pb)
    return (len(pa & pb) / u) if u > 0 else 1.0


def compress_residue_list(residues: Iterable[Tuple[str, int]], gap_merge: int = 1) -> str:
    """Compress [(chain, res), ...] into compact string e.g. 'A:244-255,743-748'."""
    by_ch: Dict[str, List[int]] = {}
    for ch, r in residues:
        by_ch.setdefault(ch, []).append(int(r))
    parts: List[str] = []
    for ch in sorted(by_ch):
        rs = sorted(set(by_ch[ch]))
        if not rs:
            continue
        spans: List[str] = []
        s = e = rs[0]
        for r in rs[1:]:
            if r <= e + gap_merge:
                e = r
            else:
                spans.append(f"{s}-{e}" if e > s else f"{s}")
                s = e = r
        spans.append(f"{s}-{e}" if e > s else f"{s}")
        parts.append(f"{ch}:{','.join(spans)}")
    return ";".join(parts)


def compress_contact_pairs(
    pairs: Iterable[Tuple[int, int]],
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    focal_chains: Sequence[str],
    max_groups: int = 4,
) -> List[str]:
    """Compress cross-interface token pairs into compact strings like ['B:*↔A:244-255']."""
    fset = set(focal_chains)
    by_pair_ch: Dict[Tuple[str, str], Tuple[Set[int], Set[int]]] = {}
    for i, j in pairs:
        ci, cj = tok_chains[i], tok_chains[j]
        ri, rj = tok_res[i], tok_res[j]
        if ci in fset and cj not in fset:
            key = (ci, cj)
            f_r, p_r = ri, rj
        elif cj in fset and ci not in fset:
            key = (cj, ci)
            f_r, p_r = rj, ri
        else:
            key = (ci, cj) if ci <= cj else (cj, ci)
            f_r, p_r = (ri, rj) if ci <= cj else (rj, ri)
        if key not in by_pair_ch:
            by_pair_ch[key] = (set(), set())
        by_pair_ch[key][0].add(f_r)
        by_pair_ch[key][1].add(p_r)

    out: List[str] = []
    # Sort by partner residue count descending
    for (fc, pc), (f_rs, p_rs) in sorted(
        by_pair_ch.items(), key=lambda kv: len(kv[1][1]), reverse=True
    )[:max_groups]:
        f_txt = f"{fc}:*" if len(f_rs) > 4 else compress_residue_list([(fc, r) for r in f_rs])
        p_txt = compress_residue_list([(pc, r) for r in p_rs], gap_merge=2)
        out.append(f"{f_txt}↔{p_txt}")
    return out


def make_shallow_msa_job(job_path: Path, out_dir: Path, max_seqs: int = 64) -> Path:
    """Create a shallow-MSA copy of an AF3 JSON job."""
    data = json.loads(Path(job_path).read_text())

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
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{Path(job_path).stem}_msa{max_seqs}.json"
    dst.write_text(json.dumps(data))
    return dst
