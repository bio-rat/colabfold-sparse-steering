"""Deterministic biophysical scoring: Dunbrack ipSAE, Kim LIS/iLIS, pDockQ/pDockQ2 & PoseBusters-Lite.

Pure-NumPy, zero-dependency (stdlib + NumPy + `.geometry`) interface physics and
geometry vetting module for AlphaFold3-tier biomolecular structure predictions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .geometry import (
    build_token_grid_from_atoms as _geom_build_token_grid_from_atoms,
    compute_token_plddt,
    compute_token_rep_xyz,
    map_atoms_to_tokens,
    parse_cif_atoms,
)

# 26 deterministic unit-sphere directions (6 faces + 12 edges + 8 corners of a 3x3x3 grid)
def _build_26_unit_directions() -> np.ndarray:
    dirs: List[List[float]] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                v = np.array([float(dx), float(dy), float(dz)], dtype=np.float64)
                v /= np.linalg.norm(v)
                dirs.append(v.tolist())
    return np.asarray(dirs, dtype=np.float64)


_DIRS_26: np.ndarray = _build_26_unit_directions()

# Common 2-letter chemical elements for PDB element fallback
_TWO_LETTER_ELEMS: Set[str] = {
    "CL", "BR", "FE", "MG", "ZN", "CA", "MN", "CU", "NI", "CO",
    "SE", "NA", "AL", "SI", "LI", "BE", "HG", "CD", "PT", "AU",
}

_BACKBONE_ATOMS: Set[str] = {
    "N", "CA", "C", "O",
    "P", "O5'", "C5'", "C4'", "C3'", "O3'", "O4'", "C1'", "C2'",
}
_POLAR_PINCH_ELEMS: Set[str] = {"N", "O", "S"}
_REP_ATOM_PRIO: Dict[str, int] = {"CB": 4, "C4'": 3, "C2": 2, "CA": 1}
PHYSICS_CACHE_VERSION: int = 2

_CANONICAL_RINGS: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TYR": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TRP": (
        ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"),
        ("CG", "CD1", "NE1", "CE2", "CD2"),
    ),
    "HIS": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "PRO": (("N", "CA", "CB", "CG", "CD"),),
    "A": (("N1", "C2", "N3", "C4", "C5", "C6"), ("C4", "C5", "N7", "C8", "N9")),
    "DA": (("N1", "C2", "N3", "C4", "C5", "C6"), ("C4", "C5", "N7", "C8", "N9")),
    "G": (("N1", "C2", "N3", "C4", "C5", "C6"), ("C4", "C5", "N7", "C8", "N9")),
    "DG": (("N1", "C2", "N3", "C4", "C5", "C6"), ("C4", "C5", "N7", "C8", "N9")),
    "C": (("N1", "C2", "N3", "C4", "C5", "C6"),),
    "DC": (("N1", "C2", "N3", "C4", "C5", "C6"),),
    "U": (("N1", "C2", "N3", "C4", "C5", "C6"),),
    "T": (("N1", "C2", "N3", "C4", "C5", "C6"),),
    "DT": (("N1", "C2", "N3", "C4", "C5", "C6"),),
}


def _atom_elem(a: Dict[str, Any]) -> str:
    raw = str(a.get("elem", "") or "").strip().upper()
    if raw:
        return raw
    cleaned = "".join(ch for ch in str(a.get("name", "") or "") if ch.isalpha()).upper()
    if len(cleaned) >= 2 and cleaned[:2] in _TWO_LETTER_ELEMS:
        return cleaned[:2]
    return cleaned[0] if cleaned else ""


def parse_pdb_atoms(pdb_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Fast minimal PDB heavy-atom parser producing the same schema as `parse_cif_atoms`."""
    atoms: List[Dict[str, Any]] = []
    with Path(pdb_path).open() as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec not in ("ATOM", "HETATM"):
                continue
            if len(line) < 54:
                continue
            aname = line[12:16].strip()
            comp = line[17:20].strip().upper()
            chain = line[21:22].strip() or "A"
            seq_s = line[22:26].strip()
            seq = int(seq_s) if seq_s.lstrip("-").isdigit() else 0
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            b = 0.0
            if len(line) >= 66:
                try:
                    b = float(line[60:66])
                except ValueError:
                    b = 0.0
            elem = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not elem:
                cleaned = "".join(ch for ch in aname if ch.isalpha()).upper()
                if len(cleaned) >= 2 and cleaned[:2] in _TWO_LETTER_ELEMS:
                    elem = cleaned[:2]
                elif cleaned:
                    elem = cleaned[0]
            if elem in ("H", "D"):
                continue
            atoms.append({
                "group": rec,
                "chain": chain,
                "seq": seq,
                "comp": comp,
                "name": aname,
                "elem": elem,
                "xyz": (x, y, z),
                "b": b,
            })
    return atoms


def parse_atoms_any(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Parse heavy atoms from either mmCIF (`.cif`/`.mmcif`) or PDB (`.pdb`/`.ent`)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".cif", ".mmcif"):
        return parse_cif_atoms(p)
    if suf in (".pdb", ".ent"):
        return parse_pdb_atoms(p)
    # Content sniff fallback for non-standard extensions
    with p.open() as fh:
        for _ in range(40):
            ln = fh.readline()
            if not ln:
                break
            s = ln.strip()
            if s.startswith("data_") or s.startswith("_atom_site."):
                return parse_cif_atoms(p)
            if s.startswith("ATOM  ") or s.startswith("HETATM"):
                return parse_pdb_atoms(p)
    return parse_cif_atoms(p)


def build_token_grid_from_atoms(
    atoms: Sequence[Dict[str, Any]],
    onto: Dict[str, Any],
    expand_ptm_atoms: bool = True,
    model: str = "",
) -> Tuple[List[str], List[int], List[str]]:
    """Build PTM-aware AF3 token grid from pre-parsed atoms (works for both mmCIF and PDB)."""
    return _geom_build_token_grid_from_atoms(
        atoms, onto, expand_ptm_atoms=expand_ptm_atoms, model=model
    )


def extract_contacts_from_atoms(
    atoms: Sequence[Dict[str, Any]],
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    chain_comp: Dict[str, int],
    cutoff: float = 5.0,
) -> Set[Tuple[int, int]]:
    """Extract normalized cross-component contacting token pairs within `cutoff` (A) across all components."""
    if not atoms or not tok_chains:
        return set()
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
                    if ti != tj:
                        pairs.add((ti, tj) if ti < tj else (tj, ti))
    return pairs


# ---------------------------------------------------------------------------
# 1. Dunbrack ipSAE (v4 MIT formulation), Kim LIS/iLIS, pDockQ & pDockQ2
# ---------------------------------------------------------------------------
def calc_d0(L: float, pair_type: str = "protein") -> float:
    """Dunbrack 2025 / Yang-Skolnick length-dependent d0 scaling factor."""
    min_val = 2.0 if pair_type == "nucleic_acid" else 1.0
    L_val = float(L)
    if L_val > 27.0:
        return float(max(min_val, 1.24 * ((L_val - 15.0) ** (1.0 / 3.0)) - 1.8))
    return float(min_val)


def calc_d0_array(L_arr: Union[np.ndarray, Sequence[float]], pair_type: str = "protein") -> np.ndarray:
    """Vectorized d0 calculation matching `calc_d0` element-wise."""
    min_val = 2.0 if pair_type == "nucleic_acid" else 1.0
    arr = np.asarray(L_arr, dtype=np.float64)
    L = np.maximum(26.0, arr)
    d0 = 1.24 * np.power(L - 15.0, 1.0 / 3.0) - 1.8
    return np.where(arr > 27.0, np.maximum(min_val, d0), min_val)


def ptm_func(
    x: Union[float, np.ndarray],
    d0: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """TM-score kernel 1 / (1 + (x / d0)^2)."""
    return 1.0 / (1.0 + (x / d0) ** 2.0)


def _pdockq_sigmoid(mean_if_plddt: float, n_contacts: int) -> float:
    """Bryant et al. (2022) pDockQ sigmoid from interface pLDDT ([0, 100]) and contact count."""
    if n_contacts <= 0 or mean_if_plddt <= 0.0:
        return 0.0
    x = float(mean_if_plddt) * math.log10(float(n_contacts))
    val = 0.724 / (1.0 + math.exp(-0.052 * (x - 152.611))) + 0.018
    return float(np.clip(val, 0.0, 1.0))


def _pdockq2_sigmoid(mean_if_plddt: float, mean_ptm_pae: float, n_contacts: int) -> float:
    """Zhu et al. (2023) pDockQ2 sigmoid from interface pLDDT ([0, 100]) and mean ptm(PAE, 10)."""
    if n_contacts <= 0 or mean_if_plddt <= 0.0:
        return 0.0
    x = float(mean_if_plddt) * float(mean_ptm_pae)
    val = 1.31 / (1.0 + math.exp(-0.075 * (x - 84.733))) + 0.005
    return float(np.clip(val, 0.0, 1.0))


def _normalize_plddt_100(arr: np.ndarray) -> np.ndarray:
    """Ensure pLDDT values are on the [0, 100] scale (auto-scales [0, 1] inputs)."""
    a = np.asarray(arr, dtype=np.float64)
    finite = a[np.isfinite(a)]
    if finite.size > 0 and float(np.max(finite)) <= 1.0 and float(np.max(finite)) > 0.0:
        return a * 100.0
    return a


def _collapse_multi_atom_tokens(
    pae: np.ndarray,
    token_chains: Sequence[str],
    token_res: Optional[Sequence[int]],
    rep_xyz: Optional[np.ndarray],
    plddt: Optional[np.ndarray],
) -> Tuple[np.ndarray, List[str], Optional[np.ndarray], Optional[np.ndarray]]:
    """Collapse multi-atom residue/ligand tokens sharing (chain, res) to one representative token."""
    n = pae.shape[0]
    chains_list = [str(c) for c in token_chains]
    if token_res is None or len(token_res) != n:
        return pae, chains_list, rep_xyz, plddt

    key_to_idx: Dict[Tuple[str, int], int] = {}
    groups: List[List[int]] = []
    out_chains: List[str] = []
    for i, (c, r) in enumerate(zip(chains_list, token_res)):
        key = (c, int(r))
        gi = key_to_idx.get(key)
        if gi is None:
            key_to_idx[key] = len(groups)
            groups.append([i])
            out_chains.append(c)
        else:
            groups[gi].append(i)

    m = len(groups)
    if m == n:
        return pae, chains_list, rep_xyz, plddt

    # Collapse rows by min, then columns by min -> exact min PAE across atom groups
    pae_row = np.empty((m, n), dtype=np.float64)
    for gi, idxs in enumerate(groups):
        if len(idxs) == 1:
            pae_row[gi] = pae[idxs[0]]
        else:
            pae_row[gi] = np.min(pae[idxs], axis=0)
    pae_c = np.empty((m, m), dtype=np.float64)
    for gj, idxs in enumerate(groups):
        if len(idxs) == 1:
            pae_c[:, gj] = pae_row[:, idxs[0]]
        else:
            pae_c[:, gj] = np.min(pae_row[:, idxs], axis=1)

    rep_c: Optional[np.ndarray] = None
    if rep_xyz is not None and len(rep_xyz) == n:
        rep_arr = np.asarray(rep_xyz, dtype=np.float64)
        rep_c = np.full((m, 3), np.nan, dtype=np.float64)
        for gi, idxs in enumerate(groups):
            pts = rep_arr[idxs]
            ok = np.all(np.isfinite(pts), axis=-1)
            if np.any(ok):
                rep_c[gi] = np.mean(pts[ok], axis=0)

    plddt_c: Optional[np.ndarray] = None
    if plddt is not None and len(plddt) == n:
        pld_arr = np.asarray(plddt, dtype=np.float64)
        plddt_c = np.zeros(m, dtype=np.float64)
        for gi, idxs in enumerate(groups):
            vals = pld_arr[idxs]
            ok = np.isfinite(vals)
            if np.any(ok):
                plddt_c[gi] = float(np.mean(vals[ok]))

    return pae_c, out_chains, rep_c, plddt_c


def _ipsae_between_masks(
    pae: np.ndarray,
    in_A: np.ndarray,
    in_B: np.ndarray,
    pair_type: str,
    pae_cutoff: float,
) -> Tuple[float, float, float, float]:
    """Compute (ipsae_max, ipsae_min, ipsae_d0dom, ipsae_d0chn) between boolean masks A and B."""
    idx_A = np.where(in_A)[0]
    idx_B = np.where(in_B)[0]
    if idx_A.size == 0 or idx_B.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    sub_ab = pae[np.ix_(idx_A, idx_B)]
    sub_ba = pae[np.ix_(idx_B, idx_A)]
    val_ab = sub_ab < pae_cutoff
    val_ba = sub_ba < pae_cutoff

    n0chn = int(idx_A.size + idx_B.size)
    d0chn = calc_d0(n0chn, pair_type)

    def _dir_scores(sub: np.ndarray, valid: np.ndarray) -> Tuple[float, float, float]:
        n0res = np.sum(valid, axis=1)
        if not np.any(n0res > 0):
            return 0.0, 0.0, 0.0
        d0res = calc_d0_array(n0res, pair_type)
        # n0dom = unique source residues with valid pair + unique target residues with valid pair
        n0dom = int(np.sum(n0res > 0) + np.sum(np.any(valid, axis=0)))
        d0dom = calc_d0(n0dom, pair_type)

        # Row-wise mean over valid entries (vectorized)
        ptm_res = np.where(valid, ptm_func(sub, d0res[:, None]), 0.0)
        ptm_dom = np.where(valid, ptm_func(sub, d0dom), 0.0)
        ptm_chn = np.where(valid, ptm_func(sub, d0chn), 0.0)

        denom = np.maximum(1, n0res)
        byres_res = np.where(n0res > 0, np.sum(ptm_res, axis=1) / denom, 0.0)
        byres_dom = np.where(n0res > 0, np.sum(ptm_dom, axis=1) / denom, 0.0)
        byres_chn = np.where(n0res > 0, np.sum(ptm_chn, axis=1) / denom, 0.0)
        return float(np.max(byres_res)), float(np.max(byres_dom)), float(np.max(byres_chn))

    r_ab, dom_ab, chn_ab = _dir_scores(sub_ab, val_ab)
    r_ba, dom_ba, chn_ba = _dir_scores(sub_ba, val_ba)

    return (
        max(r_ab, r_ba),
        min(r_ab, r_ba),
        max(dom_ab, dom_ba),
        max(chn_ab, chn_ba),
    )


def compute_ipsae_and_lis(
    pae_matrix: np.ndarray,
    token_chains: Sequence[str],
    token_res: Optional[Sequence[int]] = None,
    focal_chains: Sequence[str] = (),
    partner_chains: Sequence[str] = (),
    rep_xyz: Optional[np.ndarray] = None,
    plddt: Optional[np.ndarray] = None,
    has_nucleic: bool = False,
    pae_cutoff: float = 10.0,
    dist_cutoff: float = 10.0,
) -> Dict[str, Any]:
    """Compute Dunbrack ipSAE (v4), Kim LIS/LIA/cLIS/cLIA/iLIS, pDockQ & pDockQ2 from 2D PAE."""
    zero_out: Dict[str, Any] = {
        "ipsae": 0.0,
        "ipsae_min": 0.0,
        "ipsae_d0dom": 0.0,
        "ipsae_d0chn": 0.0,
        "lis": 0.0,
        "lia": 0,
        "clis": 0.0,
        "clia": 0,
        "ilis": 0.0,
        "pdockq": 0.0,
        "pdockq2": 0.0,
        "pae_source": "full_2d",
    }
    pae_raw = np.asarray(pae_matrix, dtype=np.float64)
    if pae_raw.ndim != 2 or pae_raw.shape[0] == 0 or pae_raw.shape[0] != pae_raw.shape[1]:
        return zero_out
    n_tok = pae_raw.shape[0]
    if len(token_chains) != n_tok:
        return zero_out

    # Replace any non-finite entries with AF3 max PAE (31.75 A)
    pae_clean = np.where(np.isfinite(pae_raw), pae_raw, 31.75)

    pae, ch_list, rep_c, plddt_c = _collapse_multi_atom_tokens(
        pae_clean, token_chains, token_res, rep_xyz, plddt
    )
    uniq_chains = list(dict.fromkeys(ch_list))
    if len(uniq_chains) < 2:
        return zero_out

    set_A = {str(c) for c in focal_chains}
    set_B = {str(c) for c in partner_chains}
    if not set_A and not set_B:
        # Default split: smallest chain vs rest
        counts = {c: ch_list.count(c) for c in uniq_chains}
        smallest = min(uniq_chains, key=lambda c: counts[c])
        set_A = {smallest}
        set_B = {c for c in uniq_chains if c != smallest}
    elif not set_B:
        set_B = {c for c in uniq_chains if c not in set_A}
    elif not set_A:
        set_A = {c for c in uniq_chains if c not in set_B}

    in_A = np.array([c in set_A for c in ch_list], dtype=bool)
    in_B = np.array([c in set_B for c in ch_list], dtype=bool)
    if not np.any(in_A) or not np.any(in_B):
        return zero_out

    pair_type = "nucleic_acid" if has_nucleic else "protein"
    ipsae, ipsae_min, ipsae_d0dom, ipsae_d0chn = _ipsae_between_masks(
        pae, in_A, in_B, pair_type, float(pae_cutoff)
    )

    # Best pairwise (fc, pc) chain-pair ipSAE when multi-chain groups exist
    best_pair_ipsae = ipsae
    if len(set_A) > 1 or len(set_B) > 1:
        ch_arr = np.asarray(ch_list)
        bp = 0.0
        for fc in sorted(set_A):
            m_f = ch_arr == fc
            if not np.any(m_f):
                continue
            for pc in sorted(set_B):
                m_p = ch_arr == pc
                if not np.any(m_p):
                    continue
                val_p, _, _, _ = _ipsae_between_masks(pae, m_f, m_p, pair_type, float(pae_cutoff))
                if val_p > bp:
                    bp = val_p
        best_pair_ipsae = bp

    # Kim LIS & LIA (PAE < 12.0 A)
    idx_A = np.where(in_A)[0]
    idx_B = np.where(in_B)[0]
    pae_ab = pae[np.ix_(idx_A, idx_B)]
    pae_ba = pae[np.ix_(idx_B, idx_A)]

    lis_cut = 12.0
    m_ab = pae_ab < lis_cut
    m_ba = pae_ba < lis_cut
    lia = int(np.sum(m_ab) + np.sum(m_ba))
    lis_ab = float(np.mean((lis_cut - pae_ab[m_ab]) / lis_cut)) if np.any(m_ab) else 0.0
    lis_ba = float(np.mean((lis_cut - pae_ba[m_ba]) / lis_cut)) if np.any(m_ba) else 0.0
    lis = 0.5 * (lis_ab + lis_ba)

    # Integrated cLIS, cLIA, iLIS and pDockQ / pDockQ2 when 3D rep_xyz is provided
    clis = 0.0
    clia = 0
    ilis = 0.0
    pdockq = 0.0
    pdockq2 = 0.0

    if rep_c is not None and rep_c.shape[0] == pae.shape[0]:
        xyz_A = rep_c[idx_A]
        xyz_B = rep_c[idx_B]
        ok_A = np.all(np.isfinite(xyz_A), axis=-1)
        ok_B = np.all(np.isfinite(xyz_B), axis=-1)
        d_ab = np.full((idx_A.size, idx_B.size), np.inf, dtype=np.float64)
        if np.any(ok_A) and np.any(ok_B):
            diff = xyz_A[ok_A, None, :] - xyz_B[None, ok_B, :]
            d_sub = np.sqrt(np.sum(diff * diff, axis=-1))
            d_ab[np.ix_(ok_A, ok_B)] = d_sub
        d_ba = d_ab.T

        contact_cut = 8.0
        c_ab = d_ab <= contact_cut
        cm_ab = m_ab & c_ab
        cm_ba = m_ba & (d_ba <= contact_cut)
        clia = int(np.sum(cm_ab) + np.sum(cm_ba))
        clis_ab = float(np.mean((lis_cut - pae_ab[cm_ab]) / lis_cut)) if np.any(cm_ab) else 0.0
        clis_ba = float(np.mean((lis_cut - pae_ba[cm_ba]) / lis_cut)) if np.any(cm_ba) else 0.0
        clis = 0.5 * (clis_ab + clis_ba)
        ilis = math.sqrt(max(0.0, lis * clis))

        n_iface_pairs = int(np.sum(c_ab))
        if n_iface_pairs > 0 and plddt_c is not None and plddt_c.shape[0] == pae.shape[0]:
            pld_100 = _normalize_plddt_100(plddt_c)
            if_A = idx_A[np.any(c_ab, axis=1)]
            if_B = idx_B[np.any(c_ab, axis=0)]
            if_idx = np.concatenate([if_A, if_B])
            mean_if_plddt = float(np.mean(pld_100[if_idx])) if if_idx.size > 0 else 0.0
            pdockq = _pdockq_sigmoid(mean_if_plddt, n_iface_pairs)

            # pDockQ2: mean of ptm_func(pae, 10.0) across interface contact pairs (both directions)
            ptm_ab = ptm_func(pae_ab[c_ab], 10.0)
            ptm_ba = ptm_func(pae_ba[c_ab.T], 10.0)
            mean_ptm_pae = 0.5 * (float(np.mean(ptm_ab)) + float(np.mean(ptm_ba)))
            pdockq2 = _pdockq2_sigmoid(mean_if_plddt, mean_ptm_pae, n_iface_pairs)

    return {
        "ipsae": round(float(ipsae), 5),
        "ipsae_min": round(float(ipsae_min), 5),
        "ipsae_d0dom": round(float(ipsae_d0dom), 5),
        "ipsae_d0chn": round(float(ipsae_d0chn), 5),
        "best_pair_ipsae": round(float(best_pair_ipsae), 5),
        "lis": round(float(lis), 5),
        "lia": int(lia),
        "clis": round(float(clis), 5),
        "clia": int(clia),
        "ilis": round(float(ilis), 5),
        "pdockq": round(float(pdockq), 5),
        "pdockq2": round(float(pdockq2), 5),
        "pae_source": "full_2d",
    }


def compute_pdockq_from_atoms(
    atoms: Sequence[Dict[str, Any]],
    focal_chains: Sequence[str],
    partner_chains: Sequence[str],
    cutoff: float = 8.0,
) -> Dict[str, Any]:
    """Compute Bryant 2022 pDockQ directly from heavy atoms (CB/C4'/CA/heavy) + B-factor pLDDT."""
    fset = {str(c) for c in focal_chains}
    pset = {str(c) for c in partner_chains}
    if not atoms or not fset or not pset:
        return {"pdockq": 0.0, "n_iface_pairs": 0, "mean_iface_plddt": 0.0}

    def _collect_reps(chain_set: Set[str]) -> Tuple[np.ndarray, np.ndarray]:
        # Group polymer ATOM records by (chain, seq), keep HETATM heavy atoms individually
        poly_rep: Dict[Tuple[str, int], Tuple[int, Tuple[float, float, float]]] = {}
        poly_b_sum: Dict[Tuple[str, int], float] = {}
        poly_b_cnt: Dict[Tuple[str, int], int] = {}
        het_pts: List[Tuple[float, float, float]] = []
        het_bs: List[float] = []

        for a in atoms:
            ch = str(a["chain"])
            if ch not in chain_set:
                continue
            bval = float(a.get("b", 0.0))
            if a.get("group", "ATOM") == "HETATM":
                het_pts.append(a["xyz"])
                het_bs.append(bval)
            else:
                key = (ch, int(a["seq"]))
                prio = _REP_ATOM_PRIO.get(str(a.get("name", "")), 0)
                cur = poly_rep.get(key)
                if cur is None or prio > cur[0]:
                    poly_rep[key] = (prio, a["xyz"])
                poly_b_sum[key] = poly_b_sum.get(key, 0.0) + bval
                poly_b_cnt[key] = poly_b_cnt.get(key, 0) + 1

        pts: List[Tuple[float, float, float]] = []
        bs: List[float] = []
        for key, (_, xyz) in poly_rep.items():
            pts.append(xyz)
            bs.append(poly_b_sum[key] / max(1, poly_b_cnt[key]))
        pts.extend(het_pts)
        bs.extend(het_bs)
        if not pts:
            return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64)
        return np.asarray(pts, dtype=np.float64), _normalize_plddt_100(np.asarray(bs, dtype=np.float64))

    f_xyz, f_pld = _collect_reps(fset)
    p_xyz, p_pld = _collect_reps(pset)
    if f_xyz.shape[0] == 0 or p_xyz.shape[0] == 0:
        return {"pdockq": 0.0, "n_iface_pairs": 0, "mean_iface_plddt": 0.0}

    c2 = float(cutoff) * float(cutoff)
    if_f = np.zeros(f_xyz.shape[0], dtype=bool)
    if_p = np.zeros(p_xyz.shape[0], dtype=bool)
    n_pairs = 0
    for s0 in range(0, f_xyz.shape[0], 512):
        fc = f_xyz[s0 : s0 + 512]
        d2 = np.sum((fc[:, None, :] - p_xyz[None, :, :]) ** 2, axis=-1)
        hit = d2 <= c2
        n_pairs += int(np.sum(hit))
        if np.any(hit):
            if_f[s0 : s0 + fc.shape[0]] |= np.any(hit, axis=1)
            if_p |= np.any(hit, axis=0)

    if n_pairs == 0:
        return {"pdockq": 0.0, "n_iface_pairs": 0, "mean_iface_plddt": 0.0}

    if_plds = np.concatenate([f_pld[if_f], p_pld[if_p]])
    mean_if_plddt = float(np.mean(if_plds)) if if_plds.size > 0 else 0.0
    pdockq = _pdockq_sigmoid(mean_if_plddt, n_pairs)
    return {
        "pdockq": round(float(pdockq), 5),
        "n_iface_pairs": int(n_pairs),
        "mean_iface_plddt": round(float(mean_if_plddt), 3),
    }


def _extract_pae_from_json_dict(data: Dict[str, Any]) -> Optional[np.ndarray]:
    for key in ("pae", "predicted_aligned_error", "pae_matrix"):
        val = data.get(key)
        if val is not None:
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[0] == arr.shape[1]:
                return arr
    return None


def load_pae_for_structure(cif_path: Union[str, Path]) -> Dict[str, Any]:
    """Auto-discover full 2D PAE (JSON or Boltz .npz) or summary PAE fallback for a structure."""
    p = Path(cif_path)
    stem = p.stem
    parent = p.parent

    # 1. Full 2D JSON candidates (<stem>_confidences.json, <stem>_full_data*.json)
    json_candidates: List[Path] = [
        parent / f"{stem}_confidences.json",
        parent / f"{stem}_full_data.json",
    ]
    if parent.exists():
        for cand in sorted(parent.glob(f"{stem}_full_data*.json")):
            if cand not in json_candidates:
                json_candidates.append(cand)

    for jp in json_candidates:
        if not jp.exists():
            continue
        try:
            data = json.loads(jp.read_text())
        except Exception:
            continue
        pae = _extract_pae_from_json_dict(data)
        if pae is not None:
            plddt_val = data.get("token_plddts") or data.get("plddt")
            plddt_arr = np.asarray(plddt_val, dtype=np.float64) if plddt_val is not None else None
            if plddt_arr is not None and plddt_arr.shape != (pae.shape[0],):
                plddt_arr = None
            return {
                "pae": pae,
                "token_chains": data.get("token_chain_ids"),
                "token_res": data.get("token_res_ids"),
                "plddt": plddt_arr,
                "summary": None,
                "pae_source": "full_2d",
                "source_path": str(jp),
            }

    # 2. Boltz-2 / NPZ full 2D PAE candidates (pae_<stem>.npz, <stem>.npz, <stem>_pae.npz)
    npz_candidates: List[Path] = [
        parent / f"pae_{stem}.npz",
        parent / f"{stem}.npz",
        parent / f"{stem}_pae.npz",
    ]
    for npz_p in npz_candidates:
        if not npz_p.exists():
            continue
        try:
            with np.load(npz_p, allow_pickle=False) as z:
                pae = None
                for key in ("pae", "predicted_aligned_error", "pae_matrix"):
                    if key in z:
                        cand_arr = np.asarray(z[key], dtype=np.float64)
                        if cand_arr.ndim == 2 and cand_arr.shape[0] > 0 and cand_arr.shape[0] == cand_arr.shape[1]:
                            pae = cand_arr
                            break
                if pae is not None:
                    tc = z["token_chain_ids"].tolist() if "token_chain_ids" in z else None
                    tr = z["token_res_ids"].tolist() if "token_res_ids" in z else None
                    pld = np.asarray(z["plddt"], dtype=np.float64) if "plddt" in z else None
                    if pld is not None and pld.shape != (pae.shape[0],):
                        pld = None
                    return {
                        "pae": pae,
                        "token_chains": tc,
                        "token_res": tr,
                        "plddt": pld,
                        "summary": None,
                        "pae_source": "full_2d",
                        "source_path": str(npz_p),
                    }
        except Exception:
            continue

    # 3. Fallback to summary confidences JSON
    sum_candidates: List[Path] = [
        parent / f"{stem}_summary_confidences.json",
        parent / f"confidence_{stem}.json",
    ]
    for sp in sum_candidates:
        if not sp.exists():
            continue
        try:
            data = json.loads(sp.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            return {
                "pae": None,
                "token_chains": None,
                "token_res": None,
                "plddt": None,
                "summary": data,
                "pae_source": "summary_proxy",
                "source_path": str(sp),
            }

    return {
        "pae": None,
        "token_chains": None,
        "token_res": None,
        "plddt": None,
        "summary": None,
        "pae_source": "none",
        "source_path": "",
    }


def compute_summary_pae_proxy(
    summary: Dict[str, Any],
    focal_chains: Sequence[str],
    partner_chains: Sequence[str],
    has_nucleic: bool = False,
    pdockq_info: Optional[Dict[str, Any]] = None,
    chain_order: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Calibrated ipSAE & LIS proxy from `*_summary_confidences.json` when full 2D PAE is absent."""
    pdq = float((pdockq_info or {}).get("pdockq", 0.0))
    n_if = int((pdockq_info or {}).get("n_iface_pairs", 0))
    mean_if_pld = float((pdockq_info or {}).get("mean_iface_plddt", 0.0))

    cids = [str(c) for c in (summary.get("chain_ids") or chain_order or [])]
    c2i = {c: i for i, c in enumerate(cids)}
    cp_ip = summary.get("chain_pair_iptm") or []
    cp_pae = summary.get("chain_pair_pae_min") or []

    ab_paes: List[float] = []
    ba_paes: List[float] = []
    ab_iptms: List[float] = []

    if cp_ip and cp_pae and focal_chains and partner_chains:
        for fc in focal_chains:
            if fc not in c2i:
                continue
            fi = c2i[fc]
            for pc in partner_chains:
                if pc not in c2i or pc == fc:
                    continue
                pi = c2i[pc]
                try:
                    v_ab = cp_pae[fi][pi]
                    if v_ab is not None:
                        ab_paes.append(float(v_ab))
                except (IndexError, TypeError):
                    pass
                try:
                    v_ba = cp_pae[pi][fi]
                    if v_ba is not None:
                        ba_paes.append(float(v_ba))
                except (IndexError, TypeError):
                    pass
                try:
                    ip_v = cp_ip[fi][pi]
                    if ip_v is not None:
                        ab_iptms.append(float(ip_v))
                except (IndexError, TypeError):
                    pass

    global_iptm = float(summary.get("iptm", 0.0) or 0.0)
    iptm_max = max(ab_iptms) if ab_iptms else global_iptm
    pae_ab = min(ab_paes) if ab_paes else (15.0 if iptm_max <= 0.0 else max(1.0, 14.0 * (1.0 - iptm_max)))
    pae_ba = min(ba_paes) if ba_paes else pae_ab

    pair_type = "nucleic_acid" if has_nucleic else "protein"
    d0_eff = max(3.5, calc_d0(max(28, n_if * 2), pair_type))

    # Calibrated ipSAE proxy combining cross-chain ipTM and ptm(PAE_min, d0)
    ptm_ab = float(ptm_func(pae_ab, d0_eff)) if pae_ab < 10.0 else 0.0
    ptm_ba = float(ptm_func(pae_ba, d0_eff)) if pae_ba < 10.0 else 0.0
    ipsae_a2b = float(np.clip(0.55 * iptm_max + 0.45 * ptm_ab, 0.0, 1.0)) if pae_ab < 10.0 else 0.0
    ipsae_b2a = float(np.clip(0.55 * iptm_max + 0.45 * ptm_ba, 0.0, 1.0)) if pae_ba < 10.0 else 0.0
    ipsae_proxy = max(ipsae_a2b, ipsae_b2a)
    ipsae_min_proxy = min(ipsae_a2b, ipsae_b2a)

    # Calibrated LIS proxy (attenuated by 0.75 because summary stores PAE_min, not mean over <12 A)
    lis_ab = 0.75 * max(0.0, (12.0 - pae_ab) / 12.0) if pae_ab < 12.0 else 0.0
    lis_ba = 0.75 * max(0.0, (12.0 - pae_ba) / 12.0) if pae_ba < 12.0 else 0.0
    lis_proxy = 0.5 * (lis_ab + lis_ba)

    clis_proxy = lis_proxy if n_if > 0 else 0.0
    ilis_proxy = math.sqrt(max(0.0, lis_proxy * clis_proxy))

    pae_best = min(pae_ab, pae_ba)
    pdockq2 = _pdockq2_sigmoid(mean_if_pld, float(ptm_func(pae_best, 10.0)), n_if) if n_if > 0 else 0.0

    return {
        "ipsae": round(ipsae_proxy, 5),
        "ipsae_proxy": round(ipsae_proxy, 5),
        "ipsae_min": round(ipsae_min_proxy, 5),
        "ipsae_d0dom": round(ipsae_proxy, 5),
        "ipsae_d0chn": round(ipsae_proxy, 5),
        "lis": round(lis_proxy, 5),
        "lis_proxy": round(lis_proxy, 5),
        "lia": int(n_if),
        "clis": round(clis_proxy, 5),
        "clia": int(n_if),
        "ilis": round(ilis_proxy, 5),
        "pdockq": round(pdq, 5),
        "pdockq2": round(pdockq2, 5),
        "pae_source": "summary_proxy",
    }


# ---------------------------------------------------------------------------
# 2. Deterministic PoseBusters-Lite Geometry & Biophysical Exclusion Vetting
# ---------------------------------------------------------------------------
def _close_pairs_blas(
    a_xyz: np.ndarray,
    b_xyz: np.ndarray,
    cutoff: float = 4.5,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Fast AABB-prefiltered BLAS close-contact finder returning `(min_dist, idx_a, idx_b, d2_vals)` for `d <= cutoff`.

    Eliminates 3D `(M, N, 3)` intermediate tensor allocations, accelerating >8,000-atom complexes by >25x.
    """
    if a_xyz.shape[0] == 0 or b_xyz.shape[0] == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return 99.0, empty_i, empty_i, np.empty(0, dtype=np.float64)

    c2 = float(cutoff * cutoff)
    b_lo = b_xyz.min(axis=0) - cutoff
    b_hi = b_xyz.max(axis=0) + cutoff
    a_keep = np.where(np.all((a_xyz >= b_lo) & (a_xyz <= b_hi), axis=1))[0]
    if a_keep.size == 0:
        # Still compute exact global min_dist if within 99 A, or fast chunked BLAS min
        b_sq0 = np.sum(b_xyz * b_xyz, axis=1)
        min_d2 = float("inf")
        for s0 in range(0, a_xyz.shape[0], 1024):
            ac = a_xyz[s0 : s0 + 1024]
            d2_blk = np.maximum(0.0, np.sum(ac * ac, axis=1)[:, None] + b_sq0[None, :] - 2.0 * (ac @ b_xyz.T))
            cur = float(np.min(d2_blk))
            if cur < min_d2:
                min_d2 = cur
        empty_i = np.empty(0, dtype=np.int64)
        return (math.sqrt(min_d2) if math.isfinite(min_d2) else 99.0), empty_i, empty_i, np.empty(0, dtype=np.float64)

    ax = a_xyz[a_keep]
    a_lo = ax.min(axis=0) - cutoff
    a_hi = ax.max(axis=0) + cutoff
    b_keep = np.where(np.all((b_xyz >= a_lo) & (b_xyz <= a_hi), axis=1))[0]
    if b_keep.size == 0:
        b_sq0 = np.sum(b_xyz * b_xyz, axis=1)
        min_d2 = float("inf")
        for s0 in range(0, a_xyz.shape[0], 1024):
            ac = a_xyz[s0 : s0 + 1024]
            d2_blk = np.maximum(0.0, np.sum(ac * ac, axis=1)[:, None] + b_sq0[None, :] - 2.0 * (ac @ b_xyz.T))
            cur = float(np.min(d2_blk))
            if cur < min_d2:
                min_d2 = cur
        empty_i = np.empty(0, dtype=np.int64)
        return (math.sqrt(min_d2) if math.isfinite(min_d2) else 99.0), empty_i, empty_i, np.empty(0, dtype=np.float64)

    bx = b_xyz[b_keep]
    bx_sq = np.sum(bx * bx, axis=1)
    min_d2 = float("inf")
    ia_parts: List[np.ndarray] = []
    ib_parts: List[np.ndarray] = []
    d2_parts: List[np.ndarray] = []

    for s0 in range(0, ax.shape[0], 1024):
        ac = ax[s0 : s0 + 1024]
        d2 = np.maximum(0.0, np.sum(ac * ac, axis=1)[:, None] + bx_sq[None, :] - 2.0 * (ac @ bx.T))
        cur_min = float(np.min(d2))
        if cur_min < min_d2:
            min_d2 = cur_min
        ha, hb = np.where(d2 <= c2)
        if ha.size > 0:
            # Refine close pairs with exact coordinate differences to avoid floating-point cancellation at <1.5 A
            diff = ac[ha] - bx[hb]
            d2_exact = np.sum(diff * diff, axis=-1)
            ex_min = float(np.min(d2_exact))
            if ex_min < min_d2:
                min_d2 = ex_min
            keep_ex = d2_exact <= c2
            if np.any(keep_ex):
                ia_parts.append(a_keep[s0 + ha[keep_ex]])
                ib_parts.append(b_keep[hb[keep_ex]])
                d2_parts.append(d2_exact[keep_ex])

    if not ia_parts:
        # If no pair <= cutoff was found inside AABB, min_d2 might lie outside AABB if AABB subset had > cutoff min
        if not math.isfinite(min_d2) or min_d2 > c2:
            b_sq0 = np.sum(b_xyz * b_xyz, axis=1)
            for s0 in range(0, a_xyz.shape[0], 1024):
                ac = a_xyz[s0 : s0 + 1024]
                d2_blk = np.maximum(0.0, np.sum(ac * ac, axis=1)[:, None] + b_sq0[None, :] - 2.0 * (ac @ b_xyz.T))
                cur = float(np.min(d2_blk))
                if cur < min_d2:
                    min_d2 = cur
        empty_i = np.empty(0, dtype=np.int64)
        return (math.sqrt(min_d2) if math.isfinite(min_d2) else 99.0), empty_i, empty_i, np.empty(0, dtype=np.float64)

    ia_all = np.concatenate(ia_parts)
    ib_all = np.concatenate(ib_parts)
    d2_all = np.concatenate(d2_parts)
    min_d = math.sqrt(float(np.min(d2_all)))
    return min_d, ia_all, ib_all, d2_all


def _min_dist_and_counts(
    a_xyz: np.ndarray,
    b_xyz: np.ndarray,
) -> Tuple[float, int, int, int, int]:
    """AABB + BLAS cross-interface (min_dist, n_lt_2a, n_lt_15a, n_lt_12a, n_le_45a)."""
    min_d, _, _, d2_close = _close_pairs_blas(a_xyz, b_xyz, cutoff=4.5)
    if d2_close.size == 0:
        return min_d, 0, 0, 0, 0
    n_2a = int(np.sum(d2_close < 4.0))
    n_15a = int(np.sum(d2_close < 2.25))
    n_12a = int(np.sum(d2_close < 1.44))
    n_45a = int(d2_close.size)
    return min_d, n_2a, n_15a, n_12a, n_45a


def _compute_pocket_enclosure(
    lig_centroid: np.ndarray,
    rec_xyz: np.ndarray,
    radius: float = 10.0,
    cos_cone: float = 0.866,
) -> float:
    """Fraction of 26 unit-sphere directions around ligand centroid occluded by receptor within radius."""
    if rec_xyz.shape[0] == 0:
        return 0.0
    rel = rec_xyz - lig_centroid[None, :]
    d2 = np.sum(rel * rel, axis=-1)
    mask = (d2 > 1e-6) & (d2 <= radius * radius)
    if not np.any(mask):
        return 0.0
    v = rel[mask]
    v_norm = np.sqrt(d2[mask])[:, None]
    v_hat = v / v_norm  # [M, 3]
    dots = v_hat @ _DIRS_26.T  # [M, 26]
    occluded = np.any(dots >= cos_cone, axis=0)
    return float(np.mean(occluded))


def _extract_residue_rings(res_atoms: Sequence[Dict[str, Any]], comp: str) -> List[np.ndarray]:
    """Extract 5/6-membered heavy-atom ring coordinates for canonical residues or ligand cycles."""
    rings: List[np.ndarray] = []
    comp_u = (comp or "").upper()
    if comp_u in _CANONICAL_RINGS:
        by_name = {str(a.get("name", "")): np.asarray(a["xyz"], dtype=np.float64) for a in res_atoms}
        for rnames in _CANONICAL_RINGS[comp_u]:
            if all(nm in by_name for nm in rnames):
                rings.append(np.stack([by_name[nm] for nm in rnames], axis=0))
        return rings

    n = len(res_atoms)
    if n < 5 or n > 80:
        return rings
    xyz = np.array([a["xyz"] for a in res_atoms], dtype=np.float64)
    d2 = np.sum((xyz[:, None, :] - xyz[None, :, :]) ** 2, axis=-1)
    adj: List[List[int]] = [
        [j for j in range(n) if j != i and 0.90 <= d2[i, j] <= 2.90]
        for i in range(n)
    ]
    seen_sets: Set[Tuple[int, ...]] = set()
    for start in range(n):
        if len(adj[start]) < 2:
            continue
        stack: List[Tuple[int, List[int]]] = [(nb, [start, nb]) for nb in adj[start] if nb > start]
        while stack:
            cur, path = stack.pop()
            plen = len(path)
            for nb in adj[cur]:
                if nb == start and plen in (5, 6):
                    if path[-1] > path[1]:
                        key = tuple(sorted(path))
                        if key not in seen_sets:
                            # Reject non-chordless cycles
                            aset = set(path)
                            deg_ok = all(sum(1 for x in adj[v] if x in aset) == 2 for v in path)
                            if deg_ok:
                                seen_sets.add(key)
                                rings.append(xyz[path])
                elif nb > start and nb not in path and plen < 6:
                    stack.append((nb, path + [nb]))
    return rings


def _count_directed_ring_penetrations(
    ring_side_atoms: Sequence[Dict[str, Any]],
    other_side_atoms: Sequence[Dict[str, Any]],
) -> int:
    """Count aromatic/covalent 5- or 6-membered rings on `ring_side` pierced by `other_side` atoms/bonds."""
    if len(ring_side_atoms) < 5 or not other_side_atoms:
        return 0
    other_xyz = np.array([a["xyz"] for a in other_side_atoms], dtype=np.float64)

    # Group ring_side atoms by residue and filter to residues near other_side
    by_res: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for a in ring_side_atoms:
        by_res.setdefault((str(a["chain"]), int(a.get("seq", 0)), str(a.get("comp", ""))), []).append(a)

    candidate_rings: List[np.ndarray] = []
    for (_ch, _sq, comp), ratoms in by_res.items():
        if len(ratoms) < 5:
            continue
        r_xyz = np.array([a["xyz"] for a in ratoms], dtype=np.float64)
        if float(np.min(np.sum((r_xyz[:, None, :] - other_xyz[None, :, :]) ** 2, axis=-1))) > 16.0:
            continue
        candidate_rings.extend(_extract_residue_rings(ratoms, comp))

    if not candidate_rings:
        return 0

    # Precompute intra-residue covalent bond segments on other_side near candidate rings
    other_by_res: Dict[Tuple[str, int], List[np.ndarray]] = {}
    for a in other_side_atoms:
        other_by_res.setdefault((str(a["chain"]), int(a.get("seq", 0))), []).append(
            np.asarray(a["xyz"], dtype=np.float64)
        )
    bonds_u: List[np.ndarray] = []
    bonds_v: List[np.ndarray] = []
    for pts in other_by_res.values():
        m = len(pts)
        if m < 2 or m > 120:
            continue
        arr = np.stack(pts, axis=0)
        d2 = np.sum((arr[:, None, :] - arr[None, :, :]) ** 2, axis=-1)
        ii, jj = np.where(np.triu((d2 >= 0.85) & (d2 <= 3.61), k=1))
        for i_b, j_b in zip(ii.tolist(), jj.tolist()):
            bonds_u.append(arr[i_b])
            bonds_v.append(arr[j_b])
    bu_arr = np.stack(bonds_u, axis=0) if bonds_u else np.empty((0, 3), dtype=np.float64)
    bv_arr = np.stack(bonds_v, axis=0) if bonds_v else np.empty((0, 3), dtype=np.float64)

    n_pierced = 0
    for ring_xyz in candidate_rings:
        center = np.mean(ring_xyz, axis=0)
        rel = ring_xyz - center[None, :]
        radii = np.sqrt(np.sum(rel * rel, axis=-1))
        r_ring = float(np.mean(radii))
        if not (0.95 <= r_ring <= 1.85):
            continue

        # 1. Atom sitting directly inside ring cavity (< 0.82 * r_ring, ~1.14 A for benzene)
        d_center = np.sqrt(np.sum((other_xyz - center[None, :]) ** 2, axis=-1))
        if float(np.min(d_center)) < min(1.25, 0.85 * r_ring):
            n_pierced += 1
            continue

        if bu_arr.shape[0] == 0:
            continue

        # 2. Covalent bond segment spearing through the ring plane interior
        cov = rel.T @ rel
        try:
            eigvals, eigvecs = np.linalg.eigh(cov)
            normal = eigvecs[:, int(np.argmin(eigvals))]
        except np.linalg.LinAlgError:
            continue
        n_norm = float(np.linalg.norm(normal))
        if n_norm < 1e-8:
            continue
        normal = normal / n_norm

        du = bu_arr - center[None, :]
        dv = bv_arr - center[None, :]
        hu = du @ normal
        hv = dv @ normal
        # Bond straddles ring plane (opposite signs) or passes through plane within 0.25 A
        crosses = (hu * hv <= 0.0) | (np.minimum(np.abs(hu), np.abs(hv)) < 0.25)
        if not np.any(crosses):
            continue
        bu_c = bu_arr[crosses]
        bv_c = bv_arr[crosses]
        hu_c = hu[crosses]
        hv_c = hv[crosses]
        denom = hu_c - hv_c
        valid_d = np.abs(denom) > 1e-6
        safe_denom = np.where(valid_d, denom, 1.0)
        t = np.where(valid_d, hu_c / safe_denom, 0.5)
        t = np.clip(t, 0.0, 1.0)
        hit_pts = bu_c + t[:, None] * (bv_c - bu_c)
        in_plane_vec = hit_pts - center[None, :]
        perp_dist = np.abs(in_plane_vec @ normal)
        radial_dist = np.sqrt(np.maximum(0.0, np.sum(in_plane_vec * in_plane_vec, axis=-1) - perp_dist * perp_dist))
        if np.any((perp_dist <= 0.45) & (radial_dist < 0.78 * r_ring)):
            n_pierced += 1

    return n_pierced


def check_pose_geometry(
    cif_path: Union[str, Path],
    onto: Dict[str, Any],
    pinned_exclude_pairs: Optional[Set[Tuple[int, int]]] = None,
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
    chain_comp: Optional[Dict[str, int]] = None,
    atoms: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Deterministic PoseBusters-Lite geometry, ligand physicality & exclusion vetting."""
    atom_list = list(atoms) if atoms is not None else parse_atoms_any(cif_path)
    focal_chains = list(onto.get("focal_chains") or [])
    partner_chains = list(onto.get("partner_chains") or [])
    if not focal_chains:
        focal_chains = [p["id"] for p in onto.get("polymers", [])]
    fset = set(focal_chains)
    pset = set(partner_chains)

    flags: List[str] = []

    # 1. Cross-interface backbone, heavy-atom clash, severe overlap, chemistry & ring penetration
    n_bb_clash_20a = 0
    n_bb_clash_21a = 0
    n_bb_any_15a = 0
    n_nonpolar_overlap_15a = 0
    n_cc_steric_160a = 0
    n_clash_175a = 0
    n_ring_penetrations = 0
    n_heavy_clash_2a = 0
    n_severe_overlap_15a = 0
    n_gross_overlap_12a = 0
    n_contacts_45a = 0
    min_inter_dist = 99.0

    if fset and pset:
        f_atoms = [a for a in atom_list if a["chain"] in fset]
        p_atoms = [a for a in atom_list if a["chain"] in pset]
        f_xyz = np.array([a["xyz"] for a in f_atoms], dtype=np.float64) if f_atoms else np.empty((0, 3), dtype=np.float64)
        p_xyz = np.array([a["xyz"] for a in p_atoms], dtype=np.float64) if p_atoms else np.empty((0, 3), dtype=np.float64)
        min_inter_dist, ia_close, ib_close, d2_close = _close_pairs_blas(f_xyz, p_xyz, cutoff=4.5)
        if d2_close.size > 0:
            n_contacts_45a = int(d2_close.size)
            n_heavy_clash_2a = int(np.sum(d2_close < 4.0))
            n_severe_overlap_15a = int(np.sum(d2_close < 2.25))
            n_gross_overlap_12a = int(np.sum(d2_close < 1.44))

            f_is_bb = np.array([a.get("name") in _BACKBONE_ATOMS for a in f_atoms], dtype=bool)
            p_is_bb = np.array([a.get("name") in _BACKBONE_ATOMS for a in p_atoms], dtype=bool)
            both_bb = f_is_bb[ia_close] & p_is_bb[ib_close]
            if np.any(both_bb):
                d2_bb = d2_close[both_bb]
                n_bb_clash_20a = int(np.sum(d2_bb < 2.0 * 2.0))
                n_bb_clash_21a = int(np.sum(d2_bb < 2.1 * 2.1))

            if min_inter_dist < 1.75:
                f_elems = [_atom_elem(a) for a in f_atoms]
                p_elems = [_atom_elem(a) for a in p_atoms]
                f_is_polar = np.array([e in _POLAR_PINCH_ELEMS for e in f_elems], dtype=bool)
                p_is_polar = np.array([e in _POLAR_PINCH_ELEMS for e in p_elems], dtype=bool)
                f_is_c = np.array([e == "C" for e in f_elems], dtype=bool)
                p_is_c = np.array([e == "C" for e in p_elems], dtype=bool)

                n_clash_175a = int(np.sum(d2_close < 1.75 * 1.75))
                hit16 = d2_close < 1.60 * 1.60
                if np.any(hit16):
                    n_cc_steric_160a = int(np.sum(hit16 & f_is_c[ia_close] & p_is_c[ib_close]))
                hit15 = d2_close < 2.25
                if np.any(hit15):
                    any_bb = f_is_bb[ia_close] | p_is_bb[ib_close]
                    n_bb_any_15a = int(np.sum(hit15 & any_bb))
                    polar_pair = f_is_polar[ia_close] & p_is_polar[ib_close]
                    n_nonpolar_overlap_15a = int(np.sum(hit15 & (~polar_pair)))

        if min_inter_dist < 2.25 and f_atoms and p_atoms and ia_close.size > 0:
            # Restrict ring-penetration geometry check strictly to residues participating in <=4.5 A interface
            f_if_res = {(f_atoms[int(i)]["chain"], int(f_atoms[int(i)].get("seq", 0))) for i in np.unique(ia_close)}
            p_if_res = {(p_atoms[int(j)]["chain"], int(p_atoms[int(j)].get("seq", 0))) for j in np.unique(ib_close)}
            f_sub_atoms = [a for a in f_atoms if (a["chain"], int(a.get("seq", 0))) in f_if_res]
            p_sub_atoms = [a for a in p_atoms if (a["chain"], int(a.get("seq", 0))) in p_if_res]
            n_ring_penetrations = (
                _count_directed_ring_penetrations(f_sub_atoms, p_sub_atoms)
                + _count_directed_ring_penetrations(p_sub_atoms, f_sub_atoms)
            )

    # 2. Polymer peptide bond continuity: C(i) -> N(i+1) >= 1.65 A
    prot_chains = {p["id"] for p in onto.get("polymers", []) if p.get("kind", "protein") == "protein"}
    if not prot_chains:
        prot_chains = {a["chain"] for a in atom_list if a.get("group", "ATOM") == "ATOM"}
    c_coords: Dict[Tuple[str, int], np.ndarray] = {}
    n_coords: Dict[Tuple[str, int], np.ndarray] = {}
    for a in atom_list:
        ch = a["chain"]
        if ch not in prot_chains or a.get("group", "ATOM") != "ATOM":
            continue
        aname = a.get("name", "")
        if aname == "C":
            c_coords[(ch, int(a["seq"]))] = np.asarray(a["xyz"], dtype=np.float64)
        elif aname == "N":
            n_coords[(ch, int(a["seq"]))] = np.asarray(a["xyz"], dtype=np.float64)

    n_chain_breaks = 0
    max_peptide_bond = 0.0
    for (ch, r), c_pt in c_coords.items():
        n_pt = n_coords.get((ch, r + 1))
        if n_pt is None:
            continue
        d_cn = float(np.linalg.norm(n_pt - c_pt))
        if d_cn > max_peptide_bond:
            max_peptide_bond = d_cn
        if d_cn >= 1.65:
            n_chain_breaks += 1

    if n_chain_breaks > 0:
        flags.append("CHAIN_BREAK")

    # 3. Small-molecule ligand physicality (PoseBusters-Lite)
    steered_ligs = list(onto.get("steered_ligs") or [])
    has_steered_lig = len(steered_ligs) > 0
    lig_bonds_valid = True
    n_lig_exploded = 0
    n_lig_intra_clash = 0
    lig_min_inter_dist = min_inter_dist
    ligand_c45 = 0
    pocket_enclosure = 0.0

    if has_steered_lig:
        rec_chains = pset if pset else {p["id"] for p in onto.get("polymers", [])}
        rec_xyz = np.array([a["xyz"] for a in atom_list if a["chain"] in rec_chains], dtype=np.float64)
        lig_enclosures: List[float] = []
        lig_min_ds: List[float] = []

        for lig_entry in steered_ligs:
            lc = lig_entry["id"]
            l_xyz = np.array([a["xyz"] for a in atom_list if a["chain"] == lc], dtype=np.float64)
            n_at = l_xyz.shape[0]
            if n_at == 0:
                lig_bonds_valid = False
                flags.append("LIGAND_MISSING")
                continue

            if n_at >= 2:
                diff = l_xyz[:, None, :] - l_xyz[None, :, :]
                d_intra = np.sqrt(np.sum(diff * diff, axis=-1))
                np.fill_diagonal(d_intra, np.inf)
                nn_dist = np.min(d_intra, axis=1)
                exploded = int(np.sum((nn_dist < 0.95) | (nn_dist > 2.15)))
                intra_clash = int(np.sum(np.triu(d_intra < 0.85, k=1)))
                n_lig_exploded += exploded
                n_lig_intra_clash += intra_clash
                if exploded > 0 or intra_clash > 0:
                    lig_bonds_valid = False

            if rec_xyz.shape[0] > 0:
                d_lr_min, _, ib_lr, _ = _close_pairs_blas(l_xyz, rec_xyz, cutoff=4.5)
                lig_min_ds.append(d_lr_min)
                ligand_c45 += int(np.unique(ib_lr).size)
                centroid = np.mean(l_xyz, axis=0)
                lig_enclosures.append(_compute_pocket_enclosure(centroid, rec_xyz, radius=10.0))

        if lig_min_ds:
            lig_min_inter_dist = min(lig_min_ds)
        if lig_enclosures:
            pocket_enclosure = float(np.mean(lig_enclosures))

        if n_lig_exploded > 0:
            flags.append("LIGAND_BOND_EXPLODED")
        if n_lig_intra_clash > 0:
            flags.append("LIGAND_INTRA_CLASH")
        if lig_min_inter_dist < 1.75:
            flags.append("LIGAND_INTER_CLASH")
        if ligand_c45 == 0:
            flags.append("LIGAND_UNBOUND")
        elif pocket_enclosure < 0.25:
            flags.append("LIGAND_LOW_ENCLOSURE")

    # 4. Biophysical exclusion violation
    excl_violation = 0.0
    n_obs_5a_pairs = 0
    if pinned_exclude_pairs and tok_chains and tok_res:
        cmap = chain_comp or {
            **{c: 0 for c in partner_chains},
            **{c: 1 for c in focal_chains},
        }
        obs_pairs = extract_contacts_from_atoms(atom_list, tok_chains, tok_res, cmap, cutoff=5.0)
        n_obs_5a_pairs = len(obs_pairs)
        if obs_pairs:
            pinned_norm = {(a, b) if a < b else (b, a) for a, b in pinned_exclude_pairs}
            excl_violation = len(obs_pairs & pinned_norm) / max(1, len(obs_pairs))
            if excl_violation > 0.10:
                flags.append("EXCL_VIOLATION")

    # Tiered clash severity:
    # - Gross clash: backbone/NA-core < 2.0 A, any heavy-heavy < 1.2 A, backbone involvement < 1.5 A,
    #   any non-polar (carbon/phosphorus) contact < 1.5 A, C-C steric collision < 1.60 A,
    #   aromatic/covalent ring penetration, >= 3 contacts < 1.5 A, >= 4 contacts < 1.75 A,
    #   chain breaks, or exploded/clashing ligand -> pb_lite_valid=False
    # - Minor diffusion pinch: 1-2 strictly non-backbone polar (N/O/S) contacts in 1.20-1.50 A
    #   with zero gross/ring/nonpolar clashes -> pb_lite_valid=True, pb_lite_minor_pinch=True
    has_gross_overlap = (
        n_bb_clash_20a > 0
        or n_gross_overlap_12a > 0
        or n_bb_any_15a > 0
        or n_nonpolar_overlap_15a > 0
        or n_cc_steric_160a > 0
        or n_severe_overlap_15a >= 3
        or n_clash_175a >= 4
        or n_ring_penetrations > 0
    )
    if n_bb_clash_20a > 0:
        flags.append("POLYMER_BB_CLASH")
    if n_ring_penetrations > 0:
        flags.append("RING_PENETRATION")
    if (
        n_gross_overlap_12a > 0
        or n_bb_any_15a > 0
        or n_nonpolar_overlap_15a > 0
        or n_cc_steric_160a > 0
        or n_severe_overlap_15a >= 3
        or n_clash_175a >= 4
    ):
        flags.append("SEVERE_OVERLAP")
    if n_heavy_clash_2a > 0:
        flags.append("HEAVY_CLASH")

    geometry_valid = (
        not has_gross_overlap
        and n_chain_breaks == 0
        and (not has_steered_lig or (lig_bonds_valid and lig_min_inter_dist >= 1.75))
    )
    pb_lite_valid = bool(
        geometry_valid
        and (not has_steered_lig or (ligand_c45 > 0))
    )
    pb_lite_minor_pinch = bool(
        pb_lite_valid
        and 1 <= n_severe_overlap_15a <= 2
        and n_gross_overlap_12a == 0
        and n_bb_any_15a == 0
        and n_nonpolar_overlap_15a == 0
        and n_ring_penetrations == 0
    )
    if pb_lite_minor_pinch:
        flags.append("MINOR_POLAR_PINCH_RESAMPLE")

    return {
        "min_inter_dist": round(float(min_inter_dist), 4),
        "n_bb_clash_20a": int(n_bb_clash_20a),
        "n_bb_clash_21a": int(n_bb_clash_21a),
        "n_bb_any_15a": int(n_bb_any_15a),
        "n_heavy_clash_2a": int(n_heavy_clash_2a),
        "n_clash_175a": int(n_clash_175a),
        "n_severe_overlap_15a": int(n_severe_overlap_15a),
        "n_nonpolar_overlap_15a": int(n_nonpolar_overlap_15a),
        "n_cc_steric_160a": int(n_cc_steric_160a),
        "n_ring_penetrations": int(n_ring_penetrations),
        "n_gross_overlap_12a": int(n_gross_overlap_12a),
        "n_contacts_45a": int(n_contacts_45a),
        "n_chain_breaks": int(n_chain_breaks),
        "max_peptide_bond": round(float(max_peptide_bond), 4),
        "lig_bonds_valid": bool(lig_bonds_valid),
        "n_lig_exploded": int(n_lig_exploded),
        "n_lig_intra_clash": int(n_lig_intra_clash),
        "lig_min_inter_dist": round(float(lig_min_inter_dist), 4),
        "ligand_c45": int(ligand_c45),
        "pocket_enclosure": round(float(pocket_enclosure), 4),
        "excl_violation": round(float(excl_violation), 5),
        "n_obs_5a_pairs": int(n_obs_5a_pairs),
        "geometry_valid": bool(geometry_valid),
        "has_inter_gross_clash": bool(has_gross_overlap),
        "pb_lite_valid": bool(pb_lite_valid),
        "pb_lite_minor_pinch": bool(pb_lite_minor_pinch),
        "flags": flags,
    }


def score_interface_physics(
    cif_path: Union[str, Path],
    onto: Dict[str, Any],
    chain_comp: Optional[Dict[str, int]] = None,
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
    pinned_exclude_pairs: Optional[Set[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Combined interface physics scorer: ipSAE + LIS/iLIS + pDockQ/pDockQ2 + PoseBusters-Lite."""
    p = Path(cif_path)
    atoms = parse_atoms_any(p)
    focal_chains = list(onto.get("focal_chains") or [])
    partner_chains = list(onto.get("partner_chains") or [])
    if not focal_chains:
        focal_chains = [poly["id"] for poly in onto.get("polymers", [])]
    has_nucleic = bool(onto.get("has_nucleic", False))

    pdockq_atoms = compute_pdockq_from_atoms(atoms, focal_chains, partner_chains, cutoff=8.0)
    pae_info = load_pae_for_structure(p)
    pae_source = pae_info["pae_source"]

    if pae_source == "full_2d" and pae_info["pae"] is not None:
        pae = pae_info["pae"]
        n_pae = pae.shape[0]
        tc = pae_info.get("token_chains")
        tr = pae_info.get("token_res")

        if tc is None or len(tc) != n_pae:
            if tok_chains is not None and len(tok_chains) == n_pae:
                tc = list(tok_chains)
                tr = list(tok_res) if tok_res is not None and len(tok_res) == n_pae else None
            else:
                # Try per-atom PTM grid first (AF3 / OpenBind-0 / Protenix-2 / RF3), then per-residue PTM grid (Boltz-2)
                btc, btr, _ = build_token_grid_from_atoms(atoms, onto, expand_ptm_atoms=True)
                if len(btc) == n_pae:
                    tc, tr = btc, btr
                else:
                    btc_res, btr_res, _ = build_token_grid_from_atoms(atoms, onto, expand_ptm_atoms=False)
                    if len(btc_res) == n_pae:
                        tc, tr = btc_res, btr_res

        rep_xyz = None
        plddt_tok = pae_info.get("plddt")
        if tc is not None and len(tc) == n_pae:
            tr_eff = tr if (tr is not None and len(tr) == n_pae) else list(range(1, n_pae + 1))
            _, _, atom_tok = map_atoms_to_tokens(atoms, tc, tr_eff)
            rep_xyz = compute_token_rep_xyz(atoms, atom_tok, n_pae)
            if plddt_tok is None:
                plddt_tok = compute_token_plddt(atoms, atom_tok, n_pae)
            pae_scores = compute_ipsae_and_lis(
                pae_matrix=pae,
                token_chains=tc,
                token_res=tr,
                focal_chains=focal_chains,
                partner_chains=partner_chains,
                rep_xyz=rep_xyz,
                plddt=plddt_tok,
                has_nucleic=has_nucleic,
            )
            if pae_scores["pdockq"] == 0.0 and pdockq_atoms["pdockq"] > 0.0:
                pae_scores["pdockq"] = pdockq_atoms["pdockq"]
        else:
            pae_scores = {
                "ipsae": 0.0,
                "ipsae_min": 0.0,
                "ipsae_d0dom": 0.0,
                "ipsae_d0chn": 0.0,
                "lis": 0.0,
                "lia": 0,
                "clis": 0.0,
                "clia": 0,
                "ilis": 0.0,
                "pdockq": pdockq_atoms["pdockq"],
                "pdockq2": 0.0,
                "pae_source": "full_2d_unaligned",
            }
    elif pae_source == "summary_proxy" and pae_info.get("summary") is not None:
        pae_scores = compute_summary_pae_proxy(
            summary=pae_info["summary"],
            focal_chains=focal_chains,
            partner_chains=partner_chains,
            has_nucleic=has_nucleic,
            pdockq_info=pdockq_atoms,
            chain_order=onto.get("chain_order"),
        )
    else:
        pae_scores = {
            "ipsae": 0.0,
            "ipsae_min": 0.0,
            "ipsae_d0dom": 0.0,
            "ipsae_d0chn": 0.0,
            "lis": 0.0,
            "lia": 0,
            "clis": 0.0,
            "clia": 0,
            "ilis": 0.0,
            "pdockq": pdockq_atoms["pdockq"],
            "pdockq2": 0.0,
            "pae_source": "none",
        }

    geom = check_pose_geometry(
        cif_path=p,
        onto=onto,
        pinned_exclude_pairs=pinned_exclude_pairs,
        tok_chains=tok_chains,
        tok_res=tok_res,
        chain_comp=chain_comp,
        atoms=atoms,
    )

    out: Dict[str, Any] = {}
    out.update(pae_scores)
    out["n_iface_pairs"] = pdockq_atoms["n_iface_pairs"]
    out["mean_iface_plddt"] = pdockq_atoms["mean_iface_plddt"]
    out["pae_source_path"] = pae_info.get("source_path", "")
    out.update(geom)
    return out


# ---------------------------------------------------------------------------
# 3. Persistent Per-CIF Physics Cache (`<session>/physics_cache.json`)
# ---------------------------------------------------------------------------
def physics_cache_signatures(
    onto: Dict[str, Any],
    pinned_exclude_pairs: Optional[Iterable[Tuple[int, int]]] = None,
    chain_comp: Optional[Dict[str, int]] = None,
    n_tokens: int = 0,
) -> Tuple[str, str]:
    """Compute compact deterministic signatures for schema/ontology roles & pinned exclusions."""
    onto_blob = json.dumps(
        {
            "schema": PHYSICS_CACHE_VERSION,
            "focal": list(onto.get("focal_chains") or []),
            "partner": list(onto.get("partner_chains") or []),
            "ligs": [str(l.get("id", "")) for l in (onto.get("steered_ligs") or [])],
            "has_nucleic": bool(onto.get("has_nucleic", False)),
            "chain_comp": sorted((str(k), int(v)) for k, v in (chain_comp or {}).items()),
            "n_tok": int(n_tokens),
        },
        sort_keys=True,
    )
    onto_sig = hashlib.sha1(onto_blob.encode("utf-8")).hexdigest()[:12]
    if pinned_exclude_pairs:
        norm = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in pinned_exclude_pairs})
        pin_blob = ",".join(f"{a}:{b}" for a, b in norm)
        pinned_sig = hashlib.sha1(pin_blob.encode("utf-8")).hexdigest()[:12]
    else:
        pinned_sig = "none"
    return onto_sig, pinned_sig


def _companion_conf_stat(cif_path: Path) -> Tuple[int, int]:
    """Return `(mtime_ns, size)` of the primary sibling confidences file if present."""
    for suffix in ("_confidences.json", "_full_data_0.json", "_pae.npz", "_summary_confidences.json"):
        cp = cif_path.with_name(cif_path.stem + suffix)
        if cp.exists():
            try:
                st = cp.stat()
                return int(st.st_mtime_ns), int(st.st_size)
            except OSError:
                pass
    return 0, 0


def _physics_cache_relpath(cif_path: Path, cache_root: Optional[Path]) -> str:
    """Symlink-immune session-relative cache key (portable across HPC login vs compute mounts)."""
    raw_p = Path(cif_path)
    if cache_root is not None:
        raw_root = Path(cache_root)
        # 1. Lexical abspath match (preserves symlinked user workspace prefix without realpath drift)
        abs_p = Path(os.path.abspath(str(raw_p)))
        abs_r = Path(os.path.abspath(str(raw_root)))
        try:
            return str(abs_p.relative_to(abs_r))
        except ValueError:
            pass
        # 2. Resolved realpath match
        try:
            return str(raw_p.resolve().relative_to(raw_root.resolve()))
        except ValueError:
            pass
        # 3. Cross-mount session tail rebase (e.g. /mnt/share_a/.../run_dir/phase0_t0/x.cif vs /mnt/share_b/.../run_dir)
        root_name = abs_r.name
        parts = abs_p.parts
        if root_name and root_name in parts:
            idx = max(i for i, seg in enumerate(parts) if seg == root_name)
            if idx + 1 < len(parts):
                tail = Path(*parts[idx + 1 :])
                if (abs_r / tail).exists() or not raw_p.exists():
                    return str(tail)
        # 4. Relative path for sibling external-model directories under the same project tree (<= 4 parent hops)
        try:
            rel_sib = os.path.relpath(str(raw_p.resolve()), str(raw_root.resolve()))
            if not rel_sib.startswith("/") and rel_sib.count("..") <= 4:
                return rel_sib
        except ValueError:
            pass
    return str(os.path.abspath(str(raw_p)))


def load_physics_cache(cache_path: Union[str, Path]) -> Dict[str, Any]:
    """Load persisted `<session>/physics_cache.json` safely (auto-invalidates on version bump)."""
    p = Path(cache_path)
    if not p.exists():
        return {"version": PHYSICS_CACHE_VERSION, "entries": {}}
    try:
        data = json.loads(p.read_text())
        if (
            isinstance(data, dict)
            and data.get("version") == PHYSICS_CACHE_VERSION
            and isinstance(data.get("entries"), dict)
        ):
            return data
    except Exception:
        pass
    return {"version": PHYSICS_CACHE_VERSION, "entries": {}}


def save_physics_cache(cache_path: Union[str, Path], cache: Dict[str, Any]) -> None:
    """Atomically write `<session>/physics_cache.json`."""
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(p.name + ".tmp")
    payload = {"version": PHYSICS_CACHE_VERSION, "entries": cache.get("entries", {})}
    tmp_p.write_text(json.dumps(payload, separators=(",", ":")))
    os.replace(tmp_p, p)


def score_interface_physics_cached(
    cif_path: Union[str, Path],
    onto: Dict[str, Any],
    chain_comp: Optional[Dict[str, int]] = None,
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
    pinned_exclude_pairs: Optional[Set[Tuple[int, int]]] = None,
    cache: Optional[Dict[str, Any]] = None,
    cache_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute or retrieve `score_interface_physics` keyed by `(relpath, mtime_ns, size)` & schema sigs."""
    p = Path(cif_path)
    if cache is None or not p.exists():
        return score_interface_physics(
            p,
            onto,
            chain_comp=chain_comp,
            tok_chains=tok_chains,
            tok_res=tok_res,
            pinned_exclude_pairs=pinned_exclude_pairs,
        )

    if cache.get("version") != PHYSICS_CACHE_VERSION:
        cache["version"] = PHYSICS_CACHE_VERSION
        cache["entries"] = {}
        cache["_dirty"] = True

    entries = cache.setdefault("entries", {})
    rel = _physics_cache_relpath(p, cache_root)
    st = p.stat()
    mtime_ns = int(st.st_mtime_ns)
    size = int(st.st_size)
    conf_mtime_ns, conf_size = _companion_conf_stat(p)
    onto_sig, pinned_sig = physics_cache_signatures(
        onto,
        pinned_exclude_pairs,
        chain_comp=chain_comp,
        n_tokens=len(tok_chains or ()),
    )

    rec_entry = entries.get(rel)
    if (
        isinstance(rec_entry, dict)
        and rec_entry.get("schema_ver") == PHYSICS_CACHE_VERSION
        and rec_entry.get("mtime_ns") == mtime_ns
        and rec_entry.get("size") == size
        and rec_entry.get("conf_mtime_ns", 0) == conf_mtime_ns
        and rec_entry.get("conf_size", 0) == conf_size
        and rec_entry.get("onto_sig") == onto_sig
        and rec_entry.get("pinned_sig") == pinned_sig
        and isinstance(rec_entry.get("physics"), dict)
    ):
        return dict(rec_entry["physics"])

    phys = score_interface_physics(
        p,
        onto,
        chain_comp=chain_comp,
        tok_chains=tok_chains,
        tok_res=tok_res,
        pinned_exclude_pairs=pinned_exclude_pairs,
    )
    entries[rel] = {
        "schema_ver": PHYSICS_CACHE_VERSION,
        "mtime_ns": mtime_ns,
        "size": size,
        "conf_mtime_ns": conf_mtime_ns,
        "conf_size": conf_size,
        "onto_sig": onto_sig,
        "pinned_sig": pinned_sig,
        "physics": dict(phys),
    }
    cache["_dirty"] = True
    return phys


def _score_physics_worker_task(
    args: Tuple[
        str,
        Dict[str, Any],
        Optional[Dict[str, int]],
        Optional[List[str]],
        Optional[List[int]],
        Optional[List[Tuple[int, int]]],
    ],
) -> Tuple[str, Dict[str, Any]]:
    """Top-level multiprocessing worker for parallel cold-cache CIF physics scoring."""
    cif_s, onto, chain_comp, tok_chains, tok_res, pin_list = args
    pin_set = set(pin_list) if pin_list else None
    res = score_interface_physics(
        Path(cif_s),
        onto,
        chain_comp=chain_comp,
        tok_chains=tok_chains,
        tok_res=tok_res,
        pinned_exclude_pairs=pin_set,
    )
    return cif_s, res


def score_interface_physics_batch_cached(
    cif_paths: Sequence[Union[str, Path]],
    onto: Dict[str, Any],
    chain_comp: Optional[Dict[str, int]] = None,
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
    pinned_exclude_pairs: Optional[Set[Tuple[int, int]]] = None,
    cache: Optional[Dict[str, Any]] = None,
    cache_root: Optional[Path] = None,
    parallel_threshold: int = 16,
    max_workers: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Batch-score CIF physics using cache hits first and parallel workers on large cold batches."""
    import concurrent.futures

    results: Dict[str, Dict[str, Any]] = {}
    unique_paths: List[Path] = []
    seen_s: Set[str] = set()
    for cp in cif_paths:
        s = str(cp)
        if s not in seen_s and Path(cp).exists():
            seen_s.add(s)
            unique_paths.append(Path(cp))

    if not unique_paths:
        return results

    if cache is not None and cache.get("version") != PHYSICS_CACHE_VERSION:
        cache["version"] = PHYSICS_CACHE_VERSION
        cache["entries"] = {}
        cache["_dirty"] = True

    entries = cache.setdefault("entries", {}) if cache is not None else None
    onto_sig, pinned_sig = physics_cache_signatures(
        onto,
        pinned_exclude_pairs,
        chain_comp=chain_comp,
        n_tokens=len(tok_chains or ()),
    )

    misses: List[Tuple[Path, str, int, int, int, int]] = []
    for p in unique_paths:
        if entries is not None:
            rel = _physics_cache_relpath(p, cache_root)
            st = p.stat()
            mtime_ns, size = int(st.st_mtime_ns), int(st.st_size)
            cm_ns, c_sz = _companion_conf_stat(p)
            rec_entry = entries.get(rel)
            if (
                isinstance(rec_entry, dict)
                and rec_entry.get("schema_ver") == PHYSICS_CACHE_VERSION
                and rec_entry.get("mtime_ns") == mtime_ns
                and rec_entry.get("size") == size
                and rec_entry.get("conf_mtime_ns", 0) == cm_ns
                and rec_entry.get("conf_size", 0) == c_sz
                and rec_entry.get("onto_sig") == onto_sig
                and rec_entry.get("pinned_sig") == pinned_sig
                and isinstance(rec_entry.get("physics"), dict)
            ):
                results[str(p)] = dict(rec_entry["physics"])
                continue
            misses.append((p, rel, mtime_ns, size, cm_ns, c_sz))
        else:
            misses.append((p, str(p), 0, 0, 0, 0))

    if not misses:
        return results

    is_mocked = hasattr(score_interface_physics, "_mock_name") or hasattr(score_interface_physics, "assert_called")
    eff_workers = min(int(max_workers or min(8, os.cpu_count() or 4)), len(misses))

    if len(misses) >= max(2, int(parallel_threshold)) and eff_workers >= 2 and not is_mocked:
        tc_list = list(tok_chains) if tok_chains is not None else None
        tr_list = [int(x) for x in tok_res] if tok_res is not None else None
        pin_list = sorted(pinned_exclude_pairs) if pinned_exclude_pairs else None
        tasks = [
            (str(m[0]), onto, dict(chain_comp) if chain_comp else None, tc_list, tr_list, pin_list)
            for m in misses
        ]
        computed: Dict[str, Dict[str, Any]] = {}
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers) as ex:
                for cif_s, phys in ex.map(_score_physics_worker_task, tasks, chunksize=max(1, len(tasks) // (eff_workers * 2))):
                    computed[cif_s] = phys
        except Exception:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
                for cif_s, phys in ex.map(_score_physics_worker_task, tasks):
                    computed[cif_s] = phys

        for p, rel, mtime_ns, size, cm_ns, c_sz in misses:
            phys = computed.get(str(p))
            if phys is None:
                phys = score_interface_physics(
                    p, onto, chain_comp=chain_comp, tok_chains=tok_chains, tok_res=tok_res,
                    pinned_exclude_pairs=pinned_exclude_pairs,
                )
            results[str(p)] = phys
            if entries is not None and cache is not None:
                entries[rel] = {
                    "schema_ver": PHYSICS_CACHE_VERSION,
                    "mtime_ns": mtime_ns,
                    "size": size,
                    "conf_mtime_ns": cm_ns,
                    "conf_size": c_sz,
                    "onto_sig": onto_sig,
                    "pinned_sig": pinned_sig,
                    "physics": dict(phys),
                }
                cache["_dirty"] = True
    else:
        for p, _, _, _, _, _ in misses:
            results[str(p)] = score_interface_physics_cached(
                p,
                onto,
                chain_comp=chain_comp,
                tok_chains=tok_chains,
                tok_res=tok_res,
                pinned_exclude_pairs=pinned_exclude_pairs,
                cache=cache,
                cache_root=cache_root,
            )

    return results
