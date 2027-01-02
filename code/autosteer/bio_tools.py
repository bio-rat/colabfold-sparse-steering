"""Deterministic sequence, MSA, 3D surface, biophysics-audit, and two-regime tools.

Provides the `probe_biology` dossier and reusable low-level biological feature
extractors for closed-loop AI-agent attention steering.

Zero external dependencies beyond Python stdlib, NumPy, and `.geometry`.
"""
from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .geometry import (
    IG_V_DOMAIN_RE,
    MAX_ASA_TIEN,
    VDW_RADII,
    average_linkage_clusters,
    build_chain_component_map,
    build_token_grid,
    compress_residue_list,
    compute_focal_rg,
    compute_msa_conservation,
    compute_token_plddt,
    compute_token_rep_xyz,
    detect_ig_v_domain,
    extract_exact2d_pairs,
    focal_rmsd_between,
    focal_rmsd_between_symmetric,
    infer_rigid_components,
    map_atoms_to_tokens,
    parse_cif_atoms,
    parse_job_ontology,
    seq_asym_id,
)

# Kyte-Doolittle hydropathy scale for transmembrane & signal peptide analysis
KD_HYDROPATHY: Dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# General PROSITE-grade biochemical sequence motifs (100% general, modality-driven)
SEQUENCE_MOTIFS: Tuple[Tuple[str, str, str], ...] = (
    ("metallo_beta_lactamase_HxHxD", "catalytic_metal", r"H.H.D"),
    ("zinc_metalloprotease_HEXXH", "catalytic_metal", r"HE..H"),
    ("aspartic_protease_DTG", "catalytic_protease", r"DTG"),
    ("walker_A_p_loop", "nucleotide_binding", r"G....GK[TS]"),
    ("rossmann_GxGxxG", "nucleotide_binding", r"G.G..G"),
    ("picornavirus_rna_KFRDI", "rna_binding", r"[KR]FRD[ILV]"),
    ("c2h2_zinc_finger", "nucleic_acid_zinc_finger", r"C.{2,4}C.{3}[LIVMFYWC].{8}H.{3,5}H"),
    ("rrm_rnp1", "rna_binding", r"[RK]G[FY][GA][FY][ILV].[FY]"),
    ("n_glycosylation", "post_translational_mod", r"N[^P][ST]"),
    ("dead_box_helicase", "helicase_atpase", r"DEAD|DEAH"),
)

# Catalytic signatures used for zymogen pro-peptide detection:
# - Strong multi-residue protease/hydrolase active-site motifs
# - Broad 3-aa motifs (`D[TS]G`, `G.S.G`) accepted ONLY with independent precursor evidence
#   (secretory signal peptide `signal_end > 0` or measured T0 pro-segment/linker pLDDT disorder)
_STRONG_ZYMOGEN_CATALYTIC_RE = re.compile(
    r"DTG[ST][ST]|H.H.D|HE[LMFYWIAV].H|HE..H|Q.{3}[GA].CW|[DN]SGGP|GDSGG"
)
_BROAD_ZYMOGEN_CATALYTIC_RE = re.compile(r"D[TS]G|G.S.G")
_FURIN_RE = re.compile(r"R.[KR]R+")
_DIBASIC_RE = re.compile(r"[KR]{2,}")
_FLEX_LINKER_RE = re.compile(r"[GSP]{5,}")


# ---------------------------------------------------------------------------
# 1. Deterministic 1-Indexed Sequence & MSA Extractors
# ---------------------------------------------------------------------------
def detect_ig_cdrs_and_framework(seq: str) -> Dict[str, Any]:
    """Identify Ig V-domain CDR1/CDR2/CDR3 and framework residues (1-indexed).

    Uses conserved sequence anchors Cys23, Trp41, and [YFH].?C...([WFY]G.G)
    covering VH, VL, and VHH domains.
    """
    seq_u = (seq or "").strip().upper()
    L = len(seq_u)
    empty_out = {
        "is_ig_v": False,
        "cdr1": [],
        "cdr2": [],
        "cdr3": [],
        "cdrs": [],
        "framework": list(range(1, L + 1)),
        "cdr3_seq": "",
    }
    if L < 80:
        return empty_out

    v_dom = detect_ig_v_domain(seq_u)
    m3 = re.search(r"([YFH].?C)(.{4,28}?)([WFY]G.G)", seq_u)
    if v_dom is None and m3 is None:
        return empty_out

    if m3 is not None:
        cdr3_start = m3.start(2) + 1  # 1-indexed first residue after conserved Cys
        cdr3_end = m3.end(2)          # 1-indexed inclusive
    else:
        m_ig = IG_V_DOMAIN_RE.search(seq_u)
        if m_ig is None:
            return empty_out
        cdr3_start = max(1, m_ig.end() - 14)
        cdr3_end = max(cdr3_start, m_ig.end() - 4)

    # Locate conserved Cys23 and Trp41 upstream of CDR3
    search_prefix = seq_u[: max(0, cdr3_start - 35)]
    c1_idx = -1
    w1_idx = -1
    for mw in re.finditer(r"W[YFIHVLM][RQKL]", search_prefix):
        lo = max(0, mw.start() - 22)
        hi = max(0, mw.start() - 8)
        sub = search_prefix[lo:hi]
        c_pos = sub.rfind("C")
        if c_pos >= 0:
            c1_idx = lo + c_pos + 1
            w1_idx = mw.start() + 1
            break

    if c1_idx < 0:
        m_ig = IG_V_DOMAIN_RE.search(seq_u)
        if m_ig is not None:
            c1_idx = m_ig.start() + 1
            w_rel = seq_u[m_ig.start() + 8 : m_ig.start() + 24].find("W")
            w1_idx = (m_ig.start() + 9 + w_rel) if w_rel >= 0 else (c1_idx + 15)
        elif v_dom is None:
            return empty_out
        else:
            c1_idx, w1_idx = 23, 38

    cdr1_start = max(1, min(L, c1_idx + 4))
    cdr1_end = max(cdr1_start, min(L, w1_idx - 2))
    cdr2_start = max(cdr1_end + 1, min(L, w1_idx + 14))
    cdr2_end = min(L, cdr3_start - 2, cdr2_start + 9)

    cdr1 = list(range(cdr1_start, cdr1_end + 1)) if cdr1_start <= cdr1_end else []
    cdr2 = list(range(cdr2_start, cdr2_end + 1)) if cdr2_start <= cdr2_end else []
    cdr3 = list(range(max(1, cdr3_start), min(L, cdr3_end) + 1))
    cdr_set = set(cdr1) | set(cdr2) | set(cdr3)
    cdrs = sorted(cdr_set)
    framework = [r for r in range(1, L + 1) if r not in cdr_set]
    cdr3_seq = seq_u[cdr3[0] - 1 : cdr3[-1]] if cdr3 else ""

    return {
        "is_ig_v": True,
        "cdr1": cdr1,
        "cdr2": cdr2,
        "cdr3": cdr3,
        "cdrs": cdrs,
        "framework": framework,
        "cdr3_seq": cdr3_seq,
    }


def detect_signal_peptide_span(seq: str, max_len: int = 32) -> List[int]:
    """Detect N-terminal hydrophobic H-region + small-neutral C-region ([AGST].[AGST])."""
    seq_u = (seq or "").strip().upper()
    L = len(seq_u)
    if L < 18:
        return []
    head = seq_u[: min(L, max_len)]
    vals = np.array([KD_HYDROPATHY.get(ch, 0.0) for ch in head], dtype=np.float64)
    win = 9
    if len(vals) < win + 2:
        return []
    kernel = np.ones(win, dtype=np.float64) / float(win)
    smooth = np.convolve(vals, kernel, mode="valid")
    best_idx = int(np.argmax(smooth))
    if float(smooth[best_idx]) < 1.8 or best_idx > 14:
        return []

    # End of hydrophobic H-region
    h_end = best_idx + win
    while h_end < len(head) and vals[h_end] > 0.5:
        h_end += 1

    # Search for von Heijne (-3, -1) small-neutral C-region cleavage motif [AGST].[AGST]
    c_search_lo = max(10, h_end - 2)
    c_search_hi = min(len(head), h_end + 8)
    m_clv = re.search(r"[AGST].[AGST]", head[c_search_lo:c_search_hi])
    if m_clv is not None:
        cleave = c_search_lo + m_clv.end()
    else:
        cleave = min(len(head), h_end + 4)

    if cleave < 14 or cleave > max_len:
        return []
    return list(range(1, cleave + 1))


def detect_tm_and_named_loops(
    seq: str,
    window: int = 19,
    threshold: float = 1.5,
    n_term_side: str = "extra",
    trim_rim: int = 3,
) -> Dict[str, Any]:
    """Detect transmembrane helices, trimmed `tm_core`, and individual named loops.

    Distinguishes N-terminal signal peptides (`s <= 5, e <= 30`) from TM helices,
    trims `trim_rim` residues off each TM helix end for `tm_core` so soluble loop
    entrances remain open, and labels loops individually (`N_term`, `ECL1`, `ICL1`,
    ..., `C_term`).
    """
    seq_u = (seq or "").strip().upper()
    L = len(seq_u)
    side_0 = "intra" if str(n_term_side).lower().startswith("intra") else "extra"
    if L < window:
        return {
            "is_membrane": False,
            "n_tm": 0,
            "tm_helices": [],
            "signal_peptide": detect_signal_peptide_span(seq_u),
            "tm_full": [],
            "tm_core": [],
            "named_loops": {},
            "extra_all": [],
            "intra_all": [],
        }

    vals = np.array([KD_HYDROPATHY.get(ch, 0.0) for ch in seq_u], dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    smooth = np.convolve(vals, kernel, mode="valid")
    half = window // 2

    # Identify contiguous center runs where sliding KD average >= threshold
    center_runs: List[Tuple[int, int]] = []
    in_run = False
    r_start = 0
    for i, sc in enumerate(smooth):
        c = i + half
        if sc >= threshold and not in_run:
            r_start = c
            in_run = True
        elif sc < threshold and in_run:
            center_runs.append((r_start, c - 1))
            in_run = False
    if in_run:
        center_runs.append((r_start, len(smooth) - 1 + half))

    # Split overly wide merged center runs (>24 aa of centers) at deep hydropathy troughs
    split_runs: List[Tuple[int, int]] = []
    for cs, ce in center_runs:
        if ce - cs + 1 > 24:
            sub_s = smooth[cs - half : ce - half + 1]
            # Look for interior local minimum significantly below local maxima
            trough_rel = int(np.argmin(sub_s[6:-6])) + 6 if len(sub_s) > 14 else -1
            if trough_rel > 0:
                left_pk = float(np.max(sub_s[:trough_rel]))
                right_pk = float(np.max(sub_s[trough_rel + 1 :]))
                if float(sub_s[trough_rel]) < min(left_pk, right_pk) - 0.6:
                    split_c = cs + trough_rel
                    split_runs.append((cs, split_c - 1))
                    split_runs.append((split_c + 1, ce))
                    continue
        split_runs.append((cs, ce))

    # Expand each center run to helix span and trim strongly polar loop residues
    raw_spans: List[Tuple[int, int]] = []
    for cs, ce in split_runs:
        lo = max(0, cs - half)
        hi = min(L - 1, ce + half)
        while lo < cs and vals[lo] < -0.5:
            lo += 1
        while hi > ce and vals[hi] < -0.5:
            hi -= 1
        # Enforce non-overlap with previous helix at minimum-hydropathy boundary
        if raw_spans and lo <= raw_spans[-1][1] - 1:
            prev_lo, prev_hi = raw_spans[-1]
            mid_lo = max(prev_lo + 10, lo)
            mid_hi = min(hi - 10, prev_hi - 1)
            if mid_lo <= mid_hi:
                cut = mid_lo + int(np.argmin(vals[mid_lo : mid_hi + 1]))
                raw_spans[-1] = (prev_lo, max(prev_lo, cut))
                lo = min(hi, cut + 1)
        if hi - lo + 1 >= 15:
            raw_spans.append((lo + 1, hi + 1))  # 1-indexed inclusive

    # Distinguish N-terminal signal peptide (s <= 5, e <= 30) from TM helices
    sig_pep: List[int] = []
    tm_helices: List[Tuple[int, int]] = list(raw_spans)
    if tm_helices and tm_helices[0][0] <= 5 and tm_helices[0][1] <= 30:
        sp_cand = detect_signal_peptide_span(seq_u)
        sp_end = max(tm_helices[0][1], sp_cand[-1] if sp_cand else 0)
        sig_pep = list(range(1, min(L, sp_end) + 1))
        tm_helices = tm_helices[1:]
    else:
        sig_pep = detect_signal_peptide_span(seq_u)
        if sig_pep and tm_helices and tm_helices[0][0] <= sig_pep[-1]:
            # Avoid overlapping signal peptide with TM1
            if tm_helices[0][1] <= 30:
                tm_helices = tm_helices[1:]

    tm_full: List[int] = []
    tm_core: List[int] = []
    for lo, hi in tm_helices:
        tm_full.extend(range(lo, hi + 1))
        c_lo = lo + max(0, int(trim_rim))
        c_hi = hi - max(0, int(trim_rim))
        if c_lo <= c_hi:
            tm_core.extend(range(c_lo, c_hi + 1))
        else:
            mid = (lo + hi) // 2
            tm_core.append(mid)

    named_loops: Dict[str, List[int]] = {}
    extra_all: List[int] = []
    intra_all: List[int] = []

    if tm_helices:
        cur_side = side_0
        prev = (sig_pep[-1] + 1) if sig_pep else 1
        ecl_idx = 0
        icl_idx = 0
        for idx_h, (s, e) in enumerate(tm_helices):
            if s > prev:
                res_span = list(range(prev, s))
                if idx_h == 0:
                    lname = "N_term"
                elif cur_side == "extra":
                    ecl_idx += 1
                    lname = f"ECL{ecl_idx}"
                else:
                    icl_idx += 1
                    lname = f"ICL{icl_idx}"
                named_loops[lname] = res_span
                if cur_side == "extra":
                    extra_all.extend(res_span)
                else:
                    intra_all.extend(res_span)
            cur_side = "intra" if cur_side == "extra" else "extra"
            prev = e + 1
        if prev <= L:
            c_span = list(range(prev, L + 1))
            named_loops["C_term"] = c_span
            if cur_side == "extra":
                extra_all.extend(c_span)
            else:
                intra_all.extend(c_span)

    return {
        "is_membrane": bool(tm_helices),
        "is_beta_barrel": False,
        "n_tm": len(tm_helices),
        "tm_helices": tm_helices,
        "barrel_strands": [],
        "signal_peptide": sig_pep,
        "tm_full": sorted(set(tm_full)),
        "tm_core": sorted(set(tm_core)),
        "named_loops": named_loops,
        "extra_all": sorted(set(extra_all)),
        "intra_all": sorted(set(intra_all)),
    }


def detect_beta_barrel_membrane(
    seq: str,
    chain_atoms: Optional[Sequence[Dict[str, Any]]] = None,
    uniprot_features: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Detect outer-membrane transmembrane beta-barrel topology (OMPs / VDAC / Tom40 / porins).

    Uses three complementary general signals (zero target-specific rules):
      1. Online UniProt mapped `Transmembrane` annotations (`Beta stranded` or >= 8 short TM strands).
      2. 3D `T0` cylindrical beta-barrel geometry + inside-out amphipathic hydropathy
         (>= 8 extended beta-strands around a central pore axis where lipid-facing outward CB-CA
         vectors are significantly more hydrophobic than pore-facing inward residues:
         `kd_out - kd_in >= 0.60` and `kd_out >= 0.25`, cleanly rejecting soluble beta-barrels
         like GFP/lipocalins whose exterior is hydrophilic).
      3. Sequence-only amphipathic beta-dyad repeat fallback (>= 11 alternating hydrophobic/polar
         10-aa beta-strand windows without long hydrophobic alpha-helices).
    """
    seq_u = (seq or "").strip().upper()
    L = len(seq_u)
    empty = {"is_beta_barrel": False, "barrel_strands": [], "barrel_core": [], "source": "none"}
    if L < 140:
        return empty

    # 1. Online UniProt feature check
    if uniprot_features:
        tm_strands: List[Tuple[int, int]] = []
        has_beta_kw = False
        for mf in uniprot_features:
            ftype = str(mf.get("feature_type", "") or "").lower()
            desc = str(mf.get("description", "") or "").lower()
            if "transmembrane" in ftype:
                tres = sorted(int(r) for r in (mf.get("target_residues") or []) if 1 <= int(r) <= L)
                if tres:
                    tm_strands.append((tres[0], tres[-1]))
                if "beta" in desc or "strand" in desc:
                    has_beta_kw = True
        short_strands = [(a, b) for a, b in tm_strands if 6 <= (b - a + 1) <= 18]
        if (has_beta_kw and len(tm_strands) >= 6) or len(short_strands) >= 8:
            core: List[int] = []
            for a, b in (short_strands if len(short_strands) >= 6 else tm_strands):
                lo, hi = (a + 1, b - 1) if (b - a + 1) >= 7 else (a, b)
                core.extend(range(lo, hi + 1))
            return {
                "is_beta_barrel": True,
                "barrel_strands": tm_strands,
                "barrel_core": sorted(set(core)),
                "source": "uniprot_tm_beta",
            }

    # 2. 3D T0 cylindrical inside-out amphipathic beta-barrel check
    if chain_atoms:
        ca_by_r: Dict[int, np.ndarray] = {}
        cb_by_r: Dict[int, np.ndarray] = {}
        pld_by_r: Dict[int, float] = {}
        for a in chain_atoms:
            r = int(a.get("seq", 0))
            if not (1 <= r <= L):
                continue
            an = a.get("name", "")
            if an == "CA":
                ca_by_r[r] = np.asarray(a["xyz"], dtype=np.float64)
                pld_by_r[r] = float(a.get("b", 80.0))
            elif an == "CB":
                cb_by_r[r] = np.asarray(a["xyz"], dtype=np.float64)

        folded_rs = [r for r in sorted(ca_by_r) if pld_by_r.get(r, 80.0) >= 55.0]
        if len(folded_rs) >= 120:
            # Extended beta-strand residues: d(CA_{i-1}, CA_{i+1}) in [5.95, 7.55] A (alpha-helix is ~5.1-5.5 A)
            ext_mask = np.zeros(L + 1, dtype=bool)
            for r in range(2, L):
                if (r - 1) in ca_by_r and (r + 1) in ca_by_r and pld_by_r.get(r, 80.0) >= 55.0:
                    d2_step = float(np.linalg.norm(ca_by_r[r + 1] - ca_by_r[r - 1]))
                    if 5.95 <= d2_step <= 7.55:
                        ext_mask[r] = True

            strands: List[Tuple[int, int]] = []
            s0 = -1
            for r in range(1, L + 1):
                if ext_mask[r] and s0 < 0:
                    s0 = r
                elif not ext_mask[r] and s0 > 0:
                    if r - s0 >= 6:
                        strands.append((max(1, s0 - 1), min(L, r)))
                    s0 = -1
            if s0 > 0 and (L + 1 - s0) >= 6:
                strands.append((max(1, s0 - 1), L))

            if len(strands) >= 8:
                strand_rs = [r for a, b in strands for r in range(a, b + 1) if r in ca_by_r]
                pts = np.stack([ca_by_r[r] for r in strand_rs], axis=0)
                center = pts.mean(axis=0)
                # Estimate barrel pore axis: average unit strand direction vector (aligned consistently)
                s_dirs: List[np.ndarray] = []
                for a, b in strands:
                    if a in ca_by_r and b in ca_by_r:
                        v = ca_by_r[b] - ca_by_r[a]
                        nv = float(np.linalg.norm(v))
                        if nv > 3.0:
                            v = v / nv
                            if s_dirs and float(np.dot(v, s_dirs[0])) < 0.0:
                                v = -v
                            s_dirs.append(v)
                if len(s_dirs) >= 8:
                    axis = np.mean(np.stack(s_dirs, axis=0), axis=0)
                    na = float(np.linalg.norm(axis))
                    if na > 1e-6:
                        axis = axis / na
                        rel = pts - center[None, :]
                        radial_vecs = rel - (rel @ axis)[:, None] * axis[None, :]
                        radii = np.linalg.norm(radial_vecs, axis=1)
                        med_r = float(np.median(radii))
                        iqr_r = float(np.quantile(radii, 0.75) - np.quantile(radii, 0.25))
                        if 8.5 <= med_r <= 24.0 and iqr_r <= 0.55 * med_r:
                            kd_out: List[float] = []
                            kd_in: List[float] = []
                            out_core: List[int] = []
                            for idx_r, r in enumerate(strand_rs):
                                if r not in cb_by_r or radii[idx_r] < 3.0:
                                    continue
                                r_hat = radial_vecs[idx_r] / radii[idx_r]
                                sc_vec = cb_by_r[r] - ca_by_r[r]
                                ns = float(np.linalg.norm(sc_vec))
                                if ns < 0.5:
                                    continue
                                cos_out = float(np.dot(sc_vec / ns, r_hat))
                                kd_v = KD_HYDROPATHY.get(seq_u[r - 1], 0.0)
                                if cos_out >= 0.25:
                                    kd_out.append(kd_v)
                                    out_core.append(r)
                                elif cos_out <= -0.25:
                                    kd_in.append(kd_v)
                            if len(kd_out) >= 15 and len(kd_in) >= 12:
                                m_out = float(np.mean(kd_out))
                                m_in = float(np.mean(kd_in))
                                if (m_out - m_in) >= 0.60 and m_out >= 0.25:
                                    return {
                                        "is_beta_barrel": True,
                                        "barrel_strands": strands,
                                        "barrel_core": sorted(set(out_core)),
                                        "kd_out": round(m_out, 3),
                                        "kd_in": round(m_in, 3),
                                        "source": "t0_cylindrical_inside_out_beta_barrel",
                                    }
            # Folded 3D T0 coordinates were available and did NOT satisfy inside-out membrane beta-barrel geometry
            return empty

    # 3. Sequence-only amphipathic alternating beta-dyad fallback (ONLY when T0 3D coords are absent)
    if not chain_atoms and not detect_tm_and_named_loops(seq_u)["tm_helices"] and 160 <= L <= 950:
        hyd_set = set("VILMFYWA")
        pol_set = set("STNQDEKRHG")
        dyad_windows: List[Tuple[int, int]] = []
        r_cursor = 0
        while r_cursor <= L - 10:
            win = seq_u[r_cursor : r_cursor + 10]
            even_h = sum(1 for c in win[0::2] if c in hyd_set)
            odd_p = sum(1 for c in win[1::2] if c in pol_set)
            odd_h = sum(1 for c in win[1::2] if c in hyd_set)
            even_p = sum(1 for c in win[0::2] if c in pol_set)
            best_alt = max(even_h + odd_p, odd_h + even_p)
            if best_alt >= 9 and win.count("P") <= 1:
                dyad_windows.append((r_cursor + 1, r_cursor + 10))
                r_cursor += 12
            else:
                r_cursor += 1
        if len(dyad_windows) >= 11:
            return {
                "is_beta_barrel": True,
                "barrel_strands": dyad_windows,
                "barrel_core": [],
                "source": "seq_amphipathic_beta_dyads",
            }

    return empty


def detect_propeptide(
    seq: str,
    t0_plddt: Optional[np.ndarray] = None,
    signal_end: int = 0,
) -> List[int]:
    """Detect a cleaved N-terminal zymogen pro-peptide / pro-domain (30..100 aa).

    General anti-false-positive rules (preventing folded globular N-terminal domains
    such as Ubl, SH3, PH, or PDZ domains from being misflagged as cleaved zymogens):
      1. Requires a genuine downstream protease/hydrolase catalytic motif; short 3-aa
         motifs (`D[TS]G`, `G.S.G`, ~17% random background in 450-aa proteins) are only
         accepted alongside a secretory signal peptide (`signal_end > 0`) or measured
         `T0` pLDDT disorder on the pro-segment/activation linker.
      2. When `t0_plddt` is available, requires actual pro-segment (`mean < 70`) or
         cleavage-linker (`local < 65`) disorder relative to a folded mature core
         (`>= 65` or `+10` pLDDT jump) — never pinning a well-folded globular N-terminal domain.
      3. Without `t0_plddt` (sequence-only pre-T0 mode), requires secretory `Pre-Pro-Enzyme`
         topology (`signal_end > 0`) or a canonical 4-residue furin/pro-convertase site
         (`R.[KR]R`) upstream of a high-specificity protease catalytic motif.
    """
    seq_u = (seq or "").strip().upper()
    L = len(seq_u)
    has_signal = int(signal_end) > 0
    start_res = max(1, int(signal_end) + 1)
    if L - start_res + 1 < 80:
        return []

    plddt_arr = np.asarray(t0_plddt, dtype=np.float64) if (t0_plddt is not None and len(t0_plddt) > 0) else None

    # Locate downstream protease/hydrolase catalytic motif beyond minimum 35 aa pro-segment
    cat_pos: Optional[int] = None
    has_strong_cat = False
    for m in _STRONG_ZYMOGEN_CATALYTIC_RE.finditer(seq_u):
        pos_1 = m.start() + 1
        if pos_1 >= start_res + 35:
            cat_pos = pos_1
            has_strong_cat = True
            break
    if cat_pos is None and (has_signal or plddt_arr is not None):
        for m in _BROAD_ZYMOGEN_CATALYTIC_RE.finditer(seq_u):
            pos_1 = m.start() + 1
            if pos_1 >= start_res + 35:
                cat_pos = pos_1
                break
    if cat_pos is None:
        return []

    # Allowed inclusive end of pro-peptide: 30..100 aa long and before catalytic motif
    win_lo = start_res + 29
    win_hi = min(start_res + 99, cat_pos - 4, L - 30)
    if win_lo > win_hi:
        return []

    def _passes_t0_disorder_gate(end_1: int) -> bool:
        if plddt_arr is None or len(plddt_arr) < min(L, end_1 + 10):
            return True
        pro_seg = plddt_arr[start_res - 1 : end_1]
        bnd_seg = plddt_arr[max(start_res - 1, end_1 - 4) : min(len(plddt_arr), end_1 + 2)]
        mat_seg = plddt_arr[end_1 : min(len(plddt_arr), end_1 + 30)]
        if len(pro_seg) == 0 or len(mat_seg) == 0:
            return True
        pro_mean = float(np.mean(pro_seg))
        bnd_mean = float(np.mean(bnd_seg)) if len(bnd_seg) > 0 else pro_mean
        mat_mean = float(np.mean(mat_seg))
        # Well-folded N-terminal domain with ordered linker is NOT a cleaved pro-peptide
        return bool((pro_mean < 70.0 or bnd_mean < 65.0) and (mat_mean >= 65.0 or (mat_mean - pro_mean) >= 10.0))

    # Priority 1: Furin (`R.[KR]R`) or dibasic (`[KR][KR]`) activation site in 30..100 aa boundary window
    search_sub = seq_u[max(0, win_lo - 4) : win_hi]
    sub_offset = max(0, win_lo - 4)
    furin_ends = [
        sub_offset + m.end()
        for m in _FURIN_RE.finditer(search_sub)
        if win_lo <= (sub_offset + m.end()) <= win_hi
    ]
    dibasic_ends = [
        sub_offset + m.end()
        for m in _DIBASIC_RE.finditer(search_sub)
        if win_lo <= (sub_offset + m.end()) <= win_hi
    ]

    # Without T0 structure (`plddt_arr is None`) and without a secretory signal peptide (`not has_signal`),
    # only accept canonical 4-residue furin cleavage paired with a strong protease catalytic motif.
    cand_cleave_ends = (
        dibasic_ends
        if (has_signal or plddt_arr is not None)
        else (furin_ends if has_strong_cat else [])
    )
    if cand_cleave_ends:
        if plddt_arr is not None and len(plddt_arr) >= win_hi:
            valid_ends = [r for r in cand_cleave_ends if _passes_t0_disorder_gate(r)]
            if valid_ends:
                best_end = min(
                    valid_ends,
                    key=lambda r: float(
                        np.mean(plddt_arr[max(0, r - 3) : min(len(plddt_arr), r + 3)])
                    ),
                )
                return list(range(start_res, best_end + 1))
        else:
            best_end = cand_cleave_ends[-1]
            return list(range(start_res, best_end + 1))

    # Priority 2: Low-pLDDT boundary (<65) preceding a well-folded mature domain (>=70)
    if plddt_arr is not None and len(plddt_arr) >= min(L, win_hi + 15):
        best_boundary: Optional[int] = None
        for r in range(win_lo, win_hi + 1):
            local_low = plddt_arr[max(0, r - 3) : r]
            mature_head = plddt_arr[r : min(len(plddt_arr), r + 20)]
            if (
                len(local_low) >= 2
                and len(mature_head) >= 10
                and float(np.mean(local_low)) < 65.0
                and float(np.mean(mature_head)) >= 70.0
            ):
                best_boundary = r
        if best_boundary is not None:
            return list(range(start_res, best_boundary + 1))

    # Priority 3: Explicit flexible activation linker ([GSP]{5,}) when signal_end > 0 or T0 disorder confirmed
    if has_signal or plddt_arr is not None:
        m_flex = _FLEX_LINKER_RE.search(seq_u[win_lo - 1 : win_hi])
        if m_flex is not None:
            end_1 = (win_lo - 1) + m_flex.end()
            if win_lo <= end_1 <= win_hi and _passes_t0_disorder_gate(end_1):
                return list(range(start_res, end_1 + 1))

    return []


def scan_sequence_motifs(seq: str) -> List[Dict[str, Any]]:
    """Scan general PROSITE-grade biochemical motifs (1-indexed inclusive spans)."""
    seq_u = (seq or "").strip().upper()
    hits: List[Dict[str, Any]] = []
    for name, category, pattern in SEQUENCE_MOTIFS:
        for m in re.finditer(pattern, seq_u):
            s = m.start() + 1
            e = m.end()
            hits.append({
                "name": name,
                "category": category,
                "pattern": pattern,
                "start": s,
                "end": e,
                "residues": list(range(s, e + 1)),
                "match": m.group(0),
            })
    hits.sort(key=lambda h: (h["start"], h["name"]))
    return hits


def _parse_a3m_sequences(msa_txt: str, query_len: int, max_sample: int = 256) -> Tuple[int, List[str]]:
    """Count total FASTA/A3M entries and return up to `max_sample` cleaned aligned strings."""
    if not msa_txt:
        return 0, []
    total = 0
    aligned: List[str] = []
    cur: List[str] = []
    for ln in msa_txt.splitlines():
        if ln.startswith(">"):
            if cur and len(aligned) < max_sample:
                s_clean = "".join(c for c in "".join(cur) if not c.islower())
                if len(s_clean) == query_len:
                    aligned.append(s_clean)
            cur = []
            total += 1
        else:
            if len(aligned) < max_sample:
                cur.append(ln.strip())
    if cur and len(aligned) < max_sample:
        s_clean = "".join(c for c in "".join(cur) if not c.islower())
        if len(s_clean) == query_len:
            aligned.append(s_clean)
    return total, aligned


def _estimate_neff(aligned: Sequence[str], n_total: int, id_thresh: float = 0.80) -> float:
    """Fast vectorized Meff/Neff approximation at 80% sequence identity."""
    m = len(aligned)
    if m == 0:
        return float(max(0, n_total))
    if m == 1:
        return 1.0
    L = len(aligned[0])
    if L == 0:
        return float(m)
    arr = np.array([list(s.encode("ascii", "replace")) for s in aligned], dtype=np.uint8)
    # Pairwise identity matrix over M <= 256 sequences
    eq = arr[:, None, :] == arr[None, :, :]
    non_gap = arr != ord("-")
    valid_pair = non_gap[:, None, :] | non_gap[None, :, :]
    denom = np.maximum(1, np.sum(valid_pair, axis=-1))
    seq_id = np.sum(eq & valid_pair, axis=-1) / denom
    nbr_cnt = np.maximum(1, np.sum(seq_id >= id_thresh, axis=-1))
    neff_sample = float(np.sum(1.0 / nbr_cnt))
    if n_total > m:
        # Conservative sublinear extrapolation beyond sampled 256 sequences
        neff_sample *= math.sqrt(float(n_total) / float(m))
    return round(neff_sample, 2)


def _top_conserved_spans(
    chain_id: str,
    cons: np.ndarray,
    threshold: float = 0.65,
    min_len: int = 4,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    L = len(cons)
    if L == 0:
        return []
    thr = threshold
    if float(np.max(cons)) < thr:
        thr = float(np.quantile(cons, 0.80))
    spans: List[Dict[str, Any]] = []
    in_s = False
    s = 0
    for i in range(L):
        if float(cons[i]) >= thr and not in_s:
            s = i
            in_s = True
        elif float(cons[i]) < thr and in_s:
            if i - s >= min_len:
                mc = float(np.mean(cons[s:i]))
                spans.append({
                    "start": s + 1,
                    "end": i,
                    "select": f"{chain_id}:{s + 1}-{i}",
                    "mean_cons": round(mc, 3),
                })
            in_s = False
    if in_s and L - s >= min_len:
        mc = float(np.mean(cons[s:L]))
        spans.append({
            "start": s + 1,
            "end": L,
            "select": f"{chain_id}:{s + 1}-{L}",
            "mean_cons": round(mc, 3),
        })
    spans.sort(key=lambda x: (-x["mean_cons"], -(x["end"] - x["start"])))
    return spans[:top_k]


def summarize_msa(job_path: Path, onto: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize per-chain MSA depth, Neff, orphan status, and conserved spans."""
    data = json.loads(Path(job_path).read_text())
    cons_map = compute_msa_conservation(Path(job_path), onto)
    chains_out: Dict[str, Any] = {}
    prot_n_seqs: List[int] = []
    prot_cons: List[float] = []
    any_orphan = False
    chain_idx = 0

    for entry in data.get("sequences", []):
        if "protein" in entry:
            p = entry["protein"]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            seq = p.get("sequence", "")
            L = len(seq)
            msa_txt = p.get("unpairedMsa", "") or ""
            n_seqs, aligned = _parse_a3m_sequences(msa_txt, L, max_sample=256)
            neff = _estimate_neff(aligned, n_seqs)
            is_orphan = bool(n_seqs <= 5)
            for _ in ids:
                sid = seq_asym_id(chain_idx)
                cons = cons_map.get(sid, np.full(L, 0.5, dtype=np.float32))
                mean_c = float(np.mean(cons)) if len(cons) > 0 else 0.5
                chains_out[sid] = {
                    "kind": "protein",
                    "length": L,
                    "n_seqs": int(n_seqs),
                    "neff_approx": float(neff),
                    "is_orphan_msa": is_orphan,
                    "mean_conservation": round(mean_c, 4),
                    "top_conserved_spans": _top_conserved_spans(sid, cons),
                }
                prot_n_seqs.append(int(n_seqs))
                prot_cons.append(mean_c)
                if is_orphan:
                    any_orphan = True
                chain_idx += 1
        elif "rna" in entry or "dna" in entry:
            kind = "rna" if "rna" in entry else "dna"
            p = entry[kind]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            L = len(p.get("sequence", ""))
            for _ in ids:
                sid = seq_asym_id(chain_idx)
                chains_out[sid] = {
                    "kind": kind,
                    "length": L,
                    "n_seqs": 0,
                    "neff_approx": 0.0,
                    "is_orphan_msa": False,
                    "mean_conservation": 0.5,
                    "top_conserved_spans": [],
                }
                chain_idx += 1
        elif "ligand" in entry:
            ids = entry["ligand"]["id"]
            ids = ids if isinstance(ids, list) else [ids]
            chain_idx += len(ids)

    return {
        "chains": chains_out,
        "any_orphan_msa": any_orphan,
        "min_protein_n_seqs": min(prot_n_seqs) if prot_n_seqs else 0,
        "mean_protein_conservation": round(float(np.mean(prot_cons)), 4) if prot_cons else 0.5,
    }


# ---------------------------------------------------------------------------
# 2. 3D T0 Role-Assembled SASA, Concave Pockets, PCA Patches & Biophysics Audit
# ---------------------------------------------------------------------------
def _fibonacci_sphere(n_points: int = 64) -> np.ndarray:
    i = np.arange(n_points, dtype=np.float64)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (i + 0.5) / n_points
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * i
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=-1)


def compute_role_assembled_sasa(
    atoms: Sequence[Dict[str, Any]],
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    tok_comps: Optional[Sequence[str]],
    onto: Dict[str, Any],
    probe_radius: float = 1.4,
    n_sphere: int = 64,
) -> np.ndarray:
    """Role-assembled Shrake-Rupley relative SASA in [0, 1].

    Computes all `partner_chains` polymer heavy atoms TOGETHER as one receptor
    assembly and all `focal_chains` polymer heavy atoms TOGETHER as one binder
    assembly (isolated from each other). Obligate multi-subunit receptor cores
    thus receive low `rel_sasa (<0.15)` while exposed quaternary subunit seams
    (`>=0.20`) and ligand-bound pockets remain exposed.
    """
    n_tok = len(tok_chains)
    rel_sasa = np.ones(n_tok, dtype=np.float32)
    if not atoms or n_tok == 0:
        return rel_sasa

    xyz, _, atom_tok = map_atoms_to_tokens(atoms, tok_chains, tok_res)
    sphere = _fibonacci_sphere(n_sphere)

    poly_set = {p["id"] for p in onto.get("polymers", [])}
    partner_set = set(onto.get("partner_chains", [])) & poly_set
    focal_set = set(onto.get("focal_chains", [])) & poly_set
    other_set = poly_set - partner_set - focal_set

    assemblies: List[Set[str]] = []
    if partner_set:
        assemblies.append(partner_set)
    if focal_set:
        assemblies.append(focal_set)
    for c in sorted(other_set):
        assemblies.append({c})

    tok_asa = np.zeros(n_tok, dtype=np.float64)
    tok_seen = np.zeros(n_tok, dtype=bool)

    for grp in assemblies:
        idxs = [
            k for k, a in enumerate(atoms)
            if a["chain"] in grp and a.get("group", "ATOM") == "ATOM"
        ]
        if not idxs:
            continue
        arr = np.asarray(idxs, dtype=np.int32)
        c_xyz = xyz[arr].astype(np.float64)
        c_rad = np.array(
            [VDW_RADII.get(atoms[k].get("elem", "C").upper(), 1.70) + probe_radius for k in idxs],
            dtype=np.float64,
        )
        max_r = float(c_rad.max())
        cut2 = (2.0 * max_r) ** 2
        for a_i in range(len(idxs)):
            pos_i = c_xyz[a_i]
            r_i = c_rad[a_i]
            diff = c_xyz - pos_i
            d2 = np.sum(diff * diff, axis=-1)
            nbrs = np.where((d2 > 1e-6) & (d2 <= cut2))[0]
            if nbrs.size == 0:
                exposed_frac = 1.0
            else:
                r_sum = r_i + c_rad[nbrs]
                nbrs = nbrs[d2[nbrs] < r_sum * r_sum]
                if nbrs.size == 0:
                    exposed_frac = 1.0
                else:
                    pts = pos_i[None, :] + r_i * sphere
                    n_xyz = c_xyz[nbrs]
                    n_r2 = (c_rad[nbrs] ** 2)[None, :]
                    pd2 = np.sum((pts[:, None, :] - n_xyz[None, :, :]) ** 2, axis=-1)
                    occluded = np.any(pd2 < n_r2, axis=-1)
                    exposed_frac = float(np.mean(~occluded))
            asa = exposed_frac * 4.0 * math.pi * (r_i * r_i)
            ti = int(atom_tok[idxs[a_i]])
            if 0 <= ti < n_tok:
                tok_asa[ti] += asa
                tok_seen[ti] = True

    for ti in range(n_tok):
        if not tok_seen[ti]:
            continue
        comp = tok_comps[ti].upper() if tok_comps and ti < len(tok_comps) else "ALA"
        max_asa = MAX_ASA_TIEN.get(comp, 180.0)
        rel_sasa[ti] = float(np.clip(tok_asa[ti] / max_asa, 0.0, 1.0))
    return rel_sasa


def detect_concave_pockets(
    t0_rep_xyz: np.ndarray,
    rel_sasa: np.ndarray,
    tok_plddt: np.ndarray,
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    partner_tokens: Sequence[int],
    msa_cons: Optional[Any] = None,
    cofactor_xyz: Optional[np.ndarray] = None,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Detect exposed/cleft partner pockets ranked by concavity x conservation + cofactor."""
    rep = np.asarray(t0_rep_xyz, dtype=np.float64)
    sasa = np.asarray(rel_sasa, dtype=np.float64)
    plddt = np.asarray(tok_plddt, dtype=np.float64)

    valid_partner = [
        int(t) for t in partner_tokens
        if 0 <= int(t) < len(rep) and np.isfinite(rep[int(t), 0])
    ]
    if not valid_partner:
        return []

    cands = [
        t for t in valid_partner
        if sasa[t] >= 0.15 and plddt[t] >= 55.0
    ]
    if not cands:
        cands = [t for t in valid_partner if sasa[t] >= 0.15]
    if not cands:
        cands = list(valid_partner)

    all_xyz = rep[valid_partner]
    cand_xyz = rep[cands]

    # 10 A heavy-neighbor density (clefts/pockets have high neighbor count while remaining exposed)
    d2_all = np.sum((cand_xyz[:, None, :] - all_xyz[None, :, :]) ** 2, axis=-1)
    nbr_cnt = np.sum((d2_all > 1.0) & (d2_all <= 100.0), axis=1).astype(np.float64)
    max_nbr = max(1.0, float(np.max(nbr_cnt)))
    concavity = np.clip(nbr_cnt / max_nbr, 0.05, 1.0)

    # Conservation lookup (supports Dict[chain, np.ndarray] or token-aligned 1D array)
    cons_vals = np.full(len(cands), 0.5, dtype=np.float64)
    if isinstance(msa_cons, dict):
        for i, t in enumerate(cands):
            arr = msa_cons.get(tok_chains[t])
            r_idx = int(tok_res[t]) - 1
            if arr is not None and 0 <= r_idx < len(arr):
                cons_vals[i] = float(arr[r_idx])
    elif msa_cons is not None:
        cons_arr = np.asarray(msa_cons, dtype=np.float64)
        for i, t in enumerate(cands):
            if 0 <= t < len(cons_arr):
                cons_vals[i] = float(cons_arr[t])

    # Cofactor proximity bonus (<= 8 A)
    near_cof = np.zeros(len(cands), dtype=bool)
    if cofactor_xyz is not None and len(cofactor_xyz) > 0:
        cof = np.asarray(cofactor_xyz, dtype=np.float64)
        if cof.ndim == 2 and cof.shape[1] == 3 and len(cof) > 0:
            d2_cof = np.sum((cand_xyz[:, None, :] - cof[None, :, :]) ** 2, axis=-1)
            near_cof = np.min(d2_cof, axis=1) <= 64.0

    scores = concavity * (0.35 + 0.65 * cons_vals) + np.where(near_cof, 0.35, 0.0)
    order = np.argsort(-scores)

    used: Set[int] = set()
    pockets: List[Dict[str, Any]] = []
    cluster_r2 = 8.5 * 8.5
    cand_to_idx = {t: i for i, t in enumerate(cands)}

    for oi in order:
        seed_t = cands[int(oi)]
        if seed_t in used:
            continue
        d2_seed = np.sum((cand_xyz - rep[seed_t][None, :]) ** 2, axis=-1)
        members = [cands[j] for j in np.where(d2_seed <= cluster_r2)[0] if cands[j] not in used]
        if not members:
            continue
        for m in members:
            used.add(m)
        m_idxs = [cand_to_idx[m] for m in members]
        sel = compress_residue_list([(tok_chains[m], int(tok_res[m])) for m in members], gap_merge=2)
        pockets.append({
            "id": f"pocket_{len(pockets) + 1}",
            "select": sel,
            "tokens": sorted(members),
            "concavity": round(float(np.mean(concavity[m_idxs])), 3),
            "cons": round(float(np.mean(cons_vals[m_idxs])), 3),
            "sasa": round(float(np.mean(sasa[members])), 3),
            "near_cofactor": bool(np.any(near_cof[m_idxs])),
            "score": round(float(scores[int(oi)]), 4),
        })
        if len(pockets) >= top_k:
            break
    return pockets


def detect_pca_surface_patches(
    atoms: Sequence[Dict[str, Any]],
    chain: str,
    rel_sasa: Optional[np.ndarray] = None,
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
) -> Dict[str, List[int]]:
    """Compute monomer PCA cardinal hemispheres and 8 octants over folded surface residues.

    Returns 1-indexed residue lists for `pc0_pos/neg`, `pc1_pos/neg`, `pc2_pos/neg`,
    and `oct_ppp`..`oct_mmm` (for symmetric C2 / antiparallel homomer scanning).
    """
    keys = [
        "pc0_pos", "pc0_neg", "pc1_pos", "pc1_neg", "pc2_pos", "pc2_neg",
        "oct_ppp", "oct_ppm", "oct_pmp", "oct_pmm",
        "oct_mpp", "oct_mpm", "oct_mmp", "oct_mmm",
    ]
    out: Dict[str, List[int]] = {k: [] for k in keys}

    # Optional SASA lookup by (chain, res)
    sasa_map: Dict[int, float] = {}
    if rel_sasa is not None and tok_chains is not None and tok_res is not None:
        for t, (c, r) in enumerate(zip(tok_chains, tok_res)):
            if c == chain and t < len(rel_sasa):
                sasa_map[int(r)] = float(rel_sasa[t])

    prio = {"CB": 4, "C4'": 3, "C2": 2, "CA": 1}
    res_best_p: Dict[int, int] = {}
    res_xyz: Dict[int, Tuple[float, float, float]] = {}
    res_b_sum: Dict[int, float] = {}
    res_b_cnt: Dict[int, int] = {}

    for a in atoms:
        if a.get("chain") != chain:
            continue
        r = int(a.get("seq", 0))
        if r <= 0:
            continue
        p = prio.get(a.get("name", ""), 0)
        if r not in res_best_p or p > res_best_p[r]:
            res_best_p[r] = p
            res_xyz[r] = a["xyz"]
        res_b_sum[r] = res_b_sum.get(r, 0.0) + float(a.get("b", 0.0))
        res_b_cnt[r] = res_b_cnt.get(r, 0) + 1

    if not res_xyz:
        return out

    res_plddt = {r: res_b_sum[r] / max(1, res_b_cnt[r]) for r in res_xyz}
    folded = [r for r in sorted(res_xyz) if res_plddt[r] >= 55.0]
    if not folded:
        folded = sorted(res_xyz)

    if sasa_map:
        surf = [r for r in folded if sasa_map.get(r, 1.0) >= 0.20]
        selected = surf if len(surf) >= 4 else folded
    else:
        selected = folded

    pts = np.array([res_xyz[r] for r in selected], dtype=np.float64)
    center = pts.mean(axis=0)
    pts0 = pts - center

    if len(selected) >= 3:
        _, _, vt = np.linalg.svd(pts0, full_matrices=False)
        axes = np.eye(3, dtype=np.float64)
        axes[: vt.shape[0]] = vt
        # Deterministic eigenvector sign convention
        for k in range(3):
            idx_max = int(np.argmax(np.abs(axes[k])))
            if axes[k, idx_max] < 0.0:
                axes[k] = -axes[k]
    else:
        axes = np.eye(3, dtype=np.float64)

    proj = pts0 @ axes.T  # [M, 3]
    for i, r in enumerate(selected):
        x0, x1, x2 = float(proj[i, 0]), float(proj[i, 1]), float(proj[i, 2])
        out["pc0_pos" if x0 >= 0.0 else "pc0_neg"].append(r)
        out["pc1_pos" if x1 >= 0.0 else "pc1_neg"].append(r)
        out["pc2_pos" if x2 >= 0.0 else "pc2_neg"].append(r)
        oct_key = (
            "oct_"
            + ("p" if x0 >= 0.0 else "m")
            + ("p" if x1 >= 0.0 else "m")
            + ("p" if x2 >= 0.0 else "m")
        )
        out[oct_key].append(r)
    return out


def audit_t0_biophysics(
    t0_cif: Path,
    onto: Dict[str, Any],
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    chain_comp: Dict[str, int],
    chain_features: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit T0 5 A cross-interface contacts against framework, TM core, and precursors."""
    pairs = extract_exact2d_pairs(Path(t0_cif), tok_chains, tok_res, chain_comp, cutoff=5.0)
    if not pairs:
        return {
            "has_conflict": False,
            "conflicts": [],
            "advisories": [],
            "n_contact_pairs": 0,
            "framework_contact_frac": 0.0,
            "tm_contact_frac": 0.0,
            "precursor_contact_frac": 0.0,
            "signal_contact_frac": 0.0,
            "propeptide_contact_frac": 0.0,
        }

    ch_res_to_toks: Dict[Tuple[str, int], List[int]] = {}
    for idx, (c, r) in enumerate(zip(tok_chains, tok_res)):
        ch_res_to_toks.setdefault((c, int(r)), []).append(idx)
    fw_toks: Set[int] = set()
    tm_toks: Set[int] = set()
    sig_toks: Set[int] = set()
    pro_toks: Set[int] = set()
    prec_toks: Set[int] = set()

    focal_set = set(onto.get("focal_chains") or [])
    partner_set = set(onto.get("partner_chains") or [])
    focal_has_mem = False
    partner_has_mem = False

    for cid, feat in (chain_features or {}).items():
        if not isinstance(feat, dict):
            continue
        ig = feat.get("ig") if isinstance(feat.get("ig"), dict) else feat
        if ig.get("is_ig_v", False) or "framework" in feat:
            if ig.get("is_ig_v", True):
                for r in ig.get("framework", []) or []:
                    fw_toks.update(ch_res_to_toks.get((cid, int(r)), ()))

        tm = feat.get("tm") if isinstance(feat.get("tm"), dict) else feat
        is_mem_c = bool(
            tm.get("is_membrane", False)
            or tm.get("is_beta_barrel", False)
            or bool(tm.get("tm_core"))
        )
        if is_mem_c:
            if cid in focal_set:
                focal_has_mem = True
            if cid in partner_set:
                partner_has_mem = True
        for r in tm.get("tm_core", []) or []:
            tm_toks.update(ch_res_to_toks.get((cid, int(r)), ()))

        sig_list = list(feat.get("signal_peptide", []) or [])
        if isinstance(feat.get("tm"), dict):
            sig_list.extend(feat["tm"].get("signal_peptide", []) or [])
        pro_list = list(feat.get("propeptide", []) or [])
        for r in sig_list:
            sig_toks.update(ch_res_to_toks.get((cid, int(r)), ()))
        for r in pro_list:
            pro_toks.update(ch_res_to_toks.get((cid, int(r)), ()))
        for r in sig_list + pro_list:
            prec_toks.update(ch_res_to_toks.get((cid, int(r)), ()))

    both_membrane = bool(focal_has_mem and partner_has_mem)

    n_pairs = len(pairs)
    n_fw = sum(1 for i, j in pairs if i in fw_toks or j in fw_toks)
    n_tm = sum(1 for i, j in pairs if i in tm_toks or j in tm_toks)
    n_sig = sum(1 for i, j in pairs if i in sig_toks or j in sig_toks)
    n_pro = sum(1 for i, j in pairs if i in pro_toks or j in pro_toks)
    n_prec = sum(1 for i, j in pairs if i in prec_toks or j in prec_toks)

    fw_frac = n_fw / float(n_pairs)
    tm_frac = n_tm / float(n_pairs)
    sig_frac = n_sig / float(n_pairs)
    pro_frac = n_pro / float(n_pairs)
    prec_frac = n_prec / float(n_pairs)

    conflicts: List[str] = []
    advisories: List[str] = []
    if fw_frac > 0.25:
        conflicts.append(
            f"FRAMEWORK_CONTACT: {fw_frac:.1%} of T0 interface contacts touch Ig framework (>25%)"
        )
    if tm_frac > 0.15:
        if both_membrane:
            advisories.append(
                f"TM_LATERAL_PACKING_ADVISORY: {tm_frac:.1%} of T0 contacts involve TM/membrane spans, "
                f"but BOTH focal and partner roles are membrane proteins (lateral intramembrane packing may be physiological)"
            )
        else:
            conflicts.append(
                f"TM_CORE_CONTACT: {tm_frac:.1%} of T0 interface contacts touch transmembrane core (>15%)"
            )
    if sig_frac > 0.10:
        conflicts.append(
            f"PRECURSOR_CONTACT: {sig_frac:.1%} of T0 interface contacts touch cleaved signal peptide (>10%)"
        )
    if pro_frac > 0.10:
        advisories.append(
            f"PROPEPTIDE_ADVISORY: {pro_frac:.1%} of T0 interface contacts touch putative propeptide (>10%); "
            f"verify whether binder targets pro-form before excluding (non-permanent)"
        )

    return {
        "has_conflict": bool(conflicts),
        "conflicts": conflicts,
        "advisories": advisories,
        "n_contact_pairs": n_pairs,
        "framework_contact_frac": round(fw_frac, 4),
        "tm_contact_frac": round(tm_frac, 4),
        "precursor_contact_frac": round(prec_frac, 4),
        "signal_contact_frac": round(sig_frac, 4),
        "propeptide_contact_frac": round(pro_frac, 4),
    }


# ---------------------------------------------------------------------------
# 3. Two-Regime Dispersion Detector (`classify_regime`)
# ---------------------------------------------------------------------------
def _rec_iptm_f(rec: Dict[str, Any]) -> float:
    for k in ("iptm_focal", "iptm_f", "global_iptm", "iptm"):
        if rec.get(k) is not None:
            return float(rec[k])
    return 0.0


def _rec_pae_f(rec: Dict[str, Any]) -> float:
    for k in ("pae_min_focal", "pae_f", "pae_min", "pae"):
        if rec.get(k) is not None:
            return float(rec[k])
    return 31.75


def _rec_clash_free(rec: Dict[str, Any]) -> bool:
    return (
        float(rec.get("has_clash", 0.0) or 0.0) <= 0.5
        and float(rec.get("n_clash_eff", 0.0) or 0.0) == 0.0
        and not bool(rec.get("poly_clash", False))
    )


def classify_regime(
    onto: Dict[str, Any],
    t0_records: Sequence[Dict[str, Any]],
    msa_info: Optional[Dict[str, Any]],
    bio_violations: Optional[Dict[str, Any]] = None,
    is_conf: bool = False,
) -> Dict[str, Any]:
    """Classify T0 ensemble into SOLVED, LOW_MSA_ORPHAN, REGIME_I_STOCHASTIC, or REGIME_II_ATTRACTION_TRAP."""
    recs = list(t0_records or [])
    n = len(recs)
    has_conflict = bool((bio_violations or {}).get("has_conflict", False))
    any_orphan = bool((msa_info or {}).get("any_orphan_msa", False))

    if n == 0:
        return {
            "regime": "LOW_MSA_ORPHAN" if any_orphan else "REGIME_II_ATTRACTION_TRAP",
            "recommended_tool": "scan_basins",
            "recommended_params": (
                {"surface_scan": "pca_octants", "cross_model": True} if any_orphan else {}
            ),
            "r_macro": 2.5,
            "focal_rg": 10.0,
            "n_macro_basins": 0,
            "dispersion_rmsd": 0.0,
            "top_basin_occupancy": 0.0,
            "best_iptm_f": 0.0,
            "best_pae_f": 31.75,
            "best_clash_free": False,
            "has_conflict": has_conflict,
            "any_orphan_msa": any_orphan,
            "rationale": "No T0 records available.",
        }

    rgs = [compute_focal_rg(r) for r in recs]
    focal_rg = float(np.median(rgs))
    r_macro = float(np.clip(0.25 * focal_rg, 1.5, 4.0))

    dist_mat = np.zeros((n, n), dtype=np.float64)
    upper_dists: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = focal_rmsd_between_symmetric(recs[i], recs[j], onto=onto, is_conf=is_conf)
            dist_mat[i, j] = dist_mat[j, i] = d
            upper_dists.append(d)

    clusters = average_linkage_clusters(dist_mat, threshold=r_macro)
    n_macro_basins = len(clusters)
    dispersion_rmsd = float(np.median(upper_dists)) if upper_dists else 0.0
    top_basin_occupancy = max(len(c) for c in clusters) / float(n)

    clash_free_recs = [r for r in recs if _rec_clash_free(r)]
    best_pool = clash_free_recs if clash_free_recs else recs
    best_rec = max(best_pool, key=lambda r: (_rec_iptm_f(r), -_rec_pae_f(r)))
    best_iptm_f = _rec_iptm_f(best_rec)
    best_pae_f = _rec_pae_f(best_rec)
    best_clash_free = _rec_clash_free(best_rec)

    # Multi-subunit (>=3 polymer chains) Maximum Spanning Tree bottleneck check:
    # prevents declaring SOLVED or REGIME_I_STOCHASTIC when an entire subunit is detached (e.g. ipTM_AB = 0.12 while ipTM_BC = 0.88)
    n_polymers = len(onto.get("polymers") or [])
    mst_vals = [float(r["mst_min_iptm"]) for r in best_pool if r.get("mst_min_iptm") is not None]
    best_mst_min_iptm: Optional[float] = max(mst_vals) if mst_vals else None
    has_detached_subunit = bool(
        n_polymers >= 3 and best_mst_min_iptm is not None and best_mst_min_iptm < 0.40
    )

    recommended_params: Dict[str, Any] = {}
    if (
        best_iptm_f >= 0.80
        and best_pae_f <= 3.0
        and best_clash_free
        and not has_conflict
        and not has_detached_subunit
        and (best_mst_min_iptm is None or best_mst_min_iptm >= 0.65)
        and top_basin_occupancy >= 0.65
    ):
        regime = "SOLVED"
        recommended_tool = "adjudicate"
        rationale = (
            f"High-confidence consensus T0 (ipTM_f={best_iptm_f:.3f}, pAE_f={best_pae_f:.2f} A, "
            f"top_occ={top_basin_occupancy:.2f}, clash-free, zero bio conflicts)."
        )
    elif any_orphan and best_iptm_f < 0.45:
        regime = "LOW_MSA_ORPHAN"
        recommended_tool = "scan_basins"
        recommended_params = {"surface_scan": "pca_octants", "cross_model": True}
        rationale = (
            f"Orphan MSA (<=5 seqs) with weak T0 interface (ipTM_f={best_iptm_f:.3f} < 0.45); "
            f"use PCA octant surface scan + cross-model evaluation."
        )
    elif has_detached_subunit:
        regime = "REGIME_II_ATTRACTION_TRAP"
        recommended_tool = "steer_hypotheses"
        bpair = best_rec.get("mst_bottleneck_pair") or "multi-chain"
        rationale = (
            f"Multi-subunit interface bottleneck ({bpair} mst_min_iptm={best_mst_min_iptm:.3f} < 0.40 "
            f"despite focal ipTM_f={best_iptm_f:.3f}); release autoinhibitory/trap latches via steer_hypotheses."
        )
    elif has_conflict or (
        n_macro_basins == 1 and (best_iptm_f < 0.75 or top_basin_occupancy >= 0.80)
    ):
        regime = "REGIME_II_ATTRACTION_TRAP"
        recommended_tool = "steer_hypotheses" if has_conflict else "scan_basins"
        rationale = (
            f"Collapsed or biophysically conflicted T0 basin (basins={n_macro_basins}, "
            f"occ={top_basin_occupancy:.2f}, ipTM_f={best_iptm_f:.3f}, conflict={has_conflict})."
        )
    elif n_macro_basins >= 2 and dispersion_rmsd >= r_macro and not has_conflict and best_iptm_f >= 0.35:
        regime = "REGIME_I_STOCHASTIC"
        recommended_tool = "expand_t0"
        rationale = (
            f"Stochastic multi-basin T0 dispersion ({n_macro_basins} basins, "
            f"median RMSD={dispersion_rmsd:.2f} A >= r_macro={r_macro:.2f} A) with no bio conflicts."
        )
    else:
        regime = "REGIME_II_ATTRACTION_TRAP"
        recommended_tool = "scan_basins"
        rationale = (
            f"Weak or compact T0 interface (median RMSD={dispersion_rmsd:.2f} A, "
            f"ipTM_f={best_iptm_f:.3f}); probe alternative surface basins."
        )

    out_reg = {
        "regime": regime,
        "recommended_tool": recommended_tool,
        "recommended_params": recommended_params,
        "r_macro": round(r_macro, 3),
        "focal_rg": round(focal_rg, 3),
        "n_macro_basins": int(n_macro_basins),
        "dispersion_rmsd": round(dispersion_rmsd, 3),
        "top_basin_occupancy": round(top_basin_occupancy, 4),
        "best_iptm_f": round(best_iptm_f, 4),
        "best_pae_f": round(best_pae_f, 3),
        "best_clash_free": bool(best_clash_free),
        "has_conflict": has_conflict,
        "any_orphan_msa": any_orphan,
        "rationale": rationale,
    }
    if best_mst_min_iptm is not None:
        out_reg["best_mst_min_iptm"] = round(best_mst_min_iptm, 4)
    return out_reg


# ---------------------------------------------------------------------------
# 4. Category Classification, Spec Suggestions & Optional Online Lookup
# ---------------------------------------------------------------------------
def _classify_category(
    onto: Dict[str, Any],
    chain_features: Dict[str, Dict[str, Any]],
) -> str:
    polymers = onto.get("polymers", [])
    steered_ligs = onto.get("steered_ligs", [])
    if len(polymers) == 1 and not steered_ligs:
        return "conformation"
    if len(steered_ligs) >= 1:
        return "small_molecule_ligand"
    if onto.get("ab_chains") and onto.get("ag_chains"):
        return "antibody_antigen"
    if onto.get("has_nucleic"):
        return "protein_nucleic_acid"
    if any(
        isinstance(f.get("tm"), dict) and f["tm"].get("is_membrane")
        for f in chain_features.values()
    ):
        return "membrane_complex"
    prots = [p for p in polymers if p.get("kind") == "protein"]
    if len(prots) >= 2 and len({p.get("seq", "") for p in prots}) == 1:
        return "homomer"
    return "heteromer"


def _default_http_get(url: str, timeout: float = 8.0) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "autosteer-bio-tools/2.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


_UNIPROT_ACC_RE = re.compile(
    r"(?<![A-Za-z0-9])([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?![A-Za-z0-9])"
)


def _extract_acc_from_msa_header(header: str) -> Optional[str]:
    """Extract a UniProtKB accession from an A3M/FASTA MSA header line (skipping UniParc UPI IDs)."""
    h = (header or "").lstrip(">").strip()
    if not h:
        return None
    # 1. UniRef100_<ACC> / UniRef90_<ACC> / UniRef50_<ACC> (scan all tokens so UPI doesn't mask sp|<ACC>|)
    for m_ur in re.finditer(r"UniRef(?:100|90|50)_([A-Za-z0-9]+)", h, re.IGNORECASE):
        cand = m_ur.group(1).upper()
        if not cand.startswith("UPI") and _UNIPROT_ACC_RE.fullmatch(cand):
            return cand
    # 2. Swiss-Prot / TrEMBL pipe format: sp|<ACC>|... or tr|<ACC>|...
    for m_pipe in re.finditer(r"(?:^|[\s,;])(?:sp|tr)\|([A-Za-z0-9]+)\|", h, re.IGNORECASE):
        cand = m_pipe.group(1).upper()
        if not cand.startswith("UPI") and _UNIPROT_ACC_RE.fullmatch(cand):
            return cand
    # 3. Leading token is a bare UniProtKB accession (e.g. >P12345/1-200 or >P12345-2/1-200)
    lead = re.split(r"[\s/|,;-]+", h, maxsplit=1)[0].upper()
    if lead and not lead.startswith("UPI") and _UNIPROT_ACC_RE.fullmatch(lead):
        return lead
    return None


def _extract_uniprot_accessions_from_msa(
    job_path: Optional[Path],
    onto: Dict[str, Any],
    top_k: int = 2,
    scan_limit: int = 30,
) -> Dict[str, List[str]]:
    """Extract top UniProtKB accessions per protein chain from precomputed `unpairedMsa`/`pairedMsa` headers."""
    if job_path is None or not Path(job_path).exists():
        return {}
    try:
        data = json.loads(Path(job_path).read_text())
    except Exception:
        return {}

    chain_accs: Dict[str, List[str]] = {}
    chain_idx = 0
    for entry in data.get("sequences", []):
        if "protein" in entry:
            p = entry["protein"]
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            query_seq = str(p.get("sequence", "") or "").upper()
            q_len = len(query_seq)
            candidates: List[Tuple[float, int, str]] = []
            seen_acc: Set[str] = set()
            query_hdr_acc: Optional[str] = None

            for msa_field in ("unpairedMsa", "pairedMsa"):
                msa = str(p.get(msa_field, "") or "")
                if not msa or len(candidates) >= scan_limit:
                    continue
                hdr_idx = -1
                cur_acc: Optional[str] = None
                cur_seq_parts: List[str] = []

                def _flush() -> None:
                    nonlocal cur_acc, cur_seq_parts
                    if cur_acc is None or cur_acc in seen_acc:
                        cur_acc = None
                        cur_seq_parts = []
                        return
                    aligned = "".join(c for c in "".join(cur_seq_parts) if not c.islower()).upper()
                    ident = 0.0
                    if q_len > 0 and len(aligned) == q_len:
                        matches = sum(1 for a, b in zip(query_seq, aligned) if a == b and b != "-")
                        ident = matches / float(q_len)
                    seen_acc.add(cur_acc)
                    candidates.append((ident, len(candidates), cur_acc))
                    cur_acc = None
                    cur_seq_parts = []

                for ln in msa.splitlines():
                    if ln.startswith(">"):
                        _flush()
                        hdr_idx += 1
                        if hdr_idx == 0:
                            # First MSA entry is the query sequence itself; keep only as fallback if explicit UniProt
                            if query_hdr_acc is None and re.search(r"(?:UniRef(?:100|90|50)_|(?:sp|tr)\|)", ln, re.I):
                                query_hdr_acc = _extract_acc_from_msa_header(ln)
                            continue
                        if len(candidates) >= scan_limit:
                            break
                        cur_acc = _extract_acc_from_msa_header(ln)
                    elif cur_acc is not None:
                        cur_seq_parts.append(ln.strip())
                _flush()

            if not candidates and query_hdr_acc:
                candidates.append((1.0, 0, query_hdr_acc))

            # Prefer highest sequence identity among top MSA hits, breaking ties by MSA order
            candidates.sort(key=lambda t: (-t[0], t[1]))
            top_accs = [acc for _, _, acc in candidates[: max(1, int(top_k))]]
            for _ in ids:
                sid = seq_asym_id(chain_idx)
                chain_accs[sid] = list(top_accs)
                chain_idx += 1
        elif "rna" in entry or "dna" in entry:
            kind = "rna" if "rna" in entry else "dna"
            ids = entry[kind]["id"]
            ids = ids if isinstance(ids, list) else [ids]
            chain_idx += len(ids)
        elif "ligand" in entry:
            ids = entry["ligand"]["id"]
            ids = ids if isinstance(ids, list) else [ids]
            chain_idx += len(ids)
    return chain_accs


def _fetch_online_sequence_annotations(
    onto: Dict[str, Any],
    blind_eval: bool = False,
    exclude_ids: Sequence[str] = (),
    cutoff_date: Optional[str] = None,
    http_get: Optional[Callable[[str], str]] = None,
    job_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fetch blind-scrubbed UniProtKB `/uniprotkb/<ACC>.json` annotations via MSA headers.

    Uses precomputed `unpairedMsa` (`UniRef100_<ACC>` / UniProt headers) instead of
    UniProt REST v2's deprecated `query=sequence:...` search (which returns HTTP 400),
    routing through `lit_search.py`'s blind-scrubbed UniProt parser with graceful offline fallback.
    """
    from .lit_search import (
        _fetch_uniprot_entries,
        _normalize_exclude_ids,
        map_uniprot_features_to_chains,
    )

    getter = http_get or _default_http_get
    norm_excl = _normalize_exclude_ids(exclude_ids) if blind_eval else []
    out: Dict[str, Any] = {
        "enabled": True,
        "blind_eval": bool(blind_eval),
        "cutoff_date": cutoff_date if blind_eval else None,
        "excluded_ids": list(norm_excl),
        "stripped_pdb_xrefs": 0,
        "chains": {},
        "mapped_features": [],
        "warnings": [],
    }
    msa_accs = _extract_uniprot_accessions_from_msa(job_path, onto, top_k=2)

    seen_seqs: Dict[str, List[Dict[str, Any]]] = {}
    all_entries: List[Dict[str, Any]] = []
    seen_entry_accs: Set[str] = set()
    chain_seqs: Dict[str, str] = {}

    for p in onto.get("polymers", []):
        if p.get("kind") != "protein" or len(p.get("seq", "")) < 20:
            continue
        cid = p["id"]
        seq = p["seq"]
        chain_seqs[cid] = seq
        if seq in seen_seqs:
            out["chains"][cid] = seen_seqs[seq]
            continue

        accs = msa_accs.get(cid) or []
        if not accs:
            out["warnings"].append(
                f"No UniProtKB accession found in unpairedMsa headers for chain {cid}; skipping online UniProt lookup"
            )
            seen_seqs[seq] = []
            out["chains"][cid] = []
            continue

        entries, n_strip = _fetch_uniprot_entries(
            query="",
            uniprot_ids=accs,
            blind_eval=bool(blind_eval),
            exclude_ids=norm_excl,
            getter=getter,
            warnings=out["warnings"],
            cutoff_date=cutoff_date,
        )
        out["stripped_pdb_xrefs"] += int(n_strip)
        hits: List[Dict[str, Any]] = []
        for ent in entries:
            hits.append({
                "accession": ent.get("accession", ""),
                "protein_name": ent.get("protein_name", ""),
                "genes": ent.get("genes", []),
                "organism": ent.get("organism", ""),
                "features": list(ent.get("features") or [])[:15],
                "pdb_xrefs": list(ent.get("pdb_xrefs") or [])[:10],
            })
            acc_id = str(ent.get("accession", ""))
            if acc_id and acc_id not in seen_entry_accs:
                seen_entry_accs.add(acc_id)
                all_entries.append(ent)

        seen_seqs[seq] = hits
        out["chains"][cid] = hits

    if all_entries and chain_seqs:
        out["mapped_features"] = map_uniprot_features_to_chains(
            uniprot_entries=all_entries,
            sequences=chain_seqs,
        )
    return out


def _build_suggestions(
    category: str,
    onto: Dict[str, Any],
    chain_features: Dict[str, Dict[str, Any]],
    pockets: Sequence[Dict[str, Any]],
    pca_patches: Dict[str, Dict[str, List[int]]],
    msa_info: Dict[str, Any],
    has_t0: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Synthesize general SteerSpec-ready permanent exclusions, soft advisories, and hypothesis branches."""
    exclusions: List[Dict[str, Any]] = []
    advisory_exclusions: List[Dict[str, Any]] = []
    hypotheses: List[Dict[str, Any]] = []

    focal_chains = list(onto.get("focal_chains", []))
    partner_chains = list(onto.get("partner_chains", []))
    ab_chains = list(onto.get("ab_chains", []))

    # 1. Permanent biophysical exclusions (hard violations only: Ig framework, TM core, cleaved signal peptide)
    if ab_chains:
        exclusions.append({
            "select": f"framework({', '.join(ab_chains)})",
            "weight": -10.0,
            "sustained": True,
            "permanent": True,
            "reason": "Exclude Ig V-domain framework from antigen contacts",
        })

    focal_set_s = set(focal_chains)
    partner_set_s = set(partner_chains)
    focal_mem = any(
        bool((chain_features.get(c, {}).get("tm") or {}).get("is_membrane"))
        for c in focal_set_s
    )
    partner_mem = any(
        bool((chain_features.get(c, {}).get("tm") or {}).get("is_membrane"))
        for c in partner_set_s
    )
    both_roles_membrane = bool(focal_mem and partner_mem)

    for cid, feat in chain_features.items():
        tm = feat.get("tm") or {}
        if tm.get("tm_core"):
            sel = compress_residue_list([(cid, r) for r in tm["tm_core"]], gap_merge=1)
            if both_roles_membrane and cid in focal_set_s:
                advisory_exclusions.append({
                    "select": sel,
                    "weight": -8.0,
                    "sustained": False,
                    "permanent": False,
                    "reason": (
                        f"Focal transmembrane span of chain {cid} in a membrane-membrane complex "
                        f"(advisory only; lateral intramembrane packing against partner membrane wall is often physiological)"
                    ),
                })
            else:
                exclusions.append({
                    "select": sel,
                    "weight": -10.0,
                    "sustained": True,
                    "permanent": True,
                    "reason": f"Exclude trimmed transmembrane core of chain {cid} (rims left open)",
                })
        sig = feat.get("signal_peptide") or []
        if sig:
            exclusions.append({
                "select": f"{cid}:{sig[0]}-{sig[-1]}",
                "weight": -10.0,
                "sustained": True,
                "permanent": True,
                "reason": f"Exclude cleaved N-terminal signal peptide of chain {cid}",
            })
        pro = feat.get("propeptide") or []
        if pro:
            advisory_exclusions.append({
                "select": f"{cid}:{pro[0]}-{pro[-1]}",
                "weight": -8.0,
                "sustained": False,
                "permanent": False,
                "reason": (
                    f"Putative pro-peptide of chain {cid} (soft per-round advisory only; "
                    f"antibodies/binders may legitimately recognize pro-form epitopes)"
                ),
            })
        if has_t0 and feat.get("has_low_plddt_tails"):
            advisory_exclusions.append({
                "select": f"low_plddt_tails({cid}, lt=55)",
                "weight": -8.0,
                "sustained": False,
                "permanent": False,
                "reason": f"Disordered low-pLDDT termini of chain {cid} (per-round advisory; do not permanently pin)",
            })

    # 2. Category-driven concrete SteerSpec hypothesis branches
    focal_sel = (
        f"cdr({', '.join(ab_chains)})"
        if (category == "antibody_antigen" and ab_chains)
        else "focal"
    )

    if category == "membrane_complex":
        for cid in partner_chains or [p["id"] for p in onto.get("polymers", [])]:
            named = (chain_features.get(cid, {}).get("tm") or {}).get("named_loops") or {}
            for lname, rlist in named.items():
                if len(rlist) < 4:
                    continue
                sel = compress_residue_list([(cid, r) for r in rlist], gap_merge=1)
                hypotheses.append({
                    "id": f"hyp_{cid}_{lname.lower()}",
                    "attract": [{"between": [focal_sel, sel], "weight": 2.5}],
                    "rationale": f"Test docking against soluble loop {lname} ({len(rlist)} aa) on chain {cid}",
                })
                if len(hypotheses) >= 6:
                    break
    elif category == "small_molecule_ligand":
        if has_t0:
            subsite_hyp: Dict[str, Any] = {
                "id": "hyp_subsite_shift_core4a",
                "exclude": [{"select": 'pocket_of("t0_m1", radius=4.0, core_only=True)', "weight": -8.0, "permanent": False}],
                "rationale": (
                    "Core-only 4.0 A inner pocket floor exclusion leaving peripheral subsite rim loops "
                    "(rel_sasa >= 0.35) open for subsite/orientation shift within the same pocket"
                ),
            }
            if pockets:
                subsite_hyp["attract"] = [{"between": ["focal", pockets[0]["select"]], "weight": 2.4}]
            hypotheses.append(subsite_hyp)
        for p in pockets[:3]:
            hypotheses.append({
                "id": f"hyp_{p['id']}",
                "attract": [{"between": ["focal", p["select"]], "weight": 2.5}],
                "rationale": f"Concave cleft {p['id']} (score={p['score']}, cons={p['cons']}, cof={p['near_cofactor']})",
            })
        for cid, feat in chain_features.items():
            for m in feat.get("motifs", []):
                if m["category"] in ("catalytic_metal", "catalytic_protease", "nucleotide_binding"):
                    hypotheses.append({
                        "id": f"hyp_motif_{cid}_{m['name']}",
                        "attract": [{"between": ["focal", f"{cid}:{m['start']}-{m['end']}"], "weight": 2.2}],
                        "rationale": f"Catalytic/cofactor motif {m['name']} ({m['match']}) on chain {cid}",
                    })
                    if len(hypotheses) >= 6:
                        break
    elif category == "protein_nucleic_acid":
        for cid, feat in chain_features.items():
            for m in feat.get("motifs", []):
                if m["category"] in ("rna_binding", "nucleic_acid_zinc_finger", "helicase_atpase"):
                    hypotheses.append({
                        "id": f"hyp_na_{cid}_{m['name']}",
                        "attract": [{"between": ["focal", f"{cid}:{m['start']}-{m['end']}"], "weight": 2.5}],
                        "rationale": f"Nucleic-acid binding motif {m['name']} ({m['match']}) on chain {cid}",
                    })
        for p in pockets[:2]:
            hypotheses.append({
                "id": f"hyp_{p['id']}",
                "attract": [{"between": ["focal", p["select"]], "weight": 2.2}],
                "rationale": f"Conserved surface cleft {p['id']} (cons={p['cons']})",
            })
    elif category == "conformation":
        hypotheses.append({
            "id": "hyp_hinge_open",
            "conformation": {"mode": "fiedler_hinge", "exclude_closed_latch": True},
            "rationale": "Single-chain conformation switch via Fiedler domain hinge separation",
        })
    else:
        for p in pockets[:3]:
            hypotheses.append({
                "id": f"hyp_{p['id']}",
                "attract": [{"between": [focal_sel, p["select"]], "weight": 2.5}],
                "rationale": f"Exposed conserved patch {p['id']} (score={p['score']}, sasa={p['sasa']})",
            })
        if (category == "homomer" or msa_info.get("any_orphan_msa")) and pca_patches:
            first_ch = next(iter(pca_patches))
            for hem in ("pc0_pos", "pc0_neg", "pc1_pos", "pc1_neg"):
                rlist = pca_patches[first_ch].get(hem, [])
                if len(rlist) >= 4:
                    sel = compress_residue_list([(first_ch, r) for r in rlist], gap_merge=2)
                    hypotheses.append({
                        "id": f"hyp_pca_{first_ch}_{hem}",
                        "attract": [{"between": [focal_sel, sel], "weight": 2.0}],
                        "rationale": f"PCA surface hemisphere {hem} on chain {first_ch} for symmetric/orphan scan",
                    })

    return exclusions, advisory_exclusions, hypotheses


def probe_biology(
    job_path: Path,
    t0_cif: Optional[Path] = None,
    t0_records: Optional[Sequence[Dict[str, Any]]] = None,
    online: bool = False,
    blind_eval: bool = False,
    exclude_ids: Sequence[str] = (),
    cutoff_date: Optional[str] = None,
    http_get: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Build a complete deterministic biological & structural dossier for a job."""
    job_p = Path(job_path)
    onto = parse_job_ontology(job_p)
    msa_info = summarize_msa(job_p, onto)
    msa_cons = compute_msa_conservation(job_p, onto)

    # Optional 3D T0 parsing before pro-peptide pLDDT lookup
    t0_atoms: List[Dict[str, Any]] = []
    tok_chains: List[str] = []
    tok_res: List[int] = []
    tok_comps: List[str] = []
    rel_sasa: Optional[np.ndarray] = None
    tok_plddt: Optional[np.ndarray] = None
    t0_rep_xyz: Optional[np.ndarray] = None
    chain_comp: Dict[str, int] = {}
    has_t0 = t0_cif is not None and Path(t0_cif).exists()

    if has_t0:
        cif_p = Path(t0_cif)  # type: ignore[arg-type]
        t0_atoms = parse_cif_atoms(cif_p)
        tok_chains, tok_res, tok_comps = build_token_grid(cif_p, onto)
        _, _, atom_tok = map_atoms_to_tokens(t0_atoms, tok_chains, tok_res)
        t0_rep_xyz = compute_token_rep_xyz(t0_atoms, atom_tok, len(tok_chains))
        tok_plddt = compute_token_plddt(t0_atoms, atom_tok, len(tok_chains))
        rel_sasa = compute_role_assembled_sasa(t0_atoms, tok_chains, tok_res, tok_comps, onto)
        comp_groups, _, _ = infer_rigid_components(cif_p, onto)
        chain_comp = build_chain_component_map(
            onto.get("focal_chains", []), onto.get("partner_chains", []), comp_groups
        )

    # Per-chain 1-based residue pLDDT arrays (averaging over per-atom PTM tokens so length == p["length"])
    chain_plddt: Dict[str, np.ndarray] = {}
    if has_t0 and tok_plddt is not None:
        poly_len = {p["id"]: int(p["length"]) for p in onto.get("polymers", [])}
        by_ch_res_vals: Dict[Tuple[str, int], List[float]] = {}
        for ti, (c, r) in enumerate(zip(tok_chains, tok_res)):
            if c in poly_len:
                by_ch_res_vals.setdefault((c, int(r)), []).append(float(tok_plddt[ti]))
        for c, L_c in poly_len.items():
            if L_c > 0:
                arr_c = np.zeros(L_c, dtype=np.float32)
                for r_i in range(1, L_c + 1):
                    vs = by_ch_res_vals.get((c, r_i))
                    arr_c[r_i - 1] = float(np.mean(vs)) if vs else 0.0
                chain_plddt[c] = arr_c

    online_annotations: Optional[Dict[str, Any]] = None
    uniprot_propeptides: Dict[str, List[int]] = {}
    uniprot_by_chain: Dict[str, List[Dict[str, Any]]] = {}
    if online:
        online_annotations = _fetch_online_sequence_annotations(
            onto,
            blind_eval=blind_eval,
            exclude_ids=exclude_ids,
            cutoff_date=cutoff_date,
            http_get=http_get,
            job_path=job_p,
        )
        for mf in (online_annotations.get("mapped_features") or []):
            ch_m = str(mf.get("chain", ""))
            if ch_m:
                uniprot_by_chain.setdefault(ch_m, []).append(mf)
            if str(mf.get("feature_type", "")).lower() == "propeptide":
                t_res = [int(r) for r in (mf.get("target_residues") or [])]
                if ch_m and t_res:
                    uniprot_propeptides.setdefault(ch_m, []).extend(t_res)

    atoms_by_chain_t0: Dict[str, List[Dict[str, Any]]] = {}
    for a in t0_atoms:
        atoms_by_chain_t0.setdefault(a["chain"], []).append(a)

    chain_features: Dict[str, Dict[str, Any]] = {}
    for p in onto.get("polymers", []):
        cid = p["id"]
        seq = p.get("seq", "")
        if p.get("kind") == "protein":
            ig = detect_ig_cdrs_and_framework(seq)
            tm = detect_tm_and_named_loops(seq)
            bb_info = detect_beta_barrel_membrane(
                seq,
                chain_atoms=atoms_by_chain_t0.get(cid) if has_t0 else None,
                uniprot_features=uniprot_by_chain.get(cid),
            )
            if bb_info.get("is_beta_barrel"):
                tm["is_beta_barrel"] = True
                tm["is_membrane"] = True
                tm["barrel_strands"] = bb_info.get("barrel_strands", [])
                tm["barrel_source"] = bb_info.get("source", "")
                if not tm.get("tm_core") and bb_info.get("barrel_core"):
                    tm["barrel_exterior_res"] = bb_info["barrel_core"]
            sig_raw = list(tm["signal_peptide"] if tm["signal_peptide"] else detect_signal_peptide_span(seq))
            pld = chain_plddt.get(cid)
            sig = list(sig_raw)
            sig_mean_plddt: Optional[float] = None
            sig_suppressed = False
            if sig_raw and has_t0 and pld is not None and len(pld) > 0:
                sig_vals = [float(pld[r - 1]) for r in sig_raw if 1 <= r <= len(pld)]
                if sig_vals:
                    sig_mean_plddt = round(float(np.mean(sig_vals)), 2)
                    # Gate signal_peptide auto-exclusion on T0 mean N-terminal pLDDT < 70.0
                    # so well-folded internal N-terminal helices are never falsely pinned
                    if sig_mean_plddt >= 70.0:
                        sig = []
                        tm["signal_peptide"] = []
                        sig_suppressed = True
            sig_end = sig[-1] if sig else 0
            u_pro = sorted(set(uniprot_propeptides.get(cid, [])))
            pro_seq_only = detect_propeptide(seq, t0_plddt=None, signal_end=sig_end)
            pro = u_pro if u_pro else detect_propeptide(seq, t0_plddt=pld, signal_end=sig_end)
            pro_suppressed = bool(pro_seq_only and not pro and has_t0)
            pro_mean_plddt: Optional[float] = None
            if (pro or pro_seq_only) and has_t0 and pld is not None and len(pld) > 0:
                ref_pro = pro if pro else pro_seq_only
                pvals = [float(pld[r - 1]) for r in ref_pro if 1 <= r <= len(pld)]
                if pvals:
                    pro_mean_plddt = round(float(np.mean(pvals)), 2)
            motifs = scan_sequence_motifs(seq)
            has_low_tails = bool(
                pld is not None and len(pld) >= 10 and (float(pld[0]) < 55.0 or float(pld[-1]) < 55.0)
            )
            chain_features[cid] = {
                "kind": "protein",
                "length": p["length"],
                "modifications": list(p.get("modifications") or []),
                "token_count": int(p.get("token_count", p["length"])),
                "ig": ig,
                "tm": tm,
                "signal_peptide": sig,
                "signal_peptide_raw": sig_raw,
                "signal_peptide_mean_plddt": sig_mean_plddt,
                "signal_peptide_suppressed": sig_suppressed,
                "propeptide": pro,
                "propeptide_mean_plddt": pro_mean_plddt,
                "propeptide_suppressed": pro_suppressed,
                "motifs": motifs,
                "has_low_plddt_tails": has_low_tails,
            }
        else:
            chain_features[cid] = {
                "kind": p["kind"],
                "length": p["length"],
                "modifications": list(p.get("modifications") or []),
                "token_count": int(p.get("token_count", p["length"])),
                "ig": {"is_ig_v": False, "cdr1": [], "cdr2": [], "cdr3": [], "cdrs": [], "framework": [], "cdr3_seq": ""},
                "tm": {"is_membrane": False, "n_tm": 0, "tm_helices": [], "signal_peptide": [], "tm_full": [], "tm_core": [], "named_loops": {}, "extra_all": [], "intra_all": []},
                "signal_peptide": [],
                "propeptide": [],
                "motifs": [],
                "has_low_plddt_tails": False,
            }

    category = _classify_category(onto, chain_features)

    # 3D pockets, PCA surface patches, and biophysics audit
    pockets: List[Dict[str, Any]] = []
    pca_patches: Dict[str, Dict[str, List[int]]] = {}
    t0_contact_audit: Optional[Dict[str, Any]] = None

    if has_t0 and t0_rep_xyz is not None and rel_sasa is not None and tok_plddt is not None:
        partner_set = set(onto.get("partner_chains", []))
        partner_tokens = [i for i, c in enumerate(tok_chains) if c in partner_set]
        if not partner_tokens:
            partner_tokens = [i for i, c in enumerate(tok_chains) if c in set(onto.get("focal_chains", []))]

        cof_chains = {c["id"] for c in onto.get("cofactors", [])}
        cof_pts = [a["xyz"] for a in t0_atoms if a["chain"] in cof_chains]
        cof_xyz = np.array(cof_pts, dtype=np.float64) if cof_pts else None

        pockets = detect_concave_pockets(
            t0_rep_xyz=t0_rep_xyz,
            rel_sasa=rel_sasa,
            tok_plddt=tok_plddt,
            tok_chains=tok_chains,
            tok_res=tok_res,
            partner_tokens=partner_tokens,
            msa_cons=msa_cons,
            cofactor_xyz=cof_xyz,
            top_k=3,
        )

        patch_chains = list(onto.get("partner_chains", [])) or list(onto.get("focal_chains", []))
        poly_ids = {p["id"] for p in onto.get("polymers", [])}
        for cid in patch_chains:
            if cid in poly_ids:
                pca_patches[cid] = detect_pca_surface_patches(
                    t0_atoms, cid, rel_sasa=rel_sasa, tok_chains=tok_chains, tok_res=tok_res
                )

        t0_contact_audit = audit_t0_biophysics(
            Path(t0_cif),  # type: ignore[arg-type]
            onto,
            tok_chains,
            tok_res,
            chain_comp,
            chain_features,
        )

    regime_analysis: Optional[Dict[str, Any]] = None
    if t0_records is not None:
        regime_analysis = classify_regime(
            onto=onto,
            t0_records=t0_records,
            msa_info=msa_info,
            bio_violations=t0_contact_audit,
            is_conf=(category == "conformation"),
        )

    suggested_exclusions, suggested_advisory_exclusions, suggested_hypotheses = _build_suggestions(
        category=category,
        onto=onto,
        chain_features=chain_features,
        pockets=pockets,
        pca_patches=pca_patches,
        msa_info=msa_info,
        has_t0=has_t0,
    )

    return {
        "name": onto["name"],
        "category": category,
        "total_tokens": int(onto.get("total_tokens", 0)),
        "focal_chains": onto["focal_chains"],
        "partner_chains": onto["partner_chains"],
        "chain_features": chain_features,
        "msa_summary": msa_info,
        "pockets": pockets,
        "pca_patches": pca_patches,
        "t0_contact_audit": t0_contact_audit,
        "regime_analysis": regime_analysis,
        "suggested_permanent_exclusions": suggested_exclusions,
        "suggested_advisory_exclusions": suggested_advisory_exclusions,
        "suggested_hypotheses": suggested_hypotheses,
        "online_annotations": online_annotations,
    }
