"""BioPriorCompiler: compile symbolic biological priors & exclusions into 2D Pairformer bias.

Implements four clean physical primitives compiled against unsteered T0:
  1. Hard Exclusion (`exclude`): non-stacking min(B, weight), zeroed intra-component & |i-j|<=4.
  2. Soft Surface Prior (`attract`): automatic T0 SASA attenuation w_surf = clip((rel_sasa-0.10)/0.20, 0, 1)
     on polymers >= 40 aa, hard-clamped peak <= +3.5, fence = 0.0, mandatory ADAPT_RELEASE=1.
  3. Distance Band (`distance_band`): halo expansion on T0 exposed surface R = clip((d_max-8)/2, 3.5, 7.0) A
     at gentle peak <= +1.8 (never forcing 15 A crosslink anchors to 4 A contact).
  4. Conformation / Hinge Switch (`conformation`): Fiedler or explicit domain split + closed-state latch exclusion.

Enforces 5 anti-confirmation-bias invariants:
  - Hard clamp B_pos <= +3.5 raw, fence = 0.0.
  - Mandatory ADAPT_RELEASE=1, REVERT_SNAP=0 whenever max(B) > 0 (sustained=True strictly requires B <= 0).
  - Capacity-normalized C_cap = max(16, 5 * min_side_tokens) to prevent disjunctive dilution of mw_cap.
  - <35% exposed partner surface over-masking circuit breaker.
  - Isolated hypothesis branching (`hypotheses: [H1, H2, ...]`) sharing `exclude` without merging `attract`.
"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .geometry import (
    IG_V_DOMAIN_RE,
    build_smooth_gaussian_bias,
    compute_msa_conservation,
    compute_relative_sasa,
    compute_token_plddt,
    compute_token_rep_xyz,
    detect_ig_v_domain,
    extract_exact2d_pairs,
    map_atoms_to_tokens,
    parse_cif_atoms,
)

# Kyte-Doolittle hydropathy scale for transmembrane belt & signal peptide detection
KD_HYDROPATHY: Dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

MAX_POSITIVE_PEAK = 3.5
MAX_DISTANCE_BAND_PEAK = 1.8
DEFAULT_EXCL_WEIGHT = -10.0
DEFAULT_MAX_MASKED_SURF_FRAC = 0.35
DEFAULT_PERMANENT_SELECTORS = ("framework", "tm_belt", "signal_peptide")
CLEFT_FLOOR_SELECTORS = ("cofactor_shell", "pocket_patches", "motif")


class OverMaskError(ValueError):
    """Raised when cumulative exclusion exceeds the exposed-surface circuit breaker."""


class SpecValidationError(ValueError):
    """Raised when a SteerSpec violates physical or anti-confirmation-bias invariants."""


def load_spec(spec_or_path: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load a SteerSpec from a YAML/JSON file path or return a shallow copy of a dict."""
    if isinstance(spec_or_path, dict):
        return dict(spec_or_path)
    p = Path(spec_or_path)
    txt = p.read_text()
    if p.suffix.lower() == ".json":
        return json.loads(txt)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(txt)
        if not isinstance(data, dict):
            raise SpecValidationError(f"Spec {p} did not parse to a mapping")
        return data
    except ImportError:
        try:
            return json.loads(txt)
        except json.JSONDecodeError as exc:
            raise SpecValidationError(
                f"PyYAML is not installed and {p} is not valid JSON"
            ) from exc


@dataclass
class CompiledBranch:
    branch_id: str
    bias_matrix: np.ndarray  # [N, N] float32
    sustained: bool = False
    has_positive: bool = False
    adapt_release: bool = True
    release_mode: str = "adaptive"  # "adaptive" | "warmup_hold" | "sustained"
    hold_passes: int = 6
    revert_snap: bool = False
    cap_pairs: int = 0
    n_pos: int = 0
    n_neg: int = 0
    masked_surf_frac: float = 0.0
    masked_surf_frac_raw: float = 0.0
    overmask_tripped: bool = False
    mean_attract_sasa: float = 1.0
    n_attract_terms: int = 0
    attract_pairs: List[Tuple[int, int]] = field(default_factory=list)
    exclude_pairs: List[Tuple[int, int]] = field(default_factory=list)
    pinned_exclude_mat: Optional[np.ndarray] = None
    pinned_exclude_pairs: List[Tuple[int, int]] = field(default_factory=list)
    seed_cif: Optional[str] = None
    has_explicit_attract: bool = False
    distance_bands: List[Dict[str, Any]] = field(default_factory=list)
    conformation_env: Dict[str, str] = field(default_factory=dict)
    msa_max_seqs: Optional[int] = None
    scout_mode: str = "standard"  # "standard" | "peel_scouts" | "sustained_only" | "conformation"
    warnings: List[str] = field(default_factory=list)


@dataclass
class CompiledSpec:
    round_tag: str
    provenance: str
    branches: List[CompiledBranch]
    thermostat: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Sequence-Only Biological Motif & Structural Selectors (Zero Target Leakage)
# ---------------------------------------------------------------------------
def detect_cdr_residues(seq: str) -> Tuple[List[int], List[int]]:
    """Return 1-indexed (cdr_residues, framework_residues) for an Ig V-domain sequence.

    Uses conserved sequence anchors Cys23, Trp41, and Y[YFH]C...WG.G / FG.G (IMGT/Chothia).
    """
    L = len(seq)
    v_dom = detect_ig_v_domain(seq)
    if v_dom is None:
        return [], list(range(1, L + 1))

    # Locate conserved CDR3 anchor: C ... [WFY]G.G
    m3 = re.search(r"([YFH].?C)(.{4,28}?)([WFY]G.G)", seq)
    if m3:
        c2_pos = m3.start(2)  # 0-based start of CDR3 (right after second conserved Cys)
        cdr3_start = c2_pos + 1  # 1-indexed
        cdr3_end = m3.end(2)     # 1-indexed inclusive
        v_end = min(L, m3.end(3) + 11)
    else:
        m = IG_V_DOMAIN_RE.search(seq)
        assert m is not None
        # Fallback within match
        cdr3_start = m.end() - 14
        cdr3_end = m.end() - 4
        v_end = min(L, m.end() + 12)

    # Locate conserved first Cys (~pos 22-24) and Trp (~pos 36-42) before CDR3
    search_prefix = seq[: max(0, cdr3_start - 35)]
    c1_idx = -1
    w1_idx = -1
    for mw in re.finditer(r"W[YFIHVLM][RQKL]", search_prefix):
        # Look backwards 10..22 residues for conserved Cys
        lo = max(0, mw.start() - 22)
        hi = max(0, mw.start() - 8)
        sub = search_prefix[lo:hi]
        c_pos = sub.rfind("C")
        if c_pos >= 0:
            c1_idx = lo + c_pos + 1  # 1-indexed
            w1_idx = mw.start() + 1  # 1-indexed
            break
    if c1_idx < 0:
        m = IG_V_DOMAIN_RE.search(seq)
        if m:
            c1_idx = m.start() + 1
            w_rel = seq[m.start() + 8 : m.start() + 24].find("W")
            w1_idx = (m.start() + 9 + w_rel) if w_rel >= 0 else (c1_idx + 15)
        else:
            c1_idx, w1_idx = 23, 38

    # IMGT/Chothia intervals relative to C1 (Cys23) and W1 (Trp41)
    cdr1_start = min(L, c1_idx + 4)
    cdr1_end = max(cdr1_start, min(L, w1_idx - 2))
    cdr2_start = min(L, w1_idx + 14)
    cdr2_end = min(L, cdr2_start + 9)

    cdr_set: Set[int] = set()
    for a, b in ((cdr1_start, cdr1_end), (cdr2_start, cdr2_end), (cdr3_start, cdr3_end)):
        for r in range(max(1, a), min(L, b) + 1):
            cdr_set.add(r)

    cdr_list = sorted(cdr_set)
    fw_list = [r for r in range(1, L + 1) if r not in cdr_set]
    return cdr_list, fw_list


def detect_tm_helices(
    seq: str,
    window: int = 19,
    threshold: float = 1.6,
) -> List[Tuple[int, int]]:
    """Detect transmembrane hydrophobic helical spans (1-indexed inclusive) via Kyte-Doolittle."""
    L = len(seq)
    if L < window:
        return []
    vals = np.array([KD_HYDROPATHY.get(ch, 0.0) for ch in seq.upper()], dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    smooth = np.convolve(vals, kernel, mode="valid")  # length L - window + 1
    half = window // 2
    tm_mask = np.zeros(L, dtype=bool)
    for i, score in enumerate(smooth):
        if score >= threshold:
            center = i + half
            lo = max(0, center - half)
            hi = min(L, center + half + 1)
            tm_mask[lo:hi] = True
    # Extract contiguous spans >= 15 aa, skipping N-terminal signal peptides (handled separately)
    spans: List[Tuple[int, int]] = []
    in_span = False
    s = 0
    for i in range(L):
        if tm_mask[i] and not in_span:
            s = i
            in_span = True
        elif not tm_mask[i] and in_span:
            if i - s >= 15:
                spans.append((s + 1, i))
            in_span = False
    if in_span and L - s >= 15:
        spans.append((s + 1, L))
    # If there are >= 2 helices and the first starts at <= 5 and ends <= 30, treat as signal peptide
    if len(spans) >= 2 and spans[0][0] <= 5 and spans[0][1] <= 30:
        spans = spans[1:]
    return spans


def detect_signal_peptide(seq: str, max_len: int = 30) -> List[int]:
    """Detect N-terminal hydrophobic signal peptide (1-indexed residues) from sequence alone."""
    L = len(seq)
    if L < 20:
        return []
    head = seq[: min(L, max_len)].upper()
    vals = np.array([KD_HYDROPATHY.get(ch, 0.0) for ch in head], dtype=np.float64)
    win = 9
    if len(vals) < win + 2:
        return []
    kernel = np.ones(win, dtype=np.float64) / float(win)
    smooth = np.convolve(vals, kernel, mode="valid")
    best_idx = int(np.argmax(smooth))
    if float(smooth[best_idx]) < 1.8:
        return []
    # Find end of hydrophobic H-region + C-region cleavage (~3-5 aa after H-region)
    h_end = best_idx + win
    while h_end < len(head) and vals[h_end] > 0.5:
        h_end += 1
    cleave = min(len(head), h_end + 4)
    if cleave < 14:
        return []
    return list(range(1, cleave + 1))


def detect_soluble_loops(
    seq: str,
    side: str = "all",
    n_term_side: str = "extra",
) -> List[int]:
    """Partition non-TM regions into extracellular/intracellular soluble loops."""
    L = len(seq)
    tm_spans = detect_tm_helices(seq)
    if not tm_spans:
        return list(range(1, L + 1))
    loops: List[Tuple[int, int, str]] = []
    cur_side = n_term_side
    prev = 1
    for s, e in tm_spans:
        if s > prev:
            loops.append((prev, s - 1, cur_side))
        cur_side = "intra" if cur_side == "extra" else "extra"
        prev = e + 1
    if prev <= L:
        loops.append((prev, L, cur_side))
    out: List[int] = []
    for s, e, sd in loops:
        if side in ("all", "", "*") or sd == side:
            out.extend(range(s, e + 1))
    return out


def detect_named_loops_local(
    seq: str,
    trim_rim: int = 3,
    n_term_side: str = "extra",
    threshold: float = 1.6,
) -> Dict[str, Any]:
    """Detect TM helices (optionally rim-trimmed) and named loops (N_term, ECL1..k, ICL1..k, C_term)."""
    try:
        from .bio_tools import detect_tm_and_named_loops  # type: ignore

        res = detect_tm_and_named_loops(
            seq, threshold=threshold, n_term_side=n_term_side, trim_rim=trim_rim
        )
        if isinstance(res, dict) and ("named_loops" in res or "tm_core" in res):
            return {
                "tm_spans": res.get("tm_helices", []),
                "tm_core_res": res.get("tm_core", []),
                "tm_full_res": res.get("tm_full", []),
                "loops": res.get("named_loops", {}),
                "sides": {
                    "extra": res.get("extra_all", []),
                    "intra": res.get("intra_all", []),
                },
            }
    except Exception:
        pass

    L = len(seq)
    tm_raw = detect_tm_helices(seq, threshold=threshold)
    tm_core: List[Tuple[int, int]] = []
    for s, e in tm_raw:
        if trim_rim > 0 and (e - s + 1) > 2 * trim_rim + 4:
            tm_core.append((s + trim_rim, e - trim_rim))
        else:
            tm_core.append((s, e))

    named: Dict[str, List[int]] = {}
    side_map: Dict[str, List[int]] = {"extra": [], "intra": []}
    if not tm_raw:
        named["N_term"] = list(range(1, L + 1))
        side_map[n_term_side] = list(range(1, L + 1))
        return {"tm_spans": tm_raw, "tm_core_spans": tm_core, "loops": named, "sides": side_map}

    cur_side = n_term_side
    ecl_idx = 0
    icl_idx = 0
    prev = 1
    for idx_tm, (s, e) in enumerate(tm_raw):
        if s > prev:
            span = list(range(prev, s))
            if idx_tm == 0:
                named["N_term"] = span
            elif cur_side == "extra":
                ecl_idx += 1
                named[f"ECL{ecl_idx}"] = span
            else:
                icl_idx += 1
                named[f"ICL{icl_idx}"] = span
            side_map.setdefault(cur_side, []).extend(span)
        cur_side = "intra" if cur_side == "extra" else "extra"
        prev = e + 1
    if prev <= L:
        span = list(range(prev, L + 1))
        named["C_term"] = span
        # Also alias final loop if convenient
        if cur_side == "extra":
            ecl_idx += 1
            named.setdefault(f"ECL{ecl_idx}", span)
        else:
            icl_idx += 1
            named.setdefault(f"ICL{icl_idx}", span)
        side_map.setdefault(cur_side, []).extend(span)
    return {"tm_spans": tm_raw, "tm_core_spans": tm_core, "loops": named, "sides": side_map}


def detect_propeptide_local(
    seq: str,
    t0_plddt: Optional[Sequence[float]] = None,
    signal_end: int = 0,
) -> List[int]:
    """Detect cleaved N-terminal zymogen pro-peptide residues (1-indexed)."""
    try:
        from .bio_tools import detect_propeptide  # type: ignore

        res = detect_propeptide(seq, t0_plddt=t0_plddt, signal_end=signal_end)
        if isinstance(res, dict):
            if "residues" in res:
                return [int(r) for r in res["residues"]]
            if res.get("start") and res.get("end"):
                return list(range(int(res["start"]), int(res["end"]) + 1))
        elif isinstance(res, (list, tuple)):
            return [int(r) for r in res]
    except Exception:
        pass

    L = len(seq)
    if signal_end <= 0:
        sig = detect_signal_peptide(seq)
        signal_end = max(sig) if sig else 0
    if L < signal_end + 40:
        return []

    search_start = signal_end + 10
    search_end = min(L - 25, signal_end + 130)
    if search_end <= search_start:
        return []

    sub = seq[search_start:search_end].upper()
    # Look for furin (R.KR / R..R) or dibasic pro-convertase cleavage motifs (KR, RR, RK, KK)
    cleave_pos = -1
    for pat in (r"R.[KR]R", r"[KR]{2}"):
        matches = list(re.finditer(pat, sub))
        if matches:
            cleave_pos = search_start + matches[-1].end()
            break

    if cleave_pos <= signal_end:
        return []

    # Verify with T0 pLDDT drop if available: never auto-pin a well-folded globular N-terminal domain
    if t0_plddt is not None and len(t0_plddt) >= L:
        arr = np.asarray(t0_plddt, dtype=np.float64)
        pro_p = float(np.mean(arr[signal_end:cleave_pos]))
        bnd_p = float(np.mean(arr[max(signal_end, cleave_pos - 4) : min(L, cleave_pos + 2)]))
        core_p = float(np.mean(arr[cleave_pos : min(L, cleave_pos + 60)]))
        if (pro_p < 70.0 or bnd_p < 65.0) and (core_p >= 65.0 or (core_p - pro_p) >= 10.0):
            return list(range(signal_end + 1, cleave_pos + 1))
        return []
    if signal_end > 0:
        return list(range(signal_end + 1, cleave_pos + 1))
    return []


def _selector_func_names(expr: Any) -> Set[str]:
    names: Set[str] = set()
    if isinstance(expr, (list, tuple, set)):
        for el in expr:
            names.update(_selector_func_names(el))
    elif isinstance(expr, str):
        for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr):
            names.add(m.group(1).lower())
    return names


def _is_default_permanent_selector(expr: Any) -> bool:
    return bool(_selector_func_names(expr) & set(DEFAULT_PERMANENT_SELECTORS))


def _is_cleft_floor_selector(expr: Any) -> bool:
    return bool(_selector_func_names(expr) & set(CLEFT_FLOOR_SELECTORS))


# ---------------------------------------------------------------------------
# BioPriorCompiler
# ---------------------------------------------------------------------------
class BioPriorCompiler:
    """Compiles symbolic SteerSpec directives against unsteered T0 into bias matrices."""

    def __init__(
        self,
        onto: Dict[str, Any],
        t0_cif: Path,
        tok_chains: Sequence[str],
        tok_res: Sequence[int],
        tok_comps: Sequence[str],
        chain_comp: Dict[str, int],
        job_path: Optional[Path] = None,
        basin_cifs: Optional[Dict[str, Path]] = None,
        rel_sasa: Optional[np.ndarray] = None,
        tok_plddt: Optional[np.ndarray] = None,
        msa_cons: Optional[Dict[str, np.ndarray]] = None,
        max_masked_surf_frac: float = DEFAULT_MAX_MASKED_SURF_FRAC,
    ) -> None:
        self.onto = onto
        self.t0_cif = Path(t0_cif)
        self.tok_chains = list(tok_chains)
        self.tok_res = list(tok_res)
        self.tok_comps = list(tok_comps)
        self.n_tok = len(self.tok_chains)
        self.chain_comp = dict(chain_comp)
        self.tok_comp = np.array([self.chain_comp.get(c, 0) for c in self.tok_chains], dtype=np.int32)
        self.basin_cifs: Dict[str, Path] = {k: Path(v) for k, v in (basin_cifs or {}).items()}
        self.basin_cifs.setdefault("t0_m1", self.t0_cif)
        self.max_masked_surf_frac = float(max_masked_surf_frac)

        self.t0_atoms = parse_cif_atoms(self.t0_cif)
        self.t0_xyz, _, self.t0_atom_tok = map_atoms_to_tokens(self.t0_atoms, self.tok_chains, self.tok_res)
        self.t0_rep_xyz = compute_token_rep_xyz(self.t0_atoms, self.t0_atom_tok, self.n_tok)

        poly_set = {p["id"] for p in self.onto["polymers"]}
        self.poly_chains = poly_set
        self.poly_len_map = {p["id"]: int(p["length"]) for p in self.onto["polymers"]}
        self.poly_seq_map = {p["id"]: p.get("seq", "") for p in self.onto["polymers"]}

        focal_set = set(self.onto.get("focal_chains", []))
        self.rel_sasa = (
            np.asarray(rel_sasa, dtype=np.float32)
            if rel_sasa is not None
            else compute_relative_sasa(
                self.t0_atoms,
                self.tok_chains,
                self.tok_res,
                self.tok_comps,
                polymer_chains=poly_set,
                focal_chains=focal_set,
            )
        )
        self.tok_plddt = (
            np.asarray(tok_plddt, dtype=np.float32)
            if tok_plddt is not None
            else compute_token_plddt(self.t0_atoms, self.t0_atom_tok, self.n_tok)
        )
        self.msa_cons = (
            msa_cons
            if msa_cons is not None
            else (compute_msa_conservation(job_path, onto) if job_path is not None and Path(job_path).exists() else {})
        )

        # Fast lookup maps (ch_res_to_toks preserves all per-atom tokens for modified PTM residues)
        self.chain_to_toks: Dict[str, List[int]] = {}
        self.ch_res_to_tok: Dict[Tuple[str, int], int] = {}
        self.ch_res_to_toks: Dict[Tuple[str, int], List[int]] = {}
        for i, (c, r) in enumerate(zip(self.tok_chains, self.tok_res)):
            self.chain_to_toks.setdefault(c, []).append(i)
            self.ch_res_to_tok.setdefault((c, int(r)), i)
            self.ch_res_to_toks.setdefault((c, int(r)), []).append(i)

        self.focal_tokens = sorted(
            i for i, c in enumerate(self.tok_chains) if c in set(self.onto.get("focal_chains", []))
        )
        self.partner_tokens = sorted(
            i for i, c in enumerate(self.tok_chains) if c in set(self.onto.get("partner_chains", []))
        )

    def _resolve_chain_id(self, cid: str) -> str:
        cid = str(cid).strip()
        mapped = self.onto.get("raw_to_seq", {}).get(cid)
        if mapped and mapped in self.chain_to_toks:
            return mapped
        if cid in self.chain_to_toks:
            return cid
        return cid

    def _res_to_tokens(self, chain: str, res_list: Sequence[int]) -> List[int]:
        c = self._resolve_chain_id(chain)
        out: List[int] = []
        for r in res_list:
            out.extend(self.ch_res_to_toks.get((c, int(r)), ()))
        return sorted(set(out))

    def _surface_weight(self, tok_idx: int, cleft_floor: bool = False) -> float:
        """Surface weight on polymers >= 40 aa.

        Standard polymer-polymer / residue spans: w_surf = clip((rel_sasa - 0.10) / 0.20, 0, 1).
        Small-molecule ligand cleft-floor selectors (`cofactor_shell`/`pocket_patches`/`motif`):
        w_surf = clip((rel_sasa - 0.02) / 0.12, 0.25, 1.0) so recessed binding pocket floors
        remain accessible without attracting buried hydrophobic cores on polymer-polymer pairs.
        """
        c = self.tok_chains[tok_idx]
        if c not in self.poly_chains:
            return 1.0
        if self.poly_len_map.get(c, 0) < 40:
            return 1.0
        sasa_v = float(self.rel_sasa[tok_idx])
        if cleft_floor and bool(self.onto.get("steered_ligs")):
            return float(np.clip((sasa_v - 0.02) / 0.12, 0.25, 1.0))
        return float(np.clip((sasa_v - 0.10) / 0.20, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Symbolic Selector Evaluation
    # ------------------------------------------------------------------
    def resolve_selector(self, expr: Union[str, List[str], Sequence[int]]) -> List[int]:
        """Resolve a symbolic selector expression into sorted token indices."""
        if isinstance(expr, (list, tuple, set)):
            toks: Set[int] = set()
            for item in expr:
                if isinstance(item, (int, np.integer)):
                    if 0 <= int(item) < self.n_tok:
                        toks.add(int(item))
                else:
                    toks.update(self.resolve_selector(str(item)))
            return sorted(toks)

        s = str(expr).strip()
        if not s:
            return []
        low = s.lower()
        if low == "focal":
            return list(self.focal_tokens)
        if low == "partner":
            return list(self.partner_tokens)
        if low == "all":
            return list(range(self.n_tok))

        # Function-style symbolic selector: func(arg1, kw=val)
        if "(" in s and s.endswith(")"):
            return self._eval_func_selector(s)

        # Comma/semicolon-separated chain/residue spans: "A:242-258,300;B:*" or "A:242-258,A:300,B:*"
        toks_out: Set[int] = set()
        cur_ch: Optional[str] = None
        for seg in s.replace(";", ",").split(","):
            part = seg.strip()
            if not part:
                continue
            if ":" in part:
                ch_raw, rspec = part.split(":", 1)
                cur_ch = self._resolve_chain_id(ch_raw)
                rspec = rspec.strip()
            elif cur_ch is not None and (part == "*" or re.fullmatch(r"\d+(?:-\d+)?", part)):
                rspec = part
            else:
                cur_ch = self._resolve_chain_id(part)
                toks_out.update(self.chain_to_toks.get(cur_ch, []))
                continue
            if rspec == "*":
                toks_out.update(self.chain_to_toks.get(cur_ch, []))
            elif "-" in rspec:
                a_s, b_s = rspec.split("-", 1)
                a_i, b_i = int(a_s), int(b_s)
                for r in range(min(a_i, b_i), max(a_i, b_i) + 1):
                    toks_out.update(self.ch_res_to_toks.get((cur_ch, r), ()))
            else:
                r_i = int(rspec)
                toks_out.update(self.ch_res_to_toks.get((cur_ch, r_i), ()))
        return sorted(toks_out)

    def _eval_func_selector(self, call_str: str) -> List[int]:
        """Safely parse and evaluate symbolic bio-selector calls using Python AST."""
        try:
            tree = ast.parse(call_str, mode="eval")
        except SyntaxError as exc:
            raise SpecValidationError(f"Invalid selector syntax: {call_str!r}") from exc
        if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Name):
            raise SpecValidationError(f"Selector must be a simple function call: {call_str!r}")

        fname = tree.body.func.id.lower()

        def _val(node: ast.AST) -> Any:
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                return node.id  # Allow unquoted chain IDs like cdr(H, L)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -_val(node.operand)
            if isinstance(node, (ast.List, ast.Tuple)):
                return [_val(el) for el in node.elts]
            raise SpecValidationError(f"Unsupported argument in selector {call_str!r}")

        args = [_val(a) for a in tree.body.args]
        kwargs = {kw.arg: _val(kw.value) for kw in tree.body.keywords if kw.arg}

        if fname == "pocket_of":
            basin_id = str(args[0]) if args else str(kwargs.get("basin", "t0_m1"))
            radius = float(kwargs.get("radius", args[1] if len(args) > 1 else 5.0))
            core_only = bool(kwargs.get("core_only", args[2] if len(args) > 2 else False))
            return self._select_pocket_of(basin_id, radius=radius, core_only=core_only)

        if fname in ("cdr", "framework"):
            chains = [str(a) for a in args] if args else list(self.onto.get("ab_chains", []))
            if not chains:
                chains = list(self.onto.get("focal_chains", []))
            out: Set[int] = set()
            for ch_raw in chains:
                ch = self._resolve_chain_id(ch_raw)
                seq = self.poly_seq_map.get(ch, "")
                cdr_r, fw_r = detect_cdr_residues(seq)
                out.update(self._res_to_tokens(ch, cdr_r if fname == "cdr" else fw_r))
            return sorted(out)

        if fname == "tm_belt":
            chains = [str(a) for a in args] if args else list(self.onto.get("partner_chains", []))
            thr = float(kwargs.get("threshold", 1.6))
            core_only = bool(kwargs.get("core_only", True))
            trim_rim = int(kwargs.get("trim_rim", 3)) if core_only else 0
            out = set()
            for ch_raw in chains:
                ch = self._resolve_chain_id(ch_raw)
                seq = self.poly_seq_map.get(ch, "")
                info = detect_named_loops_local(seq, trim_rim=trim_rim, threshold=thr)
                res_key = "tm_core_res" if core_only else "tm_full_res"
                if info.get(res_key):
                    out.update(self._res_to_tokens(ch, info[res_key]))
                else:
                    spans = info.get("tm_core_spans") if core_only else info.get("tm_spans")
                    if spans is None:
                        spans = detect_tm_helices(seq, threshold=thr)
                    for s, e in spans:
                        out.update(self._res_to_tokens(ch, range(int(s), int(e) + 1)))
            return sorted(out)

        if fname == "propeptide":
            chains = [str(a) for a in args] if args else list(self.onto.get("partner_chains", []))
            out = set()
            for ch_raw in chains:
                ch = self._resolve_chain_id(ch_raw)
                seq = self.poly_seq_map.get(ch, "")
                ch_toks = self.chain_to_toks.get(ch, [])
                ch_plddt = [float(self.tok_plddt[t]) for t in ch_toks] if ch_toks else None
                sig = detect_signal_peptide(seq)
                sig_end = max(sig) if sig else 0
                pro_res = detect_propeptide_local(seq, t0_plddt=ch_plddt, signal_end=sig_end)
                out.update(self._res_to_tokens(ch, pro_res))
            return sorted(out)

        if fname == "loop":
            if len(args) < 2:
                raise SpecValidationError(f"loop(chain, name) requires 2 arguments: {call_str!r}")
            ch = self._resolve_chain_id(str(args[0]))
            loop_name = str(args[1]).strip()
            n_term_side = str(kwargs.get("n_term", "extra")).lower()
            seq = self.poly_seq_map.get(ch, "")
            info = detect_named_loops_local(seq, trim_rim=3, n_term_side=n_term_side)
            loops_d = info.get("loops") or {}
            # Case-insensitive lookup supporting both list-of-ints and (start, end) tuple/dict
            target_low = loop_name.lower()
            for k, val in loops_d.items():
                if str(k).lower() == target_low:
                    if isinstance(val, dict) and "start" in val and "end" in val:
                        return self._res_to_tokens(ch, range(int(val["start"]), int(val["end"]) + 1))
                    if isinstance(val, tuple) and len(val) == 2 and all(isinstance(v, (int, np.integer)) for v in val):
                        return self._res_to_tokens(ch, range(int(val[0]), int(val[1]) + 1))
                    return self._res_to_tokens(ch, [int(r) for r in val])
            return []

        if fname == "pocket_patches":
            ch_raw = str(args[0]) if args else (self.onto.get("partner_chains", ["A"])[0])
            top_k = int(kwargs.get("top_k", args[1] if len(args) > 1 else 2))
            return self._select_pocket_patches(ch_raw, top_k=top_k)

        if fname == "pca_patch":
            if len(args) < 2:
                raise SpecValidationError(f"pca_patch(chain, patch_id) requires 2 arguments: {call_str!r}")
            ch_raw = str(args[0])
            patch_id = str(args[1]).strip().lower()
            return self._select_pca_patch(ch_raw, patch_id)

        if fname == "signal_peptide":
            chains = [str(a) for a in args] if args else list(self.onto.get("partner_chains", []))
            max_len = int(kwargs.get("max_len", 30))
            out = set()
            for ch_raw in chains:
                ch = self._resolve_chain_id(ch_raw)
                seq = self.poly_seq_map.get(ch, "")
                out.update(self._res_to_tokens(ch, detect_signal_peptide(seq, max_len=max_len)))
            return sorted(out)

        if fname == "low_plddt_tails":
            ch_raw = str(args[0]) if args else (self.onto.get("partner_chains", ["A"])[0])
            lt = float(kwargs.get("lt", args[1] if len(args) > 1 else 55.0))
            return self._select_low_plddt_tails(ch_raw, lt=lt)

        if fname == "soluble_loops":
            ch_raw = str(args[0]) if args else (self.onto.get("partner_chains", ["A"])[0])
            side = str(kwargs.get("side", args[1] if len(args) > 1 else "all")).lower()
            n_term_side = str(kwargs.get("n_term", "extra")).lower()
            ch = self._resolve_chain_id(ch_raw)
            seq = self.poly_seq_map.get(ch, "")
            return self._res_to_tokens(ch, detect_soluble_loops(seq, side=side, n_term_side=n_term_side))

        if fname == "cofactor_shell":
            cof_name = str(args[0]).upper() if args else ""
            radius = float(kwargs.get("radius", args[1] if len(args) > 1 else 8.0))
            return self._select_cofactor_shell(cof_name, radius=radius)

        if fname == "motif":
            if len(args) < 2:
                raise SpecValidationError(f"motif(chain, pattern) requires 2 arguments: {call_str!r}")
            ch = self._resolve_chain_id(str(args[0]))
            pat = str(args[1])
            pad = int(kwargs.get("pad", 0))
            seq = self.poly_seq_map.get(ch, "")
            out_r: Set[int] = set()
            for m in re.finditer(pat, seq):
                for r in range(max(1, m.start() + 1 - pad), min(len(seq), m.end() + pad) + 1):
                    out_r.add(r)
            return self._res_to_tokens(ch, sorted(out_r))

        if fname == "conserved_patches":
            ch_raw = str(args[0]) if args else (self.onto.get("partner_chains", ["A"])[0])
            top_k = int(kwargs.get("top_k", args[1] if len(args) > 1 else 2))
            patch_radius = float(kwargs.get("radius", 8.0))
            patches = self.find_surface_patches(ch_raw, top_k=top_k, patch_radius=patch_radius)
            out = set()
            for pt in patches:
                out.update(pt["tokens"])
            return sorted(out)

        raise SpecValidationError(f"Unknown symbolic selector: {fname!r} in {call_str!r}")

    def _select_pocket_of(
        self,
        basin_id: str,
        radius: float = 5.0,
        core_only: bool = False,
    ) -> List[int]:
        cif = self.basin_cifs.get(basin_id)
        if cif is None:
            cand = Path(basin_id)
            if cand.exists():
                cif = cand
            else:
                cif = self.t0_cif
        atoms = parse_cif_atoms(cif)
        xyz, _, atom_tok = map_atoms_to_tokens(atoms, self.tok_chains, self.tok_res)
        fset = set(self.focal_tokens)
        pset = set(self.partner_tokens)
        f_idx = [k for k, t in enumerate(atom_tok) if int(t) in fset]
        p_idx = [k for k, t in enumerate(atom_tok) if int(t) in pset]
        if not f_idx or not p_idx:
            return []
        f_xyz = xyz[f_idx]
        p_xyz = xyz[p_idx]
        d2 = np.sum((p_xyz[:, None, :] - f_xyz[None, :, :]) ** 2, axis=-1)
        min_d2 = d2.min(axis=1)
        eff_r = min(float(radius), 4.0) if core_only else float(radius)
        tok_min_d2: Dict[int, float] = {}
        for i in np.where(min_d2 <= eff_r * eff_r)[0]:
            t = int(atom_tok[p_idx[i]])
            v = float(min_d2[i])
            if t not in tok_min_d2 or v < tok_min_d2[t]:
                tok_min_d2[t] = v
        if not core_only or not tok_min_d2:
            return sorted(tok_min_d2.keys())
        # core_only=True: exclude inner pocket floor (<=3.5 A or buried rel_sasa < 0.35),
        # leaving solvent-exposed peripheral subsite rim loops (rel_sasa >= 0.35, >3.5 A) open!
        core_hit = [
            t for t, md2 in tok_min_d2.items()
            if md2 <= 3.5 * 3.5 or float(self.rel_sasa[t]) < 0.35
        ]
        if core_hit:
            return sorted(core_hit)
        # Fallback if every <=4.0 A contact residue is highly solvent-exposed: keep closest inner contacts
        min_seen = min(tok_min_d2.values())
        thr2 = max(3.6 * 3.6, min_seen + 0.25)
        return sorted(t for t, md2 in tok_min_d2.items() if md2 <= thr2)

    def _select_low_plddt_tails(self, ch_raw: str, lt: float = 55.0) -> List[int]:
        ch = self._resolve_chain_id(ch_raw)
        toks = self.chain_to_toks.get(ch, [])
        if not toks:
            return []
        # N-terminal contiguous tail
        out: Set[int] = set()
        for t in toks:
            if float(self.tok_plddt[t]) < lt:
                out.add(t)
            else:
                break
        # C-terminal contiguous tail
        for t in reversed(toks):
            if float(self.tok_plddt[t]) < lt:
                out.add(t)
            else:
                break
        return sorted(out)

    def _select_cofactor_shell(self, cof_name: str, radius: float = 8.0) -> List[int]:
        cof_atoms = [
            a for a in self.t0_atoms
            if a.get("comp", "").upper() == cof_name
            or a.get("chain", "").upper() == cof_name
            or a.get("elem", "").upper() == cof_name
        ]
        if not cof_atoms:
            return []
        c_xyz = np.array([a["xyz"] for a in cof_atoms], dtype=np.float32)
        pset = set(self.partner_tokens)
        p_idx = [k for k, t in enumerate(self.t0_atom_tok) if int(t) in pset]
        if not p_idx:
            return []
        p_xyz = self.t0_xyz[p_idx]
        d2 = np.sum((p_xyz[:, None, :] - c_xyz[None, :, :]) ** 2, axis=-1)
        min_d2 = d2.min(axis=1)
        hit = {int(self.t0_atom_tok[p_idx[i]]) for i in np.where(min_d2 <= radius * radius)[0]}
        return sorted(hit)

    def _select_pocket_patches(self, ch_raw: str, top_k: int = 2, patch_radius: float = 8.0) -> List[int]:
        """Select top-k concave pocket tokens on chain `ch_raw`."""
        ch = self._resolve_chain_id(ch_raw)
        ch_toks = [t for t in self.chain_to_toks.get(ch, []) if np.isfinite(self.t0_rep_xyz[t, 0])]
        if not ch_toks:
            return []
        try:
            from .bio_tools import detect_concave_pockets  # type: ignore

            pockets = detect_concave_pockets(
                self.t0_rep_xyz,
                self.rel_sasa,
                self.tok_plddt,
                self.tok_chains,
                self.tok_res,
                ch_toks,
                msa_cons=self.msa_cons,
                top_k=top_k,
            )
            out_bt: Set[int] = set()
            for pk in (pockets or [])[:top_k]:
                if isinstance(pk, dict):
                    if "tokens" in pk:
                        out_bt.update(int(t) for t in pk["tokens"])
                    elif "residues" in pk:
                        out_bt.update(self._res_to_tokens(ch, pk["residues"]))
            if out_bt:
                return sorted(out_bt)
        except Exception:
            pass

        # Fallback: concave pockets = moderate-to-exposed residues (rel_sasa >= 0.04) with highest
        # heavy-neighbor enclosure within 10 A
        cand = [t for t in ch_toks if float(self.rel_sasa[t]) >= 0.04]
        if not cand:
            cand = list(ch_toks)
        all_xyz = self.t0_rep_xyz[ch_toks]
        cand_xyz = self.t0_rep_xyz[cand]
        d2_all = np.sum((cand_xyz[:, None, :] - all_xyz[None, :, :]) ** 2, axis=-1)
        nbr_cnt = np.sum((d2_all > 1.0) & (d2_all <= 100.0), axis=1).astype(np.float64)
        # Prefer recessed clefts (high neighbor enclosure + accessible surface)
        sasa_w = np.clip(self.rel_sasa[cand], 0.04, 0.70)
        scores = nbr_cnt * (0.5 + 0.5 * (1.0 - sasa_w))
        order = np.argsort(-scores)
        used: Set[int] = set()
        out: Set[int] = set()
        pr2 = patch_radius * patch_radius
        n_found = 0
        for oi in order:
            seed_t = cand[int(oi)]
            if seed_t in used:
                continue
            d2_s = np.sum((cand_xyz - self.t0_rep_xyz[seed_t][None, :]) ** 2, axis=-1)
            members = [cand[j] for j in np.where(d2_s <= pr2)[0] if cand[j] not in used]
            if not members:
                continue
            used.update(members)
            out.update(members)
            n_found += 1
            if n_found >= top_k:
                break
        return sorted(out)

    def _select_pca_patch(self, ch_raw: str, patch_id: str) -> List[int]:
        """Select monomer PCA cardinal (pc0_pos..pc2_neg) or octant (oct_ppp..oct_nnn) surface patch."""
        ch = self._resolve_chain_id(ch_raw)
        ch_toks = [t for t in self.chain_to_toks.get(ch, []) if np.isfinite(self.t0_rep_xyz[t, 0])]
        if not ch_toks:
            return []
        pid = patch_id.strip().lower()
        try:
            from .bio_tools import detect_pca_surface_patches  # type: ignore

            patches = detect_pca_surface_patches(
                self.t0_atoms,
                ch,
                rel_sasa=self.rel_sasa,
                tok_chains=self.tok_chains,
                tok_res=self.tok_res,
            )
            # Support both oct_pnp ('n') and oct_pmp ('m') octant conventions
            alt_pid = pid
            if pid.startswith("oct_") and len(pid) == 7:
                alt_pid = "oct_" + pid[4:].replace("n", "m")
            if isinstance(patches, dict):
                val = patches.get(pid) or patches.get(alt_pid)
                if isinstance(val, dict):
                    if "tokens" in val:
                        return sorted(int(t) for t in val["tokens"])
                    if "residues" in val:
                        return self._res_to_tokens(ch, val["residues"])
                elif isinstance(val, (list, tuple)) and val:
                    return self._res_to_tokens(ch, [int(r) for r in val])
        except Exception:
            pass

        exposed = [t for t in ch_toks if float(self.rel_sasa[t]) >= 0.20]
        if len(exposed) < 4:
            exposed = list(ch_toks)
        pts = self.t0_rep_xyz[exposed].astype(np.float64)
        centered = pts - pts.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        # Canonical deterministic axis signs
        axes = vt[:3].copy()
        for k in range(axes.shape[0]):
            proj_k = centered @ axes[k]
            idx_max = int(np.argmax(np.abs(proj_k)))
            if proj_k[idx_max] < 0.0:
                axes[k] = -axes[k]
        coords = centered @ axes.T  # [M, 3]

        m_card = re.fullmatch(r"pc([012])_(pos|neg)", pid)
        if m_card:
            ax = int(m_card.group(1))
            sgn = 1.0 if m_card.group(2) == "pos" else -1.0
            vals = sgn * coords[:, ax]
            thr = float(np.quantile(vals, 0.65))
            sel = [exposed[i] for i in range(len(exposed)) if vals[i] >= thr]
            return sorted(sel)

        m_oct = re.fullmatch(r"oct_([pnm])([pnm])([pnm])", pid)
        if m_oct:
            signs = [1.0 if m_oct.group(k) == "p" else -1.0 for k in (1, 2, 3)]
            sel = [
                exposed[i]
                for i in range(len(exposed))
                if (coords[i, 0] * signs[0] >= 0.0)
                and (coords[i, 1] * signs[1] >= 0.0)
                and (coords[i, 2] * signs[2] >= 0.0)
            ]
            if not sel:
                # Fallback to nearest top-25% in octant direction
                dir_v = np.array(signs, dtype=np.float64)
                proj = coords @ dir_v
                thr = float(np.quantile(proj, 0.75))
                sel = [exposed[i] for i in range(len(exposed)) if proj[i] >= thr]
            return sorted(sel)

        raise SpecValidationError(
            f"Unknown pca_patch id {patch_id!r}; expected pc[0-2]_(pos|neg) or oct_[pn][pn][pn]"
        )

    def find_surface_patches(
        self,
        ch_raw: Optional[str] = None,
        exclude_tokens: Optional[Set[int]] = None,
        top_k: int = 3,
        patch_radius: float = 8.0,
        min_sasa: float = 0.25,
        min_plddt: float = 65.0,
    ) -> List[Dict[str, Any]]:
        """Rank exposed partner surface patches by MSA_conservation x local concavity."""
        excl = exclude_tokens or set()
        if ch_raw is not None:
            chains = [self._resolve_chain_id(ch_raw)]
            cand_toks = [t for c in chains for t in self.chain_to_toks.get(c, [])]
        else:
            cand_toks = list(self.partner_tokens)

        exposed = [
            t for t in cand_toks
            if t not in excl
            and float(self.rel_sasa[t]) >= min_sasa
            and float(self.tok_plddt[t]) >= min_plddt
            and np.isfinite(self.t0_rep_xyz[t, 0])
        ]
        if not exposed:
            # Relax pLDDT slightly if all tokens are unconfident/synthetic
            exposed = [
                t for t in cand_toks
                if t not in excl
                and float(self.rel_sasa[t]) >= min_sasa
                and np.isfinite(self.t0_rep_xyz[t, 0])
            ]
        if not exposed:
            return []

        all_valid = [t for t in cand_toks if np.isfinite(self.t0_rep_xyz[t, 0])]
        all_xyz = self.t0_rep_xyz[all_valid]
        exp_xyz = self.t0_rep_xyz[exposed]

        # Concavity proxy: normalized number of heavy neighbors within 10 A (pockets have more neighbors than flat tips)
        d2_all = np.sum((exp_xyz[:, None, :] - all_xyz[None, :, :]) ** 2, axis=-1)
        nbr_cnt = np.sum((d2_all > 1.0) & (d2_all <= 100.0), axis=1).astype(np.float64)
        concavity = np.clip(nbr_cnt / max(1.0, float(np.max(nbr_cnt))), 0.1, 1.0)

        cons_vals = np.empty(len(exposed), dtype=np.float64)
        for i, t in enumerate(exposed):
            c = self.tok_chains[t]
            r = self.tok_res[t] - 1
            arr = self.msa_cons.get(c)
            cons_vals[i] = float(arr[r]) if (arr is not None and 0 <= r < len(arr)) else 0.5

        scores = cons_vals * (0.4 + 0.6 * concavity)
        order = np.argsort(-scores)

        used: Set[int] = set()
        patches: List[Dict[str, Any]] = []
        pr2 = patch_radius * patch_radius
        for oi in order:
            seed_t = exposed[int(oi)]
            if seed_t in used:
                continue
            d2_seed = np.sum((exp_xyz - self.t0_rep_xyz[seed_t][None, :]) ** 2, axis=-1)
            members = [exposed[j] for j in np.where(d2_seed <= pr2)[0] if exposed[j] not in used]
            if not members:
                continue
            for m in members:
                used.add(m)
            # Compress contiguous residue span on dominant chain
            ch = self.tok_chains[seed_t]
            res_nums = sorted(self.tok_res[m] for m in members if self.tok_chains[m] == ch)
            sel_str = f"{ch}:{res_nums[0]}-{res_nums[-1]}" if len(res_nums) > 1 else f"{ch}:{res_nums[0]}"
            mean_cons = float(np.mean([
                self.msa_cons[self.tok_chains[m]][self.tok_res[m] - 1]
                if (self.tok_chains[m] in self.msa_cons and 0 <= self.tok_res[m] - 1 < len(self.msa_cons[self.tok_chains[m]]))
                else 0.5
                for m in members
            ]))
            mean_sasa = float(np.mean([float(self.rel_sasa[m]) for m in members]))
            patches.append({
                "select": sel_str,
                "cons": round(mean_cons, 2),
                "sasa": round(mean_sasa, 2),
                "score": round(float(scores[int(oi)]), 3),
                "tokens": sorted(members),
            })
            if len(patches) >= top_k:
                break
        return patches

    # ------------------------------------------------------------------
    # Compilation of Primitives & Circuit Breakers
    # ------------------------------------------------------------------
    def _compute_cap_pairs(self, pos_pairs: Sequence[Tuple[int, int]]) -> int:
        if not pos_pairs:
            return 0
        by_comp: Dict[int, Set[int]] = {}
        for i, j in pos_pairs:
            by_comp.setdefault(int(self.tok_comp[i]), set()).add(i)
            by_comp.setdefault(int(self.tok_comp[j]), set()).add(j)
        counts = sorted((len(s) for s in by_comp.values()), reverse=True)
        if len(counts) >= 2:
            n_minor = sum(counts[1:])
        else:
            n_minor = max(1, counts[0] // 2)
        return max(16, int(math.ceil(5.0 * n_minor)))

    def _exposed_partner_tokens(self, sasa_thr: float = 0.20) -> Set[int]:
        return {
            t for t in self.partner_tokens
            if float(self.rel_sasa[t]) >= sasa_thr or self.tok_chains[t] not in self.poly_chains
        }

    def _active_focal_indices(
        self,
        mat: np.ndarray,
        exp_partner: Sequence[int],
    ) -> Optional[np.ndarray]:
        """Return active focal paratope token indices (excluding focal non-binding-face tokens masked across 100% of partner).

        When `framework('H','L')` masks antibody framework columns uniformly across every partner residue while
        leaving CDR paratope tokens open across the entire partner, active focal indices = CDRs (`masked_surf_frac = 0.0`).
        When `between: ['B:15-180', 'A:45-110']` masks a subset of partner surface (`A:45-110`), `B:15-180` remains open
        on the rest of `A`, so active focal indices = all of `B` and `masked_surf_frac` reflects fractional coverage!
        When 100% of focal tokens are masked across 100% of partner tokens (total partner blackout), returns full `focal_tokens`.
        """
        if not self.focal_tokens:
            return None
        f_arr = np.asarray(self.focal_tokens, dtype=np.int64)
        if not exp_partner or f_arr.size == 0:
            return f_arr
        p_arr = np.asarray(list(exp_partner), dtype=np.int64)
        sub = mat[np.ix_(p_arr, f_arr)]  # [n_exp_partner, n_focal]
        diag_band = np.abs(p_arr[:, None] - f_arr[None, :]) <= 4
        uniformly_masked_focal = np.all((sub < -0.5) | diag_band, axis=0)
        if np.any(uniformly_masked_focal) and not np.all(uniformly_masked_focal):
            return f_arr[~uniformly_masked_focal]
        return f_arr

    def _partner_token_mask_weight(self, mat: np.ndarray, t: int, focal_idx: Optional[np.ndarray]) -> float:
        """Fractional exclusion coverage of exposed partner token `t` against active focal paratope / other partner chains."""
        f_cov = 0.0
        if focal_idx is not None and focal_idx.size > 0:
            f_cov = float(np.mean(mat[t, focal_idx] < -0.5))
        if f_cov >= 1.0 - 1e-9:
            return 1.0
        row = mat[t]
        if not np.any(row < -0.5):
            return f_cov
        t_ch = self.tok_chains[t]
        other_partner = [p for p in self.partner_tokens if self.tok_chains[p] != t_ch]
        o_cov = 0.0
        if other_partner:
            op_arr = np.asarray(other_partner, dtype=np.int64)
            o_cov = float(np.mean(row[op_arr] < -0.5))
        if focal_idx is None or focal_idx.size == 0:
            any_cov = 1.0 if float(np.min(row)) < -0.5 else 0.0
            return max(o_cov, any_cov)
        return max(f_cov, o_cov)

    def _allow_between_pair(
        self,
        i: int,
        j: int,
        allow_cross_chain: bool,
        allow_disjoint_intra: bool,
    ) -> bool:
        """Check whether token pair (i, j) is eligible for stamping."""
        if abs(i - j) <= 4:
            return False
        if self.tok_comp[i] != self.tok_comp[j]:
            return True
        if allow_cross_chain and self.tok_chains[i] != self.tok_chains[j]:
            return True
        if (
            allow_disjoint_intra
            and self.tok_chains[i] == self.tok_chains[j]
            and abs(int(self.tok_res[i]) - int(self.tok_res[j])) > 12
            and abs(i - j) > 12
        ):
            return True
        return False

    def _apply_overmask_guard(
        self,
        excl_mat: np.ndarray,
        strict_overmask: bool = False,
        allow_overmask: bool = False,
    ) -> Tuple[np.ndarray, float, float, bool]:
        """Enforce <35% exposed-partner-surface over-masking circuit breaker (covering both select: and between:)."""
        exp_partner = sorted(self._exposed_partner_tokens(sasa_thr=0.20))
        if not exp_partner:
            return excl_mat, 0.0, 0.0, False

        def _surface_cov_and_toks(mat: np.ndarray) -> Tuple[float, List[Tuple[float, int]]]:
            focal_idx = self._active_focal_indices(mat, exp_partner)
            w_list: List[Tuple[float, int]] = []
            w_sum = 0.0
            for t in exp_partner:
                wt = self._partner_token_mask_weight(mat, t, focal_idx)
                w_sum += wt
                if wt > 1e-6:
                    w_list.append((wt, t))
            return w_sum / float(len(exp_partner)), w_list

        raw_frac, masked_w = _surface_cov_and_toks(excl_mat)
        if raw_frac <= self.max_masked_surf_frac + 1e-9:
            return excl_mat, raw_frac, raw_frac, False

        if strict_overmask:
            raise OverMaskError(
                f"Over-masking circuit breaker tripped: {raw_frac:.1%} of exposed partner surface "
                f"masked (> {self.max_masked_surf_frac:.0%} limit). Reset mask or narrow exclusions."
            )
        if allow_overmask:
            return excl_mat, raw_frac, raw_frac, True

        # Auto-clip lowest-priority masked partner tokens until effective fraction <= max_masked_surf_frac
        budget_w = self.max_masked_surf_frac * float(len(exp_partner))
        scores = []
        for wt, t in masked_w:
            row = excl_mat[t]
            min_w = float(np.min(row))
            cnt = int(np.sum(row < -0.5))
            scores.append((min_w, -cnt, wt, t))
        scores.sort()
        kept_w = 0.0
        drop_toks: List[int] = []
        for _min_w, _neg_cnt, wt, t in scores:
            if kept_w + wt <= budget_w + 1e-9 or kept_w == 0.0:
                kept_w += wt
            else:
                drop_toks.append(t)
        clipped = excl_mat.copy()
        for t in drop_toks:
            clipped[t, :] = np.maximum(clipped[t, :], 0.0)
            clipped[:, t] = np.maximum(clipped[:, t], 0.0)
        eff_frac, _ = _surface_cov_and_toks(clipped)
        return clipped, eff_frac, raw_frac, True

    def _stamp_exclude_list(
        self,
        excl_mat: np.ndarray,
        excl_items: Sequence[Dict[str, Any]],
        pinned_mat: Optional[np.ndarray] = None,
    ) -> Tuple[bool, List[str]]:
        sustained = False
        warnings: List[str] = []
        for item in excl_items:
            if isinstance(item, str):
                s_raw = item.strip()
                # Support intramolecular/cross-chain pair shorthand "B:1-76..B:141-328" or "B:1-76↔B:141-328"
                for sep in ("↔", "<->", "..", "|"):
                    if sep in s_raw:
                        lhs, rhs = s_raw.split(sep, 1)
                        item = {"between": [lhs.strip(), rhs.strip()]}
                        break
                else:
                    item = {"select": s_raw}
            sel = item.get("select", "")
            weight = float(item.get("weight", DEFAULT_EXCL_WEIGHT))
            weight = float(np.clip(weight, -12.0, 0.0))
            if item.get("sustained", False):
                sustained = True
            if "permanent" in item:
                is_perm = bool(item["permanent"])
            else:
                is_perm = _is_default_permanent_selector(sel) or (
                    "between" in item and _is_default_permanent_selector(item["between"])
                )

            explicit_between = "between" in item
            allow_intra = False
            # Optional explicit `between: [A, B]`, else pair selected tokens with opposite side
            if explicit_between:
                a_toks = self.resolve_selector(item["between"][0])
                b_toks = self.resolve_selector(item["between"][1])
                allow_intra = bool(item.get("intra_chain", False)) or set(a_toks).isdisjoint(set(b_toks))
            elif "pairs" in item:
                for i, j in item["pairs"]:
                    if (self.tok_comp[i] != self.tok_comp[j] or self.tok_chains[i] != self.tok_chains[j]) and abs(i - j) > 4:
                        excl_mat[i, j] = excl_mat[j, i] = min(excl_mat[i, j], weight)
                        if is_perm and pinned_mat is not None:
                            pinned_mat[i, j] = pinned_mat[j, i] = min(pinned_mat[i, j], weight)
                continue
            else:
                sel_toks = self.resolve_selector(sel)
                if not sel_toks:
                    warnings.append(f"Empty exclusion selector: {sel!r}")
                    continue
                sel_set = set(sel_toks)
                fset = set(self.focal_tokens)
                # If selected tokens are mostly partner -> pair against focal; if focal -> pair against partner
                if sel_set & fset and not (sel_set - fset):
                    a_toks = sel_toks
                    b_toks = self.partner_tokens
                else:
                    a_toks = self.focal_tokens
                    b_toks = sel_toks

            for i in a_toks:
                for j in b_toks:
                    if not self._allow_between_pair(i, j, allow_cross_chain=explicit_between, allow_disjoint_intra=(explicit_between and allow_intra)):
                        continue
                    excl_mat[i, j] = excl_mat[j, i] = min(excl_mat[i, j], weight)
                    if is_perm and pinned_mat is not None:
                        pinned_mat[i, j] = pinned_mat[j, i] = min(pinned_mat[i, j], weight)
        return sustained, warnings

    def _expand_halo_tokens(self, seed_toks: Sequence[int], radius: float) -> List[int]:
        """Expand anchor tokens across exposed surface of the same chain(s) within `radius` A on T0."""
        if not seed_toks:
            return []
        seed_chains = {self.tok_chains[t] for t in seed_toks}
        seed_xyz = np.array(
            [self.t0_rep_xyz[t] for t in seed_toks if np.isfinite(self.t0_rep_xyz[t, 0])],
            dtype=np.float32,
        )
        if len(seed_xyz) == 0:
            return sorted(set(seed_toks))
        out: Set[int] = set(seed_toks)
        r2 = radius * radius
        for ch in seed_chains:
            for t in self.chain_to_toks.get(ch, []):
                if not np.isfinite(self.t0_rep_xyz[t, 0]):
                    continue
                if ch in self.poly_chains and float(self.rel_sasa[t]) < 0.15:
                    continue
                d2 = float(np.min(np.sum((seed_xyz - self.t0_rep_xyz[t][None, :]) ** 2, axis=-1)))
                if d2 <= r2:
                    out.add(t)
        return sorted(out)

    def compile(
        self,
        spec: Union[str, Path, Dict[str, Any]],
        base_excl_mat: Optional[np.ndarray] = None,
        strict_overmask: bool = False,
    ) -> CompiledSpec:
        """Compile a SteerSpec (YAML/JSON/dict) into one or more isolated CompiledBranches."""
        cfg = load_spec(spec)
        round_tag = str(cfg.get("round_tag", "step"))
        provenance = str(cfg.get("provenance", ""))
        thermostat = dict(cfg.get("thermostat") or {})
        allow_overmask = bool(cfg.get("allow_overmask", False))
        global_msa = cfg.get("msa_max_seqs")

        base_excl = (
            np.array(base_excl_mat, dtype=np.float32, copy=True)
            if base_excl_mat is not None
            else np.zeros((self.n_tok, self.n_tok), dtype=np.float32)
        )
        base_pinned = np.zeros((self.n_tok, self.n_tok), dtype=np.float32)
        top_excl_items = list(cfg.get("exclude") or [])
        base_sustained, base_warnings = self._stamp_exclude_list(
            base_excl, top_excl_items, pinned_mat=base_pinned
        )

        hypotheses = cfg.get("hypotheses")
        if hypotheses:
            branch_specs = list(hypotheses)
        else:
            branch_specs = [{
                "id": round_tag,
                "exclude": [],
                "attract": list(cfg.get("attract") or []),
                "distance_band": list(cfg.get("distance_band") or []),
                "conformation": cfg.get("conformation"),
                "sustained": cfg.get("sustained", base_sustained),
                "release_mode": cfg.get("release_mode", "auto"),
                "hold_passes": cfg.get("hold_passes", thermostat.get("hold_passes", 6)),
                "seed_cif": cfg.get("seed_cif"),
                "seed_peak": cfg.get("seed_peak", 3.0),
                "msa_max_seqs": global_msa,
                "scout_mode": cfg.get("scout_mode", ""),
            }]

        refine_recycles_cfg = int(thermostat.get("refine_recycles", 32))
        compiled_branches: List[CompiledBranch] = []
        for b_idx, bspec in enumerate(branch_specs):
            bid = str(bspec.get("id", f"{round_tag}_H{b_idx + 1}"))
            excl_mat = base_excl.copy()
            pinned_mat = base_pinned.copy()
            b_sustained, b_warn = self._stamp_exclude_list(
                excl_mat, list(bspec.get("exclude") or []), pinned_mat=pinned_mat
            )
            sustained = bool(bspec.get("sustained", base_sustained or b_sustained))
            warnings = list(base_warnings) + list(b_warn)

            raw_rmode = str(bspec.get("release_mode", cfg.get("release_mode", "auto")) or "auto").strip().lower()
            raw_hold = bspec.get("hold_passes", cfg.get("hold_passes", thermostat.get("hold_passes", 6)))
            if raw_rmode.startswith("warmup_hold:"):
                try:
                    raw_hold = int(raw_rmode.split(":", 1)[1])
                except ValueError as exc:
                    raise SpecValidationError(f"Invalid release_mode {raw_rmode!r}") from exc
                raw_rmode = "warmup_hold"
            if raw_rmode not in ("auto", "adaptive", "warmup_hold", "sustained"):
                raise SpecValidationError(
                    f"Unknown release_mode {raw_rmode!r}; expected auto|adaptive|warmup_hold|sustained"
                )
            if raw_rmode == "sustained":
                sustained = True

            # Enforce <35% exposed-surface over-masking circuit breaker
            excl_mat, eff_frac, raw_frac, tripped = self._apply_overmask_guard(
                excl_mat, strict_overmask=strict_overmask, allow_overmask=allow_overmask
            )
            if tripped:
                warnings.append(
                    f"Over-masking guard triggered ({raw_frac:.1%} -> {eff_frac:.1%}, limit {self.max_masked_surf_frac:.0%})"
                )

            pos_mat = np.zeros((self.n_tok, self.n_tok), dtype=np.float32)
            attract_sasa_vals: List[float] = []
            n_attract_terms = 0
            has_explicit_attract = bool(bspec.get("attract") or bspec.get("distance_band"))
            distance_bands_meta: List[Dict[str, Any]] = []
            conf_env: Dict[str, str] = {}

            # 0. Optional branch-level seed_cif smooth Gaussian prior
            seed_cif_resolved: Optional[str] = None
            raw_seed_cif = bspec.get("seed_cif", cfg.get("seed_cif"))
            if raw_seed_cif:
                sc_str = str(raw_seed_cif)
                sc_path = self.basin_cifs.get(sc_str) or Path(sc_str)
                if sc_path.exists():
                    seed_peak = float(np.clip(bspec.get("seed_peak", cfg.get("seed_peak", 3.0)), 0.0, MAX_POSITIVE_PEAK))
                    g_mat, n_pos_g, _ = build_smooth_gaussian_bias(
                        sc_path, self.tok_chains, self.tok_res, self.chain_comp, peak=seed_peak
                    )
                    if n_pos_g > 0:
                        pos_mat = np.maximum(pos_mat, g_mat)
                        n_attract_terms += 1
                    seed_cif_resolved = str(sc_path)
                else:
                    warnings.append(f"seed_cif not found: {raw_seed_cif!r}")

            # 1. Soft Surface Prior (`attract`)
            for a_item in (bspec.get("attract") or []):
                n_attract_terms += 1
                between = a_item.get("between")
                if not between or len(between) != 2:
                    raise SpecValidationError(f"attract item must specify between: [sel_a, sel_b]: {a_item}")
                raw_peak = float(a_item.get("peak", 2.8))
                if raw_peak > MAX_POSITIVE_PEAK:
                    warnings.append(f"Clamped attract peak {raw_peak:.2f} -> {MAX_POSITIVE_PEAK:.2f} (anti-confirmation-bias)")
                peak = float(np.clip(raw_peak, 0.0, MAX_POSITIVE_PEAK))
                surface_only = bool(a_item.get("surface_only", True))
                use_cleft_floor = bool(
                    a_item.get("cleft_floor", False)
                    or (_is_cleft_floor_selector(between[0]) or _is_cleft_floor_selector(between[1]))
                )
                a_toks = self.resolve_selector(between[0])
                b_toks = self.resolve_selector(between[1])
                if not a_toks or not b_toks:
                    warnings.append(f"Empty attract selector in branch {bid}: {between}")
                    continue

                for t in a_toks + b_toks:
                    if self.tok_chains[t] in self.poly_chains and self.poly_len_map.get(self.tok_chains[t], 0) >= 40:
                        attract_sasa_vals.append(float(self.rel_sasa[t]))

                allow_intra_a = bool(a_item.get("intra_chain", False)) or set(a_toks).isdisjoint(set(b_toks))
                for i in a_toks:
                    wi = self._surface_weight(i, cleft_floor=use_cleft_floor) if surface_only else 1.0
                    if wi <= 1e-6:
                        continue
                    for j in b_toks:
                        if not self._allow_between_pair(i, j, allow_cross_chain=True, allow_disjoint_intra=allow_intra_a):
                            continue
                        wj = self._surface_weight(j, cleft_floor=use_cleft_floor) if surface_only else 1.0
                        w = peak * wi * wj
                        if w > pos_mat[i, j]:
                            pos_mat[i, j] = pos_mat[j, i] = w

            # 2. Distance Band / Crosslink (`distance_band`)
            for db_item in (bspec.get("distance_band") or []):
                n_attract_terms += 1
                between = db_item.get("between")
                if not between or len(between) != 2:
                    raise SpecValidationError(f"distance_band must specify between: [sel_a, sel_b]: {db_item}")
                d_max = float(db_item.get("d_max", 15.0))
                d_min = float(db_item.get("d_min", 0.0))
                raw_peak = float(db_item.get("peak", MAX_DISTANCE_BAND_PEAK))
                peak = float(np.clip(raw_peak, 0.0, MAX_DISTANCE_BAND_PEAK))
                a_anchors = self.resolve_selector(between[0])
                b_anchors = self.resolve_selector(between[1])
                if not a_anchors or not b_anchors:
                    warnings.append(f"Empty distance_band selector in branch {bid}: {between}")
                    continue
                # Expand anchors on exposed surface halo R = clip((d_max - 8)/2, 3.5, 7.0) A
                halo_r = float(np.clip((d_max - 8.0) / 2.0, 3.5, 7.0))
                a_halo = self._expand_halo_tokens(a_anchors, radius=halo_r)
                b_halo = self._expand_halo_tokens(b_anchors, radius=halo_r)
                # Exclude direct anchor-anchor pull when d_max > 10 A (never force 15 A crosslink to 4 A!)
                a_anc_set, b_anc_set = set(a_anchors), set(b_anchors)
                allow_intra_db = bool(db_item.get("intra_chain", False)) or a_anc_set.isdisjoint(b_anc_set)
                for i in a_halo:
                    wi = self._surface_weight(i)
                    if wi <= 1e-6:
                        continue
                    for j in b_halo:
                        if not self._allow_between_pair(i, j, allow_cross_chain=True, allow_disjoint_intra=allow_intra_db):
                            continue
                        if d_max > 10.0 and (i in a_anc_set and j in b_anc_set) and (len(a_halo) > len(a_anc_set) or len(b_halo) > len(b_anc_set)):
                            continue
                        wj = self._surface_weight(j)
                        w = peak * wi * wj
                        if w > pos_mat[i, j]:
                            pos_mat[i, j] = pos_mat[j, i] = w
                distance_bands_meta.append({
                    "anchors_a": a_anchors,
                    "anchors_b": b_anchors,
                    "d_min": d_min,
                    "d_max": d_max,
                    "halo_r": round(halo_r, 2),
                })

            # 3. Conformation / Hinge Switch (`conformation`)
            conf_cfg = bspec.get("conformation")
            if conf_cfg:
                dial = float(np.clip(conf_cfg.get("dial", 0.6), 0.0, 1.0))
                conf_env["AF3_STEER_WHERE"] = "3"
                conf_env["AF3_STEER_UNTIL_SIGMA"] = "2.8"
                conf_env["AF3_STEER_MID_SIGMA"] = "8.2"
                conf_env["AF3_STEER_PP_XOR"] = "1"
                conf_env["AF3_STEER_PP_MINSEP"] = str(int(conf_cfg.get("min_sep", 32)))
                conf_env["AF3_STEER_OPM_GAMMA"] = f"{1.0 - 0.85 * dial:.3f}"
                conf_env["AF3_STEER_TRIMUL_GAMMA"] = f"{1.0 - 0.75 * dial:.3f}"
                conf_env["AF3_STEER_PP_TEMP"] = f"{1.0 + 2.5 * dial:.3f}"
                if conf_cfg.get("hinge_loop"):
                    conf_env["AF3_STEER_PP_RES"] = str(conf_cfg["hinge_loop"])
                    conf_env["AF3_STEER_AUTO_HINGE"] = "0"
                else:
                    conf_env["AF3_STEER_AUTO_HINGE"] = "1"
                if conf_cfg.get("domains") and len(conf_cfg["domains"]) >= 2:
                    d1 = set(self.resolve_selector(conf_cfg["domains"][0]))
                    d2 = set(self.resolve_selector(conf_cfg["domains"][1]))
                    latch_w = float(np.clip(conf_cfg.get("latch_exclude", -8.0), -12.0, 0.0))
                    # Exclude closed-state inter-domain latch contacts from T0
                    d2_mat = np.sum(
                        (self.t0_rep_xyz[:, None, :] - self.t0_rep_xyz[None, :, :]) ** 2, axis=-1
                    )
                    for i in d1:
                        for j in d2:
                            if abs(i - j) > 4 and np.isfinite(d2_mat[i, j]) and d2_mat[i, j] <= 64.0:
                                excl_mat[i, j] = excl_mat[j, i] = min(excl_mat[i, j], latch_w)

            # Combine exclusion + positive prior (never negative fence around positive; excl wins only where explicitly set)
            bias_mat = excl_mat.copy()
            pos_mask = (pos_mat > 0.0) & (excl_mat >= -0.5)
            bias_mat[pos_mask] = np.minimum(pos_mat[pos_mask], MAX_POSITIVE_PEAK)
            idx_arr = np.arange(self.n_tok)
            bias_mat[np.abs(idx_arr[:, None] - idx_arr[None, :]) <= 4] = 0.0
            # Symmetrize strictly
            bias_mat = 0.5 * (bias_mat + bias_mat.T)

            pinned_mat[np.abs(idx_arr[:, None] - idx_arr[None, :]) <= 4] = 0.0
            pinned_mat = 0.5 * (pinned_mat + pinned_mat.T)
            ipn, jpn = np.where(np.triu(pinned_mat, k=1) < -0.5)
            pinned_pairs = list(zip(ipn.tolist(), jpn.tolist()))

            iu, ju = np.where(np.triu(bias_mat, k=1) > 0.0)
            pos_pairs = list(zip(iu.tolist(), ju.tolist()))
            inu, jnu = np.where(np.triu(bias_mat, k=1) < -0.5)
            neg_pairs = list(zip(inu.tolist(), jnu.tolist()))
            has_pos = len(pos_pairs) > 0

            # Anti-confirmation-bias invariant #2: sustained=True strictly banned when max(B) > 0!
            if sustained and has_pos:
                raise SpecValidationError(
                    f"Branch {bid!r} sets sustained=True alongside positive attract bias "
                    f"(n_pos={len(pos_pairs)}). Sustained mode (ADAPT_RELEASE=0) is strictly "
                    "restricted to pure negative exclusions (max(B) <= 0)."
                )

            # Resolve release_mode & hold_passes (guaranteeing >=12 clean zero-bias tail recycles)
            max_hold = max(1, refine_recycles_cfg - 12)
            hold_passes = int(np.clip(int(raw_hold), 1, max_hold))
            if sustained and not has_pos:
                eff_release_mode = "sustained"
            elif raw_rmode == "auto":
                if has_pos and len(pos_pairs) > 150:
                    eff_release_mode = "warmup_hold"
                else:
                    eff_release_mode = "adaptive"
            else:
                eff_release_mode = raw_rmode

            adapt_release = (eff_release_mode == "adaptive")
            cap_pairs = self._compute_cap_pairs(pos_pairs) if has_pos else 0
            mean_sasa = float(np.mean(attract_sasa_vals)) if attract_sasa_vals else 1.0

            scout_mode = str(bspec.get("scout_mode") or "")
            if not scout_mode:
                if conf_cfg:
                    scout_mode = "conformation"
                elif sustained and not has_pos:
                    scout_mode = "sustained_only"
                elif has_pos:
                    scout_mode = "standard"
                else:
                    scout_mode = "peel_scouts"

            compiled_branches.append(
                CompiledBranch(
                    branch_id=bid,
                    bias_matrix=bias_mat.astype(np.float32),
                    sustained=sustained,
                    has_positive=has_pos,
                    adapt_release=adapt_release,
                    release_mode=eff_release_mode,
                    hold_passes=hold_passes,
                    revert_snap=False,
                    cap_pairs=cap_pairs,
                    n_pos=len(pos_pairs),
                    n_neg=len(neg_pairs),
                    masked_surf_frac=round(eff_frac, 4),
                    masked_surf_frac_raw=round(raw_frac, 4),
                    overmask_tripped=tripped,
                    mean_attract_sasa=round(mean_sasa, 3),
                    n_attract_terms=n_attract_terms,
                    attract_pairs=pos_pairs,
                    exclude_pairs=neg_pairs,
                    pinned_exclude_mat=pinned_mat.astype(np.float32),
                    pinned_exclude_pairs=pinned_pairs,
                    seed_cif=seed_cif_resolved,
                    has_explicit_attract=has_explicit_attract,
                    distance_bands=distance_bands_meta,
                    conformation_env=conf_env,
                    msa_max_seqs=bspec.get("msa_max_seqs", global_msa),
                    scout_mode=scout_mode,
                    warnings=warnings,
                )
            )

        return CompiledSpec(
            round_tag=round_tag,
            provenance=provenance,
            branches=compiled_branches,
            thermostat=thermostat,
        )
