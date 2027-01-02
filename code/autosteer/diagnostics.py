"""Rich, compact (<350-token) DiagnosticPacket builder (`steer_diagnostics.json`).

Synthesizes WHAT (leaderboard, contacts, clashes, focal_ipTM/pAE), WHEN (thermostat
keyframe curves, p_star, r_stop, trunk_diff_jaccard, intra_rmsd), WHY (deterministic
causal attribution for SNAPBACK, ABORT_NOISE, and post-release physics validation),
SPACE (masked_surf_frac, top unvisited exposed conserved patches), and actionable
`next_actions` for closed-loop AI-agent steering.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .geometry import (
    compress_contact_pairs,
    compress_residue_list,
    compute_focal_rg,
    contact_jaccard,
    extract_exact2d_pairs,
    focal_rmsd_between,
    focal_rmsd_between_symmetric,
    map_atoms_to_tokens,
    parse_cif_atoms,
    compute_token_rep_xyz,
)
from .priors import BioPriorCompiler, CompiledBranch


# ---------------------------------------------------------------------------
# Thermostat Trace Loader (JSON primary + fold.log fallback)
# ---------------------------------------------------------------------------
def parse_fold_log_thermostat(log_path: Path) -> Dict[str, Any]:
    """Fallback parser when a legacy engine emitted fold.log without thermostat_trace.json."""
    if not log_path.exists():
        return {"stop_reason": "UNKNOWN", "passes": [], "keyframes": {}}
    txt = log_path.read_text(errors="ignore")
    passes: List[Dict[str, Any]] = []
    re_stage_a = re.compile(
        r"\[steer-adaptive\] pass=(\d+)/\d+ stage=A mw=([0-9.]+).*?mw_bar=([0-9.]+)"
    )
    re_stage_b = re.compile(
        r"\[steer-adaptive\] pass=(\d+)/\d+ stage=B clean=(\d+) mw=([0-9.]+) mw_bar=([0-9.]+)"
    )
    for ln in txt.splitlines():
        ma = re_stage_a.search(ln)
        if ma:
            passes.append({
                "pass": int(ma.group(1)),
                "stage": "A",
                "mw_cap": float(ma.group(2)),
                "mw_bar": float(ma.group(3)),
                "m_neg_mean": 0.0,
                "m_neg_max": 0.0,
                "m_alt_max": 0.0,
            })
            continue
        mb = re_stage_b.search(ln)
        if mb:
            passes.append({
                "pass": int(mb.group(1)),
                "stage": "B",
                "clean": int(mb.group(2)),
                "mw_cap": float(mb.group(3)),
                "mw_bar": float(mb.group(4)),
                "m_neg_mean": 0.0,
                "m_neg_max": 0.0,
                "m_alt_max": 0.0,
            })

    re_rel = re.compile(r"\[steer-adaptive\] RELEASED_PLATEAU pass=(\d+) mw=([0-9.]+)")
    re_conv = re.compile(r"\[steer-adaptive\] CONVERGED_PLATEAU pass=(\d+) clean=(\d+)")
    re_snap = re.compile(r"\[steer-adaptive\] SNAPBACK pass=(\d+)")
    re_abrt = re.compile(r"\[steer-adaptive\] ABORT_NOISE pass=(\d+)")
    re_rev = re.compile(r"\[steer-adaptive\] REVERTED_TO_PEAK")

    mr, mc, ms, ma_s = re_rel.search(txt), re_conv.search(txt), re_snap.search(txt), re_abrt.search(txt)
    stop_reason = "CAP"
    r_stop = passes[-1]["pass"] if passes else 0
    clean = 0
    if mc:
        stop_reason, r_stop, clean = "CONVERGED_PLATEAU", int(mc.group(1)), int(mc.group(2))
    elif ms:
        stop_reason, r_stop = "SNAPBACK", int(ms.group(1))
    elif ma_s:
        stop_reason, r_stop = "ABORT_NOISE", int(ma_s.group(1))
    p_star = int(mr.group(1)) if mr else None
    if p_star is not None and clean == 0 and r_stop > p_star:
        clean = r_stop - p_star

    return {
        "stop_reason": stop_reason,
        "p_star": p_star,
        "r_stop": r_stop,
        "clean_passes": clean,
        "release_mw": float(mr.group(2)) if mr else None,
        "reverted_to_peak": bool(re_rev.search(txt)),
        "passes": passes,
        "keyframes": {},
    }


def load_thermostat_trace(trace_path: Optional[Path], log_path: Optional[Path] = None) -> Dict[str, Any]:
    if trace_path is not None and Path(trace_path).exists():
        try:
            return json.loads(Path(trace_path).read_text())
        except Exception:
            pass
    if log_path is not None and Path(log_path).exists():
        return parse_fold_log_thermostat(Path(log_path))
    return {"stop_reason": "UNKNOWN", "p_star": None, "r_stop": 0, "clean_passes": 0, "passes": [], "keyframes": {}}


def _sample_keyframe_series(
    passes: Sequence[Dict[str, Any]],
    key: str,
    p_star: Optional[int],
    r_stop: int,
) -> List[float]:
    """Compress per-pass metric into 4 keyframes [0, mid, p_star, r_stop]."""
    if not passes:
        return []
    by_p = {int(p["pass"]): float(p.get(key, 0.0)) for p in passes if "pass" in p}
    p_keys = sorted(by_p)
    p0 = p_keys[0]
    p_end = r_stop if r_stop in by_p else p_keys[-1]
    p_rel = p_star if (p_star is not None and p_star in by_p) else p_keys[len(p_keys) // 2]
    p_mid = min(p_keys, key=lambda x: abs(x - max(1, p_rel // 2)))
    pts = [p0, p_mid, p_rel, p_end]
    return [round(by_p[p], 3) for p in pts]


def _format_top_pairs(
    raw_pairs: Sequence[Dict[str, Any]],
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
    limit: int = 3,
) -> List[str]:
    out: List[str] = []
    for item in list(raw_pairs)[:limit]:
        if "chain_i" in item and "res_i" in item:
            ci, ri = item["chain_i"], item["res_i"]
            cj, rj = item["chain_j"], item["res_j"]
        elif tok_chains and tok_res and "i" in item and "j" in item:
            i, j = int(item["i"]), int(item["j"])
            ci, ri = tok_chains[i], tok_res[i]
            cj, rj = tok_chains[j], tok_res[j]
        else:
            continue
        prob = float(item.get("p", item.get("prob", 0.0)))
        out.append(f"{ci}:{ri}↔{cj}:{rj}({prob:.2f})")
    return out


def _pair_indices_from_keyframe(
    raw_pairs: Sequence[Dict[str, Any]],
    ch_res_to_tok: Dict[Tuple[str, int], int],
    prob_thr: float = 0.0,
) -> List[Tuple[int, int, float]]:
    out: List[Tuple[int, int, float]] = []
    for item in raw_pairs:
        prob = float(item.get("p", item.get("prob", 0.0)))
        if prob < prob_thr:
            continue
        if "i" in item and "j" in item:
            ti, tj = int(item["i"]), int(item["j"])
        elif "chain_i" in item and "chain_j" in item:
            ti = ch_res_to_tok.get((str(item["chain_i"]), int(item["res_i"])), -1)
            tj = ch_res_to_tok.get((str(item["chain_j"]), int(item["res_j"])), -1)
        else:
            continue
        if ti >= 0 and tj >= 0 and ti != tj:
            out.append((min(ti, tj), max(ti, tj), prob))
    return out


def _distogram_3d_pairs(
    cif_path: Path,
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    chain_comp: Dict[str, int],
    drep_max: float = 8.5,
) -> Set[Tuple[int, int]]:
    atoms = parse_cif_atoms(cif_path)
    _, _, atom_tok = map_atoms_to_tokens(atoms, tok_chains, tok_res)
    n_tok = len(tok_chains)
    rep = compute_token_rep_xyz(atoms, atom_tok, n_tok)
    tok_comp = np.array([chain_comp.get(c, 0) for c in tok_chains], dtype=np.int32)
    valid_toks = [i for i in range(n_tok) if np.isfinite(rep[i, 0])]
    comp_ids = sorted({int(tok_comp[i]) for i in valid_toks})
    if len(comp_ids) < 2:
        return set()
    pairs: Set[Tuple[int, int]] = set()
    by_c = {cid: [i for i in valid_toks if int(tok_comp[i]) == cid] for cid in comp_ids}
    dr2 = float(drep_max * drep_max)
    for idx_a, ca in enumerate(comp_ids):
        a_toks = by_c[ca]
        if not a_toks:
            continue
        a_xyz = rep[a_toks]
        for cb in comp_ids[idx_a + 1 :]:
            b_toks = by_c[cb]
            if not b_toks:
                continue
            b_xyz = rep[b_toks]
            d2 = np.sum((a_xyz[:, None, :] - b_xyz[None, :, :]) ** 2, axis=-1)
            hf, hp = np.where(d2 <= dr2)
            for fi, pi in zip(hf.tolist(), hp.tolist()):
                ti, tj = a_toks[fi], b_toks[pi]
                if abs(ti - tj) > 4:
                    pairs.add((min(ti, tj), max(ti, tj)))
    return pairs


def _verify_distance_bands(
    cif_path: Path,
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    distance_bands: Sequence[Dict[str, Any]],
) -> bool:
    if not distance_bands:
        return True
    atoms = parse_cif_atoms(cif_path)
    _, _, atom_tok = map_atoms_to_tokens(atoms, tok_chains, tok_res)
    rep = compute_token_rep_xyz(atoms, atom_tok, len(tok_chains))
    for db in distance_bands:
        a_toks = [t for t in db.get("anchors_a", []) if np.isfinite(rep[t, 0])]
        b_toks = [t for t in db.get("anchors_b", []) if np.isfinite(rep[t, 0])]
        if not a_toks or not b_toks:
            continue
        d2 = np.sum((rep[a_toks][:, None, :] - rep[b_toks][None, :, :]) ** 2, axis=-1)
        d_min_obs = float(np.sqrt(np.min(d2)))
        if d_min_obs > float(db.get("d_max", 15.0)) + 0.5:
            return False
    return True


# ---------------------------------------------------------------------------
# Deterministic Causal Attribution for One Branch
# ---------------------------------------------------------------------------
def diagnose_branch(
    branch_id: str,
    trace: Dict[str, Any],
    compiled: Optional[CompiledBranch],
    branch_recs: Sequence[Dict[str, Any]],
    tok_chains: Sequence[str],
    tok_res: Sequence[int],
    chain_comp: Dict[str, int],
    t0_rec: Optional[Dict[str, Any]] = None,
    known_basin_pairs: Optional[Dict[str, Set[Tuple[int, int]]]] = None,
    t0_rep_xyz: Optional[np.ndarray] = None,
    focal_tokens: Optional[Sequence[int]] = None,
    seed_rec: Optional[Dict[str, Any]] = None,
    r_macro: Optional[float] = None,
    is_conf: bool = False,
    onto: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Produce compact `when` and `why` telemetry for one steering branch."""
    ch_res_to_tok = {(c, r): idx for idx, (c, r) in enumerate(zip(tok_chains, tok_res))}
    passes = trace.get("passes") or []
    keyframes = trace.get("keyframes") or {}
    stop = str(trace.get("stop_reason", "UNKNOWN")).upper()
    if compiled is not None and compiled.sustained and stop in ("UNKNOWN", "CAP"):
        stop = "SUSTAINED"
    p_star = trace.get("p_star")
    r_stop = int(trace.get("r_stop", passes[-1]["pass"] if passes else 0))
    clean = int(trace.get("clean_passes", 0))

    mw_series = _sample_keyframe_series(passes, "mw_cap", p_star, r_stop)
    m_neg_series = _sample_keyframe_series(passes, "m_neg_max", p_star, r_stop)
    m_alt_series = _sample_keyframe_series(passes, "m_alt_max", p_star, r_stop)

    when_obj: Dict[str, Any] = {
        "stop": stop,
        "p_star": p_star,
        "r_stop": r_stop,
    }
    if clean > 0:
        when_obj["clean"] = clean
    if mw_series:
        when_obj["mw"] = mw_series
    if m_neg_series:
        when_obj["m_neg_max"] = m_neg_series

    # Best CIF in this branch (if diffusion ran)
    best_rec = None
    if branch_recs:
        cf = [r for r in branch_recs if float(r.get("has_clash", 0.0)) <= 0.5 and not r.get("poly_clash")]
        best_rec = max(cf if cf else branch_recs, key=lambda r: float(r.get("s_focal", r.get("conf_score", 0.0))))

    # Intra-branch diffusion RMSD
    intra_rmsd = None
    if len(branch_recs) >= 2:
        ds = [
            focal_rmsd_between(branch_recs[i], branch_recs[j])
            for i in range(len(branch_recs))
            for j in range(i + 1, len(branch_recs))
        ]
        if ds:
            intra_rmsd = round(float(np.median(ds)), 2)
            when_obj["intra_rmsd"] = intra_rmsd

    # Trunk vs 3D diffusion agreement (trunk_diff_jaccard)
    kf_rstop = keyframes.get("r_stop") or keyframes.get(str(r_stop)) or []
    rstop_idx_pairs = _pair_indices_from_keyframe(kf_rstop, ch_res_to_tok, prob_thr=0.0)
    trunk_diff_jacc = None
    cif_pairs_5a: Set[Tuple[int, int]] = set()
    cif_pairs_85a: Set[Tuple[int, int]] = set()
    if best_rec is not None and Path(best_rec["cif"]).exists():
        cif_pairs_5a = extract_exact2d_pairs(Path(best_rec["cif"]), tok_chains, tok_res, chain_comp, cutoff=5.0)
        cif_pairs_85a = _distogram_3d_pairs(Path(best_rec["cif"]), tok_chains, tok_res, chain_comp, drep_max=8.5)
        trunk_hi = {(i, j) for i, j, p in rstop_idx_pairs if p >= 0.25}
        if trunk_hi and cif_pairs_85a:
            # Top-K keyframe (<=16 pairs): measure Top-K realization overlap in 3D; full sets use Jaccard
            if len(trunk_hi) <= 16:
                trunk_diff_jacc = round(len(trunk_hi & cif_pairs_85a) / float(len(trunk_hi)), 2)
            else:
                trunk_diff_jacc = round(contact_jaccard(trunk_hi, cif_pairs_85a), 2)
            when_obj["trunk_diff_jaccard"] = trunk_diff_jacc

    # Compute prior_recall, excl_violation, survival
    pos_set = {(min(i, j), max(i, j)) for i, j in (compiled.attract_pairs if compiled else [])}
    neg_set = {(min(i, j), max(i, j)) for i, j in (compiled.exclude_pairs if compiled else [])}

    # Active pairs (prefer 3D CIF pairs if available, else r_stop trunk contacts >= 0.25)
    active_pairs = cif_pairs_5a if cif_pairs_5a else {(i, j) for i, j, p in rstop_idx_pairs if p >= 0.25}
    if active_pairs and pos_set:
        # Recall: fraction of observed cross-interface contacts landing inside the biological prior
        prior_recall = round(len(active_pairs & pos_set) / float(len(active_pairs)), 2)
    elif pos_set:
        prior_recall = 0.0
    else:
        prior_recall = 1.0

    if active_pairs and neg_set:
        excl_violation = round(len(active_pairs & neg_set) / float(len(active_pairs)), 2)
    else:
        excl_violation = 0.0

    survival = None
    if len(mw_series) >= 4 and mw_series[2] > 1e-4:
        survival = round(mw_series[3] / mw_series[2], 2)
    elif trace.get("release_mw") and passes:
        rel_mw = float(trace["release_mw"])
        end_mw = float(passes[-1].get("mw_cap", 0.0))
        if rel_mw > 1e-4:
            survival = round(end_mw / rel_mw, 2)

    t0_iptm = float(t0_rec.get("iptm_focal", 0.0)) if t0_rec else 0.0
    delta_iptm = round(float(best_rec.get("iptm_focal", 0.0)) - t0_iptm, 3) if best_rec else None

    why_obj: Dict[str, Any] = {}

    # --- Case 1: SNAPBACK forensics (works even with 0 CIFs!) ---
    if stop == "SNAPBACK":
        tot_mass = sum(p for _, _, p in rstop_idx_pairs)
        neg_mass = sum(p for i, j, p in rstop_idx_pairs if (i, j) in neg_set)
        neg_frac = (neg_mass / tot_mass) if tot_mass > 1e-6 else 0.0
        rebound = (
            len(m_neg_series) >= 4
            and m_neg_series[3] >= 0.35
            and m_neg_series[3] >= 2.5 * max(0.02, m_neg_series[2])
        )
        # Match recapturing basin ID
        recaptured_by = None
        if known_basin_pairs and rstop_idx_pairs:
            rstop_set = {(i, j) for i, j, _ in rstop_idx_pairs}
            best_ov = 0.0
            for b_name, b_pairs in known_basin_pairs.items():
                if not b_pairs:
                    continue
                ov = len(rstop_set & b_pairs) / float(len(rstop_set))
                if ov > best_ov:
                    best_ov = ov
                    recaptured_by = b_name if ov >= 0.25 else recaptured_by

        if neg_frac >= 0.50 or rebound:
            why_obj["code"] = "RECAPTURED_BY_MASKED_TRAP"
            why_obj["recaptured_by"] = recaptured_by or "t0_m1"
        else:
            # Distinguish LATERAL_CLEFT_SLIDE (5-10 A from T0 trap) vs HIJACKED_BY_UNMASKED_BASIN (>10 A)
            is_lateral = False
            if t0_rep_xyz is not None and rstop_idx_pairs and known_basin_pairs and "t0_m1" in known_basin_pairs:
                fset = set(focal_tokens or [])
                t0_partner = {
                    (j if i in fset else i) for i, j in known_basin_pairs["t0_m1"]
                }
                t0_p_xyz = np.array(
                    [t0_rep_xyz[t] for t in t0_partner if np.isfinite(t0_rep_xyz[t, 0])],
                    dtype=np.float32,
                )
                rstop_partner = [
                    (j if i in fset else i) for i, j, _ in rstop_idx_pairs
                ]
                rstop_p_xyz = np.array(
                    [t0_rep_xyz[t] for t in rstop_partner if np.isfinite(t0_rep_xyz[t, 0])],
                    dtype=np.float32,
                )
                if len(t0_p_xyz) > 0 and len(rstop_p_xyz) > 0:
                    d2 = np.sum((rstop_p_xyz[:, None, :] - t0_p_xyz[None, :, :]) ** 2, axis=-1)
                    med_d = float(np.median(np.sqrt(np.min(d2, axis=1))))
                    is_lateral = med_d <= 10.0

            if is_lateral:
                why_obj["code"] = "LATERAL_CLEFT_SLIDE"
            else:
                why_obj["code"] = "HIJACKED_BY_UNMASKED_BASIN"
                fset = set(focal_tokens or [])
                new_p = [
                    (tok_chains[j if i in fset else i], tok_res[j if i in fset else i])
                    for i, j, _ in rstop_idx_pairs
                ]
                if new_p:
                    why_obj["new_patch"] = compress_residue_list(new_p, gap_merge=2)

        why_obj["top_pairs_rstop"] = _format_top_pairs(kf_rstop, tok_chains, tok_res, limit=3)
        if survival is not None:
            why_obj["survival"] = survival

    # --- Case 2: ABORT_NOISE 4-way causal classifier ---
    elif stop == "ABORT_NOISE":
        masked_frac = compiled.masked_surf_frac_raw if compiled else 0.0
        overmask_trip = compiled.overmask_tripped if compiled else False
        mean_sasa = compiled.mean_attract_sasa if compiled else 1.0
        n_terms = compiled.n_attract_terms if compiled else 0
        pinned_alt = bool(passes) and all(float(p.get("m_alt_max", 0.0)) > 0.75 for p in passes) and len(passes) >= 3

        if overmask_trip or masked_frac > 0.35:
            why_obj["code"] = "OVER_MASKED_TIEBREAK"
            why_obj["masked_surf_frac"] = round(masked_frac, 3)
        elif compiled is not None and compiled.has_positive and mean_sasa < 0.18:
            why_obj["code"] = "BURIED_MOTIF"
            why_obj["mean_rel_sasa"] = round(mean_sasa, 3)
        elif pinned_alt:
            why_obj["code"] = "RIGID_MSA_LOCK"
            why_obj["m_alt_max"] = round(float(np.mean([p.get("m_alt_max", 0.0) for p in passes])), 2)
        elif n_terms >= 2:
            why_obj["code"] = "INCOMPATIBLE_CONJUNCTIVE_PRIORS"
        else:
            why_obj["code"] = "RIGID_MSA_LOCK" if (m_alt_series and max(m_alt_series) > 0.75) else "NO_VIABLE_BASIN"
        if kf_rstop:
            why_obj["top_pairs_rstop"] = _format_top_pairs(kf_rstop, tok_chains, tok_res, limit=3)

    # --- Case 3: Completed / Converged physics verdict ---
    else:
        has_clash = best_rec is not None and (
            float(best_rec.get("has_clash", 0.0)) > 0.5
            or bool(best_rec.get("poly_clash", False))
            or int(best_rec.get("n_clash_eff", 0)) > 0
        )
        iptm_f = float(best_rec.get("iptm_focal", 0.0)) if best_rec else 0.0
        pae_f = float(best_rec.get("pae_min_focal", 15.0)) if best_rec else 15.0
        db_ok = (
            _verify_distance_bands(Path(best_rec["cif"]), tok_chains, tok_res, compiled.distance_bands)
            if (best_rec is not None and compiled is not None and compiled.distance_bands and Path(best_rec["cif"]).exists())
            else True
        )

        # Geometric retention check against seeded CIF (guards against false VALIDATED_BY_UNBIASED_TRUNK on snapback)
        rmsd_vs_seed: Optional[float] = None
        seed_jacc: Optional[float] = None
        rmsd_vs_t0: Optional[float] = None
        seed_vs_t0: Optional[float] = None
        seed_retained = True
        if best_rec is not None and seed_rec is not None:
            r_macro_eff = (
                float(r_macro)
                if r_macro is not None
                else float(np.clip(0.25 * compute_focal_rg(best_rec), 1.5, 4.0))
            )
            has_seed_coords = bool(
                seed_rec.get("_anchor_ca_map")
                or (seed_rec.get("_anchor_ca") is not None and len(seed_rec["_anchor_ca"]) >= 3)
            )
            has_best_coords = bool(
                best_rec.get("_anchor_ca_map")
                or (best_rec.get("_anchor_ca") is not None and len(best_rec["_anchor_ca"]) >= 3)
            )
            has_t0_coords = bool(
                t0_rec is not None
                and (
                    t0_rec.get("_anchor_ca_map")
                    or (t0_rec.get("_anchor_ca") is not None and len(t0_rec["_anchor_ca"]) >= 3)
                )
            )
            if has_seed_coords and has_best_coords:
                rmsd_vs_seed = round(
                    focal_rmsd_between_symmetric(best_rec, seed_rec, onto=onto, is_conf=is_conf), 2
                )
                why_obj["rmsd_vs_seed"] = rmsd_vs_seed
            if has_t0_coords and has_best_coords and t0_rec is not None:
                rmsd_vs_t0 = round(
                    focal_rmsd_between_symmetric(best_rec, t0_rec, onto=onto, is_conf=is_conf), 2
                )
            if has_t0_coords and has_seed_coords and t0_rec is not None:
                seed_vs_t0 = focal_rmsd_between_symmetric(seed_rec, t0_rec, onto=onto, is_conf=is_conf)

            seed_cif_str = str(seed_rec.get("cif", "") or "")
            if seed_cif_str and Path(seed_cif_str).exists() and Path(str(best_rec.get("cif", ""))).exists():
                seed_pairs_5a = extract_exact2d_pairs(
                    Path(seed_cif_str), tok_chains, tok_res, chain_comp, cutoff=5.0
                )
                if seed_pairs_5a or cif_pairs_5a:
                    seed_jacc = round(contact_jaccard(cif_pairs_5a, seed_pairs_5a), 3)
                    why_obj["seed_contact_jaccard"] = seed_jacc

            if rmsd_vs_seed is not None or seed_jacc is not None:
                snapped_onto_t0 = bool(
                    seed_vs_t0 is not None
                    and seed_vs_t0 > 1.5 * r_macro_eff
                    and rmsd_vs_t0 is not None
                    and rmsd_vs_seed is not None
                    and rmsd_vs_seed > 2.0 * r_macro_eff
                    and (
                        rmsd_vs_t0 <= r_macro_eff
                        or (rmsd_vs_t0 <= 1.5 * r_macro_eff and rmsd_vs_t0 < 0.5 * rmsd_vs_seed)
                    )
                )
                rmsd_ok = (rmsd_vs_seed is not None and rmsd_vs_seed <= 2.0 * r_macro_eff)
                # Contact Jaccard rescues moderate hinge/domain flex (<= 3.5*r_macro), never large rotations onto T0
                jacc_ok = (
                    seed_jacc is not None
                    and seed_jacc >= 0.35
                    and (rmsd_vs_seed is None or rmsd_vs_seed <= 3.5 * r_macro_eff)
                )
                seed_retained = bool((rmsd_ok or jacc_ok) and not snapped_onto_t0)

            if not seed_retained and rmsd_vs_t0 is not None:
                why_obj["rmsd_vs_t0"] = rmsd_vs_t0

        if (trunk_diff_jacc is not None and trunk_diff_jacc < 0.30) or (intra_rmsd is not None and intra_rmsd > 4.0) or has_clash:
            why_obj["code"] = "DIFFUSION_DRIFT"
        elif excl_violation > 0.25 or (compiled is not None and compiled.has_positive and prior_recall < 0.20) or not db_ok:
            why_obj["code"] = "PRIOR_VIOLATED"
        elif not seed_retained:
            r_macro_eff = (
                float(r_macro)
                if r_macro is not None
                else float(np.clip(0.25 * compute_focal_rg(best_rec), 1.5, 4.0))
            )
            eff_seed_vs_t0 = seed_vs_t0 if seed_vs_t0 is not None else 99.0
            if (
                rmsd_vs_t0 is not None
                and eff_seed_vs_t0 > r_macro_eff
                and (rmsd_vs_t0 <= 1.5 * r_macro_eff or (rmsd_vs_seed is not None and rmsd_vs_t0 <= 3.5 and rmsd_vs_t0 < 0.5 * rmsd_vs_seed))
            ):
                why_obj["code"] = "RECAPTURED_BY_T0"
            else:
                why_obj["code"] = "DRIFTED_OFF_SEED"
        elif best_rec is not None and (iptm_f < 0.45 or pae_f > 10.0):
            why_obj["code"] = "WEAK_FORCED_CONTACT"
        else:
            why_obj["code"] = "VALIDATED_BY_UNBIASED_TRUNK"

        why_obj["prior_recall"] = prior_recall
        why_obj["excl_violation"] = excl_violation
        if survival is not None:
            why_obj["survival"] = survival
        if delta_iptm is not None:
            why_obj["delta_iptm_vs_t0"] = delta_iptm

    return {
        "id": branch_id,
        "when": when_obj,
        "why": why_obj,
    }


def _recommend_next_actions(
    m1_entry: Optional[Dict[str, Any]],
    t0_entry: Optional[Dict[str, Any]],
    branches: Sequence[Dict[str, Any]],
    masked_surf_frac: float,
    unvisited_patches: Sequence[Dict[str, Any]],
    regime_code: Optional[str] = None,
) -> List[str]:
    """Generate 1-3 concrete, deterministic next_actions from causal telemetry & regime."""
    actions: List[str] = []
    validated_ids = [
        b["id"] for b in branches if b.get("why", {}).get("code") == "VALIDATED_BY_UNBIASED_TRUNK"
    ]
    if validated_ids:
        top_b = validated_ids[:2]
        actions.append(f"self_refine(basins={top_b}, seeds=[61,62,63]) to lock Top-1 over 3-seed T0")

    for b in branches:
        bid = b["id"]
        code = b.get("why", {}).get("code", "")
        if code == "RECAPTURED_BY_MASKED_TRAP":
            actions.append(f"For {bid} retry, set exclude[0].sustained=true (orthostery trap)")
        elif code == "LATERAL_CLEFT_SLIDE":
            actions.append(f"For {bid} retry, widen pocket_of radius 5.0 -> 10.0 A")
        elif code == "HIJACKED_BY_UNMASKED_BASIN":
            np_sel = b.get("why", {}).get("new_patch", "")
            actions.append(f"Promote discovered basin {np_sel or bid} as a fresh scout hypothesis")
        elif code == "OVER_MASKED_TIEBREAK":
            actions.append("Reset cumulative exclusion mask (<35% exposed surface limit exceeded)")
        elif code == "BURIED_MOTIF":
            actions.append(f"Expand {bid} prior to exposed surface halo (target residues buried in T0)")
        elif code == "RIGID_MSA_LOCK":
            actions.append(f"Retry {bid} with msa_max_seqs=64 to relax rigid co-evolutionary lock")
        elif code == "INCOMPATIBLE_CONJUNCTIVE_PRIORS":
            actions.append(f"Split {bid} attract clauses into isolated hypotheses: [H1, H2]")
        elif code == "RECAPTURED_BY_T0":
            actions.append(f"For {bid}, retry refine with --release-mode warmup_hold --hold-passes 6 and warmup --exclude of T0 trap")
        elif code == "DRIFTED_OFF_SEED":
            actions.append(f"For {bid}, re-seed with --release-mode warmup_hold --hold-passes 6 or inspect drifted basin")
        elif code == "DIFFUSION_DRIFT":
            actions.append(f"Re-seed {bid} with gentle +2.5 Gaussian and 3 fresh diffusion seeds")
        elif code == "WEAK_FORCED_CONTACT":
            actions.append(f"Reject {bid} (weak unbiased physics); try alternative biological patch")

    if not actions:
        rc = (regime_code or "").upper()
        if "SOLVED" in rc:
            actions.append("Regime SOLVED: verify biological interface or stop (do not over-steer)")
        elif "REGIME_II" in rc or "LOCKED" in rc or "ATTRACTION_TRAP" in rc:
            actions.append("Regime II (Locked): exclude T0 trap + branch biological hypotheses or scan_basins")
        elif "ORPHAN" in rc or "LOW_MSA" in rc:
            actions.append("Low-MSA orphan: run scan_basins(surface_scan='pca_octants') + cross_model")
        elif "REGIME_I" in rc or "STOCHASTIC" in rc:
            actions.append("Regime I (Stochastic): run expand_t0(seeds=[45..52]) + adjudicate()")
        elif t0_entry and t0_entry.get("iptm_f", 0.0) >= 0.80 and t0_entry.get("pae_f", 99.0) <= 3.0 and t0_entry.get("clash", 0) == 0:
            actions.append("T0 is already high-confidence & clash-free; verify biological site or stop")
        elif unvisited_patches:
            top_p = unvisited_patches[0]["select"]
            actions.append(f"Explore top conserved exposed patch {top_p} or run auto_peel")
        else:
            actions.append("Run auto_peel to discover alternate physical basins")

    if masked_surf_frac > 0.30 and not any("Reset cumulative" in a for a in actions):
        actions.append(f"Caution: masked_surf_frac={masked_surf_frac:.2f} near 0.35 limit")

    # Deduplicate preserving order, keep <= 3 concise entries
    return list(dict.fromkeys(actions))[:3]


def build_diagnostic_packet(
    target: str,
    round_idx: int,
    model: str,
    mode: str,
    onto: Dict[str, Any],
    ranked: Dict[str, Any],
    t0_rec: Optional[Dict[str, Any]],
    branch_diags: Sequence[Dict[str, Any]],
    compiler: BioPriorCompiler,
    excl_mat: Optional[np.ndarray] = None,
    visited_partner_tokens: Optional[Set[int]] = None,
    regime: Optional[Any] = None,
    basin_atlas: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Assemble the compact (<380-token) `steer_diagnostics.json` packet."""
    focal = list(onto.get("focal_chains", []))
    partner = list(onto.get("partner_chains", []))
    cofs = [
        f"{c['id']}:{c['ccd'][0]}" if c.get("ccd") else c["id"]
        for c in onto.get("cofactors", [])
    ]

    def _summarize_pose(rec: Optional[Dict[str, Any]], label_fallback: str) -> Optional[Dict[str, Any]]:
        if rec is None:
            return None
        cif_p = Path(rec["cif"])
        pairs = (
            extract_exact2d_pairs(cif_p, compiler.tok_chains, compiler.tok_res, compiler.chain_comp, cutoff=5.0)
            if cif_p.exists()
            else set()
        )
        contacts = compress_contact_pairs(pairs, compiler.tok_chains, compiler.tok_res, focal, max_groups=2)
        rmsd_t0 = 0.0
        if t0_rec is not None and rec["cif"] != t0_rec["cif"]:
            rmsd_t0 = round(focal_rmsd_between(rec, t0_rec, is_conf=(mode == "conformation")), 1)
        out: Dict[str, Any] = {
            "id": str(rec.get("basin_id") or rec.get("arm_tag") or label_fallback),
            "score": round(float(rec.get("s_m1", rec.get("s_focal", 0.0))), 3),
            "iptm_f": round(float(rec.get("iptm_focal", 0.0)), 2),
            "iptm_g": round(float(rec.get("global_iptm", rec.get("iptm_focal", 0.0))), 2),
            "pae_f": round(float(rec.get("pae_min_focal", 15.0)), 1),
            "plddt_f": round(float(rec.get("plddt_focal", rec.get("mean_plddt", 0.0))), 1),
            "clash": int(rec.get("n_clash_eff", 0)) + (1 if float(rec.get("has_clash", 0.0)) > 0.5 else 0),
            "n_clust": int(rec.get("cluster_size", 1)),
            "rmsd_t0": rmsd_t0,
            "contacts": contacts,
        }
        if rec.get("ipsae") is not None:
            out["ipsae"] = round(float(rec["ipsae"]), 2)
        if rec.get("pair_iptm_map") and len(onto.get("polymers") or []) >= 3:
            out["pair_iptm"] = dict(rec["pair_iptm_map"])
            if rec.get("mst_min_iptm") is not None:
                out["mst_min_iptm"] = round(float(rec["mst_min_iptm"]), 2)
        return out

    m1_entry = _summarize_pose(ranked.get("M1"), "m1")
    t0_entry = _summarize_pose(t0_rec, "t0_m1")

    regime_code: Optional[str] = None
    if isinstance(regime, dict):
        regime_code = str(regime.get("regime") or regime.get("code") or "") or None
    elif isinstance(regime, str) and regime.strip():
        regime_code = regime.strip()

    # Compute masked_surf_frac (quotient over active focal paratope, covering both select: and pairwise between:)
    exp_partner = sorted(compiler._exposed_partner_tokens(sasa_thr=0.20))
    masked_toks: Set[int] = set()
    masked_w_sum = 0.0
    if excl_mat is not None and exp_partner:
        focal_idx = compiler._active_focal_indices(excl_mat, exp_partner)
        for t in exp_partner:
            wt = compiler._partner_token_mask_weight(excl_mat, t, focal_idx)
            masked_w_sum += wt
            if wt >= 0.25:
                masked_toks.add(t)
    masked_surf_frac = round(masked_w_sum / float(len(exp_partner)), 2) if exp_partner else 0.0

    exclude_for_space = set(masked_toks) | set(visited_partner_tokens or set())
    raw_patches = compiler.find_surface_patches(exclude_tokens=exclude_for_space, top_k=2)
    unvisited_patches = [
        {"select": p["select"], "cons": p["cons"], "sasa": p["sasa"]}
        for p in raw_patches
    ]

    next_actions = _recommend_next_actions(
        m1_entry, t0_entry, branch_diags, masked_surf_frac, unvisited_patches, regime_code=regime_code
    )

    packet: Dict[str, Any] = {
        "target": target,
        "round": int(round_idx),
        "model": model,
        "mode": mode,
        "focal": focal,
        "partner": partner,
        "cofactors_protected": cofs,
        "leaderboard": {
            "M1": m1_entry,
            "T0": t0_entry,
        },
        "branches": list(branch_diags),
        "space": {
            "masked_surf_frac": masked_surf_frac,
            "unvisited_patches": unvisited_patches,
        },
        "next_actions": next_actions,
    }
    if regime_code:
        packet["regime"] = regime_code
    if basin_atlas:
        packet["basin_atlas"] = list(basin_atlas)[:5]
    return packet
