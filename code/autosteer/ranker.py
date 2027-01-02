"""Universal clash-free trunk-consensus + EVT parsimony + Rg-scaled macro-diversity B5 ranker.

100% training-free, 100% universal, ZERO modality `if`-statements:
  - Within-trunk consensus: S_trunk(i) = 0.50*q_i + 0.50*median_{j in T(i)}(q_j)
    (q_i = conf_i - 0.05*min(n_clash_eff_i, 4.0); hard clashes excluded from trunk median)
  - EVT baseline parsimony: delta_EVT = (0.012 + 0.005*ln(1 + M_steered)) if M_steered > 0 else 0.0
  - Continuous Rg-scaled radii:
      r_clust = clip(0.20*Rg, 1.5, 4.0)
      r_macro = clip(0.25*Rg, 1.5, 4.0)
      r_fine  = clip(0.15*Rg, 0.8, 1.2)
  - Three surgical B5 safeguards:
      1. Protect native T0 M1 against quantization/tie reordering when baseline wins M1.
      2. Protect T0's #2 native pose in B5.
      3. Macro-distinctness overrides the same-trunk veto (for T0 in Rule 3 and globally in Backfill Pass A).
  - Hard anti-hallucination filter: ignores reverted-to-peak or aborted/snapped-back trunks.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .geometry import (
    average_linkage_clusters,
    compute_focal_rg,
    contact_jaccard,
    extract_exact2d_pairs,
    focal_rmsd_between,
    pairwise_focal_rmsd_matrix,
    parse_cif_atoms,
)


def trunk_id_from_cif(cif_path: Path) -> str:
    s = str(cif_path)
    p = Path(cif_path)
    if "phase0_t0" in s or "arm0" in s:
        m = re.search(r"_seed(\d+)_", p.name)
        return f"t0_s{m.group(1)}" if m else "t0_s0"
    m = re.search(r"round_(\d+)", s)
    if m:
        return f"round_{m.group(1)}_{p.parent.name}"
    return p.parent.name


def is_clash_free(rec: Dict[str, Any]) -> bool:
    return (
        float(rec.get("has_clash", 0.0)) <= 0.5
        and float(rec.get("n_clash_eff", 0.0)) == 0.0
        and not bool(rec.get("poly_clash", False))
    )


def _fast_clash_and_c45(
    f_xyz: np.ndarray,
    p_xyz: np.ndarray,
    f_bb: np.ndarray,
    p_bb: np.ndarray,
) -> Tuple[int, int, int, int]:
    """AABB-prefiltered BLAS clash & <=4.5 A contact counts (zero 3D intermediate arrays)."""
    if len(f_xyz) == 0 or len(p_xyz) == 0:
        return 0, 0, 0, 0
    cut = 4.5
    c2 = cut * cut
    p_lo = p_xyz.min(axis=0) - cut
    p_hi = p_xyz.max(axis=0) + cut
    fk = np.where(np.all((f_xyz >= p_lo) & (f_xyz <= p_hi), axis=1))[0]
    if fk.size == 0:
        return 0, 0, 0, 0
    fx = f_xyz[fk]
    f_lo = fx.min(axis=0) - cut
    f_hi = fx.max(axis=0) + cut
    pk = np.where(np.all((p_xyz >= f_lo) & (p_xyz <= f_hi), axis=1))[0]
    if pk.size == 0:
        return 0, 0, 0, 0
    px = p_xyz[pk]
    px_sq = np.sum(px * px, axis=1)
    n_2a = 0
    n_15a = 0
    c45 = 0
    for s0 in range(0, fx.shape[0], 1024):
        fc = fx[s0 : s0 + 1024]
        d2 = np.maximum(0.0, np.sum(fc * fc, axis=1)[:, None] + px_sq[None, :] - 2.0 * (fc @ px.T))
        ha, hb = np.where(d2 <= c2)
        if ha.size > 0:
            diff = fc[ha] - px[hb]
            d2_ex = np.sum(diff * diff, axis=-1)
            c45 += int(np.sum(d2_ex <= c2))
            n_2a += int(np.sum(d2_ex < 4.0))
            n_15a += int(np.sum(d2_ex < 2.25))

    if len(f_bb) > 0 and len(p_bb) > 0:
        n_bb_eff = 0
        bb_cut = 2.1
        bb_c2 = bb_cut * bb_cut
        pb_lo = p_bb.min(axis=0) - bb_cut
        pb_hi = p_bb.max(axis=0) + bb_cut
        fb_k = np.where(np.all((f_bb >= pb_lo) & (f_bb <= pb_hi), axis=1))[0]
        if fb_k.size > 0:
            fbx = f_bb[fb_k]
            fb_lo = fbx.min(axis=0) - bb_cut
            fb_hi = fbx.max(axis=0) + bb_cut
            pb_k = np.where(np.all((p_bb >= fb_lo) & (p_bb <= fb_hi), axis=1))[0]
            if pb_k.size > 0:
                pbx = p_bb[pb_k]
                for s0 in range(0, fbx.shape[0], 512):
                    fbc = fbx[s0 : s0 + 512]
                    d2_bb = np.sum((fbc[:, None, :] - pbx[None, :, :]) ** 2, axis=-1)
                    n_bb_eff += int(np.sum(d2_bb < bb_c2))
        n_clash_eff = n_bb_eff
    else:
        n_clash_eff = n_15a
    return n_2a, n_15a, n_clash_eff, c45


def _compute_polymer_pair_iptm_and_mst(
    polymers: Sequence[Dict[str, Any]],
    c2i: Dict[str, int],
    cp_ip: Sequence[Sequence[Any]],
) -> Tuple[Dict[str, float], Optional[float], Optional[str]]:
    """Compute per-polymer-pair symmetric ipTM map and Maximum Spanning Tree bottleneck edge."""
    poly_ids = [str(p["id"]) for p in (polymers or []) if str(p.get("id", "")) in c2i]
    if len(poly_ids) < 2 or not cp_ip:
        return {}, None, None
    pair_map: Dict[str, float] = {}
    edges: List[Tuple[float, str, str]] = []
    for idx_a, ca in enumerate(poly_ids):
        ia = c2i[ca]
        for cb in poly_ids[idx_a + 1 :]:
            ib = c2i[cb]
            vals: List[float] = []
            try:
                if cp_ip[ia][ib] is not None:
                    vals.append(float(cp_ip[ia][ib]))
            except (IndexError, TypeError):
                pass
            try:
                if cp_ip[ib][ia] is not None:
                    vals.append(float(cp_ip[ib][ia]))
            except (IndexError, TypeError):
                pass
            w = max(vals) if vals else 0.0
            key = f"{ca}-{cb}"
            pair_map[key] = round(w, 4)
            edges.append((w, ca, cb))

    if len(poly_ids) < 3:
        only_k = next(iter(pair_map), None)
        return pair_map, (pair_map[only_k] if only_k else None), only_k

    # Kruskal Maximum Spanning Tree across polymer subunits to detect detached subunit bottlenecks
    edges.sort(key=lambda t: t[0], reverse=True)
    parent = {c: c for c in poly_ids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mst_edges: List[Tuple[float, str]] = []
    for w, ca, cb in edges:
        ra, rb = _find(ca), _find(cb)
        if ra != rb:
            parent[rb] = ra
            mst_edges.append((w, f"{ca}-{cb}"))
            if len(mst_edges) == len(poly_ids) - 1:
                break

    if not mst_edges:
        return pair_map, 0.0, None
    min_w, min_pair = min(mst_edges, key=lambda t: t[0])
    return pair_map, round(float(min_w), 4), min_pair
def _fallback_pdockq(c45: int, plddt_focal: float) -> float:
    """Lightweight Brysbaert/Bryant pDockQ approximation when physics_metrics is unavailable."""
    if c45 <= 0:
        return 0.0
    x = float(plddt_focal) * math.log10(max(1.0, float(c45)))
    val = 0.724 / (1.0 + math.exp(-0.052 * (x - 152.611))) + 0.018
    return round(float(np.clip(val, 0.0, 1.0)), 4)


def _compute_excl_violation_pairs(
    cif_path: Path,
    tok_chains: Optional[Sequence[str]],
    tok_res: Optional[Sequence[int]],
    chain_comp: Optional[Dict[str, int]],
    pinned_exclude_pairs: Optional[Sequence[Tuple[int, int]]],
) -> float:
    if not pinned_exclude_pairs or not tok_chains or not tok_res or not chain_comp:
        return 0.0
    if not Path(cif_path).exists():
        return 0.0
    obs = extract_exact2d_pairs(Path(cif_path), tok_chains, tok_res, chain_comp, cutoff=5.0)
    if not obs:
        return 0.0
    excl_set = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in pinned_exclude_pairs}
    return round(len(obs & excl_set) / float(len(obs)), 4)


def score_model_record(
    cif_path: Path,
    onto: Dict[str, Any],
    chain_comp: Optional[Dict[str, int]] = None,
    mode: str = "coupled",
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
    pinned_exclude_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    physics_cache: Optional[Dict[str, Any]] = None,
    physics_cache_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Parse mmCIF + summary confidences and compute universal focal + clash + physics metrics."""
    cif_p = Path(cif_path)
    sum_path = cif_p.with_name(cif_p.stem + "_summary_confidences.json")
    conf = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    atoms = parse_cif_atoms(cif_p)

    chain_ids = [str(c) for c in conf.get("chain_ids", onto["chain_order"])]
    c2i = {c: i for i, c in enumerate(chain_ids)}
    ptm = float(conf.get("ptm", 0.0) or 0.0)
    iptm_global = float(conf.get("iptm", 0.0) or 0.0)
    mean_plddt = float(conf.get("mean_plddt", 0.0) or 0.0)
    has_clash = 1.0 if float(conf.get("has_clash", 0.0) or 0.0) > 0.5 else 0.0
    poly_clash = bool(has_clash > 0.5)

    focal_chains = list(onto.get("focal_chains", []))
    partner_chains = list(onto.get("partner_chains", []))
    if not focal_chains:
        focal_chains = [p["id"] for p in onto["polymers"]]
    is_conf = len(partner_chains) == 0

    # Fast AABB + BLAS steric clash counts
    n_clash_2a = 0
    n_clash_15a = 0
    n_clash_eff = 0
    c45 = 0
    if focal_chains and partner_chains:
        fset, pset = set(focal_chains), set(partner_chains)
        f_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in fset], dtype=np.float64) if atoms else np.empty((0, 3), dtype=np.float64)
        p_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in pset], dtype=np.float64) if atoms else np.empty((0, 3), dtype=np.float64)
        f_bb = np.array([a["xyz"] for a in atoms if a["chain"] in fset and a["name"] in ("N", "CA", "C", "O")], dtype=np.float64) if atoms else np.empty((0, 3), dtype=np.float64)
        p_bb = np.array([a["xyz"] for a in atoms if a["chain"] in pset and a["name"] in ("N", "CA", "C", "O")], dtype=np.float64) if atoms else np.empty((0, 3), dtype=np.float64)
        n_clash_2a, n_clash_15a, n_clash_eff, c45 = _fast_clash_and_c45(f_xyz, p_xyz, f_bb, p_bb)

    raw_rank = conf.get("ranking_score")
    if raw_rank is not None:
        ranking_score = float(raw_rank)
    else:
        frac_dis = float(conf.get("fraction_disordered", 0.0) or 0.0)
        ranking_score = 0.8 * iptm_global + 0.2 * ptm + 0.5 * frac_dis - 100.0 * has_clash
    native_conf = ranking_score + 100.0 * has_clash

    # Universal log1p(n_heavy) * pLDDT-gated cross-cut focal ipTM / pAE
    cp_ip = conf.get("chain_pair_iptm") or []
    cp_pae = conf.get("chain_pair_pae_min") or []
    cmap = chain_comp or {
        **{c: 0 for c in partner_chains},
        **{c: 1 for c in focal_chains},
    }
    ch_nheavy: Dict[str, int] = {}
    ch_plddt_sum: Dict[str, float] = {}
    for a in atoms:
        c = a["chain"]
        ch_nheavy[c] = ch_nheavy.get(c, 0) + 1
        ch_plddt_sum[c] = ch_plddt_sum.get(c, 0.0) + float(a.get("b", 0.0))

    focal_plddt_vals = [ch_plddt_sum[fc] / ch_nheavy[fc] for fc in focal_chains if ch_nheavy.get(fc, 0) > 0]
    plddt_focal = float(np.mean(focal_plddt_vals)) if focal_plddt_vals else mean_plddt

    w_sum = ip_wsum = pae_wsum = 0.0
    uw_sum = uw_ip_wsum = uw_pae_wsum = 0.0
    pset_ids = set(partner_chains)
    if cp_ip and cp_pae and not is_conf:
        for fc in focal_chains:
            if fc not in c2i:
                continue
            fi = c2i[fc]
            f_comp = cmap.get(fc, -1)
            cognate = [
                c for c in chain_ids
                if c in c2i and c != fc and (c in pset_ids or cmap.get(c, 0) != f_comp) and cmap.get(c, 0) != f_comp
            ]
            if not cognate:
                cognate = [c for c in chain_ids if c in c2i and c != fc and c not in set(focal_chains)]
            if not cognate:
                continue
            ips = [float(cp_ip[fi][c2i[pc]]) for pc in cognate if cp_ip[fi][c2i[pc]] is not None]
            paes = [
                float(vp)
                for pc in cognate
                for vp in (cp_pae[fi][c2i[pc]], cp_pae[c2i[pc]][fi])
                if vp is not None
            ]
            if not ips or not paes:
                continue
            nh = ch_nheavy.get(fc, 0)
            pld_f = (ch_plddt_sum.get(fc, 0.0) / nh) if nh > 0 else 0.0
            cf = max(0.0, min(1.0, (pld_f - 30.0) / 30.0))
            base_w = math.log1p(nh)
            wf = base_w * (cf * cf)
            w_sum += wf
            ip_wsum += wf * max(ips)
            pae_wsum += wf * min(paes)
            uw_sum += base_w
            uw_ip_wsum += base_w * max(ips)
            uw_pae_wsum += base_w * min(paes)

    if w_sum > 0.0:
        iptm_focal = ip_wsum / w_sum
        pae_min_focal = pae_wsum / w_sum
        focal_conf = iptm_focal
        pae_term = min(pae_min_focal, 10.0)
    elif uw_sum > 0.0:
        iptm_focal = uw_ip_wsum / uw_sum
        pae_min_focal = uw_pae_wsum / uw_sum
        focal_conf = iptm_focal
        pae_term = min(pae_min_focal, 10.0)
    else:
        iptm_focal = iptm_global
        pae_min_focal = 15.0
        focal_conf = native_conf
        pae_term = 0.0

    conf_score = 0.30 * focal_conf + 0.70 * native_conf - 0.002 * pae_term
    s_focal = (
        conf_score
        - 100.0 * has_clash
        - 0.05 * float(n_clash_eff)
        - (100.0 if poly_clash else 0.0)
    )

    def _chain_bb(ch: str) -> List[Dict[str, Any]]:
        for aname in ("CA", "C3'", "C4'", "P"):
            pts = [a for a in atoms if a["name"] == aname and a["chain"] == ch]
            if pts:
                return pts
        return []

    def _folded_ca(chains_list: Sequence[str]) -> np.ndarray:
        out_pts = []
        for ch in chains_list:
            ch_all = _chain_bb(ch)
            ch_core = [a["xyz"] for a in ch_all if a["b"] >= 50.0]
            out_pts.extend(ch_core if len(ch_core) >= 5 else [a["xyz"] for a in ch_all])
        return np.array(out_pts, dtype=np.float64) if out_pts else np.empty((0, 3), dtype=np.float64)

    anchor_chains_eff = partner_chains or focal_chains
    anchor_ca_map = {
        (a["chain"], a["seq"]): (a["xyz"], a["b"])
        for ch in anchor_chains_eff
        for a in _chain_bb(ch)
    }
    anchor_ca = _folded_ca(anchor_chains_eff)
    if onto.get("steered_ligs"):
        focal_ca_map = None
        focal_lig_map = {
            fc: np.array([a["xyz"] for a in atoms if a["chain"] == fc], dtype=np.float64)
            for fc in focal_chains
        }
        focal_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in set(focal_chains)], dtype=np.float64)
    else:
        focal_lig_map = None
        focal_ca_map = {
            (a["chain"], a["seq"]): (a["xyz"], a["b"])
            for ch in focal_chains
            for a in _chain_bb(ch)
        }
        focal_xyz = _folded_ca(focal_chains)

    focal_chain_rgs: List[float] = []
    for fc in focal_chains:
        pts_fc = (
            np.array([a["xyz"] for a in atoms if a["chain"] == fc], dtype=np.float64)
            if onto.get("steered_ligs")
            else _folded_ca([fc])
        )
        if len(pts_fc) >= 2:
            c_fc = pts_fc.mean(axis=0)
            focal_chain_rgs.append(float(np.sqrt(np.mean(np.sum((pts_fc - c_fc) ** 2, axis=-1)))))
    focal_rg = float(np.median(focal_chain_rgs)) if focal_chain_rgs else 10.0

    pair_iptm_map, mst_min_iptm, mst_bottleneck_pair = _compute_polymer_pair_iptm_and_mst(
        onto.get("polymers") or [], c2i, cp_ip
    )

    rec: Dict[str, Any] = {
        "cif": str(cif_p),
        "trunk_id": trunk_id_from_cif(cif_p),
        "has_clash": has_clash,
        "poly_clash": poly_clash,
        "n_clash_2a": int(n_clash_2a),
        "n_clash_eff": int(n_clash_eff),
        "c45": int(c45),
        "ranking_score": round(ranking_score, 5),
        "native_conf": round(native_conf, 5),
        "global_iptm": round(iptm_global, 5),
        "iptm_focal": round(iptm_focal, 5),
        "pae_min_focal": round(pae_min_focal, 4),
        "ptm": round(ptm, 5),
        "mean_plddt": round(mean_plddt, 2),
        "plddt_focal": round(plddt_focal, 2),
        "conf_score": round(conf_score, 5),
        "s_focal": round(s_focal, 5),
        "focal_rg": round(focal_rg, 3),
        "focal_chains": focal_chains,
        "partner_chains": partner_chains,
        "pair_iptm_map": pair_iptm_map,
        "mst_min_iptm": mst_min_iptm,
        "mst_bottleneck_pair": mst_bottleneck_pair,
        "_anchor_ca": anchor_ca,
        "_anchor_ca_map": anchor_ca_map,
        "_focal_xyz": focal_xyz,
        "_focal_ca_map": focal_ca_map,
        "_focal_lig_map": focal_lig_map,
    }

    # Enrich with deterministic interface physics metrics when sibling module is available
    phys_enriched = False
    try:
        from .physics_metrics import (  # type: ignore
            physics_cache_signatures,
            score_interface_physics_cached,
        )

        pin_set = set(pinned_exclude_pairs) if pinned_exclude_pairs else None
        phys = score_interface_physics_cached(
            cif_p,
            onto,
            chain_comp=cmap,
            tok_chains=tok_chains,
            tok_res=tok_res,
            pinned_exclude_pairs=pin_set,
            cache=physics_cache,
            cache_root=physics_cache_root,
        )
        if isinstance(phys, dict):
            for k in (
                "ipsae", "ipsae_min", "ilis", "lis", "pdockq", "pdockq2",
                "pb_lite_valid", "pb_lite_minor_pinch", "geometry_valid", "excl_violation",
                "pocket_enclosure", "pae_source", "flags",
            ):
                if k in phys:
                    rec[k] = phys[k]
            _, pin_sig = physics_cache_signatures(
                onto, pin_set, chain_comp=cmap, n_tokens=len(tok_chains or ())
            )
            rec["_pinned_sig"] = pin_sig
            # Minor single-sidechain/polar diffusion pinch (1-2 non-backbone polar contacts in 1.20-1.50 A):
            # keep eligible for clash-free pool & apply gentle -0.03 penalty in adjudicate instead of hard burial
            if phys.get("pb_lite_minor_pinch") and phys.get("pb_lite_valid") and not poly_clash:
                rec["n_clash_eff"] = 0
                rec["s_focal"] = round(conf_score - 100.0 * has_clash, 5)
            elif bool(phys.get("has_inter_gross_clash", False)) and not is_conf:
                rec["n_clash_eff"] = max(int(rec.get("n_clash_eff", 0)), 1)
                rec["s_focal"] = round(
                    conf_score
                    - 100.0 * has_clash
                    - 0.05 * float(rec["n_clash_eff"])
                    - (100.0 if poly_clash else 0.0),
                    5,
                )
            phys_enriched = True
    except Exception:
        phys_enriched = False

    if not phys_enriched:
        rec["ipsae"] = None
        rec["ipsae_min"] = None
        rec["ilis"] = None
        rec["lis"] = None
        rec["pdockq"] = _fallback_pdockq(c45, plddt_focal) if not is_conf else 0.0
        rec["pdockq2"] = rec["pdockq"]
        rec["pb_lite_valid"] = bool((not poly_clash) and n_clash_eff == 0)
        rec["pb_lite_minor_pinch"] = False
        rec["geometry_valid"] = bool(not poly_clash)
        rec["excl_violation"] = _compute_excl_violation_pairs(
            cif_p, tok_chains, tok_res, cmap, pinned_exclude_pairs
        )
        rec["pocket_enclosure"] = 0.0
        rec["pae_source"] = "summary_only"
        rec["flags"] = []

    return rec


def score_trunk_consensus_and_evt(
    recs: List[Dict[str, Any]],
    use_evt: bool = True,
) -> Tuple[float, int]:
    """Compute within-trunk consensus S_trunk(i) and EVT baseline parsimony bonus in-place."""
    by_trunk: Dict[str, List[float]] = defaultdict(list)
    steered_trunks: Set[str] = set()
    for r in recs:
        c_i = float(r.get("conf_score", r.get("s_focal", 0.0)))
        nc_eff = float(r.get("n_clash_eff", 0.0))
        q_i = c_i - 0.05 * min(nc_eff, 4.0)
        r["_c_i"] = c_i
        r["_q_i"] = q_i
        tid = r.get("trunk_id") or trunk_id_from_cif(Path(r["cif"]))
        r["_trunk_id"] = tid
        by_trunk[tid].append(q_i)
        if r.get("arm_tag") != "arm0":
            steered_trunks.add(tid)

    t_med = {tid: float(np.median(vs)) for tid, vs in by_trunk.items()}
    m_steered = len(steered_trunks)
    delta_evt = (0.012 + 0.005 * math.log1p(m_steered)) if (use_evt and m_steered > 0) else 0.0

    for r in recs:
        s_tr = 0.50 * r["_q_i"] + 0.50 * t_med[r["_trunk_id"]]
        hard_clash = 100.0 if (float(r.get("has_clash", 0.0)) > 0.5 or bool(r.get("poly_clash", False))) else 0.0
        nc_eff = float(r.get("n_clash_eff", 0.0))
        evt_b = delta_evt if r.get("arm_tag") == "arm0" else 0.0
        r["_s_trunk"] = s_tr
        r["_s_rank_base"] = s_tr + evt_b - hard_clash - 0.05 * nc_eff
    return delta_evt, m_steered


class UniversalRanker:
    """Universal modality-agnostic ranker and Rg-scaled B5 macro-diversity selector."""

    @staticmethod
    def filter_valid_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drop reverted-to-peak or aborted/snapped-back trunks (anti-hallucination invariant)."""
        valid: List[Dict[str, Any]] = []
        for r in records:
            if r.get("reverted_to_peak", False):
                continue
            if r.get("stop_reason") in ("ABORT_NOISE", "SNAPBACK"):
                continue
            valid.append(dict(r))
        return valid

    @classmethod
    def rank(
        cls,
        records: Sequence[Dict[str, Any]],
        is_conf: bool = False,
        tok_chains: Optional[Sequence[str]] = None,
        tok_res: Optional[Sequence[int]] = None,
        chain_comp: Optional[Dict[str, int]] = None,
        use_evt: bool = True,
        dist_matrix: Optional[np.ndarray] = None,
        contact_pairs_by_idx: Optional[Dict[int, Set[Tuple[int, int]]]] = None,
    ) -> Dict[str, Any]:
        """Rank records and return {M1, B5, clusters, models, delta_evt, m_steered, radii}."""
        recs = cls.filter_valid_records(records)
        if not recs:
            return {
                "M1": None, "B5": [], "clusters": [], "models": [],
                "delta_evt": 0.0, "m_steered": 0, "radii": {},
            }

        delta_evt, m_steered = score_trunk_consensus_and_evt(recs, use_evt=use_evt)
        n = len(recs)

        cf_all = [r for r in recs if is_clash_free(r)]
        rg_ref = max(cf_all if cf_all else recs, key=lambda r: r["_s_trunk"])
        rg = float(rg_ref.get("focal_rg") or compute_focal_rg(rg_ref) or 8.0)
        r_clust = float(np.clip(0.20 * rg, 1.5, 4.0))
        r_macro = float(np.clip(0.25 * rg, 1.5, 4.0))
        r_fine = float(np.clip(0.15 * rg, 0.8, 1.2))
        radii = {
            "rg": round(rg, 3),
            "r_clust": round(r_clust, 3),
            "r_macro": round(r_macro, 3),
            "r_fine": round(r_fine, 3),
        }

        if dist_matrix is not None and dist_matrix.shape == (n, n):
            dist = np.asarray(dist_matrix, dtype=np.float64)
        else:
            dist = pairwise_focal_rmsd_matrix(recs, onto=None, is_conf=is_conf)

        clusters = average_linkage_clusters(dist, r_clust)

        s_rank = np.empty(n, dtype=np.float64)
        c_size = np.ones(n, dtype=np.int32)
        c_id_of = np.zeros(n, dtype=np.int32)
        c_trunks_of = np.ones(n, dtype=np.int32)
        cluster_objs: List[Dict[str, Any]] = []
        for cid, members in enumerate(clusters):
            sz = len(members)
            cb = 0.0015 * math.log1p(sz)
            all_trunks = {recs[mi]["_trunk_id"] for mi in members}
            conv_steered_trunks = {
                recs[mi]["_trunk_id"]
                for mi in members
                if recs[mi].get("arm_tag") != "arm0"
                and bool(recs[mi].get("is_conv", False))
                and float(recs[mi].get("excl_violation", 0.0) or 0.0) <= 0.15
                and is_clash_free(recs[mi])
            }
            n_verified_trunks = len(conv_steered_trunks)
            # Multi-seed-aware delta_EVT: attenuate EVT gap by 1 / n_cluster_trunks on verified >=3-trunk clusters
            evt_atten_bonus = (
                delta_evt * (1.0 - 1.0 / float(n_verified_trunks))
                if (delta_evt > 0.0 and n_verified_trunks >= 3)
                else 0.0
            )
            for mi in members:
                c_size[mi] = sz
                c_id_of[mi] = cid
                c_trunks_of[mi] = len(all_trunks)
                extra = (
                    evt_atten_bonus
                    if (
                        recs[mi].get("arm_tag") != "arm0"
                        and bool(recs[mi].get("is_conv", False))
                        and float(recs[mi].get("excl_violation", 0.0) or 0.0) <= 0.15
                    )
                    else 0.0
                )
                s_rank[mi] = recs[mi]["_s_rank_base"] + cb + extra
            members_sorted = sorted(members, key=lambda idx: float(s_rank[idx]), reverse=True)
            rep = members_sorted[0]
            cluster_objs.append({
                "cluster_id": cid,
                "size": sz,
                "n_trunks": len(all_trunks),
                "n_verified_steered_trunks": n_verified_trunks,
                "medoid_cif": recs[rep]["cif"],
                "medoid_score": round(float(s_rank[rep]), 5),
                "members": [recs[m]["cif"] for m in members_sorted],
            })
        cluster_objs.sort(key=lambda c: c["medoid_score"], reverse=True)

        all_order = sorted(range(n), key=lambda i: float(s_rank[i]), reverse=True)
        cf_order = [i for i in all_order if is_clash_free(recs[i])]
        pool_order = cf_order if cf_order else all_order

        # Native T0 order (clash-free arm0 preferred; fallback all arm0), sorted by ranking_score desc
        t0_cf = [i for i in range(n) if recs[i].get("arm_tag") == "arm0" and is_clash_free(recs[i])]
        t0_all = [i for i in range(n) if recs[i].get("arm_tag") == "arm0"]
        t0_nat = sorted(
            t0_cf if t0_cf else t0_all,
            key=lambda i: float(recs[i].get("ranking_score", -999.0)),
            reverse=True,
        )

        cp_cache: Dict[int, Set[Tuple[int, int]]] = dict(contact_pairs_by_idx or {})
        has_grid = bool((tok_chains and tok_res and chain_comp) or contact_pairs_by_idx)

        def _get_pairs(i: int) -> Set[Tuple[int, int]]:
            if i not in cp_cache:
                if tok_chains and tok_res and chain_comp and Path(recs[i]["cif"]).exists():
                    try:
                        cp_cache[i] = extract_exact2d_pairs(
                            Path(recs[i]["cif"]), tok_chains, tok_res, chain_comp, cutoff=5.0
                        )
                    except Exception:
                        cp_cache[i] = set()
                else:
                    cp_cache[i] = set()
            return cp_cache[i]

        def _is_macro_distinct(i: int, chosen: List[int]) -> bool:
            for ci in chosen:
                d = dist[i, ci]
                if d >= r_macro:
                    continue
                if d >= r_fine and has_grid:
                    if contact_jaccard(_get_pairs(i), _get_pairs(ci)) < 0.55:
                        continue
                return False
            return True

        def _is_fine_distinct(i: int, chosen: List[int]) -> bool:
            return all(dist[i, ci] >= r_fine for ci in chosen)

        # Rule 1 + Fix 1: B5[0] == M1; protect native T0 M1 when arm0 wins
        m1_i = all_order[0]
        if (
            recs[m1_i].get("arm_tag") == "arm0"
            and t0_nat
            and float(recs[t0_nat[0]].get("ranking_score", -999.0))
            >= float(recs[m1_i].get("ranking_score", -999.0))
        ):
            m1_i = t0_nat[0]
        m1_score = float(s_rank[m1_i])
        chosen_i: List[int] = [m1_i]
        chosen_trunks: Set[str] = {recs[m1_i]["_trunk_id"]}
        m1_is_steered = recs[m1_i].get("arm_tag") != "arm0"

        # Rule 2 + Fix 2: Complement Anchor + protect T0's #2 native pose in B5
        if m1_is_steered:
            for i in t0_nat + pool_order:
                if i != m1_i and recs[i].get("arm_tag") == "arm0" and _is_fine_distinct(i, chosen_i):
                    chosen_i.append(i)
                    chosen_trunks.add(recs[i]["_trunk_id"])
                    break
        else:
            for i in pool_order:
                if i == m1_i:
                    continue
                if (
                    recs[i].get("arm_tag") != "arm0"
                    and recs[i].get("is_conv", False)
                    and float(s_rank[i]) >= m1_score - 0.25
                    and _is_macro_distinct(i, chosen_i)
                ):
                    chosen_i.append(i)
                    chosen_trunks.add(recs[i]["_trunk_id"])
                    break
            if len(chosen_i) < 3:
                for i in t0_nat[:5]:
                    if i not in chosen_i and _is_fine_distinct(i, chosen_i):
                        chosen_i.append(i)
                        chosen_trunks.add(recs[i]["_trunk_id"])
                        break

        # Rule 3 + Fix 3: macro-distinct within S_M1 - 0.15; macro-distinctness overrides same-trunk for arm0
        if len(chosen_i) < 5:
            for i in pool_order:
                if len(chosen_i) >= 5:
                    break
                if i in chosen_i:
                    continue
                if float(s_rank[i]) < m1_score - 0.15:
                    break
                if recs[i]["_trunk_id"] in chosen_trunks and recs[i].get("arm_tag") != "arm0":
                    continue
                if _is_macro_distinct(i, chosen_i):
                    chosen_i.append(i)
                    chosen_trunks.add(recs[i]["_trunk_id"])

        # Backfill Pass A + Fix 3: (distinct trunk & fine-distinct) OR macro-distinct
        if len(chosen_i) < 5:
            for i in all_order:
                if len(chosen_i) >= 5:
                    break
                if i in chosen_i:
                    continue
                if (
                    (recs[i]["_trunk_id"] not in chosen_trunks and _is_fine_distinct(i, chosen_i))
                    or _is_macro_distinct(i, chosen_i)
                ):
                    chosen_i.append(i)
                    chosen_trunks.add(recs[i]["_trunk_id"])

        # Backfill Pass B: any trunk at >= r_fine
        if len(chosen_i) < 5:
            for i in all_order:
                if len(chosen_i) >= 5:
                    break
                if i in chosen_i:
                    continue
                if _is_fine_distinct(i, chosen_i):
                    chosen_i.append(i)

        # Backfill Pass C: any remaining distinct CIF
        if len(chosen_i) < 5:
            for i in all_order:
                if len(chosen_i) >= 5:
                    break
                if i not in chosen_i:
                    chosen_i.append(i)

        def _strip(idx: int) -> Dict[str, Any]:
            d = {k: v for k, v in recs[idx].items() if not k.startswith("_")}
            d["s_m1"] = round(float(s_rank[idx]), 5)
            d["s_trunk"] = round(float(recs[idx]["_s_trunk"]), 5)
            d["cluster_id"] = int(c_id_of[idx])
            d["cluster_size"] = int(c_size[idx])
            d["n_cluster_trunks"] = int(c_trunks_of[idx])
            return d

        b5_out = [_strip(ci) for ci in chosen_i[:5]]
        models_out = [_strip(i) for i in all_order]
        return {
            "M1": b5_out[0],
            "B5": b5_out,
            "clusters": cluster_objs,
            "models": models_out,
            "delta_evt": round(float(delta_evt), 5),
            "m_steered": int(m_steered),
            "radii": radii,
        }

    @staticmethod
    def _extract_cross_model_bonus(
        rec: Dict[str, Any],
        cross_model_support: Optional[Dict[str, Any]],
    ) -> Tuple[float, int]:
        """Resolve cross-model consensus bonus & supporting model count for a record."""
        if not cross_model_support or not isinstance(cross_model_support, dict):
            return 0.0, 1
        cif = str(rec.get("cif", ""))
        bid = str(rec.get("basin_id", ""))

        def _parse_entry(val: Any) -> Tuple[float, int]:
            if isinstance(val, (int, float)):
                b = float(val)
                return b, (2 if b > 0.0 else 1)
            if isinstance(val, dict):
                n_mod = int(val.get("n_models", len(val.get("models", [])) or 1))
                if "bonus" in val:
                    return float(val["bonus"]), max(1, n_mod)
                if "cross_model_bonus" in val:
                    return float(val["cross_model_bonus"]), max(1, n_mod)
                if n_mod >= 2:
                    return round(0.04 * min(n_mod - 1, 3), 4), n_mod
            return 0.0, 1

        for key in (cif, bid):
            if key and key in cross_model_support:
                return _parse_entry(cross_model_support[key])

        for subkey in ("cif_support_map", "cif_support", "basin_support", "by_cif", "by_basin"):
            sub = cross_model_support.get(subkey)
            if isinstance(sub, dict):
                for key in (cif, bid):
                    if key and key in sub:
                        return _parse_entry(sub[key])

        for list_key in ("consensus_clusters", "clusters", "consensus_basins"):
            cl_list = cross_model_support.get(list_key)
            if isinstance(cl_list, list):
                for cl in cl_list:
                    if not isinstance(cl, dict):
                        continue
                    members = cl.get("members") or cl.get("cifs") or []
                    n_mod = int(cl.get("n_models", len(cl.get("models", [])) or 1))
                    if n_mod >= 2 and (
                        cif in members
                        or cif == cl.get("medoid_cif")
                        or (bid and bid in (cl.get("basins") or []))
                    ):
                        bonus = float(cl.get("bonus", 0.04 * min(n_mod - 1, 3)))
                        return round(bonus, 4), n_mod
        return 0.0, 1

    @classmethod
    def adjudicate(
        cls,
        records: Sequence[Dict[str, Any]],
        onto: Dict[str, Any],
        tok_chains: Optional[Sequence[str]] = None,
        tok_res: Optional[Sequence[int]] = None,
        chain_comp: Optional[Dict[str, int]] = None,
        pinned_exclude_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        cross_model_support: Optional[Dict[str, Any]] = None,
        is_conf: bool = False,
        dist_matrix: Optional[np.ndarray] = None,
        physics_cache: Optional[Dict[str, Any]] = None,
        physics_cache_root: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Adjudicate competing basins with trunk consensus + interface physics + biophysical vetting."""
        recs = cls.filter_valid_records(records)
        if not recs:
            return {
                "M1": None,
                "B5": [],
                "clusters": [],
                "models": [],
                "delta_evt": 0.0,
                "m_steered": 0,
                "radii": {},
                "recommend_self_refine": [],
                "evidence_ledger": [],
            }

        # Enrich real CIF records with physics_metrics / pinned_exclude_pairs when available
        phys_fn = None
        batch_phys_fn = None
        cur_pin_sig = "none"
        pin_set = set(pinned_exclude_pairs) if pinned_exclude_pairs else None
        try:
            from .physics_metrics import (  # type: ignore
                physics_cache_signatures,
                score_interface_physics_batch_cached,
                score_interface_physics_cached,
            )

            phys_fn = score_interface_physics_cached
            batch_phys_fn = score_interface_physics_batch_cached
            _, cur_pin_sig = physics_cache_signatures(
                onto, pin_set, chain_comp=chain_comp, n_tokens=len(tok_chains or ())
            )
        except Exception:
            phys_fn = None
            batch_phys_fn = None

        needs_phys_recs: List[Dict[str, Any]] = []
        for r in recs:
            cif_p = Path(str(r.get("cif", "")))
            if cif_p.exists():
                needs_phys = (
                    r.get("ipsae") is None
                    or r.get("_pinned_sig", "none") != cur_pin_sig
                )
                if phys_fn is not None and needs_phys:
                    needs_phys_recs.append(r)

        batch_phys_map: Dict[str, Dict[str, Any]] = {}
        if batch_phys_fn is not None and len(needs_phys_recs) >= 16:
            try:
                batch_phys_map = batch_phys_fn(
                    [Path(str(r["cif"])) for r in needs_phys_recs],
                    onto,
                    chain_comp=chain_comp,
                    tok_chains=tok_chains,
                    tok_res=tok_res,
                    pinned_exclude_pairs=pin_set,
                    cache=physics_cache,
                    cache_root=physics_cache_root,
                )
            except Exception:
                batch_phys_map = {}

        for r in recs:
            cif_p = Path(str(r.get("cif", "")))
            if cif_p.exists():
                needs_phys = (
                    r.get("ipsae") is None
                    or r.get("_pinned_sig", "none") != cur_pin_sig
                )
                if phys_fn is not None and needs_phys:
                    try:
                        phys = batch_phys_map.get(str(cif_p))
                        if phys is None:
                            phys = phys_fn(
                                cif_p,
                                onto,
                                chain_comp=chain_comp,
                                tok_chains=tok_chains,
                                tok_res=tok_res,
                                pinned_exclude_pairs=pin_set,
                                cache=physics_cache,
                                cache_root=physics_cache_root,
                            )
                        if isinstance(phys, dict):
                            for k in (
                                "ipsae", "ipsae_min", "ilis", "lis", "pdockq", "pdockq2",
                                "pb_lite_valid", "pb_lite_minor_pinch", "geometry_valid", "excl_violation",
                                "pocket_enclosure", "pae_source", "flags",
                            ):
                                if k in phys:
                                    r[k] = phys[k]
                            r["_pinned_sig"] = cur_pin_sig
                            if phys.get("pb_lite_minor_pinch") and phys.get("pb_lite_valid") and not bool(r.get("poly_clash", False)):
                                r["n_clash_eff"] = 0
                            elif bool(phys.get("has_inter_gross_clash", False)) and not is_conf:
                                r["n_clash_eff"] = max(int(r.get("n_clash_eff", 0)), 1)
                    except Exception:
                        pass
                elif pinned_exclude_pairs and r.get("excl_violation") is None:
                    r["excl_violation"] = _compute_excl_violation_pairs(
                        cif_p, tok_chains, tok_res, chain_comp, pinned_exclude_pairs
                    )
            if r.get("excl_violation") is None and pinned_exclude_pairs and cif_p.exists():
                r["excl_violation"] = _compute_excl_violation_pairs(
                    cif_p, tok_chains, tok_res, chain_comp, pinned_exclude_pairs
                )

        delta_evt, m_steered = score_trunk_consensus_and_evt(recs, use_evt=True)
        n = len(recs)

        cf_all = [r for r in recs if is_clash_free(r)]
        rg_ref = max(cf_all if cf_all else recs, key=lambda r: r["_s_trunk"])
        rg = float(rg_ref.get("focal_rg") or compute_focal_rg(rg_ref) or 8.0)
        r_clust = float(np.clip(0.20 * rg, 1.5, 4.0))
        r_macro = float(np.clip(0.25 * rg, 1.5, 4.0))
        r_fine = float(np.clip(0.15 * rg, 0.8, 1.2))
        radii = {
            "rg": round(rg, 3),
            "r_clust": round(r_clust, 3),
            "r_macro": round(r_macro, 3),
            "r_fine": round(r_fine, 3),
        }

        if dist_matrix is not None and dist_matrix.shape == (n, n):
            dist = np.asarray(dist_matrix, dtype=np.float64)
        else:
            dist = pairwise_focal_rmsd_matrix(recs, onto=onto, is_conf=is_conf)

        clusters = average_linkage_clusters(dist, r_clust)

        def _is_unverified_scout(rec: Dict[str, Any]) -> bool:
            atag = str(rec.get("arm_tag", "") or "").lower()
            sreas = str(rec.get("stop_reason", "") or "").upper()
            return atag.startswith("scout") or sreas in ("SCOUT", "ACTIVE_PERTURB_SCOUT")

        t0_indices = [i for i, r in enumerate(recs) if r.get("arm_tag") == "arm0"]

        s_adj = np.empty(n, dtype=np.float64)
        c_size = np.ones(n, dtype=np.int32)
        c_id_of = np.zeros(n, dtype=np.int32)
        c_trunks_of = np.ones(n, dtype=np.int32)
        xm_bonus_of = np.zeros(n, dtype=np.float64)
        xm_nmod_of = np.ones(n, dtype=np.int32)
        cluster_objs: List[Dict[str, Any]] = []

        for cid, members in enumerate(clusters):
            sz = len(members)
            t0_members = [mi for mi in members if recs[mi].get("arm_tag") == "arm0"]
            # Check if this cluster is T0's basin (contains arm0 or sits within r_clust of arm0)
            is_t0_cluster = bool(t0_members)
            if not is_t0_cluster and t0_indices:
                min_d_t0 = float(np.min(dist[np.ix_(members, t0_indices)]))
                if min_d_t0 < r_clust:
                    is_t0_cluster = True

            all_trunks = {recs[mi]["_trunk_id"] for mi in members}
            t0_trunks = {recs[mi]["_trunk_id"] for mi in t0_members}
            snapback_trunks = (all_trunks - t0_trunks) if is_t0_cluster else set()

            # Prevent recaptured snapback trunks from inflating T0's cluster size or trunk count!
            if is_t0_cluster:
                eff_sz = len(t0_members) if t0_members else 1
                eff_trunks_n = len(t0_trunks) if t0_trunks else 1
                n_verified_trunks = 0
            else:
                non_scout_members = [mi for mi in members if not _is_unverified_scout(recs[mi])]
                eff_sz = len(non_scout_members) if non_scout_members else 1
                eff_trunks_n = len(
                    {recs[mi]["_trunk_id"] for mi in non_scout_members}
                ) or 1
                conv_steered_trunks = {
                    recs[mi]["_trunk_id"]
                    for mi in members
                    if recs[mi].get("arm_tag") != "arm0"
                    and not _is_unverified_scout(recs[mi])
                    and bool(recs[mi].get("is_conv", False))
                    and float(recs[mi].get("excl_violation", 0.0) or 0.0) <= 0.15
                    and is_clash_free(recs[mi])
                }
                n_verified_trunks = len(conv_steered_trunks)

            # Cap cluster-volume bonus at 15 samples (+0.00416 max) so volume never drowns physics
            cb = 0.0015 * math.log1p(min(eff_sz, 15))

            for mi in members:
                r = recs[mi]
                c_size[mi] = eff_sz
                c_id_of[mi] = cid
                c_trunks_of[mi] = eff_trunks_n

                excl_v = float(r.get("excl_violation", 0.0) or 0.0)
                pb_ok = r.get("pb_lite_valid")
                if pb_ok is None:
                    pb_ok = is_clash_free(r)

                score = float(r["_s_rank_base"]) + cb

                # In adjudicate, matched multi-seed clusters (>=3 independent clean trunks outside T0) cancel EVT penalty
                if (
                    not is_t0_cluster
                    and delta_evt > 0.0
                    and n_verified_trunks >= 3
                    and r.get("arm_tag") != "arm0"
                    and not _is_unverified_scout(r)
                    and bool(r.get("is_conv", False))
                    and excl_v <= 0.15
                ):
                    score += delta_evt

                # Interface-specific physics blend (ipSAE + iLIS + 3D pDockQ2/pDockQ)
                if not is_conf:
                    if r.get("pae_source") == "full_2d" and r.get("ipsae") is not None:
                        pdq_v = (
                            float(r["pdockq2"])
                            if r.get("pdockq2") is not None
                            else float(r.get("pdockq", 0.0) or 0.0)
                        )
                        score += (
                            0.14 * float(r["ipsae"])
                            + 0.07 * float(r.get("ilis", 0.0) or 0.0)
                            + 0.05 * pdq_v
                        )
                    elif r.get("pdockq") is not None:
                        score += 0.10 * float(r["pdockq"])

                # Deterministic biophysical constraint penalties & unverified active-bias scout demotion
                if _is_unverified_scout(r):
                    score -= 0.20
                    cur_flags = list(r.get("flags") or [])
                    if "BIASED_SCOUT_UNVERIFIED" not in cur_flags:
                        cur_flags.append("BIASED_SCOUT_UNVERIFIED")
                    r["flags"] = cur_flags
                if excl_v > 0.20:
                    score -= 0.35 * excl_v
                if pb_ok is False:
                    score -= 0.25
                elif bool(r.get("pb_lite_minor_pinch", False)):
                    score -= 0.03
                elif "HEAVY_CLASH" in (r.get("flags") or ()):
                    score -= 0.02

                # Cross-model consensus bonus
                xmb, xmn = cls._extract_cross_model_bonus(r, cross_model_support)
                xm_bonus_of[mi] = xmb
                xm_nmod_of[mi] = xmn
                score += xmb

                s_adj[mi] = score

            members_sorted = sorted(members, key=lambda idx: float(s_adj[idx]), reverse=True)
            rep = members_sorted[0]
            cluster_objs.append({
                "cluster_id": cid,
                "size": eff_sz,
                "raw_size": sz,
                "n_trunks": eff_trunks_n,
                "n_snapback_trunks": len(snapback_trunks),
                "is_t0_cluster": is_t0_cluster,
                "n_verified_steered_trunks": n_verified_trunks,
                "rep_idx": rep,
                "basin_id": str(recs[rep].get("basin_id") or recs[rep].get("arm_tag") or f"cluster_{cid}"),
                "medoid_cif": recs[rep]["cif"],
                "medoid_score": round(float(s_adj[rep]), 5),
                "members": [recs[m]["cif"] for m in members_sorted],
            })
        cluster_objs.sort(key=lambda c: c["medoid_score"], reverse=True)

        all_order = sorted(range(n), key=lambda i: float(s_adj[i]), reverse=True)
        cf_non_scout = [
            i for i in all_order
            if is_clash_free(recs[i]) and not _is_unverified_scout(recs[i])
        ]
        cf_order = [i for i in all_order if is_clash_free(recs[i])]
        pool_order = cf_non_scout if cf_non_scout else (cf_order if cf_order else all_order)

        cp_cache: Dict[int, Set[Tuple[int, int]]] = {}
        ptok_cache: Dict[int, Set[int]] = {}
        has_grid = bool(tok_chains and tok_res and chain_comp)
        focal_chain_set = set((onto or {}).get("focal_chains") or [])
        partner_chain_set = set((onto or {}).get("partner_chains") or [])
        focal_tok_set: Set[int] = (
            {ti for ti, ch in enumerate(tok_chains or ()) if ch in focal_chain_set}
            if has_grid and focal_chain_set
            else set()
        )

        def _get_pairs(i: int) -> Set[Tuple[int, int]]:
            if i not in cp_cache:
                if has_grid and Path(str(recs[i]["cif"])).exists():
                    try:
                        cp_cache[i] = extract_exact2d_pairs(
                            Path(recs[i]["cif"]), tok_chains or (), tok_res or (), chain_comp or {}, cutoff=5.0
                        )
                    except Exception:
                        cp_cache[i] = set()
                else:
                    cp_cache[i] = set()
            return cp_cache[i]

        def _get_partner_toks(i: int) -> Set[int]:
            if i not in ptok_cache:
                prs = _get_pairs(i)
                if not prs:
                    ptok_cache[i] = set()
                elif focal_tok_set:
                    ptoks: Set[int] = set()
                    for a, b in prs:
                        if a in focal_tok_set and b not in focal_tok_set:
                            ptoks.add(b)
                        elif b in focal_tok_set and a not in focal_tok_set:
                            ptoks.add(a)
                    ptok_cache[i] = ptoks
                elif chain_comp and tok_chains:
                    ptok_cache[i] = {
                        t for pair in prs for t in pair
                        if t < len(tok_chains)
                        and (
                            tok_chains[t] in partner_chain_set
                            if partner_chain_set
                            else chain_comp.get(tok_chains[t], 0) == 0
                        )
                    }
                else:
                    ptok_cache[i] = set()
            return ptok_cache[i]

        def _is_strict_macro_distinct(
            i: int,
            chosen: List[int],
            max_partner_jaccard: float = 1.0,
        ) -> bool:
            for ci in chosen:
                if c_id_of[i] == c_id_of[ci]:
                    return False
                if dist[i, ci] < r_macro:
                    return False
                if max_partner_jaccard < 1.0 and has_grid:
                    pi = _get_partner_toks(i)
                    pci = _get_partner_toks(ci)
                    if pi and pci and contact_jaccard(pi, pci) >= max_partner_jaccard:
                        return False
            return True

        def _is_contact_distinct(i: int, chosen: List[int]) -> bool:
            for ci in chosen:
                d = dist[i, ci]
                if d >= r_macro:
                    continue
                if d >= r_fine and has_grid and contact_jaccard(_get_pairs(i), _get_pairs(ci)) < 0.55:
                    continue
                return False
            return True

        def _is_fine_distinct(i: int, chosen: List[int]) -> bool:
            return all(dist[i, ci] >= r_fine for ci in chosen)

        m1_i = pool_order[0]
        m1_score = float(s_adj[m1_i])
        chosen_i: List[int] = [m1_i]
        chosen_trunks: Set[str] = {recs[m1_i]["_trunk_id"]}

        # Pass 1A: Strict macro-basins (>= r_macro, distinct cluster) across distinct partner patches (<0.25 Jaccard)
        for max_pj in (0.25, 0.55, 1.0):
            if len(chosen_i) >= 5:
                break
            for i in pool_order:
                if len(chosen_i) >= 5:
                    break
                if i in chosen_i:
                    continue
                if _is_strict_macro_distinct(i, chosen_i, max_partner_jaccard=max_pj):
                    chosen_i.append(i)
                    chosen_trunks.add(recs[i]["_trunk_id"])

        # Subsite / T0-proximity diversity safeguard: if slots #1..#4+ are ALL distant escapes
        # (> max(3.5*r_macro, 12 A) from T0), reserve slot #5 for the best valid T0/subsite-edge macro-basin
        if t0_indices and len(chosen_i) >= 4 and not is_conf:
            t0_cf_pool = [ti for ti in t0_indices if is_clash_free(recs[ti])]
            t0_ref = max(t0_cf_pool if t0_cf_pool else t0_indices, key=lambda ti: float(s_adj[ti]))
            far_horizon = max(3.5 * r_macro, 12.0)
            subsite_horizon = max(3.0 * r_macro, 10.0)
            if all(dist[ci, t0_ref] > far_horizon for ci in chosen_i[:4]) and (
                len(chosen_i) < 5 or dist[chosen_i[4], t0_ref] > far_horizon
            ):
                for sub_i in pool_order:
                    if sub_i in chosen_i[:4]:
                        continue
                    if dist[sub_i, t0_ref] <= subsite_horizon:
                        sub_excl = float(recs[sub_i].get("excl_violation", 0.0) or 0.0)
                        sub_pb = recs[sub_i].get("pb_lite_valid")
                        if sub_excl <= 0.20 and sub_pb is not False and _is_strict_macro_distinct(sub_i, chosen_i[:4]):
                            if len(chosen_i) >= 5:
                                chosen_i[4] = sub_i
                            else:
                                chosen_i.append(sub_i)
                            chosen_trunks.add(recs[sub_i]["_trunk_id"])
                            break

        # Pass 2: Contact-distinct / fine-distinct backfill ONLY after all >= r_macro macro-basins are exhausted
        for i in pool_order:
            if len(chosen_i) >= 5:
                break
            if i not in chosen_i and _is_contact_distinct(i, chosen_i):
                chosen_i.append(i)
                chosen_trunks.add(recs[i]["_trunk_id"])
        for i in all_order:
            if len(chosen_i) >= 5:
                break
            if i not in chosen_i and _is_fine_distinct(i, chosen_i):
                chosen_i.append(i)
        for i in all_order:
            if len(chosen_i) >= 5:
                break
            if i not in chosen_i:
                chosen_i.append(i)

        # Check trunk-count balance across top-3 strict macro-distinct clusters
        top_macro_clusters: List[Dict[str, Any]] = []
        top_macro_reps: List[int] = []
        for cobj in cluster_objs:
            ri = int(cobj["rep_idx"])
            if _is_unverified_scout(recs[ri]):
                continue
            if not top_macro_reps or all(dist[ri, prev] >= r_macro for prev in top_macro_reps):
                top_macro_clusters.append(cobj)
                top_macro_reps.append(ri)
            if len(top_macro_clusters) >= 3:
                break

        recommend_self_refine: List[str] = []
        for cobj in top_macro_clusters:
            ri = int(cobj["rep_idx"])
            bid = str(cobj["basin_id"])
            # Evaluate single-trunk potential after cancelling its single-seed delta_evt handicap
            potential_ri = float(s_adj[ri]) + (float(delta_evt) if float(delta_evt) > 0.0 else 0.0)
            if int(cobj["n_trunks"]) <= 1 and potential_ri >= m1_score - 0.08:
                if recs[ri].get("arm_tag") != "arm0" and bid not in recommend_self_refine:
                    recommend_self_refine.append(bid)

        def _strip_adj(idx: int) -> Dict[str, Any]:
            d = {k: v for k, v in recs[idx].items() if not k.startswith("_")}
            d["s_m1"] = round(float(s_adj[idx]), 5)
            d["s_adjudicated"] = round(float(s_adj[idx]), 5)
            d["s_trunk"] = round(float(recs[idx]["_s_trunk"]), 5)
            d["cluster_id"] = int(c_id_of[idx])
            d["cluster_size"] = int(c_size[idx])
            d["n_cluster_trunks"] = int(c_trunks_of[idx])
            d["cross_model_bonus"] = round(float(xm_bonus_of[idx]), 4)
            d["cross_model_n"] = int(xm_nmod_of[idx])
            return d

        b5_out = [_strip_adj(ci) for ci in chosen_i[:5]]
        models_out = [_strip_adj(i) for i in all_order]

        evidence_ledger: List[Dict[str, Any]] = []
        for rank_k, entry in enumerate(b5_out, start=1):
            excl_v = float(entry.get("excl_violation", 0.0) or 0.0)
            pb_ok = entry.get("pb_lite_valid", True)
            n_tr = int(entry.get("n_cluster_trunks", 1))
            xm_n = int(entry.get("cross_model_n", 1))
            bid = str(entry.get("basin_id") or entry.get("arm_tag") or f"b{rank_k}")
            if "BIASED_SCOUT_UNVERIFIED" in (entry.get("flags") or ()):
                verdict = "DEMOTED_BIASED_SCOUT"
            elif excl_v > 0.20:
                verdict = "DEMOTED_EXCL_VIOLATION"
            elif pb_ok is False:
                verdict = "DEMOTED_PB_LITE"
            elif xm_n >= 2:
                verdict = "CROSS_MODEL_CONFIRMED"
            elif entry.get("arm_tag") != "arm0" and n_tr >= 3:
                verdict = "MULTI_SEED_CONFIRMED"
            elif bid in recommend_self_refine:
                verdict = "NEEDS_SELF_REFINE"
            elif entry.get("arm_tag") == "arm0":
                verdict = "BASELINE_T0"
            else:
                verdict = "CANDIDATE"

            evidence_ledger.append({
                "rank": rank_k,
                "basin_id": bid,
                "cif": entry["cif"],
                "arm_tag": entry.get("arm_tag", ""),
                "s_adjudicated": entry["s_adjudicated"],
                "s_trunk": entry["s_trunk"],
                "iptm_focal": entry.get("iptm_focal", 0.0),
                "pae_min_focal": entry.get("pae_min_focal", 15.0),
                "ipsae": entry.get("ipsae"),
                "ilis": entry.get("ilis"),
                "pdockq": entry.get("pdockq"),
                "pb_lite_valid": pb_ok,
                "pb_lite_minor_pinch": bool(entry.get("pb_lite_minor_pinch", False)),
                "excl_violation": round(excl_v, 3),
                "cross_model_bonus": entry["cross_model_bonus"],
                "n_trunks": n_tr,
                "cluster_size": entry["cluster_size"],
                "flags": list(entry.get("flags") or []),
                "verdict": verdict,
            })

        # Remove internal rep_idx before returning clusters
        clean_clusters = [{k: v for k, v in c.items() if k != "rep_idx"} for c in cluster_objs]
        return {
            "M1": b5_out[0],
            "B5": b5_out,
            "clusters": clean_clusters,
            "models": models_out,
            "delta_evt": round(float(delta_evt), 5),
            "m_steered": int(m_steered),
            "radii": radii,
            "recommend_self_refine": recommend_self_refine,
            "evidence_ledger": evidence_ledger,
        }
