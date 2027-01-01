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


def score_model_record(
    cif_path: Path,
    onto: Dict[str, Any],
    chain_comp: Optional[Dict[str, int]] = None,
    mode: str = "coupled",
) -> Dict[str, Any]:
    """Parse mmCIF + summary confidences and compute universal focal + clash metrics."""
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

    # Steric clash counts
    n_clash_2a = 0
    n_clash_15a = 0
    n_clash_eff = 0
    c45 = 0
    if focal_chains and partner_chains:
        fset, pset = set(focal_chains), set(partner_chains)
        f_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in fset], dtype=np.float64)
        p_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in pset], dtype=np.float64)
        if len(f_xyz) > 0 and len(p_xyz) > 0:
            d2 = np.sum((f_xyz[:, None, :] - p_xyz[None, :, :]) ** 2, axis=-1)
            n_clash_2a = int(np.sum(d2 < 4.0))
            n_clash_15a = int(np.sum(d2 < 2.25))
            c45 = int(np.sum(d2 <= 4.5 * 4.5))
        f_bb = np.array([a["xyz"] for a in atoms if a["chain"] in fset and a["name"] in ("N", "CA", "C", "O")], dtype=np.float64)
        p_bb = np.array([a["xyz"] for a in atoms if a["chain"] in pset and a["name"] in ("N", "CA", "C", "O")], dtype=np.float64)
        if len(f_bb) > 0 and len(p_bb) > 0:
            d2_bb = np.sum((f_bb[:, None, :] - p_bb[None, :, :]) ** 2, axis=-1)
            n_clash_eff = int(np.sum(d2_bb < 2.1 * 2.1))
        else:
            n_clash_eff = n_clash_15a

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
    if cp_ip and cp_pae and not is_conf:
        for fc in focal_chains:
            if fc not in c2i:
                continue
            fi = c2i[fc]
            cognate = [c for c in chain_ids if c in c2i and c != fc and cmap.get(c, 0) == 0]
            if not cognate:
                f_comp = cmap.get(fc, 1)
                cognate = [c for c in chain_ids if c in c2i and c != fc and cmap.get(c, 0) != f_comp]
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
            wf = math.log1p(nh) * (cf * cf)
            w_sum += wf
            ip_wsum += wf * max(ips)
            pae_wsum += wf * min(paes)

    if w_sum > 0.0:
        iptm_focal = ip_wsum / w_sum
        pae_min_focal = pae_wsum / w_sum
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
        focal_xyz = np.array([a["xyz"] for a in atoms if a["chain"] in set(focal_chains)], dtype=np.float64)
    else:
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

    return {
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
        "_anchor_ca": anchor_ca,
        "_anchor_ca_map": anchor_ca_map,
        "_focal_xyz": focal_xyz,
        "_focal_ca_map": focal_ca_map,
    }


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
            dist = np.zeros((n, n), dtype=np.float64)
            for i in range(n):
                for j in range(i + 1, n):
                    d = focal_rmsd_between(recs[i], recs[j], is_conf=is_conf)
                    dist[i, j] = dist[j, i] = d

        clusters = average_linkage_clusters(dist, r_clust)

        s_rank = np.empty(n, dtype=np.float64)
        c_size = np.ones(n, dtype=np.int32)
        c_id_of = np.zeros(n, dtype=np.int32)
        cluster_objs: List[Dict[str, Any]] = []
        for cid, members in enumerate(clusters):
            sz = len(members)
            cb = 0.0015 * math.log1p(sz)
            for mi in members:
                c_size[mi] = sz
                c_id_of[mi] = cid
                s_rank[mi] = recs[mi]["_s_rank_base"] + cb
            members_sorted = sorted(members, key=lambda idx: float(s_rank[idx]), reverse=True)
            rep = members_sorted[0]
            cluster_objs.append({
                "cluster_id": cid,
                "size": sz,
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
