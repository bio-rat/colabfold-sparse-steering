#!/usr/bin/env python3
"""Zero-Dependency PyTorch Reference Module for Steer v2-Final.

Implements the exact training-free attention-steering and Tweedie coordinate
guidance primitives used in Steer v2-Final so they can be dropped directly into
any PyTorch AF3-class codebase (Boltz-2, Protenix, Chai-1, RoseTTAFold3, AF3):

  - SteerConfig                       : unified mode + dial configuration
  - two_tier_sigma_scale              : 2-tier physical-sigma schedule (mid=8.2, until=2.8 A)
  - detect_cross_chain_anchors_max    : per-residue max-bias anchor detector
  - apply_pair_temp_and_headcap       : top-H/4 peakedness head-cap + pair-bias softening
  - auto_fiedler_hinge_split          : 30-step Fiedler spectral domain bisection + intra-domain guard
  - coord_vdw_and_ll_guidance         : Tweedie P-L vdW + inter-ligand atom/COM repulsion
  - chiral_plane_reflection           : improper-dihedral sign check + analytical plane reflection
  - focal_pae_medoid_cluster          : Kabsch-aligned 3.0 A average-linkage medoid ranker (M1 + B5)

Run `python3 pytorch_steer.py --self-test` for fast CPU verification.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

LOG2E = 1.4426950408889634


@dataclass
class SteerConfig:
    mode: str = "coupled"
    dial: float = 0.5
    where: int = 3  # bitmask: 1=trunk, 2=diffusion, 3=both
    log2_units: bool = False  # False=natural-log nats (PyTorch); True=log2 bits (colabfold-cuda)
    mid_sigma: float = 8.2
    until_sigma: float = 2.8
    head_cap: float = 4.5  # in log2 bits; auto-scaled by 1/LOG2E when log2_units=False
    pl_temp: float = 2.0
    trunk_pl_temp: float = 1.25
    pp_temp: float = 1.8
    ll_temp: float = 1.0
    ll_repel: float = 0.0  # in log2 bits; auto-scaled by 1/LOG2E when log2_units=False
    top_suppress: float = 0.06
    top_cap_mode: bool = True
    clamp_bias: float = 64.0  # in log2 bits; auto-scaled by 1/LOG2E when log2_units=False
    coord_vdw: bool = True
    coord_vdw_k: float = 1.0
    coord_vdw_r: float = 2.35
    coord_ll: bool = False
    coord_ll_k: float = 1.5
    coord_ll_r: float = 3.4
    coord_ll_com_r: float = 4.5
    coord_max_disp: float = 1.0
    chiral_fix: bool = True
    conf_alpha: float = 0.175

    @classmethod
    def from_mode(
        cls,
        mode: str,
        dial: float = 0.5,
        identical_ligs: bool = False,
        log2_units: bool = False,
    ) -> "SteerConfig":
        d = max(0.0, min(1.0, float(dial)))
        if d <= 1e-6:
            return cls(mode=mode, dial=0.0, where=0, log2_units=log2_units,
                       pl_temp=1.0, trunk_pl_temp=1.0, pp_temp=1.0, top_suppress=0.0,
                       coord_vdw=False, coord_ll=False, chiral_fix=False)
        cfg = cls(mode=mode, dial=d, log2_units=log2_units, conf_alpha=0.25 - 0.15 * d)
        if mode == "pocket":
            cfg.where = 2 if d <= 0.35 else 3
            cfg.trunk_pl_temp = 1.0 + 0.6 * d
            cfg.pl_temp, cfg.pp_temp, cfg.top_suppress = 1.0 + 2.4 * d, 1.0, 0.15 * d
        elif mode == "conformation":
            cfg.where = 3
            cfg.trunk_pl_temp, cfg.pl_temp = 1.0, 1.0
            cfg.pp_temp, cfg.top_suppress = 1.0 + 2.5 * d, 0.0
        elif mode == "coupled":
            cfg.where = 3
            cfg.trunk_pl_temp = 1.0 + 0.5 * d
            cfg.pl_temp, cfg.pp_temp, cfg.top_suppress = 1.0 + 2.0 * d, 1.0 + 1.6 * d, 0.12 * d
        elif mode == "multiligand":
            cfg.coord_ll, cfg.coord_ll_k, cfg.ll_repel = True, 1.0 + 1.0 * d, 4.0 + 8.0 * d
            cfg.pp_temp = 1.0
            if identical_ligs:
                cfg.where = 2
                cfg.trunk_pl_temp, cfg.pl_temp, cfg.top_suppress = 1.0, 1.0, 0.0
            else:
                gd = 0.6 * d
                cfg.where = 3
                cfg.trunk_pl_temp = 1.0 + 0.5 * gd
                cfg.pl_temp, cfg.top_suppress = 1.0 + 2.0 * gd, 0.12 * gd
        elif mode == "interface":
            cfg.where = 2 if d <= 0.6 else 3
            cfg.trunk_pl_temp = 1.0 + 0.35 * d if d > 0.6 else 1.0
            cfg.pl_temp, cfg.pp_temp, cfg.top_suppress = 1.0, 1.0 + 1.8 * d, 0.06 + 0.14 * d
        return cfg


def two_tier_sigma_scale(sigma: float, mid: float = 8.2, until: float = 2.8) -> float:
    """Two-tier physical-sigma steering schedule.

    Returns:
      1.0 when sigma > mid          (full steering during macro pose/domain formation)
      0.5 when until < sigma <= mid (50/50 blend with clean native bias)
      0.0 when sigma <= until       (100% unmodified native weights for final refinement)
    """
    if sigma <= until:
        return 0.0
    if sigma <= mid:
        return 0.5
    return 1.0


def detect_cross_chain_anchors_max(
    bias: torch.Tensor,
    role_a: torch.Tensor,
    role_b: torch.Tensor,
    top_frac: float = 0.15,
) -> Tuple[torch.Tensor, float]:
    """Detect the top-`top_frac` sharpest anchor residues in `role_a` via per-residue MAX bias.

    Matches `steerScoreProtResiduesK`: for each token i in `role_a`, score(i) =
    max_{h, j in role_b} max(bias[h, i, j], bias[h, j, i]).

    Args:
        bias   : [H, N, N] pair-bias tensor (float/half/bfloat16)
        role_a : [N] bool mask of candidate anchor tokens (e.g., protein residues)
        role_b : [N] bool mask of partner tokens (e.g., steered ligand or partner chain)
        top_frac: fraction in (0, 1) of highest-scoring `role_a` tokens to flag

    Returns:
        (anchor_mask [N] bool, cap_threshold float)
    """
    N = bias.shape[-1]
    device = bias.device
    anchor_mask = torch.zeros(N, dtype=torch.bool, device=device)
    if top_frac <= 0.0 or not role_a.any() or not role_b.any():
        return anchor_mask, float("inf")

    b_sym = torch.maximum(bias, bias.transpose(-1, -2))  # [H, N, N]
    sub = b_sym[:, role_a][:, :, role_b]                 # [H, Na, Nb]
    scores = sub.amax(dim=(0, 2))                        # [Na]
    k = max(1, int(math.ceil(float(top_frac) * scores.numel())))
    vals, _ = torch.sort(scores, descending=True)
    cap_idx = min(k, scores.numel() - 1)
    cap_val = float(vals[cap_idx].item())
    a_idx = torch.nonzero(role_a, as_tuple=False).squeeze(-1)
    anchor_mask[a_idx[scores >= vals[k - 1]]] = True
    return anchor_mask, cap_val


def apply_pair_temp_and_headcap(
    bias: torch.Tensor,
    mask_pl: Optional[torch.Tensor],
    mask_pp: Optional[torch.Tensor],
    mask_ll: Optional[torch.Tensor],
    cfg: SteerConfig,
    sigma: Optional[float] = None,
    anchor_mask: Optional[torch.Tensor] = None,
    cap_val: Optional[float] = None,
    is_trunk: bool = False,
) -> torch.Tensor:
    """Apply Steer v2-Final temperature scaling, top-H/4 peakedness head-cap, and anchor capping.

    Guarantees bit-exact identity (`return bias`) when `cfg.dial <= 0.0`,
    `two_tier_sigma_scale(sigma) == 0.0`, or `cfg.where` disables the current hook.

    Args:
        bias    : [H, N, N] attention pair-bias tensor (natural-log nats by default;
                  set `cfg.log2_units=True` if pre-multiplied by log2(e))
        mask_pl : [N, N] bool mask for steered protein <-> ligand pairs
        mask_pp : [N, N] bool mask for steered long-range protein <-> protein pairs
        mask_ll : [N, N] bool mask for distinct-chain ligand <-> ligand pairs
        cfg     : SteerConfig
        sigma   : current diffusion noise level in Angstrom (None -> scale=1.0)
        anchor_mask : optional [N] bool mask from `detect_cross_chain_anchors_max`
        cap_val     : optional quantile cap threshold from `detect_cross_chain_anchors_max`
        is_trunk    : True when called from Hook 1 (Pairformer trunk); False for Hook 2 (Diffusion)
    """
    if cfg.dial <= 1e-6:
        return bias
    if is_trunk and (cfg.where & 1) == 0:
        return bias
    if (not is_trunk) and (cfg.where & 2) == 0:
        return bias
    tier = 1.0 if sigma is None else two_tier_sigma_scale(sigma, cfg.mid_sigma, cfg.until_sigma)
    if tier <= 0.0:
        return bias

    unit_scale = 1.0 if cfg.log2_units else (1.0 / LOG2E)
    eff_head_cap = cfg.head_cap * unit_scale
    eff_floor = -8.0 * unit_scale
    eff_clamp = cfg.clamp_bias * unit_scale
    eff_ll_repel = cfg.ll_repel * unit_scale

    H = bias.shape[0]
    steered = bias.to(torch.float32).clone()
    has_pl = mask_pl is not None and bool(mask_pl.any())
    active_mask = mask_pl if has_pl else mask_pp

    # Per-head peakedness kappa_h = max(v) - mean(v) over v > eff_floor; clamp ONLY top H/4 heads
    head_inv_temp = torch.ones(H, dtype=torch.float32, device=bias.device)
    pl_t = cfg.trunk_pl_temp if is_trunk else cfg.pl_temp
    base_temp = pl_t if has_pl else cfg.pp_temp
    min_inv = 1.0 / max(1.0, base_temp)
    if active_mask is not None and active_mask.any() and eff_head_cap > 0.0:
        kappas = torch.zeros(H, dtype=torch.float32, device=bias.device)
        for h in range(H):
            vals = steered[h][active_mask]
            vals = vals[torch.isfinite(vals) & (vals > eff_floor)]
            if vals.numel() > 0:
                kappas[h] = vals.max() - vals.mean()
        k_top = max(1, H // 4)
        top_heads = torch.topk(kappas, k=k_top).indices
        for h in top_heads.tolist():
            kh = float(kappas[h].item())
            if kh > eff_head_cap and kh > 1e-5:
                head_inv_temp[h] = max(min_inv, eff_head_cap / kh)
    elif base_temp > 1.0:
        head_inv_temp.fill_(min_inv)

    if has_pl:
        scale_pl = head_inv_temp[:, None, None]
        steered = torch.where(mask_pl[None], steered * scale_pl, steered)
        if anchor_mask is not None and cap_val is not None:
            hit = mask_pl & (anchor_mask[:, None] | anchor_mask[None, :])
            steered = torch.where(hit[None], torch.clamp(steered, max=cap_val), steered)

    if mask_pp is not None and mask_pp.any():
        scale_pp = (
            head_inv_temp[:, None, None]
            if not has_pl
            else torch.full((H, 1, 1), 1.0 / max(1.0, cfg.pp_temp), device=bias.device)
        )
        steered = torch.where(mask_pp[None], steered * scale_pp, steered)
        if anchor_mask is not None and cap_val is not None and not has_pl:
            hit = mask_pp & (anchor_mask[:, None] | anchor_mask[None, :])
            steered = torch.where(hit[None], torch.clamp(steered, max=cap_val), steered)

    if mask_ll is not None and mask_ll.any():
        ll_val = steered * (1.0 / max(1.0, cfg.ll_temp)) - eff_ll_repel
        steered = torch.where(mask_ll[None], ll_val, steered)

    steered = torch.clamp(steered, -eff_clamp, eff_clamp)
    if tier < 1.0:
        steered = tier * steered + (1.0 - tier) * bias.to(torch.float32)
    return steered.to(bias.dtype)


def auto_fiedler_hinge_split(
    contacts: torch.Tensor,
    chain_ids: torch.Tensor,
    res_idx: torch.Tensor,
    n_iters: int = 30,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pass-0 Fiedler spectral bisection for automatic multi-domain hinge detection.

    Matches `steer_auto_hinge_from_contacts`:
      1. Symmetrize contact map + add +1.0 backbone continuity on |res_i - res_j| == 1.
      2. 30-step orthogonalized power iteration on M = (d_max*I - D) + W.
      3. Partition at 0.0 (fallback to median if either domain < 10% of tokens).
      4. Build intra-domain guard protecting same-chain pairs in the same domain
         with |res_i - res_j| < 64 or contact_prob > 0.20.

    Returns:
        (domain_a_mask [N] bool, intra_domain_guard [N, N] bool)
    """
    N = contacts.shape[0]
    device = contacts.device
    W = 0.5 * (contacts.to(torch.float32) + contacts.to(torch.float32).T)
    W.fill_diagonal_(0.0)
    same_chain = chain_ids[:, None] == chain_ids[None, :]
    sep = (res_idx[:, None] - res_idx[None, :]).abs()
    W = W + (same_chain & (sep == 1)).to(torch.float32)
    W = torch.where(W > 1e-4, W, torch.zeros_like(W))

    deg = W.sum(dim=1)
    d_max = float(deg.max().item()) + 1.0
    vec = torch.arange(N, dtype=torch.float32, device=device) - 0.5 * (N - 1)
    vec = vec - vec.mean()
    vec = vec / (vec.norm() + 1e-12)

    for _ in range(n_iters):
        nxt = (d_max - deg) * vec + W @ vec
        nxt = nxt - nxt.mean()
        vec = nxt / (nxt.norm() + 1e-12)

    cut = 0.0
    dom_a = vec < cut
    n_a = int(dom_a.sum().item())
    if n_a < N // 10 or n_a > N - N // 10:
        cut = float(torch.median(vec).item())
        dom_a = vec < cut

    same_dom = dom_a[:, None] == dom_a[None, :]
    sym_c = 0.5 * (contacts.to(torch.float32) + contacts.to(torch.float32).T)
    intra_guard = same_chain & same_dom & ((sep < 64) | (sym_c > 0.20))
    return dom_a, intra_guard


def coord_vdw_and_ll_guidance(
    coords: torch.Tensor,
    lig_idx: torch.Tensor,
    lig_chain: torch.Tensor,
    prot_idx: torch.Tensor,
    k_vdw: float = 1.0,
    r_vdw: float = 2.35,
    k_ll: float = 1.5,
    r_ll: float = 3.4,
    r_com: float = 4.5,
    max_disp: float = 1.0,
) -> torch.Tensor:
    """Direct 3D Tweedie coordinate guidance: soft P-L vdW + inter-ligand atom & COM repulsion.

    Args:
        coords    : [A, 3] denoised heavy-atom coordinates (Angstrom)
        lig_idx   : [L] int indices of steered ligand heavy atoms
        lig_chain : [L] int chain IDs for each ligand atom
        prot_idx  : [P] int indices of protein/cofactor heavy atoms
    """
    out = coords.to(torch.float32).clone()
    force = torch.zeros_like(out)

    # 1. Soft P-L vdW steric repulsion (0.7 ligand / 0.3 protein split)
    if k_vdw > 0.0 and lig_idx.numel() > 0 and prot_idx.numel() > 0:
        diff = out[lig_idx][:, None, :] - out[prot_idx][None, :, :]  # [L, P, 3]
        d2 = (diff * diff).sum(dim=-1)
        hit = d2 < (r_vdw * r_vdw)
        if hit.any():
            dist = torch.sqrt(d2 + 1e-8)
            mag = torch.where(hit, k_vdw * (r_vdw - dist) / dist, torch.zeros_like(dist))
            g = mag[..., None] * diff
            force.index_add_(0, lig_idx, 0.7 * g.sum(dim=1))
            force.index_add_(0, prot_idx, -0.3 * g.sum(dim=0))

    # 2. Pairwise inter-ligand heavy-atom + asymmetric COM repulsion
    if k_ll > 0.0 and lig_idx.numel() > 1:
        diff_ll = out[lig_idx][:, None, :] - out[lig_idx][None, :, :]  # [L, L, 3]
        diff_chain = lig_chain[:, None] != lig_chain[None, :]
        d2_ll = (diff_ll * diff_ll).sum(dim=-1)
        hit_ll = diff_chain & (d2_ll < (r_ll * r_ll))
        if hit_ll.any():
            dist_ll = torch.sqrt(d2_ll + 1e-8)
            mag_ll = torch.where(hit_ll, k_ll * (r_ll - dist_ll) / dist_ll, torch.zeros_like(dist_ll))
            force.index_add_(0, lig_idx, (mag_ll[..., None] * diff_ll).sum(dim=1))

        uniq_chains = torch.unique(lig_chain, sorted=True)
        if uniq_chains.numel() >= 2:
            coms = [out[lig_idx[lig_chain == c]].mean(dim=0) for c in uniq_chains]
            for c1 in range(len(uniq_chains)):
                for c2 in range(c1 + 1, len(uniq_chains)):
                    dv = coms[c1] - coms[c2]
                    dist_c = float(dv.norm().item())
                    if dist_c < r_com:
                        if dist_c < 1e-3:
                            ang = 1.6180339 * (c1 * 3 + c2)
                            dv = torch.tensor([math.cos(ang), math.sin(ang), 0.25],
                                              dtype=torch.float32, device=out.device)
                            dist_c = float(dv.norm().item())
                        mag_c = k_ll * (r_com - dist_c) / dist_c
                        w1, w2 = (0.15, 0.85) if c1 == 0 else (0.50, 0.50)
                        idx1 = lig_idx[lig_chain == uniq_chains[c1]]
                        idx2 = lig_idx[lig_chain == uniq_chains[c2]]
                        force[idx1] += w1 * mag_c * dv
                        force[idx2] -= w2 * mag_c * dv

    norms = force.norm(dim=-1, keepdim=True)
    scale = torch.where(norms > max_disp, max_disp / (norms + 1e-6), torch.ones_like(norms))
    return (out + force * scale).to(coords.dtype)


def _improper_dihedral(q0: torch.Tensor, q1: torch.Tensor, q2: torch.Tensor, q3: torch.Tensor) -> torch.Tensor:
    b0, b1, b2 = q0 - q1, q2 - q1, q3 - q2
    b1u = b1 / (b1.norm() + 1e-12)
    v = b0 - torch.dot(b0, b1u) * b1u
    w = b2 - torch.dot(b2, b1u) * b1u
    cr = torch.linalg.cross(b1u, v)
    return torch.atan2(torch.dot(cr, w) + 1e-12, torch.dot(v, w) + 1e-12)


def chiral_plane_reflection(
    coords: torch.Tensor,
    centers: Sequence[Tuple[int, int, int, int]],
    ideal_angles: Sequence[float],
    reflect_corners: Sequence[int],
) -> torch.Tensor:
    """Analytical plane reflection for inverted tetrahedral chiral centers (`steerChiralReflectK`)."""
    out = coords.to(torch.float32).clone()
    two_pi = 2.0 * math.pi
    for c4, ideal, rc in zip(centers, ideal_angles, reflect_corners):
        if abs(ideal) < 1e-6:
            continue
        val = float(_improper_dihedral(out[c4[0]], out[c4[1]], out[c4[2]], out[c4[3]]).item())
        err = ((val - ideal + math.pi) % two_pi) - math.pi
        if val * ideal < 0.0 and abs(err) > 0.8:
            p_atom = c4[rc]
            pl = [c4[k] for k in range(4) if k != rc]
            a = out[pl[0]]
            n = torch.linalg.cross(out[pl[1]] - a, out[pl[2]] - a)
            n2 = float(torch.dot(n, n).item())
            if n2 > 1e-8:
                proj = 2.0 * torch.dot(out[p_atom] - a, n) / n2
                out[p_atom] = out[p_atom] - proj * n
    return out.to(coords.dtype)


def _kabsch_align(P: torch.Tensor, Q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cP, cQ = P.mean(dim=0), Q.mean(dim=0)
    U, _, Vt = torch.linalg.svd((P - cP).T @ (Q - cQ))
    d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag(torch.tensor([1.0, 1.0, -1.0 if d < 0 else 1.0], dtype=P.dtype, device=P.device))
    R = U @ D @ Vt
    t = cQ - cP @ R
    return R, t


def focal_pae_medoid_cluster(
    records: List[Dict[str, Any]],
    rmsd_thresh: float = 3.0,
) -> Dict[str, Any]:
    """Clash-aware focal-pAE 3.0 A average-linkage medoid clusterer outputting M1 + B5.

    Each record expects:
      - `id`: str
      - `anchor_ca`: Tensor [M, 3]
      - `focal_xyz`: Tensor [K, 3]
      - `iptm_focal`, `pae_min_focal`, `ptm`: floats
      - `n_clash_2a`: int, `poly_clash`: bool
    """
    n = len(records)
    if n == 0:
        return {"M1": None, "B5": [], "clusters": []}

    scored: List[Dict[str, Any]] = []
    for r in records:
        s_focal = (
            0.55 * float(r["iptm_focal"])
            + 0.25 * (1.0 - min(31.75, float(r["pae_min_focal"])) / 31.75)
            + 0.20 * float(r["ptm"])
            - 2.0 * int(r.get("n_clash_2a", 0))
            - (100.0 if r.get("poly_clash", False) else 0.0)
        )
        scored.append({**r, "s_focal": round(s_focal, 5)})

    dist = torch.zeros((n, n), dtype=torch.float32)
    for i in range(n):
        Ai, Fi = scored[i]["anchor_ca"].to(torch.float32), scored[i]["focal_xyz"].to(torch.float32)
        for j in range(i + 1, n):
            Aj, Fj = scored[j]["anchor_ca"].to(torch.float32), scored[j]["focal_xyz"].to(torch.float32)
            R, t = _kabsch_align(Ai, Aj)
            rmsd = float(torch.sqrt(((Fi @ R + t - Fj) ** 2).sum(dim=-1).mean()).item())
            dist[i, j] = dist[j, i] = rmsd

    clusters: List[List[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_d, best_pair = 1e18, (-1, -1)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = float(dist[clusters[a]][:, clusters[b]].mean().item())
                if d < best_d:
                    best_d, best_pair = d, (a, b)
        if best_d > rmsd_thresh:
            break
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)

    cluster_objs = []
    for cid, members in enumerate(clusters):
        members.sort(key=lambda idx: scored[idx]["s_focal"], reverse=True)
        c_size = len(members)
        for idx in members:
            scored[idx]["cluster_id"] = cid
            scored[idx]["s_m1"] = round(scored[idx]["s_focal"] + 0.02 * math.log(1.0 + c_size), 5)
        cluster_objs.append({"cluster_id": cid, "size": c_size, "medoid_id": scored[members[0]]["id"],
                             "medoid_s_focal": scored[members[0]]["s_focal"],
                             "members": [scored[m]["id"] for m in members]})
    cluster_objs.sort(key=lambda c: c["medoid_s_focal"], reverse=True)

    clash_free = [r for r in scored if r.get("n_clash_2a", 0) == 0 and not r.get("poly_clash", False)]
    m1 = max(clash_free if clash_free else scored, key=lambda r: r["s_m1"])
    b5 = []
    for c in cluster_objs[:5]:
        c_m = [r for r in scored if r["cluster_id"] == c["cluster_id"]]
        cf_m = [r for r in c_m if r.get("n_clash_2a", 0) == 0 and not r.get("poly_clash", False)]
        b5.append(max(cf_m if cf_m else c_m, key=lambda r: r["s_focal"])["id"])

    return {"M1": m1["id"], "B5": b5, "clusters": cluster_objs}


def run_self_test() -> None:
    torch.manual_seed(0)

    # 1. Bit-exact dial=0.0 identity + 2-tier sigma schedule
    assert two_tier_sigma_scale(12.0) == 1.0
    assert two_tier_sigma_scale(8.2) == 0.5
    assert two_tier_sigma_scale(5.0) == 0.5
    assert two_tier_sigma_scale(2.8) == 0.0
    assert two_tier_sigma_scale(0.5) == 0.0

    bias = torch.randn(16, 20, 20)
    role_p = torch.arange(20) < 16
    role_l = ~role_p
    mask_pl = (role_p[:, None] & role_l[None, :]) | (role_l[:, None] & role_p[None, :])
    cfg0 = SteerConfig.from_mode("pocket", dial=0.0)
    out0 = apply_pair_temp_and_headcap(bias, mask_pl, None, None, cfg0, sigma=12.0)
    assert torch.equal(out0, bias), "dial=0.0 must be bit-exact identity"
    out_late = apply_pair_temp_and_headcap(bias, mask_pl, None, None, SteerConfig.from_mode("pocket", 0.5), sigma=2.0)
    assert torch.equal(out_late, bias), "sigma <= until_sigma must be bit-exact identity"

    # 2. Cross-chain max anchor detection + top-H/4 head-cap (ln nats vs log2 bits + trunk parity)
    bias_spike = torch.zeros(16, 20, 20)
    bias_spike[0, 3, 17] = 10.0
    bias_spike[1, 3, 18] = 9.0
    anc, cap = detect_cross_chain_anchors_max(bias_spike, role_p, role_l, top_frac=0.15)
    assert bool(anc[3].item()), "residue 3 must be flagged as top anchor"
    cfg_nat = SteerConfig.from_mode("pocket", 0.5, log2_units=False)
    cfg_log2 = SteerConfig.from_mode("pocket", 0.5, log2_units=True)
    steered_nat = apply_pair_temp_and_headcap(bias_spike, mask_pl, None, None, cfg_nat, sigma=12.0)
    steered_log2 = apply_pair_temp_and_headcap(bias_spike * LOG2E, mask_pl, None, None, cfg_log2, sigma=12.0)
    assert torch.allclose(steered_nat * LOG2E, steered_log2, atol=1e-4), "ln nats and log2 bits scaling must match"
    assert float(steered_nat[0, 3, 17].item()) < 5.0, "top head spike should be capped"
    # Trunk parity: pocket d=0.3 -> where=2 (trunk untouched); pocket d=0.5 -> gentle trunk_pl_temp=1.30
    out_trunk_skip = apply_pair_temp_and_headcap(
        bias_spike, mask_pl, None, None, SteerConfig.from_mode("pocket", 0.3), sigma=12.0, is_trunk=True
    )
    assert torch.equal(out_trunk_skip, bias_spike), "pocket d<=0.35 must skip trunk (where=2)"
    out_trunk_mid = apply_pair_temp_and_headcap(
        bias_spike, mask_pl, None, None, cfg_nat, sigma=12.0, is_trunk=True
    )
    assert float(out_trunk_mid[0, 3, 17].item()) > float(steered_nat[0, 3, 17].item()), "trunk_pl_temp must be gentler than diffusion pl_temp"

    # 3. Fiedler spectral bisection on 2-domain toy contact map
    N = 40
    contacts = torch.zeros(N, N)
    contacts[:20, :20] = 0.8
    contacts[20:, 20:] = 0.8
    contacts.fill_diagonal_(0.0)
    dom_a, guard = auto_fiedler_hinge_split(contacts, torch.zeros(N, dtype=torch.long), torch.arange(N))
    assert dom_a[:20].all() != dom_a[20:].all(), "Fiedler split must separate the two domains"
    assert bool(guard[0, 10].item()) and not bool(guard[0, 30].item()), "intra-domain guard mismatch"

    # 4. Tweedie coordinate guidance (vdW + inter-ligand COM)
    xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    guided = coord_vdw_and_ll_guidance(xyz, torch.tensor([1, 2]), torch.tensor([1, 2]), torch.tensor([0]))
    assert float((guided[1] - guided[2]).norm().item()) > 0.1, "identical-copy COM overlap must separate"
    assert float((guided[1] - guided[0]).norm().item()) > 1.0, "P-L vdW clash must push apart"

    # 5. Chiral plane reflection restores inverted tetrahedron sign
    tet = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float32)
    ideal = float(_improper_dihedral(tet[0], tet[1], tet[2], torch.tensor([0.0, 0.0, 1.0])).item())
    fixed = chiral_plane_reflection(tet, [(0, 1, 2, 3)], [ideal], [3])
    assert float(fixed[3, 2].item()) > 0.5, "chiral reflection must invert z < 0 to z > 0"

    # 6. Clash-aware focal-pAE medoid clustering (M1 + B5)
    anchor = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    recs = [
        {"id": "clash_decoy", "anchor_ca": anchor, "focal_xyz": anchor + 1.0, "iptm_focal": 0.95, "pae_min_focal": 1.0, "ptm": 0.9, "n_clash_2a": 3, "poly_clash": False},
        {"id": "poseA_1", "anchor_ca": anchor, "focal_xyz": anchor + 2.0, "iptm_focal": 0.85, "pae_min_focal": 2.0, "ptm": 0.88, "n_clash_2a": 0, "poly_clash": False},
        {"id": "poseA_2", "anchor_ca": anchor, "focal_xyz": anchor + 2.2, "iptm_focal": 0.82, "pae_min_focal": 2.4, "ptm": 0.87, "n_clash_2a": 0, "poly_clash": False},
        {"id": "poseB_1", "anchor_ca": anchor, "focal_xyz": anchor + 10.0, "iptm_focal": 0.80, "pae_min_focal": 3.0, "ptm": 0.86, "n_clash_2a": 0, "poly_clash": False},
    ]
    res = focal_pae_medoid_cluster(recs, rmsd_thresh=3.0)
    assert res["M1"] == "poseA_1", f"expected poseA_1 as M1, got {res['M1']}"
    assert "poseA_1" in res["B5"] and "poseB_1" in res["B5"], f"B5 must cover distinct clusters: {res['B5']}"
    print("[pytorch_steer --self-test] ALL 6 CHECKS PASSED (bit-exact dial=0, head-cap, Fiedler, vdW/LL, chiral, M1/B5).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Steer v2-Final PyTorch Reference Module")
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU unit tests")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        ap.print_help()
