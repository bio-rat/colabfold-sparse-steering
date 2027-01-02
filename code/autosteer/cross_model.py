"""Multi-model backend probing, external prediction import & cross-model consensus.

Supports pooling predictions from heterogeneous biomolecular folding engines
(OpenBind-0, OpenFold3, Boltz-2, Protenix-2, ESMFold2, RoseTTAFold3, Chai-1,
IntelliFold2) in either mmCIF or PDB format, scoring them into canonical
`autosteer` records, detecting multi-model consensus basins, and exporting
orthogonal alternate-model basins as unbiased `self_refine` seed hypotheses.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .geometry import (
    average_linkage_clusters,
    compute_focal_rg,
    contact_jaccard,
    focal_rmsd_between,
    kabsch_transform,
)
from .physics_metrics import (
    extract_contacts_from_atoms,
    parse_atoms_any,
    score_interface_physics,
)
from .ranker import is_clash_free

# Canonical registry of supported biomolecular co-folding engines
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "openbind0": {
        "display_name": "OpenBind-0",
        "family": "openbind_pairformer",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "af3_json",
        "executables": ("cf-af3-sp",),
        "steering_preset": {"peak": 3.0, "scout_recycles": 2, "refine_recycles": 32},
    },
    "af3": {
        "display_name": "AlphaFold 3",
        "family": "af3_pairformer",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "af3_json",
        "executables": ("cf-af3-sp", "af3"),
        "steering_preset": {"peak": 3.0, "scout_recycles": 2, "refine_recycles": 32},
    },
    "openfold3": {
        "display_name": "OpenFold3",
        "family": "openfold_pairformer",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "af3_json",
        "executables": ("openfold3", "run_openfold"),
        "steering_preset": {"peak": 3.0, "scout_recycles": 2, "refine_recycles": 16},
    },
    "boltz2": {
        "display_name": "Boltz-2",
        "family": "boltz_pairformer",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "boltz_npz",
        "executables": ("boltz",),
        "steering_preset": {"peak": 2.5, "scout_recycles": 3, "refine_recycles": 10},
    },
    "protenix2": {
        "display_name": "Protenix-2",
        "family": "protenix_pairformer",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "af3_json",
        "executables": ("protenix",),
        "steering_preset": {"peak": 3.0, "scout_recycles": 2, "refine_recycles": 10},
    },
    "esmfold2": {
        "display_name": "ESMFold2",
        "family": "esm_plm_fold",
        "uses_msa": False,
        "pairformer_hook": False,
        "default_recycles": 4,
        "confidence_format": "pdb_bfactor",
        "executables": ("esmfold", "esm-fold"),
        "steering_preset": {"peak": 0.0, "scout_recycles": 4, "refine_recycles": 4},
    },
    "rosettafold3": {
        "display_name": "RoseTTAFold3",
        "family": "rosettafold_allatom",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "af3_json",
        "executables": ("rf3", "rosettafold3"),
        "steering_preset": {"peak": 2.5, "scout_recycles": 2, "refine_recycles": 10},
    },
    "chai1": {
        "display_name": "Chai-1",
        "family": "chai_pairformer",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "chai_npz",
        "executables": ("chai", "chai-lab"),
        "steering_preset": {"peak": 2.5, "scout_recycles": 2, "refine_recycles": 10},
    },
    "intellifold2": {
        "display_name": "IntelliFold2",
        "family": "intellifold_pairformer",
        "uses_msa": True,
        "pairformer_hook": True,
        "default_recycles": 10,
        "confidence_format": "af3_json",
        "executables": ("intellifold", "intellifold2"),
        "steering_preset": {"peak": 3.0, "scout_recycles": 2, "refine_recycles": 10},
    },
}

_PROBE_EXECS: Tuple[str, ...] = ("cf-af3-sp", "af3", "boltz", "protenix", "openfold3", "chai")
_STRUCTURE_SUFFIXES: Set[str] = {".cif", ".mmcif", ".pdb", ".ent"}


def probe_models(binary_hint: str = "", bundle_root: str = "") -> Dict[str, Any]:
    """Deterministically probe available folding backends on CPU without launching GPUs."""
    env_bin = os.environ.get("CF_AF3_BIN", "").strip()
    env_bundle = os.environ.get("CF_AF3_BUNDLE", "").strip()

    detected_binaries: Dict[str, str] = {}
    for exe in _PROBE_EXECS:
        found = shutil.which(exe)
        if found:
            detected_binaries[exe] = found

    for hint in (binary_hint.strip(), env_bin):
        if hint:
            hp = Path(hint).expanduser()
            if hp.is_file() and os.access(hp, os.X_OK):
                detected_binaries[hp.name] = str(hp)
            else:
                which_h = shutil.which(hint)
                if which_h:
                    detected_binaries[Path(which_h).name] = which_h

    # Discover local bundle directories (never hardcoding user/cluster paths)
    detected_bundles: List[str] = []
    search_roots: List[Path] = []
    if bundle_root.strip():
        search_roots.append(Path(bundle_root).expanduser())
    if env_bundle:
        ep = Path(env_bundle).expanduser()
        if ep.exists():
            detected_bundles.append(str(ep))
            search_roots.append(ep.parent)
    default_cache = Path.home() / ".cache" / "localfold"
    if default_cache.exists():
        search_roots.append(default_cache)

    seen_bundles: Set[str] = set(detected_bundles)
    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue
        for cand in sorted(root.glob("af3am-*")):
            if cand.is_dir():
                cs = str(cand)
                if cs not in seen_bundles:
                    seen_bundles.add(cs)
                    detected_bundles.append(cs)

    # Map detected executables & `af3am-<model>` bundles back to MODEL_REGISTRY keys
    bundle_by_model: Dict[str, str] = {}
    bundle_alias = {
        "openbind0": "openbind0",
        "af3": "af3",
        "alphafold3": "af3",
        "openfold3": "openfold3",
        "boltz2": "boltz2",
        "boltz": "boltz2",
        "protenix2": "protenix2",
        "protenix": "protenix2",
        "esmfold2": "esmfold2",
        "rosettafold3": "rosettafold3",
        "rf3": "rosettafold3",
        "chai1": "chai1",
        "chai": "chai1",
        "intellifold2": "intellifold2",
    }
    for bpath in detected_bundles:
        bname = Path(bpath).name.lower()
        suffix = bname[6:] if bname.startswith("af3am-") else bname
        for alias, mkey in bundle_alias.items():
            if suffix == alias or suffix.startswith(alias + "-") or suffix.startswith(alias + "_"):
                bundle_by_model.setdefault(mkey, bpath)
                break

    has_unified_engine = "cf-af3-sp" in detected_binaries
    available_models: List[str] = []
    for mkey, meta in MODEL_REGISTRY.items():
        exes = meta.get("executables", ())
        has_exe = any(e in detected_binaries for e in exes)
        has_bundle = mkey in bundle_by_model
        if mkey == "openbind0" and (has_exe or bool(detected_bundles)):
            available_models.append(mkey)
        elif has_bundle and (has_unified_engine or has_exe or bool(env_bundle) or bool(bundle_root.strip())):
            available_models.append(mkey)
        elif has_exe and mkey != "af3":
            available_models.append(mkey)
        elif mkey == "af3" and ("af3" in detected_binaries or has_bundle):
            available_models.append(mkey)

    return {
        "available_models": available_models,
        "detected_binaries": detected_binaries,
        "detected_bundles": detected_bundles,
        "bundle_by_model": bundle_by_model,
        "env": {
            "CF_AF3_BIN": env_bin,
            "CF_AF3_BUNDLE": env_bundle,
        },
        "registry": MODEL_REGISTRY,
    }


def parse_structure_atoms_any(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Parse heavy atoms from either mmCIF (`.cif`/`.mmcif`) or PDB (`.pdb`/`.ent`)."""
    return parse_atoms_any(path)


def _load_external_summary(struct_path: Path) -> Dict[str, Any]:
    """Load AF3 `*_summary_confidences.json` or Boltz-2 `confidence_*.json` if present."""
    stem = struct_path.stem
    parent = struct_path.parent
    for cand in (
        parent / f"{stem}_summary_confidences.json",
        parent / f"confidence_{stem}.json",
        parent / f"{stem}_confidence.json",
    ):
        if cand.exists():
            try:
                data = json.loads(cand.read_text())
                if isinstance(data, dict):
                    return data
            except Exception:
                continue
    return {}


def _discover_structure_files(
    pred_dir_or_files: Union[str, Path, Sequence[Union[str, Path]]],
) -> List[Path]:
    if isinstance(pred_dir_or_files, (str, Path)):
        p = Path(pred_dir_or_files)
        if p.is_file():
            return [p] if p.suffix.lower() in _STRUCTURE_SUFFIXES else []
        if p.is_dir():
            found = [
                f
                for f in sorted(p.rglob("*"))
                if f.is_file()
                and not f.name.startswith(".")
                and f.suffix.lower() in _STRUCTURE_SUFFIXES
            ]
            return found
        return []
    out: List[Path] = []
    for item in pred_dir_or_files:
        p = Path(item)
        if p.is_file() and p.suffix.lower() in _STRUCTURE_SUFFIXES:
            out.append(p)
        elif p.is_dir():
            out.extend(_discover_structure_files(p))
    return sorted(dict.fromkeys(out))


def import_external_predictions(
    pred_dir_or_files: Union[str, Path, Sequence[Union[str, Path]]],
    onto: Dict[str, Any],
    model_name: str = "external",
    chain_comp: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Import external `.cif`/`.pdb` predictions into canonical `autosteer` scored records."""
    files = _discover_structure_files(pred_dir_or_files)
    if not files:
        return []

    focal_chains = list(onto.get("focal_chains") or [])
    partner_chains = list(onto.get("partner_chains") or [])
    if not focal_chains:
        focal_chains = [p["id"] for p in onto.get("polymers", [])]
    is_conf = len(partner_chains) == 0

    records: List[Dict[str, Any]] = []
    for fp in files:
        atoms = parse_structure_atoms_any(fp)
        if not atoms:
            continue
        phys = score_interface_physics(fp, onto, chain_comp=chain_comp)
        conf = _load_external_summary(fp)

        # Normalize B-factor pLDDT scale to [0, 100]
        bs = np.array([float(a.get("b", 0.0)) for a in atoms], dtype=np.float64)
        if bs.size > 0 and float(np.max(bs)) <= 1.0 and float(np.max(bs)) > 0.0:
            bs = bs * 100.0
            for k, a in enumerate(atoms):
                a["b"] = float(bs[k])
        mean_plddt_atoms = float(np.mean(bs)) if bs.size > 0 else 0.0

        ch_nheavy: Dict[str, int] = {}
        ch_plddt_sum: Dict[str, float] = {}
        for k, a in enumerate(atoms):
            c = a["chain"]
            ch_nheavy[c] = ch_nheavy.get(c, 0) + 1
            ch_plddt_sum[c] = ch_plddt_sum.get(c, 0.0) + float(bs[k])

        focal_plddt_vals = [
            ch_plddt_sum[fc] / ch_nheavy[fc]
            for fc in focal_chains
            if ch_nheavy.get(fc, 0) > 0
        ]
        plddt_focal = float(np.mean(focal_plddt_vals)) if focal_plddt_vals else mean_plddt_atoms

        # Extract confidence values from AF3 summary JSON, Boltz-2 JSON, or physics fallback
        mean_plddt = float(conf.get("mean_plddt", 0.0) or 0.0)
        if mean_plddt <= 0.0:
            c_pld = conf.get("complex_plddt")
            if c_pld is not None:
                mean_plddt = float(c_pld) * 100.0 if float(c_pld) <= 1.0 else float(c_pld)
            else:
                mean_plddt = mean_plddt_atoms

        ptm = float(conf.get("ptm", 0.0) or 0.0)
        if ptm <= 0.0:
            ptm = float(np.clip(mean_plddt / 100.0, 0.0, 1.0))

        iptm_global = float(conf.get("iptm", 0.0) or 0.0)
        if iptm_global <= 0.0:
            # Fallback to Boltz ligand/protein ipTM or physics ipSAE/pDockQ
            alt_ip = float(conf.get("ligand_iptm", 0.0) or conf.get("protein_iptm", 0.0) or 0.0)
            if alt_ip > 0.0:
                iptm_global = alt_ip
            elif not is_conf:
                iptm_global = float(max(phys.get("ipsae", 0.0), phys.get("pdockq", 0.0), phys.get("ilis", 0.0)))
            else:
                iptm_global = ptm

        has_clash = 1.0 if (
            float(conf.get("has_clash", 0.0) or 0.0) > 0.5
            or not bool(phys.get("geometry_valid", True))
        ) else 0.0
        n_clash_eff = int(phys.get("n_bb_clash_21a", 0))
        if n_clash_eff == 0 and onto.get("steered_ligs"):
            n_clash_eff = int(phys.get("n_severe_overlap_15a", 0))
        poly_clash = bool(phys.get("n_bb_clash_21a", 0) > 0 or float(conf.get("has_clash", 0.0) or 0.0) > 0.5)

        raw_rank = conf.get("ranking_score")
        if raw_rank is None:
            raw_rank = conf.get("confidence_score")
        if raw_rank is not None:
            ranking_score = float(raw_rank)
        else:
            frac_dis = float(conf.get("fraction_disordered", 0.0) or 0.0)
            ranking_score = 0.8 * iptm_global + 0.2 * ptm + 0.5 * frac_dis - 100.0 * has_clash
        native_conf = ranking_score + 100.0 * has_clash

        # Focal ipTM & PAE_min
        chain_ids = [str(c) for c in (conf.get("chain_ids") or onto.get("chain_order") or [])]
        c2i = {c: i for i, c in enumerate(chain_ids)}
        cp_ip = conf.get("chain_pair_iptm") or []
        cp_pae = conf.get("chain_pair_pae_min") or []
        cmap = chain_comp or {
            **{c: 0 for c in partner_chains},
            **{c: 1 for c in focal_chains},
        }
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
            if is_conf:
                pae_min_focal = 15.0
                focal_conf = native_conf
                pae_term = 0.0
            else:
                phys_best = max(float(phys.get("ipsae", 0.0)), float(phys.get("pdockq", 0.0)))
                pae_min_focal = float(max(0.5, 15.0 * (1.0 - phys_best)))
                focal_conf = max(iptm_focal, phys_best)
                pae_term = min(pae_min_focal, 10.0)

        conf_score = 0.30 * focal_conf + 0.70 * native_conf - 0.002 * pae_term
        s_focal = (
            conf_score
            - 100.0 * has_clash
            - 0.05 * float(n_clash_eff)
            - (100.0 if poly_clash else 0.0)
        )

        # Canonical geometry maps matching `ranker.score_model_record`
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
                ch_core = [a["xyz"] for a in ch_all if float(a.get("b", 0.0)) >= 50.0]
                out_pts.extend(ch_core if len(ch_core) >= 5 else [a["xyz"] for a in ch_all])
            return np.array(out_pts, dtype=np.float64) if out_pts else np.empty((0, 3), dtype=np.float64)

        anchor_chains_eff = partner_chains or focal_chains
        anchor_ca_map = {
            (a["chain"], a["seq"]): (a["xyz"], float(a.get("b", 0.0)))
            for ch in anchor_chains_eff
            for a in _chain_bb(ch)
        }
        anchor_ca = _folded_ca(anchor_chains_eff)
        if onto.get("steered_ligs"):
            focal_ca_map = None
            focal_xyz = np.array(
                [a["xyz"] for a in atoms if a["chain"] in set(focal_chains)],
                dtype=np.float64,
            )
        else:
            focal_ca_map = {
                (a["chain"], a["seq"]): (a["xyz"], float(a.get("b", 0.0)))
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

        records.append({
            "cif": str(fp),
            "trunk_id": f"xmodel_{model_name}_{fp.stem}",
            "model_source": model_name,
            "arm_tag": f"xmodel_{model_name}",
            "is_conv": True,
            "has_clash": has_clash,
            "poly_clash": poly_clash,
            "n_clash_2a": int(phys.get("n_heavy_clash_2a", 0)),
            "n_clash_eff": int(n_clash_eff),
            "c45": int(phys.get("n_contacts_45a", 0)),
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
            "ipsae": float(phys.get("ipsae", 0.0)),
            "ipsae_min": float(phys.get("ipsae_min", 0.0)),
            "lis": float(phys.get("lis", 0.0)),
            "ilis": float(phys.get("ilis", 0.0)),
            "pdockq": float(phys.get("pdockq", 0.0)),
            "pdockq2": float(phys.get("pdockq2", 0.0)),
            "pae_source": phys.get("pae_source", "none"),
            "pb_lite_valid": bool(phys.get("pb_lite_valid", True)),
            "geometry_valid": bool(phys.get("geometry_valid", True)),
            "physics_flags": list(phys.get("flags", [])),
            "_anchor_ca": anchor_ca,
            "_anchor_ca_map": anchor_ca_map,
            "_focal_xyz": focal_xyz,
            "_focal_ca_map": focal_ca_map,
        })

    return records


def _rec_sort_key(r: Dict[str, Any]) -> Tuple[float, float, float]:
    return (
        float(r.get("conf_score", r.get("s_focal", 0.0))),
        float(r.get("ipsae", 0.0)),
        float(r.get("pdockq", 0.0)),
    )


def _orthogonal_geom_score(r: Dict[str, Any], is_conf: bool = False, has_ligand: bool = False) -> float:
    """3D-geometry + PAE-aware score for ranking orthogonal external-model seed hypotheses.

    - Polymer-polymer interfaces: blends 3D `pDockQ/pDockQ2` (0.35), `ipSAE` (0.40), and `conf_score` (0.25)
      so high-ipTM flat decoys never shadow tightly packed physical faces.
    - Small-molecule / ternary molecular-glue ligands: blends `ipSAE` (0.45), `conf_score` (0.35),
      and `pocket_enclosure` (0.20), avoiding protein CB-CB pDockQ distortion on ligand pockets.
    """
    conf_c = float(np.clip(float(r.get("conf_score", r.get("s_focal", 0.0)) or 0.0), 0.0, 1.0))
    if is_conf:
        return conf_c
    pdq = max(float(r.get("pdockq", 0.0) or 0.0), float(r.get("pdockq2", 0.0) or 0.0))
    ips = float(r.get("ipsae", 0.0) or 0.0)
    if has_ligand:
        encl = max(float(r.get("pocket_enclosure", 0.0) or 0.0), pdq)
        return 0.45 * ips + 0.35 * conf_c + 0.20 * encl
    return 0.35 * pdq + 0.40 * ips + 0.25 * conf_c


def _single_partner_focal_rmsd(
    r1: Dict[str, Any],
    r2: Dict[str, Any],
    partner_chain: str,
) -> float:
    """Domain-local focal RMSD after superimposing strictly on a single partner subunit `partner_chain`."""
    am1 = r1.get("_anchor_ca_map")
    am2 = r2.get("_anchor_ca_map")
    if not isinstance(am1, dict) or not isinstance(am2, dict):
        return 99.0
    keys = [k for k in am1 if k[0] == partner_chain and k in am2]
    core = [k for k in keys if float(am1[k][1]) >= 50.0 and float(am2[k][1]) >= 50.0]
    sel = core if len(core) >= 5 else keys
    if len(sel) < 3:
        return 99.0
    A1 = np.array([am1[k][0] for k in sel], dtype=np.float64)
    A2 = np.array([am2[k][0] for k in sel], dtype=np.float64)

    fm1 = r1.get("_focal_ca_map")
    fm2 = r2.get("_focal_ca_map")
    if isinstance(fm1, dict) and isinstance(fm2, dict):
        fkeys = [k for k in fm1 if k in fm2]
        fcore = [k for k in fkeys if float(fm1[k][1]) >= 50.0 and float(fm2[k][1]) >= 50.0]
        fsel = fcore if len(fcore) >= 5 else fkeys
        if not fsel:
            return 99.0
        F1 = np.array([fm1[k][0] for k in fsel], dtype=np.float64)
        F2 = np.array([fm2[k][0] for k in fsel], dtype=np.float64)
    else:
        F1 = np.asarray(r1.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
        F2 = np.asarray(r2.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
        if len(F1) == 0 or len(F1) != len(F2):
            return 99.0

    R, t = kabsch_transform(A1, A2)
    return float(np.sqrt(np.mean(np.sum((F1 @ R + t - F2) ** 2, axis=-1))))


def cross_model_consensus(
    records_by_model: Dict[str, Sequence[Dict[str, Any]]],
    onto: Dict[str, Any],
    tok_chains: Optional[Sequence[str]] = None,
    tok_res: Optional[Sequence[int]] = None,
    chain_comp: Optional[Dict[str, int]] = None,
    is_conf: bool = False,
    primary_model: Optional[str] = None,
    max_per_model: int = 10,
) -> Dict[str, Any]:
    """Pool clash-free top models across folding families to find consensus & orthogonal basins."""
    non_empty_models = [m for m, recs in records_by_model.items() if recs]
    if not non_empty_models:
        return {
            "status": "EMPTY",
            "consensus_level": "EMPTY",
            "tags": [],
            "primary_model": primary_model or "",
            "models_evaluated": [],
            "n_pooled": 0,
            "radii": {},
            "consensus_basins": [],
            "orthogonal_hypotheses": [],
            "cif_support_map": {},
            "clusters": [],
        }

    if primary_model is None or primary_model not in records_by_model:
        primary_model = "openbind0" if "openbind0" in non_empty_models else non_empty_models[0]

    pooled: List[Dict[str, Any]] = []
    for m_name in non_empty_models:
        recs = list(records_by_model[m_name])
        cf = [r for r in recs if is_clash_free(r) and r.get("pb_lite_valid", True)]
        if not cf:
            cf = [r for r in recs if is_clash_free(r)]
        cf.sort(key=_rec_sort_key, reverse=True)
        fam = MODEL_REGISTRY.get(m_name, {}).get("family", m_name)
        for r in cf[: int(max_per_model)]:
            rc = dict(r)
            rc["_xmod_name"] = m_name
            rc["_xmod_family"] = fam
            pooled.append(rc)

    if not pooled:
        return {
            "status": "NO_CLASH_FREE",
            "consensus_level": "NO_CLASH_FREE",
            "tags": [],
            "primary_model": primary_model,
            "models_evaluated": non_empty_models,
            "n_pooled": 0,
            "radii": {},
            "consensus_basins": [],
            "orthogonal_hypotheses": [],
            "cif_support_map": {},
            "clusters": [],
        }

    rg_ref = max(pooled, key=_rec_sort_key)
    rg = float(rg_ref.get("focal_rg") or compute_focal_rg(rg_ref) or 8.0)
    r_clust = float(np.clip(0.20 * rg, 1.5, 4.0))
    r_macro = float(np.clip(0.25 * rg, 1.5, 4.0))
    radii = {
        "rg": round(rg, 3),
        "r_clust": round(r_clust, 3),
        "r_macro": round(r_macro, 3),
    }

    n = len(pooled)
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = focal_rmsd_between(pooled[i], pooled[j], is_conf=is_conf)
            dist[i, j] = dist[j, i] = d

    # Optional contact-set extraction when token grid is provided
    has_grid = bool(tok_chains and tok_res and chain_comp)
    cp_cache: Dict[int, Set[Tuple[int, int]]] = {}

    def _get_contacts(idx: int) -> Set[Tuple[int, int]]:
        if idx not in cp_cache:
            p = Path(pooled[idx].get("cif", ""))
            if has_grid and p.exists():
                try:
                    atoms_i = parse_atoms_any(p)
                    cp_cache[idx] = extract_contacts_from_atoms(
                        atoms_i, tok_chains or (), tok_res or (), chain_comp or {}, cutoff=5.0
                    )
                except Exception:
                    cp_cache[idx] = set()
            else:
                cp_cache[idx] = set()
        return cp_cache[idx]

    clusters = average_linkage_clusters(dist, r_clust)

    # Identify primary model reference indices (M1 / T0)
    primary_indices = [i for i, r in enumerate(pooled) if r["_xmod_name"] == primary_model]
    primary_t0_indices = [
        i for i in primary_indices
        if pooled[i].get("arm_tag") == "arm0"
        or "t0" in str(pooled[i].get("trunk_id", "")).lower()
    ]
    primary_ref_indices: List[int] = []
    if primary_indices:
        best_prim = max(primary_indices, key=lambda i: _rec_sort_key(pooled[i]))
        primary_ref_indices.append(best_prim)
        for ti in primary_t0_indices:
            if ti not in primary_ref_indices:
                primary_ref_indices.append(ti)

    consensus_basins: List[Dict[str, Any]] = []
    orthogonal_raw: List[Dict[str, Any]] = []
    cif_support_map: Dict[str, Dict[str, Any]] = {}
    cluster_objs: List[Dict[str, Any]] = []

    for cid, members in enumerate(clusters):
        models = sorted({pooled[i]["_xmod_name"] for i in members})
        families = sorted({pooled[i]["_xmod_family"] for i in members})
        n_agree = len(families)
        bonus = round(0.025 * max(0, n_agree - 1), 5)

        # Medoid: lowest mean intra-cluster RMSD, tie-broken by highest score
        def _medoid_key(idx: int) -> Tuple[float, float]:
            mean_d = float(np.mean(dist[idx, members])) if len(members) > 1 else 0.0
            return (mean_d, -float(pooled[idx].get("conf_score", pooled[idx].get("s_focal", 0.0))))

        medoid_i = min(members, key=_medoid_key)
        mean_ipsae = float(np.mean([float(pooled[i].get("ipsae", 0.0)) for i in members]))
        mean_pdockq = float(np.mean([float(pooled[i].get("pdockq", 0.0)) for i in members]))
        mean_ilis = float(np.mean([float(pooled[i].get("ilis", 0.0)) for i in members]))
        mean_conf = float(np.mean([float(pooled[i].get("conf_score", 0.0)) for i in members]))

        mean_jaccard = 1.0
        if has_grid and len(members) > 1:
            jvals: List[float] = []
            for a_k in range(len(members)):
                for b_k in range(a_k + 1, len(members)):
                    jvals.append(contact_jaccard(_get_contacts(members[a_k]), _get_contacts(members[b_k])))
            if jvals:
                mean_jaccard = float(np.mean(jvals))

        c_obj = {
            "cluster_id": cid,
            "size": len(members),
            "n_models_agree": int(n_agree),
            "models": models,
            "families": families,
            "medoid_cif": pooled[medoid_i]["cif"],
            "medoid_model": pooled[medoid_i]["_xmod_name"],
            "mean_ipsae": round(mean_ipsae, 5),
            "mean_pdockq": round(mean_pdockq, 5),
            "mean_ilis": round(mean_ilis, 5),
            "mean_conf": round(mean_conf, 5),
            "mean_contact_jaccard": round(mean_jaccard, 4),
            "cross_model_bonus": bonus,
            "members": [pooled[i]["cif"] for i in members],
        }
        cluster_objs.append(c_obj)

        for mi in members:
            cif_k = pooled[mi]["cif"]
            prev = cif_support_map.get(cif_k)
            if prev is None or n_agree > prev["n_models_agree"]:
                cif_support_map[cif_k] = {
                    "n_models_agree": int(n_agree),
                    "supporting_models": list(models),
                    "cross_model_bonus": bonus,
                }

        if n_agree >= 2:
            consensus_basins.append(c_obj)

        # Detect orthogonal alternate-model basins (>= r_macro from primary T0 / M1)
        has_lig_onto = bool(onto.get("steered_ligs"))
        alt_members = [i for i in members if pooled[i]["_xmod_name"] != primary_model]
        has_primary_ref = any(i in primary_ref_indices for i in members)
        if alt_members and primary_ref_indices and not has_primary_ref:
            best_alt_i = max(
                alt_members,
                key=lambda i: (
                    _orthogonal_geom_score(pooled[i], is_conf=is_conf, has_ligand=has_lig_onto),
                    _rec_sort_key(pooled[i]),
                ),
            )
            min_d_prim = min(float(dist[best_alt_i, pi]) for pi in primary_ref_indices)
            if min_d_prim >= r_macro:
                alt_rec = pooled[best_alt_i]
                orth_sc = _orthogonal_geom_score(alt_rec, is_conf=is_conf, has_ligand=has_lig_onto)
                orthogonal_raw.append({
                    "model_source": alt_rec["_xmod_name"],
                    "family": alt_rec["_xmod_family"],
                    "seed_cif": alt_rec["cif"],
                    "peak": 3.0,
                    "rmsd_to_primary": round(min_d_prim, 3),
                    "n_models_agree": int(n_agree),
                    "supporting_models": list(models),
                    "orthogonal_score": round(float(orth_sc), 5),
                    "ipsae": round(float(alt_rec.get("ipsae", 0.0)), 5),
                    "pdockq": round(float(alt_rec.get("pdockq", 0.0)), 5),
                    "pdockq2": round(float(alt_rec.get("pdockq2", 0.0)), 5),
                    "conf_score": round(float(alt_rec.get("conf_score", 0.0)), 5),
                })

    consensus_basins.sort(
        key=lambda b: (b["n_models_agree"], b["mean_conf"], b["mean_ipsae"], b["mean_pdockq"]),
        reverse=True,
    )
    cluster_objs.sort(
        key=lambda b: (b["n_models_agree"], b["mean_conf"], b["mean_ipsae"]),
        reverse=True,
    )
    orthogonal_raw.sort(
        key=lambda h: (h["n_models_agree"], h["orthogonal_score"], h["pdockq"], h["ipsae"], h["conf_score"]),
        reverse=True,
    )
    # Guarantee multi-model-agreed orthogonal basins first, then top-1 distinct basin per external
    # model family (so one high-ipTM model never shadows an orthogonal family's top physical face),
    # followed by remaining distinct macro-basins sorted by orthogonal_score.
    ordered_orth: List[Dict[str, Any]] = []
    seen_seeds: Set[str] = set()
    seen_fams: Set[str] = set()
    for h in orthogonal_raw:
        if h["n_models_agree"] >= 2 and h["seed_cif"] not in seen_seeds:
            ordered_orth.append(h)
            seen_seeds.add(h["seed_cif"])
            seen_fams.add(str(h.get("family", h["model_source"])))
    for h in orthogonal_raw:
        fam_k = str(h.get("family", h["model_source"]))
        if h["seed_cif"] not in seen_seeds and fam_k not in seen_fams:
            ordered_orth.append(h)
            seen_seeds.add(h["seed_cif"])
            seen_fams.add(fam_k)
    for h in orthogonal_raw:
        if h["seed_cif"] not in seen_seeds:
            ordered_orth.append(h)
            seen_seeds.add(h["seed_cif"])

    orthogonal_hypotheses: List[Dict[str, Any]] = []
    for k, h in enumerate(ordered_orth, start=1):
        entry = {"id": f"xmod_{h['model_source']}_b{k}"}
        entry.update(h)
        orthogonal_hypotheses.append(entry)

    # Multi-partner (>=2 partner subunits) domain-local consensus check:
    # captures tight per-subunit binding consensus (e.g. focal@B <= 1.5 A) even when subunits A and B flex globally
    per_partner_consensus: Dict[str, List[Dict[str, Any]]] = {}
    partner_chains_list = [str(c) for c in (onto.get("partner_chains") or [])]
    if not is_conf and len(partner_chains_list) >= 2 and n >= 2:
        for pch in partner_chains_list:
            # Verify focal actually contacts `pch` (<= 8.5 A CA/focal distance) in at least one pooled model
            contacting_idxs: List[int] = []
            for idx_p, rec_p in enumerate(pooled):
                am = rec_p.get("_anchor_ca_map")
                fxyz = np.asarray(rec_p.get("_focal_xyz", np.empty((0, 3))), dtype=np.float64)
                if isinstance(am, dict) and len(fxyz) > 0:
                    p_pts = np.array([v[0] for k, v in am.items() if k[0] == pch], dtype=np.float64)
                    if len(p_pts) >= 3:
                        min_d2 = float(np.min(np.sum((fxyz[:, None, :] - p_pts[None, :, :]) ** 2, axis=-1)))
                        if min_d2 <= 8.5 * 8.5:
                            contacting_idxs.append(idx_p)
            if len(contacting_idxs) < 2:
                continue
            m_sub = len(contacting_idxs)
            d_loc = np.zeros((m_sub, m_sub), dtype=np.float64)
            for ia in range(m_sub):
                for ib in range(ia + 1, m_sub):
                    d_v = _single_partner_focal_rmsd(pooled[contacting_idxs[ia]], pooled[contacting_idxs[ib]], pch)
                    d_loc[ia, ib] = d_loc[ib, ia] = d_v
            loc_clusters = average_linkage_clusters(d_loc, r_clust)
            pch_basins: List[Dict[str, Any]] = []
            for lmembers in loc_clusters:
                g_idxs = [contacting_idxs[li] for li in lmembers]
                fams_l = sorted({pooled[gi]["_xmod_family"] for gi in g_idxs})
                mods_l = sorted({pooled[gi]["_xmod_name"] for gi in g_idxs})
                if len(fams_l) >= 2:
                    l_bonus = round(0.025 * max(0, len(fams_l) - 1), 5)
                    med_gi = max(g_idxs, key=lambda gi: _rec_sort_key(pooled[gi]))
                    pch_basins.append({
                        "partner_chain": pch,
                        "n_models_agree": len(fams_l),
                        "models": mods_l,
                        "families": fams_l,
                        "medoid_cif": pooled[med_gi]["cif"],
                        "cross_model_bonus": l_bonus,
                        "members": [pooled[gi]["cif"] for gi in g_idxs],
                    })
                    for gi in g_idxs:
                        cif_k = pooled[gi]["cif"]
                        prev = cif_support_map.get(cif_k)
                        if prev is None or len(fams_l) > prev["n_models_agree"]:
                            cif_support_map[cif_k] = {
                                "n_models_agree": len(fams_l),
                                "supporting_models": list(mods_l),
                                "cross_model_bonus": l_bonus,
                                "local_partner_chain": pch,
                            }
            if pch_basins:
                per_partner_consensus[pch] = pch_basins
                if not consensus_basins:
                    consensus_basins.extend(pch_basins)

    max_agree = max((b["n_models_agree"] for b in consensus_basins), default=1)
    tags: List[str] = []
    if max_agree >= 3:
        tags.append("HIGH_CONSENSUS")
    elif max_agree == 2:
        tags.append("MODERATE_CONSENSUS")
    if orthogonal_hypotheses:
        tags.append("ORTHOGONAL_BASINS")

    if max_agree >= 3:
        consensus_level = "HIGH_CONSENSUS"
    elif max_agree == 2:
        consensus_level = "MODERATE_CONSENSUS"
    elif orthogonal_hypotheses:
        consensus_level = "ORTHOGONAL_BASINS"
    else:
        consensus_level = "SINGLE_MODEL"

    primary_in_consensus = any(primary_model in b["models"] for b in consensus_basins)
    if orthogonal_hypotheses and not primary_in_consensus:
        status = "ORTHOGONAL_BASINS"
    else:
        status = consensus_level

    return {
        "status": status,
        "consensus_level": consensus_level,
        "tags": tags,
        "primary_model": primary_model,
        "models_evaluated": non_empty_models,
        "n_pooled": n,
        "radii": radii,
        "consensus_basins": consensus_basins,
        "orthogonal_hypotheses": orthogonal_hypotheses,
        "per_partner_consensus": per_partner_consensus,
        "cif_support_map": cif_support_map,
        "clusters": cluster_objs,
    }
