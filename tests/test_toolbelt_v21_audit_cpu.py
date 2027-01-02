"""Chief Architect v2.1 audit regression & edge-case tests (100% CPU-only).

Verifies all 7 architectural hardenings on top of Toolbelt v2.1:
  1. Tiered PB-lite chemistry, nucleic-acid sugar-phosphate backbone core, & aromatic ring-spear rejection.
  2. Versioned `physics_cache.json` (v1 -> v2 invalidation, sibling confidences mtime, pin/unpin coherence).
  3. `focal_rmsd_between_symmetric` physical anchor-RMSD gate on asymmetric mixed heteromers,
     synchronized lockstep rotations on A4B4 heterooctamers, and multi-copy identical ligands.
  4. Exclusion-first Gaussian overlay (`pinned_excl` & `warmup_excl` beat 8 A Gaussian halo spillover).
  5. Ligand `scan-knobs` `AF3_STEER_WHERE=3` + 2-tier sigma schedule + low-dial `PL_DROP` anti-compound gate.
  6. `probe-bio --online` & `search-lit` strict `--blind-eval` leak safety (`<id>-assembly1` base PDB
     extraction, post-cutoff `entryAudit.firstPublicDate` UniProt drop, UPI+`sp|` header & `pairedMsa` fallback).
  7. Rotated partial-contact-overlap snapback guard (`RECAPTURED_BY_T0` even when Jaccard >= 0.35)
     and `self_refine` automatic `warmup_hold` fallback on silent `adaptive` geometric snapback.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import sys

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from autosteer.bio_tools import _extract_acc_from_msa_header, detect_propeptide, probe_biology
from autosteer.diagnostics import diagnose_branch
from autosteer.geometry import (
    build_chain_component_map,
    build_smooth_gaussian_bias,
    build_token_grid,
    compute_relative_sasa,
    compute_token_plddt,
    compute_token_rep_xyz,
    focal_rmsd_between_symmetric,
    map_atoms_to_tokens,
    parse_cif_atoms,
    parse_job_ontology,
    read_fp16_matrix,
)
from autosteer.lit_search import _normalize_exclude_ids, search_literature
from autosteer.physics_metrics import (
    PHYSICS_CACHE_VERSION,
    check_pose_geometry,
    load_physics_cache,
    score_interface_physics_cached,
)
from autosteer.priors import BioPriorCompiler
from autosteer.ranker import UniversalRanker, is_clash_free, score_model_record
from autosteer.session import SteerSession


AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def _helix_coords(n: int, offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    ox, oy, oz = offset
    pts = []
    for i in range(n):
        ang = i * 1.1
        pts.append([ox + 2.3 * math.cos(ang), oy + 2.3 * math.sin(ang), oz + 1.5 * i])
    return np.asarray(pts, dtype=np.float64)


def _write_cif(
    path: Path,
    chains: Dict[str, Tuple[str, np.ndarray, np.ndarray]],
    ligands: Optional[Dict[str, Tuple[str, np.ndarray, float]]] = None,
    extra_atoms: Optional[List[Tuple[str, str, int, str, str, str, Tuple[float, float, float], float]]] = None,
) -> Path:
    lines = [
        "data_audit",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.B_iso_or_equiv",
    ]
    aid = 1
    for cid, (seq, ca_xyz, plddts) in chains.items():
        for i, aa in enumerate(seq):
            res = i + 1
            comp = AA1_TO_3.get(aa.upper(), "ALA")
            ca = ca_xyz[i]
            pld = float(plddts[i])
            if i + 1 < len(seq):
                dv = ca_xyz[i + 1] - ca
                nv = float(np.linalg.norm(dv))
                u = dv / nv if nv > 1e-6 else np.array([1.0, 0.0, 0.0])
            elif i > 0:
                dv = ca - ca_xyz[i - 1]
                nv = float(np.linalg.norm(dv))
                u = dv / nv if nv > 1e-6 else np.array([1.0, 0.0, 0.0])
            else:
                u = np.array([1.0, 0.0, 0.0])
            n_pt = ca - 1.25 * u
            c_pt = ca + 1.25 * u
            cb_pt = ca + np.array([0.0, 1.5, 0.0])
            for aname, elem, pt in (("N", "N", n_pt), ("CA", "C", ca), ("C", "C", c_pt), ("CB", "C", cb_pt)):
                lines.append(
                    f"ATOM {aid} {elem} {aname} {comp} {cid} {res} "
                    f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} {pld:.2f}"
                )
                aid += 1
    for cid, (comp, xyzs, pld) in (ligands or {}).items():
        for j, pt in enumerate(xyzs):
            lines.append(
                f"HETATM {aid} C C{j + 1} {comp} {cid} 1 "
                f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} {pld:.2f}"
            )
            aid += 1
    for grp, elem, seq_id, comp, aname, cid, pt, pld in (extra_atoms or []):
        lines.append(
            f"{grp} {aid} {elem} {aname} {comp} {cid} {seq_id} "
            f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} {pld:.2f}"
        )
        aid += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_summary(
    cif_path: Path,
    chain_ids: List[str],
    cp_iptm: List[List[float]],
    cp_pae: List[List[float]],
    ptm: float = 0.88,
    iptm: float = 0.78,
    ranking_score: float = 0.82,
    has_clash: float = 0.0,
) -> Path:
    sp = cif_path.with_name(cif_path.stem + "_summary_confidences.json")
    sp.write_text(
        json.dumps(
            {
                "chain_ids": chain_ids,
                "chain_pair_iptm": cp_iptm,
                "chain_pair_pae_min": cp_pae,
                "ptm": ptm,
                "iptm": iptm,
                "ranking_score": ranking_score,
                "has_clash": has_clash,
                "mean_plddt": 88.0,
            }
        )
    )
    return sp


class TestToolbeltV21ArchitectAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    # ------------------------------------------------------------------
    # Audit 1: PB-lite chemistry, NA backbone core, and aromatic ring spearing
    # ------------------------------------------------------------------
    def test_audit1_pb_lite_nonpolar_na_backbone_and_ring_spear(self) -> None:
        seq_a = "AEQDNSTVLA" * 2
        seq_b = "AEQDNSTVLA"
        job_pp = self.tmp / "pp.json"
        job_pp.write_text(
            json.dumps(
                {
                    "name": "pp",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"protein": {"id": "B", "sequence": seq_b}},
                    ],
                }
            )
        )
        onto_pp = parse_job_ontology(job_pp)
        ca_a = _helix_coords(20, (0.0, 0.0, 0.0))
        ca_b = _helix_coords(10, (16.0, 0.0, 0.0))

        # 1A. Carbon-carbon contact at 1.35 A (non-polar!) must NEVER pass as MINOR_POLAR_PINCH_RESAMPLE
        cc_pt_a = (8.0, 0.0, 5.0)
        cc_pt_b = (9.35, 0.0, 5.0)
        cc_cif = _write_cif(
            self.tmp / "cc_clash.cif",
            {"A": (seq_a, ca_a, np.full(20, 90.0)), "B": (seq_b, ca_b, np.full(10, 90.0))},
            extra_atoms=[
                ("ATOM", "C", 4, "LEU", "CD1", "A", cc_pt_a, 88.0),
                ("ATOM", "C", 3, "VAL", "CG1", "B", cc_pt_b, 88.0),
            ],
        )
        _write_summary(cc_cif, ["A", "B"], [[0.9, 0.80], [0.80, 0.9]], [[1.0, 2.0], [2.0, 1.0]])
        g_cc = check_pose_geometry(cc_cif, onto_pp)
        self.assertFalse(g_cc["pb_lite_valid"])
        self.assertFalse(g_cc["pb_lite_minor_pinch"])
        self.assertGreater(g_cc["n_nonpolar_overlap_15a"], 0)
        self.assertIn("SEVERE_OVERLAP", g_cc["flags"])
        rec_cc = score_model_record(cc_cif, onto_pp)
        self.assertFalse(is_clash_free(rec_cc))

        # 1B. Covalent bond spearing dead-center perpendicularly through a PHE benzene ring
        # Every atom-to-atom distance is sqrt(1.39^2 + 0.77^2) = 1.59 A (> 1.50 A!), yet bond pierces ring!
        ring_center = np.array([8.0, 4.0, 6.0], dtype=np.float64)
        phe_names = ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")
        phe_atoms = []
        for k, rname in enumerate(phe_names):
            ang = k * (math.pi / 3.0)
            pt = (
                float(ring_center[0] + 1.39 * math.cos(ang)),
                float(ring_center[1] + 1.39 * math.sin(ang)),
                float(ring_center[2]),
            )
            phe_atoms.append(("ATOM", "C", 5, "PHE", rname, "A", pt, 90.0))
        spear_atoms = [
            ("ATOM", "C", 4, "LYS", "CE", "B", (float(ring_center[0]), float(ring_center[1]), float(ring_center[2] - 0.77)), 88.0),
            ("ATOM", "N", 4, "LYS", "NZ", "B", (float(ring_center[0]), float(ring_center[1]), float(ring_center[2] + 0.77)), 88.0),
        ]
        spear_cif = _write_cif(
            self.tmp / "ring_spear.cif",
            {"A": (seq_a, ca_a, np.full(20, 90.0)), "B": (seq_b, ca_b, np.full(10, 90.0))},
            extra_atoms=phe_atoms + spear_atoms,
        )
        _write_summary(spear_cif, ["A", "B"], [[0.9, 0.84], [0.84, 0.9]], [[1.0, 1.8], [1.8, 1.0]])
        g_spear = check_pose_geometry(spear_cif, onto_pp)
        self.assertGreater(g_spear["min_inter_dist"], 1.50)
        self.assertGreaterEqual(g_spear["n_ring_penetrations"], 1)
        self.assertIn("RING_PENETRATION", g_spear["flags"])
        self.assertFalse(g_spear["pb_lite_valid"])
        self.assertFalse(is_clash_free(score_model_record(spear_cif, onto_pp)))

        # 1C. Nucleic-acid chain-core sugar-phosphate (`O5'`) < 1.50 A is rejected as backbone clash
        job_na = self.tmp / "na.json"
        job_na.write_text(
            json.dumps(
                {
                    "name": "na",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"rna": {"id": "B", "sequence": "ACGU"}},
                    ],
                }
            )
        )
        onto_na = parse_job_ontology(job_na)
        na_bb_cif = _write_cif(
            self.tmp / "na_bb_clash.cif",
            {"A": (seq_a, ca_a, np.full(20, 90.0))},
            extra_atoms=[
                ("ATOM", "N", 6, "GLN", "NE2", "A", (6.0, 0.0, 5.0), 90.0),
                ("ATOM", "O", 1, "G", "O5'", "B", (7.35, 0.0, 5.0), 85.0),
                ("ATOM", "C", 1, "G", "C4'", "B", (9.5, 0.0, 5.0), 85.0),
            ],
        )
        g_na_bb = check_pose_geometry(na_bb_cif, onto_na)
        self.assertFalse(g_na_bb["pb_lite_valid"])
        self.assertFalse(g_na_bb["pb_lite_minor_pinch"])
        self.assertGreater(g_na_bb["n_bb_any_15a"], 0)

        # Also verify double-quoted mmCIF prime atom names ("O5'", "C4'") keep their trailing prime
        quoted_cif = self.tmp / "quoted_na.cif"
        quoted_cif.write_text(na_bb_cif.read_text().replace(" O5' ", ' "O5\'" ').replace(" C4' ", ' "C4\'" '))
        g_na_quoted = check_pose_geometry(quoted_cif, onto_na)
        self.assertFalse(g_na_quoted["pb_lite_valid"])
        self.assertGreater(g_na_quoted["n_bb_any_15a"], 0)

    # ------------------------------------------------------------------
    # Audit 2: physics_cache.json schema version & pin/unpin invalidation
    # ------------------------------------------------------------------
    def test_audit2_physics_cache_schema_version_and_unpin_coherence(self) -> None:
        stale_p = self.tmp / "stale_cache.json"
        stale_p.write_text(json.dumps({"version": 1, "entries": {"old.cif": {"physics": {"pb_lite_valid": True}}}}))
        loaded = load_physics_cache(stale_p)
        self.assertEqual(loaded["version"], PHYSICS_CACHE_VERSION)
        self.assertEqual(loaded["entries"], {})

        seq_a = "AEQDNSTVLA" * 2
        seq_b = "AEQDNSTVLA"
        job_p = self.tmp / "dimer.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "dimer",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"protein": {"id": "B", "sequence": seq_b}},
                    ],
                }
            )
        )
        onto = parse_job_ontology(job_p)
        ca_a = _helix_coords(20, (0.0, 0.0, 0.0))
        ca_b = _helix_coords(10, (4.4, 0.0, 0.0))
        cif_p = _write_cif(
            self.tmp / "pose.cif",
            {"A": (seq_a, ca_a, np.full(20, 90.0)), "B": (seq_b, ca_b, np.full(10, 90.0))},
        )
        _write_summary(cif_p, ["A", "B"], [[0.9, 0.78], [0.78, 0.9]], [[1.0, 2.0], [2.0, 1.0]])
        tc, tr, _ = build_token_grid(cif_p, onto)
        cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])
        cache: Dict[str, Any] = {"version": PHYSICS_CACHE_VERSION, "entries": {}}

        # Score first WITH pinned exclusions covering all cross-interface pairs
        all_cross = [(i, j) for i in range(20) for j in range(20, 30)]
        r_pinned = score_model_record(
            cif_p, onto, chain_comp=cmap, tok_chains=tc, tok_res=tr,
            pinned_exclude_pairs=all_cross, physics_cache=cache, physics_cache_root=self.tmp,
        )
        self.assertGreater(r_pinned["excl_violation"], 0.5)

        # Now adjudicate WITH pinned_exclude_pairs=None (unpinned!) -> must refresh excl_violation to 0.0!
        adj_unpinned = UniversalRanker.adjudicate(
            [r_pinned], onto, tok_chains=tc, tok_res=tr, chain_comp=cmap,
            pinned_exclude_pairs=None, physics_cache=cache, physics_cache_root=self.tmp,
        )
        self.assertEqual(adj_unpinned["M1"]["excl_violation"], 0.0)

        # Adding sibling full 2D _confidences.json invalidates summary_proxy cache entry
        self.assertEqual(adj_unpinned["M1"]["pae_source"], "summary_proxy")
        pae_mat = np.full((30, 30), 2.0, dtype=np.float64)
        cif_p.with_name("pose_confidences.json").write_text(
            json.dumps({"pae": pae_mat.tolist(), "token_chain_ids": tc, "token_res_ids": tr})
        )
        p_full = score_interface_physics_cached(
            cif_p, onto, chain_comp=cmap, tok_chains=tc, tok_res=tr,
            pinned_exclude_pairs=None, cache=cache, cache_root=self.tmp,
        )
        self.assertEqual(p_full["pae_source"], "full_2d")

    # ------------------------------------------------------------------
    # Audit 3: focal_rmsd_between_symmetric (asymmetric A2C, A4B4 C4, identical ligands)
    # ------------------------------------------------------------------
    def test_audit3_symmetric_rmsd_asymmetric_heteromer_a4b4_and_multiligand(self) -> None:
        seq_ab = "AEQDNSTVLA" * 2
        seq_c = "MVLSPADKTNVKAAW"

        # 3A. Asymmetric A2C heteromer + ligand D: C sits ONLY next to A (breaking A<->B symmetry!)
        job_a2c = self.tmp / "asym_a2c.json"
        job_a2c.write_text(
            json.dumps(
                {
                    "name": "asym_a2c",
                    "sequences": [
                        {"protein": {"id": ["A", "B"], "sequence": seq_ab}},
                        {"protein": {"id": "C", "sequence": seq_c}},
                        {"ligand": {"id": "D", "ccdCodes": ["DRG"]}},
                    ],
                }
            )
        )
        onto_a2c = parse_job_ontology(job_a2c)
        ca_a = _helix_coords(20, (10.0, 0.0, 0.0))
        rot_180 = np.diag([-1.0, -1.0, 1.0])
        ca_b = ca_a @ rot_180.T
        ca_c = _helix_coords(15, (18.0, 8.0, 0.0))  # bound asymmetrically ONLY to subunit A!
        lig_pt = np.array([[13.5, 2.0, 6.0], [14.5, 2.0, 6.0], [14.0, 3.0, 6.0]], dtype=np.float64)

        cif_site_a = _write_cif(
            self.tmp / "a2c_siteA.cif",
            {"A": (seq_ab, ca_a, np.full(20, 90.0)), "B": (seq_ab, ca_b, np.full(20, 90.0)), "C": (seq_c, ca_c, np.full(15, 90.0))},
            {"D": ("DRG", lig_pt, 85.0)},
        )
        cif_site_b = _write_cif(
            self.tmp / "a2c_siteB.cif",
            {"A": (seq_ab, ca_a, np.full(20, 90.0)), "B": (seq_ab, ca_b, np.full(20, 90.0)), "C": (seq_c, ca_c, np.full(15, 90.0))},
            {"D": ("DRG", lig_pt @ rot_180.T, 85.0)},
        )
        r_sa = score_model_record(cif_site_a, onto_a2c)
        r_sb = score_model_record(cif_site_b, onto_a2c)
        # Because subunit C breaks C2 symmetry, site A (near C) and site B (far from C) MUST NOT collapse!
        d_asym = focal_rmsd_between_symmetric(r_sa, r_sb, onto=onto_a2c)
        self.assertGreater(d_asym, 15.0)

        # 3B. True C4-symmetric A4B4 heterooctamer + ligand I: lockstep rotation must be found within max_perms=24!
        seq_alpha = "AEQDNSTVLA"
        seq_beta = "MVLSPADKTNVK"
        job_a4b4 = self.tmp / "c4_a4b4.json"
        job_a4b4.write_text(
            json.dumps(
                {
                    "name": "c4_a4b4",
                    "sequences": [
                        {"protein": {"id": ["A", "B", "C", "D"], "sequence": seq_alpha}},
                        {"protein": {"id": ["E", "F", "G", "H"], "sequence": seq_beta}},
                        {"ligand": {"id": "I", "ccdCodes": ["DRG"]}},
                    ],
                }
            )
        )
        onto_c4 = parse_job_ontology(job_a4b4)
        base_alpha = _helix_coords(10, (12.0, 0.0, 0.0))
        base_beta = _helix_coords(12, (12.0, 6.0, 0.0))

        def _rot_z(deg: float) -> np.ndarray:
            rad = math.radians(deg)
            c, s = math.cos(rad), math.sin(rad)
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        chains_c4 = {}
        for k, (ca_id, cb_id) in enumerate(zip(("A", "B", "C", "D"), ("E", "F", "G", "H"))):
            Rz = _rot_z(90.0 * k)
            chains_c4[ca_id] = (seq_alpha, base_alpha @ Rz.T, np.full(10, 90.0))
            chains_c4[cb_id] = (seq_beta, base_beta @ Rz.T, np.full(12, 90.0))
        lig_c4_0 = np.array([[15.0, 3.0, 4.0], [16.0, 3.0, 4.0], [15.5, 4.0, 4.0]], dtype=np.float64)
        lig_c4_180 = lig_c4_0 @ _rot_z(180.0).T
        cif_c4_1 = _write_cif(self.tmp / "c4_1.cif", chains_c4, {"I": ("DRG", lig_c4_0, 88.0)})
        cif_c4_2 = _write_cif(self.tmp / "c4_2.cif", chains_c4, {"I": ("DRG", lig_c4_180, 88.0)})
        d_c4 = focal_rmsd_between_symmetric(
            score_model_record(cif_c4_1, onto_c4),
            score_model_record(cif_c4_2, onto_c4),
            onto=onto_c4,
        )
        self.assertLess(d_c4, 0.05)

        # 3C. Multi-copy identical ligands (B, C) swapped between two pockets on monomer A
        job_2lig = self.tmp / "dual_lig.json"
        job_2lig.write_text(
            json.dumps(
                {
                    "name": "dual_lig",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_ab}},
                        {"ligand": {"id": ["B", "C"], "ccdCodes": ["DRG"]}},
                    ],
                }
            )
        )
        onto_2lig = parse_job_ontology(job_2lig)
        p1 = np.array([[6.0, 0.0, 3.0], [7.2, 0.0, 3.0]], dtype=np.float64)
        p2 = np.array([[-6.0, 0.0, 20.0], [-7.2, 0.0, 20.0]], dtype=np.float64)
        cif_l12 = _write_cif(self.tmp / "l12.cif", {"A": (seq_ab, ca_a, np.full(20, 90.0))}, {"B": ("DRG", p1, 85.0), "C": ("DRG", p2, 85.0)})
        cif_l21 = _write_cif(self.tmp / "l21.cif", {"A": (seq_ab, ca_a, np.full(20, 90.0))}, {"B": ("DRG", p2, 85.0), "C": ("DRG", p1, 85.0)})
        d_2lig = focal_rmsd_between_symmetric(
            score_model_record(cif_l12, onto_2lig),
            score_model_record(cif_l21, onto_2lig),
            onto=onto_2lig,
        )
        self.assertLess(d_2lig, 0.05)

    # ------------------------------------------------------------------
    # Audit 4 & 5: Exclusion-first Gaussian overlay & ligand scan-knobs WHERE=3
    # ------------------------------------------------------------------
    def test_audit4_and_5_exclusion_precedence_and_ligand_scan_knobs_where3(self) -> None:
        seq_a = "AEQDNSTVLA" * 3
        ca_a = _helix_coords(30, (0.0, 0.0, 0.0))
        lig_pts = np.array([ca_a[4] + np.array([4.2, 0.0, 0.0]), ca_a[5] + np.array([4.2, 0.0, 0.0])], dtype=np.float64)
        job_p = self.tmp / "lig_knob.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "lig_knob",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"ligand": {"id": "B", "ccdCodes": ["DRG"]}},
                    ],
                }
            )
        )

        seen_envs: Dict[str, Dict[str, str]] = {}

        def runner(arm_dir: Path, _jp: Path, seeds: List[int], samples: int, recycles: int, _steps: int, env_vars: Dict[str, str]):
            seen_envs[arm_dir.name] = dict(env_vars)
            cifs = []
            for s in seeds:
                for k in range(samples):
                    p = arm_dir / f"lig_knob_seed{s}_sample{k}.cif"
                    _write_cif(p, {"A": (seq_a, ca_a, np.full(30, 90.0))}, {"B": ("DRG", lig_pts, 88.0)})
                    _write_summary(p, ["A", "B"], [[0.9, 0.80], [0.80, 0.88]], [[1.0, 2.0], [2.0, 1.0]])
                    cifs.append(p)
            if "AF3_STEER_DIAG_JSON" in env_vars:
                Path(env_vars["AF3_STEER_DIAG_JSON"]).write_text(
                    json.dumps({"stop_reason": "WARMUP_CLEAN_TAIL", "p_star": 4, "r_stop": recycles, "clean_passes": recycles - 4, "passes": [], "keyframes": {}})
                )
            return cifs, 0.01

        sess = SteerSession(job_p, self.tmp / "sess_audit45", model="openbind0", runner=runner)
        sess.init_t0(seeds=[42], samples=1)

        # Pin A:5 permanently (-10.0) EVEN THOUGH ligand in t0_m1 is 4.2 A from A:5 (strong +2.4 Gaussian!)
        sess.exclude_region("A:5", weight=-10.0, permanent=True)
        g_mat, _, _ = build_smooth_gaussian_bias(
            Path(sess.basin_cifs["t0_m1"]), sess.tok_chains, sess.tok_res, sess.chain_comp, peak=3.0
        )
        # Raw Gaussian has positive pull on token index 4 (A:5) <-> ligand token 30
        self.assertGreater(float(g_mat[4, 30]), 1.0)
        overlaid = sess._apply_pinned_excl(g_mat)
        # Permanent exclusion MUST win (-10.0), never overwritten by Gaussian spillover!
        self.assertLessEqual(float(overlaid[4, 30]), -9.5)

        # Warmup exclusion on A:6 (token index 5) MUST ALSO win over +2.4 Gaussian spillover!
        w_excl = sess._compile_warmup_exclude(sess._get_compiler(), ["A:6"])
        overlaid_w = sess._apply_warmup_excl(overlaid, w_excl)
        self.assertLessEqual(float(overlaid_w[5, 30]), -9.5)

        # Audit 5: scan_knobs with gentle dial=0.25 vs dial=0.50
        seen_envs.clear()
        sess.scan_knobs(
            "t0_m1",
            msa_depths=(None,),
            release_modes=("warmup_hold:4",),
            dials=(0.0, 0.25, 0.5),
            peaks=(3.0,),
            samples=1,
            exclude=["A:6"],
        )
        env_d025 = next(ev for nm, ev in seen_envs.items() if "_d0.2_" in nm or "_d0.3_" in nm)
        env_d050 = next(ev for nm, ev in seen_envs.items() if "_d0.5_" in nm)

        # Both active dials must set AF3_STEER_WHERE="3" (activating diffusion PL_TOP_SUPPRESS!) + sigma schedule
        self.assertEqual(env_d025["AF3_STEER_WHERE"], "3")
        self.assertEqual(env_d025["AF3_STEER_UNTIL_SIGMA"], "2.8")
        self.assertIn("AF3_STEER_PL_TOP_SUPPRESS", env_d025)
        # Low-dial anti-compound guard: dial=0.25 omits PL_DROP, dial=0.50 enables PL_DROP
        self.assertNotIn("AF3_STEER_PL_DROP", env_d025)
        self.assertIn("AF3_STEER_PL_DROP", env_d050)

        # Verify warmup_excl (-10.0 on A:6 <-> lig) was written into probe bias matrix
        bmat_025 = read_fp16_matrix(Path(env_d025["AF3_STEER_BIAS2D_BIN"]), len(sess.tok_chains))
        self.assertLessEqual(float(bmat_025[5, 30]), -9.5)

    # ------------------------------------------------------------------
    # Audit 6: Online MSA header extraction & strict --blind-eval leak safety
    # ------------------------------------------------------------------
    def test_audit6_online_blind_eval_assembly_id_postcutoff_uniprot_and_upi_pipe(self) -> None:
        # 6A. Multi-token header with UPI followed by Swiss-Prot pipe must still extract P12345
        self.assertEqual(
            _extract_acc_from_msa_header(">UniRef100_UPI0001234567 sp|P12345|TEST_HUMAN"),
            "P12345",
        )
        # 6B. _normalize_exclude_ids extracts base 4-char PDB IDs from assembly/chain/extended tags
        norm = _normalize_exclude_ids(["9xyz-assembly1", "pdb_00001abc", "8def_A"])
        self.assertIn("9XYZ", norm)
        self.assertIn("1ABC", norm)
        self.assertIn("8DEF", norm)

        # 6C. pairedMsa fallback + post-cutoff UniProt entry drop + base PDB scrubbing from assembly1 ID
        seq_a = "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"
        seq_b = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLS"
        job_p = self.tmp / "blind_online.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "blind_online",
                    "sequences": [
                        {
                            "protein": {
                                "id": "A",
                                "sequence": seq_a,
                                "unpairedMsa": f">query\n{seq_a}\n>UniRef100_UPI000111\n{seq_a}\n",
                                "pairedMsa": f">query\n{seq_a}\n>UniRef100_P12345\n{seq_a}\n",
                            }
                        },
                        {
                            "protein": {
                                "id": "B",
                                "sequence": seq_b,
                                "unpairedMsa": f">sp|Q99999|POST_CUTOFF\n{seq_b}\n",
                            }
                        },
                    ],
                }
            )
        )

        def mock_http(url: str) -> str:
            if "P12345.json" in url:
                return json.dumps(
                    {
                        "primaryAccession": "P12345",
                        "entryAudit": {"firstPublicDate": "2018-03-01"},
                        "sequence": {"value": seq_a},
                        "features": [
                            {
                                "type": "Binding site",
                                "location": {"start": {"value": 5}, "end": {"value": 10}},
                                "description": "Crystal contact seen in 9XYZ complex",
                                "evidences": [{"source": "PDB", "id": "9XYZ"}],
                            },
                            {
                                "type": "Active site",
                                "location": {"start": {"value": 20}, "end": {"value": 24}},
                                "description": "Conserved catalytic triad",
                                "evidences": [{"source": "PDB", "id": "1OLD"}, {"source": "PubMed", "id": "123456"}],
                            },
                        ],
                        "uniProtKBCrossReferences": [{"database": "PDB", "id": "9XYZ"}],
                    }
                )
            if "Q99999.json" in url:
                # Newly deposited post-cutoff TrEMBL entry -> MUST be dropped entirely!
                return json.dumps(
                    {
                        "primaryAccession": "Q99999",
                        "entryAudit": {"firstPublicDate": "2025-11-15"},
                        "sequence": {"value": seq_b},
                        "features": [
                            {
                                "type": "Binding site",
                                "location": {"start": {"value": 1}, "end": {"value": 12}},
                                "description": "Post-cutoff leaked epitope",
                                "evidences": [],
                            }
                        ],
                    }
                )
            return json.dumps({"resultList": {"result": []}})

        dos = probe_biology(
            job_p,
            online=True,
            blind_eval=True,
            exclude_ids=("9xyz-assembly1",),
            cutoff_date="2024-06-30",
            http_get=mock_http,
        )
        oa = dos["online_annotations"]
        # Chain B's post-cutoff Q99999 entry must be completely dropped!
        self.assertEqual(oa["chains"]["B"], [])
        # Chain A's P12345 found via pairedMsa fallback; 9XYZ feature scrubbed via "9xyz-assembly1" -> "9XYZ"!
        feats_a = oa["chains"]["A"][0]["features"]
        self.assertEqual(len(feats_a), 1)
        self.assertEqual(feats_a[0]["type"], "Active site")
        # PDB:1OLD stripped from feature citations under blind_eval=True while PubMed:123456 kept
        self.assertEqual(feats_a[0]["citations"], ["PubMed:123456"])

        # Also verify search_literature enforces the exact same post-cutoff UniProt & base-ID scrubbing
        lit = search_literature(
            query="catalytic triad 9xyz",
            uniprot_ids=["P12345", "Q99999"],
            blind_eval=True,
            exclude_ids=("9xyz-assembly1",),
            cutoff_date="2024-06-30",
            http_get=mock_http,
        )
        self.assertEqual([u["accession"] for u in lit["uniprot_entries"]], ["P12345"])
        self.assertNotIn("9xyz", lit["query"].lower())
        self.assertTrue(lit["blind_eval_receipt"]["leak_free_verified"])

    # ------------------------------------------------------------------
    # Audit 7: Partial-contact-overlap snapback guard & adaptive fallback
    # ------------------------------------------------------------------
    def test_audit7_rotated_epitope_overlap_snapback_and_adaptive_fallback(self) -> None:
        seq_a = "AEQDNSTVLA" * 2
        seq_b = "MVLSPADKTNVK"
        job_p = self.tmp / "ab_snap.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "ab_snap",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"protein": {"id": "B", "sequence": seq_b}},
                    ],
                }
            )
        )
        onto = parse_job_ontology(job_p)
        ca_a = _helix_coords(20, (0.0, 0.0, 0.0))
        # T0 and Seed share the exact same pivot contact at B:1 <-> A:10, while B's tail is swung 22 A!
        pivot = ca_a[9] + np.array([4.0, 0.0, 0.0])
        ca_b_t0 = np.array([pivot + np.array([0.3 * i, 1.5 * i, 0.0]) for i in range(12)], dtype=np.float64)
        ca_b_seed = np.array([pivot + np.array([0.3 * i, -1.5 * i, 0.0]) for i in range(12)], dtype=np.float64)
        ca_b_snap = ca_b_t0 + np.array([0.15, 0.10, 0.0])  # snapped right back onto T0!

        t0_cif = _write_cif(self.tmp / "t0.cif", {"A": (seq_a, ca_a, np.full(20, 90.0)), "B": (seq_b, ca_b_t0, np.full(12, 90.0))})
        seed_cif = _write_cif(self.tmp / "seed.cif", {"A": (seq_a, ca_a, np.full(20, 90.0)), "B": (seq_b, ca_b_seed, np.full(12, 90.0))})
        snap_cif = _write_cif(self.tmp / "snap.cif", {"A": (seq_a, ca_a, np.full(20, 90.0)), "B": (seq_b, ca_b_snap, np.full(12, 90.0))})
        for p in (t0_cif, seed_cif, snap_cif):
            _write_summary(p, ["A", "B"], [[0.9, 0.78], [0.78, 0.9]], [[1.0, 2.0], [2.0, 1.0]])

        tc, tr, _ = build_token_grid(t0_cif, onto)
        cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])
        r_t0 = score_model_record(t0_cif, onto, chain_comp=cmap)
        r_seed = score_model_record(seed_cif, onto, chain_comp=cmap)
        r_snap = score_model_record(snap_cif, onto, chain_comp=cmap)

        trace = {"stop_reason": "CONVERGED_PLATEAU", "p_star": 4, "r_stop": 24, "clean_passes": 20, "passes": [], "keyframes": {}}
        diag = diagnose_branch("b_rot", trace, None, [r_snap], tc, tr, cmap, t0_rec=r_t0, seed_rec=r_seed, onto=onto)
        # Shared pivot gives seed_contact_jaccard >= 0.35, YET large rotation onto T0 must be caught as RECAPTURED_BY_T0!
        self.assertGreaterEqual(diag["why"].get("seed_contact_jaccard", 0.0), 0.35)
        self.assertGreater(diag["why"]["rmsd_vs_seed"], 15.0)
        self.assertEqual(diag["why"]["code"], "RECAPTURED_BY_T0")

        # Now test SteerSession.refine(release_mode="auto"): when ADAPT_RELEASE=1 silently snaps back to T0,
        # warmup_fallback (hold_passes=6) triggers automatically and rescues the seeded basin!
        def snap_then_hold_runner(arm_dir: Path, _jp: Path, seeds: List[int], samples: int, recycles: int, _steps: int, env_vars: Dict[str, str]):
            cifs = []
            for s in seeds:
                for k in range(samples):
                    p = arm_dir / f"ab_snap_seed{s}_sample{k}.cif"
                    if "phase0_t0" in str(arm_dir):
                        b_xyz = ca_b_t0
                    elif env_vars.get("AF3_STEER_ADAPT_RELEASE") == "1":
                        # Silent pass-4 adaptive snapback onto T0!
                        b_xyz = ca_b_snap
                    else:
                        # warmup_fallback holds the seeded orientation cleanly!
                        b_xyz = ca_b_seed + np.array([0.1, -0.1, 0.0])
                    _write_cif(p, {"A": (seq_a, ca_a, np.full(20, 90.0)), "B": (seq_b, b_xyz, np.full(12, 90.0))})
                    _write_summary(p, ["A", "B"], [[0.9, 0.80], [0.80, 0.9]], [[1.0, 1.8], [1.8, 1.0]])
                    cifs.append(p)
            if "AF3_STEER_DIAG_JSON" in env_vars:
                Path(env_vars["AF3_STEER_DIAG_JSON"]).write_text(
                    json.dumps({"stop_reason": "CONVERGED_PLATEAU", "p_star": 4, "r_stop": recycles, "clean_passes": recycles - 4, "passes": [], "keyframes": {}})
                )
            return cifs, 0.01

        sess = SteerSession(job_p, self.tmp / "sess_fb", model="openbind0", runner=snap_then_hold_runner)
        sess.init_t0(seeds=[42], samples=1)
        sess.basin_cifs["H_rot_seed"] = str(seed_cif)
        d_ref = sess.refine(["H_rot_seed"], seeds=[61], samples=1, release_mode="auto", hold_passes=6)
        self.assertEqual(d_ref["branches"][0]["why"]["code"], "VALIDATED_BY_UNBIASED_TRUNK")
        self.assertEqual(d_ref["branches"][0]["when"]["stop"], "WARMUP_CLEAN_TAIL")

    # ------------------------------------------------------------------
    # Audit 8: PTM (`modifications`) per-atom token grid & selector expansion
    # ------------------------------------------------------------------
    def test_audit8_ptm_per_atom_token_grid_and_selector_expansion(self) -> None:
        seq_a = "AEQDNSTVLAASEEQDNSTVLAAEQDNTAVLAAEQDNSTV"  # 40 aa (S at 12, T at 28)
        seq_b = "MVLSPADKTNVKAAYGKVGAHAGEYGAEAL"            # 30 aa (Y at 15)
        job_p = self.tmp / "ptm_complex.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "ptm_complex",
                    "sequences": [
                        {
                            "protein": {
                                "id": "A",
                                "sequence": seq_a,
                                "modifications": [
                                    {"ptmType": "SEP", "ptmPosition": 12},
                                    {"ptmType": "TPO", "ptmPosition": 28},
                                ],
                            }
                        },
                        {
                            "protein": {
                                "id": "B",
                                "sequence": seq_b,
                                "modifications": [
                                    {"ptmType": "CCD_PTR", "ptmPosition": 15},
                                ],
                            }
                        },
                        {"ligand": {"id": "C", "ccdCodes": ["ZN"]}},
                        {"ligand": {"id": "D", "ccdCodes": ["ATP"]}},
                    ],
                }
            )
        )
        onto = parse_job_ontology(job_p)
        # Chain A: 40 + (10-1) + (11-1) = 59 tokens; Chain B: 30 + (16-1) = 45 tokens; ZN=1; ATP=31 -> 136 total!
        self.assertEqual(onto["polymers"][0]["token_count"], 59)
        self.assertEqual(onto["polymers"][1]["token_count"], 45)
        self.assertEqual(onto["total_tokens"], 136)

        # Pre-flight token grid (even before T0 CIF exists!) must also equal 136 tokens
        tc_pre, tr_pre, tcomp_pre = build_token_grid(self.tmp / "nonexistent.cif", onto)
        self.assertEqual(len(tc_pre), 136)
        self.assertEqual(sum(1 for c, r in zip(tc_pre, tr_pre) if (c, r) == ("A", 12)), 10)
        self.assertEqual(sum(1 for c, r in zip(tc_pre, tr_pre) if (c, r) == ("A", 28)), 11)
        self.assertEqual(sum(1 for c, r in zip(tc_pre, tr_pre) if (c, r) == ("B", 15)), 16)

        # Now build a realistic T0 mmCIF with exact heavy-atom counts on SEP (10), TPO (11), PTR (16), ZN (1), ATP (31)
        ca_a = _helix_coords(40, (0.0, 0.0, 0.0))
        ca_b = _helix_coords(30, (22.0, 0.0, 0.0))
        # Write standard residues via _write_cif, then replace A:12, A:28, B:15 with exact PTM heavy-atom records
        base_cif = _write_cif(
            self.tmp / "ptm_base.cif",
            {"A": (seq_a, ca_a, np.full(40, 88.0)), "B": (seq_b, ca_b, np.full(30, 86.0))},
            {
                "C": ("ZN", np.array([[5.0, 5.0, 5.0]]), 92.0),
                "D": ("ATP", np.array([[8.0 + 0.4 * k, 6.0 + 0.3 * (k % 4), 4.0] for k in range(31)]), 85.0),
            },
        )
        filtered_lines = []
        for ln in base_cif.read_text().splitlines():
            toks = ln.split()
            if len(toks) >= 11 and toks[0] == "ATOM":
                ch_l, sq_l = toks[5], int(toks[6])
                if (ch_l == "A" and sq_l in (12, 28)) or (ch_l == "B" and sq_l == 15):
                    continue
            filtered_lines.append(ln)
        aid = 5000
        sep_names = ("N", "CA", "C", "O", "CB", "OG", "P", "O1P", "O2P", "O3P")
        for k, nm in enumerate(sep_names):
            pt = ca_a[11] + np.array([1.5 + 0.45 * k, 0.2 * (k % 3), 0.0])
            el = "P" if nm == "P" else nm[0]
            filtered_lines.append(f"HETATM {aid} {el} {nm} SEP A 12 {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 91.00")
            aid += 1
        tpo_names = ("N", "CA", "C", "O", "CB", "OG1", "CG2", "P", "O1P", "O2P", "O3P")
        for k, nm in enumerate(tpo_names):
            pt = ca_a[27] + np.array([1.5 + 0.45 * k, 0.2 * (k % 3), 0.0])
            el = "P" if nm == "P" else nm[0]
            filtered_lines.append(f"HETATM {aid} {el} {nm} TPO A 28 {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 89.00")
            aid += 1
        ptr_names = ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "P", "O1P", "O2P", "O3P")
        for k, nm in enumerate(ptr_names):
            pt = ca_b[14] + np.array([-1.5 - 0.45 * k, 0.2 * (k % 3), 0.0])
            el = "P" if nm == "P" else nm[0]
            filtered_lines.append(f"HETATM {aid} {el} {nm} PTR B 15 {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 93.00")
            aid += 1
        t0_cif = self.tmp / "ptm_t0.cif"
        t0_cif.write_text("\n".join(filtered_lines) + "\n")

        tc, tr, tcomp = build_token_grid(t0_cif, onto)
        self.assertEqual(len(tc), 136)
        atoms = parse_cif_atoms(t0_cif)
        _, _, atom_tok = map_atoms_to_tokens(atoms, tc, tr)
        rep = compute_token_rep_xyz(atoms, atom_tok, len(tc))
        pld = compute_token_plddt(atoms, atom_tok, len(tc))
        self.assertTrue(np.all(np.isfinite(rep)), "Every PTM atom-token must have finite 3D rep_xyz")
        self.assertTrue(np.all(pld > 80.0), "Every PTM atom-token must have mapped B-factor pLDDT")

        sasa = compute_relative_sasa(
            atoms, tc, tr, tcomp,
            polymer_chains={"A", "B"}, focal_chains={"B"},
        )
        ptr_toks_grid = [i for i, (c, r) in enumerate(zip(tc, tr)) if (c, r) == ("B", 15)]
        self.assertEqual(len(ptr_toks_grid), 16)
        self.assertGreater(float(np.mean(sasa[ptr_toks_grid])), 0.30)

        cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])
        comp = BioPriorCompiler(onto, t0_cif, tc, tr, tcomp, cmap, job_path=job_p)
        self.assertEqual(len(comp.resolve_selector("B:15")), 16)
        self.assertEqual(len(comp.resolve_selector("A:10-14")), 4 + 10)  # 4 std + 10 SEP tokens
        self.assertEqual(len(comp.resolve_selector('motif("A", "ASEE")')), 3 + 10)

        cspec = comp.compile(
            {
                "round_tag": "ptm_pull",
                "attract": [{"between": ["B:15", "A:12"], "peak": 2.8, "surface_only": False}],
            }
        )
        br = cspec.branches[0]
        self.assertEqual(br.bias_matrix.shape, (136, 136))
        self.assertEqual(br.n_pos, 16 * 10)

    # ------------------------------------------------------------------
    # Audit 9: detect_propeptide structured N-terminal domain guard & UniProt override
    # ------------------------------------------------------------------
    def test_audit9_propeptide_globular_domain_guard_and_uniprot_override(self) -> None:
        # 1. Cytosolic multi-domain protein (no signal peptide) with folded N-terminal Ubl-like domain (1..76),
        #    a dibasic KR at 75..76, and a chance 3-aa DSG/GSG motif downstream -> MUST NOT be flagged as propeptide!
        ubl_like = (
            "MIVFVRFNSSHGFPVEVDSDTSIFQLKEVVAKRQGVPADQLRVIFAGKELRNDWTVQNCDLDQQSIVHIVQRPWRK"  # 76 aa ending RK
            + "GQEATNATPLDFGAAADSGAAAEQDNSTVLAGASAGAEQDNSTVLA" * 4
        )
        self.assertEqual(detect_propeptide(ubl_like, t0_plddt=None, signal_end=0), [])
        pld_folded = np.full(len(ubl_like), 89.0, dtype=np.float32)
        self.assertEqual(detect_propeptide(ubl_like, t0_plddt=pld_folded, signal_end=0), [])

        job_ubl = self.tmp / "ubl_job.json"
        job_ubl.write_text(json.dumps({"name": "ubl_job", "sequences": [{"protein": {"id": "A", "sequence": ubl_like}}]}))
        dos_seq = probe_biology(job_ubl)
        self.assertEqual(dos_seq["chain_features"]["A"]["propeptide"], [])
        self.assertFalse(any("pro-peptide" in e["reason"].lower() for e in dos_seq["suggested_permanent_exclusions"]))

        # 2. Candidate zymogen sequence whose N-terminal pro-segment is actually a well-folded domain in T0 (pLDDT=91)
        #    must suppress propeptide when T0 is provided, while a disordered pro-segment (pLDDT=50) is detected!
        sig = "MLLLLLLLLLLLLLLLAASA"  # 20 aa
        pro_seg = "AEQDNSTAEQDNSTAEQDNSTAEQDNSTAEQDNSTAEQDNSTKRR"  # 45 aa
        mat_seg = "IVGGYTAEQDNSTVVVDTGSSNLWVPSVYCSSLACKNHN" + "AEQDNSTVLA" * 6
        z_seq = sig + pro_seg + mat_seg
        # Pre-T0 sequence-only with signal_end=20 -> detected
        self.assertGreater(len(detect_propeptide(z_seq, t0_plddt=None, signal_end=20)), 30)
        # Post-T0 with high pLDDT=91 across pro_seg -> suppressed!
        self.assertEqual(detect_propeptide(z_seq, t0_plddt=np.full(len(z_seq), 91.0), signal_end=20), [])
        # Post-T0 with disordered pro_seg (pLDDT=50) -> detected!
        pld_dis = np.full(len(z_seq), 88.0)
        pld_dis[20:65] = 50.0
        self.assertEqual(detect_propeptide(z_seq, t0_plddt=pld_dis, signal_end=20)[0], 21)

        # 3. Online explicit UniProt "Propeptide" feature populates propeptide cleanly
        job_up = self.tmp / "up_pro.json"
        job_up.write_text(
            json.dumps(
                {
                    "name": "up_pro",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": ubl_like, "unpairedMsa": f">q\n{ubl_like}\n>UniRef100_P12345\n{ubl_like}\n"}}
                    ],
                }
            )
        )

        def mock_uniprot(url: str) -> str:
            if "P12345.json" in url:
                return json.dumps(
                    {
                        "primaryAccession": "P12345",
                        "sequence": {"value": ubl_like},
                        "features": [
                            {
                                "type": "Propeptide",
                                "location": {"start": {"value": 1}, "end": {"value": 42}},
                                "description": "Activation peptide",
                                "evidences": [],
                            }
                        ],
                    }
                )
            return json.dumps({"results": []})

        dos_up = probe_biology(job_up, online=True, http_get=mock_uniprot)
        self.assertEqual(dos_up["chain_features"]["A"]["propeptide"], list(range(1, 43)))


if __name__ == "__main__":
    unittest.main()
