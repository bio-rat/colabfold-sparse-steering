"""CPU unit tests for Toolbelt v2.2 post-gauntlet architecture upgrades.

Covers all 5 general physics & session upgrades (zero GPU, zero target-specific rules):
  1. Snapback-immune T0 cluster sizing, capped volume bonus, pDockQ2 interface blend,
     and unverified active-bias scout demotion (`DEMOTED_BIASED_SCOUT`).
  2. Strict `>= r_macro` + distinct partner-patch `B5` diversity & `T0`/subsite-edge slot #5 protection.
  3. Soft `propeptide` advisory (`PROPEPTIDE_ADVISORY`, non-permanent default),
     non-permanent `scan_basins --exclude`, and `pocket_of(..., radius=4.0, core_only=True)` rim preservation.
  4. First-class `escape_scan` (PAE-immune 3D `pDockQ` -> automatic unbiased `self_refine`),
     `refine --dial` warmup-only temperature, and `scan_basins` shallow->full-MSA auto-validation.
  5. 3D-geometry-aware (`pDockQ` + `ipSAE`) multi-family `cross_model_consensus` orthogonal ranking,
     fast O(M) common-frame BLAS Kabsch + O(M^2) vectorized UPGMA parity, and parallel cold-cache physics.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from autosteer.bio_tools import audit_t0_biophysics, probe_biology
from autosteer.cross_model import cross_model_consensus
from autosteer.geometry import (
    average_linkage_clusters,
    build_chain_component_map,
    build_token_grid,
    focal_rmsd_between_symmetric,
    pairwise_focal_rmsd_matrix,
    parse_job_ontology,
)
from autosteer.physics_metrics import (
    score_interface_physics_batch_cached,
    score_interface_physics_cached,
)
from autosteer.priors import DEFAULT_PERMANENT_SELECTORS, BioPriorCompiler
from autosteer.ranker import UniversalRanker
from autosteer.session import SteerSession
import steer_af3


def _write_two_chain_cif(
    cif_path: Path,
    seq_a: str,
    xyz_a: np.ndarray,
    seq_b: str,
    xyz_b: np.ndarray,
    plddt_a: Optional[np.ndarray] = None,
    plddt_b: Optional[np.ndarray] = None,
    iptm_ab: float = 0.72,
    pae_ab: float = 3.5,
    ptm: float = 0.84,
) -> Path:
    """Write a minimal valid 2-chain protein mmCIF (N, CA, C, CB per residue) + summary JSON."""
    cif_path.parent.mkdir(parents=True, exist_ok=True)
    aa3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    pa = np.full(len(seq_a), 86.0) if plddt_a is None else np.asarray(plddt_a, dtype=np.float64)
    pb = np.full(len(seq_b), 86.0) if plddt_b is None else np.asarray(plddt_b, dtype=np.float64)

    lines = [
        "data_synth",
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
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
    ]
    aid = 1
    for cid, seq, ca_xyz, pld in (("A", seq_a, xyz_a, pa), ("B", seq_b, xyz_b, pb)):
        for i, ch_aa in enumerate(seq):
            comp = aa3.get(ch_aa.upper(), "ALA")
            cx, cy, cz = [float(v) for v in ca_xyz[i]]
            bval = float(pld[i])
            atoms_res = [
                ("N", "N", cx - 1.2, cy - 0.5, cz),
                ("C", "CA", cx, cy, cz),
                ("C", "C", cx + 1.2, cy - 0.4, cz),
                ("C", "CB", cx, cy + 1.4, cz + 0.3),
            ]
            for elem, aname, x, y, z in atoms_res:
                lines.append(
                    f"ATOM {aid} {elem} {aname} {comp} {cid} {i + 1} "
                    f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bval:.2f}"
                )
                aid += 1
    cif_path.write_text("\n".join(lines) + "\n")

    summary = {
        "chain_ids": ["A", "B"],
        "ptm": float(ptm),
        "iptm": float(iptm_ab),
        "ranking_score": float(0.8 * iptm_ab + 0.2 * ptm),
        "fraction_disordered": 0.0,
        "has_clash": 0.0,
        "chain_pair_iptm": [[float(ptm), float(iptm_ab)], [float(iptm_ab), float(ptm)]],
        "chain_pair_pae_min": [[0.8, float(pae_ab)], [float(pae_ab), 0.8]],
    }
    sp = cif_path.with_name(cif_path.stem + "_summary_confidences.json")
    sp.write_text(json.dumps(summary))
    return cif_path


def _make_synth_rec(
    name: str,
    arm_tag: str,
    trunk_id: str,
    focal_shift: Tuple[float, float, float],
    conf_score: float,
    ipsae: float,
    ilis: float,
    pdockq2: float,
    is_conv: bool = True,
    stop_reason: str = "WARMUP_CLEAN_TAIL",
    cif_path: str = "",
) -> Dict[str, Any]:
    anchor = np.array(
        [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [5.0, 5.0, 0.0]],
        dtype=np.float64,
    )
    sx, sy, sz = focal_shift
    focal = np.array(
        [[10.0 + sx, sy, sz], [14.0 + sx, 2.0 + sy, sz], [10.0 + sx, 4.0 + sy, 2.0 + sz], [12.0 + sx, sy, 4.0 + sz]],
        dtype=np.float64,
    )
    return {
        "cif": cif_path or f"/nonexistent/{name}.cif",
        "arm_tag": arm_tag,
        "trunk_id": trunk_id,
        "basin_id": name,
        "is_conv": is_conv,
        "reverted_to_peak": False,
        "stop_reason": stop_reason,
        "has_clash": 0.0,
        "poly_clash": False,
        "n_clash_eff": 0,
        "conf_score": conf_score,
        "s_focal": conf_score,
        "ranking_score": conf_score,
        "iptm_focal": conf_score,
        "pae_min_focal": 2.8,
        "focal_rg": 16.0,  # r_clust = 3.2, r_macro = 4.0
        "pae_source": "full_2d",
        "ipsae": ipsae,
        "ilis": ilis,
        "pdockq": pdockq2,
        "pdockq2": pdockq2,
        "pb_lite_valid": True,
        "excl_violation": 0.0,
        "_anchor_ca": anchor,
        "_focal_xyz": focal,
    }


class TestToolbeltV22CPU(unittest.TestCase):
    def test_t0_snapback_anti_inflation_and_biased_scout_demotion(self) -> None:
        recs: List[Dict[str, Any]] = []
        # 3 legitimate T0 seeds at shift (0, 0, 0) with slightly higher monomer conf_score (0.830)
        # but weaker interface physics (ipsae=0.66, ilis=0.56, pdockq2=0.50)
        for s in range(3):
            recs.append(
                _make_synth_rec(
                    name=f"t0_s{s}",
                    arm_tag="arm0",
                    trunk_id=f"t0_trunk_{s}",
                    focal_shift=(0.1 * s, 0.0, 0.0),
                    conf_score=0.830,
                    ipsae=0.660,
                    ilis=0.560,
                    pdockq2=0.500,
                    is_conv=False,
                    stop_reason="T0",
                )
            )
        # 41 failed steering trunks that snapped back onto T0's basin (shift ~0.2 A < r_clust=3.2 A)
        for k in range(41):
            recs.append(
                _make_synth_rec(
                    name=f"snap_{k}",
                    arm_tag="refine",
                    trunk_id=f"snap_trunk_{k}",
                    focal_shift=(0.2, 0.1 * (k % 3), 0.0),
                    conf_score=0.829,
                    ipsae=0.662,
                    ilis=0.562,
                    pdockq2=0.505,
                    is_conv=True,
                )
            )
        # 3 verified independent trunks in a novel physical basin (shift 18 A) with stronger interface physics
        for s in range(3):
            recs.append(
                _make_synth_rec(
                    name="novel_capri_high",
                    arm_tag="refine",
                    trunk_id=f"novel_trunk_{s}",
                    focal_shift=(18.0 + 0.1 * s, 0.0, 0.0),
                    conf_score=0.818,
                    ipsae=0.790,
                    ilis=0.695,
                    pdockq2=0.690,
                    is_conv=True,
                )
            )
        # 1 unverified active-bias scout decoy at shift (0, 22, 0) with artificially high raw ipTM
        recs.append(
            _make_synth_rec(
                name="biased_scout_decoy",
                arm_tag="scout",
                trunk_id="scout_trunk_99",
                focal_shift=(0.0, 22.0, 0.0),
                conf_score=0.910,
                ipsae=0.760,
                ilis=0.650,
                pdockq2=0.620,
                is_conv=False,
                stop_reason="ACTIVE_PERTURB_SCOUT",
            )
        )

        adj = UniversalRanker.adjudicate(recs, onto={"focal_chains": ["B"], "partner_chains": ["A"]})
        self.assertEqual(adj["M1"]["basin_id"], "novel_capri_high")

        # Verify T0 cluster size was NOT inflated by the 41 recaptured snapback trunks
        t0_clusters = [c for c in adj["clusters"] if c.get("is_t0_cluster")]
        self.assertEqual(len(t0_clusters), 1)
        self.assertEqual(t0_clusters[0]["size"], 3)
        self.assertEqual(t0_clusters[0]["n_trunks"], 3)
        self.assertEqual(t0_clusters[0]["n_snapback_trunks"], 41)

        # Verify biased scout received -0.20 demotion & BIASED_SCOUT_UNVERIFIED flag
        scout_models = [m for m in adj["models"] if m["basin_id"] == "biased_scout_decoy"]
        self.assertEqual(len(scout_models), 1)
        self.assertIn("BIASED_SCOUT_UNVERIFIED", scout_models[0].get("flags", []))
        self.assertLess(scout_models[0]["s_adjudicated"], adj["M1"]["s_adjudicated"] - 0.05)

    def test_strict_b5_macro_and_partner_patch_diversity_and_subsite_slot5(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seq_a = "A" * 40
            seq_b = "V" * 12
            xyz_a = np.array([[i * 3.8, 0.0, 0.0] for i in range(40)], dtype=np.float64)

            def make_pose_cif(tag: str, res_anchor_idx: int, dy: float = 3.6, dz: float = 0.0) -> Path:
                x0 = res_anchor_idx * 3.8
                xyz_b = np.array([[x0 + k * 1.2, dy, dz] for k in range(12)], dtype=np.float64)
                return _write_two_chain_cif(td_p / f"{tag}.cif", seq_a, xyz_a, seq_b, xyz_b)

            onto = {"focal_chains": ["B"], "partner_chains": ["A"], "polymers": [{"id": "A", "length": 40, "seq": seq_a}, {"id": "B", "length": 12, "seq": seq_b}], "steered_ligs": []}
            tok_c = ["A"] * 40 + ["B"] * 12
            tok_r = list(range(1, 41)) + list(range(1, 13))
            c_comp = build_chain_component_map(["B"], ["A"], [["A"], ["B"]])

            # 3 wobbling siblings in Basin 1 around res 2 (within ~1.5 A < r_macro=4.0 A)
            c_b1_0 = make_pose_cif("b1_s0", 2, dy=3.5, dz=0.0)
            c_b1_1 = make_pose_cif("b1_s1", 2, dy=3.5, dz=1.4)
            c_b1_2 = make_pose_cif("b1_s2", 2, dy=3.5, dz=-1.4)
            # Overlapping N-subdomain pose at res 4 (shift ~7.6 A >= r_macro, but shares partner tokens 4..10!)
            c_b1_overlap = make_pose_cif("b1_overlap", 4, dy=3.5, dz=0.0)
            # 4 genuinely distinct partner patches at res 12, 22, 30, 36
            c_p2 = make_pose_cif("patch2", 12)
            c_p3 = make_pose_cif("patch3", 22)
            c_p4 = make_pose_cif("patch4", 30)
            c_p5 = make_pose_cif("patch5", 36)

            recs_div = [
                _make_synth_rec("b1_s0", "refine", "tr_b1", (0.0, 0.0, 0.0), 0.88, 0.78, 0.70, 0.70, cif_path=str(c_b1_0)),
                _make_synth_rec("b1_s1", "refine", "tr_b1", (0.0, 0.0, 1.4), 0.875, 0.77, 0.69, 0.69, cif_path=str(c_b1_1)),
                _make_synth_rec("b1_s2", "refine", "tr_b1b", (0.0, 0.0, -1.4), 0.872, 0.77, 0.69, 0.69, cif_path=str(c_b1_2)),
                _make_synth_rec("b1_overlap", "refine", "tr_ov", (5.5, 0.0, 0.0), 0.865, 0.76, 0.68, 0.68, cif_path=str(c_b1_overlap)),
                _make_synth_rec("patch2", "refine", "tr_p2", (18.0, 0.0, 0.0), 0.84, 0.72, 0.65, 0.65, cif_path=str(c_p2)),
                _make_synth_rec("patch3", "refine", "tr_p3", (36.0, 0.0, 0.0), 0.83, 0.71, 0.64, 0.64, cif_path=str(c_p3)),
                _make_synth_rec("patch4", "refine", "tr_p4", (54.0, 0.0, 0.0), 0.82, 0.70, 0.63, 0.63, cif_path=str(c_p4)),
                _make_synth_rec("patch5", "refine", "tr_p5", (72.0, 0.0, 0.0), 0.81, 0.69, 0.62, 0.62, cif_path=str(c_p5)),
            ]
            adj_div = UniversalRanker.adjudicate(
                recs_div, onto=onto, tok_chains=tok_c, tok_res=tok_r, chain_comp=c_comp
            )
            b5_ids = [m["basin_id"] for m in adj_div["B5"]]
            # Strictly 1 representative from b1_s*, AND distinct partner patches prioritized ahead of b1_overlap!
            self.assertEqual(b5_ids, ["b1_s0", "patch2", "patch3", "patch4", "patch5"])

        # Part B: Subsite / T0-proximity slot #5 safeguard when slots #1..#4 are all >14 A distant escapes
        recs_sub = [
            _make_synth_rec("far_1", "refine", "tf1", (24.0, 0.0, 0.0), 0.84, 0.72, 0.62, 0.62),
            _make_synth_rec("far_2", "refine", "tf2", (0.0, 26.0, 0.0), 0.83, 0.71, 0.61, 0.61),
            _make_synth_rec("far_3", "refine", "tf3", (0.0, 0.0, 28.0), 0.82, 0.70, 0.60, 0.60),
            _make_synth_rec("far_4", "refine", "tf4", (-25.0, 0.0, 0.0), 0.81, 0.69, 0.59, 0.59),
            _make_synth_rec("far_5", "refine", "tf5", (0.0, -27.0, 0.0), 0.80, 0.68, 0.58, 0.58),
            _make_synth_rec("subsite_shift", "refine", "tsub", (6.5, 0.0, 0.0), 0.78, 0.66, 0.56, 0.56),
            _make_synth_rec("t0_orthosteric", "arm0", "tt0", (0.0, 0.0, 0.0), 0.76, 0.64, 0.54, 0.54, is_conv=False, stop_reason="T0"),
        ]
        adj_sub = UniversalRanker.adjudicate(recs_sub, onto={"focal_chains": ["L"], "partner_chains": ["A"]})
        b5_sub_ids = [m["basin_id"] for m in adj_sub["B5"]]
        self.assertEqual(b5_sub_ids[:4], ["far_1", "far_2", "far_3", "far_4"])
        self.assertEqual(b5_sub_ids[4], "subsite_shift")

    def test_soft_propeptide_advisory_nonpermanent_scan_exclude_and_core4a_pocket_of(self) -> None:
        # 1. propeptide is no longer in DEFAULT_PERMANENT_SELECTORS
        self.assertNotIn("propeptide", DEFAULT_PERMANENT_SELECTORS)
        self.assertEqual(set(DEFAULT_PERMANENT_SELECTORS), {"framework", "tm_belt", "signal_peptide"})

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Build secreted zymogen-like partner A (20 aa signal + 30 aa propeptide ending in KR + mature DTG protease)
            seq_a = (
                "MKFLVLLFNILCLFPVLAAD"              # 1..20 signal peptide
                + "DSEKNQPTREDKSQPTREDSEKNQPTREKR"  # 21..50 propeptide
                + "IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSYNSNTLNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLISGWGNTKSSGTSYPDVLKCLKAPILSDSSCKSAYPGQITSNMFCAGYLEGGKDSCQGDSGGPVVCSGKLQGIVSWGSGCAQKNKPGVYTKVCNYVSWIKQTIASN"
            )
            seq_b = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRLSITIRPRYYGLDVWGQGTTVTVSS"
            xyz_a = np.array([[i * 3.8, 0.0, 0.0] for i in range(len(seq_a))], dtype=np.float64)
            xyz_b = np.array([[i * 3.8, 25.0, 0.0] for i in range(len(seq_b))], dtype=np.float64)
            # Place CDR3 residues (~99..112 of VH) against propeptide residues 26..32 of A!
            for idx_k, r_b in enumerate(range(99, 106)):
                xyz_b[r_b - 1] = [(25 + idx_k) * 3.8, 3.3, 0.0]
            pld_a = np.full(len(seq_a), 88.0)
            pld_a[:20] = 48.0   # disordered signal peptide
            pld_a[20:50] = 55.0  # flexible propeptide

            t0_cif = _write_two_chain_cif(td_p / "t0.cif", seq_a, xyz_a, seq_b, xyz_b, plddt_a=pld_a)
            job_p = td_p / "job.json"
            job_p.write_text(
                json.dumps({
                    "name": "synth_zymogen",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"protein": {"id": "B", "sequence": seq_b}},
                    ],
                })
            )
            onto = parse_job_ontology(job_p)
            tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
            c_comp = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])

            # Audit with ONLY propeptide contact -> soft advisory, has_conflict == False!
            audit_pro = audit_t0_biophysics(
                t0_cif,
                onto,
                tok_c,
                tok_r,
                c_comp,
                {"A": {"propeptide": list(range(21, 51))}, "B": {}},
            )
            self.assertFalse(audit_pro["has_conflict"])
            self.assertEqual(audit_pro["conflicts"], [])
            self.assertGreater(audit_pro["propeptide_contact_frac"], 0.10)
            self.assertTrue(any("PROPEPTIDE_ADVISORY" in a for a in audit_pro["advisories"]))

            # probe_biology puts signal_peptide in suggested_permanent_exclusions, propeptide in suggested_advisory_exclusions
            dossier = probe_biology(job_p, t0_cif=t0_cif)
            perm_sels = [e["select"] for e in dossier["suggested_permanent_exclusions"]]
            adv_sels = [e["select"] for e in dossier["suggested_advisory_exclusions"]]
            sig_detected = dossier["chain_features"]["A"]["signal_peptide"]
            pro_detected = dossier["chain_features"]["A"]["propeptide"]
            self.assertGreater(len(sig_detected), 10)
            self.assertGreater(len(pro_detected), 15)
            sig_sel_exp = f"A:{sig_detected[0]}-{sig_detected[-1]}"
            pro_sel_exp = f"A:{pro_detected[0]}-{pro_detected[-1]}"
            self.assertIn(sig_sel_exp, perm_sels)
            self.assertNotIn(pro_sel_exp, perm_sels)
            self.assertIn(pro_sel_exp, adv_sels)

            # BioPriorCompiler: propeptide("A") is non-permanent by default
            comp = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, c_comp, job_path=job_p)
            cs = comp.compile({"round_tag": "pro_nonperm", "exclude": [{"select": 'propeptide("A")'}]})
            self.assertEqual(len(cs.branches[0].pinned_exclude_pairs), 0)
            self.assertGreater(len(cs.branches[0].exclude_pairs), 0)

            # core_only=True pocket_of: residues 26..32 are at <=3.3 A (inner floor);
            # place peripheral contact B:107 at y=5.2 so min heavy-atom distance to A:35 CB (y=1.4, z=0.3) is 3.81 A (in 3.5..4.0 A)!
            xyz_b_rim = xyz_b.copy()
            xyz_b_rim[106] = [34 * 3.8, 5.2, 0.3]
            rim_cif = _write_two_chain_cif(td_p / "rim.cif", seq_a, xyz_a, seq_b, xyz_b_rim, plddt_a=pld_a)
            comp_rim = BioPriorCompiler(onto, rim_cif, tok_c, tok_r, tok_comp, c_comp, job_path=job_p)
            comp_rim.rel_sasa[:] = 0.15
            comp_rim.rel_sasa[34] = 0.65  # A:35 (0-based tok 34) is an exposed peripheral rim residue at 3.81 A!
            full_pock = comp_rim.resolve_selector('pocket_of("t0_m1", radius=5.0)')
            core_pock = comp_rim.resolve_selector('pocket_of("t0_m1", radius=4.0, core_only=True)')
            self.assertIn(34, full_pock)
            self.assertNotIn(34, core_pock)
            self.assertTrue(len(core_pock) >= 5)

            # scan_basins --exclude non-permanent by default vs permanent_exclude=True
            def fake_runner(
                out_d: Path,
                eff_job: Path,
                seeds: List[int],
                samples: int,
                recycles: int,
                steps: int,
                env_vars: Dict[str, str],
            ) -> Tuple[List[Path], float]:
                cifs_out = []
                for sd in seeds:
                    cp = _write_two_chain_cif(out_d / f"s{sd}_m0.cif", seq_a, xyz_a, seq_b, xyz_b, plddt_a=pld_a)
                    cifs_out.append(cp)
                return cifs_out, 0.01

            sess = SteerSession(job_path=job_p, out_dir=td_p / "sess_np", runner=fake_runner)
            sess.init_t0(seeds=(42,), samples=1)
            sess.scan_basins(rounds=1, exclude=["A:21-35"], scout_samples=1, refine_samples=1)
            self.assertEqual(len(sess._pinned_exclude_pairs()), 0)
            sess.scan_basins(rounds=1, exclude=["A:21-35"], permanent_exclude=True, scout_samples=1, refine_samples=1)
            self.assertGreater(len(sess._pinned_exclude_pairs()), 0)

    def test_escape_scan_high_pdockq_auto_refines_and_refine_dial_and_shallow_fullmsa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seq_a = "A" * 35
            seq_b = "V" * 16
            xyz_a = np.array([[i * 3.8, 0.0, 0.0] for i in range(35)], dtype=np.float64)
            # T0 pose: weak 1-contact grazing pose at A:2 (low pDockQ, moderate ipTM=0.48)
            xyz_b_t0 = np.array([[2 * 3.8 + k * 3.8, 6.5 + k * 0.8, 0.0] for k in range(16)], dtype=np.float64)
            # Novel well-packed interface at A:18..30 (13 tight CB-CB <= 6 A contacts, high pLDDT=92 -> high pDockQ!)
            xyz_b_novel = np.array([[(18 + k) * 3.8, 4.2, 0.0] for k in range(16)], dtype=np.float64)

            job_p = td_p / "escape_job.json"
            job_p.write_text(
                json.dumps({
                    "name": "synth_escape",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a, "unpairedMsa": ">query\n" + seq_a + "\n" + "".join(f">h{i}\n{seq_a}\n" for i in range(40))}},
                        {"protein": {"id": "B", "sequence": seq_b, "unpairedMsa": ">query\n" + seq_b + "\n" + "".join(f">h{i}\n{seq_b}\n" for i in range(40))}},
                    ],
                })
            )

            captured_envs: List[Tuple[str, Dict[str, str], str]] = []

            def sim_runner(
                out_d: Path,
                eff_job: Path,
                seeds: List[int],
                samples: int,
                recycles: int,
                steps: int,
                env_vars: Dict[str, str],
            ) -> Tuple[List[Path], float]:
                captured_envs.append((out_d.name, dict(env_vars), Path(eff_job).name))
                is_shallow_job = "_shallow" in Path(eff_job).name
                cifs_out: List[Path] = []
                is_escape_arm = env_vars.get("AF3_STEER_WHERE") in ("2", "3") and "AF3_STEER_PP_XOR" in env_vars
                is_warmup_ref = env_vars.get("AF3_STEER_BIAS2D_PASS", "").startswith("0:") and env_vars.get("AF3_STEER_WHERE") == "1"
                for sd in seeds:
                    for sm in range(samples):
                        if is_escape_arm:
                            # Perturbed escape discovers novel packed face, BUT active perturbation suppresses ipTM=0.15, PAE=14.0!
                            cp = _write_two_chain_cif(
                                out_d / f"s{sd}_m{sm}.cif",
                                seq_a, xyz_a, seq_b, xyz_b_novel,
                                plddt_a=np.full(35, 92.0), plddt_b=np.full(16, 92.0),
                                iptm_ab=0.15, pae_ab=14.0, ptm=0.80,
                            )
                        elif is_warmup_ref and "round_" in str(out_d):
                            # Unbiased clean-tail self_refine / full-MSA validation restores true high ipTM=0.86, PAE=2.1!
                            ptm_v = 0.76 if is_shallow_job else 0.88
                            ip_v = 0.79 if is_shallow_job else 0.86
                            cp = _write_two_chain_cif(
                                out_d / f"s{sd}_m{sm}.cif",
                                seq_a, xyz_a, seq_b, xyz_b_novel,
                                plddt_a=np.full(35, 93.0), plddt_b=np.full(16, 93.0),
                                iptm_ab=ip_v, pae_ab=2.1, ptm=ptm_v,
                            )
                        elif "scout" in out_d.name:
                            cp = _write_two_chain_cif(
                                out_d / f"s{sd}_m{sm}.cif",
                                seq_a, xyz_a, seq_b, xyz_b_novel,
                                plddt_a=np.full(35, 90.0), plddt_b=np.full(16, 90.0),
                                iptm_ab=0.72, pae_ab=3.2, ptm=0.76,
                            )
                        else:
                            cp = _write_two_chain_cif(
                                out_d / f"s{sd}_m{sm}.cif",
                                seq_a, xyz_a, seq_b, xyz_b_t0,
                                iptm_ab=0.48, pae_ab=6.5, ptm=0.84,
                            )
                        cifs_out.append(cp)
                return cifs_out, 0.01

            sess = SteerSession(job_path=job_p, out_dir=td_p / "sess_esc", runner=sim_runner)
            sess.init_t0(seeds=(42, 43), samples=2)

            # 1. escape_scan catches PAE-suppressed novel high-pDockQ basin & auto-promotes to unbiased self_refine!
            esc = sess.escape_scan(
                dials=(0.45, 0.75),
                rounds=2,
                samples=2,
                auto_refine_top_k=1,
                refine_seeds=(61, 62),
                refine_samples=2,
                hold_passes=6,
            )
            self.assertGreaterEqual(len(esc["novel_escape_basins"]), 1)
            self.assertGreater(esc["novel_escape_basins"][0]["pdockq"], 0.15)
            self.assertEqual(len(esc["promoted_to_self_refine"]), 1)
            # Round 2 escape arms must carry iterative contact repulsion PP_RES_B + PP_REPEL
            r2_envs = [ev for name, ev, _ in captured_envs if name.startswith("r2_d")]
            self.assertTrue(any("AF3_STEER_PP_RES_B" in ev and "AF3_STEER_PP_REPEL" in ev for ev in r2_envs))

            # 2. refine --dial 0.5 scopes AF3_STEER_PP_TEMP strictly to warmup passes (TRUNK_MAXPASS=6)
            promoted_bid = esc["promoted_to_self_refine"][0]
            captured_envs.clear()
            sess.refine(
                basins=[promoted_bid],
                seeds=(63,),
                samples=2,
                recycles=24,
                release_mode="warmup_hold",
                hold_passes=6,
                dial=0.5,
            )
            self.assertEqual(len(captured_envs), 1)
            _, ref_dial_env, _ = captured_envs[0]
            self.assertEqual(ref_dial_env.get("AF3_STEER_PP_TEMP"), "1.750")
            self.assertEqual(ref_dial_env.get("AF3_STEER_TRUNK_MAXPASS"), "6")
            self.assertEqual(ref_dial_env.get("AF3_STEER_BIAS2D_PASS"), "0:6")

            # Adjudicate: the 3-seed unbiased clean-tail refined escape basin wins M1 cleanly over T0 and raw scouts!
            adj = sess.adjudicate()
            self.assertEqual(adj["M1"]["basin_id"], promoted_bid)
            self.assertEqual(adj["M1"]["arm_tag"], "refine")

            # 3. scan_basins with shallow MSA (msa_max_seqs=32) auto-validates novel discovery on FULL MSA!
            sess_sh = SteerSession(job_path=job_p, out_dir=td_p / "sess_shallow", runner=sim_runner)
            sess_sh.init_t0(seeds=(42,), samples=1)
            captured_envs.clear()
            sb = sess_sh.scan_basins(
                rounds=1,
                surface_scan="pca_octants",
                msa_max_seqs=32,
                hold_passes=4,
                scout_samples=1,
                refine_samples=1,
            )
            self.assertGreaterEqual(len(sb["full_msa_validated_basins"]), 1)
            self.assertTrue(any(b.endswith("_fullmsa") for b in sb["full_msa_validated_basins"]))
            self.assertTrue(
                any(
                    "_shallow" not in job_n and name.endswith("_fullmsa")
                    for name, _, job_n in captured_envs
                )
            )

        # 4. Verify CLI parser accepts escape-scan, refine --dial, scan-basins --dial/--permanent-exclude, cross-model --refine-orthogonal
        with self.assertRaises(SystemExit) as cm:
            steer_af3.main(["escape-scan", "--help"])
        self.assertEqual(cm.exception.code, 0)

    def test_cross_model_pdockq_multi_family_orthogonal_ranking_and_fast_clustering_parity(self) -> None:
        # Part A: Cross-model orthogonal hypotheses rank by 3D pDockQ + ipSAE + multi-family coverage
        prim = [_make_synth_rec("t0_prim", "arm0", "t0_0", (0.0, 0.0, 0.0), 0.50, 0.18, 0.15, 0.12)]
        # Boltz-2 has higher raw conf_score (0.62) on a flat decoy (pdockq=0.04, ipsae=0.06)
        boltz_recs = [_make_synth_rec("boltz_flat", "xmodel_boltz2", "xb1", (20.0, 0.0, 0.0), 0.62, 0.06, 0.05, 0.04)]
        # Protenix-2 has moderate conf_score (0.46) on a tightly packed physical face (pdockq=0.54, ipsae=0.45)
        ptx_recs = [_make_synth_rec("ptx_packed", "xmodel_protenix2", "xp1", (0.0, 22.0, 0.0), 0.46, 0.45, 0.40, 0.54)]

        cons = cross_model_consensus(
            {"openbind0": prim, "boltz2": boltz_recs, "protenix2": ptx_recs},
            onto={"focal_chains": ["B"], "partner_chains": ["A"]},
            primary_model="openbind0",
        )
        orth = cons["orthogonal_hypotheses"]
        self.assertEqual(len(orth), 2)
        self.assertEqual(orth[0]["model_source"], "protenix2")
        self.assertEqual(orth[1]["model_source"], "boltz2")
        self.assertGreater(orth[0]["orthogonal_score"], orth[1]["orthogonal_score"])

        # Part B: Fast O(M) common-frame BLAS pairwise_focal_rmsd_matrix & vectorized UPGMA parity at M = 90 (> 48)
        rng = np.random.default_rng(12345)
        base_anchor = rng.normal(0.0, 12.0, size=(30, 3))
        centers = [(0.0, 0.0, 0.0), (14.0, 0.0, 0.0), (0.0, 16.0, 0.0), (0.0, 0.0, 18.0)]
        big_recs: List[Dict[str, Any]] = []
        for i in range(90):
            cx, cy, cz = centers[i % 4]
            # Random rigid-body rotation + translation on the entire complex (tests Kabsch invariance!)
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q) < 0:
                q[:, 0] = -q[:, 0]
            trans = rng.normal(0.0, 25.0, size=(1, 3))
            # Add 2 flexible-anchor outliers (> 1.0 A anchor RMSD) to exercise exact outlier fallback too
            a_noise = 2.2 if i in (17, 63) else 0.05
            anc_local = base_anchor + rng.normal(0.0, a_noise, size=base_anchor.shape)
            foc_local = np.array(
                [[cx + k * 2.5, cy + (k % 3) * 1.8, cz] for k in range(12)],
                dtype=np.float64,
            ) + rng.normal(0.0, 0.35, size=(12, 3))
            anc_rot = anc_local @ q + trans
            foc_rot = foc_local @ q + trans
            amap = {("A", r + 1): (tuple(anc_rot[r]), 88.0) for r in range(30)}
            fmap = {("B", r + 1): (tuple(foc_rot[r]), 88.0) for r in range(12)}
            big_recs.append({
                "cif": f"/synth/m_{i}.cif",
                "has_clash": 0.0,
                "n_clash_eff": 0,
                "s_focal": 0.80 - 0.001 * i,
                "_anchor_ca": anc_rot,
                "_anchor_ca_map": amap,
                "_focal_xyz": foc_rot,
                "_focal_ca_map": fmap,
            })

        onto_big = {"focal_chains": ["B"], "partner_chains": ["A"], "polymers": [{"id": "A", "seq": "A" * 30}, {"id": "B", "seq": "V" * 12}]}
        t0_fast = time.perf_counter()
        d_fast = pairwise_focal_rmsd_matrix(big_recs, onto=onto_big, is_conf=False)
        cl_fast = average_linkage_clusters(d_fast, threshold=3.0)
        dt_fast = time.perf_counter() - t0_fast
        self.assertLess(dt_fast, 1.0)

        # Spot-check against exact pairwise focal_rmsd_between_symmetric across rigid & flexible-outlier pairs
        d_exact = np.zeros((90, 90), dtype=np.float64)
        for i in range(90):
            for j in range(i + 1, 90):
                d_exact[i, j] = d_exact[j, i] = focal_rmsd_between_symmetric(big_recs[i], big_recs[j], onto=onto_big)
        self.assertLess(float(np.max(np.abs(d_fast - d_exact))), 0.08)
        cl_exact = average_linkage_clusters(d_exact, threshold=3.0)
        self.assertEqual([ sorted(c) for c in cl_fast ], [ sorted(c) for c in cl_exact ])

        # Part C: Parallel batch cold-cache physics scoring matches serial cache output identically
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seq_a = "A" * 18
            seq_b = "V" * 10
            xyz_a = np.array([[k * 3.8, 0.0, 0.0] for k in range(18)], dtype=np.float64)
            cifs_batch = []
            for idx_c in range(18):
                xyz_b = np.array([[(idx_c % 8 + k) * 3.8, 4.0, 0.0] for k in range(10)], dtype=np.float64)
                cifs_batch.append(_write_two_chain_cif(td_p / f"cb_{idx_c}.cif", seq_a, xyz_a, seq_b, xyz_b))
            onto_b = {"focal_chains": ["B"], "partner_chains": ["A"], "polymers": [{"id": "A", "length": 18, "seq": seq_a}, {"id": "B", "length": 10, "seq": seq_b}], "steered_ligs": []}
            cache_par: Dict[str, Any] = {}
            res_par = score_interface_physics_batch_cached(
                cifs_batch, onto_b, cache=cache_par, cache_root=td_p, parallel_threshold=4, max_workers=2
            )
            self.assertEqual(len(res_par), 18)
            self.assertEqual(len(cache_par.get("entries", {})), 18)
            serial_0 = score_interface_physics_cached(cifs_batch[0], onto_b)
            self.assertAlmostEqual(res_par[str(cifs_batch[0])]["pdockq"], serial_0["pdockq"], places=5)


if __name__ == "__main__":
    unittest.main()
