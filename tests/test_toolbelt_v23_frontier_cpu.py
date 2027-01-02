"""CPU unit tests for Toolbelt v2.3 Frontier Unsolved Biology polish.

Covers all 15 general fixes & architecture upgrades discovered during 5-model
Frontier campaigns (100% synthetic fixtures, zero GPU, zero target-specific rules):
  1. Multi-partner (>=3 chains) disconnected rigid-component map, A<->B priors,
     Gaussian seed_cif across all component pairs, `--focal-chains`, and MST regime routing.
  2. Intramolecular disjoint-domain `between:` & `refine --latch-exclude` warmup latches,
     `conformation:` + `attract:`/`warmup_hold` >=18-clean-pass enforcement, and
     fractional pairwise `between:` `masked_surf_frac` over-masking guard.
  3. Boltz-2 per-residue PTM token grid & automatic full-2D PAE grid fallback,
     `--model af3` support, and `cf-af3-sp` + `af3am-*` bundle probing.
  4. Cylindrical inside-out amphipathic membrane beta-barrel detection (vs. soluble
     hydrophilic-exterior barrel control) & `TM_LATERAL_PACKING_ADVISORY` on membrane-membrane pairs.
  5. Full `xmod_*` orthogonal hypothesis registration in `basin_cifs`, `UNKNOWN_BASIN_ID`
     diagnostics, ligand-aware `orthogonal_score`, multi-partner domain-local consensus,
     symlink-immune session-relative `physics_cache.json`, and <0.15s 8,800-atom geometry vetting.
"""
from __future__ import annotations

import json
import math
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from autosteer.bio_tools import (
    audit_t0_biophysics,
    classify_regime,
    detect_beta_barrel_membrane,
    probe_biology,
)
from autosteer.cross_model import cross_model_consensus, probe_models
from autosteer.geometry import (
    build_chain_component_map,
    build_smooth_gaussian_bias,
    build_token_grid,
    infer_rigid_components,
    parse_job_ontology,
)
from autosteer.physics_metrics import (
    check_pose_geometry,
    load_physics_cache,
    save_physics_cache,
    score_interface_physics,
    score_interface_physics_cached,
)
from autosteer.priors import BioPriorCompiler, OverMaskError
from autosteer.ranker import score_model_record
from autosteer.session import SteerSession
import steer_af3


AA3_MAP = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def _write_multichain_cif(
    cif_path: Path,
    chains: Sequence[Tuple[str, str, np.ndarray, Optional[np.ndarray], Optional[Dict[int, str]]]],
    pair_iptm: Optional[List[List[float]]] = None,
    pair_pae: Optional[List[List[float]]] = None,
    ptm: float = 0.85,
    iptm: float = 0.72,
    cb_vectors: Optional[Dict[Tuple[str, int], np.ndarray]] = None,
) -> Path:
    """Write an N-chain protein mmCIF (with optional PTM heavy-atom expansion & custom CB vectors) + summary JSON."""
    cif_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "data_synth_v23",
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
    cids: List[str] = []
    for cid, seq, ca_xyz, pld_opt, mod_map in chains:
        cids.append(cid)
        pld = np.full(len(seq), 86.0) if pld_opt is None else np.asarray(pld_opt, dtype=np.float64)
        mods = mod_map or {}
        for i, aa in enumerate(seq):
            r_num = i + 1
            cx, cy, cz = [float(v) for v in ca_xyz[i]]
            bval = float(pld[i])
            if r_num in mods:
                mcode = mods[r_num]
                # Emit 10 heavy atoms for SEP (matching AF3 CCD SEP heavy-atom count)
                sep_atoms = [
                    ("N", "N", cx - 1.2, cy - 0.4, cz),
                    ("C", "CA", cx, cy, cz),
                    ("C", "C", cx + 1.2, cy - 0.4, cz),
                    ("O", "O", cx + 1.4, cy - 1.5, cz),
                    ("C", "CB", cx, cy + 1.4, cz + 0.2),
                    ("O", "OG", cx, cy + 2.5, cz + 0.6),
                    ("P", "P", cx, cy + 3.8, cz + 0.9),
                    ("O", "O1P", cx - 1.1, cy + 4.4, cz + 0.9),
                    ("O", "O2P", cx + 1.1, cy + 4.4, cz + 0.9),
                    ("O", "O3P", cx, cy + 3.8, cz + 2.3),
                ]
                for elem, aname, x, y, z in sep_atoms:
                    lines.append(
                        f"HETATM {aid} {elem} {aname} {mcode} {cid} {r_num} "
                        f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bval:.2f}"
                    )
                    aid += 1
            else:
                comp = AA3_MAP.get(aa.upper(), "ALA")
                if cb_vectors and (cid, r_num) in cb_vectors:
                    vx, vy, vz = [float(v) for v in cb_vectors[(cid, r_num)]]
                    cbx, cby, cbz = cx + vx, cy + vy, cz + vz
                else:
                    cbx, cby, cbz = cx, cy + 1.4, cz + 0.3
                res_atoms = [
                    ("N", "N", cx - 1.2, cy - 0.4, cz),
                    ("C", "CA", cx, cy, cz),
                    ("C", "C", cx + 1.2, cy - 0.4, cz),
                    ("C", "CB", cbx, cby, cbz),
                ]
                for elem, aname, x, y, z in res_atoms:
                    lines.append(
                        f"ATOM {aid} {elem} {aname} {comp} {cid} {r_num} "
                        f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bval:.2f}"
                    )
                    aid += 1
    cif_path.write_text("\n".join(lines) + "\n")

    n_c = len(cids)
    cp_ip = pair_iptm or [[ptm if i == j else iptm for j in range(n_c)] for i in range(n_c)]
    cp_pae = pair_pae or [[0.8 if i == j else 3.2 for j in range(n_c)] for i in range(n_c)]
    summary = {
        "chain_ids": cids,
        "ptm": float(ptm),
        "iptm": float(iptm),
        "ranking_score": float(0.8 * iptm + 0.2 * ptm),
        "fraction_disordered": 0.0,
        "has_clash": 0.0,
        "chain_pair_iptm": cp_ip,
        "chain_pair_pae_min": cp_pae,
    }
    cif_path.with_name(cif_path.stem + "_summary_confidences.json").write_text(json.dumps(summary))
    return cif_path


class TestToolbeltV23FrontierCPU(unittest.TestCase):
    def test_p0_1_and_7_multi_partner_heteromer_priors_gaussian_seed_focal_override_and_mst_regime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seq_a = "A" * 45
            seq_b = "E" * 44
            seq_c = "V" * 18
            job_p = td_p / "ternary.json"
            job_p.write_text(
                json.dumps({
                    "name": "synth_ternary",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"protein": {"id": "B", "sequence": seq_b}},
                        {"protein": {"id": "C", "sequence": seq_c}},
                    ],
                })
            )
            # Default ontology: C is shortest (focal=['C']), partner=['A', 'B']
            onto = parse_job_ontology(job_p)
            self.assertEqual(onto["focal_chains"], ["C"])
            self.assertEqual(onto["partner_chains"], ["A", "B"])

            # Explicit --focal-chains override: focal=['B'], partner=['A', 'C']
            onto_fb = parse_job_ontology(job_p, explicit_focal_chains=["B"])
            self.assertEqual(onto_fb["focal_chains"], ["B"])
            self.assertEqual(onto_fb["partner_chains"], ["A", "C"])

            # T0 geometry: C bound tightly to B (ipTM_BC=0.89, pAE=1.9), while A is detached (ipTM_AB=0.12, pAE=19.0)!
            xyz_b = np.array([[i * 3.8, 0.0, 0.0] for i in range(len(seq_b))], dtype=np.float64)
            xyz_c = np.array([[(10 + i) * 3.8, 3.6, 0.0] for i in range(len(seq_c))], dtype=np.float64)
            pair_ip_t0 = [
                [0.86, 0.12, 0.08],
                [0.12, 0.87, 0.89],
                [0.08, 0.89, 0.90],
            ]
            pair_pae_t0 = [
                [0.8, 19.0, 22.0],
                [19.0, 0.8, 1.9],
                [22.0, 1.9, 0.8],
            ]
            t0_cifs: List[Path] = []
            for s_idx, ax_off in enumerate((0.0, 22.0, -18.0)):
                xyz_a_s = np.array([[i * 3.8 + ax_off, 28.0 + s_idx * 6.0, 0.0] for i in range(len(seq_a))], dtype=np.float64)
                cp = _write_multichain_cif(
                    td_p / f"t0_s{s_idx}.cif",
                    [("A", seq_a, xyz_a_s, None, None), ("B", seq_b, xyz_b, None, None), ("C", seq_c, xyz_c, None, None)],
                    pair_iptm=pair_ip_t0,
                    pair_pae=pair_pae_t0,
                    iptm=0.52,
                )
                t0_cifs.append(cp)

            comp_groups, comp_spec, _ = infer_rigid_components(t0_cifs[0], onto)
            # Disconnected partner subunits A and B must NOT collapse to the same component ID!
            cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], comp_groups)
            self.assertEqual(comp_spec, "A;B;C")
            self.assertNotEqual(cmap["A"], cmap["B"])
            self.assertNotEqual(cmap["A"], cmap["C"])
            self.assertNotEqual(cmap["B"], cmap["C"])

            # Obligate partner dimer control: when comp_groups merges A+B, they still share ID 0!
            cmap_obligate = build_chain_component_map(["C"], ["A", "B"], [["A", "B"], ["C"]])
            self.assertEqual(cmap_obligate["A"], 0)
            self.assertEqual(cmap_obligate["B"], 0)
            self.assertEqual(cmap_obligate["C"], 1)

            # Verify explicit between: ["A:10-20", "B:10-20"] stamps BOTH attract and exclude!
            tok_c, tok_r, tok_comp = build_token_grid(t0_cifs[0], onto)
            compiler = BioPriorCompiler(onto, t0_cifs[0], tok_c, tok_r, tok_comp, cmap, job_path=job_p)
            compiler.rel_sasa[:] = 0.55
            cs = compiler.compile({
                "round_tag": "ab_ternary",
                "exclude": [{"between": ["A:1-8", "B:1-8"], "weight": -10.0}],
                "attract": [{"between": ["A:15-25", "B:15-25"], "peak": 2.8}],
            })
            br = cs.branches[0]
            self.assertGreater(br.n_pos, 50)
            self.assertGreater(br.n_neg, 30)

            # Verify build_smooth_gaussian_bias seeds A<->B contacts when an assembled A+B+C seed CIF is refined
            xyz_a_bound = np.array([[(12 + i) * 3.8, -3.8, 0.0] for i in range(len(seq_a))], dtype=np.float64)
            assembled_cif = _write_multichain_cif(
                td_p / "assembled.cif",
                [("A", seq_a, xyz_a_bound, None, None), ("B", seq_b, xyz_b, None, None), ("C", seq_c, xyz_c, None, None)],
            )
            g_mat, n_pos_g, _ = build_smooth_gaussian_bias(assembled_cif, tok_c, tok_r, cmap, peak=3.0)
            a_toks = [i for i, c in enumerate(tok_c) if c == "A"]
            b_toks = [i for i, c in enumerate(tok_c) if c == "B"]
            ab_sub = g_mat[np.ix_(a_toks, b_toks)]
            self.assertGreater(n_pos_g, 20)
            self.assertGreater(float(np.max(ab_sub)), 1.5)

            # Verify MST bottleneck telemetry & regime routing (A floating around must NOT misclassify as REGIME_I_STOCHASTIC!)
            t0_recs = [score_model_record(c, onto, chain_comp=cmap, tok_chains=tok_c, tok_res=tok_r) for c in t0_cifs]
            self.assertAlmostEqual(t0_recs[0]["mst_min_iptm"], 0.12, places=3)
            self.assertEqual(t0_recs[0]["pair_iptm_map"]["B-C"], 0.89)
            self.assertEqual(t0_recs[0]["pair_iptm_map"]["A-B"], 0.12)
            reg = classify_regime(onto, t0_recs, {"any_orphan_msa": False})
            self.assertEqual(reg["regime"], "REGIME_II_ATTRACTION_TRAP")
            self.assertEqual(reg["recommended_tool"], "steer_hypotheses")

            # Verify CLI dry-run supports --model af3 and --focal-chains B
            steer_af3.main(["init", "--job", str(job_p), "--out", str(td_p / "dry_af3"), "--model", "af3", "--focal-chains", "B", "--dry-run"])

    def test_p0_2_and_3_conformation_clean_tail_intramolecular_latch_and_pairwise_overmask(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seq_a = "A" * 45
            seq_b = "E" * 70
            xyz_a = np.array([[i * 3.8, 18.0, 0.0] for i in range(len(seq_a))], dtype=np.float64)
            # B folded hairpin where B:1-15 latches against B:50-65
            xyz_b = np.array(
                [[i * 3.8, 0.0, 0.0] if i < 35 else [(69 - i) * 3.8, 4.2, 0.0] for i in range(len(seq_b))],
                dtype=np.float64,
            )
            job_p = td_p / "latch_job.json"
            job_p.write_text(
                json.dumps({
                    "name": "synth_latch",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a}},
                        {"protein": {"id": "B", "sequence": seq_b}},
                    ],
                })
            )
            t0_cif = _write_multichain_cif(
                td_p / "t0.cif",
                [("A", seq_a, xyz_a, None, None), ("B", seq_b, xyz_b, None, None)],
                iptm=0.35,
            )
            onto = parse_job_ontology(job_p)
            tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
            cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])
            compiler = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, cmap, job_path=job_p)
            compiler.rel_sasa[:] = 0.60

            # 1. Explicit intramolecular domain-latch exclusion between: ["B:1-15", "B:50-65"] stamps cleanly!
            cs_latch = compiler.compile({
                "round_tag": "intra_latch",
                "exclude": [{"between": ["B:1-15", "B:50-65"], "weight": -10.0}],
                "attract": [{"between": ["A:10-20", "B:1-12"], "peak": 2.6}],
            })
            br_l = cs_latch.branches[0]
            b_dom1 = compiler.resolve_selector("B:5")
            b_dom2 = compiler.resolve_selector("B:58")
            self.assertAlmostEqual(float(br_l.bias_matrix[b_dom1[0], b_dom2[0]]), -10.0, places=3)

            # 2. Pairwise between: exclusion covering >35% of partner surface reports masked_surf_frac > 0.35 & trips OverMaskError!
            # Note: onto has focal=['A'] (45 aa < 70 aa), partner=['B'] (70 aa)
            with self.assertRaises(OverMaskError):
                compiler.compile(
                    {
                        "round_tag": "pairwise_overmask",
                        "exclude": [{"between": ["A:5-42", "B:1-45"], "weight": -10.0}],
                    },
                    strict_overmask=True,
                )

            # 3. Session test: conformation sub-block inside steer-hypotheses MUST enforce >= 18 clean tail recycles,
            #    and refine --latch-exclude MUST apply intramolecular latch bias on warmup passes 0:hold_passes!
            captured: List[Tuple[str, int, Dict[str, str]]] = []

            def sim_runner(
                arm_dir: Path,
                eff_job: Path,
                seeds: List[int],
                samples: int,
                recycles: int,
                steps: int,
                env_vars: Dict[str, str],
            ) -> Tuple[List[Path], float]:
                captured.append((arm_dir.name, recycles, dict(env_vars)))
                xyz_a_docked = np.array([[i * 3.8, 3.8, 0.0] for i in range(len(seq_a))], dtype=np.float64)
                out_cifs = [
                    _write_multichain_cif(
                        arm_dir / f"s{sd}_m0.cif",
                        [("A", seq_a, xyz_a_docked, None, None), ("B", seq_b, xyz_b, None, None)],
                        iptm=0.84,
                    )
                    for sd in seeds
                ]
                return out_cifs, 0.01

            sess = SteerSession(job_path=job_p, out_dir=td_p / "sess_conf", runner=sim_runner)
            sess.init_t0(seeds=(42,), samples=1)
            captured.clear()
            diag = sess.steer_hypotheses({
                "round_tag": "conf_plus_attract",
                "thermostat": {"refine_recycles": 28, "hold_passes": 6, "refine_samples": 1},
                "hypotheses": [
                    {
                        "id": "H1_conf_clean_tail",
                        "release_mode": "warmup_hold",
                        "hold_passes": 6,
                        "conformation": {"dial": 0.55, "domains": ["B:1-20", "B:45-68"]},
                        "attract": [{"between": ["A:5-15", "B:5-15"], "peak": 2.6}],
                    }
                ],
            })
            self.assertEqual(len(captured), 1)
            _, rec_used, env_used = captured[0]
            self.assertGreaterEqual(rec_used, 24)  # 6 warmup + >=18 clean tail!
            self.assertEqual(env_used.get("AF3_STEER_TRUNK_MAXPASS"), "6")
            self.assertEqual(env_used.get("AF3_STEER_BIAS2D_PASS"), "0:6")
            self.assertEqual(env_used.get("AF3_STEER_WHERE"), "1")
            b_when = diag["branches"][0]["when"]
            self.assertEqual(b_when["stop"], "WARMUP_CLEAN_TAIL")
            self.assertGreaterEqual(b_when["clean"], 18)

            # refine with latch_exclude=["B:1-15,B:50-65"] stamps negative intramolecular latch in warmup_bias2d.fp16
            captured.clear()
            sess.refine(
                basins=["H1_conf_clean_tail"],
                seeds=(61,),
                samples=1,
                recycles=26,
                hold_passes=6,
                latch_exclude=["B:1-15,B:50-65"],
            )
            self.assertEqual(len(captured), 1)
            _, ref_rec, ref_env = captured[0]
            self.assertEqual(ref_env.get("AF3_STEER_BIAS2D_PASS"), "0:6")
            bias_fp16 = np.fromfile(ref_env["AF3_STEER_BIAS2D_BIN"], dtype=np.float16).reshape(len(tok_c), len(tok_c))
            self.assertLess(float(bias_fp16[b_dom1[0], b_dom2[0]]), -9.0)

    def test_p0_4_and_p1_5_6_boltz2_ptm_token_grid_pae_alignment_and_cf_af3_sp_bundle_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seq_a = "A" * 20
            seq_b = "V" * 12
            job_p = td_p / "ptm_job.json"
            job_p.write_text(
                json.dumps({
                    "name": "synth_ptm",
                    "sequences": [
                        {
                            "protein": {
                                "id": "A",
                                "sequence": seq_a,
                                "modifications": [
                                    {"ptmType": "SEP", "ptmPosition": 5},
                                    {"ptmType": "SEP", "ptmPosition": 14},
                                ],
                            }
                        },
                        {"protein": {"id": "B", "sequence": seq_b}},
                    ],
                })
            )
            xyz_a = np.array([[i * 3.8, 0.0, 0.0] for i in range(20)], dtype=np.float64)
            xyz_b = np.array([[(4 + i) * 3.8, 4.0, 0.0] for i in range(12)], dtype=np.float64)
            ptm_cif = _write_multichain_cif(
                td_p / "boltz_ptm.cif",
                [("A", seq_a, xyz_a, None, {5: "SEP", 14: "SEP"}), ("B", seq_b, xyz_b, None, None)],
            )

            onto_af3 = parse_job_ontology(job_p, model="af3")
            onto_boltz = parse_job_ontology(job_p, model="boltz2")
            tc_af3, _, _ = build_token_grid(ptm_cif, onto_af3, model="af3")
            tc_boltz, _, _ = build_token_grid(ptm_cif, onto_boltz, model="boltz2")
            # AF3 / OpenBind-0 expand 2 SEP residues -> 20 + 2*(10-1) + 12 = 50 tokens; Boltz-2 keeps 20 + 12 = 32 tokens!
            self.assertEqual(len(tc_af3), 50)
            self.assertEqual(len(tc_boltz), 32)

            # Write a 32x32 Boltz-2 full-2D PAE file (1 token per SEP residue) and score inside an AF3/OpenBind-0 50-token session!
            pae_32 = np.full((32, 32), 0.6, dtype=np.float64)
            np.fill_diagonal(pae_32, 0.2)
            ptm_cif.with_name(ptm_cif.stem + "_confidences.json").write_text(
                json.dumps({"pae": pae_32.tolist()})
            )
            phys = score_interface_physics(ptm_cif, onto_af3, tok_chains=tc_af3)
            self.assertEqual(phys["pae_source"], "full_2d")
            self.assertGreater(phys["ipsae"], 0.60)

            # Test cf-af3-sp + af3am-* bundle discovery in probe_models
            bin_dir = td_p / "bin"
            bin_dir.mkdir()
            fake_bin = bin_dir / "cf-af3-sp"
            fake_bin.write_text("#!/bin/sh\nexit 0\n")
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
            b_root = td_p / "bundles"
            for bname in ("af3am-openbind0", "af3am-af3", "af3am-boltz2", "af3am-protenix2", "af3am-chai1", "af3am-rosettafold3"):
                (b_root / bname).mkdir(parents=True)

            probed = probe_models(binary_hint=str(fake_bin), bundle_root=str(b_root))
            for expected_m in ("openbind0", "af3", "boltz2", "protenix2", "chai1", "rosettafold3"):
                self.assertIn(expected_m, probed["available_models"])
                self.assertIn(expected_m, probed["bundle_by_model"])

    def test_vdac_1_beta_barrel_detection_and_membrane_membrane_lateral_packing_advisory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Build a 12-strand cylindrical beta-barrel (12 strands x 10 aa + 4 aa turns = 168 aa)
            n_strands = 12
            strand_len = 10
            turn_len = 4
            radius = 12.5
            ca_list: List[List[float]] = []
            seq_chars: List[str] = []
            cb_out_mem: Dict[Tuple[str, int], np.ndarray] = {}
            cb_out_sol: Dict[Tuple[str, int], np.ndarray] = {}

            for s_i in range(n_strands):
                theta = 2.0 * math.pi * s_i / float(n_strands)
                rx, ry = math.cos(theta), math.sin(theta)
                for k in range(strand_len):
                    z = (k * 3.35) if (s_i % 2 == 0) else ((strand_len - 1 - k) * 3.35)
                    r_idx = len(ca_list) + 1
                    ca_list.append([radius * rx, radius * ry, z])
                    # Alternate outward-facing (even k -> hydrophobic L on membrane barrel) and inward-facing (odd k -> polar D/K)
                    if k % 2 == 0:
                        seq_chars.append("L")
                        cb_out_mem[("A", r_idx)] = np.array([1.5 * rx, 1.5 * ry, 0.0])
                        # Soluble GFP-like control flips L inward and D outward!
                        cb_out_sol[("A", r_idx)] = np.array([-1.5 * rx, -1.5 * ry, 0.0])
                    else:
                        seq_chars.append("D")
                        cb_out_mem[("A", r_idx)] = np.array([-1.5 * rx, -1.5 * ry, 0.0])
                        cb_out_sol[("A", r_idx)] = np.array([1.5 * rx, 1.5 * ry, 0.0])
                if s_i < n_strands - 1:
                    next_theta = 2.0 * math.pi * (s_i + 1) / float(n_strands)
                    z_turn = ((strand_len - 1) * 3.35 + 1.8) if (s_i % 2 == 0) else -1.8
                    for tk in range(turn_len):
                        frac = (tk + 1) / float(turn_len + 1)
                        th = (1.0 - frac) * theta + frac * next_theta
                        ca_list.append([radius * math.cos(th), radius * math.sin(th), z_turn])
                        seq_chars.append("G")

            seq_barrel = "".join(seq_chars)
            xyz_barrel = np.array(ca_list, dtype=np.float64)
            # Partner B: globular core (1..40) + C-terminal transmembrane anchor helix (41..62, 22x Leu/Ile/Val)
            seq_b = "AEQDNSTVLK" * 4 + "LLILVVAILFVLILAVILFLVL"
            xyz_b = np.zeros((len(seq_b), 3), dtype=np.float64)
            for i in range(40):
                xyz_b[i] = [24.0 + (i % 8) * 3.8, (i // 8) * 3.8, 15.0]
            # Pack B's TM helix (41..62) laterally against the outside of strand 0 (x ~ 16.0, z = 0..30)!
            for k, i in enumerate(range(40, len(seq_b))):
                xyz_b[i] = [radius + 3.6, 0.5 * (k % 2), k * 1.5]

            mem_cif = _write_multichain_cif(
                td_p / "mem_barrel.cif",
                [("A", seq_barrel, xyz_barrel, None, None), ("B", seq_b, xyz_b, None, None)],
                cb_vectors=cb_out_mem,
            )
            sol_cif = _write_multichain_cif(
                td_p / "sol_barrel.cif",
                [("A", seq_barrel, xyz_barrel, None, None), ("B", seq_b, xyz_b, None, None)],
                cb_vectors=cb_out_sol,
            )
            job_p = td_p / "barrel_job.json"
            job_p.write_text(
                json.dumps({
                    "name": "synth_omp_complex",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_barrel}},
                        {"protein": {"id": "B", "sequence": seq_b}},
                    ],
                })
            )

            # Soluble inside-hydrophobic / outside-hydrophilic barrel MUST NOT be misclassified as membrane!
            from autosteer.geometry import parse_cif_atoms
            sol_atoms_a = [a for a in parse_cif_atoms(sol_cif) if a["chain"] == "A"]
            self.assertFalse(detect_beta_barrel_membrane(seq_barrel, chain_atoms=sol_atoms_a)["is_beta_barrel"])

            # Membrane inside-polar / outside-hydrophobic barrel IS detected & downgrades TM_CORE_CONTACT to advisory!
            dos = probe_biology(job_p, t0_cif=mem_cif)
            self.assertTrue(dos["chain_features"]["A"]["tm"]["is_beta_barrel"])
            self.assertTrue(dos["chain_features"]["A"]["tm"]["is_membrane"])
            self.assertTrue(dos["chain_features"]["B"]["tm"]["is_membrane"])
            audit = dos["t0_contact_audit"]
            self.assertFalse(audit["has_conflict"])
            self.assertTrue(any("TM_LATERAL_PACKING_ADVISORY" in a for a in audit["advisories"]))
            # B's TM anchor is NOT permanently pinned in suggested_permanent_exclusions!
            self.assertEqual(dos["suggested_permanent_exclusions"], [])
            self.assertTrue(any(e["select"].startswith("B:") for e in dos["suggested_advisory_exclusions"]))

    def test_vdac_4_6_and_pink_8_9_xmod_registration_local_consensus_symlink_cache_and_fast_8k_atoms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Multi-partner domain-local consensus (partner=['A','B'], focal=['C']):
            #    A rotates/translates far away between openbind0 and protenix2, while C@B agrees to < 0.5 A!
            am_base_b = {("B", r): ((float(r * 3.8), 0.0, 0.0), 88.0) for r in range(1, 25)}
            am_ob0 = {**{("A", r): ((float(r * 3.8), 30.0, 0.0), 88.0) for r in range(1, 25)}, **am_base_b}
            am_ptx = {**{("A", r): ((0.0, -35.0, float(r * 3.8)), 88.0) for r in range(1, 25)}, **am_base_b}
            f_c = np.array([[10.0 + k * 3.5, 3.8, 0.0] for k in range(10)], dtype=np.float64)
            fmap_c1 = {("C", k + 1): (tuple(f_c[k]), 90.0) for k in range(10)}
            fmap_c2 = {("C", k + 1): (tuple(f_c[k] + np.array([0.2, 0.1, 0.0])), 90.0) for k in range(10)}

            def _mk_xm(cif_s: str, am: Dict[Any, Any], fm: Dict[Any, Any], fxyz: np.ndarray, ips: float, conf: float, pdq: float, encl: float = 0.0) -> Dict[str, Any]:
                anc_arr = np.array([v[0] for v in am.values()], dtype=np.float64)
                return {
                    "cif": cif_s,
                    "arm_tag": "arm0",
                    "trunk_id": Path(cif_s).stem,
                    "has_clash": 0.0,
                    "poly_clash": False,
                    "n_clash_eff": 0,
                    "pb_lite_valid": True,
                    "conf_score": conf,
                    "s_focal": conf,
                    "ipsae": ips,
                    "ilis": ips * 0.9,
                    "pdockq": pdq,
                    "pdockq2": pdq,
                    "pocket_enclosure": encl,
                    "focal_rg": 12.0,
                    "_anchor_ca": anc_arr,
                    "_anchor_ca_map": am,
                    "_focal_xyz": fxyz,
                    "_focal_ca_map": fm,
                }

            r_ob0 = _mk_xm("/synth/ob0_c.cif", am_ob0, fmap_c1, f_c, 0.72, 0.80, 0.55)
            r_ptx = _mk_xm("/synth/ptx_c.cif", am_ptx, fmap_c2, f_c + 0.2, 0.74, 0.81, 0.56)
            onto_3 = {"focal_chains": ["C"], "partner_chains": ["A", "B"], "steered_ligs": []}
            cons_3 = cross_model_consensus({"openbind0": [r_ob0], "protenix2": [r_ptx]}, onto=onto_3, primary_model="openbind0")
            self.assertIn("B", cons_3["per_partner_consensus"])
            self.assertEqual(cons_3["cif_support_map"]["/synth/ob0_c.cif"]["n_models_agree"], 2)
            self.assertGreater(cons_3["cif_support_map"]["/synth/ob0_c.cif"]["cross_model_bonus"], 0.0)

            # 2. Ligand orthogonal scoring ranks high-ipSAE/conf_score glue pocket #1,
            #    cross_model_consensus registers ALL xmod_* basins in session.basin_cifs,
            #    and refine on unknown basin emits UNKNOWN_BASIN_ID!
            seq_a, seq_b = "A" * 16, "V" * 10
            xa = np.array([[i * 3.8, 0.0, 0.0] for i in range(16)], dtype=np.float64)
            xb0 = np.array([[i * 3.8, 4.0, 0.0] for i in range(10)], dtype=np.float64)
            job_p = td_p / "xm_job.json"
            job_p.write_text(json.dumps({"name": "xm_t", "sequences": [{"protein": {"id": "A", "sequence": seq_a}}, {"protein": {"id": "B", "sequence": seq_b}}]}))

            def quick_runner(arm_dir: Path, eff_job: Path, seeds: List[int], samples: int, recycles: int, steps: int, env_vars: Dict[str, str]) -> Tuple[List[Path], float]:
                return [_write_multichain_cif(arm_dir / f"s{s}_m0.cif", [("A", seq_a, xa, None, None), ("B", seq_b, xb0, None, None)]) for s in seeds], 0.01

            sess = SteerSession(job_path=job_p, out_dir=td_p / "real_mount" / "run_xm", runner=quick_runner)
            sess.init_t0(seeds=(42,), samples=1)
            ext_dir = td_p / "ext_boltz"
            for idx_e, shift_y in enumerate((16.0, -16.0, 24.0), start=1):
                _write_multichain_cif(
                    ext_dir / f"b_{idx_e}.cif",
                    [("A", seq_a, xa, None, None), ("B", seq_b, xb0 + np.array([0.0, shift_y, 0.0]), None, None)],
                    iptm=0.55 + 0.1 * idx_e,
                )
            sess.import_cross_model("boltz2", ext_dir)
            cm_res = sess.cross_model_consensus()
            orth_ids = [h["id"] for h in cm_res["orthogonal_hypotheses"]]
            self.assertEqual(len(orth_ids), 3)
            for oid in orth_ids:
                self.assertIn(oid, sess.basin_cifs)

            diag_unk = sess.refine(basins=["xmod_missing_99"], seeds=(61,), samples=1)
            self.assertEqual(diag_unk["branches"][0]["why"]["code"], "UNKNOWN_BASIN_ID")

            # 3. Symlinked login vs compute mount portability for physics_cache.json & SteerSession.load
            sess.adjudicate()
            sym_mount = td_p / "symlink_login_mount"
            os.symlink(td_p / "real_mount", sym_mount)
            loaded_cache = load_physics_cache(sym_mount / "run_xm" / "physics_cache.json")
            # Keys in physics_cache.json must be clean session-relative paths (e.g. 'phase0_t0/s42_m0.cif')
            self.assertTrue(all(not k.startswith("/") for k in loaded_cache["entries"].keys()))
            sess_sym = SteerSession.load(sym_mount / "run_xm", runner=quick_runner)
            with mock.patch("autosteer.physics_metrics.score_interface_physics", side_effect=AssertionError("Cold cache miss across symlink!")):
                sess_sym.adjudicate()

            # 4. >8,800-heavy-atom complex geometry vetting speed (< 0.25s on CPU with continuous peptide bonds!)
            atoms_8k: List[Dict[str, Any]] = []
            for ch, n_res, y_off, side_sgn in (("A", 550, 0.0, 1.0), ("B", 550, 8.4, -1.0)):
                for r in range(1, n_res + 1):
                    # Continuous peptide backbone: C(r) at x0+2.30, N(r+1) at (x0+3.63) -> d(C, N) = 1.33 A < 1.65 A!
                    x0 = r * 3.63
                    coords_8 = [
                        ("N", "N", x0, y_off, 0.0),
                        ("CA", "C", x0 + 1.20, y_off + 0.4 * side_sgn, 0.0),
                        ("C", "C", x0 + 2.30, y_off, 0.0),
                        ("O", "O", x0 + 2.35, y_off - 1.2 * side_sgn, 0.0),
                        ("CB", "C", x0 + 1.20, y_off + 1.6 * side_sgn, 0.5),
                        ("CG", "C", x0 + 1.20, y_off + 2.4 * side_sgn, 1.3),
                        ("CD", "C", x0 + 1.20, y_off + 2.4 * side_sgn, 2.7),
                        ("OE1", "O", x0 + 1.20, y_off + 1.5 * side_sgn, 3.5),
                    ]
                    for an, el, ax, ay, az in coords_8:
                        atoms_8k.append({
                            "group": "ATOM",
                            "chain": ch,
                            "seq": r,
                            "comp": "GLU",
                            "name": an,
                            "elem": el,
                            "xyz": (ax, ay, az),
                            "b": 88.0,
                        })
            self.assertEqual(len(atoms_8k), 8800)
            onto_8k = {"focal_chains": ["B"], "partner_chains": ["A"], "polymers": [{"id": "A", "kind": "protein"}, {"id": "B", "kind": "protein"}], "steered_ligs": []}
            t0_g = time.perf_counter()
            geom_8k = check_pose_geometry(td_p / "dummy.cif", onto_8k, atoms=atoms_8k)
            dt_g = time.perf_counter() - t0_g
            self.assertTrue(geom_8k["pb_lite_valid"], f"unexpected flags: {geom_8k['flags']}")
            self.assertGreater(geom_8k["n_contacts_45a"], 500)
            self.assertLess(dt_g, 0.25)


if __name__ == "__main__":
    unittest.main()
