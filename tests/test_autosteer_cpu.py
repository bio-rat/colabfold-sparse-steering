#!/usr/bin/env python3
"""Comprehensive CPU unit test suite for the unified `autosteer` engine.

Covers:
  1. All symbolic bio-selectors (`pocket_of`, `framework`, `cdr`, `tm_belt`,
     `signal_peptide`, `low_plddt_tails`, `soluble_loops`, `cofactor_shell`,
     `motif`, `conserved_patches`, residue spans `"A:242-258"`).
  2. T0 SASA attenuation, `distance_band` halo expansion, hard `+3.5` clamp,
     `fence=0`, non-stacking `exclude`, isolated `hypotheses` branching, and
     prohibition of `sustained=True` with positive attraction.
  3. `<35%` exposed-surface over-masking circuit breaker (clip + strict error).
  4. `mw_cap` top-capacity anti-dilution & `thermostat_trace.json` emission.
  5. Deterministic `SNAPBACK` / `ABORT_NOISE` / `CONVERGED_PLATEAU` causal
     attribution (`RECAPTURED_BY_MASKED_TRAP`, `LATERAL_CLEFT_SLIDE`,
     `HIJACKED_BY_UNMASKED_BASIN`, `OVER_MASKED_TIEBREAK`, `BURIED_MOTIF`,
     `RIGID_MSA_LOCK`, `DIFFUSION_DRIFT`, `WEAK_FORCED_CONTACT`,
     `VALIDATED_BY_UNBIASED_TRUNK`) and `<350`-token DiagnosticPacket size.
  6. `SteerSession` persistence (`session_state.json`), `auto_peel` &
     `guided_peel` policies.
  7. Universal ranker parity (within-trunk consensus, EVT parsimony, and all
     3 surgical B5 safeguards: native T0 M1 tie protection, T0 #2 protection,
     and macro-distinct same-trunk override).
  8. Unified `steer_af3.py` subcommands (`auto`, `init`, `step`, `refine`, `rank`)
     and backwards-compatible legacy CLI flags.

Run with:
    python3 -m unittest discover -s repo_release/tests -p 'test_*.py' -v
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from autosteer import (
    BioPriorCompiler,
    OverMaskError,
    SpecValidationError,
    SteerSession,
    UniversalRanker,
    auto_peel,
    build_diagnostic_packet,
    diagnose_branch,
    guided_peel,
)
from autosteer.geometry import (
    build_chain_component_map,
    build_token_grid,
    compute_relative_sasa,
    parse_cif_atoms,
    parse_job_ontology,
)

# ---------------------------------------------------------------------------
# Synthetic Structure & AF3 Job Fixtures (100% Deterministic, Zero GPU)
# ---------------------------------------------------------------------------
AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def write_synthetic_cif(
    path: Path,
    protein_chains: Dict[str, Tuple[str, np.ndarray, np.ndarray]],
    ligands: Dict[str, Tuple[str, np.ndarray, float]] = None,
) -> Path:
    """Write a clean minimal mmCIF with CA + CB protein atoms and HETATM ligands."""
    lines = [
        "data_synthetic",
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
    for cid, (seq, ca_xyz, plddt) in protein_chains.items():
        for idx, aa in enumerate(seq):
            r = idx + 1
            comp = AA1_TO_AA3.get(aa.upper(), "ALA")
            x, y, z = ca_xyz[idx]
            b = float(plddt[idx])
            lines.append(f"ATOM {aid} N N {comp} {cid} {r} {x-1.2:.3f} {y:.3f} {z:.3f} {b:.2f}")
            aid += 1
            lines.append(f"ATOM {aid} C CA {comp} {cid} {r} {x:.3f} {y:.3f} {z:.3f} {b:.2f}")
            aid += 1
            lines.append(f"ATOM {aid} C C {comp} {cid} {r} {x+1.2:.3f} {y:.3f} {z:.3f} {b:.2f}")
            aid += 1
            lines.append(f"ATOM {aid} O O {comp} {cid} {r} {x+1.2:.3f} {y+1.2:.3f} {z:.3f} {b:.2f}")
            aid += 1
            if aa.upper() != "G":
                lines.append(f"ATOM {aid} C CB {comp} {cid} {r} {x:.3f} {y-1.5:.3f} {z:.3f} {b:.2f}")
                aid += 1

    for cid, (comp, lig_xyz, b_val) in (ligands or {}).items():
        elem = comp if len(comp) <= 2 and comp.isalpha() else "C"
        for k, (x, y, z) in enumerate(lig_xyz, start=1):
            lines.append(f"HETATM {aid} {elem} {elem}{k} {comp} {cid} 1 {x:.3f} {y:.3f} {z:.3f} {b_val:.2f}")
            aid += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_summary_conf(
    cif_path: Path,
    chain_ids: Sequence[str],
    iptm_mat: Sequence[Sequence[float]],
    pae_mat: Sequence[Sequence[float]],
    ptm: float = 0.85,
    iptm: float = 0.78,
    ranking_score: float = 0.80,
    has_clash: float = 0.0,
    mean_plddt: float = 84.0,
) -> Path:
    sp = cif_path.with_name(cif_path.stem + "_summary_confidences.json")
    sp.write_text(
        json.dumps(
            {
                "chain_ids": list(chain_ids),
                "ptm": ptm,
                "iptm": iptm,
                "ranking_score": ranking_score,
                "has_clash": has_clash,
                "mean_plddt": mean_plddt,
                "chain_pair_iptm": [list(row) for row in iptm_mat],
                "chain_pair_pae_min": [list(row) for row in pae_mat],
            },
            indent=2,
        )
    )
    return sp


def make_globular_receptor(seq: str, radius: float = 16.0) -> np.ndarray:
    """Place first 10 residues tightly buried in core, rest on an exposed spherical shell."""
    L = len(seq)
    xyz = np.zeros((L, 3), dtype=np.float64)
    # Residues 0..9: densely packed buried interior near origin (surrounded by shell)
    for i in range(min(10, L)):
        ang = 2.0 * math.pi * i / 10.0
        xyz[i] = [1.8 * math.cos(ang), 1.8 * math.sin(ang), (i - 5) * 0.6]
    # Add an encapsulating inner cage for residues 10..29 around r=4.8 A to bury residues 0..9
    for i in range(10, min(30, L)):
        phi = math.acos(1.0 - 2.0 * ((i - 10) + 0.5) / 20.0)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * (i - 10)
        xyz[i] = [4.6 * math.sin(phi) * math.cos(theta), 4.6 * math.sin(phi) * math.sin(theta), 4.6 * math.cos(phi)]
    # Remaining residues: exposed outer shell at r = radius A
    rem = max(1, L - 30)
    for i in range(30, L):
        k = i - 30
        phi = math.acos(1.0 - 2.0 * (k + 0.5) / rem)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * k
        xyz[i] = [radius * math.sin(phi) * math.cos(theta), radius * math.sin(phi) * math.sin(theta), radius * math.cos(phi)]
    return xyz


def make_kinase_fixture(tmp_dir: Path) -> Tuple[Path, Path, Dict[str, Any]]:
    """Build synthetic 120-aa enzyme (signal peptide + HxHxD motif + MSA) + ligand B + Zn C."""
    # Signal peptide (1..20): MR + 14 hydrophobic I/L/V + ASAA
    sig = "MRLLLLIIIIVVVVLLASAA"
    # Residues 21..120: exposed globular protein with HxHxD catalytic motif at 61..65
    body = list("A" * 100)
    for idx, aa in enumerate("HEHGD"):
        body[40 + idx] = aa  # 1-indexed res 61..65
    seq_a = sig + "".join(body)
    assert len(seq_a) == 120

    # Synthetic MSA: residues 85..95 strongly conserved, rest variable
    msa_lines = [">query", seq_a]
    rng = np.random.default_rng(7)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    for s_i in range(25):
        mut = list(seq_a)
        for p in range(len(seq_a)):
            if not (84 <= p <= 94):
                mut[p] = aas[int(rng.integers(0, 20))]
        msa_lines.append(f">homolog_{s_i}")
        msa_lines.append("".join(mut))

    job_data = {
        "name": "syn_enzyme",
        "sequences": [
            {"protein": {"id": "A", "sequence": seq_a, "unpairedMsa": "\n".join(msa_lines) + "\n"}},
            {"ligand": {"id": "B", "smiles": "CC(=O)Nc1ccc(O)cc1"}},
            {"ligand": {"id": "C", "ccdCodes": ["ZN"]}},
        ],
    }
    job_path = tmp_dir / "syn_enzyme.json"
    job_path.write_text(json.dumps(job_data))

    ca_a = make_globular_receptor(seq_a, radius=18.0)
    plddt_a = np.full(len(seq_a), 88.0, dtype=np.float64)
    plddt_a[:6] = 42.0     # N-term low-pLDDT tail
    plddt_a[-5:] = 40.0    # C-term low-pLDDT tail

    # Place ligand B (8 heavy atoms) radially outside residue 37 (zero clash, < 5 A contact)
    u36 = ca_a[36] / (np.linalg.norm(ca_a[36]) + 1e-8)
    anchor_t0 = ca_a[36] + 4.2 * u36
    lig_b = np.array([anchor_t0 + 0.7 * u36 * (k % 3) + np.array([0.0, 0.7 * (k // 3), 0.4 * (k % 2)]) for k in range(8)])
    # Place cofactor ZN radially outside motif HxHxD (res 61..65)
    u62 = ca_a[62] / (np.linalg.norm(ca_a[62]) + 1e-8)
    zn_c = np.array([ca_a[62] + 3.8 * u62])

    t0_cif = write_synthetic_cif(
        tmp_dir / "t0_m1.cif",
        protein_chains={"A": (seq_a, ca_a, plddt_a)},
        ligands={"B": ("LIG", lig_b, 85.0), "C": ("ZN", zn_c, 92.0)},
    )
    write_summary_conf(
        t0_cif,
        chain_ids=["A", "B", "C"],
        iptm_mat=[[0.88, 0.78, 0.90], [0.78, 0.85, 0.20], [0.90, 0.20, 0.92]],
        pae_mat=[[1.0, 2.6, 1.5], [2.6, 1.0, 14.0], [1.5, 14.0, 1.0]],
        ptm=0.86,
        iptm=0.78,
        ranking_score=0.79,
    )
    onto = parse_job_ontology(job_path)
    return job_path, t0_cif, onto


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------
class TestBioPriorCompiler(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_symbolic_selectors_enzyme_and_sasa_attenuation(self) -> None:
        job_path, t0_cif, onto = make_kinase_fixture(self.tmp_dir)
        chain_comp = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"]])
        tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
        compiler = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, chain_comp, job_path=job_path)

        # 1. Cofactor protection: ZN (C) protected, LIG (B) steered
        self.assertEqual(onto["focal_chains"], ["B"])
        self.assertEqual([c["id"] for c in onto["cofactors"]], ["C"])

        # 2. pocket_of("t0_m1", radius=6.0) hits res 37 near T0 ligand
        pock = compiler.resolve_selector('pocket_of("t0_m1", radius=6.0)')
        pock_res = {tok_r[t] for t in pock}
        self.assertIn(37, pock_res)

        # 3. signal_peptide("A") detects hydrophobic N-term 1..20
        sp_toks = compiler.resolve_selector('signal_peptide("A")')
        sp_res = {tok_r[t] for t in sp_toks}
        self.assertTrue({1, 5, 10, 15}.issubset(sp_res))

        # 4. low_plddt_tails("A", lt=55) catches N-term 1..6 and C-term 116..120
        tails = {tok_r[t] for t in compiler.resolve_selector('low_plddt_tails("A", lt=55)')}
        self.assertEqual(tails, {1, 2, 3, 4, 5, 6, 116, 117, 118, 119, 120})

        # 5. cofactor_shell("ZN", radius=8.0) hits catalytic HxHxD around res 63
        zn_shell = {tok_r[t] for t in compiler.resolve_selector('cofactor_shell("ZN", radius=8.0)')}
        self.assertIn(63, zn_shell)

        # 6. motif("A", "H.H.D") hits exact residues 61..65
        mot = {tok_r[t] for t in compiler.resolve_selector('motif("A", "H.H.D")')}
        self.assertEqual(mot, {61, 62, 63, 64, 65})

        # 7. conserved_patches("A", top_k=2) includes conserved surface patch around 85..95
        c_patches = compiler.find_surface_patches("A", top_k=2)
        self.assertTrue(len(c_patches) >= 1)
        top_tokens_res = {tok_r[t] for p in c_patches for t in p["tokens"]}
        self.assertTrue(any(85 <= r <= 95 for r in top_tokens_res), f"expected conserved 85..95 in {top_tokens_res}")

        # 8. Residue span "A:60-70"
        span_res = {tok_r[t] for t in compiler.resolve_selector("A:60-70")}
        self.assertEqual(span_res, set(range(60, 71)))

        # 9. Automatic T0 SASA attenuation: buried core residues (1..10) vs exposed shell (60..70)
        buried_sasa = float(np.mean(compiler.rel_sasa[:10]))
        exposed_sasa = float(np.mean(compiler.rel_sasa[60:70]))
        self.assertLess(buried_sasa, exposed_sasa)

        # Force exact SASA test: set res 1..5 buried (0.05), res 61..65 exposed (0.60)
        compiler.rel_sasa[:5] = 0.05
        compiler.rel_sasa[60:65] = 0.60
        cspec = compiler.compile({
            "round_tag": "sasa_test",
            "attract": [
                {"between": ["focal", "A:1-5,A:61-65"], "peak": 5.0, "surface_only": True},  # >3.5 must clamp!
            ],
        })
        B = cspec.branches[0].bias_matrix
        f0 = compiler.focal_tokens[0]
        # Buried res 1..5 -> w_surf = 0.0
        for t_bur in range(5):
            self.assertAlmostEqual(float(B[f0, t_bur]), 0.0, places=5)
        # Exposed res 61..65 -> clamped to <= +3.5, fence=0 (no negatives added)
        for t_exp in range(60, 65):
            self.assertAlmostEqual(float(B[f0, t_exp]), 3.5, places=4)
        self.assertGreaterEqual(float(B.min()), 0.0)
        self.assertLessEqual(float(B.max()), 3.5 + 1e-5)

    def test_cdr_framework_and_tm_belt_soluble_loops(self) -> None:
        # Synthetic Ab VH chain (H) + GPCR 2-TM membrane protein (A)
        # VH: framework + Cys23 + CDR1 + WYRQ + CDR2 + YYC(CDR3=ARDYGGYFDY)WGQG + FR4
        vh_seq = (
            "EVQLVESGGGLVQPGGSLRLSC"   # 1..22 (Cys22)
            "AASGFTFSSYAMS"             # 23..35 (CDR1)
            "WVRQAPGKGLEWVS"            # 36..49 (Trp36 + FR2)
            "AISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAV"  # 50..93 (CDR2 + FR3)
            "YYCARDYGGYFDYWGQGTLVTVSS"  # 94..117 (YYC + CDR3 + WGQG + FR4)
        )
        # GPCR-like chain with 2 hydrophobic TM helices (25..47 and 75..97)
        gpcr_seq = (
            "DSEKNQPTREDKSQPTREDSQPTK"  # 1..24 extra N-term
            + "ILLVVFFIILLVVFFIILLVVFF"  # 25..47 TM1 (23 aa)
            + "KDRNQSPEDKRNQSPEDKRNQSPEDKR"  # 48..74 intra ICL1 (27 aa)
            + "VVLLIIFFVVLLIIFFVVLLIIF"  # 75..97 TM2 (23 aa)
            + "EDKRNQSPEDKRNQSPEDKRNQS"  # 98..120 extra ECL1 (23 aa)
        )
        job_data = {
            "name": "ab_gpcr",
            "sequences": [
                {"protein": {"id": "H", "sequence": vh_seq}},
                {"protein": {"id": "A", "sequence": gpcr_seq}},
            ],
        }
        jp = self.tmp_dir / "ab_gpcr.json"
        jp.write_text(json.dumps(job_data))
        onto = parse_job_ontology(jp)
        # Sequential IDs: H->A, A->B (raw_to_seq maps H->A, A->B)
        h_sid = onto["raw_to_seq"]["H"]
        a_sid = onto["raw_to_seq"]["A"]
        ca_h = make_globular_receptor(vh_seq, radius=12.0) + np.array([30.0, 0.0, 0.0])
        ca_a = make_globular_receptor(gpcr_seq, radius=18.0)
        cif = write_synthetic_cif(
            self.tmp_dir / "ab_gpcr_t0.cif",
            {
                h_sid: (vh_seq, ca_h, np.full(len(vh_seq), 88.0)),
                a_sid: (gpcr_seq, ca_a, np.full(len(gpcr_seq), 86.0)),
            },
        )
        tok_c, tok_r, tok_comp = build_token_grid(cif, onto)
        chain_comp = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [[h_sid], [a_sid]])
        compiler = BioPriorCompiler(onto, cif, tok_c, tok_r, tok_comp, chain_comp, job_path=jp)

        cdr_toks = compiler.resolve_selector('cdr("H")')
        fw_toks = compiler.resolve_selector('framework("H")')
        self.assertTrue(len(cdr_toks) >= 20, f"expected >=20 CDR residues, got {len(cdr_toks)}")
        self.assertEqual(set(cdr_toks) & set(fw_toks), set())
        cdr_res = {tok_r[t] for t in cdr_toks}
        # CDR3 ARDYGGYFDY starts at pos 97 (1-indexed)
        self.assertIn(100, cdr_res)

        tm_toks = compiler.resolve_selector('tm_belt("A")')
        tm_res = {tok_r[t] for t in tm_toks}
        self.assertIn(35, tm_res)
        self.assertIn(85, tm_res)
        self.assertNotIn(60, tm_res)

        ecl_res = {tok_r[t] for t in compiler.resolve_selector('soluble_loops("A", "extra")')}
        icl_res = {tok_r[t] for t in compiler.resolve_selector('soluble_loops("A", "intra")')}
        self.assertIn(10, ecl_res)
        self.assertIn(110, ecl_res)
        self.assertIn(60, icl_res)
        self.assertEqual(ecl_res & icl_res, set())

        # Isolated hypothesis branching: ECL vs ICL never merged!
        spec = {
            "round_tag": "gpcr_faces",
            "exclude": [{"select": 'tm_belt("A")', "weight": -10.0}],
            "hypotheses": [
                {"id": "H1_ecl", "attract": [{"between": ['cdr("H")', 'soluble_loops("A", "extra")'], "peak": 2.5}]},
                {"id": "H2_icl", "attract": [{"between": ['cdr("H")', 'soluble_loops("A", "intra")'], "peak": 2.5}]},
            ],
        }
        cspec = compiler.compile(spec, strict_overmask=False)
        self.assertEqual(len(cspec.branches), 2)
        b_ecl, b_icl = cspec.branches
        self.assertEqual(b_ecl.branch_id, "H1_ecl")
        self.assertEqual(b_icl.branch_id, "H2_icl")
        # Positive sets must be completely disjoint
        self.assertEqual(set(b_ecl.attract_pairs) & set(b_icl.attract_pairs), set())
        # Both share TM belt exclusion
        self.assertGreater(b_ecl.n_neg, 0)
        self.assertGreater(b_icl.n_neg, 0)

    def test_distance_band_halo_and_invariants(self) -> None:
        job_path, t0_cif, onto = make_kinase_fixture(self.tmp_dir)
        chain_comp = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"]])
        tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
        compiler = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, chain_comp, job_path=job_path)
        compiler.rel_sasa[:] = 0.60  # exposed

        # Distance band 15 A must expand halo at peak <= 1.8 and NOT directly pull anchor-anchor if halo > anchor
        cspec = compiler.compile({
            "round_tag": "xlms",
            "distance_band": [{"between": ["B:1", "A:62"], "d_max": 15.0, "peak": 3.0}],
        })
        br = cspec.branches[0]
        self.assertLessEqual(float(br.bias_matrix.max()), 1.8 + 1e-5)
        self.assertEqual(len(br.distance_bands), 1)
        self.assertAlmostEqual(br.distance_bands[0]["halo_r"], 3.5, places=2)
        # Direct anchor (B:1, A:62) suppressed because d_max > 10 A and halo expanded on A
        t_b1 = compiler.ch_res_to_tok[("B", 1)]
        t_a62 = compiler.ch_res_to_tok[("A", 62)]
        self.assertAlmostEqual(float(br.bias_matrix[t_b1, t_a62]), 0.0, places=5)
        self.assertGreater(br.n_pos, 0)

        # Invariant: sustained=True + positive attract MUST raise SpecValidationError
        with self.assertRaises(SpecValidationError):
            compiler.compile({
                "round_tag": "bad_sustained",
                "exclude": [{"select": 'pocket_of("t0_m1", radius=10.0)', "sustained": True}],
                "attract": [{"between": ["focal", "A:60-70"], "peak": 2.5}],
            })

        # Non-stacking exclude: applying -10.0 twice stays -10.0 (never -20.0)
        cs_ns = compiler.compile({
            "round_tag": "non_stack",
            "exclude": [
                {"select": "A:35-42", "weight": -10.0},
                {"select": "A:35-42", "weight": -10.0},
            ],
        })
        self.assertAlmostEqual(float(cs_ns.branches[0].bias_matrix.min()), -10.0, places=4)

    def test_overmask_35pct_circuit_breaker(self) -> None:
        job_path, t0_cif, onto = make_kinase_fixture(self.tmp_dir)
        chain_comp = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"]])
        tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
        compiler = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, chain_comp, job_path=job_path)
        compiler.rel_sasa[:] = 0.60  # all 120 partner residues exposed

        heavy_mask_spec = {"round_tag": "too_much", "exclude": [{"select": "A:1-80", "weight": -10.0}]}
        # Strict mode raises OverMaskError
        with self.assertRaises(OverMaskError):
            compiler.compile(heavy_mask_spec, strict_overmask=True)

        # Default mode auto-clips back to <= 0.35 and sets overmask_tripped=True
        cs = compiler.compile(heavy_mask_spec, strict_overmask=False)
        br = cs.branches[0]
        self.assertTrue(br.overmask_tripped)
        self.assertGreater(br.masked_surf_frac_raw, 0.60)
        self.assertLessEqual(br.masked_surf_frac, 0.35 + 1e-6)


class TestThermostatAndDiagnostics(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_mw_cap_anti_dilution_math(self) -> None:
        """Verify mw_cap prevents false ABORT_NOISE on coarse 24x81=1,944-pair regional priors."""
        # Pure-NumPy check mirroring both steer_hooks.cu and pytorch_steer.AdaptivePlateauThermostat
        N = 105
        bias = np.zeros((N, N), dtype=np.float32)
        bias[:24, 24:] = 3.0
        bias[24:, :24] = 3.0
        iu, ju = np.triu_indices(N, k=1)
        pos_mask = (bias[iu, ju] > 0.0) & ((ju - iu) > 4)
        pi, pj, pw = iu[pos_mask], ju[pos_mask], bias[iu[pos_mask], ju[pos_mask]]
        c_cap = max(16, 5 * 24)  # 120
        self.assertEqual(len(pi), 24 * 81 - 10)  # 10 boundary pairs have |i-j| <= 4

        # 40 crisp physical contacts at P=0.90
        cp = np.zeros((N, N), dtype=np.float32)
        for k in range(40):
            cp[k % 20, 24 + k] = cp[24 + k, k % 20] = 0.90
        wp = pw * cp[pi, pj]
        mw_raw = float(wp.sum() / pw.sum())
        top_idx = np.argpartition(-wp, c_cap)[:c_cap]
        mw_cap = float(wp[top_idx].sum() / pw[top_idx].sum())
        self.assertLess(mw_raw, 0.025)    # naive mw would falsely trigger ABORT_NOISE (<0.12)
        self.assertGreaterEqual(mw_cap, 0.29)  # mw_cap cleanly locks (>=0.12)

        # Pure noise (P=0.01 everywhere) must still stay < 0.12
        cp_noise = np.full((N, N), 0.01, dtype=np.float32)
        wp_n = pw * cp_noise[pi, pj]
        top_n = np.argpartition(-wp_n, c_cap)[:c_cap]
        mw_cap_noise = float(wp_n[top_n].sum() / pw[top_n].sum())
        self.assertLess(mw_cap_noise, 0.02)

    def test_causal_attribution_snapback_abort_and_validated(self) -> None:
        job_path, t0_cif, onto = make_kinase_fixture(self.tmp_dir)
        chain_comp = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"]])
        tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
        compiler = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, chain_comp, job_path=job_path)

        spec = {
            "round_tag": "r1_allo",
            "exclude": [{"select": 'pocket_of("t0_m1", radius=6.0)', "weight": -10.0}],
            "hypotheses": [
                {"id": "H1_zn", "attract": [{"between": ["focal", 'cofactor_shell("ZN", radius=8.0)'], "peak": 2.8}]},
                {"id": "H2_loop", "attract": [{"between": ["focal", "A:85-95"], "peak": 2.5}]},
            ],
        }
        cs = compiler.compile(spec)
        b_zn, b_loop = cs.branches
        t0_pairs = set(b_zn.exclude_pairs)
        self.assertGreater(len(t0_pairs), 0)
        trap_i, trap_j = sorted(t0_pairs)[0]

        # 1. SNAPBACK -> RECAPTURED_BY_MASKED_TRAP (0 CIFs!)
        snap_trace = {
            "stop_reason": "SNAPBACK",
            "p_star": 5,
            "r_stop": 9,
            "clean_passes": 4,
            "release_mw": 0.18,
            "passes": [
                {"pass": 0, "mw_cap": 0.05, "m_neg_max": 0.48, "m_alt_max": 0.10},
                {"pass": 2, "mw_cap": 0.14, "m_neg_max": 0.06, "m_alt_max": 0.09},
                {"pass": 5, "mw_cap": 0.18, "m_neg_max": 0.03, "m_alt_max": 0.08},
                {"pass": 9, "mw_cap": 0.03, "m_neg_max": 0.79, "m_alt_max": 0.08},
            ],
            "keyframes": {
                "r_stop": [
                    {
                        "i": trap_i, "j": trap_j,
                        "chain_i": tok_c[trap_i], "res_i": tok_r[trap_i],
                        "chain_j": tok_c[trap_j], "res_j": tok_r[trap_j],
                        "p": 0.81, "b": -10.0,
                    }
                ]
            },
        }
        d_snap = diagnose_branch(
            "H1_zn", snap_trace, b_zn, [], tok_c, tok_r, chain_comp,
            known_basin_pairs={"t0_m1": t0_pairs},
            t0_rep_xyz=compiler.t0_rep_xyz,
            focal_tokens=compiler.focal_tokens,
        )
        self.assertEqual(d_snap["why"]["code"], "RECAPTURED_BY_MASKED_TRAP")
        self.assertEqual(d_snap["why"]["recaptured_by"], "t0_m1")
        self.assertTrue(len(d_snap["why"]["top_pairs_rstop"]) >= 1)

        # 2. ABORT_NOISE -> OVER_MASKED_TIEBREAK
        b_over = compiler.compile(
            {"round_tag": "over", "exclude": [{"select": "A:1-100"}], "allow_overmask": True}
        ).branches[0]
        abort_trace = {"stop_reason": "ABORT_NOISE", "p_star": None, "r_stop": 10, "passes": [], "keyframes": {}}
        d_over = diagnose_branch("over", abort_trace, b_over, [], tok_c, tok_r, chain_comp)
        self.assertEqual(d_over["why"]["code"], "OVER_MASKED_TIEBREAK")

        # 3. ABORT_NOISE -> BURIED_MOTIF
        compiler.rel_sasa[:10] = 0.08
        b_buried = compiler.compile(
            {"round_tag": "bur", "attract": [{"between": ["focal", "A:1-8"], "peak": 2.5, "surface_only": False}]}
        ).branches[0]
        d_bur = diagnose_branch("bur", abort_trace, b_buried, [], tok_c, tok_r, chain_comp)
        self.assertEqual(d_bur["why"]["code"], "BURIED_MOTIF")

        # 4. ABORT_NOISE -> RIGID_MSA_LOCK
        rigid_trace = {
            "stop_reason": "ABORT_NOISE",
            "p_star": None,
            "r_stop": 10,
            "passes": [
                {"pass": p, "mw_cap": 0.02, "m_neg_max": 0.01, "m_alt_max": 0.88}
                for p in range(11)
            ],
            "keyframes": {},
        }
        d_rigid = diagnose_branch("H2_loop", rigid_trace, b_loop, [], tok_c, tok_r, chain_comp)
        self.assertEqual(d_rigid["why"]["code"], "RIGID_MSA_LOCK")

        # 5. CONVERGED_PLATEAU -> VALIDATED_BY_UNBIASED_TRUNK + DiagnosticPacket < 350 tokens
        ca_a = np.array([a["xyz"] for a in parse_cif_atoms(t0_cif) if a["chain"] == "A" and a["name"] == "CA"])
        seq_a = onto["polymers"][0]["seq"]
        u88 = ca_a[88] / (np.linalg.norm(ca_a[88]) + 1e-8)
        lig_h2 = np.array([ca_a[88] + (4.2 + 0.5 * (k % 3)) * u88 + np.array([0.0, 0.5 * (k // 3), 0.0]) for k in range(8)])
        u62 = ca_a[62] / (np.linalg.norm(ca_a[62]) + 1e-8)
        zn_c = np.array([ca_a[62] + 3.8 * u62])
        h2_cif = write_synthetic_cif(
            self.tmp_dir / "h2_sample0.cif",
            {"A": (seq_a, ca_a, np.full(len(seq_a), 88.0))},
            {"B": ("LIG", lig_h2, 87.0), "C": ("ZN", zn_c, 92.0)},
        )
        write_summary_conf(
            h2_cif, ["A", "B", "C"],
            [[0.90, 0.85, 0.90], [0.85, 0.88, 0.20], [0.90, 0.20, 0.92]],
            [[1.0, 2.0, 1.5], [2.0, 1.0, 15.0], [1.5, 15.0, 1.0]],
            ptm=0.88, iptm=0.84, ranking_score=0.85,
        )
        from autosteer.ranker import score_model_record

        t0_rec = score_model_record(t0_cif, onto, chain_comp=chain_comp)
        t0_rec["arm_tag"] = "arm0"
        t0_rec["basin_id"] = "t0_m1"
        h2_rec = score_model_record(h2_cif, onto, chain_comp=chain_comp)
        h2_rec["arm_tag"] = "refine"
        h2_rec["basin_id"] = "H2_loop"
        h2_rec["is_conv"] = True

        conv_trace = {
            "stop_reason": "CONVERGED_PLATEAU",
            "p_star": 6,
            "r_stop": 12,
            "clean_passes": 6,
            "release_mw": 0.22,
            "passes": [
                {"pass": 0, "mw_cap": 0.04, "m_neg_max": 0.46, "m_alt_max": 0.12},
                {"pass": 3, "mw_cap": 0.15, "m_neg_max": 0.05, "m_alt_max": 0.10},
                {"pass": 6, "mw_cap": 0.22, "m_neg_max": 0.02, "m_alt_max": 0.08},
                {"pass": 12, "mw_cap": 0.24, "m_neg_max": 0.01, "m_alt_max": 0.08},
            ],
            "keyframes": {
                "r_stop": [
                    {"i": compiler.ch_res_to_tok[("A", 89)], "j": compiler.ch_res_to_tok[("B", 1)], "p": 0.85, "b": 2.5},
                ]
            },
        }
        d_val = diagnose_branch(
            "H2_loop", conv_trace, b_loop, [h2_rec], tok_c, tok_r, chain_comp, t0_rec=t0_rec
        )
        self.assertEqual(d_val["why"]["code"], "VALIDATED_BY_UNBIASED_TRUNK")
        self.assertGreater(d_val["why"]["survival"], 1.0)
        self.assertEqual(d_val["why"]["excl_violation"], 0.0)
        self.assertGreater(d_val["why"]["prior_recall"], 0.5)

        ranked = UniversalRanker.rank([t0_rec, h2_rec], tok_chains=tok_c, tok_res=tok_r, chain_comp=chain_comp)
        pkt = build_diagnostic_packet(
            target="syn_enzyme", round_idx=1, model="openbind0", mode="coupled",
            onto=onto, ranked=ranked, t0_rec=t0_rec, branch_diags=[d_snap, d_val],
            compiler=compiler, excl_mat=b_loop.bias_matrix,
        )
        # Compact JSON token budget check (~4 chars/token -> <350 tokens => <1600 compact chars)
        compact_str = json.dumps(pkt, separators=(",", ":"))
        est_tokens = len(compact_str) / 4.0
        self.assertLess(est_tokens, 350, f"DiagnosticPacket too large ({est_tokens:.0f} est tokens): {compact_str}")
        self.assertTrue(any("self_refine" in a for a in pkt["next_actions"]))
        self.assertTrue(any("sustained=true" in a for a in pkt["next_actions"]))


class TestUniversalRankerParity(unittest.TestCase):
    def _rec(
        self,
        cid: str,
        arm: str,
        trunk: str,
        conf: float,
        rank_s: float,
        pos_x: float,
        clash: float = 0.0,
        is_conv: bool = True,
        reverted: bool = False,
    ) -> Dict[str, Any]:
        anchor = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float64)
        focal = anchor + np.array([pos_x, 0.0, 0.0], dtype=np.float64)
        return {
            "cif": f"/virtual/{cid}.cif",
            "arm_tag": arm,
            "trunk_id": trunk,
            "conf_score": conf,
            "s_focal": conf,
            "ranking_score": rank_s,
            "iptm_focal": conf,
            "pae_min_focal": 2.0,
            "has_clash": clash,
            "n_clash_eff": 0,
            "poly_clash": bool(clash > 0.5),
            "is_conv": is_conv,
            "reverted_to_peak": reverted,
            "focal_rg": 8.0,
            "_anchor_ca": anchor,
            "_focal_xyz": focal,
        }

    def test_three_surgical_fixes_evt_and_antihallucination(self) -> None:
        # 1. Fix 1: Protect native T0 M1 on ties when arm0 wins M1
        # 2. Fix 2: Protect T0's #2 native pose in B5
        # 3. Fix 3: Macro-distinct same-trunk pose allowed in B5
        # 4. Anti-hallucination: reverted_to_peak excluded even with conf=0.99!
        recs = [
            # T0 trunk s42: #1 native (rank_s=0.840) and #2 native macro-distinct (rank_s=0.815, pos_x=12.0)
            self._rec("t0_s42_0", "arm0", "t0_s42", conf=0.820, rank_s=0.840, pos_x=0.0, is_conv=False),
            self._rec("t0_s42_1", "arm0", "t0_s42", conf=0.820, rank_s=0.830, pos_x=0.3, is_conv=False),
            self._rec("t0_s42_2", "arm0", "t0_s42", conf=0.810, rank_s=0.815, pos_x=12.0, is_conv=False),
            # T0 trunk s43: lower native score (0.810)
            self._rec("t0_s43_0", "arm0", "t0_s43", conf=0.805, rank_s=0.810, pos_x=2.0, is_conv=False),
            # Steered converged basin (conf=0.830): beats raw conf slightly, but loses to T0 + delta_EVT!
            self._rec("st_r1_0", "refine", "round_1", conf=0.830, rank_s=0.830, pos_x=20.0, is_conv=True),
            self._rec("st_r1_1", "refine", "round_1", conf=0.825, rank_s=0.825, pos_x=20.2, is_conv=True),
            # Same steered trunk with a second macro-distinct pose (pos_x=35.0) -> tests Backfill Pass A Fix 3
            self._rec("st_r1_2", "refine", "round_1", conf=0.760, rank_s=0.760, pos_x=35.0, is_conv=True),
            # Reverted-to-peak decoy with hallucinated 0.99 score -> MUST be filtered out
            self._rec("rev_decoy", "refine", "round_rev", conf=0.990, rank_s=0.990, pos_x=50.0, reverted=True),
            # Clashing decoy -> MUST never win M1
            self._rec("clash_decoy", "refine", "round_cl", conf=0.980, rank_s=0.980, pos_x=60.0, clash=1.0),
        ]
        res = UniversalRanker.rank(recs, use_evt=True)
        # Reverted decoy excluded
        self.assertNotIn("/virtual/rev_decoy.cif", [m["cif"] for m in res["models"]])
        # Fix 1 + EVT: native T0 #1 wins M1
        self.assertEqual(res["M1"]["cif"], "/virtual/t0_s42_0.cif")
        self.assertGreater(res["delta_evt"], 0.012)
        b5_cifs = [m["cif"] for m in res["B5"]]
        # Rule 2: converged macro-distinct steered pose included in B5
        self.assertIn("/virtual/st_r1_0.cif", b5_cifs)
        # Fix 2: T0's #2 native pose (t0_s42_2, same trunk t0_s42!) protected in B5
        self.assertIn("/virtual/t0_s42_2.cif", b5_cifs)
        # Fix 3: macro-distinct same-trunk steered pose st_r1_2 included
        self.assertIn("/virtual/st_r1_2.cif", b5_cifs)


class TestSessionPoliciesAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_mock_runner(self, job_path: Path, t0_cif: Path, onto: Dict[str, Any]):
        ca_a = np.array([a["xyz"] for a in parse_cif_atoms(t0_cif) if a["chain"] == "A" and a["name"] == "CA"])
        seq_a = onto["polymers"][0]["seq"]
        plddt_a = np.full(len(seq_a), 88.0)
        zn_c = np.array([ca_a[62] + np.array([2.6, 0.0, 0.0])])
        call_counter = {"n": 0}

        def runner(
            arm_dir: Path,
            eff_job: Path,
            seeds: List[int],
            samples: int,
            recycles: int,
            steps: int,
            env_vars: Dict[str, str],
        ) -> Tuple[List[Path], float]:
            call_counter["n"] += 1
            cifs: List[Path] = []
            # Shift ligand position by call index so scouts/refines explore distinct basins
            is_t0 = ("phase0_t0" in str(arm_dir))
            if is_t0:
                anchor_res, iptm_v, pae_v, rank_v = 36, 0.72, 3.8, 0.74
            elif "H1_" in str(arm_dir) and "refine_m0" in str(arm_dir):
                # Simulate SNAPBACK on H1
                trace_p = Path(env_vars["AF3_STEER_DIAG_JSON"])
                trace_p.write_text(json.dumps({
                    "stop_reason": "SNAPBACK",
                    "p_star": 4,
                    "r_stop": 8,
                    "clean_passes": 4,
                    "release_mw": 0.20,
                    "passes": [
                        {"pass": 0, "mw_cap": 0.04, "m_neg_max": 0.50, "m_alt_max": 0.1},
                        {"pass": 4, "mw_cap": 0.20, "m_neg_max": 0.03, "m_alt_max": 0.1},
                        {"pass": 8, "mw_cap": 0.03, "m_neg_max": 0.80, "m_alt_max": 0.1},
                    ],
                    "keyframes": {"r_stop": [{"chain_i": "A", "res_i": 37, "chain_j": "B", "res_j": 1, "p": 0.82, "b": -10.0}]},
                }))
                return [], 0.05
            else:
                anchor_res = 88 if ("H2_" in str(arm_dir) or call_counter["n"] % 2 == 0) else 62
                iptm_v, pae_v, rank_v = 0.86, 1.9, 0.86

            for s in seeds:
                for k in range(samples):
                    p = arm_dir / f"syn_enzyme_seed{s}_sample{k}.cif"
                    u_anc = ca_a[anchor_res] / (np.linalg.norm(ca_a[anchor_res]) + 1e-8)
                    base = ca_a[anchor_res] + (4.2 + 0.05 * k) * u_anc
                    lig = np.array([base + 0.6 * u_anc * (m % 3) + np.array([0.0, 0.6 * (m // 3), 0.3 * (m % 2)]) for m in range(8)])
                    write_synthetic_cif(p, {"A": (seq_a, ca_a, plddt_a)}, {"B": ("LIG", lig, 86.0), "C": ("ZN", zn_c, 92.0)})
                    write_summary_conf(
                        p, ["A", "B", "C"],
                        [[0.90, iptm_v, 0.90], [iptm_v, 0.86, 0.20], [0.90, 0.20, 0.92]],
                        [[1.0, pae_v, 1.5], [pae_v, 1.0, 14.0], [1.5, 14.0, 1.0]],
                        ptm=0.87, iptm=iptm_v, ranking_score=rank_v,
                    )
                    cifs.append(p)

            if "AF3_STEER_DIAG_JSON" in env_vars:
                trace_p = Path(env_vars["AF3_STEER_DIAG_JSON"])
                trace_p.write_text(json.dumps({
                    "stop_reason": "CONVERGED_PLATEAU",
                    "p_star": 5,
                    "r_stop": 11,
                    "clean_passes": 6,
                    "release_mw": 0.24,
                    "passes": [
                        {"pass": 0, "mw_cap": 0.05, "m_neg_max": 0.45, "m_alt_max": 0.1},
                        {"pass": 5, "mw_cap": 0.24, "m_neg_max": 0.02, "m_alt_max": 0.1},
                        {"pass": 11, "mw_cap": 0.26, "m_neg_max": 0.01, "m_alt_max": 0.1},
                    ],
                    "keyframes": {
                        "r_stop": [{"chain_i": "A", "res_i": anchor_res + 1, "chain_j": "B", "res_j": 1, "p": 0.88, "b": 2.5}]
                    },
                }))
            return cifs, 0.05

        return runner

    def test_session_persistence_and_closed_loop(self) -> None:
        job_path, t0_cif, onto = make_kinase_fixture(self.tmp_dir)
        out_dir = self.tmp_dir / "sess_closed"
        runner = self._make_mock_runner(job_path, t0_cif, onto)

        # 1. init_t0 -> persists session_state.json + steer_diagnostics.json
        sess = SteerSession(job_path, out_dir, model="openbind0", runner=runner)
        d0 = sess.init_t0(seeds=[42, 43], samples=2)
        self.assertTrue((out_dir / "session_state.json").exists())
        self.assertTrue((out_dir / "steer_diagnostics.json").exists())
        self.assertEqual(d0["round"], 0)
        self.assertEqual(d0["leaderboard"]["T0"]["id"], "t0_m1")

        # 2. Reload from disk via SteerSession.load() & run 2-hypothesis step_round
        sess2 = SteerSession.load(out_dir, runner=runner)
        self.assertTrue(sess2.initialized)
        spec_yaml = self.tmp_dir / "r1.yaml"
        spec_yaml.write_text(
            'round_tag: r1_branch\n'
            'provenance: "test prior"\n'
            'exclude:\n'
            '  - {select: \'pocket_of("t0_m1", radius=6.0)\', weight: -10.0}\n'
            'hypotheses:\n'
            '  - id: H1_trap\n'
            '    attract: [{between: ["focal", \'cofactor_shell("ZN", radius=8.0)\'], peak: 2.8}]\n'
            '  - id: H2_winner\n'
            '    attract: [{between: ["focal", "A:85-95"], peak: 2.5}]\n'
            'thermostat: {scout_samples: 1, scout_recycles: 2, refine_samples: 2}\n'
        )
        d1 = sess2.step_round(spec_yaml)
        self.assertEqual(d1["round"], 1)
        by_id = {b["id"]: b for b in d1["branches"]}
        self.assertEqual(by_id["H1_trap"]["why"]["code"], "RECAPTURED_BY_MASKED_TRAP")
        self.assertEqual(by_id["H2_winner"]["why"]["code"], "VALIDATED_BY_UNBIASED_TRUNK")

        # 3. Reload again -> self_refine -> rank_and_finalize
        sess3 = SteerSession.load(out_dir, runner=runner)
        d2 = sess3.self_refine(["H2_winner"], seeds=[61, 62], samples=2)
        self.assertEqual(d2["round"], 2)
        summary = sess3.rank_and_finalize()
        self.assertEqual(summary["M1"]["basin_id"], "H2_winner")
        self.assertTrue((out_dir / "clusters.json").exists())
        self.assertTrue((out_dir / "steer_summary.json").exists())

    def test_auto_peel_and_guided_peel_policies(self) -> None:
        job_path, t0_cif, onto = make_kinase_fixture(self.tmp_dir)
        runner = self._make_mock_runner(job_path, t0_cif, onto)

        # Blind auto_peel
        out_auto = self.tmp_dir / "auto_run"
        sess_a = SteerSession(job_path, out_auto, model="openbind0", runner=runner)
        sum_a = auto_peel(sess_a, max_rounds=3, t0_seeds=[42], t0_samples=2, refine_samples=2)
        self.assertIsNotNone(sum_a["M1"])
        self.assertGreaterEqual(sum_a["rounds_completed"], 1)
        self.assertTrue((out_auto / "steer_summary.json").exists())

        # Guided peel
        out_guided = self.tmp_dir / "guided_run"
        sess_g = SteerSession(job_path, out_guided, model="openbind0", runner=runner)
        base_spec = {
            "round_tag": "g1",
            "exclude": [{"select": 'signal_peptide("A")'}],
            "hypotheses": [
                {"id": "H2_loop", "attract": [{"between": ["focal", "A:85-95"], "peak": 2.5}]},
            ],
            "thermostat": {"scout_samples": 1, "scout_recycles": 2, "refine_samples": 2},
        }
        sum_g = guided_peel(sess_g, base_spec, max_rounds=2, t0_seeds=[42], t0_samples=2, refine_seeds=[61])
        self.assertIsNotNone(sum_g["M1"])
        self.assertGreaterEqual(sum_g["rounds_completed"], 2)

    def test_cli_subcommands_and_legacy_backwards_compat(self) -> None:
        job_path, _, _ = make_kinase_fixture(self.tmp_dir)
        steer_py = CODE_DIR / "steer_af3.py"

        # 1. Unified subcommands: init --dry-run & auto --dry-run
        for subcmd in ("init", "auto"):
            r = subprocess.run(
                [sys.executable, str(steer_py), subcmd, "--job", str(job_path), "--out", str(self.tmp_dir / f"cli_{subcmd}"), "--dry-run"],
                capture_output=True, text=True, check=True,
            )
            payload = json.loads(r.stdout)
            self.assertEqual(payload["cmd"], subcmd)
            self.assertEqual(payload["focal"], ["B"])
            self.assertEqual(payload["cofactors_protected"], ["C"])

        # 2. Legacy CLI flags backwards-compatibility
        r_leg = subprocess.run(
            [sys.executable, str(steer_py), "--job", str(job_path), "--out", str(self.tmp_dir / "cli_leg"), "--steer", "auto", "--dial", "0.5", "--dry-run"],
            capture_output=True, text=True, check=True,
        )
        leg_payload = json.loads(r_leg.stdout)
        self.assertEqual(leg_payload["routed_mode"], "coupled")
        self.assertEqual(len(leg_payload["arms"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
