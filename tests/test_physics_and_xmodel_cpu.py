#!/usr/bin/env python3
"""Comprehensive CPU unit tests for `physics_metrics.py` and `cross_model.py`.

Zero GPU calls, zero network calls, zero external dependencies beyond stdlib + NumPy.
Run with:
    python3 -m unittest repo_release/tests/test_physics_and_xmodel_cpu.py -v
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from autosteer.cross_model import (
    MODEL_REGISTRY,
    cross_model_consensus,
    import_external_predictions,
    parse_structure_atoms_any,
    probe_models,
)
from autosteer.geometry import build_token_grid, focal_rmsd_between
from autosteer.physics_metrics import (
    calc_d0,
    calc_d0_array,
    check_pose_geometry,
    compute_ipsae_and_lis,
    compute_pdockq_from_atoms,
    load_pae_for_structure,
    ptm_func,
    score_interface_physics,
)
from autosteer.ranker import UniversalRanker

AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


# ---------------------------------------------------------------------------
# Synthetic mmCIF & PDB Writers (100% Deterministic)
# ---------------------------------------------------------------------------
def _make_chain_coords(n_res: int, origin: Tuple[float, float, float], step_x: float = 3.8) -> np.ndarray:
    """Create a clean linear extended chain with realistic peptide bond spacing (C(i)-N(i+1) = 1.4 A)."""
    ox, oy, oz = origin
    xs = ox + np.arange(n_res, dtype=np.float64) * step_x
    ys = np.full(n_res, oy, dtype=np.float64)
    zs = np.full(n_res, oz, dtype=np.float64)
    return np.stack([xs, ys, zs], axis=-1)


def write_cif(
    path: Path,
    protein_chains: Dict[str, Tuple[str, np.ndarray, np.ndarray]],
    ligands: Optional[Dict[str, Tuple[str, np.ndarray, float]]] = None,
) -> Path:
    lines = [
        "data_test",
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
        for k, (x, y, z) in enumerate(lig_xyz, start=1):
            lines.append(f"HETATM {aid} C C{k} {comp} {cid} 1 {x:.3f} {y:.3f} {z:.3f} {b_val:.2f}")
            aid += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_pdb(
    path: Path,
    protein_chains: Dict[str, Tuple[str, np.ndarray, np.ndarray]],
    ligands: Optional[Dict[str, Tuple[str, np.ndarray, float]]] = None,
) -> Path:
    lines: List[str] = []
    aid = 1
    for cid, (seq, ca_xyz, plddt) in protein_chains.items():
        for idx, aa in enumerate(seq):
            r = idx + 1
            comp = AA1_TO_AA3.get(aa.upper(), "ALA")
            x, y, z = ca_xyz[idx]
            b = float(plddt[idx])
            atom_defs = [
                ("N", "N", x - 1.2, y, z),
                ("CA", "C", x, y, z),
                ("C", "C", x + 1.2, y, z),
                ("O", "O", x + 1.2, y + 1.2, z),
            ]
            if aa.upper() != "G":
                atom_defs.append(("CB", "C", x, y - 1.5, z))
            for aname, elem, ax, ay, az in atom_defs:
                lines.append(
                    f"ATOM  {aid:5d}  {aname:<3s} {comp:>3s} {cid:1s}{r:4d}    "
                    f"{ax:8.3f}{ay:8.3f}{az:8.3f}  1.00{b:6.2f}          {elem:>2s}"
                )
                aid += 1
    for cid, (comp, lig_xyz, b_val) in (ligands or {}).items():
        for k, (x, y, z) in enumerate(lig_xyz, start=1):
            aname = f"C{k}"[:4]
            lines.append(
                f"HETATM{aid:5d} {aname:<4s} {comp[:3]:>3s} {cid:1s}{1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{b_val:6.2f}           C"
            )
            aid += 1
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def make_dimer_onto(len_a: int = 20, len_b: int = 12) -> Dict[str, Any]:
    return {
        "name": "syn_dimer",
        "chain_order": ["A", "B"],
        "polymers": [
            {"id": "A", "kind": "protein", "length": len_a, "seq": "A" * len_a},
            {"id": "B", "kind": "protein", "length": len_b, "seq": "A" * len_b},
        ],
        "ligands": [],
        "steered_ligs": [],
        "cofactors": [],
        "focal_chains": ["B"],
        "partner_chains": ["A"],
        "has_nucleic": False,
    }


def make_ligand_onto(len_a: int = 24) -> Dict[str, Any]:
    return {
        "name": "syn_lig",
        "chain_order": ["A", "B"],
        "polymers": [
            {"id": "A", "kind": "protein", "length": len_a, "seq": "A" * len_a},
        ],
        "ligands": [{"id": "B", "ccd": ("LIG",), "smiles": "CCCCCC", "is_cofactor": False}],
        "steered_ligs": [{"id": "B", "ccd": ("LIG",), "smiles": "CCCCCC", "is_cofactor": False}],
        "cofactors": [],
        "focal_chains": ["B"],
        "partner_chains": ["A"],
        "has_nucleic": False,
    }


# ---------------------------------------------------------------------------
# 1. Dunbrack ipSAE, Kim LIS/iLIS, pDockQ/pDockQ2 Tests
# ---------------------------------------------------------------------------
class TestIpsaeLisPdockq(unittest.TestCase):
    def test_calc_d0_exact_values(self) -> None:
        self.assertEqual(calc_d0(20, "protein"), 1.0)
        self.assertEqual(calc_d0(20, "nucleic_acid"), 2.0)
        self.assertEqual(calc_d0(27, "protein"), 1.0)
        self.assertEqual(calc_d0(27, "nucleic_acid"), 2.0)
        expected_100 = 1.24 * (85.0 ** (1.0 / 3.0)) - 1.8
        self.assertAlmostEqual(calc_d0(100, "protein"), expected_100, places=10)
        self.assertAlmostEqual(calc_d0(100, "nucleic_acid"), expected_100, places=10)

        arr_out = calc_d0_array(np.array([0, 10, 20, 27, 100]), "protein")
        for x, y in zip([0, 10, 20, 27, 100], arr_out):
            self.assertAlmostEqual(float(y), calc_d0(x, "protein"), places=10)

        arr_na = calc_d0_array(np.array([5, 20, 100]), "nucleic_acid")
        for x, y in zip([5, 20, 100], arr_na):
            self.assertAlmostEqual(float(y), calc_d0(x, "nucleic_acid"), places=10)

        self.assertAlmostEqual(float(ptm_func(0.0, 2.0)), 1.0, places=10)
        self.assertAlmostEqual(float(ptm_func(2.0, 2.0)), 0.5, places=10)

    def test_disordered_tail_immunity_and_3d_ilis_gating(self) -> None:
        # 40 ordered residues on A + 40 ordered residues on B with sharp interface (PAE=1.5 A)
        n_a, n_b = 40, 40
        n_tot = n_a + n_b
        pae_clean = np.full((n_tot, n_tot), 1.5, dtype=np.float64)
        np.fill_diagonal(pae_clean, 0.2)
        chains_clean = ["A"] * n_a + ["B"] * n_b
        res_clean = list(range(1, n_a + 1)) + list(range(1, n_b + 1))

        # Place A and B in 3D contact (~5.0 A apart along Y)
        xyz_a = np.stack([np.linspace(0, 20, n_a), np.zeros(n_a), np.zeros(n_a)], axis=-1)
        xyz_b = np.stack([np.linspace(0, 20, n_b), np.full(n_b, 5.0), np.zeros(n_b)], axis=-1)
        rep_clean = np.vstack([xyz_a, xyz_b])
        plddt_clean = np.full(n_tot, 90.0, dtype=np.float64)

        res_clean_scores = compute_ipsae_and_lis(
            pae_clean,
            chains_clean,
            token_res=res_clean,
            focal_chains=["B"],
            partner_chains=["A"],
            rep_xyz=rep_clean,
            plddt=plddt_clean,
        )
        self.assertGreater(res_clean_scores["ipsae"], 0.55)
        self.assertAlmostEqual(res_clean_scores["lis"], (12.0 - 1.5) / 12.0, places=5)
        self.assertGreater(res_clean_scores["ilis"], 0.80)
        self.assertGreater(res_clean_scores["pdockq"], 0.50)
        self.assertGreater(res_clean_scores["pdockq2"], 0.70)

        # Now append a 100-residue disordered tail (PAE = 28.0 A everywhere cross-interface) to A!
        n_tail = 100
        n_ext = n_tot + n_tail
        pae_tail = np.full((n_ext, n_ext), 28.0, dtype=np.float64)
        # Keep A(0..39) and B(140..179) exact same PAE block
        idx_a = slice(0, n_a)
        idx_b = slice(n_a + n_tail, n_ext)
        pae_tail[idx_a, idx_a] = pae_clean[:n_a, :n_a]
        pae_tail[idx_a, idx_b] = pae_clean[:n_a, n_a:]
        pae_tail[idx_b, idx_a] = pae_clean[n_a:, :n_a]
        pae_tail[idx_b, idx_b] = pae_clean[n_a:, n_a:]

        chains_tail = ["A"] * (n_a + n_tail) + ["B"] * n_b
        res_tail = list(range(1, n_a + n_tail + 1)) + list(range(1, n_b + 1))
        xyz_tail = np.stack([np.linspace(100, 300, n_tail), np.full(n_tail, 80.0), np.zeros(n_tail)], axis=-1)
        rep_tail = np.vstack([xyz_a, xyz_tail, xyz_b])
        plddt_tail = np.concatenate([np.full(n_a, 90.0), np.full(n_tail, 35.0), np.full(n_b, 90.0)])

        res_tail_scores = compute_ipsae_and_lis(
            pae_tail,
            chains_tail,
            token_res=res_tail,
            focal_chains=["B"],
            partner_chains=["A"],
            rep_xyz=rep_tail,
            plddt=plddt_tail,
        )

        # Global mean cross-PAE degrades drastically with the 100-residue tail...
        global_pae_clean = float(np.mean(pae_clean[:n_a, n_a:]))
        global_pae_tail = float(np.mean(pae_tail[: n_a + n_tail, idx_b]))
        self.assertGreater(global_pae_tail, global_pae_clean + 15.0)
        # ...yet Dunbrack ipSAE (d0res & d0dom) and Kim LIS/iLIS are 100% INVARIANT!
        self.assertAlmostEqual(res_tail_scores["ipsae"], res_clean_scores["ipsae"], places=5)
        self.assertAlmostEqual(res_tail_scores["ipsae_min"], res_clean_scores["ipsae_min"], places=5)
        self.assertAlmostEqual(res_tail_scores["ipsae_d0dom"], res_clean_scores["ipsae_d0dom"], places=5)
        self.assertAlmostEqual(res_tail_scores["lis"], res_clean_scores["lis"], places=5)
        self.assertEqual(res_tail_scores["lia"], res_clean_scores["lia"])
        self.assertAlmostEqual(res_tail_scores["ilis"], res_clean_scores["ilis"], places=5)
        self.assertAlmostEqual(res_tail_scores["pdockq"], res_clean_scores["pdockq"], places=5)

        # Verify iLIS == 0.0 when low-PAE residues are > 20 A apart in 3D!
        rep_far = np.vstack([xyz_a, xyz_b + np.array([0.0, 25.0, 0.0])])
        res_far = compute_ipsae_and_lis(
            pae_clean,
            chains_clean,
            token_res=res_clean,
            focal_chains=["B"],
            partner_chains=["A"],
            rep_xyz=rep_far,
            plddt=plddt_clean,
        )
        self.assertGreater(res_far["lis"], 0.80)
        self.assertEqual(res_far["clia"], 0)
        self.assertEqual(res_far["clis"], 0.0)
        self.assertEqual(res_far["ilis"], 0.0)
        self.assertEqual(res_far["pdockq"], 0.0)
        self.assertEqual(res_far["pdockq2"], 0.0)

    def test_multi_atom_ligand_token_collapsing(self) -> None:
        # 30 protein residues on A + 6 heavy atoms of one ligand residue (B, res=1)
        n_prot = 30
        n_lig_atoms = 6
        n = n_prot + n_lig_atoms
        pae = np.full((n, n), 1.8, dtype=np.float64)
        # Make one ligand atom have lower PAE (1.0 A) so min-collapsing picks it up
        pae[:n_prot, n_prot] = 1.0
        pae[n_prot, :n_prot] = 1.0
        tchains = ["A"] * n_prot + ["B"] * n_lig_atoms
        tres = list(range(1, n_prot + 1)) + [1] * n_lig_atoms
        res = compute_ipsae_and_lis(pae, tchains, token_res=tres, focal_chains=["B"], partner_chains=["A"])
        # After collapse, B has 1 residue and A has 30 residues, with cross-PAE = 1.0 A -> LIA = 60
        self.assertEqual(res["lia"], 60)
        self.assertAlmostEqual(res["lis"], (12.0 - 1.0) / 12.0, places=5)
        self.assertGreater(res["ipsae"], 0.50)


# ---------------------------------------------------------------------------
# 2. PoseBusters-Lite Geometry, Exclusions, Boltz .npz & Summary Fallback Tests
# ---------------------------------------------------------------------------
class TestGeometryAndPaeLoaders(unittest.TestCase):
    def test_geometry_clean_vs_clash_and_chain_break(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            onto = make_dimer_onto(16, 10)
            ca_a = _make_chain_coords(16, (0.0, 0.0, 0.0))
            ca_b_clean = _make_chain_coords(10, (4.0, 5.5, 0.0))
            pld_a = np.full(16, 88.0)
            pld_b = np.full(10, 86.0)

            clean_cif = write_cif(tmp / "clean.cif", {"A": ("A" * 16, ca_a, pld_a), "B": ("A" * 10, ca_b_clean, pld_b)})
            g_clean = check_pose_geometry(clean_cif, onto)
            self.assertTrue(g_clean["geometry_valid"])
            self.assertTrue(g_clean["pb_lite_valid"])
            self.assertEqual(g_clean["n_bb_clash_21a"], 0)
            self.assertEqual(g_clean["n_severe_overlap_15a"], 0)
            self.assertEqual(g_clean["n_chain_breaks"], 0)
            self.assertEqual(g_clean["flags"], [])

            # Severe clash: place B directly overlapping A
            ca_b_clash = _make_chain_coords(10, (0.2, 0.2, 0.0))
            clash_cif = write_cif(tmp / "clash.cif", {"A": ("A" * 16, ca_a, pld_a), "B": ("A" * 10, ca_b_clash, pld_b)})
            g_clash = check_pose_geometry(clash_cif, onto)
            self.assertFalse(g_clash["geometry_valid"])
            self.assertFalse(g_clash["pb_lite_valid"])
            self.assertGreater(g_clash["n_bb_clash_21a"], 0)
            self.assertGreater(g_clash["n_severe_overlap_15a"], 0)
            self.assertIn("POLYMER_BB_CLASH", g_clash["flags"])
            self.assertIn("SEVERE_OVERLAP", g_clash["flags"])

            # Chain break: insert a 6 A jump between residue 5 and 6 of chain A
            ca_a_brk = ca_a.copy()
            ca_a_brk[5:, 0] += 6.0
            brk_cif = write_cif(tmp / "break.cif", {"A": ("A" * 16, ca_a_brk, pld_a), "B": ("A" * 10, ca_b_clean, pld_b)})
            g_brk = check_pose_geometry(brk_cif, onto)
            self.assertFalse(g_brk["geometry_valid"])
            self.assertEqual(g_brk["n_chain_breaks"], 1)
            self.assertIn("CHAIN_BREAK", g_brk["flags"])

    def test_ligand_physicality_enclosure_and_exclusion_violation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            onto = make_ligand_onto(26)
            # Surround origin (0, 0, 0) with 26 receptor residues placed on a sphere of radius 5.5 A
            dirs = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        v = np.array([dx, dy, dz], dtype=np.float64)
                        v /= np.linalg.norm(v)
                        dirs.append(v * 5.5)
            # Keep residues non-consecutive in peptide continuity check? Actually write as single-atom CA or spaced
            # Better: put receptor residues in a clean pocket shell with realistic peptide bonds along 3 loops?
            # Wait: check_pose_geometry checks C(i)->N(i+1) >= 1.65 A, so let's build a pocket around (0,0,0)
            # by placing 26 residues as a tight helix/cage or verify enclosure directly.
            # Build a compact helical cage of 26 residues around (0,0,0) with step ~3.8 A between consecutive CAs:
            # Wait: easier! Place ligand at (0,0,0) with valid 1.45 A ring bonds; put 26 receptor residues at r=5.5 A
            # as separate non-breaking chains? Or keep chain A with valid peptide spacing in a folded box, OR check
            # pocket_enclosure directly on a spherical shell where chain breaks aren't asserted.
            # Even better: build a 3D coil with consecutive CA distance = 3.8 A that wraps around (0,0,0)!
            # Even simpler: place residues on 6 faces around (0,0,0) using a valid continuous polyline with step 3.8 A!
            pts = np.asarray(dirs, dtype=np.float64)
            pld_a = np.full(len(pts), 90.0)

            # Valid 6-atom hexagon ligand centered at (0, 0, 0) with exact 1.40 A bond lengths
            ang = np.linspace(0, 2 * math.pi, 6, endpoint=False)
            lig_valid = np.stack([1.40 * np.cos(ang), 1.40 * np.sin(ang), np.zeros(6)], axis=-1)

            # Enclosed ligand inside receptor shell (radius ~5.5 A, ligand radius 1.4 A -> dist ~4.1 A)
            enclosed_cif = write_cif(
                tmp / "enclosed.cif",
                {"A": ("A" * len(pts), pts, pld_a)},
                {"B": ("LIG", lig_valid, 92.0)},
            )
            g_enc = check_pose_geometry(enclosed_cif, onto)
            self.assertTrue(g_enc["lig_bonds_valid"])
            self.assertEqual(g_enc["n_lig_exploded"], 0)
            self.assertEqual(g_enc["n_lig_intra_clash"], 0)
            self.assertGreater(g_enc["ligand_c45"], 0)
            self.assertGreater(g_enc["pocket_enclosure"], 0.85)

            # Floating unburied ligand 25 A away from receptor
            lig_float = lig_valid + np.array([25.0, 25.0, 25.0])
            float_cif = write_cif(
                tmp / "floating.cif",
                {"A": ("A" * len(pts), pts, pld_a)},
                {"B": ("LIG", lig_float, 60.0)},
            )
            g_flt = check_pose_geometry(float_cif, onto)
            self.assertTrue(g_flt["lig_bonds_valid"])
            self.assertEqual(g_flt["ligand_c45"], 0)
            self.assertEqual(g_flt["pocket_enclosure"], 0.0)
            self.assertFalse(g_flt["pb_lite_valid"])
            self.assertIn("LIGAND_UNBOUND", g_flt["flags"])

            # Exploded ligand (one atom 6.0 A away from the rest + two atoms 0.5 A apart)
            lig_bad = lig_valid.copy()
            lig_bad[0] += np.array([6.0, 0.0, 0.0])
            lig_bad[2] = lig_bad[1] + np.array([0.4, 0.0, 0.0])
            bad_cif = write_cif(
                tmp / "exploded.cif",
                {"A": ("A" * len(pts), pts, pld_a)},
                {"B": ("LIG", lig_bad, 70.0)},
            )
            g_bad = check_pose_geometry(bad_cif, onto)
            self.assertFalse(g_bad["lig_bonds_valid"])
            self.assertGreater(g_bad["n_lig_exploded"], 0)
            self.assertGreater(g_bad["n_lig_intra_clash"], 0)
            self.assertFalse(g_bad["pb_lite_valid"])
            self.assertIn("LIGAND_BOND_EXPLODED", g_bad["flags"])
            self.assertIn("LIGAND_INTRA_CLASH", g_bad["flags"])

            # Exclusion violation on forbidden contacts
            tc, tr, _ = build_token_grid(enclosed_cif, onto)
            # Mark all contacts between chain A tokens (0..25) and chain B tokens (26..31) as forbidden
            forbidden = {(i, j) for i in range(len(pts)) for j in range(len(pts), len(tc))}
            g_excl = check_pose_geometry(
                enclosed_cif,
                onto,
                pinned_exclude_pairs=forbidden,
                tok_chains=tc,
                tok_res=tr,
                chain_comp={"A": 0, "B": 1},
            )
            self.assertAlmostEqual(g_excl["excl_violation"], 1.0, places=5)
            self.assertIn("EXCL_VIOLATION", g_excl["flags"])

            # Disjoint exclusions should yield 0.0 violation
            g_ok_excl = check_pose_geometry(
                enclosed_cif,
                onto,
                pinned_exclude_pairs={(999, 1000)},
                tok_chains=tc,
                tok_res=tr,
                chain_comp={"A": 0, "B": 1},
            )
            self.assertEqual(g_ok_excl["excl_violation"], 0.0)
            self.assertNotIn("EXCL_VIOLATION", g_ok_excl["flags"])

    def test_boltz_npz_loader_and_summary_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            onto = make_dimer_onto(12, 10)
            ca_a = _make_chain_coords(12, (0.0, 0.0, 0.0))
            ca_b = _make_chain_coords(10, (2.0, 5.2, 0.0))
            pld_a = np.full(12, 91.0)
            pld_b = np.full(10, 89.0)

            # Case 1: Boltz-2 `.npz` PAE file (`pae_<stem>.npz`)
            boltz_cif = write_cif(tmp / "boltz_m0.cif", {"A": ("A" * 12, ca_a, pld_a), "B": ("A" * 10, ca_b, pld_b)})
            pae_2d = np.full((22, 22), 2.0, dtype=np.float32)
            np.savez(tmp / "pae_boltz_m0.npz", pae=pae_2d)

            loaded_npz = load_pae_for_structure(boltz_cif)
            self.assertEqual(loaded_npz["pae_source"], "full_2d")
            self.assertEqual(loaded_npz["pae"].shape, (22, 22))

            phys_npz = score_interface_physics(boltz_cif, onto)
            self.assertEqual(phys_npz["pae_source"], "full_2d")
            # For n0res=12 <= 27, d0=1.0 -> exact ptm(2.0, 1.0) = 1/(1+4) = 0.2
            self.assertAlmostEqual(phys_npz["ipsae"], 0.2, places=5)
            self.assertGreater(phys_npz["ilis"], 0.70)
            self.assertGreater(phys_npz["pdockq"], 0.0)
            self.assertTrue(phys_npz["pb_lite_valid"])

            # Case 1b: AF3 `<stem>_confidences.json` full 2D loader + multi-atom token_res_ids
            af3_cif = write_cif(tmp / "af3_m0.cif", {"A": ("A" * 12, ca_a, pld_a), "B": ("A" * 10, ca_b, pld_b)})
            pae_sharp = np.full((22, 22), 1.0, dtype=np.float64)
            (tmp / "af3_m0_confidences.json").write_text(
                json.dumps(
                    {
                        "pae": pae_sharp.tolist(),
                        "token_chain_ids": ["A"] * 12 + ["B"] * 10,
                        "token_res_ids": list(range(1, 13)) + list(range(1, 11)),
                    }
                )
            )
            phys_af3 = score_interface_physics(af3_cif, onto)
            self.assertEqual(phys_af3["pae_source"], "full_2d")
            # Exact ptm(1.0, 1.0) = 0.5
            self.assertAlmostEqual(phys_af3["ipsae"], 0.5, places=5)
            self.assertGreater(phys_af3["pdockq2"], 0.5)

            # Direct compute_pdockq_from_atoms without PAE
            pdq_direct = compute_pdockq_from_atoms(
                parse_structure_atoms_any(boltz_cif), ["B"], ["A"], cutoff=8.0
            )
            self.assertGreater(pdq_direct["n_iface_pairs"], 0)
            self.assertAlmostEqual(pdq_direct["pdockq"], phys_npz["pdockq"], places=5)

            # Case 2: Summary-only fallback (`*_summary_confidences.json`)
            sum_cif = write_cif(tmp / "sum_m0.cif", {"A": ("A" * 12, ca_a, pld_a), "B": ("A" * 10, ca_b, pld_b)})
            (tmp / "sum_m0_summary_confidences.json").write_text(
                json.dumps(
                    {
                        "chain_ids": ["A", "B"],
                        "ptm": 0.88,
                        "iptm": 0.82,
                        "ranking_score": 0.83,
                        "has_clash": 0.0,
                        "mean_plddt": 90.0,
                        "chain_pair_iptm": [[0.90, 0.82], [0.82, 0.86]],
                        "chain_pair_pae_min": [[0.5, 1.8], [1.9, 0.5]],
                    }
                )
            )
            loaded_sum = load_pae_for_structure(sum_cif)
            self.assertEqual(loaded_sum["pae_source"], "summary_proxy")

            phys_sum = score_interface_physics(sum_cif, onto)
            self.assertEqual(phys_sum["pae_source"], "summary_proxy")
            self.assertIn("ipsae_proxy", phys_sum)
            self.assertIn("lis_proxy", phys_sum)
            self.assertGreater(phys_sum["ipsae"], 0.70)
            self.assertGreater(phys_sum["lis"], 0.50)
            self.assertGreater(phys_sum["pdockq"], 0.0)


# ---------------------------------------------------------------------------
# 3. Cross-Model Probing, External Import (.cif + .pdb) & Consensus Tests
# ---------------------------------------------------------------------------
class TestCrossModel(unittest.TestCase):
    def test_registry_and_probe_models(self) -> None:
        for expected in (
            "openbind0", "openfold3", "boltz2", "protenix2",
            "esmfold2", "rosettafold3", "chai1", "intellifold2",
        ):
            self.assertIn(expected, MODEL_REGISTRY)
            self.assertIn("family", MODEL_REGISTRY[expected])
            self.assertIn("confidence_format", MODEL_REGISTRY[expected])

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_bundle = tmp / "af3am-test-bundle"
            fake_bundle.mkdir()
            res = probe_models(bundle_root=str(tmp))
            self.assertIn(str(fake_bundle), res["detected_bundles"])
            self.assertIn("openbind0", res["available_models"])

    def test_import_cif_and_pdb_and_ranker_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            onto = make_dimer_onto(14, 10)
            ca_a = _make_chain_coords(14, (0.0, 0.0, 0.0))
            ca_b = _make_chain_coords(10, (4.0, 5.4, 0.0))
            pld_a = np.full(14, 89.0)
            pld_b = np.full(10, 87.0)

            cif_p = write_cif(tmp / "boltz" / "pred_0.cif", {"A": ("A" * 14, ca_a, pld_a), "B": ("A" * 10, ca_b, pld_b)})
            (tmp / "boltz" / "confidence_pred_0.json").write_text(
                json.dumps({"confidence_score": 0.84, "ptm": 0.86, "iptm": 0.81, "complex_plddt": 0.88})
            )
            pdb_p = write_pdb(tmp / "esm" / "pred_0.pdb", {"A": ("A" * 14, ca_a, pld_a / 100.0), "B": ("A" * 10, ca_b, pld_b / 100.0)})

            atoms_cif = parse_structure_atoms_any(cif_p)
            atoms_pdb = parse_structure_atoms_any(pdb_p)
            self.assertEqual(len(atoms_cif), len(atoms_pdb))

            recs_boltz = import_external_predictions(tmp / "boltz", onto, model_name="boltz2")
            recs_esm = import_external_predictions(tmp / "esm", onto, model_name="esmfold2")
            self.assertEqual(len(recs_boltz), 1)
            self.assertEqual(len(recs_esm), 1)
            self.assertEqual(recs_boltz[0]["model_source"], "boltz2")
            self.assertEqual(recs_boltz[0]["arm_tag"], "xmodel_boltz2")
            self.assertTrue(recs_boltz[0]["is_conv"])
            self.assertEqual(recs_esm[0]["model_source"], "esmfold2")
            self.assertGreater(recs_esm[0]["mean_plddt"], 80.0)  # auto-scaled from [0, 1]

            # Must compute ~0.0 A RMSD between identical CIF and PDB structures
            d = focal_rmsd_between(recs_boltz[0], recs_esm[0], is_conf=False)
            self.assertLess(d, 0.05)

            # Must pass directly into UniversalRanker.rank cleanly
            ranked = UniversalRanker.rank(recs_boltz + recs_esm)
            self.assertIsNotNone(ranked["M1"])
            self.assertEqual(len(ranked["B5"]), 2)

    def test_cross_model_high_consensus_and_orthogonal_basins(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            onto = make_dimer_onto(16, 10)
            ca_a = _make_chain_coords(16, (0.0, 0.0, 0.0))
            pld_a = np.full(16, 90.0)
            pld_b = np.full(10, 88.0)

            # Basin 1 (3-model consensus): OpenBind-0, Boltz-2, ESMFold2 agree within <0.6 A
            b_pose1 = _make_chain_coords(10, (4.0, 5.5, 0.0))
            ob_cif = write_cif(tmp / "ob_t0.cif", {"A": ("A" * 16, ca_a, pld_a), "B": ("A" * 10, b_pose1, pld_b)})
            bz_cif = write_cif(tmp / "bz_b1.cif", {"A": ("A" * 16, ca_a, pld_a), "B": ("A" * 10, b_pose1 + np.array([0.2, 0.1, 0.0]), pld_b)})
            es_pdb = write_pdb(tmp / "es_b1.pdb", {"A": ("A" * 16, ca_a, pld_a), "B": ("A" * 10, b_pose1 + np.array([-0.2, 0.1, 0.1]), pld_b)})

            # Basin 2 (orthogonal alternate-model hypothesis): Protenix-2 places B on opposite face (+15 A away)
            b_pose_orth = _make_chain_coords(10, (20.0, -10.0, 12.0))
            px_cif = write_cif(tmp / "px_orth.cif", {"A": ("A" * 16, ca_a, pld_a), "B": ("A" * 10, b_pose_orth, pld_b)})

            recs_ob = import_external_predictions([ob_cif], onto, model_name="openbind0")
            recs_ob[0]["arm_tag"] = "arm0"
            recs_bz = import_external_predictions([bz_cif], onto, model_name="boltz2")
            recs_es = import_external_predictions([es_pdb], onto, model_name="esmfold2")
            recs_px = import_external_predictions([px_cif], onto, model_name="protenix2")

            # Scenario A: 3-model consensus -> HIGH_CONSENSUS + bonus = 0.025 * (3 - 1) = 0.05
            cons_high = cross_model_consensus(
                {"openbind0": recs_ob, "boltz2": recs_bz, "esmfold2": recs_es},
                onto,
            )
            self.assertEqual(cons_high["status"], "HIGH_CONSENSUS")
            self.assertIn("HIGH_CONSENSUS", cons_high["tags"])
            self.assertEqual(len(cons_high["consensus_basins"]), 1)
            b0 = cons_high["consensus_basins"][0]
            self.assertEqual(b0["n_models_agree"], 3)
            self.assertEqual(set(b0["models"]), {"openbind0", "boltz2", "esmfold2"})
            self.assertAlmostEqual(b0["cross_model_bonus"], 0.05, places=5)
            self.assertEqual(cons_high["cif_support_map"][str(ob_cif)]["n_models_agree"], 3)
            self.assertAlmostEqual(cons_high["cif_support_map"][str(ob_cif)]["cross_model_bonus"], 0.05, places=5)

            # Scenario B: Orthogonal alternate-model basin only (OpenBind-0 vs Protenix-2 on opposite face)
            cons_orth = cross_model_consensus(
                {"openbind0": recs_ob, "protenix2": recs_px},
                onto,
            )
            self.assertEqual(cons_orth["status"], "ORTHOGONAL_BASINS")
            self.assertIn("ORTHOGONAL_BASINS", cons_orth["tags"])
            self.assertEqual(len(cons_orth["orthogonal_hypotheses"]), 1)
            hyp = cons_orth["orthogonal_hypotheses"][0]
            self.assertEqual(hyp["id"], "xmod_protenix2_b1")
            self.assertEqual(hyp["seed_cif"], str(px_cif))
            self.assertEqual(hyp["peak"], 3.0)
            self.assertGreater(hyp["rmsd_to_primary"], 10.0)

            # Scenario C: Simultaneous 3-model consensus + orthogonal Protenix-2 hypothesis
            cons_both = cross_model_consensus(
                {"openbind0": recs_ob, "boltz2": recs_bz, "esmfold2": recs_es, "protenix2": recs_px},
                onto,
            )
            self.assertIn("HIGH_CONSENSUS", cons_both["tags"])
            self.assertIn("ORTHOGONAL_BASINS", cons_both["tags"])
            self.assertEqual(cons_both["consensus_basins"][0]["n_models_agree"], 3)
            self.assertEqual(cons_both["orthogonal_hypotheses"][0]["seed_cif"], str(px_cif))


if __name__ == "__main__":
    unittest.main()
