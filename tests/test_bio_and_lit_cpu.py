#!/usr/bin/env python3
"""Offline CPU-only unit tests for `autosteer.bio_tools` and `autosteer.lit_search`.

Run with:
    python3 -m unittest repo_release/tests/test_bio_and_lit_cpu.py -v
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from autosteer.bio_tools import (
    KD_HYDROPATHY,
    audit_t0_biophysics,
    classify_regime,
    compute_role_assembled_sasa,
    detect_concave_pockets,
    detect_ig_cdrs_and_framework,
    detect_pca_surface_patches,
    detect_propeptide,
    detect_signal_peptide_span,
    detect_tm_and_named_loops,
    probe_biology,
    scan_sequence_motifs,
    summarize_msa,
)
from autosteer.geometry import (
    build_chain_component_map,
    build_token_grid,
    compute_token_plddt,
    compute_token_rep_xyz,
    map_atoms_to_tokens,
    parse_cif_atoms,
    parse_job_ontology,
)
from autosteer.lit_search import (
    extract_literature_clues,
    map_uniprot_features_to_chains,
    search_literature,
)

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
    """Write a minimal heavy-atom mmCIF for deterministic CPU tests."""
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


def write_af3_job(path: Path, name: str, sequences: List[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "sequences": sequences}))
    return path


# Canonical synthetic VH sequence with Cys23, Trp41 (WVRQ), and YYC...WGQG
SYNTHETIC_VH_SEQ = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYY"
    "ADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARDRGGYFDYWGQGTLVTVSS"
)


class TestSequenceAndMSAExtractors(unittest.TestCase):
    def test_ig_cdr_and_framework_detection(self) -> None:
        res = detect_ig_cdrs_and_framework(SYNTHETIC_VH_SEQ)
        self.assertTrue(res["is_ig_v"])
        self.assertGreater(len(res["cdr1"]), 4)
        self.assertGreater(len(res["cdr2"]), 4)
        self.assertEqual(res["cdr3_seq"], "ARDRGGYFDY")
        self.assertEqual(
            set(res["cdrs"]) | set(res["framework"]),
            set(range(1, len(SYNTHETIC_VH_SEQ) + 1)),
        )
        self.assertEqual(set(res["cdrs"]) & set(res["framework"]), set())

        non_ig = detect_ig_cdrs_and_framework("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAA")
        self.assertFalse(non_ig["is_ig_v"])
        self.assertEqual(non_ig["cdrs"], [])
        self.assertEqual(non_ig["cdr3_seq"], "")

    def test_signal_peptide_and_tm_named_loops(self) -> None:
        # N-terminal signal peptide (1..22) + N_term polar + 3 TM helices + loops
        sig = "MKLLLLLLLLLLLLLLVLAASA"  # 22 aa: H-region + ASA cleavage
        n_term = "DEQKNRSGTEQKNRSGTEQK"  # 20 aa polar
        tm1 = "IVLFIVLFIVLFIVLFIVLFI"   # 21 aa hydrophobic
        icl1 = "RKDQNEKSRKDQNEKS"       # 16 aa polar
        tm2 = "LVIFLVIFLVIFLVIFLVIFL"   # 21 aa hydrophobic
        ecl1 = "EQDNKSTGEQDNKSTGEQDN"   # 20 aa polar
        tm3 = "FILVFILVFILVFILVFILVF"   # 21 aa hydrophobic
        c_term = "KQNDERSGKQNDERSG"     # 16 aa polar
        seq = sig + n_term + tm1 + icl1 + tm2 + ecl1 + tm3 + c_term

        sp = detect_signal_peptide_span(seq)
        self.assertTrue(16 <= len(sp) <= 26, f"Unexpected signal peptide span: {sp}")
        self.assertEqual(sp[0], 1)

        tm = detect_tm_and_named_loops(seq, window=19, threshold=1.5, n_term_side="extra", trim_rim=3)
        self.assertTrue(tm["is_membrane"])
        self.assertEqual(tm["n_tm"], 3)
        self.assertTrue(len(tm["signal_peptide"]) >= 16)
        # Verify tm_core is strictly narrower than tm_full by trim_rim=3 on each end
        for lo, hi in tm["tm_helices"]:
            self.assertNotIn(lo, tm["tm_core"])
            self.assertNotIn(lo + 1, tm["tm_core"])
            self.assertNotIn(hi, tm["tm_core"])
            self.assertIn((lo + hi) // 2, tm["tm_core"])
        self.assertTrue(set(tm["tm_core"]).issubset(set(tm["tm_full"])))

        # Verify named loop decomposition
        loops = tm["named_loops"]
        self.assertIn("N_term", loops)
        self.assertIn("ICL1", loops)
        self.assertIn("ECL1", loops)
        self.assertIn("C_term", loops)
        self.assertTrue(set(loops["ECL1"]).issubset(set(tm["extra_all"])))
        self.assertTrue(set(loops["ICL1"]).issubset(set(tm["intra_all"])))
        self.assertEqual(set(tm["extra_all"]) & set(tm["intra_all"]), set())

        # Flip topology: n_term_side="intra" swaps ECL1 / ICL1
        tm_in = detect_tm_and_named_loops(seq, window=19, threshold=1.5, n_term_side="intra", trim_rim=3)
        self.assertIn("ECL1", tm_in["named_loops"])
        self.assertIn("ICL1", tm_in["named_loops"])
        self.assertTrue(set(tm_in["named_loops"]["N_term"]).issubset(set(tm_in["intra_all"])))

    def test_propeptide_detection(self) -> None:
        # Zymogen with 20 aa signal + 45 aa propeptide ending in KR + mature DTG aspartic protease
        sig = "MLLLLLLLLLLLLLLLAASA"               # 20 aa
        pro = "AEQDNSTAEQDNSTAEQDNSTAEQDNSTAEQDNSTAEQDNSTKRR"  # 45 aa ending in KRR (pos 63-65)
        mature = "IVGGYTAEQDNSTVVVDTGSSNLWVPSVYCSSLACKNHN" + "AEQDNSTVLA" * 8
        zymogen_seq = sig + pro + mature

        pro_res = detect_propeptide(zymogen_seq, signal_end=20)
        self.assertTrue(len(pro_res) >= 30 and len(pro_res) <= 100)
        self.assertEqual(pro_res[0], 21)
        self.assertIn(65, pro_res)

        # Low-pLDDT boundary before H.H.D catalytic motif (no dibasic site)
        pro2 = "AEQDNSTAEQDNSTAEQDNSTAEQDNSTAEQDNSTAEQDN"  # 40 aa
        mat2 = "TVLAAEQDNSTVLAAHSHADTVLAAEQDNSTVLA" + "AEQDNSTVLA" * 8
        seq2 = pro2 + mat2
        plddt2 = np.full(len(seq2), 85.0, dtype=np.float32)
        plddt2[34:40] = 48.0  # low-pLDDT activation linker
        pro_res2 = detect_propeptide(seq2, t0_plddt=plddt2, signal_end=0)
        self.assertEqual(pro_res2[0], 1)
        self.assertTrue(35 <= pro_res2[-1] <= 42)

        # Non-enzyme (no catalytic motif) -> empty
        self.assertEqual(detect_propeptide("AEQDNSTVLA" * 15), [])

    def test_scan_sequence_motifs(self) -> None:
        # Pack multiple general biochemical motifs into one test sequence
        seq = (
            "AAAA"
            + "HSHAD"             # 5..9: metallo_beta_lactamase_HxHxD
            + "AAA"
            + "DTG"               # 13..15: aspartic_protease_DTG
            + "AAA"
            + "KFRDI"             # 19..23: picornavirus_rna_KFRDI
            + "AAA"
            + "GAAAAGKT"          # 27..34: walker_A_p_loop
            + "AAA"
            + "HEAAH"             # 38..42: zinc_metalloprotease_HEXXH
            + "AAA"
            + "GAGAAG"            # 46..51: rossmann_GxGxxG
            + "AAA"
            + "DEAD"              # 55..58: dead_box_helicase
            + "AAA"
            + "NGS"               # 62..64: n_glycosylation
            + "AAA"
            + "CAACAAAFAAAAAAAAHAAAH"  # 68..88: c2h2_zinc_finger
            + "AAA"
            + "RGFGFVAF"          # 92..99: rrm_rnp1
        )
        hits = scan_sequence_motifs(seq)
        by_name = {h["name"]: h for h in hits}
        for expected in (
            "metallo_beta_lactamase_HxHxD",
            "aspartic_protease_DTG",
            "picornavirus_rna_KFRDI",
            "walker_A_p_loop",
            "zinc_metalloprotease_HEXXH",
            "rossmann_GxGxxG",
            "dead_box_helicase",
            "n_glycosylation",
            "c2h2_zinc_finger",
            "rrm_rnp1",
        ):
            self.assertIn(expected, by_name, f"Missing motif {expected}")
        self.assertEqual(by_name["metallo_beta_lactamase_HxHxD"]["start"], 5)
        self.assertEqual(by_name["metallo_beta_lactamase_HxHxD"]["end"], 9)
        self.assertEqual(by_name["aspartic_protease_DTG"]["residues"], [13, 14, 15])
        self.assertEqual(by_name["picornavirus_rna_KFRDI"]["match"], "KFRDI")
        self.assertEqual(by_name["walker_A_p_loop"]["match"], "GAAAAGKT")
        self.assertEqual(KD_HYDROPATHY["I"], 4.5)

    def test_summarize_msa_deep_and_orphan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            seq_a = "ACDEFGHIKLMNPQRSTVWY" * 2
            seq_b = "MNPQRSTVWYACDEFGHIKL"
            # Deep MSA for A (20 diverse seqs), orphan MSA for B (1 seq)
            msa_a_lines = [">q", seq_a]
            for k in range(19):
                mut = list(seq_a)
                for p in range(0, 10):
                    mut[(k + p) % 20] = "ACDEFGHIKLMNPQRSTVWY"[(k + p * 3) % 20]
                msa_a_lines.extend([f">h{k}", "".join(mut)])
            job_p = write_af3_job(
                Path(td) / "job.json",
                "msa_test",
                [
                    {"protein": {"id": "A", "sequence": seq_a, "unpairedMsa": "\n".join(msa_a_lines) + "\n"}},
                    {"protein": {"id": "B", "sequence": seq_b, "unpairedMsa": f">q\n{seq_b}\n"}},
                ],
            )
            onto = parse_job_ontology(job_p)
            ms = summarize_msa(job_p, onto)
            self.assertFalse(ms["chains"]["A"]["is_orphan_msa"])
            self.assertEqual(ms["chains"]["A"]["n_seqs"], 20)
            self.assertGreater(ms["chains"]["A"]["neff_approx"], 2.0)
            self.assertTrue(len(ms["chains"]["A"]["top_conserved_spans"]) >= 1)
            self.assertTrue(ms["chains"]["B"]["is_orphan_msa"])
            self.assertTrue(ms["any_orphan_msa"])


class TestStructuralAndRegimeTools(unittest.TestCase):
    def test_role_assembled_sasa_core_vs_seam_and_pocket(self) -> None:
        """Multi-subunit receptor A+B with ligand C: A+B interior buried (<0.15), seam & pocket exposed (>=0.20)."""
        with tempfile.TemporaryDirectory() as td:
            # Build a 3x3x3 lattice split between subunit A (x<=0) and subunit B (x>0).
            # Core residue (0,0,0) on A is tightly surrounded on all 6 faces by A and B (3.2 A spacing),
            # while the outer quaternary seam residue sits at the solvent-exposed A-B rim (0, 4.2, 4.2).
            pts_a = []
            pts_b = []
            for ix in (-1, 0):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        pts_a.append((ix * 3.2, iy * 3.2, iz * 3.2))
            # Core residue (0,0,0) at index 0; exposed quaternary seam at index 1
            pts_a.remove((0.0, 0.0, 0.0))
            pts_a = [(0.0, 0.0, 0.0), (0.0, 4.5, 4.5)] + pts_a
            # Add a ligand-facing pocket residue on A at (-7.5, 0.0, 0.0)
            pts_a.append((-7.5, 0.0, 0.0))

            for ix in (1, 2):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        pts_b.append((ix * 3.2, iy * 3.2, iz * 3.2))

            seq_a = "A" * len(pts_a)
            seq_b = "A" * len(pts_b)
            # Ligand C sits right next to pocket residue (-7.5, 0.0, 0.0)
            lig_xyz = np.array([[-9.5, 0.0, 0.0], [-10.3, 0.8, 0.0], [-9.5, -0.8, 0.0]])

            cif_p = write_synthetic_cif(
                Path(td) / "t0.cif",
                {
                    "A": (seq_a, np.array(pts_a, dtype=np.float64), np.full(len(seq_a), 90.0)),
                    "B": (seq_b, np.array(pts_b, dtype=np.float64), np.full(len(seq_b), 90.0)),
                },
                ligands={"C": ("LIG", lig_xyz, 85.0)},
            )
            job_p = write_af3_job(
                Path(td) / "job.json",
                "dimer_lig",
                [
                    {"protein": {"id": "A", "sequence": seq_a}},
                    {"protein": {"id": "B", "sequence": seq_b}},
                    {"ligand": {"id": "C", "smiles": "CCC"}},
                ],
            )
            onto = parse_job_ontology(job_p)
            atoms = parse_cif_atoms(cif_p)
            tok_chains, tok_res, tok_comps = build_token_grid(cif_p, onto)
            sasa = compute_role_assembled_sasa(atoms, tok_chains, tok_res, tok_comps, onto)

            # Token 0 = A:1 (buried inside A+B heterodimer core)
            # Token 1 = A:2 (exposed quaternary seam at corner of A-B junction)
            # Token len(pts_a)-1 = A:last (ligand-contacting pocket residue)
            self.assertLess(float(sasa[0]), 0.15, f"Subunit core should be buried (<0.15), got {sasa[0]}")
            self.assertGreaterEqual(float(sasa[1]), 0.20, f"Quaternary seam should be exposed (>=0.20), got {sasa[1]}")
            self.assertGreaterEqual(
                float(sasa[len(pts_a) - 1]),
                0.20,
                f"Ligand pocket residue must stay exposed when ligand isolated, got {sasa[len(pts_a) - 1]}",
            )

    def test_concave_pockets_and_pca_patches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Build a dense cleft cluster around (0, 0, 0) + protruding tail out to (40, 0, 0)
            pts = []
            # 18 residues forming a semi-open pocket bowl around (0, 0, 0)
            for k in range(18):
                ang = 2.0 * math.pi * k / 18.0
                r = 4.5 + (k % 3) * 1.5
                z = -3.0 + (k // 6) * 3.0
                pts.append((r * math.cos(ang), r * math.sin(ang), z))
            # 10 residues extending out in a linear convex tail
            for k in range(10):
                pts.append((18.0 + k * 3.8, 0.0, 0.0))
            pts_arr = np.array(pts, dtype=np.float64)
            seq = "A" * len(pts)
            plddt = np.full(len(pts), 88.0)
            plddt[-4:] = 42.0  # low-pLDDT disordered tail

            cif_p = write_synthetic_cif(
                Path(td) / "prot.cif",
                {"A": (seq, pts_arr, plddt)},
                ligands={"B": ("ZN", np.array([[0.0, 0.0, 0.0]]), 92.0)},
            )
            job_p = write_af3_job(
                Path(td) / "job.json",
                "pocket_test",
                [
                    {"protein": {"id": "A", "sequence": seq}},
                    {"ligand": {"id": "B", "ccdCodes": ["ZN"]}},
                ],
            )
            onto = parse_job_ontology(job_p)
            atoms = parse_cif_atoms(cif_p)
            tok_chains, tok_res, tok_comps = build_token_grid(cif_p, onto)
            _, _, atom_tok = map_atoms_to_tokens(atoms, tok_chains, tok_res)
            rep_xyz = compute_token_rep_xyz(atoms, atom_tok, len(tok_chains))
            tok_plddt = compute_token_plddt(atoms, atom_tok, len(tok_chains))
            sasa = np.full(len(tok_chains), 0.45, dtype=np.float32)
            cons = {"A": np.array([0.92] * 18 + [0.25] * 10, dtype=np.float32)}

            pockets = detect_concave_pockets(
                t0_rep_xyz=rep_xyz,
                rel_sasa=sasa,
                tok_plddt=tok_plddt,
                tok_chains=tok_chains,
                tok_res=tok_res,
                partner_tokens=list(range(len(pts))),
                msa_cons=cons,
                cofactor_xyz=np.array([[0.0, 0.0, 0.0]]),
                top_k=3,
            )
            self.assertGreaterEqual(len(pockets), 1)
            self.assertEqual(pockets[0]["id"], "pocket_1")
            self.assertTrue(pockets[0]["near_cofactor"])
            # Top pocket must come from the conserved concave bowl (res 1..18), not tail (19..28)
            self.assertTrue(all(tok_res[t] <= 18 for t in pockets[0]["tokens"]))

            # PCA surface patches: 6 cardinal hemispheres + 8 octants over folded residues (pLDDT >= 55)
            patches = detect_pca_surface_patches(atoms, "A", rel_sasa=sasa, tok_chains=tok_chains, tok_res=tok_res)
            self.assertEqual(len(patches), 14)
            folded_expected = set(range(1, 25))  # last 4 residues have pLDDT=42 < 55
            self.assertEqual(set(patches["pc0_pos"]) | set(patches["pc0_neg"]), folded_expected)
            self.assertEqual(set(patches["pc0_pos"]) & set(patches["pc0_neg"]), set())
            oct_union = set()
            for k, v in patches.items():
                if k.startswith("oct_"):
                    oct_union.update(v)
            self.assertEqual(oct_union, folded_expected)

    def test_audit_t0_biophysics_conflicts_and_clean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Chain A (antigen, 20 aa), Chain B (VH antibody, len=117)
            seq_ag = "A" * 20
            ag_xyz = np.array([[i * 3.8, 0.0, 0.0] for i in range(20)], dtype=np.float64)
            vh_xyz = np.array([[i * 3.8, 25.0, 0.0] for i in range(len(SYNTHETIC_VH_SEQ))], dtype=np.float64)
            # Place VH framework residues 1..10 right against antigen (within 3.5 A) -> FRAMEWORK_CONTACT!
            for k in range(10):
                vh_xyz[k] = [k * 3.8, 3.2, 0.0]

            cif_bad = write_synthetic_cif(
                Path(td) / "bad_fw.cif",
                {
                    "A": (seq_ag, ag_xyz, np.full(20, 88.0)),
                    "B": (SYNTHETIC_VH_SEQ, vh_xyz, np.full(len(SYNTHETIC_VH_SEQ), 88.0)),
                },
            )
            job_p = write_af3_job(
                Path(td) / "ab_job.json",
                "ab_ag",
                [
                    {"protein": {"id": "A", "sequence": seq_ag}},
                    {"protein": {"id": "B", "sequence": SYNTHETIC_VH_SEQ}},
                ],
            )
            onto = parse_job_ontology(job_p)
            tok_chains, tok_res, _ = build_token_grid(cif_bad, onto)
            chain_comp = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])
            ig_feat = detect_ig_cdrs_and_framework(SYNTHETIC_VH_SEQ)
            chain_feats = {"A": {}, "B": {"ig": ig_feat}}

            audit = audit_t0_biophysics(cif_bad, onto, tok_chains, tok_res, chain_comp, chain_feats)
            self.assertTrue(audit["has_conflict"])
            self.assertGreater(audit["framework_contact_frac"], 0.25)
            self.assertTrue(any("FRAMEWORK_CONTACT" in c for c in audit["conflicts"]))

            # Now place ONLY CDR3 residues near antigen -> clean!
            vh_clean_xyz = np.array([[i * 3.8, 25.0, 0.0] for i in range(len(SYNTHETIC_VH_SEQ))], dtype=np.float64)
            for idx_c, r in enumerate(ig_feat["cdr3"]):
                vh_clean_xyz[r - 1] = [idx_c * 3.8, 3.2, 0.0]
            cif_ok = write_synthetic_cif(
                Path(td) / "ok_cdr.cif",
                {
                    "A": (seq_ag, ag_xyz, np.full(20, 88.0)),
                    "B": (SYNTHETIC_VH_SEQ, vh_clean_xyz, np.full(len(SYNTHETIC_VH_SEQ), 88.0)),
                },
            )
            audit_ok = audit_t0_biophysics(cif_ok, onto, tok_chains, tok_res, chain_comp, chain_feats)
            self.assertFalse(audit_ok["has_conflict"])
            self.assertEqual(audit_ok["framework_contact_frac"], 0.0)

            # Also verify TM_CORE_CONTACT and PRECURSOR_CONTACT
            chain_feats_tm = {"A": {"tm": {"tm_core": list(range(1, 11))}, "propeptide": list(range(1, 8))}, "B": {}}
            audit_tm = audit_t0_biophysics(cif_bad, onto, tok_chains, tok_res, chain_comp, chain_feats_tm)
            self.assertTrue(audit_tm["has_conflict"])
            self.assertGreater(audit_tm["tm_contact_frac"], 0.15)
            self.assertGreater(audit_tm["precursor_contact_frac"], 0.10)

    def test_classify_regime_all_four_regimes(self) -> None:
        anchor = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])

        def make_rec(shift: Tuple[float, float, float], iptm: float, pae: float, clash: float = 0.0) -> Dict[str, Any]:
            sx, sy, sz = shift
            f_pts = np.array([[sx + 10.0, sy, sz], [sx + 13.0, sy + 2.0, sz], [sx + 10.0, sy + 3.0, sz + 1.0]])
            return {
                "iptm_focal": iptm,
                "pae_min_focal": pae,
                "has_clash": clash,
                "n_clash_eff": 0,
                "poly_clash": False,
                "focal_rg": 10.0,
                "_anchor_ca": anchor,
                "_focal_xyz": f_pts,
            }

        onto: Dict[str, Any] = {"focal_chains": ["B"], "partner_chains": ["A"]}
        msa_ok = {"any_orphan_msa": False}
        msa_orphan = {"any_orphan_msa": True}

        # 1. SOLVED
        solved_recs = [make_rec((0.0, 0.0, 0.0), 0.88, 2.1), make_rec((0.3, 0.0, 0.0), 0.86, 2.4), make_rec((0.2, 0.1, 0.0), 0.85, 2.5)]
        r_solved = classify_regime(onto, solved_recs, msa_ok)
        self.assertEqual(r_solved["regime"], "SOLVED")
        self.assertEqual(r_solved["recommended_tool"], "adjudicate")

        # 2. REGIME_I_STOCHASTIC (3 macro-distinct basins, dispersion >= r_macro, no conflicts)
        stoch_recs = [
            make_rec((0.0, 0.0, 0.0), 0.62, 5.0),
            make_rec((15.0, 0.0, 0.0), 0.68, 4.2),
            make_rec((0.0, 15.0, 0.0), 0.58, 6.1),
            make_rec((0.0, 0.0, 15.0), 0.60, 5.8),
        ]
        r_stoch = classify_regime(onto, stoch_recs, msa_ok)
        self.assertEqual(r_stoch["regime"], "REGIME_I_STOCHASTIC")
        self.assertEqual(r_stoch["recommended_tool"], "expand_t0")
        self.assertGreaterEqual(r_stoch["n_macro_basins"], 2)

        # 3. REGIME_II_ATTRACTION_TRAP (collapsed single basin with low ipTM)
        trap_recs = [make_rec((0.0, 0.0, 0.0), 0.55, 7.0), make_rec((0.2, 0.1, 0.0), 0.54, 7.2), make_rec((0.1, 0.2, 0.0), 0.53, 7.5)]
        r_trap = classify_regime(onto, trap_recs, msa_ok)
        self.assertEqual(r_trap["regime"], "REGIME_II_ATTRACTION_TRAP")
        self.assertEqual(r_trap["recommended_tool"], "scan_basins")

        # REGIME_II via biophysics conflict even if multi-basin
        r_conf_trap = classify_regime(onto, stoch_recs, msa_ok, bio_violations={"has_conflict": True})
        self.assertEqual(r_conf_trap["regime"], "REGIME_II_ATTRACTION_TRAP")
        self.assertEqual(r_conf_trap["recommended_tool"], "steer_hypotheses")

        # 4. LOW_MSA_ORPHAN
        orphan_recs = [make_rec((0.0, 0.0, 0.0), 0.32, 14.0), make_rec((12.0, 0.0, 0.0), 0.29, 16.0)]
        r_orphan = classify_regime(onto, orphan_recs, msa_orphan)
        self.assertEqual(r_orphan["regime"], "LOW_MSA_ORPHAN")
        self.assertEqual(r_orphan["recommended_tool"], "scan_basins")
        self.assertEqual(r_orphan["recommended_params"].get("surface_scan"), "pca_octants")
        self.assertTrue(r_orphan["recommended_params"].get("cross_model"))

    def test_probe_biology_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            seq_ag = "AEQDNSTVLAKFRDI" + "AEQDNSTVLA" * 3
            ag_xyz = np.array([[i * 3.8, 0.0, 0.0] for i in range(len(seq_ag))], dtype=np.float64)
            vh_xyz = np.array([[i * 3.8, 20.0, 0.0] for i in range(len(SYNTHETIC_VH_SEQ))], dtype=np.float64)
            cif_p = write_synthetic_cif(
                Path(td) / "t0.cif",
                {
                    "A": (seq_ag, ag_xyz, np.full(len(seq_ag), 85.0)),
                    "B": (SYNTHETIC_VH_SEQ, vh_xyz, np.full(len(SYNTHETIC_VH_SEQ), 90.0)),
                },
            )
            job_p = write_af3_job(
                Path(td) / "job.json",
                "ab_dossier",
                [
                    {"protein": {"id": "A", "sequence": seq_ag, "unpairedMsa": f">q\n{seq_ag}\n"}},
                    {"protein": {"id": "B", "sequence": SYNTHETIC_VH_SEQ, "unpairedMsa": f">q\n{SYNTHETIC_VH_SEQ}\n"}},
                ],
            )

            # Test graceful offline fallback when online=True fails
            def fail_http(_url: str) -> str:
                raise urllib.error.URLError("offline test")

            dossier = probe_biology(job_p, t0_cif=cif_p, online=True, http_get=fail_http)
            self.assertEqual(dossier["category"], "antibody_antigen")
            self.assertTrue(dossier["chain_features"]["B"]["ig"]["is_ig_v"])
            self.assertTrue(len(dossier["suggested_permanent_exclusions"]) >= 1)
            self.assertTrue(any("framework" in e["select"] for e in dossier["suggested_permanent_exclusions"]))
            self.assertTrue(len(dossier["pockets"]) >= 1)
            self.assertIn("A", dossier["pca_patches"])
            self.assertIsNotNone(dossier["t0_contact_audit"])
            self.assertTrue(len(dossier["online_annotations"]["warnings"]) >= 1)


class TestLiteratureSearchAndBlindEval(unittest.TestCase):
    def _build_mock_http(self) -> Tuple[Any, List[str]]:
        """Return (mock_http_get, seen_urls) serving Europe PMC + UniProt JSON."""
        seen_urls: List[str] = []

        # Full UniProt sequence has a 20 aa N-terminal signal peptide prefix before target chain A!
        sig_prefix = "MLLLLLLLLLLLLLLLAASA"  # 20 aa
        mature_core = (
            "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"  # mature 1..50 (UniProt 21..70)
            "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"                      # mature 51..80 (UniProt 71..100)
            "HSHADTVLA"                                           # mature 81..89 (UniProt 101..109)
            "AEQDNSTVLAAEQDNSTVLA"                                # mature 90..109 (UniProt 110..129)
        )
        uniprot_seq = sig_prefix + mature_core

        epmc_payload = {
            "resultList": {
                "result": [
                    {
                        "source": "MED",
                        "pmid": "31000001",
                        "title": "Mutagenesis of H116A and Arg84 in ECL2 defines allosteric pocket",
                        "abstractText": "Alanine scanning mutagenesis and HDX-MS showed H116A abolishes binding near the HxHxD catalytic site.",
                        "journalTitle": "Nature Chemical Biology",
                        "pubYear": "2023",
                        "firstPublicationDate": "2023-06-15",
                        "authorString": "Smith J, Doe A.",
                    },
                    {
                        "source": "PPR",
                        "id": "PPR991122",
                        "doi": "10.1101/2024.02.10.579001",
                        "title": "Cryo-EM and XL-MS analysis of receptor activation",
                        "abstractText": "Cross-linking mass spectrometry (XL-MS) and cryo-EM mapped contacts on ECL1.",
                        "bookOrReportDetails": {"publisher": "bioRxiv"},
                        "pubYear": "2024",
                        "firstPublicationDate": "2024-02-12",
                        "authorString": "Lee K.",
                    },
                    {
                        "source": "MED",
                        "pmid": "39000099",
                        "title": "Crystal structure of target complex (PDB 9XYZ) reveals binding mode",
                        "abstractText": "Structure 9XYZ solved by X-ray crystallography for benchmark target T9999.",
                        "journalTitle": "Science",
                        "pubYear": "2024",
                        "firstPublicationDate": "2024-03-01",
                        "authorString": "Leak X.",
                    },
                    {
                        "source": "MED",
                        "pmid": "39999999",
                        "title": "Post-cutoff 2025 structure paper",
                        "abstractText": "Published strictly after benchmark cutoff.",
                        "journalTitle": "Cell",
                        "pubYear": "2025",
                        "firstPublicationDate": "2025-01-20",
                        "authorString": "Future Y.",
                    },
                ]
            }
        }

        uniprot_payload = {
            "primaryAccession": "P12345",
            "proteinDescription": {
                "recommendedName": {"fullName": {"value": "Example Metallo-Hydrolase"}}
            },
            "genes": [{"geneName": {"value": "EXMH1"}}],
            "organism": {"scientificName": "Homo sapiens"},
            "sequence": {"value": uniprot_seq},
            "features": [
                {
                    "type": "Active site",
                    "location": {"start": {"value": 101}, "end": {"value": 109}},
                    "description": "Catalytic zinc-binding loop HxHxD",
                    "evidences": [{"source": "PubMed", "id": "31000001"}],
                },
                {
                    "type": "Mutagenesis",
                    "location": {"start": {"value": 103}, "end": {"value": 103}},
                    "description": "H->A: abolishes activity",
                    "evidences": [{"source": "PubMed", "id": "31000001"}],
                },
                {
                    "type": "Binding site",
                    "location": {"start": {"value": 50}, "end": {"value": 55}},
                    "description": "Contact observed in PDB 9XYZ",
                    "evidences": [{"source": "PDB", "id": "9XYZ"}],
                },
            ],
            "uniProtKBCrossReferences": [
                {"database": "PDB", "id": "9XYZ"},
                {"database": "PDB", "id": "7ABC"},
            ],
        }

        def mock_http_get(url: str) -> str:
            seen_urls.append(url)
            if "europepmc" in url:
                return json.dumps(epmc_payload)
            if "rest.uniprot.org/uniprotkb/P12345.json" in url:
                return json.dumps(uniprot_payload)
            if "rest.uniprot.org/uniprotkb/search" in url:
                return json.dumps({"results": [uniprot_payload]})
            raise urllib.error.URLError(f"Unhandled mock URL: {url}")

        return mock_http_get, seen_urls

    def test_production_unrestricted_and_offset_alignment(self) -> None:
        mock_http, _ = self._build_mock_http()
        mature_target = (
            "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"
            "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"
            "HSHADTVLA"
            "AEQDNSTVLAAEQDNSTVLA"
        )
        with tempfile.TemporaryDirectory() as td:
            job_p = write_af3_job(
                Path(td) / "target.json",
                "hydrolase_target",
                [{"protein": {"id": "A", "sequence": mature_target}}],
            )
            res = search_literature(
                query="metallo-hydrolase HxHxD mutagenesis",
                uniprot_ids=["P12345"],
                job_path=job_p,
                http_get=mock_http,
            )

        self.assertEqual(res["mode"], "PRODUCTION_UNRESTRICTED")
        self.assertFalse(res["blind_eval_receipt"]["enabled"])
        self.assertEqual(len(res["articles"]), 4)
        # Verify bioRxiv preprint was parsed alongside PubMed journal hits
        self.assertTrue(any(a["source_type"] == "preprint" for a in res["articles"]))
        # Verify PDB xrefs retained in production mode
        self.assertEqual(res["uniprot_entries"][0]["pdb_xrefs"], ["9XYZ", "7ABC"])

        # Verify extracted biochemical clues
        clues = res["extracted_clues"]
        self.assertIn("H116A", clues["mutations"])
        self.assertIn("Arg84", clues["mutations"])
        self.assertTrue(any(t.upper() == "ECL2" for t in clues["loop_motif_tokens"]))
        self.assertIn("mutagenesis", clues["assay_tags"])
        self.assertIn("HDX-MS", clues["assay_tags"])
        self.assertIn("cryo-EM", clues["assay_tags"])
        self.assertIn("XL-MS", clues["assay_tags"])

        # Verify +20 aa N-terminal offset alignment: UniProt 101-109 -> target A:81-89!
        active_maps = [m for m in res["mapped_job_selectors"] if m["feature_type"] == "Active site"]
        self.assertEqual(len(active_maps), 1)
        self.assertEqual(active_maps[0]["chain"], "A")
        self.assertEqual(active_maps[0]["select"], "A:81-89")
        self.assertEqual(active_maps[0]["offset"], -20)
        mut_maps = [m for m in res["mapped_job_selectors"] if m["feature_type"] == "Mutagenesis"]
        self.assertEqual(mut_maps[0]["select"], "A:83")

    def test_blind_benchmark_scrubbing_and_receipt(self) -> None:
        mock_http, seen_urls = self._build_mock_http()
        mature_target = (
            "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"
            "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"
            "HSHADTVLA"
            "AEQDNSTVLAAEQDNSTVLA"
        )
        res = search_literature(
            query="metallo-hydrolase 9XYZ T9999 mutagenesis",
            sequences={"A": mature_target},
            uniprot_ids=["P12345"],
            blind_eval=True,
            exclude_ids=("9xyz", "T9999"),
            cutoff_date="2024-05-01",
            http_get=mock_http,
        )

        self.assertEqual(res["mode"], "BLIND_BENCHMARK")
        # Excluded IDs must be scrubbed from outgoing query URLs
        self.assertNotIn("9XYZ", res["query"].upper())
        self.assertNotIn("T9999", res["query"].upper())
        for u in seen_urls:
            self.assertNotIn("9XYZ", u.upper())
            self.assertNotIn("T9999", u.upper())

        # Both the 9XYZ/T9999 article and the 2025 post-cutoff article must be dropped
        self.assertEqual(len(res["articles"]), 2)
        for art in res["articles"]:
            self.assertNotIn("9XYZ", (art["title"] + art["abstract"]).upper())
            self.assertLessEqual(art["pub_date"], "2024-05-01")

        # All PDB xrefs must be stripped from UniProt entries in blind_eval mode
        self.assertEqual(res["uniprot_entries"][0]["pdb_xrefs"], [])
        # Feature referencing 9XYZ must also be dropped
        self.assertFalse(
            any("9XYZ" in f["description"].upper() for f in res["uniprot_entries"][0]["features"])
        )

        receipt = res["blind_eval_receipt"]
        self.assertTrue(receipt["enabled"])
        self.assertEqual(receipt["raw_hits"], 4)
        self.assertEqual(receipt["excluded_hits_dropped"], 2)
        self.assertEqual(receipt["pdb_xrefs_stripped"], 2)
        self.assertTrue(receipt["leak_free_verified"])

    def test_pubmed_fallback_and_offline_resilience(self) -> None:
        # 1. Europe PMC fails -> NCBI PubMed fallback succeeds
        def fallback_http(url: str) -> str:
            if "europepmc" in url:
                raise urllib.error.URLError("epmc unavailable")
            if "esearch.fcgi" in url:
                return json.dumps({"esearchresult": {"idlist": ["12345678"]}})
            if "esummary.fcgi" in url:
                return json.dumps({
                    "result": {
                        "12345678": {
                            "title": "Mutation His-116 disrupts catalytic triad in NMR study",
                            "pubdate": "2022 Mar",
                            "fulljournalname": "J Mol Biol",
                            "authors": [{"name": "Patel R"}],
                        }
                    }
                })
            raise urllib.error.URLError("uniprot unavailable")

        res = search_literature(query="catalytic triad", http_get=fallback_http)
        self.assertEqual(len(res["articles"]), 1)
        self.assertEqual(res["articles"][0]["source"], "pubmed")
        self.assertIn("His-116", res["extracted_clues"]["mutations"])
        self.assertIn("NMR", res["extracted_clues"]["assay_tags"])

        # 2. Complete offline failure returns clean empty structure with warnings (no crash)
        def offline_http(_url: str) -> str:
            raise urllib.error.URLError("network down")

        res_off = search_literature(query="offline query", uniprot_ids=["P99999"], http_get=offline_http)
        self.assertEqual(res_off["articles"], [])
        self.assertEqual(res_off["uniprot_entries"], [])
        self.assertGreaterEqual(len(res_off["warnings"]), 2)

        # 3. Direct clue & alignment helper smoke test
        cl = extract_literature_clues("Point mutation D215A and His-116 in Walker A loop measured by SAR.")
        self.assertIn("D215A", cl["mutations"])
        self.assertIn("His-116", cl["mutations"])
        self.assertIn("SAR", cl["assay_tags"])
        self.assertEqual(map_uniprot_features_to_chains([], sequences={"A": "AAAA"}), [])


if __name__ == "__main__":
    unittest.main()
