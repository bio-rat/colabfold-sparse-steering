"""Dedicated CPU-only unit tests for all 12 general Toolbelt v2.1 fixes.

Covers:
  1. IG_V_DOMAIN_RE import + expanded conserved Trp regex (W[YFIHVLM][RQKL]) in priors & bio_tools.
  2. Low-pLDDT (<=30) focal unweighted fallback in ranker & cross_model (no homodimer ipTM leakage).
  3. Multi-range & semicolon chain carry-forward in BioPriorCompiler.resolve_selector.
  4. Focal-exclusion partner overmask guard (max over focal_idx, not min) in priors & diagnostics.
  5. probe-bio --online UniProt lookup via unpairedMsa headers (no HTTP 400 sequence: query).
  6. search-lit --blind-eval --cutoff-date Europe PMC FIRST_PDATE query pushdown + post-filter.
  7. diagnostics.py REGIME_II vs REGIME_I ordering bug.
  8. Snapback geometric retention guard (RECAPTURED_BY_T0 / DRIFTED_OFF_SEED vs VALIDATED).
  9. scan_knobs full-MSA winner registration, ligand dial env wiring, and shallow-MSA pTM guard.
 10. steer-hypotheses explicit seed_cif scout bypass, refine --release-mode/--hold-passes/--exclude,
     scout excl_violation > 0.50 skip, and antibody_antigen default scout_recycles >= 6.
 11. signal_peptide T0 pLDDT >= 70 suppression + symmetric homodimer REGIME_I fix.
 12. Tiered PB-lite clash severity (gross vs minor polar pinch) + persistent physics_cache.json.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from autosteer.bio_tools import (
    classify_regime,
    detect_ig_cdrs_and_framework,
    probe_biology,
)
from autosteer.cross_model import import_external_predictions
from autosteer.diagnostics import build_diagnostic_packet, diagnose_branch
from autosteer.geometry import (
    build_chain_component_map,
    build_token_grid,
    parse_job_ontology,
    read_fp16_matrix,
)
from autosteer.lit_search import search_literature
from autosteer.physics_metrics import check_pose_geometry, load_physics_cache
from autosteer.priors import BioPriorCompiler, detect_cdr_residues
from autosteer.ranker import UniversalRanker, score_model_record
from autosteer.session import SteerSession

AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

# Synthetic canonical kappa light chain with WYLQK Trp41 anchor & YFC...FGAG CDR3
SYNTHETIC_KAPPA_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLN"  # 1..34 (Cys23 at pos 23)
    "WYLQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFAT"  # 35..85 (WYLQK at 35..39)
    "YFCQQSYSTPLTFGAGTKVEIK"  # 86..107 (YFC + CDR3 + FGAG)
)


def _write_cif(
    path: Path,
    chains: Dict[str, Tuple[str, np.ndarray, np.ndarray]],
    ligands: Optional[Dict[str, Tuple[str, np.ndarray, float]]] = None,
    extra_atoms: Optional[List[Tuple[str, str, int, str, str, str, Tuple[float, float, float], float]]] = None,
) -> Path:
    lines = [
        "data_syn",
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
    ptm: float = 0.85,
    iptm: float = 0.75,
    ranking_score: float = 0.80,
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
                "mean_plddt": 85.0,
            }
        )
    )
    return sp


def _helix_coords(n: int, offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    ox, oy, oz = offset
    pts = []
    for i in range(n):
        ang = i * 1.1
        pts.append([ox + 2.3 * math.cos(ang), oy + 2.3 * math.sin(ang), oz + 1.5 * i])
    return np.asarray(pts, dtype=np.float64)


class TestToolbeltV21Fixes(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    # ------------------------------------------------------------------
    # Fix 1: IG_V_DOMAIN_RE import + W[YFIHVLM][RQKL] kappa VL anchor
    # ------------------------------------------------------------------
    def test_fix1_ig_v_domain_import_and_kappa_vl_wylqk_regex(self) -> None:
        cdrs_p, fw_p = detect_cdr_residues(SYNTHETIC_KAPPA_VL)
        ig_b = detect_ig_cdrs_and_framework(SYNTHETIC_KAPPA_VL)
        self.assertTrue(ig_b["is_ig_v"])
        self.assertEqual(cdrs_p, ig_b["cdrs"])
        # Cys23 -> CDR1 starts at 27, ends at Trp35-2 = 33
        self.assertIn(28, ig_b["cdr1"])
        self.assertIn(33, ig_b["cdr1"])
        # CDR2 after WYLQK (pos 35): 49..58
        self.assertIn(50, ig_b["cdr2"])
        # CDR3 between YFC (88) and FGAG (98)
        self.assertIn(91, ig_b["cdr3"])
        self.assertTrue(len(fw_p) > len(cdrs_p))

        # Trigger IG_V_DOMAIN_RE fallback path in priors.detect_cdr_residues (no [YFH].?C before FG.G)
        fallback_vl = (
            "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLN"
            "WYLQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFAAA"
            "CQQSYSTPLTFGAGTKVEIK"
        )
        cdrs_fb, fw_fb = detect_cdr_residues(fallback_vl)
        self.assertGreater(len(cdrs_fb), 10)
        self.assertGreater(len(fw_fb), 50)

    # ------------------------------------------------------------------
    # Fix 2: Low-pLDDT focal unweighted fallback in ranker & cross_model
    # ------------------------------------------------------------------
    def test_fix2_low_plddt_focal_fallback_ranker_and_cross_model(self) -> None:
        seq_rec = "A" * 24
        job_p = self.tmp / "homodimer_lig.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "homodimer_lig",
                    "sequences": [
                        {"protein": {"id": ["A", "B"], "sequence": seq_rec}},
                        {"ligand": {"id": "C", "ccdCodes": ["DRG"]}},
                    ],
                }
            )
        )
        onto = parse_job_ontology(job_p)
        ca_a = _helix_coords(24, (0.0, 0.0, 0.0))
        ca_b = _helix_coords(24, (14.0, 0.0, 0.0))
        ang = np.linspace(0.0, 2 * math.pi, 6, endpoint=False)
        lig_ring = np.stack([1.4 * np.cos(ang) + 5.5, 1.4 * np.sin(ang), np.full(6, 12.0)], axis=-1)

        # Bad pose: low-pLDDT=24 ligand (w_sum==0.0), low C-A ipTM=0.35, high homodimer A-B ipTM=0.94
        bad_cif = _write_cif(
            self.tmp / "bad.cif",
            {"A": (seq_rec, ca_a, np.full(24, 92.0)), "B": (seq_rec, ca_b, np.full(24, 92.0))},
            {"C": ("DRG", lig_ring, 24.0)},
        )
        _write_summary(
            bad_cif,
            ["A", "B", "C"],
            [[0.92, 0.94, 0.35], [0.94, 0.92, 0.20], [0.35, 0.20, 0.25]],
            [[0.8, 1.2, 14.2], [1.2, 0.8, 18.0], [14.2, 18.0, 1.0]],
            ptm=0.91,
            iptm=0.94,
            ranking_score=0.93,
        )

        # Good pose: pLDDT=86 ligand, C-A ipTM=0.85, pAE=2.1
        good_cif = _write_cif(
            self.tmp / "good.cif",
            {"A": (seq_rec, ca_a, np.full(24, 92.0)), "B": (seq_rec, ca_b, np.full(24, 92.0))},
            {"C": ("DRG", lig_ring + np.array([0.0, 0.0, 4.0]), 86.0)},
        )
        _write_summary(
            good_cif,
            ["A", "B", "C"],
            [[0.92, 0.93, 0.85], [0.93, 0.92, 0.30], [0.85, 0.30, 0.88]],
            [[0.8, 1.2, 2.1], [1.2, 0.8, 12.0], [2.1, 12.0, 0.8]],
            ptm=0.90,
            iptm=0.91,
            ranking_score=0.91,
        )

        # 1. Ranker check
        r_bad = score_model_record(bad_cif, onto)
        r_good = score_model_record(good_cif, onto)
        self.assertAlmostEqual(r_bad["iptm_focal"], 0.35, places=3)
        self.assertAlmostEqual(r_bad["pae_min_focal"], 14.2, places=2)
        self.assertLess(r_bad["s_focal"], r_good["s_focal"])

        # 2. Cross-model importer check
        ext = import_external_predictions([bad_cif, good_cif], onto, model_name="boltz2")
        by_name = {Path(x["cif"]).name: x for x in ext}
        self.assertAlmostEqual(by_name["bad.cif"]["iptm_focal"], 0.35, places=3)
        self.assertAlmostEqual(by_name["bad.cif"]["pae_min_focal"], 14.2, places=2)
        self.assertLess(by_name["bad.cif"]["s_focal"], by_name["good.cif"]["s_focal"])

    # ------------------------------------------------------------------
    # Fix 3 & 4: resolve_selector multi-ranges & focal overmask guard
    # ------------------------------------------------------------------
    def test_fix3_and_fix4_multirange_selector_and_focal_overmask_guard(self) -> None:
        seq_ag = "AEQDNSTVLA" * 5  # 50 aa
        job_p = self.tmp / "ab_ag.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "ab_ag",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_ag}},
                        {"protein": {"id": "B", "sequence": SYNTHETIC_KAPPA_VL}},
                    ],
                }
            )
        )
        onto = parse_job_ontology(job_p)
        ca_a = _helix_coords(len(seq_ag), (0.0, 0.0, 0.0))
        ca_b = _helix_coords(len(SYNTHETIC_KAPPA_VL), (18.0, 0.0, 0.0))
        t0_cif = _write_cif(
            self.tmp / "t0.cif",
            {
                "A": (seq_ag, ca_a, np.full(len(seq_ag), 88.0)),
                "B": (SYNTHETIC_KAPPA_VL, ca_b, np.full(len(SYNTHETIC_KAPPA_VL), 90.0)),
            },
        )
        tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
        cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])
        comp = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, cmap, job_path=job_p)

        # Fix 3: comma & semicolon carry-forward
        toks1 = comp.resolve_selector("B:17-18,39-41,44-48")
        res1 = {(tok_c[t], tok_r[t]) for t in toks1}
        expected1 = {("B", r) for r in (17, 18, 39, 40, 41, 44, 45, 46, 47, 48)}
        self.assertEqual(res1, expected1)

        toks2 = comp.resolve_selector("A:11-15;B:11-12,20")
        res2 = {(tok_c[t], tok_r[t]) for t in toks2}
        expected2 = {("A", r) for r in range(11, 16)} | {("B", 11), ("B", 12), ("B", 20)}
        self.assertEqual(res2, expected2)

        # Fix 4: framework("B") exclusion on focal chain B must NOT trip partner A overmask guard!
        cspec = comp.compile(
            {
                "round_tag": "fw_pin",
                "exclude": [{"select": 'framework("B")', "weight": -10.0, "permanent": True}],
            },
            strict_overmask=True,
        )
        br = cspec.branches[0]
        self.assertFalse(br.overmask_tripped)
        self.assertEqual(br.masked_surf_frac, 0.0)
        self.assertGreater(br.n_neg, 1000)

        # Also verify build_diagnostic_packet uses the same focal-aware masked_surf_frac
        pkt = build_diagnostic_packet(
            target="ab_ag",
            round_idx=1,
            model="openbind0",
            mode="interface",
            onto=onto,
            ranked={"M1": None, "B5": []},
            t0_rec=None,
            branch_diags=[],
            compiler=comp,
            excl_mat=br.bias_matrix,
        )
        self.assertEqual(pkt["space"]["masked_surf_frac"], 0.0)

    # ------------------------------------------------------------------
    # Fix 5: probe-bio --online uses unpairedMsa UniProt accessions
    # ------------------------------------------------------------------
    def test_fix5_probe_bio_online_msa_uniprot_lookup(self) -> None:
        seq_a = "AEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLAAEQDNSTVLA"
        msa_a = (
            f">query\n{seq_a}\n"
            f">UniRef100_UPI0009999999/1-50\n{seq_a}\n"
            f">UniRef100_Q9TEST/1-50\n{'A' * 50}\n"
            f">UniRef100_P12345/1-50\n{seq_a}\n"
        )
        job_p = self.tmp / "msa_uniprot.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "msa_uniprot",
                    "sequences": [{"protein": {"id": "A", "sequence": seq_a, "unpairedMsa": msa_a}}],
                }
            )
        )
        seen_urls: List[str] = []

        def mock_http(url: str) -> str:
            seen_urls.append(url)
            self.assertNotIn("query=sequence:", url)
            if "P12345.json" in url:
                return json.dumps(
                    {
                        "primaryAccession": "P12345",
                        "proteinDescription": {"recommendedName": {"fullName": {"value": "Test Enzyme"}}},
                        "genes": [{"geneName": {"value": "TSTE1"}}],
                        "organism": {"scientificName": "Homo sapiens"},
                        "sequence": {"value": seq_a},
                        "features": [
                            {
                                "type": "Active site",
                                "location": {"start": {"value": 10}, "end": {"value": 15}},
                                "description": "Catalytic motif",
                                "evidences": [],
                            }
                        ],
                        "uniProtKBCrossReferences": [{"database": "PDB", "id": "9XYZ"}],
                    }
                )
            raise urllib.error.URLError("not found")

        dossier = probe_biology(
            job_p,
            online=True,
            blind_eval=True,
            exclude_ids=("9XYZ",),
            cutoff_date="2024-06-30",
            http_get=mock_http,
        )
        self.assertTrue(any("/uniprotkb/P12345.json" in u for u in seen_urls))
        self.assertFalse(any("UPI0009999999" in u for u in seen_urls))
        hits_a = dossier["online_annotations"]["chains"]["A"]
        self.assertEqual(len(hits_a), 1)
        self.assertEqual(hits_a[0]["accession"], "P12345")
        self.assertEqual(hits_a[0]["pdb_xrefs"], [])  # blind-scrubbed!
        self.assertTrue(any(m["select"] == "A:10-15" for m in dossier["online_annotations"]["mapped_features"]))

    # ------------------------------------------------------------------
    # Fix 6: search-lit --blind-eval --cutoff-date FIRST_PDATE pushdown
    # ------------------------------------------------------------------
    def test_fix6_lit_search_europe_pmc_first_pdate_pushdown(self) -> None:
        seen_urls: List[str] = []

        def mock_http(url: str) -> str:
            seen_urls.append(url)
            if "europepmc" in url:
                return json.dumps(
                    {
                        "resultList": {
                            "result": [
                                {
                                    "source": "MED",
                                    "pmid": "1001",
                                    "title": "Pre-cutoff allosteric binding pocket study",
                                    "abstractText": "Mutagenesis of D12A disrupted pocket.",
                                    "pubYear": "2023",
                                    "firstPublicationDate": "2023-04-10",
                                },
                                {
                                    "source": "MED",
                                    "pmid": "1002",
                                    "title": "Post-cutoff leaked article",
                                    "abstractText": "Published after cutoff.",
                                    "pubYear": "2025",
                                    "firstPublicationDate": "2025-02-01",
                                },
                            ]
                        }
                    }
                )
            return json.dumps({"results": []})

        res_blind = search_literature(
            query="allosteric pocket",
            blind_eval=True,
            cutoff_date="2024-06-30",
            http_get=mock_http,
        )
        epmc_urls = [urllib.parse.unquote(u) for u in seen_urls if "europepmc" in u]
        self.assertEqual(len(epmc_urls), 1)
        self.assertIn("FIRST_PDATE:[1900-01-01 TO 2024-06-30]", epmc_urls[0])
        self.assertEqual(len(res_blind["articles"]), 1)
        self.assertEqual(res_blind["articles"][0]["pmid"], "1001")

        # Production mode (blind_eval=False) does not inject FIRST_PDATE
        seen_urls.clear()
        search_literature(query="allosteric pocket", blind_eval=False, cutoff_date="2024-06-30", http_get=mock_http)
        epmc_prod = [urllib.parse.unquote(u) for u in seen_urls if "europepmc" in u]
        self.assertNotIn("FIRST_PDATE:", epmc_prod[0])

    # ------------------------------------------------------------------
    # Fix 7 & 8: REGIME_II routing & snapback attribution guard
    # ------------------------------------------------------------------
    def test_fix7_and_fix8_regime_ii_routing_and_snapback_guard(self) -> None:
        seq_a = "A" * 24
        seq_b = "A" * 16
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
        ca_a = _helix_coords(24, (0.0, 0.0, 0.0))
        t0_cif = _write_cif(
            self.tmp / "t0.cif",
            {"A": (seq_a, ca_a, np.full(24, 90.0)), "B": (seq_b, _helix_coords(16, (7.0, 0.0, 0.0)), np.full(16, 88.0))},
        )
        _write_summary(t0_cif, ["A", "B"], [[0.9, 0.72], [0.72, 0.9]], [[1.0, 2.5], [2.5, 1.0]], iptm=0.72)

        seed_cif = _write_cif(
            self.tmp / "seed.cif",
            {"A": (seq_a, ca_a, np.full(24, 90.0)), "B": (seq_b, _helix_coords(16, (-14.0, 0.0, 0.0)), np.full(16, 88.0))},
        )
        _write_summary(seed_cif, ["A", "B"], [[0.9, 0.78], [0.78, 0.9]], [[1.0, 2.0], [2.0, 1.0]], iptm=0.78)

        # Snapped back right onto T0!
        snap_cif = _write_cif(
            self.tmp / "snap.cif",
            {"A": (seq_a, ca_a, np.full(24, 90.0)), "B": (seq_b, _helix_coords(16, (7.4, 0.2, 0.0)), np.full(16, 88.0))},
        )
        _write_summary(snap_cif, ["A", "B"], [[0.9, 0.75], [0.75, 0.9]], [[1.0, 2.2], [2.2, 1.0]], iptm=0.75)

        # Drifted far from both T0 and Seed
        drift_cif = _write_cif(
            self.tmp / "drift.cif",
            {"A": (seq_a, ca_a, np.full(24, 90.0)), "B": (seq_b, _helix_coords(16, (0.0, 22.0, 0.0)), np.full(16, 88.0))},
        )
        _write_summary(drift_cif, ["A", "B"], [[0.9, 0.76], [0.76, 0.9]], [[1.0, 2.1], [2.1, 1.0]], iptm=0.76)

        # Retained Seed cleanly
        kept_cif = _write_cif(
            self.tmp / "kept.cif",
            {"A": (seq_a, ca_a, np.full(24, 90.0)), "B": (seq_b, _helix_coords(16, (-13.6, 0.2, 0.0)), np.full(16, 88.0))},
        )
        _write_summary(kept_cif, ["A", "B"], [[0.9, 0.82], [0.82, 0.9]], [[1.0, 1.6], [1.6, 1.0]], iptm=0.82)

        tok_c, tok_r, tok_comp = build_token_grid(t0_cif, onto)
        cmap = build_chain_component_map(onto["focal_chains"], onto["partner_chains"], [["A"], ["B"]])
        comp = BioPriorCompiler(onto, t0_cif, tok_c, tok_r, tok_comp, cmap, job_path=job_p)

        # Fix 7: REGIME_II_ATTRACTION_TRAP must never route to expand_t0!
        pkt_r2 = build_diagnostic_packet(
            "dimer", 0, "openbind0", "interface", onto, {"M1": None, "B5": []}, None, [], comp,
            regime="REGIME_II_ATTRACTION_TRAP",
        )
        self.assertTrue(any("Regime II" in a for a in pkt_r2["next_actions"]))
        self.assertFalse(any("expand_t0" in a for a in pkt_r2["next_actions"]))

        pkt_r1 = build_diagnostic_packet(
            "dimer", 0, "openbind0", "interface", onto, {"M1": None, "B5": []}, None, [], comp,
            regime="REGIME_I_STOCHASTIC",
        )
        self.assertTrue(any("expand_t0" in a for a in pkt_r1["next_actions"]))

        # Fix 8: Snapback attribution guard
        r_t0 = score_model_record(t0_cif, onto, chain_comp=cmap)
        r_seed = score_model_record(seed_cif, onto, chain_comp=cmap)
        r_snap = score_model_record(snap_cif, onto, chain_comp=cmap)
        r_drift = score_model_record(drift_cif, onto, chain_comp=cmap)
        r_kept = score_model_record(kept_cif, onto, chain_comp=cmap)
        conv_trace = {"stop_reason": "CONVERGED_PLATEAU", "p_star": 4, "r_stop": 24, "clean_passes": 20, "passes": [], "keyframes": {}}

        d_snap = diagnose_branch("b_snap", conv_trace, None, [r_snap], tok_c, tok_r, cmap, t0_rec=r_t0, seed_rec=r_seed)
        self.assertEqual(d_snap["why"]["code"], "RECAPTURED_BY_T0")
        self.assertGreater(d_snap["why"]["rmsd_vs_seed"], 10.0)

        d_drift = diagnose_branch("b_drift", conv_trace, None, [r_drift], tok_c, tok_r, cmap, t0_rec=r_t0, seed_rec=r_seed)
        self.assertEqual(d_drift["why"]["code"], "DRIFTED_OFF_SEED")

        d_kept = diagnose_branch("b_kept", conv_trace, None, [r_kept], tok_c, tok_r, cmap, t0_rec=r_t0, seed_rec=r_seed)
        self.assertEqual(d_kept["why"]["code"], "VALIDATED_BY_UNBIASED_TRUNK")

    # ------------------------------------------------------------------
    # Fix 9: scan_knobs full-MSA registration, ligand dials, shallow pTM guard
    # ------------------------------------------------------------------
    def test_fix9_scan_knobs_full_msa_ligand_dials_and_shallow_ptm_guard(self) -> None:
        seq_a = "AEQDNSTVLA" * 4
        ca_a = _helix_coords(40, (0.0, 0.0, 0.0))
        ang = np.linspace(0.0, 2 * math.pi, 6, endpoint=False)
        lig_base = np.stack([1.4 * np.cos(ang), 1.4 * np.sin(ang), np.zeros(6)], axis=-1)
        job_p = self.tmp / "lig_job.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "lig_job",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_a, "unpairedMsa": f">q\n{seq_a}\n" * 40}},
                        {"ligand": {"id": "B", "ccdCodes": ["DRG"]}},
                    ],
                }
            )
        )

        seen_envs: Dict[str, Dict[str, str]] = {}

        def mock_runner(arm_dir: Path, _jp: Path, seeds: List[int], samples: int, recycles: int, _steps: int, env_vars: Dict[str, str]):
            seen_envs[arm_dir.name] = dict(env_vars)
            cifs: List[Path] = []
            name = arm_dir.name
            for s in seeds:
                for k in range(samples):
                    p = arm_dir / f"lig_job_seed{s}_sample{k}.cif"
                    if "phase0_t0" in str(arm_dir):
                        pos = lig_base + np.array([5.5, 0.0, 6.0])
                        ptm_v, iptm_v, rank_v = 0.88, 0.72, 0.74
                    elif "_m32_" in name:
                        # Unfolded shallow-MSA receptor artifact with inflated ipTM
                        pos = lig_base + np.array([-5.5, 0.0, 30.0])
                        ptm_v, iptm_v, rank_v = 0.22, 0.91, 0.89
                    else:
                        # Genuine novel full-MSA breakthrough (especially dial=0.5!)
                        pos = lig_base + np.array([-5.5, 0.0, 42.0])
                        iptm_v = 0.86 if "_d0.5_" in name else 0.80
                        ptm_v, rank_v = 0.89, iptm_v + 0.02
                    _write_cif(p, {"A": (seq_a, ca_a, np.full(40, 90.0))}, {"B": ("DRG", pos, 88.0)})
                    _write_summary(
                        p, ["A", "B"], [[0.90, iptm_v], [iptm_v, 0.88]], [[1.0, 2.0], [2.0, 1.0]],
                        ptm=ptm_v, iptm=iptm_v, ranking_score=rank_v,
                    )
                    cifs.append(p)
            if "AF3_STEER_DIAG_JSON" in env_vars:
                Path(env_vars["AF3_STEER_DIAG_JSON"]).write_text(
                    json.dumps({"stop_reason": "CONVERGED_PLATEAU", "p_star": 4, "r_stop": recycles, "clean_passes": recycles - 4, "passes": [], "keyframes": {}})
                )
            return cifs, 0.01

        sess = SteerSession(job_p, self.tmp / "sess_knobs", model="openbind0", runner=mock_runner)
        sess.init_t0(seeds=[42], samples=1)
        sk = sess.scan_knobs(
            "t0_m1",
            msa_depths=(None, 32),
            release_modes=("warmup_hold:4",),
            dials=(0.0, 0.5),
            peaks=(3.0,),
            samples=1,
        )

        # 1. Ligand dial=0.5 must wire AF3_STEER_TRUNK_TEMP, AF3_STEER_PL_TOP_SUPPRESS, AF3_STEER_PL_DROP
        dial_envs = [ev for nm, ev in seen_envs.items() if "_d0.5_" in nm]
        self.assertEqual(len(dial_envs), 1)
        self.assertIn("AF3_STEER_TRUNK_TEMP", dial_envs[0])
        self.assertIn("AF3_STEER_PL_TOP_SUPPRESS", dial_envs[0])
        self.assertIn("AF3_STEER_PL_DROP", dial_envs[0])
        self.assertNotIn("AF3_STEER_PP_TEMP", dial_envs[0])

        # 2. Unfolded shallow-MSA (pTM=0.22) must be rejected by monomer integrity guard
        report = json.loads((self.tmp / "sess_knobs" / "knob_scan.json").read_text())
        m32_probes = [p for p in report["probes"] if p["msa_depth"] == 32]
        self.assertEqual(len(m32_probes), 1)
        self.assertFalse(m32_probes[0]["monomer_intact"])
        self.assertEqual(sk["best"]["msa"], "full")

        # 3. Full-MSA winner must be registered into BOTH basin_cifs AND records_meta / adjudicate!
        self.assertTrue(sk["full_msa_validated"])
        self.assertTrue(any(k.startswith("knob_full_") for k in sess.basin_cifs))
        adj = sess.adjudicate()
        self.assertIn("knob_full_", adj["M1"]["basin_id"])

    # ------------------------------------------------------------------
    # Fix 10: steer-hypotheses seed_cif bypass, refine flags, scout guard & Ab scout_recycles
    # ------------------------------------------------------------------
    def test_fix10_refine_and_steer_hypotheses_three_upgrades(self) -> None:
        seq_ag = "AEQDNSTVLA" * 4
        ca_ag = _helix_coords(len(seq_ag), (0.0, 0.0, 0.0))
        ca_vl = _helix_coords(len(SYNTHETIC_KAPPA_VL), (8.0, 0.0, 0.0))
        job_p = self.tmp / "ab_job.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "ab_job",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_ag}},
                        {"protein": {"id": "B", "sequence": SYNTHETIC_KAPPA_VL}},
                    ],
                }
            )
        )

        # Pre-create an external seed_cif away from T0
        ext_seed = _write_cif(
            self.tmp / "ext_seed.cif",
            {
                "A": (seq_ag, ca_ag, np.full(len(seq_ag), 90.0)),
                "B": (SYNTHETIC_KAPPA_VL, _helix_coords(len(SYNTHETIC_KAPPA_VL), (-8.0, 0.0, 0.0)), np.full(len(SYNTHETIC_KAPPA_VL), 90.0)),
            },
        )
        _write_summary(ext_seed, ["A", "B"], [[0.9, 0.80], [0.80, 0.9]], [[1.0, 2.0], [2.0, 1.0]], iptm=0.80)

        calls: List[Tuple[str, int, Dict[str, str]]] = []

        def mock_runner(arm_dir: Path, _jp: Path, seeds: List[int], samples: int, recycles: int, _steps: int, env_vars: Dict[str, str]):
            calls.append((str(arm_dir), recycles, dict(env_vars)))
            cifs: List[Path] = []
            for s in seeds:
                for k in range(samples):
                    p = arm_dir / f"ab_job_seed{s}_sample{k}.cif"
                    if "H_viol" in str(arm_dir) and arm_dir.name == "scout":
                        # Scout snapped right back onto excluded T0 interface (A:1-40 vs B at +8 A)
                        b_xyz = ca_vl
                    elif "H_seed_only" in str(arm_dir) or "self_refine" in str(arm_dir):
                        b_xyz = _helix_coords(len(SYNTHETIC_KAPPA_VL), (-8.2, 0.0, 0.0))
                    else:
                        b_xyz = ca_vl
                    _write_cif(
                        p,
                        {
                            "A": (seq_ag, ca_ag, np.full(len(seq_ag), 90.0)),
                            "B": (SYNTHETIC_KAPPA_VL, b_xyz, np.full(len(SYNTHETIC_KAPPA_VL), 90.0)),
                        },
                    )
                    _write_summary(p, ["A", "B"], [[0.9, 0.78], [0.78, 0.9]], [[1.0, 2.1], [2.1, 1.0]], iptm=0.78)
                    cifs.append(p)
            if "AF3_STEER_DIAG_JSON" in env_vars:
                Path(env_vars["AF3_STEER_DIAG_JSON"]).write_text(
                    json.dumps({"stop_reason": "CONVERGED_PLATEAU", "p_star": 4, "r_stop": recycles, "clean_passes": max(1, recycles - 4), "passes": [], "keyframes": {}})
                )
            return cifs, 0.01

        sess = SteerSession(job_p, self.tmp / "sess_ab", model="openbind0", runner=mock_runner)
        sess.init_t0(seeds=[42], samples=1)
        calls.clear()

        # Upgrade A: explicit seed_cif with empty attract skips scout/ completely
        sess.steer_hypotheses(
            [{"id": "H_seed_only", "seed_cif": str(ext_seed), "release_mode": "warmup_hold", "hold_passes": 6}],
            thermostat={"refine_samples": 1, "refine_recycles": 24},
        )
        self.assertFalse(any(Path(d).name == "scout" for d, _, _ in calls))
        self.assertTrue(any(Path(d).name == "refine_m0" for d, _, _ in calls))

        # Upgrade C: antibody_antigen defaults scout_recycles >= 6 AND scout excl_violation > 0.50 skips refine_m0!
        # Exclude A:1-12 (<35% of 40-aa antigen) while scout docks strictly against A:1-8 (z-shifted so B only touches A:1-8)
        calls.clear()
        orig_runner = sess.runner

        def viol_runner(arm_dir: Path, jp: Path, seeds: List[int], samples: int, recycles: int, steps: int, env_vars: Dict[str, str]):
            if "H_viol" in str(arm_dir) and arm_dir.name == "scout":
                calls.append((str(arm_dir), recycles, dict(env_vars)))
                p = arm_dir / f"ab_job_seed{seeds[0]}_sample0.cif"
                # Place B's C-term/N-term touching only A:1-8 (z <= 10 A), well away from A:13-40
                b_xyz_local = _helix_coords(len(SYNTHETIC_KAPPA_VL), (8.0, 0.0, -150.0))
                _write_cif(
                    p,
                    {
                        "A": (seq_ag, ca_ag, np.full(len(seq_ag), 90.0)),
                        "B": (SYNTHETIC_KAPPA_VL, b_xyz_local, np.full(len(SYNTHETIC_KAPPA_VL), 90.0)),
                    },
                )
                _write_summary(p, ["A", "B"], [[0.9, 0.78], [0.78, 0.9]], [[1.0, 2.1], [2.1, 1.0]], iptm=0.78)
                return [p], 0.01
            assert orig_runner is not None
            return orig_runner(arm_dir, jp, seeds, samples, recycles, steps, env_vars)

        sess.runner = viol_runner
        d_viol = sess.steer_hypotheses(
            [{"id": "H_viol", "attract": [{"between": ["focal", "A:25-35"], "peak": 2.5}]}],
            exclude=[{"select": "A:1-12", "weight": -10.0, "permanent": False}],
            thermostat={"scout_samples": 1, "refine_samples": 1, "refine_recycles": 24},
        )
        sess.runner = orig_runner
        scout_calls = [(d, r) for d, r, _ in calls if Path(d).name == "scout"]
        self.assertEqual(len(scout_calls), 1)
        self.assertGreaterEqual(scout_calls[0][1], 6)
        self.assertFalse(any(Path(d).name == "refine_m0" for d, _, _ in calls))
        self.assertEqual(d_viol["branches"][0]["when"]["stop"], "SNAPBACK")

        # Upgrade B: refine --release-mode warmup_hold --hold-passes 6 --exclude ... (auto-zeroed in >=12 clean tail, NOT pinned!)
        calls.clear()
        pinned_before = len(sess._pinned_exclude_pairs())
        sess.refine(
            basins=["H_seed_only"],
            seeds=[61],
            samples=1,
            recycles=24,
            release_mode="warmup_hold",
            hold_passes=6,
            exclude=["A:1-10"],
        )
        self.assertEqual(len(sess._pinned_exclude_pairs()), pinned_before)
        self.assertEqual(len(calls), 1)
        ref_dir_str, ref_rec, ref_env = calls[0]
        self.assertEqual(ref_env["AF3_STEER_BIAS2D_PASS"], "0:6")
        self.assertGreaterEqual(ref_rec - 6, 12)
        bias_mat = read_fp16_matrix(Path(ref_env["AF3_STEER_BIAS2D_BIN"]), len(sess.tok_chains))
        self.assertLess(float(bias_mat.min()), -5.0)
        self.assertGreater(float(bias_mat.max()), 1.0)

        # CLI --help verifies new refine flags exist
        r_help = subprocess.run(
            [sys.executable, str(CODE_DIR / "steer_af3.py"), "refine", "--help"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("--release-mode", r_help.stdout)
        self.assertIn("--hold-passes", r_help.stdout)
        self.assertIn("--exclude", r_help.stdout)

    # ------------------------------------------------------------------
    # Fix 11: signal_peptide pLDDT gate + symmetric homodimer REGIME_I fix
    # ------------------------------------------------------------------
    def test_fix11_signal_peptide_plddt_gate_and_symmetric_homodimer_regime(self) -> None:
        # 1. N-terminal hydrophobic sequence matching detect_signal_peptide_span
        sig_seq = "MLLLLLLLLLLLLLLLAASA" + "AEQDNSTVLA" * 4
        job_sig = self.tmp / "sig_job.json"
        job_sig.write_text(
            json.dumps({"name": "sig_job", "sequences": [{"protein": {"id": "A", "sequence": sig_seq}}]})
        )
        ca_sig = _helix_coords(len(sig_seq), (0.0, 0.0, 0.0))

        # High-pLDDT folded internal N-terminal helix (92.0 >= 70.0) -> MUST NOT suggest signal_peptide exclusion!
        hi_cif = _write_cif(self.tmp / "sig_hi.cif", {"A": (sig_seq, ca_sig, np.full(len(sig_seq), 92.0))})
        dos_hi = probe_biology(job_sig, t0_cif=hi_cif)
        self.assertEqual(dos_hi["chain_features"]["A"]["signal_peptide"], [])
        self.assertTrue(dos_hi["chain_features"]["A"]["signal_peptide_suppressed"])
        self.assertFalse(any("signal peptide" in e["reason"].lower() for e in dos_hi["suggested_permanent_exclusions"]))

        # Low-pLDDT disordered N-terminal signal peptide (48.0 < 70.0) -> MUST suggest signal_peptide exclusion!
        pld_lo = np.full(len(sig_seq), 88.0)
        pld_lo[:22] = 48.0
        lo_cif = _write_cif(self.tmp / "sig_lo.cif", {"A": (sig_seq, ca_sig, pld_lo)})
        dos_lo = probe_biology(job_sig, t0_cif=lo_cif)
        self.assertGreater(len(dos_lo["chain_features"]["A"]["signal_peptide"]), 10)
        self.assertFalse(dos_lo["chain_features"]["A"]["signal_peptide_suppressed"])
        self.assertTrue(any("signal peptide" in e["reason"].lower() for e in dos_lo["suggested_permanent_exclusions"]))

        # 2. Symmetric C2 homodimer A+B + ligand C: 14 poses on chain A, 1 pose on C2-equivalent chain B
        seq_m = "AEQDNSTVLA" * 2
        job_sym = self.tmp / "sym_homodimer.json"
        job_sym.write_text(
            json.dumps(
                {
                    "name": "sym_homodimer",
                    "sequences": [
                        {"protein": {"id": ["A", "B"], "sequence": seq_m}},
                        {"ligand": {"id": "C", "ccdCodes": ["DRG"]}},
                    ],
                }
            )
        )
        onto_sym = parse_job_ontology(job_sym)
        # Build exact C2-symmetric dimer around Z-axis: B = (-x, -y, z) of A
        ca_a = _helix_coords(20, (10.0, 0.0, 0.0))
        rot_180_z = np.diag([-1.0, -1.0, 1.0])
        ca_b = ca_a @ rot_180_z.T
        ang = np.linspace(0.0, 2 * math.pi, 6, endpoint=False)
        lig_on_a = np.stack([1.4 * np.cos(ang) + 15.0, 1.4 * np.sin(ang), np.full(6, 12.0)], axis=-1)
        lig_on_b = lig_on_a @ rot_180_z.T  # exact C2-equivalent active site on chain B!

        cif_a = _write_cif(
            self.tmp / "pose_a.cif",
            {"A": (seq_m, ca_a, np.full(20, 90.0)), "B": (seq_m, ca_b, np.full(20, 90.0))},
            {"C": ("DRG", lig_on_a, 85.0)},
        )
        _write_summary(cif_a, ["A", "B", "C"], [[0.9, 0.92, 0.68], [0.92, 0.9, 0.15], [0.68, 0.15, 0.85]], [[1.0, 1.5, 4.0], [1.5, 1.0, 18.0], [4.0, 18.0, 1.0]], iptm=0.68)
        cif_b = _write_cif(
            self.tmp / "pose_b.cif",
            {"A": (seq_m, ca_a, np.full(20, 90.0)), "B": (seq_m, ca_b, np.full(20, 90.0))},
            {"C": ("DRG", lig_on_b, 85.0)},
        )
        _write_summary(cif_b, ["A", "B", "C"], [[0.9, 0.92, 0.15], [0.92, 0.9, 0.68], [0.15, 0.68, 0.85]], [[1.0, 1.5, 18.0], [1.5, 1.0, 4.0], [18.0, 4.0, 1.0]], iptm=0.68)

        rec_a = score_model_record(cif_a, onto_sym)
        rec_b = score_model_record(cif_b, onto_sym)
        # 14 on A + 1 on B (C2-equivalent copy) must collapse to 1 basin -> REGIME_II_ATTRACTION_TRAP!
        reg = classify_regime(onto_sym, [rec_a] * 14 + [rec_b], msa_info={"any_orphan_msa": False})
        self.assertEqual(reg["n_macro_basins"], 1)
        self.assertLess(reg["dispersion_rmsd"], 1.0)
        self.assertEqual(reg["regime"], "REGIME_II_ATTRACTION_TRAP")

    # ------------------------------------------------------------------
    # Fix 12: Tiered PB-lite clash severity + persistent physics_cache.json
    # ------------------------------------------------------------------
    def test_fix12_tiered_pb_lite_and_persistent_physics_cache(self) -> None:
        seq_p = "AEQDNSTVLA" * 2
        job_p = self.tmp / "prot_rna.json"
        job_p.write_text(
            json.dumps(
                {
                    "name": "prot_rna",
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq_p}},
                        {"rna": {"id": "B", "sequence": "ACGUACGU"}},
                    ],
                }
            )
        )
        onto = parse_job_ontology(job_p)
        ca_a = _helix_coords(20, (0.0, 0.0, 0.0))
        rna_base = np.array([[10.0, float(i) * 3.5, 5.0] for i in range(8)], dtype=np.float64)

        def _rna_atoms(xyz_arr: np.ndarray, pinch_pt: Optional[Tuple[float, float, float]] = None, extra_pinches: Sequence[Tuple[float, float, float]] = ()):
            out = []
            for idx_r, pt in enumerate(xyz_arr):
                r = idx_r + 1
                out.append(("ATOM", "P", r, "G", "P", "B", tuple(pt.tolist()), 85.0))
                out.append(("ATOM", "C", r, "G", "C4'", "B", (float(pt[0] + 1.2), float(pt[1]), float(pt[2])), 85.0))
            if pinch_pt is not None:
                out.append(("ATOM", "O", 1, "G", "OP1", "B", pinch_pt, 85.0))
            for k, ep in enumerate(extra_pinches, start=2):
                out.append(("ATOM", "O", k, "G", "OP2", "B", ep, 85.0))
            return out

        # Place protein sidechain NE2 at (ca_a[5] + [4.0, 0.0, 0.0]) so OP1 at +1.35 A is non-backbone polar pinch
        ne2_pt = (float(ca_a[5, 0] + 4.0), float(ca_a[5, 1]), float(ca_a[5, 2]))
        prot_side = [("ATOM", "N", 6, "GLN", "NE2", "A", ne2_pt, 90.0)]

        # 1. Minor polar pinch: 1 non-backbone contact at 1.35 A, high ipSAE (full 2D PAE = 1.5 A)
        pinch_cif = _write_cif(
            self.tmp / "minor_pinch.cif",
            {"A": (seq_p, ca_a, np.full(20, 90.0))},
            extra_atoms=prot_side + _rna_atoms(rna_base, pinch_pt=(ne2_pt[0] + 1.35, ne2_pt[1], ne2_pt[2])),
        )
        _write_summary(pinch_cif, ["A", "B"], [[0.9, 0.78], [0.78, 0.85]], [[1.0, 1.8], [1.8, 1.0]], iptm=0.78, ranking_score=0.80)
        n_tok = 28
        pae_good = np.full((n_tok, n_tok), 2.0, dtype=np.float64)
        (self.tmp / "minor_pinch_confidences.json").write_text(
            json.dumps({"pae": pae_good.tolist(), "token_chain_ids": ["A"] * 20 + ["B"] * 8, "token_res_ids": list(range(1, 21)) + list(range(1, 9))})
        )

        # 2. Clean decoy with weak ipSAE = 0.0 (PAE = 25 A)
        decoy_cif = _write_cif(
            self.tmp / "clean_decoy.cif",
            {"A": (seq_p, ca_a, np.full(20, 90.0))},
            extra_atoms=prot_side + _rna_atoms(rna_base + np.array([15.0, 0.0, 0.0])),
        )
        _write_summary(decoy_cif, ["A", "B"], [[0.9, 0.74], [0.74, 0.85]], [[1.0, 14.0], [14.0, 1.0]], iptm=0.74, ranking_score=0.79)
        pae_bad = np.full((n_tok, n_tok), 25.0, dtype=np.float64)
        np.fill_diagonal(pae_bad, 0.5)
        (self.tmp / "clean_decoy_confidences.json").write_text(
            json.dumps({"pae": pae_bad.tolist(), "token_chain_ids": ["A"] * 20 + ["B"] * 8, "token_res_ids": list(range(1, 21)) + list(range(1, 9))})
        )

        # 3. Gross clash: heavy-heavy < 1.20 A (0.90 A)
        gross_cif = _write_cif(
            self.tmp / "gross_clash.cif",
            {"A": (seq_p, ca_a, np.full(20, 90.0))},
            extra_atoms=prot_side + _rna_atoms(rna_base, pinch_pt=(ne2_pt[0] + 0.90, ne2_pt[1], ne2_pt[2])),
        )
        _write_summary(gross_cif, ["A", "B"], [[0.9, 0.85], [0.85, 0.88]], [[1.0, 1.2], [1.2, 1.0]], iptm=0.85, ranking_score=0.86)

        g_pinch = check_pose_geometry(pinch_cif, onto)
        self.assertTrue(g_pinch["pb_lite_valid"])
        self.assertTrue(g_pinch["pb_lite_minor_pinch"])
        self.assertIn("MINOR_POLAR_PINCH_RESAMPLE", g_pinch["flags"])

        g_gross = check_pose_geometry(gross_cif, onto)
        self.assertFalse(g_gross["pb_lite_valid"])
        self.assertFalse(g_gross["pb_lite_minor_pinch"])
        self.assertIn("SEVERE_OVERLAP", g_gross["flags"])

        # Adjudicate: minor polar pinch breakthrough beats clean ipSAE=0.0 decoy AND gross clash is demoted!
        r_pinch = score_model_record(pinch_cif, onto)
        r_pinch.update({"arm_tag": "refine", "basin_id": "H_pinch", "is_conv": True})
        r_decoy = score_model_record(decoy_cif, onto)
        r_decoy.update({"arm_tag": "arm0", "basin_id": "t0_m1", "is_conv": False})
        r_gross = score_model_record(gross_cif, onto)
        r_gross.update({"arm_tag": "refine", "basin_id": "H_gross", "is_conv": True})

        adj = UniversalRanker.adjudicate([r_pinch, r_decoy, r_gross], onto)
        self.assertEqual(Path(adj["M1"]["cif"]).name, "minor_pinch.cif")
        by_bid = {e["basin_id"]: e for e in adj["evidence_ledger"]}
        self.assertTrue(by_bid["H_pinch"]["pb_lite_minor_pinch"])
        self.assertIn("MINOR_POLAR_PINCH_RESAMPLE", by_bid["H_pinch"]["flags"])
        self.assertEqual(by_bid["H_gross"]["verdict"], "DEMOTED_PB_LITE")

        # Persistent physics_cache.json test across SteerSession reload
        sess_dir = self.tmp / "sess_cache"

        def cache_runner(arm_dir: Path, _jp: Path, seeds: List[int], samples: int, _rec: int, _steps: int, _env: Dict[str, str]):
            cifs = []
            for s in seeds:
                for k in range(samples):
                    p = arm_dir / f"prot_rna_seed{s}_sample{k}.cif"
                    _write_cif(p, {"A": (seq_p, ca_a, np.full(20, 90.0))}, extra_atoms=prot_side + _rna_atoms(rna_base))
                    _write_summary(p, ["A", "B"], [[0.9, 0.75], [0.75, 0.85]], [[1.0, 2.0], [2.0, 1.0]], iptm=0.75)
                    cifs.append(p)
            return cifs, 0.01

        sess1 = SteerSession(job_p, sess_dir, model="openbind0", runner=cache_runner)
        sess1.init_t0(seeds=[42, 43], samples=2)
        sess1.adjudicate()
        cache_p = sess_dir / SteerSession.PHYSICS_CACHE_FILE
        self.assertTrue(cache_p.exists())
        cdata = load_physics_cache(cache_p)
        self.assertGreaterEqual(len(cdata["entries"]), 4)

        # Reload session fresh -> adjudicate must make ZERO calls to score_interface_physics!
        sess2 = SteerSession.load(sess_dir, runner=cache_runner)
        import autosteer.physics_metrics as pm

        with mock.patch.object(pm, "score_interface_physics", wraps=pm.score_interface_physics) as spy:
            sess2.adjudicate()
            self.assertEqual(spy.call_count, 0)

            # Touch one CIF (change size + mtime) -> only that 1 CIF misses cache & recomputes
            first_cif = Path(sess2.records_meta[0]["cif"])
            first_cif.write_text(first_cif.read_text() + "# touch\n")
            sess3 = SteerSession.load(sess_dir, runner=cache_runner)
            sess3.adjudicate()
            self.assertEqual(spy.call_count, 1)


if __name__ == "__main__":
    unittest.main()
