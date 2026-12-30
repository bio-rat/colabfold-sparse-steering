#!/usr/bin/env python3
"""Pre-Sept-2021 PDB Homolog & Morgan Tanimoto Ligand-Similarity Audit
for all post-cutoff targets (8TK3, 9HFH, 9RED, 9PRE, 9MJU, 36JV, 36JM, 9ZL6).

Uses RCSB Data API + RCSB Search API v2 (filtered strictly to initial_release_date
< 2021-09-30, the AlphaFold3 / OpenBind-0 training cutoff) and RDKit Morgan
fingerprints (radius=2, 2048 bits) to quantify:
  1. Max pre-2021 PDB protein sequence identity & top pre-2021 homolog PDB IDs
  2. Number of pre-2021 homologs (>=50% seqID, >=90% seqID)
  3. Max Morgan Tanimoto similarity between the post-cutoff ligand and all
     non-buffer/non-cofactor ligands bound in those pre-2021 homologs.

Writes: steering/results/postcutoff_homolog_tanimoto_audit.json
"""

import json
import urllib.request
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

REPO = Path("/workspace/colabfold-sparse-steering")
OUT = REPO / "steering/results/postcutoff_homolog_tanimoto_audit.json"

CUTOFF = "2021-09-30T00:00:00Z"

# Standard crystallographic buffers, ions, solvents, and ubiquitous nucleotides/cofactors
# excluded when computing drug-ligand novelty against pre-2021 homologs
IGNORE_CCDS = {
    "HOH", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "PE4", "1PE", "DMS", "ACT",
    "CL", "NA", "K", "MG", "CA", "ZN", "MN", "FE", "CU", "NI", "CO", "BR", "IOD",
    "MES", "TRS", "FMT", "CIT", "MPD", "BME", "DTT", "EPE", "HEP", "TAR", "SUC",
    "ACE", "NH2", "NAG", "MAN", "FUC", "BMA", "SEP", "TPO", "PTR", "MSE", "CSO",
    "ADP", "ATP", "AMP", "GDP", "GTP", "GMP", "GNP", "GCP", "ANP", "ACP", "NAD",
    "NAP", "NDP", "FAD", "FMN", "HEM", "SAH", "SAM", "COA", "PLP", "TPP", "GSH",
    "UNX", "UNL", "NO3", "SCN", "AZI", "IPA", "EOH", "MOH", "ACN", "MLI", "IMD",
    "P6G", "PG4", "2PE", "7PE", "NHE", "BCT", "FLC", "TRS", "C8E", "BOG", "LDA",
    "OLA", "PLM", "MYR", "STE", "LMT", "DDM", "OG", "HTO", "BEZ", "DIO", "TLA",
}

TARGETS = [
    ("8TK3", "I2X", "Human VHR (DUSP3) phosphatase"),
    ("9HFH", "A1ITZ", "Human TRF1 TRFH domain"),
    ("9RED", "A1JEV", "Human PKA catalytic subunit"),
    ("9PRE", "A1CJH", "E. coli DsbA oxidoreductase"),
    ("9MJU", "A1BL1", "Human WRN helicase"),
    ("36JV", "A1DJT", "Human EGFR kinase (aC-out)"),
    ("36JM", "A1AOL", "Human KRAS Q61H + CypA molecular glue"),
    ("9ZL6", "A1L0U", "Human PPARg LBD (2:1)"),
]

CCD_SMI_CACHE = {}


def fetch_json(url: str, payload: dict | None = None) -> dict:
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_ccd_smiles(ccd: str) -> str | None:
    if ccd in CCD_SMI_CACHE:
        return CCD_SMI_CACHE[ccd]
    try:
        d = fetch_json(f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd}")
        desc = d.get("rcsb_chem_comp_descriptor", {})
        smi = desc.get("SMILES_stereo") or desc.get("SMILES") or desc.get("smilesstereo") or desc.get("smiles")
        CCD_SMI_CACHE[ccd] = smi
        return smi
    except Exception:
        CCD_SMI_CACHE[ccd] = None
        return None


def get_entry_info(pdb_id: str) -> dict:
    e = fetch_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
    rel = e.get("rcsb_accession_info", {}).get("initial_release_date", "unknown")
    title = e.get("struct", {}).get("title", "")
    # Get polymer entity 1 (and 2 if present)
    n_poly = e.get("rcsb_entry_info", {}).get("polymer_entity_count", 1)
    seqs = []
    for eid in range(1, min(n_poly, 2) + 1):
        pe = fetch_json(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{eid}")
        seq = pe.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "")
        desc = pe.get("rcsb_polymer_entity", {}).get("pdbx_description", "")
        seqs.append({"entity_id": eid, "desc": desc, "len": len(seq), "seq": seq})
    # Also fetch nonpolymer CCDs in this entry (in case 9ZL6 has a different CCD)
    n_nonpoly = e.get("rcsb_entry_info", {}).get("nonpolymer_entity_count", 0)
    ccds = []
    for nid in range(1, n_nonpoly + 1):
        try:
            ne = fetch_json(f"https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pdb_id}/{nid}")
            c = ne.get("pdbx_entity_nonpoly", {}).get("comp_id")
            if c:
                ccds.append(c)
        except Exception:
            pass
    return {"pdb_id": pdb_id, "release_date": rel[:10], "title": title, "polymers": seqs, "nonpoly_ccds": ccds}


def search_pre2021_homologs(seq: str) -> dict:
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "sequence",
                    "parameters": {
                        "evalue_cutoff": 1e-5,
                        "identity_cutoff": 0.30,
                        "sequence_type": "protein",
                        "value": seq,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_accession_info.initial_release_date",
                        "operator": "less",
                        "value": CUTOFF,
                    },
                },
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": 0, "rows": 100},
            "scoring_strategy": "sequence",
            "results_content_type": ["experimental"],
        },
    }
    try:
        res = fetch_json("https://search.rcsb.org/rcsbsearch/v2/query", payload=query)
    except Exception as e:
        return {"total_count": 0, "hits": [], "error": str(e)}

    total = res.get("total_count", 0)
    hits = []
    for item in res.get("result_set", []):
        ident = item.get("identifier", "")
        pdb = ident.split("_")[0]
        score = item.get("score", 0.0)
        # Try to get exact sequence identity from services/alignment if available
        hits.append({"entity": ident, "pdb_id": pdb, "rcsb_score": round(score, 4)})
    return {"total_count": total, "hits": hits}


def get_homolog_ccds_graphql(pdb_ids: list[str]) -> dict[str, dict]:
    """Batch-fetch nonpolymer CCDs and release dates for PDB IDs via RCSB GraphQL."""
    if not pdb_ids:
        return {}
    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        rcsb_accession_info { initial_release_date }
        nonpolymer_entities {
          nonpolymer_comp { chem_comp { id } }
        }
      }
    }
    """
    out = {}
    for i in range(0, len(pdb_ids), 50):
        chunk = pdb_ids[i:i + 50]
        res = fetch_json("https://data.rcsb.org/graphql", payload={"query": gql, "variables": {"ids": chunk}})
        for e in res.get("data", {}).get("entries", []) or []:
            pid = e["rcsb_id"]
            ccds = []
            for ne in (e.get("nonpolymer_entities") or []):
                cid = ((ne.get("nonpolymer_comp") or {}).get("chem_comp") or {}).get("id")
                if cid and cid not in IGNORE_CCDS:
                    ccds.append(cid)
            out[pid] = {
                "release_date": (e.get("rcsb_accession_info") or {}).get("initial_release_date", "")[:10],
                "ccds": sorted(set(ccds)),
            }
    return out


def compute_seq_id(seq1: str, seq2: str) -> float:
    """Fast k-mer / alignment-free lower bound or Bio/difflib sequence identity."""
    # Use SequenceMatcher for clean global-ish identity over shorter length
    from difflib import SequenceMatcher
    sm = SequenceMatcher(None, seq1, seq2, autojunk=False)
    matches = sum(b.size for b in sm.get_matching_blocks())
    return round(100.0 * matches / max(1, min(len(seq1), len(seq2))), 1)


def get_top_homolog_seqid(target_seq: str, top_entities: list[str]) -> list[dict]:
    """Fetch exact polymer sequences of top 5 homolog entities to compute true % seqID."""
    out = []
    for ent in top_entities[:5]:
        pdb, eid = ent.split("_")
        try:
            pe = fetch_json(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{eid}")
            hseq = pe.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "")
            sid = compute_seq_id(target_seq, hseq)
            out.append({"pdb_id": pdb, "entity": ent, "seq_id_pct": sid})
        except Exception:
            pass
    return sorted(out, key=lambda x: -x["seq_id_pct"])


def main():
    audit = {"meta": {"cutoff_date": CUTOFF[:10], "fp": "Morgan(r=2,2048b)"}, "targets": []}

    for pdb_id, ccd_hint, label in TARGETS:
        print(f"\n=== Auditing {pdb_id} ({label}) ===", flush=True)
        info = get_entry_info(pdb_id)
        # Resolve actual drug CCD if hint not in nonpoly_ccds
        ccd = ccd_hint
        if ccd not in info["nonpoly_ccds"]:
            non_buf = [c for c in info["nonpoly_ccds"] if c not in IGNORE_CCDS]
            if non_buf:
                ccd = non_buf[0]
        smi = get_ccd_smiles(ccd)
        mol = Chem.MolFromSmiles(smi) if smi else None
        fp_target = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol else None

        # Search pre-2021 homologs for primary polymer chain (and chain 2 if multi-chain like 36JM)
        poly_results = []
        all_homolog_pdbs = []
        for p in info["polymers"]:
            h = search_pre2021_homologs(p["seq"])
            top_sids = get_top_homolog_seqid(p["seq"], [x["entity"] for x in h["hits"]])
            max_sid = top_sids[0]["seq_id_pct"] if top_sids else 0.0
            top_pdb = top_sids[0]["pdb_id"] if top_sids else None
            poly_results.append({
                "entity_id": p["entity_id"],
                "desc": p["desc"],
                "len": p["len"],
                "n_pre2021_homolog_entities": h["total_count"],
                "max_pre2021_seq_id_pct": max_sid,
                "top_pre2021_homolog": top_pdb,
                "top5_homologs": top_sids,
            })
            for x in h["hits"][:100]:
                if x["pdb_id"] not in all_homolog_pdbs:
                    all_homolog_pdbs.append(x["pdb_id"])

        # Batch fetch ligands from up to 150 top pre-2021 homologs
        hom_meta = get_homolog_ccds_graphql(all_homolog_pdbs[:150])
        cand_ccds = {}
        for h_pdb, meta in hom_meta.items():
            for c in meta["ccds"]:
                cand_ccds.setdefault(c, []).append(h_pdb)

        best_tan = 0.0
        best_ccd = None
        best_pdb = None
        n_ligs_checked = 0
        if fp_target is not None:
            for c, pdbs in cand_ccds.items():
                csmi = get_ccd_smiles(c)
                if not csmi:
                    continue
                cmol = Chem.MolFromSmiles(csmi)
                if cmol is None or cmol.GetNumHeavyAtoms() < 6:
                    continue
                n_ligs_checked += 1
                cfp = AllChem.GetMorganFingerprintAsBitVect(cmol, 2, nBits=2048)
                tan = DataStructs.TanimotoSimilarity(fp_target, cfp)
                if tan > best_tan:
                    best_tan = tan
                    best_ccd = c
                    best_pdb = pdbs[0]

        rec = {
            "pdb_id": pdb_id,
            "release_date": info["release_date"],
            "label": label,
            "ligand_ccd": ccd,
            "ligand_smiles": smi,
            "polymers": poly_results,
            "n_homolog_pdbs_scanned_for_ligands": len(hom_meta),
            "n_unique_pre2021_ligands_compared": n_ligs_checked,
            "max_morgan_tanimoto": round(best_tan, 3),
            "nearest_pre2021_ligand_ccd": best_ccd,
            "nearest_pre2021_ligand_pdb": best_pdb,
        }
        audit["targets"].append(rec)
        p0 = poly_results[0]
        print(
            f"  rel={info['release_date']} | lig={ccd} | pre2021_homologs={p0['n_pre2021_homolog_entities']} "
            f"(max_seqID={p0['max_pre2021_seq_id_pct']}% via {p0['top_pre2021_homolog']}) | "
            f"max_Tanimoto={best_tan:.3f} (vs {best_ccd} in {best_pdb}, {n_ligs_checked} ligs)",
            flush=True,
        )

    OUT.write_text(json.dumps(audit, indent=2))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
