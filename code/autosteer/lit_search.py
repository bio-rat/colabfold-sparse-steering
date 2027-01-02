"""Production-unrestricted literature & UniProt search with opt-in `--blind-eval`.

Default mode (`blind_eval=False`, `"PRODUCTION_UNRESTRICTED"`) queries Europe PMC
(PubMed + PMC + bioRxiv/medRxiv preprints), falls back to NCBI E-utilities PubMed,
and fetches UniProtKB JSON functional/topological features, translating UniProt
coordinates to exact 1-based target chain coordinates via sequence alignment.

Opt-in benchmark mode (`blind_eval=True`, `"BLIND_BENCHMARK"`) scrubs excluded IDs
from outgoing queries, post-filters all articles/preprints/features by `exclude_ids`
and `cutoff_date`, strips PDB structural cross-references from UniProt entries, and
emits a verified `blind_eval_receipt`.

Zero external dependencies beyond Python stdlib and `.geometry`.
"""
from __future__ import annotations

import difflib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .geometry import compress_residue_list, parse_job_ontology

# Standard 1-letter and 3-letter amino acid regexes for biochemical clue extraction
_MUT_1L_RE = re.compile(r"\b([ACDEFGHIKLMNPQRSTVWY])([1-9]\d{0,3})([ACDEFGHIKLMNPQRSTVWY])\b")
_MUT_3L_RE = re.compile(
    r"\b(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)"
    r"[-\s]?([1-9]\d{0,3})(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val|[ACDEFGHIKLMNPQRSTVWY])?\b"
)
_LOOP_MOTIF_RE = re.compile(
    r"\b(ECL[1-4]|ICL[1-4]|CDR-?[HL]?[1-3]|P-?loop|Walker\s*[AB]|activation\s+loop|"
    r"hinge|allosteric\s+(?:site|pocket)|orthosteric\s+(?:site|pocket)|"
    r"catalytic\s+(?:triad|dyad|site)|pro-?peptide|signal\s+peptide|"
    r"TM[1-9]\b|zinc\s+finger|RRM|KFRDI|DTG|HEXXH|HxHxD|DEAD-?box)\b",
    re.IGNORECASE,
)
_ASSAY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("mutagenesis", re.compile(r"\b(?:mutagenesis|alanine\s+scanning|point\s+mutation|mutant)\b", re.I)),
    ("HDX-MS", re.compile(r"\bHDX-?MS\b|\bhydrogen[- ]deuterium\s+exchange\b", re.I)),
    ("XL-MS", re.compile(r"\bXL-?MS\b|\bcross-?link(?:ing|ed)?\s+mass\s+spec", re.I)),
    ("cryo-EM", re.compile(r"\bcryo-?EM\b|\bcryo-?electron\s+microscopy\b", re.I)),
    ("X-ray", re.compile(r"\bX-?ray\b|\bcrystallograph\w*\b", re.I)),
    ("NMR", re.compile(r"\bNMR\b|\bchemical\s+shift\s+perturbation\b", re.I)),
    ("SAR", re.compile(r"\bSAR\b|\bstructure-?activity\s+relationship\b", re.I)),
)

_RELEVANT_UNIPROT_FEATURES: Set[str] = {
    "Mutagenesis",
    "Active site",
    "Binding site",
    "Topological domain",
    "Transmembrane",
    "Signal",
    "Propeptide",
    "Cross-link",
    "Site",
    "Disulfide bond",
    "DNA binding",
    "Zinc finger",
    "Region",
    "Domain",
}


# ---------------------------------------------------------------------------
# HTTP & Normalization Helpers
# ---------------------------------------------------------------------------
def _default_http_get(url: str, timeout: float = 8.0) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "autosteer-lit-search/2.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _normalize_exclude_ids(exclude_ids: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []

    def _add(k: str) -> None:
        ku = k.strip().upper()
        if ku and ku not in seen:
            seen.add(ku)
            out.append(ku)

    for raw in exclude_ids or ():
        tok = str(raw).strip()
        if not tok:
            continue
        key = tok.upper()
        _add(key)
        # Also extract base 4-char / extended PDB IDs from target tags like "9xyz-assembly1", "1abc_A", "pdb_00001abc"
        m_ext = re.match(r"^PDB_0*([0-9][A-Z0-9]{3})(?:[-_.:].*)?$", key)
        if m_ext:
            _add(m_ext.group(1))
        m_pdb = re.match(r"^([0-9][A-Z0-9]{3})(?:[-_.:].+)$", key)
        if m_pdb:
            _add(m_pdb.group(1))
    return out


def _scrub_query_exclude_ids(query: str, exclude_ids: Sequence[str]) -> str:
    """Remove any excluded benchmark/PDB ID token from an outgoing query string."""
    cleaned = query or ""
    for eid in exclude_ids:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(eid)}(?![A-Za-z0-9])", re.IGNORECASE)
        cleaned = pat.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _text_mentions_excluded(text: str, exclude_ids: Sequence[str]) -> bool:
    if not text or not exclude_ids:
        return False
    for eid in exclude_ids:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(eid)}(?![A-Za-z0-9])", re.IGNORECASE)
        if pat.search(text):
            return True
    return False


def _normalize_iso_date(date_str: Optional[str], pub_year: Optional[Any] = None) -> Optional[str]:
    if date_str:
        s = str(date_str).strip()
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        m_ym = re.match(r"^(\d{4})-(\d{2})", s)
        if m_ym:
            return f"{m_ym.group(1)}-{m_ym.group(2)}-01"
        m_y = re.match(r"^(\d{4})", s)
        if m_y:
            return f"{m_y.group(1)}-01-01"
    if pub_year is not None and str(pub_year).strip().isdigit():
        return f"{int(str(pub_year).strip()):04d}-01-01"
    return None


def _is_after_cutoff(pub_date: Optional[str], pub_year: Optional[Any], cutoff_date: Optional[str]) -> bool:
    if not cutoff_date:
        return False
    cut = _normalize_iso_date(cutoff_date)
    if not cut:
        return False
    if pub_date:
        norm = _normalize_iso_date(pub_date)
        if norm:
            return norm > cut
    if pub_year is not None and str(pub_year).strip().isdigit():
        return int(str(pub_year).strip()) > int(cut[:4])
    return False


# ---------------------------------------------------------------------------
# Deterministic Clue Extraction & UniProt-to-Target Sequence Alignment Mapper
# ---------------------------------------------------------------------------
def extract_literature_clues(text: str) -> Dict[str, Any]:
    """Extract point mutations, loop/motif tokens, and experimental assay tags."""
    if not text:
        return {"mutations": [], "loop_motif_tokens": [], "assay_tags": []}

    muts: List[str] = []
    seen_m: Set[str] = set()
    for m in _MUT_1L_RE.finditer(text):
        tok = f"{m.group(1)}{m.group(2)}{m.group(3)}"
        if tok not in seen_m:
            seen_m.add(tok)
            muts.append(tok)
    for m in _MUT_3L_RE.finditer(text):
        tok = m.group(0).strip()
        if tok not in seen_m:
            seen_m.add(tok)
            muts.append(tok)

    loops: List[str] = []
    seen_l: Set[str] = set()
    for m in _LOOP_MOTIF_RE.finditer(text):
        tok = m.group(0).strip()
        k = tok.lower()
        if k not in seen_l:
            seen_l.add(k)
            loops.append(tok)

    assays = [tag for tag, pat in _ASSAY_PATTERNS if pat.search(text)]
    return {
        "mutations": muts,
        "loop_motif_tokens": loops,
        "assay_tags": assays,
    }


def _collect_target_sequences(
    sequences: Optional[Union[Dict[str, str], Sequence[str]]] = None,
    job_path: Optional[Path] = None,
) -> Dict[str, str]:
    chain_seqs: Dict[str, str] = {}
    if job_path is not None and Path(job_path).exists():
        onto = parse_job_ontology(Path(job_path))
        for p in onto.get("polymers", []):
            if p.get("kind") == "protein" and p.get("seq"):
                chain_seqs[str(p["id"])] = str(p["seq"]).upper()
    if isinstance(sequences, dict):
        for cid, seq in sequences.items():
            if seq:
                chain_seqs[str(cid)] = str(seq).upper()
    elif isinstance(sequences, (list, tuple)):
        for idx, seq in enumerate(sequences):
            if seq:
                cid = chr(ord("A") + idx) if idx < 26 else f"C{idx + 1}"
                chain_seqs[cid] = str(seq).upper()
    return chain_seqs


def _align_uniprot_to_target(u_seq: str, t_seq: str) -> Tuple[float, Dict[int, int]]:
    """Align 1-based UniProt sequence to 1-based target chain via SequenceMatcher."""
    if not u_seq or not t_seq:
        return 0.0, {}
    u_u = u_seq.upper()
    t_u = t_seq.upper()
    sm = difflib.SequenceMatcher(None, u_u, t_u, autojunk=False)
    u2t: Dict[int, int] = {}
    exact_matches = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            n = i2 - i1
            exact_matches += n
            for k in range(n):
                u2t[i1 + k + 1] = j1 + k + 1
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            # Preserve exact 1-to-1 coordinate mapping across point substitutions
            for k in range(i2 - i1):
                u2t[i1 + k + 1] = j1 + k + 1
    denom = max(1, min(len(u_u), len(t_u)))
    identity = float(exact_matches) / float(denom)
    return identity, u2t


def map_uniprot_features_to_chains(
    uniprot_entries: Sequence[Dict[str, Any]],
    sequences: Optional[Union[Dict[str, str], Sequence[str]]] = None,
    job_path: Optional[Path] = None,
    min_identity: float = 0.65,
) -> List[Dict[str, Any]]:
    """Map UniProt feature residue coordinates to exact 1-based target chain selectors."""
    chain_seqs = _collect_target_sequences(sequences=sequences, job_path=job_path)
    if not chain_seqs or not uniprot_entries:
        return []

    mapped: List[Dict[str, Any]] = []
    for entry in uniprot_entries:
        u_seq = str(entry.get("sequence", "") or "").upper()
        acc = str(entry.get("accession", "") or "")
        feats = entry.get("features") or []
        if not u_seq or not feats:
            continue

        for cid, t_seq in chain_seqs.items():
            ident, u2t = _align_uniprot_to_target(u_seq, t_seq)
            if ident < min_identity or not u2t:
                continue

            for ft in feats:
                s = ft.get("start")
                e = ft.get("end")
                if s is None:
                    continue
                s_i = int(s)
                e_i = int(e) if e is not None else s_i
                t_res = sorted({u2t[u_pos] for u_pos in range(s_i, e_i + 1) if u_pos in u2t})
                if not t_res:
                    continue
                sel = compress_residue_list([(cid, r) for r in t_res], gap_merge=1)
                cites = ft.get("citations") or []
                cite_str = f"UniProt:{acc}" + (f" ({', '.join(cites[:3])})" if cites else "")
                mapped.append({
                    "chain": cid,
                    "select": sel,
                    "target_residues": t_res,
                    "uniprot_accession": acc,
                    "uniprot_range": f"{s_i}-{e_i}" if e_i > s_i else f"{s_i}",
                    "offset": int(t_res[0] - s_i),
                    "feature_type": str(ft.get("type", "")),
                    "description": str(ft.get("description", "")),
                    "citation": cite_str,
                    "alignment_identity": round(ident, 4),
                })
    return mapped


# ---------------------------------------------------------------------------
# Upstream REST Source Fetchers (Europe PMC, PubMed fallback, UniProtKB)
# ---------------------------------------------------------------------------
def _fetch_europe_pmc(
    query: str,
    page_size: int,
    getter: Callable[[str], str],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    if not query:
        return []
    q_enc = urllib.parse.quote(query)
    url = (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        f"?query={q_enc}&format=json&resultType=core&pageSize={page_size}"
    )
    try:
        payload = json.loads(getter(url))
    except Exception as exc:
        warnings.append(f"Europe PMC query failed: {exc}")
        return []

    results = (payload.get("resultList") or {}).get("result") or []
    articles: List[Dict[str, Any]] = []
    for r in results:
        source_code = str(r.get("source", ""))
        journal = str(
            r.get("journalTitle")
            or (r.get("bookOrReportDetails") or {}).get("publisher")
            or ("bioRxiv/preprint" if source_code == "PPR" else "")
        )
        articles.append({
            "source": "europepmc",
            "source_type": "preprint" if source_code == "PPR" else "journal",
            "id": str(r.get("pmid") or r.get("pmcid") or r.get("id") or ""),
            "pmid": str(r.get("pmid") or ""),
            "pmcid": str(r.get("pmcid") or ""),
            "doi": str(r.get("doi") or ""),
            "title": str(r.get("title") or "").strip(),
            "abstract": str(r.get("abstractText") or "").strip(),
            "journal": journal,
            "pub_year": str(r.get("pubYear") or ""),
            "pub_date": _normalize_iso_date(r.get("firstPublicationDate"), r.get("pubYear")),
            "authors": str(r.get("authorString") or ""),
        })
    return articles


def _fetch_pubmed_fallback(
    query: str,
    max_results: int,
    getter: Callable[[str], str],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    if not query:
        return []
    q_enc = urllib.parse.quote(query)
    esearch_url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={q_enc}&retmax={max_results}&retmode=json"
    )
    try:
        es = json.loads(getter(esearch_url))
        pmids = (es.get("esearchresult") or {}).get("idlist") or []
        if not pmids:
            return []
        ids_csv = ",".join(str(x) for x in pmids[:max_results])
        esum_url = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=pubmed&id={ids_csv}&retmode=json"
        )
        sm = json.loads(getter(esum_url))
    except Exception as exc:
        warnings.append(f"NCBI PubMed fallback failed: {exc}")
        return []

    res_map = sm.get("result") or {}
    articles: List[Dict[str, Any]] = []
    for pmid in pmids[:max_results]:
        item = res_map.get(str(pmid))
        if not isinstance(item, dict):
            continue
        pdate = str(item.get("pubdate") or "")
        m_y = re.search(r"(\d{4})", pdate)
        yr = m_y.group(1) if m_y else ""
        articles.append({
            "source": "pubmed",
            "source_type": "journal",
            "id": str(pmid),
            "pmid": str(pmid),
            "pmcid": "",
            "doi": "",
            "title": str(item.get("title") or "").strip(),
            "abstract": "",
            "journal": str(item.get("fulljournalname") or item.get("source") or ""),
            "pub_year": yr,
            "pub_date": _normalize_iso_date(pdate, yr),
            "authors": ", ".join(
                str(a.get("name", "")) for a in (item.get("authors") or []) if isinstance(a, dict)
            ),
        })
    return articles


def _parse_uniprot_entry(
    raw_entry: Dict[str, Any],
    blind_eval: bool,
    exclude_ids: Sequence[str],
    cutoff_date: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Parse one UniProtKB JSON object, enforcing `cutoff_date` and stripping PDB xrefs when `blind_eval=True`."""
    acc = str(raw_entry.get("primaryAccession") or "")
    if not acc:
        return None, 0
    if blind_eval and _text_mentions_excluded(acc, exclude_ids):
        return None, 0
    if blind_eval and cutoff_date:
        first_pub = str((raw_entry.get("entryAudit") or {}).get("firstPublicDate") or "")
        if first_pub and _is_after_cutoff(first_pub, None, cutoff_date):
            return None, 0

    pname = (
        (raw_entry.get("proteinDescription") or {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value", "")
    )
    genes = [
        str((g.get("geneName") or {}).get("value", ""))
        for g in (raw_entry.get("genes") or [])
        if isinstance(g, dict) and (g.get("geneName") or {}).get("value")
    ]
    organism = str((raw_entry.get("organism") or {}).get("scientificName", ""))
    seq = str((raw_entry.get("sequence") or {}).get("value", "")).upper()

    features: List[Dict[str, Any]] = []
    for ft in raw_entry.get("features") or []:
        ft_type = str(ft.get("type", ""))
        if ft_type not in _RELEVANT_UNIPROT_FEATURES:
            continue
        loc = ft.get("location") or {}
        s_val = (loc.get("start") or {}).get("value")
        e_val = (loc.get("end") or {}).get("value")
        if s_val is None:
            continue
        desc = str(ft.get("description") or "")
        raw_cites: List[str] = []
        for ev in ft.get("evidences") or []:
            if isinstance(ev, dict) and ev.get("id"):
                src = str(ev.get("source") or "REF")
                raw_cites.append(f"{src}:{ev['id']}")
        if blind_eval and (
            _text_mentions_excluded(desc, exclude_ids)
            or any(_text_mentions_excluded(c, exclude_ids) for c in raw_cites)
        ):
            continue
        cites = (
            [c for c in raw_cites if not c.upper().startswith("PDB:")]
            if blind_eval
            else raw_cites
        )
        features.append({
            "type": ft_type,
            "start": int(s_val),
            "end": int(e_val) if e_val is not None else int(s_val),
            "description": desc,
            "citations": cites,
        })

    raw_pdbs = [
        str(x.get("id", ""))
        for x in (raw_entry.get("uniProtKBCrossReferences") or [])
        if isinstance(x, dict) and str(x.get("database", "")).upper() == "PDB" and x.get("id")
    ]
    stripped_pdbs = 0
    if blind_eval:
        stripped_pdbs = len(raw_pdbs)
        pdb_xrefs: List[str] = []
    else:
        pdb_xrefs = raw_pdbs

    return {
        "accession": acc,
        "protein_name": str(pname),
        "genes": genes,
        "organism": organism,
        "sequence": seq,
        "length": len(seq),
        "features": features,
        "pdb_xrefs": pdb_xrefs,
    }, stripped_pdbs


def _fetch_uniprot_entries(
    query: str,
    uniprot_ids: Optional[Sequence[str]],
    blind_eval: bool,
    exclude_ids: Sequence[str],
    getter: Callable[[str], str],
    warnings: List[str],
    cutoff_date: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    entries: List[Dict[str, Any]] = []
    stripped_total = 0

    if uniprot_ids:
        for raw_acc in uniprot_ids:
            acc = str(raw_acc).strip()
            if not acc:
                continue
            if blind_eval and _text_mentions_excluded(acc, exclude_ids):
                continue
            url = f"https://rest.uniprot.org/uniprotkb/{urllib.parse.quote(acc)}.json"
            try:
                data = json.loads(getter(url))
                parsed, n_strip = _parse_uniprot_entry(
                    data, blind_eval, exclude_ids, cutoff_date=cutoff_date
                )
                stripped_total += n_strip
                if parsed is not None:
                    entries.append(parsed)
            except Exception as exc:
                warnings.append(f"UniProt fetch failed for {acc}: {exc}")
    elif query:
        q_enc = urllib.parse.quote(query)
        url = f"https://rest.uniprot.org/uniprotkb/search?query={q_enc}&format=json&size=3"
        try:
            data = json.loads(getter(url))
            for raw_item in data.get("results") or []:
                parsed, n_strip = _parse_uniprot_entry(
                    raw_item, blind_eval, exclude_ids, cutoff_date=cutoff_date
                )
                stripped_total += n_strip
                if parsed is not None:
                    entries.append(parsed)
        except Exception as exc:
            warnings.append(f"UniProt search failed: {exc}")

    return entries, stripped_total


# ---------------------------------------------------------------------------
# Public Entrypoint: `search_literature`
# ---------------------------------------------------------------------------
def search_literature(
    query: str = "",
    sequences: Optional[Union[Dict[str, str], Sequence[str]]] = None,
    uniprot_ids: Optional[Sequence[str]] = None,
    job_path: Optional[Path] = None,
    max_results: int = 10,
    blind_eval: bool = False,
    exclude_ids: Sequence[str] = (),
    cutoff_date: Optional[str] = None,
    http_get: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Search Europe PMC (PubMed + preprints) and UniProtKB with deterministic clue mapping.

    Defaults to `PRODUCTION_UNRESTRICTED` (`blind_eval=False`). Pass `blind_eval=True`
    with `exclude_ids` and/or `cutoff_date` (`YYYY-MM-DD`) to enforce strict anti-leakage
    benchmark scrubbing and emit a verified `blind_eval_receipt`.
    """
    getter = http_get or _default_http_get
    mode = "BLIND_BENCHMARK" if blind_eval else "PRODUCTION_UNRESTRICTED"
    norm_excl = _normalize_exclude_ids(exclude_ids) if blind_eval else []
    effective_query = _scrub_query_exclude_ids(query, norm_excl) if blind_eval else (query or "").strip()
    warnings: List[str] = []

    fetch_n = max(int(max_results), 1) * (2 if blind_eval else 1)
    epmc_query = effective_query
    if blind_eval and cutoff_date and effective_query:
        cut_iso = _normalize_iso_date(cutoff_date)
        if cut_iso and "FIRST_PDATE:" not in effective_query.upper():
            epmc_query = f"({effective_query}) AND FIRST_PDATE:[1900-01-01 TO {cut_iso}]"
    raw_articles = _fetch_europe_pmc(epmc_query, fetch_n, getter, warnings)
    if not raw_articles and effective_query:
        raw_articles = _fetch_pubmed_fallback(effective_query, fetch_n, getter, warnings)

    raw_hits = len(raw_articles)
    filtered_articles: List[Dict[str, Any]] = []
    dropped_hits = 0

    for art in raw_articles:
        if blind_eval:
            blob = " ".join([
                art.get("id", ""),
                art.get("pmid", ""),
                art.get("pmcid", ""),
                art.get("doi", ""),
                art.get("title", ""),
                art.get("abstract", ""),
                art.get("journal", ""),
            ])
            if _text_mentions_excluded(blob, norm_excl) or _is_after_cutoff(
                art.get("pub_date"), art.get("pub_year"), cutoff_date
            ):
                dropped_hits += 1
                continue

        clues = extract_literature_clues(f"{art.get('title', '')} {art.get('abstract', '')}")
        art_out = dict(art)
        art_out["clues"] = clues
        filtered_articles.append(art_out)
        if len(filtered_articles) >= max(1, int(max_results)):
            break

    uniprot_entries, stripped_pdb_xrefs = _fetch_uniprot_entries(
        query=effective_query,
        uniprot_ids=uniprot_ids,
        blind_eval=blind_eval,
        exclude_ids=norm_excl,
        getter=getter,
        warnings=warnings,
        cutoff_date=cutoff_date,
    )

    mapped_job_selectors = map_uniprot_features_to_chains(
        uniprot_entries=uniprot_entries,
        sequences=sequences,
        job_path=job_path,
    )

    # Aggregate extracted clues across all kept articles
    agg_muts: List[str] = []
    agg_loops: List[str] = []
    agg_assays: List[str] = []
    seen_muts: Set[str] = set()
    seen_loops: Set[str] = set()
    seen_assays: Set[str] = set()
    for art in filtered_articles:
        cl = art.get("clues") or {}
        for m in cl.get("mutations", []):
            if m not in seen_muts:
                seen_muts.add(m)
                agg_muts.append(m)
        for l in cl.get("loop_motif_tokens", []):
            if l.lower() not in seen_loops:
                seen_loops.add(l.lower())
                agg_loops.append(l)
        for a in cl.get("assay_tags", []):
            if a not in seen_assays:
                seen_assays.add(a)
                agg_assays.append(a)

    # Verify anti-leakage guarantee when blind_eval=True
    leak_free_verified = False
    if blind_eval:
        payload_check = json.dumps({
            "articles": filtered_articles,
            "uniprot_entries": uniprot_entries,
            "mapped_job_selectors": mapped_job_selectors,
        })
        no_id_leak = not _text_mentions_excluded(payload_check, norm_excl)
        no_date_leak = all(
            not _is_after_cutoff(a.get("pub_date"), a.get("pub_year"), cutoff_date)
            for a in filtered_articles
        )
        no_pdb_leak = all(len(u.get("pdb_xrefs") or []) == 0 for u in uniprot_entries)
        leak_free_verified = bool(no_id_leak and no_date_leak and no_pdb_leak)

    blind_eval_receipt = {
        "enabled": bool(blind_eval),
        "exclude_ids": list(norm_excl),
        "cutoff_date": cutoff_date if blind_eval else None,
        "raw_hits": int(raw_hits),
        "excluded_hits_dropped": int(dropped_hits),
        "pdb_xrefs_stripped": int(stripped_pdb_xrefs),
        "leak_free_verified": leak_free_verified,
    }

    return {
        "mode": mode,
        "query": effective_query,
        "articles": filtered_articles,
        "uniprot_entries": uniprot_entries,
        "mapped_job_selectors": mapped_job_selectors,
        "extracted_clues": {
            "mutations": agg_muts,
            "loop_motif_tokens": agg_loops,
            "assay_tags": agg_assays,
        },
        "warnings": warnings,
        "blind_eval_receipt": blind_eval_receipt,
    }
