#!/usr/bin/env python3
"""Find all PubChem forms of the input molecule(s) and export their bioassay data.

For every input SMILES the script collects all related PubChem compounds (CIDs):
the exact match, the parent (salt-stripped, neutral) form, stereoisomers,
isotopologues, tautomers, charged forms and salts / solvates of all of them
(form_type combines these, e.g. "stereoisomer_salt"; "salt" covers solvates too).
The form columns (form_type, form_std_smiles, form_group_key, ...) are produced by
mol_forms.py and are the same as in the output of chembl_activities.py:
form_group_key identifies the forms whose activities can be aggregated.
It writes a TSV file with one row per bioactivity record (AID / SID / target),
annotated with the assay and the target (protein and gene). Forms without any
activity are kept as a single row with empty activity columns.

How the forms are found:
  1. the query is reduced to its parent (largest fragment, neutralised) and its
     tautomers are enumerated with RDKit (PubChem no longer serves tautomer links);
  2. the InChIKeys of the query, the parent and the tautomers are looked up in PubChem;
  3. "cids_type=same_parent_connectivity" expands every hit to all compounds whose
     parent has the same connectivity: stereoisomers, isotopologues, charged forms
     and the salts of all of them;
  4. salts which PubChem does not link to a parent (e.g. epinephrine bitartrate)
     are recovered from the "mixture" links of the single-component forms; by default
     a mixture is kept only if all the other components are counterions / solvents.

Examples:
    python pubchem_activities.py "CNC[C@H](O)c1ccc(O)c(O)c1" -o epinephrine.tsv
    python pubchem_activities.py -i 1.smi -o out.tsv
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd
import requests

from mol_forms import FORM_COLUMNS, FORM_INT_COLUMNS, Query, classify, form_rank

PUG_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
ELINK_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
PUG_DELAY_SEC = 0.25     # PubChem allows 5 requests per second
ELINK_DELAY_SEC = 0.4    # NCBI E-utilities allow 3 requests per second without an API key
PROP_BATCH = 100         # CIDs per property request
ASSAY_CID_BATCH = 10     # CIDs per assaysummary request (responses are large)
AID_BATCH = 200          # AIDs per assay summary request (halved when the server times out)
TARGET_BATCH = 100       # accessions / gene ids per summary request
SEP = " | "              # separator for multi-valued cells

session = requests.Session()
session.headers.update({"Accept": "application/json", "User-Agent": "pubchem-activities/1.0"})

COMPOUND_PROPS = ("InChIKey,SMILES,Title,MolecularFormula,MolecularWeight,"
                  "Charge,IsotopeAtomCount,CovalentUnitCount")

# assaysummary column -> output column
ACTIVITY_FIELDS = {
    "AID": "aid",
    "SID": "sid",
    "Panel Member ID": "panel_member_id",
    "Activity Outcome": "activity_outcome",
    "Activity Name": "activity_name",
    "Activity Value [uM]": "activity_value_uM",
    "Assay Name": "assay_name",
    "Assay Type": "assay_type",
    "PubMed ID": "pubmed_id",
    "RNAi": "rnai",
    "Target Accession": "target_accession",
    "Target GeneID": "target_gene_id",
}

ASSAY_COLUMNS = [
    "assay_source_name", "assay_source_id", "assay_method", "assay_targets",
    "assay_n_cids_tested", "assay_n_cids_active", "assay_last_data_change",
]

TARGET_COLUMNS = [
    "target_name", "target_synonyms", "target_tax_id", "target_organism",
    "target_gene_symbol", "target_gene_name", "target_gene_tax_id", "target_gene_organism",
]

INT_COLUMNS = FORM_INT_COLUMNS + ["assay_n_cids_tested", "assay_n_cids_active", "target_tax_id",
                                  "target_gene_tax_id"]

OUTPUT_COLUMNS = FORM_COLUMNS + list(ACTIVITY_FIELDS.values()) + ASSAY_COLUMNS + TARGET_COLUMNS

# ----------------------------------------------------------------------------
# HTTP helpers
# ----------------------------------------------------------------------------

_last_request: Dict[str, float] = {}


def request_json(url: str, params: Any = None, data: Any = None, delay: float = PUG_DELAY_SEC,
                 max_retries: int = 6, timeout: int = 180) -> Optional[Dict[str, Any]]:
    """GET (or POST if data is given) returning parsed JSON; None for 404 (no hits);
    raises if the request keeps failing."""
    host = url.split("/")[2]
    last_err = ""
    for attempt in range(max_retries):
        wait = min(60.0, 2.0 * 2 ** attempt)
        try:
            pause = _last_request.get(host, 0.0) + delay - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            if data is not None:
                resp = session.post(url, params=params, data=data, timeout=timeout)
            else:
                resp = session.get(url, params=params, timeout=timeout)
            _last_request[host] = time.monotonic()
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code == 400:  # a malformed request does not get better with retries
                break
        except (requests.RequestException, ValueError) as e:
            _last_request[host] = time.monotonic()
            last_err = repr(e)
        time.sleep(wait)
    # do not silently return incomplete data
    raise RuntimeError(f"Request failed ({last_err}): {url} {params or ''} {str(data or '')[:200]}")


def chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def cid_list(data: Optional[Dict[str, Any]]) -> List[int]:
    return [int(c) for c in ((data or {}).get("IdentifierList") or {}).get("CID") or [] if int(c) > 0]


def join_unique(values: Iterable[Any]) -> Optional[str]:
    """Join non-empty values, dropping duplicates but keeping the order."""
    seen: Dict[str, None] = {}
    for v in values:
        if v is not None and str(v).strip():
            seen.setdefault(str(v).strip())
    return SEP.join(seen) if seen else None


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------

def read_queries(smiles_args: List[str], input_file: Optional[Path]) -> List[Tuple[str, str]]:
    """Return list of (query_id, smiles). File format: SMILES [whitespace] optional id."""
    queries: List[Tuple[str, str]] = []
    for s in smiles_args:
        queries.append((f"Q{len(queries) + 1:04d}", s.strip()))
    if input_file:
        for line in input_file.read_text().splitlines():
            parts = line.split()
            if not parts or parts[0].lower() in {"smiles", "canonical_smiles"}:
                continue
            qid = parts[1] if len(parts) > 1 else f"Q{len(queries) + 1:04d}"
            queries.append((qid, parts[0]))
    return queries


# ----------------------------------------------------------------------------
# PubChem: forms of a molecule
# ----------------------------------------------------------------------------

_props_cache: Dict[int, Dict[str, Any]] = {}


def compound_props(cids: Iterable[int]) -> Dict[int, Dict[str, Any]]:
    cids = sorted(set(cids))
    for batch in chunks([c for c in cids if c not in _props_cache], PROP_BATCH):
        data = request_json(f"{PUG_BASE}/compound/cid/property/{COMPOUND_PROPS}/JSON",
                            data={"cid": ",".join(map(str, batch))})
        for p in ((data or {}).get("PropertyTable") or {}).get("Properties") or []:
            _props_cache[int(p["CID"])] = p
        for c in batch:
            _props_cache.setdefault(c, {})
    return {c: _props_cache[c] for c in cids}


def cids_by_inchikeys(keys: Sequence[str]) -> List[int]:
    cids: List[int] = []
    for batch in chunks(sorted(set(keys)), 50):
        cids += cid_list(request_json(f"{PUG_BASE}/compound/inchikey/cids/JSON",
                                      data={"inchikey": ",".join(batch)}))
    return cids


def related_cids(cid: int, cids_type: str) -> List[int]:
    return cid_list(request_json(f"{PUG_BASE}/compound/cid/{cid}/cids/JSON",
                                 params={"cids_type": cids_type}))


def elink(linkname: str, cids: Sequence[int], per_id: bool) -> Dict[Optional[int], List[int]]:
    """Entrez links between compounds. per_id=False merges the links of all the ids."""
    result: Dict[Optional[int], List[int]] = {}
    # per-id requests are slow on the server side and fail if the batch is large
    for batch in chunks(sorted(set(cids)), 50 if per_id else 200):
        data: List[Tuple[str, str]] = [("dbfrom", "pccompound"), ("db", "pccompound"),
                                       ("linkname", linkname), ("retmode", "json")]
        if per_id:
            data += [("id", str(c)) for c in batch]
        else:
            data.append(("id", ",".join(map(str, batch))))
        res = request_json(ELINK_URL, data=data, delay=ELINK_DELAY_SEC) or {}
        if res.get("ERROR") or "linksets" not in res:
            raise RuntimeError(f"elink {linkname} failed: {str(res)[:300]}")
        for ls in res["linksets"]:
            links = [int(x) for db in ls.get("linksetdbs") or [] for x in db.get("links") or []]
            if per_id:
                result[int(ls["ids"][0])] = links
            else:
                result.setdefault(None, []).extend(links)
    return result


def collect_forms(q: Query, mixtures: str) -> List[Dict[str, Any]]:
    """All PubChem compounds related to the query (see the module docstring)."""
    seeds = set(cids_by_inchikeys([q.inchikey, q.parent_inchikey] + list(q.tautomer_keys.values())))
    if not seeds:
        # the query itself is not in PubChem: look for anything with the same connectivity
        seeds = set(cid_list(request_json(
            f"{PUG_BASE}/compound/fastidentity/smiles/cids/JSON",
            params={"identity_type": "same_connectivity"}, data={"smiles": q.parent_smiles})))
    if not seeds:
        return []

    # stereoisomers, isotopologues, charged forms and salts of each connectivity found
    family = set(seeds)
    seen_blocks: Set[str] = set()
    for cid, p in sorted(compound_props(seeds).items()):
        block = (p.get("InChIKey") or str(cid))[:14]
        if block in seen_blocks:
            continue
        seen_blocks.add(block)
        family.update(related_cids(cid, "same_parent_connectivity"))
        family.update(related_cids(cid, "same_connectivity"))
    props = compound_props(family)

    # salts which have no parent assigned in PubChem are linked as mixtures only
    candidates: Set[int] = set()
    if mixtures != "none":
        single = [c for c, p in props.items() if p.get("CovalentUnitCount") == 1]
        candidates = set(elink("pccompound_pccompound_mixture", single, per_id=False).get(None, []))
        candidates -= family
        props.update(compound_props(candidates))

    forms = []
    for cid, p in props.items():
        if not p:
            continue
        c = classify(q, p.get("SMILES"), p.get("InChIKey"))
        if cid in candidates and (c["form_type"] is None or
                                  (mixtures == "salts" and not c["salt_like"])):
            continue
        forms.append({
            "form_id": cid,
            "form_type": c["form_type"] or "related",
            "form_parent_id": None,
            "form_name": p.get("Title"),
            "form_inchikey": p.get("InChIKey"),
            "form_smiles": p.get("SMILES"),
            "form_std_smiles": c["form_std_smiles"],
            "form_group_key": c["form_group_key"],
            "form_family_key": c["form_family_key"],
            "form_formula": p.get("MolecularFormula"),
            "form_mw": p.get("MolecularWeight"),
            "form_charge": p.get("Charge"),
            "form_n_components": p.get("CovalentUnitCount"),
            "form_n_isotope_atoms": p.get("IsotopeAtomCount"),
        })

    parents = elink("pccompound_pccompound_parent", [f["form_id"] for f in forms], per_id=True)
    for f in forms:
        f["form_parent_id"] = join_unique(parents.get(f["form_id"], []))
    forms.sort(key=lambda f: (form_rank(f["form_type"]), f["form_id"]))
    return forms


# ----------------------------------------------------------------------------
# PubChem: activities, assays and targets
# ----------------------------------------------------------------------------

def fetch_activities(cids: Sequence[int]) -> Dict[int, List[Dict[str, Any]]]:
    """Bioassay records (assaysummary) of the compounds, grouped by CID."""
    result: Dict[int, List[Dict[str, Any]]] = {c: [] for c in cids}

    def fetch(batch: Sequence[int]) -> None:
        try:
            data = request_json(f"{PUG_BASE}/compound/cid/assaysummary/JSON",
                                data={"cid": ",".join(map(str, batch))}, timeout=300)
        except RuntimeError:
            if len(batch) == 1:
                raise
            for c in batch:  # a batch may be too large for the server: one by one
                fetch([c])
            return
        table = (data or {}).get("Table") or {}
        columns = (table.get("Columns") or {}).get("Column") or []
        for r in table.get("Row") or []:
            rec = dict(zip(columns, r.get("Cell") or []))
            row = {col: (rec.get(field) if rec.get(field) != "" else None)
                   for field, col in ACTIVITY_FIELDS.items()}
            result[int(rec["CID"])].append(row)

    for batch in chunks(list(cids), ASSAY_CID_BATCH):
        fetch(batch)
    return result


class Annotator:
    """Fetches and caches assay, protein and gene summaries."""

    def __init__(self) -> None:
        self.assays: Dict[str, Dict[str, Any]] = {}
        self.proteins: Dict[str, Dict[str, Any]] = {}
        self.genes: Dict[str, Dict[str, Any]] = {}

    def _load(self, cache: Dict[str, Dict[str, Any]], ids: Iterable[Any], batch_size: int,
              url: str, field: str, keys: Tuple[str, str], id_key: str) -> None:
        def fetch(batch: Sequence[str]) -> None:
            try:
                data = request_json(url, data={field: ",".join(batch)}, max_retries=3)
            except RuntimeError:
                if len(batch) == 1:
                    raise
                half = (len(batch) + 1) // 2  # too much for one request: split
                fetch(batch[:half])
                fetch(batch[half:])
                return
            for rec in ((data or {}).get(keys[0]) or {}).get(keys[1]) or []:
                cache[str(rec.get(id_key))] = rec
            for x in batch:
                cache.setdefault(x, {})

        new_ids = sorted({str(x) for x in ids if x} - set(cache))
        for batch in chunks(new_ids, batch_size):
            fetch(batch)

    def load(self, activities: Iterable[Dict[str, Any]], assays: bool = True) -> None:
        acts = list(activities)
        if assays:
            self._load_assays(acts)
        self._load_targets(acts)

    def _load_assays(self, acts: List[Dict[str, Any]]) -> None:
        self._load(self.assays, (a["aid"] for a in acts), AID_BATCH,
                   f"{PUG_BASE}/assay/aid/summary/JSON", "aid",
                   ("AssaySummaries", "AssaySummary"), "AID")

    def _load_targets(self, acts: List[Dict[str, Any]]) -> None:
        self._load(self.proteins, (a["target_accession"] for a in acts), TARGET_BATCH,
                   f"{PUG_BASE}/protein/accession/summary/JSON", "accession",
                   ("ProteinSummaries", "ProteinSummary"), "ProteinAccession")
        self._load(self.genes, (a["target_gene_id"] for a in acts), TARGET_BATCH,
                   f"{PUG_BASE}/gene/geneid/summary/JSON", "geneid",
                   ("GeneSummaries", "GeneSummary"), "GeneID")

    def annotate(self, a: Dict[str, Any]) -> Dict[str, Any]:
        assay = self.assays.get(str(a.get("aid")), {})
        prot = self.proteins.get(str(a.get("target_accession")), {})
        gene = self.genes.get(str(a.get("target_gene_id")), {})
        changed = assay.get("LastDataChange") or {}
        return {
            "assay_source_name": assay.get("SourceName"),
            "assay_source_id": assay.get("SourceID"),
            "assay_method": assay.get("Method"),
            "assay_targets": join_unique(sorted(  # PubChem returns them in varying order
                f"{t.get('Accession') or t.get('GeneID') or ''}: {t.get('Name') or ''}".strip(": ")
                for t in assay.get("Target") or [])),
            "assay_n_cids_tested": assay.get("CIDCountAll"),
            "assay_n_cids_active": assay.get("CIDCountActive"),
            "assay_last_data_change": ("{Year:04d}-{Month:02d}-{Day:02d}".format(**changed)
                                       if {"Year", "Month", "Day"} <= set(changed) else None),
            "target_name": prot.get("Name"),
            "target_synonyms": join_unique(prot.get("Synonym") or []),
            "target_tax_id": prot.get("TaxonomyID"),
            "target_organism": prot.get("Taxonomy"),
            "target_gene_symbol": gene.get("Symbol"),
            "target_gene_name": gene.get("Name"),
            "target_gene_tax_id": gene.get("TaxonomyID"),
            "target_gene_organism": gene.get("Taxonomy"),
        }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def process_query(qid: str, smi: str, q: Query, mixtures: str, assay_details: bool,
                  annotator: Annotator, forms_cache: Dict[str, List[Dict[str, Any]]],
                  act_cache: Dict[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Output rows of one query. The caches are updated only with complete data, so
    a failure here does not affect the queries processed later."""
    if q.inchikey not in forms_cache:
        forms_cache[q.inchikey] = collect_forms(q, mixtures)
    forms = forms_cache[q.inchikey]
    print(f"[{qid}] {smi}: {len(forms)} PubChem form(s)", file=sys.stderr)

    new_ids = [f["form_id"] for f in forms if f["form_id"] not in act_cache]
    if new_ids:
        act_cache.update(fetch_activities(new_ids))
    annotator.load((a for f in forms for a in act_cache[f["form_id"]]), assays=assay_details)

    rows: List[Dict[str, Any]] = []
    for f in forms:
        base = {"query_id": qid, "query_smiles": smi, **q.columns(), **f}
        acts = sorted(act_cache[f["form_id"]], key=lambda a: (int(a["aid"]), int(a["sid"] or 0)))
        if acts:
            print(f"[{qid}]   CID {f['form_id']} ({f['form_type']}): {len(acts)} activities",
                  file=sys.stderr)
        else:
            rows.append(base)
        for a in acts:
            rows.append({**base, **a, **annotator.annotate(a)})
    n_empty = sum(1 for f in forms if not act_cache[f["form_id"]])
    if n_empty:
        print(f"[{qid}]   {n_empty} form(s) without activities", file=sys.stderr)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("smiles", nargs="*", help="input SMILES (one or more; quote them in the shell)")
    ap.add_argument("-i", "--input", type=Path,
                    help="text file with SMILES, one per line, optional id in the second column")
    ap.add_argument("-o", "--output", type=Path, default=Path("pubchem_activities.tsv"),
                    help="output TSV file (default: %(default)s)")
    ap.add_argument("--mixtures", choices=["salts", "all", "none"], default="salts",
                    help="multi-component compounds which PubChem does not link to a parent: "
                         "'salts' keeps those where all the other components are counterions or "
                         "solvents, 'all' also keeps mixtures with other compounds (e.g. drug "
                         "combinations), 'none' skips this search (default: %(default)s)")
    ap.add_argument("--no-assay-details", action="store_true",
                    help="do not fetch assay summaries (the assay_source_*, assay_method, "
                         "assay_targets and assay_n_* columns stay empty); this is the slowest "
                         "step, about 1 min per 1000 assays")
    args = ap.parse_args()

    queries = read_queries(args.smiles, args.input)
    if not queries:
        ap.error("no input: give SMILES as argument(s) or a file with -i")

    annotator = Annotator()
    forms_cache: Dict[str, List[Dict[str, Any]]] = {}
    act_cache: Dict[int, List[Dict[str, Any]]] = {}
    rows: List[Dict[str, Any]] = []
    failed: List[str] = []

    for qid, smi in queries:
        try:
            q = Query(smi)
        except ValueError as e:
            print(f"[{qid}] WARNING: {e}, skipped: {smi}", file=sys.stderr)
            continue
        try:
            rows.extend(process_query(qid, smi, q, args.mixtures, not args.no_assay_details,
                                      annotator, forms_cache, act_cache))
        except Exception as e:  # a failure of one compound must not stop the others
            print(f"[{qid}] ERROR: {e}, skipped: {smi}", file=sys.stderr)
            failed.append(qid)

    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    for col in INT_COLUMNS:  # missing values would turn integers into floats
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    # tabs/newlines inside free-text fields would break the TSV layout
    text_cols = df.select_dtypes(include="object").columns
    df[text_cols] = df[text_cols].replace(r"[\t\r\n]+", " ", regex=True)
    df.to_csv(args.output, sep="\t", index=False)
    print(f"Saved {len(df)} rows to {args.output}", file=sys.stderr)
    if failed:
        print(f"FAILED {len(failed)} of {len(queries)} queries (not in the output): "
              f"{', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
