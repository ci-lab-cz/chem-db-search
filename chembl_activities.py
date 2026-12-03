#!/usr/bin/env python3
"""Find all ChEMBL forms of the input molecule(s) and export their activity data.

For every input SMILES the script collects all related ChEMBL molecules
(exact match, parent, stereoisomers, isotopologues, tautomers and the salts of
all of them) and writes a TSV file with one row per activity record, annotated
with the assay, the target and its protein classification. Forms without any
activity are kept as a single row with empty activity columns.

The form columns (form_type, form_std_smiles, form_group_key, ...) are produced by
mol_forms.py and are the same as in the output of pubchem_activities.py:
form_group_key identifies the forms whose activities can be aggregated.
assay_src_assay_id is the id of the assay in its source, e.g. the PubChem AID for
the assays taken from PubChem BioAssay (src_id 7).

Examples:
    python chembl_activities.py "CNC[C@H](O)c1ccc(O)c(O)c1" -o epinephrine.tsv
    python chembl_activities.py -i 1.smi -o out.tsv
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests

from mol_forms import FORM_COLUMNS, FORM_INT_COLUMNS, Query, classify, describe, form_rank

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
REQUEST_DELAY_SEC = 0.22
BATCH_SIZE = 50  # number of ids per "__in" query
SEP = " | "  # separator for multi-valued cells (e.g. protein complexes)

session = requests.Session()
session.headers.update({"Accept": "application/json", "User-Agent": "chembl-activities/1.0"})

# activity record field -> output column
ACTIVITY_FIELDS = {
    "activity_id": "activity_id",
    "standard_type": "standard_type",
    "standard_relation": "standard_relation",
    "standard_value": "standard_value",
    "standard_units": "standard_units",
    "standard_upper_value": "standard_upper_value",
    "standard_text_value": "standard_text_value",
    "pchembl_value": "pchembl_value",
    "type": "published_type",
    "relation": "published_relation",
    "value": "published_value",
    "units": "published_units",
    "activity_comment": "activity_comment",
    "data_validity_comment": "data_validity_comment",
    "potential_duplicate": "potential_duplicate",
    "action_type": "action_type",
    "assay_chembl_id": "assay_chembl_id",
    "assay_type": "assay_type",
    "assay_description": "assay_description",
    "assay_variant_accession": "assay_variant_accession",
    "assay_variant_mutation": "assay_variant_mutation",
    "bao_format": "bao_format",
    "bao_label": "bao_label",
    "document_chembl_id": "document_chembl_id",
    "document_journal": "document_journal",
    "document_year": "document_year",
    "src_id": "src_id",
    "target_chembl_id": "target_chembl_id",
}

TARGET_COLUMNS = [
    "target_pref_name", "target_type", "target_organism", "target_tax_id",
    "target_n_components", "target_accessions", "target_gene_symbols",
    "target_component_descriptions", "target_component_types",
    "protein_class_ids", "protein_class_names", "protein_class_paths",
] + [f"protein_class_l{k}" for k in range(1, 7)]

# assay record field -> output column
ASSAY_FIELDS = {
    "src_assay_id": "assay_src_assay_id",
    "assay_type_description": "assay_type_description",
    "assay_test_type": "assay_test_type",
    "assay_category": "assay_category",
    "assay_organism": "assay_organism",
    "assay_tax_id": "assay_tax_id",
    "assay_strain": "assay_strain",
    "assay_tissue": "assay_tissue",
    "tissue_chembl_id": "assay_tissue_chembl_id",
    "assay_cell_type": "assay_cell_type",
    "cell_chembl_id": "assay_cell_chembl_id",
    "assay_subcellular_fraction": "assay_subcellular_fraction",
    "confidence_score": "confidence_score",
    "confidence_description": "confidence_description",
    "relationship_type": "relationship_type",
    "relationship_description": "relationship_description",
}
ASSAY_COLUMNS = list(ASSAY_FIELDS.values()) + ["assay_parameters"]

OUTPUT_COLUMNS = FORM_COLUMNS + list(ACTIVITY_FIELDS.values()) + ASSAY_COLUMNS + TARGET_COLUMNS


# ----------------------------------------------------------------------------
# HTTP helpers
# ----------------------------------------------------------------------------

def get_json(url: str, params: Optional[Dict[str, Any]] = None,
             max_retries: int = 5, timeout: int = 60) -> Optional[Dict[str, Any]]:
    """GET returning parsed JSON; None for 400/404; raises if the request keeps failing."""
    last_err = ""
    for attempt in range(max_retries):
        try:
            time.sleep(REQUEST_DELAY_SEC)
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (400, 404):
                return None
            last_err = f"HTTP {resp.status_code}"
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else min(30.0, 1.5 * 2 ** attempt)
        except (requests.RequestException, ValueError) as e:
            last_err = repr(e)
            wait = min(30.0, 1.5 * 2 ** attempt)
        time.sleep(wait)
    # do not silently return incomplete data
    raise RuntimeError(f"Request failed after {max_retries} attempts ({last_err}): {url} {params}")


def fetch_pages(endpoint: str, result_key: str, params: Optional[Dict[str, Any]] = None,
                limit: int = 1000) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    q = dict(params or {})
    q.update({"format": "json", "limit": limit, "offset": 0})
    while True:
        data = get_json(f"{CHEMBL_BASE}/{endpoint}", params=q)
        batch = (data or {}).get(result_key) or []
        items.extend(batch)
        if not batch or not (data.get("page_meta") or {}).get("next"):
            break
        q["offset"] += len(batch)
    return items


def fetch_by_ids(endpoint: str, result_key: str, field: str, ids: Iterable[Any],
                 extra: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    ids = sorted(set(ids), key=str)
    items: List[Dict[str, Any]] = []
    for i in range(0, len(ids), BATCH_SIZE):
        params = dict(extra or {})
        params[f"{field}__in"] = ",".join(str(x) for x in ids[i:i + BATCH_SIZE])
        items.extend(fetch_pages(endpoint, result_key, params))
    return items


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
# ChEMBL: forms of a molecule
# ----------------------------------------------------------------------------

def collect_forms(q: Query) -> List[Dict[str, Any]]:
    """All ChEMBL molecules related to the query: those with the connectivity of the
    query, of its parent or of one of its tautomers (exact match, stereoisomers,
    isotopologues) plus every salt / parent form sharing a parent with them."""
    blocks = list(dict.fromkeys([q.block, q.inchikey[:14]] + list(q.tautomer_keys)))
    matched: Dict[str, Dict[str, Any]] = {}
    parent_ids, extra_ids = set(), set()

    for block in blocks:
        for m in fetch_pages("molecule", "molecules",
                             {"molecule_structures__standard_inchi_key__startswith": block}):
            matched[m["molecule_chembl_id"]] = m
            hier = m.get("molecule_hierarchy") or {}
            if hier.get("parent_chembl_id"):
                parent_ids.add(hier["parent_chembl_id"])
            if hier.get("active_chembl_id"):
                extra_ids.add(hier["active_chembl_id"])

    if parent_ids:
        for m in fetch_by_ids("molecule", "molecules", "molecule_hierarchy__parent_chembl_id", parent_ids):
            matched[m["molecule_chembl_id"]] = m
    missing = (parent_ids | extra_ids) - set(matched)
    if missing:
        for m in fetch_by_ids("molecule", "molecules", "molecule_chembl_id", missing):
            matched[m["molecule_chembl_id"]] = m

    forms = []
    for mid, m in matched.items():
        structs = m.get("molecule_structures") or {}
        smiles = structs.get("canonical_smiles")
        c = classify(q, smiles, structs.get("standard_inchi_key"))
        forms.append({
            "form_id": mid,
            # not related by structure: e.g. the active form of a prodrug
            "form_type": c["form_type"] or "related",
            "form_parent_id": (m.get("molecule_hierarchy") or {}).get("parent_chembl_id"),
            "form_name": m.get("pref_name"),
            "form_inchikey": structs.get("standard_inchi_key"),
            "form_smiles": smiles,
            "form_std_smiles": c["form_std_smiles"],
            "form_group_key": c["form_group_key"],
            "form_family_key": c["form_family_key"],
            **describe(smiles),
        })
    forms.sort(key=lambda f: (form_rank(f["form_type"]), int(f["form_id"][6:])))
    return forms


# ----------------------------------------------------------------------------
# ChEMBL: target annotation
# ----------------------------------------------------------------------------

class TargetAnnotator:
    """Fetches and caches target, component and protein classification data."""

    def __init__(self) -> None:
        self.pclass: Dict[int, Dict[str, Any]] = {}
        self.targets: Dict[str, Dict[str, Any]] = {}
        self.component_classes: Dict[int, List[int]] = {}
        self.rows: Dict[str, Dict[str, Any]] = {}

    def class_path(self, pc_id: int) -> List[str]:
        """Names from the top level (L1) down to the given class."""
        chain, seen, curr = [], set(), pc_id
        while curr is not None and curr not in seen and curr in self.pclass:
            seen.add(curr)
            node = self.pclass[curr]
            if node.get("class_level", 0) != 0:  # skip the artificial root
                chain.append(node.get("pref_name"))
            curr = node.get("parent_id")
        return chain[::-1]

    def load(self, target_ids: Iterable[str]) -> None:
        ids = {t for t in target_ids if t}
        new_ids = ids - set(self.targets)
        if not self.pclass:
            self.pclass = {pc["protein_class_id"]: pc
                           for pc in fetch_pages("protein_classification", "protein_classifications")}
        if new_ids:
            for t in fetch_by_ids("target", "targets", "target_chembl_id", new_ids):
                self.targets[t["target_chembl_id"]] = t

        # protein classification is attached to target components, not to targets;
        # all the requested targets are checked, as an earlier call may have failed half-way
        comp_ids = {c["component_id"]
                    for tid in ids
                    for c in (self.targets.get(tid, {}).get("target_components") or [])
                    if c.get("component_id") is not None} - set(self.component_classes)
        if comp_ids:
            for c in fetch_by_ids("target_component", "target_components", "component_id", comp_ids,
                                  extra={"only": "component_id,protein_classifications"}):
                self.component_classes[c["component_id"]] = [
                    pc["protein_classification_id"] for pc in c.get("protein_classifications") or []]

    def annotate(self, tid: Optional[str]) -> Dict[str, Any]:
        if tid in self.rows:
            return self.rows[tid]
        row: Dict[str, Any] = {c: None for c in TARGET_COLUMNS}
        t = self.targets.get(tid)
        if t:
            comps = t.get("target_components") or []
            pc_ids = [pc for c in comps for pc in self.component_classes.get(c.get("component_id"), [])]
            pc_ids = list(dict.fromkeys(pc_ids))
            paths = [self.class_path(pc) for pc in pc_ids]
            row.update({
                "target_pref_name": t.get("pref_name"),
                "target_type": t.get("target_type"),
                "target_organism": t.get("organism"),
                "target_tax_id": t.get("tax_id"),
                "target_n_components": len(comps),
                "target_accessions": join_unique(c.get("accession") for c in comps),
                "target_gene_symbols": join_unique(
                    s.get("component_synonym")
                    for c in comps for s in c.get("target_component_synonyms") or []
                    if s.get("syn_type") == "GENE_SYMBOL"),
                "target_component_descriptions": join_unique(c.get("component_description") for c in comps),
                "target_component_types": join_unique(c.get("component_type") for c in comps),
                "protein_class_ids": join_unique(pc_ids),
                "protein_class_names": join_unique(self.pclass.get(pc, {}).get("pref_name") for pc in pc_ids),
                "protein_class_paths": join_unique(" > ".join(p) for p in paths),
            })
            for k in range(1, 7):
                row[f"protein_class_l{k}"] = join_unique(p[k - 1] for p in paths if len(p) >= k)
        self.rows[tid] = row
        return row


def assay_row(assay: Dict[str, Any]) -> Dict[str, Any]:
    row = {col: assay.get(field) for field, col in ASSAY_FIELDS.items()}
    params = []
    for p in assay.get("assay_parameters") or []:
        value = p.get("standard_value")
        if value is None:
            value = p.get("standard_text_value")
        params.append(" ".join(str(x) for x in (
            f"{p.get('standard_type') or p.get('type')}:", p.get("standard_relation"), value,
            p.get("standard_units")) if x is not None))
    row["assay_parameters"] = join_unique(params)
    return row


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def process_query(qid: str, smi: str, q: Query, annotator: TargetAnnotator,
                  forms_cache: Dict[str, List[Dict[str, Any]]],
                  act_cache: Dict[str, List[Dict[str, Any]]],
                  assay_cache: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Output rows of one query. The caches are updated only with complete data, so
    a failure here does not affect the queries processed later."""
    if q.inchikey not in forms_cache:
        forms_cache[q.inchikey] = collect_forms(q)
    forms = forms_cache[q.inchikey]
    print(f"[{qid}] {smi}: {len(forms)} ChEMBL form(s)", file=sys.stderr)

    new_ids = [f["form_id"] for f in forms if f["form_id"] not in act_cache]
    if new_ids:
        fetched: Dict[str, List[Dict[str, Any]]] = {mid: [] for mid in new_ids}
        for a in fetch_by_ids("activity", "activities", "molecule_chembl_id", new_ids):
            fetched[a["molecule_chembl_id"]].append(a)
        act_cache.update(fetched)
    annotator.load(a.get("target_chembl_id") for f in forms for a in act_cache[f["form_id"]])
    new_assays = {a["assay_chembl_id"] for f in forms for a in act_cache[f["form_id"]]
                  if a.get("assay_chembl_id")} - set(assay_cache)
    for assay in fetch_by_ids("assay", "assays", "assay_chembl_id", new_assays):
        assay_cache[assay["assay_chembl_id"]] = assay_row(assay)

    rows: List[Dict[str, Any]] = []
    for f in forms:
        base = {"query_id": qid, "query_smiles": smi, **q.columns(), **f}
        acts = sorted(act_cache[f["form_id"]], key=lambda a: a["activity_id"])
        print(f"[{qid}]   {f['form_id']} ({f['form_type']}): {len(acts)} activities", file=sys.stderr)
        if not acts:
            rows.append(base)
        for a in acts:
            row = dict(base)
            row.update({col: a.get(field) for field, col in ACTIVITY_FIELDS.items()})
            row.update(assay_cache.get(a.get("assay_chembl_id"), {}))
            row.update(annotator.annotate(a.get("target_chembl_id")))
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("smiles", nargs="*", help="input SMILES (one or more; quote them in the shell)")
    ap.add_argument("-i", "--input", type=Path,
                    help="text file with SMILES, one per line, optional id in the second column")
    ap.add_argument("-o", "--output", type=Path, default=Path("chembl_activities.tsv"),
                    help="output TSV file (default: %(default)s)")
    args = ap.parse_args()

    queries = read_queries(args.smiles, args.input)
    if not queries:
        ap.error("no input: give SMILES as argument(s) or a file with -i")

    annotator = TargetAnnotator()
    forms_cache: Dict[str, List[Dict[str, Any]]] = {}
    act_cache: Dict[str, List[Dict[str, Any]]] = {}
    assay_cache: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    failed: List[str] = []

    for qid, smi in queries:
        try:
            q = Query(smi)
        except ValueError as e:
            print(f"[{qid}] WARNING: {e}, skipped: {smi}", file=sys.stderr)
            continue
        try:
            rows.extend(process_query(qid, smi, q, annotator, forms_cache, act_cache, assay_cache))
        except Exception as e:  # a failure of one compound must not stop the others
            print(f"[{qid}] ERROR: {e}, skipped: {smi}", file=sys.stderr)
            failed.append(qid)

    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    for col in FORM_INT_COLUMNS:  # missing values would turn integers into floats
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
