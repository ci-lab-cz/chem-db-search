#!/usr/bin/env python3
"""Build activity profiles (compound group x protein target) from the outputs of
chembl_activities.py and pubchem_activities.py.

Steps:
  1. Prefilter. ChEMBL: single-protein targets, confidence score >= 8, binding /
     functional assays, no data validity comments, potential duplicates, variants or
     records taken from PubChem BioAssay (src_id 7). PubChem: no records deposited by
     ChEMBL, no summary assays, no records without a protein target or an outcome.
     Mixtures and unrelated forms are dropped, counter-screens are flagged and dropped.
  2. Every record is turned into a bound on pAct (-log10 of the molar potency):
       exact         IC50 = 100 nM            pAct = 7
       censored      IC50 > 10 uM             pAct < 5
                     IC50 < 1 nM              pAct > 9
       single_point  < 50 % at 10 uM          pAct < 5
                     >= 50 % at 1 uM          pAct > 6
       label         active / inactive / inconclusive without a usable value
     A bound is compared with the threshold T of the target: active if pAct >= T,
     inactive if pAct < T, uninformative if the bound does not tell (e.g. pAct < 7
     for T = 6). PubChem values are used for the active records only: the potency
     reported for an inactive record is not meaningful.
  3. Targets are identified by UniProt accession (PubChem accessions and gene ids are
     mapped with the UniProt ID mapping service) and annotated with the ChEMBL protein
     classification. Different species are different targets.
  4. Every assay gets a mode: binding, positive (agonist / activator), negative
     (antagonist / inhibitor) or unknown.
  5. Records are aggregated per query, compound group (form_group_key), target and
     mode: first within an assay, then across the assays. A group is active if at
     least one assay is active and the active assays are at least --min-active-fraction
     of the informative ones; inactive if there are informative assays otherwise.
     The mode "any" pools the modes; the inactive assays of the positive mode are not
     counted against the actives of the negative mode and vice versa.

Two profiles are made: "quant" uses the exact, censored and single-point records,
"all" uses the outcome labels as well.

Stereo roll-up. The groups keep the stereo forms apart, so the *_label columns are
what was measured for that form. The *_inferred columns add what follows from the
other stereo forms of the same structure (see stereo_rollup), with the reason in
*_evidence, and the rows with stereo = "family" aggregate all the stereo forms.

Outputs: <prefix>_records.tsv (all the records with the bounds, the calls and the
reason why a record was dropped) and <prefix>_profile.tsv.

Example:
    python activity_profile.py --chembl chembl.tsv --pubchem pubchem.tsv -o epinephrine
"""

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from rdkit import Chem

from mol_forms import main_component, standardize

UNIPROT_API = "https://rest.uniprot.org/idmapping"
UNIPROT_FIELDS = "accession,reviewed,gene_primary,organism_id,protein_name"
UNIPROT_BATCH = 2000

UNIT_TO_M = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "µM": 1e-6, "μM": 1e-6, "nM": 1e-9, "pM": 1e-12}
POTENCY_TYPES = {"IC50", "EC50", "AC50", "XC50", "Ki", "Kd", "Kb", "KA", "Ka", "Potency"}
QUANT_TIERS = ("exact", "censored", "single_point")
MODES = ["binding", "positive", "negative", "unknown"]
BAD_FORM_TAGS = {"mixture", "related", "unclassified"}

RE_UNIPROT = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
RE_REFSEQ = re.compile(r"^[A-Z]P_\d+")
RE_PDB = re.compile(r"^(\d[A-Za-z0-9]{3})_\w+$")
RE_CONC = re.compile(r"(?:\bat|@)\s*(\d+(?:\.\d+)?)\s*(nM|uM|µM|μM|mM|pM|M)\b")
RE_CONC_M = re.compile(r"concentration:\s*(\d+(?:\.\d+)?(?:e-?\d+)?)\b", re.I)
RE_INACTIVE = re.compile(r"\b(not active|inactive|not an inhibitor|no activity)\b", re.I)
RE_INCONCLUSIVE = re.compile(r"\binconclusive\b", re.I)
RE_ACTIVE = re.compile(r"\bactive\b", re.I)
RE_NEG = re.compile(r"antagonis|inhib|blocker|negative allosteric|\bnam\b")
RE_POS = re.compile(r"(?<!ant)agonis|activat|potentiat|positive allosteric|\bpam\b|stimulat|inducer|%max")
RE_BIND = re.compile(r"binding|displacement|radioligand|affinity")
RE_PCT_NEG = re.compile(r"inhib", re.I)
RE_PCT_POS = re.compile(r"%max|activation|stimulation|efficacy|intrinsic activity", re.I)
# assays which report an artefact or an auxiliary readout rather than the target activity
RE_COUNTER = re.compile(r"counter[- ]?screen|autofluorescen|auto-fluorescen|cytotox|viability|"
                        r"luciferase inhib|inhibitors of (?:firefly |renilla )?luciferase|"
                        r"_ch[12]\b", re.I)
RE_COUNTER_TARGET = re.compile(r"luciferase|luciferin|green fluorescent protein", re.I)

RECORD_COLUMNS = [
    "source", "record_id", "query_id", "form_id", "form_type", "form_group_key", "form_family_key",
    "is_query_group", "assay_id", "assay_text", "target_id", "target_source_id", "target_name",
    "target_gene", "target_tax_id", "target_organism", "protein_class", "mode", "activity_type",
    "relation", "value_M", "tier", "pact_low", "pact_high", "label", "threshold", "quant_call",
    "all_call", "drop_reason",
]


# ----------------------------------------------------------------------------
# Record normalisation
# ----------------------------------------------------------------------------

def text_of(*values: Any) -> str:
    return " ".join(str(v) for v in values if isinstance(v, str))


def label_from_text(text: str) -> Optional[str]:
    if RE_INACTIVE.search(text):
        return "inactive"
    if RE_INCONCLUSIVE.search(text):
        return "inconclusive"
    if RE_ACTIVE.search(text):
        return "active"
    return None


def parse_conc(text: str) -> Optional[float]:
    """Test concentration (M) mentioned in a text; None if absent or ambiguous."""
    found = {float(v) * UNIT_TO_M[u] for v, u in RE_CONC.findall(text)}
    found |= {float(v) for v in RE_CONC_M.findall(text)}
    found = {round(-np.log10(c), 3) for c in found if c > 0}
    return 10 ** -found.pop() if len(found) == 1 else None


def pact(conc_m: float) -> float:
    return float(-np.log10(conc_m))


def bound(rec: Dict[str, Any], p: float, relation: Optional[str], tier: str) -> None:
    """Store pAct with its relation; the relation refers to the concentration."""
    rec["tier"] = tier
    if relation in (">", ">="):
        rec["pact_high"] = p
    elif relation in ("<", "<="):
        rec["pact_low"] = p
    else:
        rec["pact_low"] = rec["pact_high"] = p


def text_mode(text: str) -> Optional[str]:
    text = text.lower().replace("inverse agonis", "inverse antagonis")
    neg, pos = bool(RE_NEG.search(text)), bool(RE_POS.search(text))
    if neg != pos:
        return "negative" if neg else "positive"
    return None if not neg else "unknown"  # both directions mentioned


def chembl_mode(r: Any, text: str) -> str:
    action = str(r.action_type)
    if "POSITIVE MODULATOR" in action:
        return "positive"
    if "NEGATIVE MODULATOR" in action:
        return "negative"
    if r.standard_type in ("KA", "Ka"):
        return "positive"  # activation constant
    is_binding = bool(RE_BIND.search(text.lower()))
    if r.assay_type == "B" and is_binding:
        return "binding"  # e.g. inhibition of radioligand binding
    mode = text_mode(text)
    if mode:
        return mode
    if is_binding or r.standard_type in ("Ki", "Kd"):
        return "binding"
    if r.standard_type == "EC50":
        return "positive"
    if r.standard_type == "IC50" and r.assay_type == "F":
        return "negative"
    return "unknown"


def pubchem_mode(r: Any) -> str:
    mode = text_mode(str(r.assay_name))
    if mode:
        return mode
    name = str(r.activity_name).upper()
    if RE_BIND.search(str(r.assay_name).lower()) or name in ("KI", "KD"):
        return "binding"
    return {"EC50": "positive", "IC50": "negative"}.get(name, "unknown")


def bad_form(form_type: Any) -> bool:
    return not isinstance(form_type, str) or bool(BAD_FORM_TAGS & set(form_type.split("_")))


def new_record(source: str, r: Any) -> Dict[str, Any]:
    return {"source": source, "query_id": r.query_id, "form_id": r.form_id, "form_type": r.form_type,
            "form_group_key": r.form_group_key, "form_family_key": r.form_family_key,
            "is_query_group": r.form_group_key == r.query_group_key,
            "tier": None, "pact_low": np.nan, "pact_high": np.nan, "label": None, "drop_reason": None}


def chembl_records(df: pd.DataFrame, min_confidence: int, pct_cutoff: float) -> List[Dict[str, Any]]:
    records = []
    for r in df[df["activity_id"].notna()].itertuples(index=False):
        rec = new_record("ChEMBL", r)
        comment = text_of(r.activity_comment, r.standard_text_value)
        text = text_of(r.assay_description, r.assay_parameters)
        rec.update({
            "record_id": int(r.activity_id), "assay_id": r.assay_chembl_id, "assay_text": r.assay_description,
            "target_id": r.target_accessions, "target_source_id": r.target_chembl_id,
            "target_name": r.target_pref_name, "target_tax_id": r.target_tax_id,
            "target_organism": r.target_organism, "activity_type": r.standard_type,
            "relation": r.standard_relation if isinstance(r.standard_relation, str) else None,
            "target_gene": (str(r.target_gene_symbols).split(" | ")[0]
                            if isinstance(r.target_gene_symbols, str) else None),
            "protein_class": r.protein_class_paths if isinstance(r.protein_class_paths, str) else None,
            "mode": chembl_mode(r, text_of(text, comment, r.standard_type)),
        })
        records.append(rec)

        if r.target_type != "SINGLE PROTEIN" or not isinstance(r.target_accessions, str):
            rec["drop_reason"] = "not a single protein target"
        elif not r.confidence_score >= min_confidence:
            rec["drop_reason"] = "low target confidence"
        elif r.assay_type not in ("B", "F"):
            rec["drop_reason"] = "assay type"
        elif r.src_id == 7:
            rec["drop_reason"] = "taken from PubChem"
        elif isinstance(r.data_validity_comment, str):
            rec["drop_reason"] = "data validity comment"
        elif r.potential_duplicate == 1:
            rec["drop_reason"] = "potential duplicate"
        elif isinstance(r.assay_variant_mutation, str) or isinstance(r.assay_variant_accession, str):
            rec["drop_reason"] = "variant"
        elif bad_form(r.form_type):
            rec["drop_reason"] = "form"
        elif RE_COUNTER.search(str(r.assay_description)) or RE_COUNTER_TARGET.search(str(r.target_pref_name)):
            rec["drop_reason"] = "counter-screen"
        if rec["drop_reason"]:
            continue

        label = rec["label"] = label_from_text(comment)
        value, unit = r.standard_value, UNIT_TO_M.get(r.standard_units)
        has_value = pd.notna(value) and value > 0
        if r.standard_type in POTENCY_TYPES:
            if has_value and unit and not (label in ("inactive", "inconclusive") and rec["relation"] is None):
                rec["value_M"] = value * unit
                bound(rec, pact(value * unit), rec["relation"], "exact" if rec["relation"] in (None, "=", "~")
                      else "censored")
            elif pd.notna(r.pchembl_value) and label is None:
                bound(rec, float(r.pchembl_value), rec["relation"], "exact")
            elif label == "inactive" and not has_value and parse_conc(comment):
                # e.g. "Inhibition < 50% @ 10 uM and thus dose-response curve not measured"
                bound(rec, pact(parse_conc(comment)), ">", "single_point")
        elif r.standard_units == "%" and pd.notna(value) and (
                RE_PCT_NEG.search(str(r.standard_type)) or RE_PCT_POS.search(str(r.standard_type))):
            conc = parse_conc(text)
            if conc:
                rec["value_M"] = conc
                bound(rec, pact(conc), "<" if value >= pct_cutoff else ">", "single_point")
        if rec["tier"] is None:
            if label:
                rec["tier"] = "label"
            else:
                rec["drop_reason"] = "no usable value"
    return records


def pubchem_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = []
    for i, r in enumerate(df[df["aid"].notna()].itertuples(index=False)):
        rec = new_record("PubChem", r)
        rec.update({
            "record_id": f"{int(r.aid)}:{int(r.sid) if pd.notna(r.sid) else ''}:{i}",
            "assay_id": f"AID{int(r.aid)}", "assay_text": r.assay_name,
            "target_source_id": r.target_accession if isinstance(r.target_accession, str) else None,
            "target_name": r.target_name, "target_tax_id": r.target_tax_id,
            # "Homo sapiens (human)" -> "Homo sapiens", as in ChEMBL
            "target_organism": (re.sub(r"\s*\([^()]*\)$", "", r.target_organism)
                                if isinstance(r.target_organism, str) else None),
            "target_gene": r.target_gene_symbol,
            "target_gene_id": r.target_gene_id, "activity_type": r.activity_name,
            "mode": pubchem_mode(r),
        })
        records.append(rec)

        outcome = r.activity_outcome
        if r.assay_source_name == "ChEMBL":
            rec["drop_reason"] = "taken from ChEMBL"
        elif rec["target_source_id"] is None:
            rec["drop_reason"] = "no protein target"
        elif r.assay_type == "Summary":
            rec["drop_reason"] = "summary assay"
        elif outcome not in ("Active", "Probe", "Inactive", "Inconclusive"):
            rec["drop_reason"] = "no outcome"
        elif bad_form(r.form_type):
            rec["drop_reason"] = "form"
        elif RE_COUNTER.search(str(r.assay_name)) or RE_COUNTER_TARGET.search(str(r.target_name)):
            rec["drop_reason"] = "counter-screen"
        if rec["drop_reason"]:
            continue

        rec["label"] = "active" if outcome == "Probe" else outcome.lower()
        value = r.activity_value_uM
        if rec["label"] == "active" and pd.notna(value) and value > 0:
            rec["value_M"] = value * 1e-6
            bound(rec, pact(value * 1e-6), "=", "exact")
        else:
            rec["tier"] = "label"
    return records


# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------

class Cache:
    """JSON file with the results of the web lookups."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self.data: Dict[str, Any] = {}
        if path and path.exists():
            self.data = json.loads(path.read_text())

    def save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps(self.data, indent=0, sort_keys=True))


def uniprot_map(db: str, ids: Iterable[str], cache: Cache) -> Dict[str, List[List[Any]]]:
    """Map identifiers to UniProtKB: id -> [[accession, reviewed, gene, tax id, name], ...]."""
    ids = sorted(set(ids))
    new = [x for x in ids if f"{db}:{x}" not in cache.data]
    for i in range(0, len(new), UNIPROT_BATCH):
        batch = new[i:i + UNIPROT_BATCH]
        resp = requests.post(f"{UNIPROT_API}/run", data={"from": db, "to": "UniProtKB",
                                                         "ids": ",".join(batch)}, timeout=120)
        resp.raise_for_status()
        job = resp.json()["jobId"]
        for _ in range(600):
            status = requests.get(f"{UNIPROT_API}/status/{job}", timeout=120, allow_redirects=False)
            if status.status_code == 303 or "results" in status.json() or \
                    status.json().get("jobStatus") == "FINISHED":
                break
            if status.json().get("jobStatus") not in ("NEW", "RUNNING", "QUEUED"):
                raise RuntimeError(f"UniProt ID mapping failed: {status.text[:300]}")
            time.sleep(2)
        else:
            raise RuntimeError("UniProt ID mapping timed out")
        res = requests.get(f"{UNIPROT_API}/uniprotkb/results/stream/{job}",
                           params={"format": "tsv", "fields": UNIPROT_FIELDS}, timeout=300)
        res.raise_for_status()
        hits: Dict[str, List[List[Any]]] = {x: [] for x in batch}
        if res.text.strip():
            table = pd.read_csv(io.StringIO(res.text), sep="\t", dtype=str).fillna("")
            for row in table.itertuples(index=False):
                hits.setdefault(row[0], []).append(
                    [row[1], row[2] == "reviewed", row[3], row[4], row[5].split(" (")[0]])
        for x, h in hits.items():
            cache.data[f"{db}:{x}"] = h
        cache.save()
    return {x: cache.data.get(f"{db}:{x}", []) for x in ids}


def map_pubchem_targets(rec: pd.DataFrame, cache: Cache, offline: bool) -> pd.DataFrame:
    """Set target_id (UniProt accession where possible), gene and name of the PubChem records."""
    pub = (rec["source"] == "PubChem") & rec["target_source_id"].notna() & rec["drop_reason"].isna()
    targets = rec.loc[pub, ["target_source_id", "target_gene_id", "target_tax_id"]].drop_duplicates(
        "target_source_id")
    accs = targets["target_source_id"].tolist()
    by_acc: Dict[str, List[List[Any]]] = {}
    by_gene: Dict[str, List[List[Any]]] = {}
    if not offline:
        groups = {"RefSeq_Protein": [], "PDB": [], "EMBL-GenBank-DDBJ_CDS": []}
        pdb_ids = {}
        for a in accs:
            if RE_UNIPROT.match(a):
                continue
            if RE_PDB.match(a):
                pdb_ids[a] = RE_PDB.match(a).group(1).upper()
                groups["PDB"].append(pdb_ids[a])
            else:
                groups["RefSeq_Protein" if RE_REFSEQ.match(a) else "EMBL-GenBank-DDBJ_CDS"].append(a)
        for db, ids in groups.items():
            if ids:
                print(f"UniProt ID mapping: {len(set(ids))} {db} id(s)", file=sys.stderr)
                for x, hits in uniprot_map(db, ids, cache).items():
                    by_acc[x] = hits
        for a, pdb in pdb_ids.items():
            # a PDB entry may hold several proteins: only the gene can tell which chain it is
            by_acc[a] = by_acc.get(pdb, []) if len({h[0] for h in by_acc.get(pdb, [])}) == 1 else []
        gene_ids = sorted({str(int(g)) for g in targets["target_gene_id"].dropna()})
        if gene_ids:
            print(f"UniProt ID mapping: {len(gene_ids)} gene id(s)", file=sys.stderr)
            by_gene = uniprot_map("GeneID", gene_ids, cache)

    chosen: Dict[str, Tuple[str, Optional[str], Optional[str]]] = {}
    for t in targets.itertuples(index=False):
        acc, tax = t.target_source_id, str(int(t.target_tax_id)) if pd.notna(t.target_tax_id) else ""
        if RE_UNIPROT.match(acc):
            chosen[acc] = (acc, None, None)
            continue
        gene_hits = by_gene.get(str(int(t.target_gene_id)), []) if pd.notna(t.target_gene_id) else []
        # prefer a reviewed entry of the same species; the protein accession wins a tie
        cands = [(h[1], h[3] == tax or not tax, src, h) for src, hits in ((1, by_acc.get(acc, [])), (0, gene_hits))
                 for h in hits]
        if cands:
            best = max(cands, key=lambda c: c[:3])[3]
            chosen[acc] = (best[0], best[2] or None, best[4] or None)

    ids = rec.loc[pub, "target_source_id"].map(lambda a: chosen.get(a, (None,))[0])
    genes = rec.loc[pub, "target_source_id"].map(lambda a: chosen.get(a, (None, None))[1])
    rec.loc[pub, "target_id"] = ids
    rec.loc[pub, "target_gene"] = genes.where(genes.notna(), rec.loc[pub, "target_gene"])

    # not mapped: use the accession of a ChEMBL / mapped target with the same gene and species
    def gene_key(d: pd.DataFrame) -> pd.Series:
        tax = pd.to_numeric(d["target_tax_id"], errors="coerce").astype("Int64").astype(str)
        return d["target_gene"].astype(str).str.upper() + "|" + tax

    known = rec[rec["target_id"].notna() & rec["target_gene"].notna() & rec["drop_reason"].isna()]
    lookup = dict(zip(gene_key(known), known["target_id"]))
    missing = pub & rec["target_id"].isna()
    has_gene = missing & rec["target_gene"].notna()
    rec.loc[has_gene, "target_id"] = gene_key(rec[has_gene]).map(lookup)
    missing = pub & rec["target_id"].isna()
    rec.loc[missing, "target_id"] = "PUBCHEM:" + rec.loc[missing, "target_source_id"]
    n_all, n_unmapped = rec.loc[pub, "target_source_id"].nunique(), rec.loc[missing, "target_source_id"].nunique()
    print(f"PubChem targets: {n_all - n_unmapped} of {n_all} mapped to UniProt", file=sys.stderr)
    return rec


def annotate_targets(rec: pd.DataFrame, cache: Cache, offline: bool) -> pd.DataFrame:
    """One name / gene / protein class per target; ChEMBL data are preferred."""
    kept = rec[rec["drop_reason"].isna()].sort_values("source")  # ChEMBL first
    classes = kept.dropna(subset=["protein_class"]).drop_duplicates("target_id").set_index("target_id")[
        "protein_class"].to_dict()
    todo = sorted(t for t in set(kept["target_id"]) - set(classes) if RE_UNIPROT.match(str(t)))
    new = [t for t in todo if f"class:{t}" not in cache.data]
    if new and not offline:
        import chembl_activities as chembl
        print(f"ChEMBL protein classification: {len(new)} accession(s)", file=sys.stderr)
        annot = chembl.TargetAnnotator()
        annot.pclass = {pc["protein_class_id"]: pc for pc in
                        chembl.fetch_pages("protein_classification", "protein_classifications")}
        found: Dict[str, List[str]] = {t: [] for t in new}
        for c in chembl.fetch_by_ids("target_component", "target_components", "accession", new,
                                     extra={"only": "accession,protein_classifications"}):
            for pc in c.get("protein_classifications") or []:
                path = " > ".join(annot.class_path(pc["protein_classification_id"]))
                if path and path not in found[c["accession"]]:
                    found[c["accession"]].append(path)
        for t, paths in found.items():
            cache.data[f"class:{t}"] = " | ".join(paths)
        cache.save()
    for t in todo:
        if cache.data.get(f"class:{t}"):
            classes[t] = cache.data[f"class:{t}"]

    for col in ("target_name", "target_gene", "target_organism", "target_tax_id"):
        best = kept.dropna(subset=[col]).drop_duplicates("target_id").set_index("target_id")[col]
        rec[col] = rec["target_id"].map(best).where(rec["drop_reason"].isna(), rec[col])
    rec["protein_class"] = rec["target_id"].map(classes).where(rec["drop_reason"].isna(), rec["protein_class"])
    return rec


def thresholds(protein_class: pd.Series, default: float, by_class: Dict[str, float]) -> pd.Series:
    """Threshold of every record: the most specific protein class with its own threshold wins."""
    by_class = {k.lower(): v for k, v in by_class.items()}

    def one(paths: Any) -> float:
        best: Tuple[int, float] = (-1, default)
        for path in str(paths).split(" | ") if isinstance(paths, str) else []:
            for level, name in enumerate(path.split(" > ")):
                if name.lower() in by_class and level > best[0]:
                    best = (level, by_class[name.lower()])
        return best[1]

    return protein_class.map(one)


# ----------------------------------------------------------------------------
# Calls and aggregation
# ----------------------------------------------------------------------------

def add_calls(rec: pd.DataFrame, inconclusive_as_inactive: bool) -> pd.DataFrame:
    t = rec["threshold"]
    quant = rec["tier"].isin(QUANT_TIERS) & rec["drop_reason"].isna()
    call = pd.Series(np.where(rec["pact_low"] >= t, "active",
                              np.where(rec["pact_high"] < t, "inactive", "uninformative")), index=rec.index)
    # "pAct < x" (only the upper bound is known) is inactive for x == T as well
    upper_only = rec["pact_low"].isna() & (rec["pact_high"] <= t)
    call = call.mask(upper_only, "inactive")
    rec["quant_call"] = call.where(quant)

    label = rec["label"].where(rec["drop_reason"].isna())
    if inconclusive_as_inactive:
        label = label.replace("inconclusive", "inactive")
    informative = rec["quant_call"].isin(["active", "inactive"])
    rec["all_call"] = rec["quant_call"].where(informative, label.where(label.notna(), rec["quant_call"]))
    return rec


def decide(n_active: pd.Series, n_inactive: pd.Series, n_other: pd.Series, min_fraction: float) -> pd.Series:
    informative = n_active + n_inactive
    fraction = n_active / informative.where(informative > 0)
    label = np.where((n_active > 0) & (fraction >= min_fraction), "active",
                     np.where(informative > 0, "inactive", np.where(n_other > 0, "inconclusive", None)))
    return pd.Series(label, index=n_active.index)


def aggregate(rec: pd.DataFrame, min_fraction: float) -> pd.DataFrame:
    kept = rec[rec["drop_reason"].isna()].copy()
    kept["exact_pact"] = kept["pact_low"].where(kept["tier"] == "exact")
    group = ["query_id", "form_group_key", "target_id", "mode"]

    # 1. within an assay: replicates, several readouts, several substances / forms
    def assay_call(col: str) -> pd.Series:
        counts = kept.groupby(group + ["assay_id", col], dropna=False).size().unstack(col, fill_value=0)
        counts = counts.reindex(columns=["active", "inactive"], fill_value=0)
        other = kept.groupby(group + ["assay_id"])[col].agg(lambda s: s.notna().sum()) - counts.sum(axis=1)
        return pd.Series(np.where((counts["active"] > 0) & (counts["active"] >= counts["inactive"]), "active",
                                  np.where(counts["inactive"] > 0, "inactive",
                                           np.where(other > 0, "other", None))), index=counts.index)

    assays = kept.groupby(group + ["assay_id"]).agg(
        pact=("exact_pact", "median"), n_records=("record_id", "size"),
        source=("source", "first")).join(assay_call("quant_call").rename("quant")).join(
        assay_call("all_call").rename("all")).reset_index()

    # 2. across the assays
    def summarise(a: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
        g = a.groupby(keys)
        out = g.agg(pact_median=("pact", "median"), pact_max=("pact", "max"),
                    n_assays=("assay_id", "nunique"), n_records=("n_records", "sum"),
                    sources=("source", lambda s: ", ".join(sorted(set(s)))))
        for p in ("quant", "all"):
            for call in ("active", "inactive", "other"):
                out[f"{p}_n_{call}"] = g[p].agg(lambda s, c=call: int((s == c).sum()))
            out[f"{p}_label"] = decide(out[f"{p}_n_active"], out[f"{p}_n_inactive"], out[f"{p}_n_other"],
                                       min_fraction)
        return out.reset_index()

    per_mode = summarise(assays, group)
    # any mode: the rule is applied to all the assays and to the assays without the positive /
    # without the negative mode, so that the inactive results of the agonist assays do not
    # contradict an antagonist (and vice versa) but all the others do
    any_mode = summarise(assays, group[:3])
    any_mode["mode"] = "any"
    keys = list(zip(*(any_mode[c] for c in group[:3])))
    for exclude in ("positive", "negative"):
        pool = summarise(assays[assays["mode"] != exclude], group[:3]).set_index(group[:3])
        for p in ("quant", "all"):
            active = np.array([pool[f"{p}_label"].get(k) == "active" for k in keys])
            any_mode.loc[active, f"{p}_label"] = "active"
    profile = pd.concat([per_mode, any_mode], ignore_index=True)

    meta_g = kept.groupby(["query_id", "form_group_key"]).agg(
        form_family_key=("form_family_key", "first"), is_query_group=("is_query_group", "first")).reset_index()
    meta_t = kept.drop_duplicates("target_id")[
        ["target_id", "target_name", "target_gene", "target_organism", "target_tax_id", "protein_class",
         "threshold"]]
    profile = profile.merge(meta_g, on=["query_id", "form_group_key"]).merge(meta_t, on="target_id")
    for p in ("quant", "all"):
        profile[f"{p}_conflict"] = (profile[f"{p}_n_active"] > 0) & (profile[f"{p}_n_inactive"] > 0)
    return profile.rename(columns={"quant_n_other": "quant_n_uninformative",
                                   "all_n_other": "all_n_inconclusive"})


PROFILE_COLUMNS = [
    "query_id", "form_group_key", "form_std_smiles", "form_family_key", "is_query_group", "stereo",
    "n_stereocentres", "target_id", "target_gene", "target_name", "target_organism", "target_tax_id", "protein_class",
    "threshold", "mode",
    "quant_label", "quant_inferred", "quant_evidence", "quant_n_active", "quant_n_inactive",
    "quant_n_uninformative", "quant_conflict",
    "all_label", "all_inferred", "all_evidence", "all_n_active", "all_n_inactive", "all_n_inconclusive",
    "all_conflict", "pact_median", "pact_max", "n_assays", "n_records", "sources"]
COUNT_COLUMNS = ["quant_n_active", "quant_n_inactive", "quant_n_uninformative", "all_n_active",
                 "all_n_inactive", "all_n_inconclusive", "n_assays", "n_records"]
STEREO_ORDER = ["defined", "undefined", "partial", "achiral", "unknown", "family"]


# ----------------------------------------------------------------------------
# Stereo roll-up
# ----------------------------------------------------------------------------

def stereo_state(smiles: Any) -> Tuple[str, int]:
    """("achiral" | "defined" | "undefined" | "partial" | "unknown", number of stereo elements)
    of the main component: stereocentres and double bonds which can have a configuration."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return "unknown", 0
    elements = Chem.FindPotentialStereo(main_component(mol))
    n = len(elements)
    n_defined = sum(1 for e in elements if e.specified == Chem.StereoSpecified.Specified)
    if n == 0:
        return "achiral", 0
    return ("defined" if n_defined == n else "undefined" if n_defined == 0 else "partial"), n


def query_std_smiles(smiles: Any) -> Optional[str]:
    """The query as the forms are standardised: main component, neutral, canonical tautomer."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return standardize(main_component(mol))[0] if mol is not None and mol.GetNumAtoms() else None


def flat_smiles(smiles: Any) -> Optional[str]:
    """SMILES without stereo: the structure shared by a family of stereo forms."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def group_table(tables: List[pd.DataFrame]) -> pd.DataFrame:
    """All the compound groups of the input, also those without usable activities, and
    the group of the query itself even if the databases do not have that form."""
    parts = []
    for df in tables:
        ok = df[~df["form_type"].map(bad_form) & df["form_group_key"].notna()]
        parts.append(ok[["query_id", "form_group_key", "form_family_key", "form_std_smiles"]]
                     .rename(columns={"form_std_smiles": "smiles"}))
        q = df[["query_id", "query_group_key", "query_smiles"]].dropna().drop_duplicates("query_id")
        parts.append(pd.DataFrame({"query_id": q["query_id"], "form_group_key": q["query_group_key"],
                                   "form_family_key": q["query_group_key"].str[:14],
                                   "smiles": q["query_smiles"].map(query_std_smiles),
                                   "is_query_group": True}))
    groups = pd.concat(parts, ignore_index=True)
    groups["is_query_group"] = groups["is_query_group"].fillna(False).astype(bool)
    groups = groups.sort_values("is_query_group", ascending=False).drop_duplicates(
        ["query_id", "form_group_key"]).reset_index(drop=True)
    states = groups["smiles"].map(stereo_state)
    groups["stereo"], groups["n_stereocentres"] = states.str[0], states.str[1]
    return groups.rename(columns={"smiles": "form_std_smiles"})


def stereo_rollup(profile: pd.DataFrame, groups: pd.DataFrame, max_centres: int,
                  permissive: bool) -> pd.DataFrame:
    """Add the *_inferred / *_evidence columns.

    A form without stereo is taken as the mixture of the n-centre isomers (for one centre:
    the racemate of two enantiomers), so the potency of an isomer and of the mixture differ
    by up to 0.3 * n log units. For a result which was not measured:
      isomer    mixture inactive, also at the threshold - 0.3 * n     -> inactive
                mixture active                                        -> possibly active
                (at least one isomer is active, it is not known which)
      mixture   an isomer active, also at the threshold + 0.3 * n     -> active
                all the 2^n isomers inactive                          -> inactive
    The inactive inferences are made for n <= max_centres only. A measured result is never
    replaced; the evidence says if the other forms disagree with it or if it is weak
    (one assay with an outcome label only)."""
    for p in ("quant", "all"):
        profile[f"{p}_inferred"] = profile[f"{p}_label"]
        profile[f"{p}_evidence"] = np.where(profile[f"{p}_label"].notna(), "measured", None)
    info = groups.set_index(["query_id", "form_group_key"])
    target_meta = profile.drop_duplicates("target_id").set_index("target_id")[
        ["target_gene", "target_name", "target_organism", "target_tax_id", "protein_class", "threshold"]]
    rows = {(r.query_id, r.form_group_key, r.target_id, r.mode): i for i, r in
            zip(profile.index, profile.itertuples(index=False))}
    updates: Dict[Tuple[int, str], Any] = {}
    new_rows: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    possibly = "active" if permissive else "possibly active"

    for (qid, family), fam in groups[groups["stereo"].isin(["defined", "undefined"])].groupby(
            ["query_id", "form_family_key"]):
        flats = fam.loc[fam["stereo"] == "undefined", "form_group_key"].tolist()
        isomers = fam.loc[fam["stereo"] == "defined", "form_group_key"].tolist()
        n = int(fam["n_stereocentres"].max())
        if len(flats) > 1 or len(flats) + len(isomers) < 2:
            continue
        flat = flats[0] if flats else None
        keys = sorted({k[2:] for k in rows if k[0] == qid and k[1] in set(flats + isomers)})
        for target, mode in keys:
            margin = 0.3 * n
            threshold = target_meta.at[target, "threshold"]

            def get(g: Optional[str], col: str) -> Any:
                i = rows.get((qid, g, target, mode))
                return None if i is None else profile.at[i, col]

            for p in ("quant", "all"):
                label = {g: get(g, f"{p}_label") for g in flats + isomers}
                label = {g: v if isinstance(v, str) else None for g, v in label.items()}

                def weak(g: str) -> bool:
                    return not (get(g, f"{p}_n_inactive") >= 2 or get(g, "quant_n_inactive") >= 1)

                def potency_ok(g: str, low: Optional[float], high: Optional[float]) -> bool:
                    """No exact value of the group contradicts the call with the margin."""
                    best = get(g, "pact_max")
                    if best is None or pd.isna(best):
                        return True
                    return (low is None or best >= low) and (high is None or best < high)

                for g in flats + isomers:
                    own, inferred, evidence = label[g], None, None
                    others = [i for i in isomers if i != g]
                    if g != flat:  # an isomer
                        if own in ("active", "inactive"):
                            notes = []
                            if own == "inactive" and label.get(flat) == "active":
                                notes.append("undefined-stereo form active")
                                if len(isomers) == 2 ** n and all(label[i] == "inactive" for i in isomers):
                                    notes.append("conflict: all isomers inactive")
                            if own == "inactive" and notes and weak(g):
                                notes.append("weak evidence")
                            evidence = "; ".join(["measured"] + notes) if notes else None
                        elif label.get(flat) == "inactive" and n <= max_centres and \
                                potency_ok(flat, None, threshold - margin):
                            inferred, evidence = "inactive", "inferred from undefined-stereo form"
                        elif label.get(flat) == "active":
                            inferred, evidence = possibly, "undefined-stereo form active"
                            if others and len(isomers) == 2 ** n and all(label[i] == "inactive" for i in others):
                                evidence += "; other isomers inactive"
                            elif any(label[i] == "active" for i in others):
                                evidence += "; another isomer active"  # which may explain it alone
                    else:  # the form without stereo
                        active = [i for i in isomers if label[i] == "active"]
                        if own in ("active", "inactive"):
                            if own == "inactive" and active:
                                evidence = "measured; an isomer is active" + ("; weak evidence" if weak(g) else "")
                        elif active:
                            if any(potency_ok(i, threshold + margin, None) for i in active):
                                inferred, evidence = "active", "inferred from isomer"
                            else:
                                inferred, evidence = possibly, "an isomer is active near the threshold"
                        elif len(isomers) == 2 ** n and n <= max_centres and \
                                all(label[i] == "inactive" for i in isomers):
                            inferred, evidence = "inactive", "inferred from isomers"
                    if evidence is None:
                        continue
                    i = rows.get((qid, g, target, mode))
                    if i is None:
                        gi = info.loc[(qid, g)]
                        row = new_rows.setdefault((qid, g, target, mode), {
                            "query_id": qid, "form_group_key": g, "form_family_key": family,
                            "is_query_group": gi["is_query_group"], "target_id": target, "mode": mode,
                            **target_meta.loc[target].to_dict(), **{c: 0 for c in COUNT_COLUMNS},
                            "quant_conflict": False, "all_conflict": False})
                        row[f"{p}_inferred"], row[f"{p}_evidence"] = inferred, evidence
                    else:
                        if inferred is not None:
                            updates[(i, f"{p}_inferred")] = inferred
                        updates[(i, f"{p}_evidence")] = evidence
    for (i, col), value in updates.items():
        profile.at[i, col] = value
    if new_rows:
        profile = pd.concat([profile, pd.DataFrame(list(new_rows.values()))], ignore_index=True)
    return profile


def family_profile(rec: pd.DataFrame, groups: pd.DataFrame, min_fraction: float) -> pd.DataFrame:
    """The profile over all the stereo forms of a structure, for the structures which have
    data for more than one form."""
    kept = rec[rec["drop_reason"].isna()]
    n_groups = kept.groupby(["query_id", "form_family_key"])["form_group_key"].nunique()
    several = set(n_groups[n_groups > 1].index)
    sub = rec[[k in several for k in zip(rec["query_id"], rec["form_family_key"])]].copy()
    if not sub["drop_reason"].isna().any():
        return pd.DataFrame()
    sub["form_group_key"], sub["is_query_group"] = sub["form_family_key"], False
    fam = aggregate(sub, min_fraction)
    centres = groups.groupby(["query_id", "form_family_key"])["n_stereocentres"].max()
    fam["stereo"] = "family"
    smiles = groups.dropna(subset=["form_std_smiles"]).drop_duplicates(["query_id", "form_family_key"]) \
        .set_index(["query_id", "form_family_key"])["form_std_smiles"].map(flat_smiles)
    fam["form_std_smiles"] = [smiles.get(k) for k in zip(fam["query_id"], fam["form_family_key"])]
    fam["n_stereocentres"] = [centres.get(k, 0) for k in zip(fam["query_id"], fam["form_family_key"])]
    for p in ("quant", "all"):
        fam[f"{p}_inferred"] = fam[f"{p}_label"]
        fam[f"{p}_evidence"] = np.where(fam[f"{p}_label"].notna(), "measured", None)
    return fam


def finish_profile(profile: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    info = groups.set_index(["query_id", "form_group_key"])[["stereo", "n_stereocentres", "form_std_smiles"]]
    known = profile["stereo"].notna() if "stereo" in profile else pd.Series(False, index=profile.index)
    joined = profile[["query_id", "form_group_key"]].join(info, on=["query_id", "form_group_key"])
    for col in ("stereo", "n_stereocentres", "form_std_smiles"):
        profile[col] = profile[col].where(known, joined[col]) if col in profile else joined[col]
    profile["mode"] = pd.Categorical(profile["mode"], ["any"] + MODES)
    profile["stereo"] = pd.Categorical(profile["stereo"].fillna("unknown"), STEREO_ORDER)
    profile = profile.sort_values(
        ["query_id", "is_query_group", "stereo", "form_group_key", "target_gene", "target_id", "mode"],
        ascending=[True, False, True, True, True, True, True])
    for col in COUNT_COLUMNS + ["n_stereocentres"]:
        profile[col] = pd.to_numeric(profile[col], errors="coerce").fillna(0).astype(int)
    return profile[PROFILE_COLUMNS]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def missing_queries(tables: List[pd.DataFrame], rec: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Queries of the input files which did not get into the profile, with the reason:
    none of their forms has an activity record or all the records were dropped."""
    queries = pd.concat([t[["query_id", "query_smiles"]] for t in tables]).drop_duplicates("query_id")
    queries = queries[~queries["query_id"].isin(set(profile["query_id"]))]
    by_query = {qid: g for qid, g in rec[rec["query_id"].isin(set(queries["query_id"]))].groupby("query_id")}
    rows = []
    for q in queries.itertuples(index=False):
        g = by_query.get(q.query_id)
        if g is None:
            reason = "no activity records"
        else:
            counts = g["drop_reason"].fillna("no target assigned").value_counts()
            reason = "; ".join(f"{name}: {n}" for name, n in counts.items())
        rows.append({"query_id": q.query_id, "query_smiles": q.query_smiles,
                     "n_records": 0 if g is None else len(g), "reason": reason})
    return pd.DataFrame(rows, columns=["query_id", "query_smiles", "n_records", "reason"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chembl", type=Path, help="output of chembl_activities.py")
    ap.add_argument("--pubchem", type=Path, help="output of pubchem_activities.py")
    ap.add_argument("-o", "--output", default="activity", help="prefix of the output files (default: %(default)s)")
    ap.add_argument("-t", "--threshold", type=float, default=6.0,
                    help="pAct threshold of activity (default: %(default)s, i.e. 1 uM)")
    ap.add_argument("--class-threshold", action="append", default=[], metavar="CLASS=PACT",
                    help="threshold for a ChEMBL protein class of any level, e.g. \"Kinase=7\"; "
                         "can be repeated, the most specific class wins")
    ap.add_argument("--min-active-fraction", type=float, default=0.1,
                    help="a group is active if at least this fraction of the informative assays "
                         "is active (default: %(default)s)")
    ap.add_argument("--single-point-cutoff", type=float, default=50.0,
                    help="%% effect at one concentration counted as active (default: %(default)s)")
    ap.add_argument("--min-confidence", type=int, default=8,
                    help="minimal ChEMBL target confidence score: 9 direct single protein, "
                         "8 homologous single protein (default: %(default)s)")
    ap.add_argument("--inconclusive-as-inactive", action="store_true",
                    help="count the inconclusive records as inactive in the 'all' profile")
    ap.add_argument("--no-stereo-rollup", action="store_true",
                    help="do not infer the results from the other stereo forms and do not add the "
                         "family rows: the *_inferred columns repeat the *_label columns")
    ap.add_argument("--stereo-permissive", action="store_true",
                    help="an untested isomer of an active undefined-stereo form (racemate) is "
                         "'active' instead of 'possibly active' in the *_inferred columns")
    ap.add_argument("--max-stereo-centres", type=int, default=2,
                    help="inactivity is inferred between a mixture and its isomers for structures "
                         "with at most this number of stereo elements (default: %(default)s)")
    ap.add_argument("--offline", action="store_true",
                    help="no web lookups: PubChem targets are matched to ChEMBL by gene symbol and "
                         "species only and get no protein class unless cached")
    ap.add_argument("--cache", type=Path, help="JSON file caching the web lookups "
                                               "(default: <prefix>_target_cache.json)")
    args = ap.parse_args()
    if not args.chembl and not args.pubchem:
        ap.error("give --chembl and / or --pubchem")
    by_class = {}
    for item in args.class_threshold:
        name, _, value = item.rpartition("=")
        try:
            by_class[name.strip()] = float(value)
        except ValueError:
            ap.error(f"cannot read --class-threshold {item!r}")
        if not name.strip():
            ap.error(f"cannot read --class-threshold {item!r}")

    records: List[Dict[str, Any]] = []
    tables: List[pd.DataFrame] = []
    if args.chembl:
        tables.append(pd.read_csv(args.chembl, sep="\t", low_memory=False))
        records += chembl_records(tables[-1], args.min_confidence, args.single_point_cutoff)
    if args.pubchem:
        tables.append(pd.read_csv(args.pubchem, sep="\t", low_memory=False))
        records += pubchem_records(tables[-1])
    groups = group_table(tables)
    rec = pd.DataFrame(records)
    for col in RECORD_COLUMNS + ["target_gene_id"]:  # columns which only one of the sources fills
        if col not in rec:
            rec[col] = np.nan
    rec["target_id"] = rec["target_id"].astype(object)

    cache = Cache(args.cache or Path(f"{args.output}_target_cache.json"))
    rec = map_pubchem_targets(rec, cache, args.offline)
    rec = annotate_targets(rec, cache, args.offline)
    rec["threshold"] = thresholds(rec["protein_class"], args.threshold, by_class)
    unknown = set(by_class) - {n for paths in rec["protein_class"].dropna().unique()
                               for path in paths.split(" | ") for n in path.split(" > ")}
    if unknown:
        print(f"WARNING: no target of the class(es): {', '.join(sorted(unknown))}", file=sys.stderr)
    rec = add_calls(rec, args.inconclusive_as_inactive)
    profile = aggregate(rec, args.min_active_fraction)
    if args.no_stereo_rollup:
        for p in ("quant", "all"):
            profile[f"{p}_inferred"] = profile[f"{p}_label"]
            profile[f"{p}_evidence"] = np.where(profile[f"{p}_label"].notna(), "measured", None)
    else:
        profile = stereo_rollup(profile, groups, args.max_stereo_centres, args.stereo_permissive)
        profile = pd.concat([profile, family_profile(rec, groups, args.min_active_fraction)],
                            ignore_index=True)
    profile = finish_profile(profile, groups)

    rec["target_tax_id"] = pd.to_numeric(rec["target_tax_id"], errors="coerce").astype("Int64")
    profile["target_tax_id"] = pd.to_numeric(profile["target_tax_id"], errors="coerce").astype("Int64")
    text_cols = rec.select_dtypes(include="object").columns
    rec[text_cols] = rec[text_cols].replace(r"[\t\r\n]+", " ", regex=True)
    rec[RECORD_COLUMNS].to_csv(f"{args.output}_records.tsv", sep="\t", index=False)
    profile.to_csv(f"{args.output}_profile.tsv", sep="\t", index=False, float_format="%.3g")

    kept = rec["drop_reason"].isna()
    print(f"Records: {len(rec)} read, {kept.sum()} kept", file=sys.stderr)
    print(rec.loc[~kept, "drop_reason"].value_counts().to_string(header=False), file=sys.stderr)
    any_mode = profile[(profile["mode"] == "any") & (profile["stereo"] != "family")]
    for p in ("quant", "all"):
        counts = any_mode[f"{p}_label"].value_counts().to_dict()
        print(f"Profile '{p}' (group x target, any mode): {counts}", file=sys.stderr)
        inferred = any_mode[any_mode[f"{p}_label"].isna() & any_mode[f"{p}_inferred"].notna()]
        if len(inferred):
            print(f"  inferred from the other stereo forms: {inferred[f'{p}_inferred'].value_counts().to_dict()}",
                  file=sys.stderr)
    print(f"Saved {args.output}_records.tsv and {args.output}_profile.tsv", file=sys.stderr)

    missing = missing_queries(tables, rec, profile)
    missing.to_csv(f"{args.output}_no_profile.tsv", sep="\t", index=False)
    if len(missing):
        n_empty = int((missing["n_records"] == 0).sum())
        print(f"WARNING: {len(missing)} query structure(s) are absent from the profile, as they have "
              f"no usable activity on a single protein target: {n_empty} without any activity "
              f"record, {len(missing) - n_empty} with all the records dropped", file=sys.stderr)
        shown = 20
        for m in missing.head(shown).itertuples(index=False):
            print(f"  {m.query_id}\t{m.query_smiles}\t{m.reason}", file=sys.stderr)
        if len(missing) > shown:
            print(f"  ... and {len(missing) - shown} more", file=sys.stderr)
        print(f"The full list is in {args.output}_no_profile.tsv", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
