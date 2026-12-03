# Activity profiles from ChEMBL and PubChem

For a list of compounds, the pipeline collects the bioactivity data of every form of
each compound from ChEMBL and PubChem, removes the records which do not describe an
interaction with a protein, and aggregates the rest into an activity profile: one
call (active / inactive) per compound group and protein target.

```
SMILES ──► chembl_activities.py  ──► chembl.tsv  ─┐
       └─► pubchem_activities.py ──► pubchem.tsv ─┴─► activity_profile.py ──► <prefix>_profile.tsv
                                                                              <prefix>_records.tsv
                                                                              <prefix>_no_profile.tsv
```

| File | Purpose |
|---|---|
| `chembl_activities.py` | finds all ChEMBL forms of the query and exports their activities |
| `pubchem_activities.py` | the same for PubChem |
| `mol_forms.py` | structure standardisation and form classification shared by both |
| `activity_profile.py` | filtering, normalisation, target mapping and aggregation |

## Requirements

Python 3.9+, `rdkit`, `pandas`, `numpy`, `requests`, and internet access (ChEMBL,
PubChem, NCBI E-utilities, UniProt). Keep the four scripts in one directory.

## Quick start

```bash
# input: SMILES and an optional id per line, whitespace separated
python chembl_activities.py  -i compounds.smi -o chembl.tsv
python pubchem_activities.py -i compounds.smi -o pubchem.tsv
python activity_profile.py --chembl chembl.tsv --pubchem pubchem.tsv -o result
```

A single compound can be given on the command line instead of `-i`:

```bash
python chembl_activities.py "CNC[C@H](O)c1ccc(O)c(O)c1" -o chembl.tsv
```

The two download scripts are independent and can run at the same time. On the six
test compounds (`test/test.smi`) each took 7-8 minutes; the profile step took 2
minutes on the first run and seconds afterwards, because the web lookups are cached.

## Step 1. Forms of a compound

A database holds many records of the same compound: salts, hydrates, isotope-labelled
and charged forms, tautomers, individual stereoisomers and racemates. Both download
scripts find all of them and describe each with the same columns:

| Column | Meaning |
|---|---|
| `form_type` | relation to the query, see below |
| `form_std_smiles` | the form after standardisation: counterions and solvents removed, neutralised, isotope labels removed, canonical tautomer; stereochemistry kept |
| `form_group_key` | InChIKey of `form_std_smiles`: **the key to aggregate on** |
| `form_family_key` | first block of the group key, the same for all stereoisomers |
| `query_group_key` | group key of the query itself |

Forms with the same `form_group_key` differ only in salt, charge, isotope or tautomer
form and are aggregated together. Stereoisomers are kept apart: the R isomer, the
S isomer and the racemate / undefined stereo are three groups. For epinephrine
(the R isomer):

| Group key | Content |
|---|---|
| `UCTWMZQNUQWSLP-VIFPVBQESA-N` | epinephrine, its hydrochloride and bitartrate, [11C]epinephrine |
| `UCTWMZQNUQWSLP-UHFFFAOYSA-N` | racepinephrine and its salts |
| `UCTWMZQNUQWSLP-SECBINFHSA-N` | the S isomer and its salts |

`form_type` is `exact_match`, `parent` (the salt-free neutral form of a salt query)
or a combination of tags joined with `_`, e.g. `stereoisomer_salt`:

| Tag | Meaning |
|---|---|
| `stereoisomer` | different or undefined stereochemistry |
| `isotopologue` | different isotope labels |
| `tautomer` | a tautomer which standard InChI does not merge with the query |
| `salt` | the other components are counterions or solvents |
| `mixture` | the other components are other compounds, or the compound is a mixture of forms (R + S) |
| `charged` | single component with a net charge |

`related` marks a compound which the database links to the query although it is not
related by structure (e.g. the active form of a prodrug), `unclassified` a compound
without a readable structure. Forms tagged `mixture`, `related` or `unclassified`
are not used in the profile.

Forms without any activity are kept as one row with empty activity columns.

### Options

`pubchem_activities.py`:

- `--mixtures salts|all|none` – multi-component compounds which PubChem does not link
  to a parent. `salts` (default) keeps those whose other components are counterions
  or solvents, `all` also keeps drug combinations, `none` skips the search.
- `--no-assay-details` – skip the assay summaries (about 1 min per 1000 assays).
  **Do not use it for the profile**: the assay source and type are needed to remove
  the records deposited by ChEMBL and the summary assays.

## Step 2. Activity profile

`activity_profile.py` reads one or both tables. What it does:

### 2.1 Prefilter

| Source | Dropped |
|---|---|
| ChEMBL | targets other than a single protein; target confidence score below 8; assay types other than binding (B) and functional (F); records with a data validity comment; potential duplicates; assays on variants / mutants; records taken from PubChem BioAssay (`src_id` 7) |
| PubChem | records deposited by ChEMBL; records without a protein target; summary assays (they repeat the result of other assays); records without an outcome (`Unspecified`) |
| both | forms tagged `mixture`, `related` or `unclassified`; counter-screens |

The two databases contain each other's data, so each record is taken from its
original source only. Counter-screens and auxiliary readouts are recognised by
keywords in the assay name (counterscreen, cytotoxicity, viability, autofluorescence,
luciferase inhibition, single-channel readouts) or by the target (luciferase, GFP).

### 2.2 Normalisation to a bound on pAct

Every record becomes a bound on pAct = -log10(potency in mol/L), with a tier which
says how the bound was obtained:

| Tier | Example | Bound | Call at threshold 6 |
|---|---|---|---|
| `exact` | IC50 = 100 nM | pAct = 7 | active |
| `censored` | IC50 > 10 µM | pAct < 5 | inactive |
| `censored` | IC50 > 0.1 µM | pAct < 7 | uninformative |
| `censored` | IC50 < 1 nM | pAct > 9 | active |
| `single_point` | 30 % inhibition at 10 µM | pAct < 5 | inactive |
| `single_point` | 80 % inhibition at 1 µM | pAct > 6 | active |
| `single_point` | 80 % inhibition at 10 µM | pAct > 5 | uninformative |
| `label` | "active" / "inactive" / "inconclusive" without a usable value | – | – |

A record is active if its bound is at or above the threshold, inactive if it is
below, and uninformative if the bound does not tell.

- Potency types: IC50, EC50, AC50, XC50, Ki, Kd, Kb, KA, Potency, in molar units.
- Single-point data need the test concentration, which is read from the assay
  description ("at 10 uM"). Without it the record is used by its label, if any.
  The effect cut-off is `--single-point-cutoff` (default 50 %).
- ChEMBL records such as "Inhibition < 50% @ 10 uM and thus dose-response curve not
  measured" become `single_point` bounds (pAct < 5).
- **PubChem values are used for the active records only.** The potency stored with an
  inactive record is not a measured potency. An active record weaker than the
  threshold counts as inactive; an inactive record is a label.

### 2.3 Targets

A target is a UniProt accession; the same protein of another species is a different
target. ChEMBL provides the accession. PubChem targets come as RefSeq, GenBank, PDB
or UniProt accessions plus a gene id; they are mapped with the UniProt ID mapping
service, preferring a reviewed entry of the same species. Targets which cannot be
mapped are matched to an already known target with the same gene symbol and species,
otherwise they keep the id `PUBCHEM:<accession>`.

Every target gets the ChEMBL protein classification (`protein_class`, e.g.
`Enzyme > Kinase > Protein Kinase > ...`), also the targets seen in PubChem only.
The lookups are stored in `<prefix>_target_cache.json` and reused.

### 2.4 Assay mode

| Mode | Assays |
|---|---|
| `binding` | binding / displacement assays, Ki, Kd |
| `positive` | agonists, activators, potentiators |
| `negative` | antagonists, inhibitors, blockers |
| `unknown` | no or contradictory indication |

The mode comes from the ChEMBL action type where it is given, otherwise from keywords
in the assay description / name and from the activity type (EC50, IC50).

### 2.5 Aggregation

Records are grouped by query, compound group (`form_group_key`), target and mode.

1. **Within an assay** all the records of the group (replicates, several readouts,
   several forms or substances) give one result: active if there is an active record
   and the active ones are not outnumbered by the inactive ones.
2. **Across the assays** the group is
   - `active` if at least one assay is active and the active assays are at least
     `--min-active-fraction` (default 10 %) of the informative ones,
   - `inactive` if there are informative assays otherwise,
   - `inconclusive` if there are only uninformative or inconclusive results.

The rows with the mode `any` pool all the assays of a target. To keep an agonist from
being contradicted by its negative results in antagonist assays (and vice versa),
the rule is also applied without the positive and without the negative assays, and
the group is active if it passes in one of these three sets.

Two profiles are made side by side:

- `quant` – exact, censored and single-point records only;
- `all` – the outcome labels as well.

The `quant` profile contains no inactive result from PubChem apart from weak actives,
so it covers far fewer targets than `all`.

### 2.6 Stereo roll-up

The groups keep the stereo forms apart, so `quant_label` / `all_label` say what was
measured for exactly that form. Often the data are on another form: the query is one
enantiomer and the assays were run on the racemate. The roll-up adds what follows
from the other stereo forms **without changing a measured result**:

- `quant_inferred`, `all_inferred` – the measured label, or the inferred one where
  nothing was measured;
- `quant_evidence`, `all_evidence` – where the call comes from;
- rows with `stereo` = `family` – the usual aggregation over all the stereo forms of
  the structure (`form_group_key` holds the family key). They answer "is any stereo
  form active?", not a question about one isomer.

Each group is `defined` (all stereo elements set), `undefined` (none set), `partial`
or `achiral`; `n_stereocentres` counts the stereocentres and the double bonds which
can have a configuration. The undefined form is taken as the mixture of the isomers
(for one centre: the racemate), so the potency of an isomer and of the mixture can
differ by up to 0.3 log units per stereo element (a factor of 2). What can be
concluded is not symmetric:

| Not measured | Other forms | Inferred | Evidence |
|---|---|---|---|
| isomer | mixture inactive, also at threshold - 0.3·n | `inactive` | `inferred from undefined-stereo form` |
| isomer | mixture active | `possibly active` | `undefined-stereo form active` |
| mixture | an isomer active, also at threshold + 0.3·n | `active` | `inferred from isomer` |
| mixture | an isomer active, less than 0.3·n above the threshold | `possibly active` | `an isomer is active near the threshold` |
| mixture | all 2^n isomers inactive | `inactive` | `inferred from isomers` |

An active mixture means that at least one isomer is active, not which one, hence
`possibly active`. The evidence adds `another isomer active` (the measured isomer may
explain the mixture alone) or `other isomers inactive` (then this isomer is the likely
active one). `--stereo-permissive` turns `possibly active` into `active`.

A measured result is kept and only annotated when the other forms disagree:

| Evidence | Meaning |
|---|---|
| `measured; undefined-stereo form active` | this isomer is inactive, the mixture is active: the other isomer is probably responsible |
| `...; conflict: all isomers inactive` | the mixture is active but every isomer is inactive: inconsistent data, or isomers which interconvert in the assay |
| `measured; an isomer is active` | the mixture is inactive although an isomer is active |
| `...; weak evidence` | the inactive result rests on one assay with an outcome label only |

Limits of the roll-up:

- inactivity is inferred only for structures with at most `--max-stereo-centres`
  (default 2) stereo elements, as a mixture of many isomers says little about one;
- partially defined forms take no part in it;
- a database record without stereo is not always a racemate: it may be one isomer
  registered without stereo. The inactive inference is not affected, the 0.3 margin
  is only approximate then;
- the margin is checked against the most potent exact value of the group
  (`pact_max`); results known as bounds or labels only are taken as they are.

`--no-stereo-rollup` switches all of it off.

### Options

| Option | Default | Meaning |
|---|---|---|
| `-t`, `--threshold` | 6 | pAct threshold of activity (6 = 1 µM) |
| `--class-threshold "Kinase=7"` | – | threshold for a ChEMBL protein class of any level; can be repeated, the most specific class wins |
| `--min-active-fraction` | 0.1 | fraction of active assays needed for an active call |
| `--single-point-cutoff` | 50 | % effect at one concentration counted as active |
| `--min-confidence` | 8 | minimal ChEMBL target confidence score (9 = direct single protein, 8 = homologous protein) |
| `--inconclusive-as-inactive` | off | count the inconclusive records as inactive in the `all` profile |
| `--no-stereo-rollup` | off | no inference from the other stereo forms, no family rows |
| `--stereo-permissive` | off | `possibly active` becomes `active` in the `*_inferred` columns |
| `--max-stereo-centres` | 2 | largest number of stereo elements for which inactivity is inferred |
| `--offline` | off | no web lookups: PubChem targets are matched by UniProt accession or gene symbol only |
| `--cache FILE` | `<prefix>_target_cache.json` | cache of the web lookups |

Thresholds can be changed without downloading anything again:

```bash
python activity_profile.py --chembl chembl.tsv --pubchem pubchem.tsv -o strict \
    -t 7 --class-threshold "Ion channel=5" --cache result_target_cache.json
```

## Outputs

### `<prefix>_profile.tsv`

One row per query, compound group, target and mode.

| Column | Meaning |
|---|---|
| `query_id`, `form_group_key`, `form_family_key` | compound group |
| `form_std_smiles` | structure of the group: the active component only (no counterions or solvents), neutral, without isotope labels, canonical tautomer, with stereo; for the family rows without stereo |
| `is_query_group` | the group of the query itself (False: another stereo form or the family) |
| `stereo`, `n_stereocentres` | `defined`, `undefined`, `partial`, `achiral` or `family`; number of stereo elements |
| `target_id`, `target_gene`, `target_name`, `target_organism`, `target_tax_id`, `protein_class` | target |
| `threshold` | pAct threshold used for this target |
| `mode` | `any`, `binding`, `positive`, `negative` or `unknown` |
| `quant_label`, `all_label` | the measured call; empty if the profile has no data |
| `quant_inferred`, `all_inferred` | the measured call, or the call inferred from the other stereo forms (2.6); may be `possibly active` |
| `quant_evidence`, `all_evidence` | `measured`, the source of the inference, and notes on disagreeing forms |
| `quant_n_active`, `quant_n_inactive`, `quant_n_uninformative` | number of assays |
| `all_n_active`, `all_n_inactive`, `all_n_inconclusive` | number of assays |
| `quant_conflict`, `all_conflict` | there are both active and inactive assays |
| `pact_median`, `pact_max` | over the assays with exact values |
| `n_assays`, `n_records`, `sources` | amount and origin of the data |

A target which is absent from the profile was not tested: absence is not inactivity.
Rows with all the counts at zero exist only because of an inferred call.

The usual view, one row per target for the query compound itself:

```python
import pandas as pd
p = pd.read_csv("result_profile.tsv", sep="\t")
mine = p[(p["mode"] == "any") & p["is_query_group"]]
matrix = mine.pivot(index="query_id", columns="target_id", values="all_label")      # measured only
matrix = mine.pivot(index="query_id", columns="target_id", values="all_inferred")   # with the roll-up

# any stereo form of the structure
family = p[(p["mode"] == "any") & (p["stereo"] == "family")]
```

### `<prefix>_records.tsv`

Every input record with its target, mode, tier, bound (`pact_low`, `pact_high`),
label, the calls (`quant_call`, `all_call`) and `drop_reason`. Use it to see why a
call was made or why a record was not used.

### `<prefix>_no_profile.tsv`

The query structures of the input files which are absent from the profile, because they
have no usable activity on a single protein target: `query_id`, `query_smiles`,
`n_records` and `reason` (`no activity records`, or the drop reasons of the records with
their counts). The same list is printed at the end of the run (the first 20). The file
has only a header if every structure got into the profile. Structures which the download
scripts skipped or did not find are not in the input files and so are not listed.

## Tests

`1.smi` (epinephrine) and `test/test.smi` (imatinib mesylate, one enantiomer of
thalidomide, racemic warfarin, (S)-ibuprofen, allopurinol, a compound absent from
both databases and an invalid SMILES); the outputs are next to them.

| Check | Result |
|---|---|
| salt query (imatinib mesylate) | free base found as `parent`, the same group as the salt |
| stereo centre next to a carbonyl (thalidomide) | enantiomers and racemate stay three groups |
| tautomer (warfarin) | the diketo form in ChEMBL is tagged `tautomer` and joins the group of the query |
| compound absent from the databases, invalid SMILES | no forms / skipped with a warning, the run continues |
| download error for one compound (server keeps failing, unexpected response) | the compound is skipped with an `ERROR` message, the run continues; the failed query ids are listed at the end and the exit status is 1 |
| known targets, `any` mode | imatinib: ABL1, KIT, PDGFRA, DDR1, CSF1R; ibuprofen: PTGS1, PTGS2; allopurinol: XDH; warfarin: VKORC1; racemic thalidomide: CRBN; epinephrine: all nine human adrenoceptors |
| outlier (imatinib, EGFR IC50 = 0.11 nM in 1 of 12 assays) | inactive |
| roll-up, racemate active (thalidomide, CRBN) | enantiomers: `possibly active` in `quant`; in `all` they stay `inactive` (measured) with `conflict: all isomers inactive; weak evidence` |
| roll-up, untested isomers (warfarin, VKORC1) | both enantiomers `possibly active` |
| roll-up, isomer active (epinephrine, ADRA1A) | racemate `active`, `inferred from isomer` |
| roll-up, eutomer known (S-epinephrine, ADRB2) | `possibly active`, `undefined-stereo form active; another isomer active` |
| roll-up, inactive | test set, `all` profile: 2,833 inactive calls inferred, nearly all from the undefined-stereo form |

Size of the test: 48,585 records read, 12,166 kept, 779 PubChem targets of which 720
were mapped to UniProt.

## Limitations

- **Few assays.** The 10 % rule cannot remove an outlier when a target has less than
  ten assays: imatinib is called active on ERBB2 because of one IC50 of 0.06 nM among
  three assays. Check `n_assays` and the conflict columns for the important calls.
- **A measured result wins over the roll-up, even a weak one.** For thalidomide the
  racemate has 15 CRBN assays (active) and each enantiomer one PubChem assay
  (inactive), so the enantiomers stay inactive in the `all` profile. Such rows carry
  `weak evidence` and `conflict` in the evidence column: filter on it, or use the
  family rows.
- **Assay mode and counter-screens are recognised by keywords**, which is approximate;
  about 18 % of the PubChem records have the mode `unknown`.
- **Unmapped PubChem targets** (about 8 %, mostly bacterial and viral proteins) keep
  the id `PUBCHEM:<accession>` and are not joined with ChEMBL.
- **Protein families and complexes** in ChEMBL are dropped, as the result cannot be
  assigned to one protein.
- Values in mass units (µg/mL) are not converted and are used by their label only.
