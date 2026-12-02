"""Structure handling shared by chembl_activities.py and pubchem_activities.py.

Both scripts describe every database compound ("form") relative to the query
with the same columns, so their outputs can be combined directly:

  form_type        relation to the query. Either "exact_match", "parent" (the
                   salt-free neutral form of the query) or a combination of tags
                   joined with "_":
                     stereoisomer   different or undefined stereochemistry
                     isotopologue   different isotope labels
                     tautomer       a tautomer which standard InChI does not merge
                     salt           other components are counterions / solvents
                     mixture        other components are other compounds, or the
                                    compound is a mixture of forms (e.g. R + S)
                     charged        single component with a net charge
                   "related" marks a compound linked by the database but not
                   structurally related (e.g. the active form of a prodrug) and
                   "unclassified" a compound without a readable structure.
  form_std_smiles  the related component after standardisation: counterions and
                   solvents removed, neutralised, isotope labels removed, canonical
                   tautomer. Stereochemistry is kept.
  form_group_key   InChIKey of form_std_smiles. Forms sharing it differ only in
                   salt / charge / isotope / tautomer form, so their activities can
                   be aggregated; R, S and racemic / undefined forms get different
                   keys. A mixture of forms gets the keys of its components joined
                   with "+".
  form_family_key  first block of form_group_key: the same for all stereoisomers.

query_group_key is the form_group_key of the query itself.
"""

from typing import Any, Dict, List, Optional, Set, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.SaltRemover import SaltRemover

RDLogger.DisableLog("rdApp.*")

MAX_TAUTOMERS = 200

# leading columns of the output of both scripts
FORM_COLUMNS = [
    "query_id", "query_smiles", "query_inchikey", "query_parent_inchikey", "query_group_key",
    "form_id", "form_type", "form_parent_id", "form_name", "form_inchikey", "form_smiles",
    "form_std_smiles", "form_group_key", "form_family_key",
    "form_formula", "form_mw", "form_charge", "form_n_components", "form_n_isotope_atoms",
]
FORM_INT_COLUMNS = ["form_charge", "form_n_components", "form_n_isotope_atoms"]

# counterions / solvents not covered by the RDKit salt definitions (neutral forms)
EXTRA_COUNTERIONS = [
    "OC(=O)CC(O)(CC(=O)O)C(=O)O", "OC(=O)CCC(=O)O", "CC(O)C(=O)O", "OC(CC(=O)O)C(=O)O",
    "OC(=O)CC(=O)O", "OC(=O)CCCC(=O)O", "OC(=O)CCCCC(=O)O", "OCC(=O)O", "OC=O", "CCC(=O)O",
    "OC(=O)O", "CS(=O)(=O)O", "CCS(=O)(=O)O", "OCCS(=O)(=O)O", "OS(=O)(=O)c1ccccc1",
    "Cc1ccc(S(=O)(=O)O)cc1", "OS(=O)(=O)c1ccc2ccccc2c1", "OS(=O)(=O)CCS(=O)(=O)O",
    "CC1(C)C2CCC1(CS(=O)(=O)O)C(=O)C2", "OC(=O)c1ccccc1", "OC(C(=O)O)c1ccccc1",
    "OCC(O)C(O)C(O)C(O)C(=O)O", "OC(=O)C(O)C(O)C(O)C(O)C(=O)O", "O=C(O)CNC(=O)c1ccccc1",
    "OC(=O)c1cc2ccccc2c(Cc2c(O)c(C(=O)O)cc3ccccc23)c1O", "CCCCCCCCCCCCCCCCCC(=O)O",
    "OC(=O)C(F)(F)F", "OC(=O)C(Cl)(Cl)Cl", "O=C1NS(=O)(=O)c2ccccc12", "NS(=O)(=O)O",
    "CNCC(O)C(O)C(O)C(O)CO", "NC(CO)(CO)CO", "NCCO", "OCCNCCO", "OCCN(CCO)CCO", "CCNCC",
    "CCN(CC)CC", "CNC", "CN(C)C", "CN", "C[N+](C)(C)CCO", "C[N+](C)(C)C", "NCCN", "C1CNCCN1",
    "NCCCCC(N)C(=O)O", "NC(N)=NCCCC(N)C(=O)O", "N=C(N)NCCCC(N)C(=O)O", "C(Cc1ccccc1)NCCNCc1ccccc1", "NC(N)=N",
    "CO", "CCO", "CC(C)O", "CC(C)=O", "CS(C)=O", "CC#N", "CN(C)C=O", "C1CCOC1", "C1COCCO1",
    "ClCCl", "ClC(Cl)Cl", "CCOC(C)=O", "CCOCC", "OCCO", "OCC(O)CO", "C", "CC",
]

_uncharger = rdMolStandardize.Uncharger()
_salt_remover = SaltRemover()
_extra_counterions: Set[str] = set()

# canonical tautomer for the group key: stereo centres and double bonds which take
# part in tautomerism must keep their configuration, otherwise R and S would merge
_canonicalizer = rdMolStandardize.TautomerEnumerator()
_canonicalizer.SetMaxTautomers(MAX_TAUTOMERS)
_canonicalizer.SetRemoveSp3Stereo(False)
_canonicalizer.SetRemoveBondStereo(False)

_std_cache: Dict[str, Tuple[Optional[str], Optional[str]]] = {}


def neutral(mol: Chem.Mol) -> Chem.Mol:
    try:
        return _uncharger.uncharge(Chem.Mol(mol))
    except Exception:
        return mol


def flat_smiles(mol: Chem.Mol) -> str:
    """Canonical SMILES of the neutralised molecule without stereo and isotope labels."""
    m = Chem.Mol(neutral(mol))
    for a in m.GetAtoms():
        a.SetIsotope(0)
    return Chem.MolToSmiles(m, isomericSmiles=False)


def is_counterion(frag: Chem.Mol) -> bool:
    """Counterion or solvent: inorganic, or in the RDKit / extra salt definitions."""
    if not _extra_counterions:
        _extra_counterions.update(flat_smiles(Chem.MolFromSmiles(s)) for s in EXTRA_COUNTERIONS)
    if not any(a.GetSymbol() == "C" for a in frag.GetAtoms()):
        return True
    if _salt_remover.StripMol(frag, dontRemoveEverything=False).GetNumAtoms() == 0:
        return True
    return flat_smiles(frag) in _extra_counterions


def main_component(mol: Chem.Mol) -> Chem.Mol:
    """The largest component which is not a counterion / solvent."""
    frags = Chem.GetMolFrags(mol, asMols=True)
    organic = [f for f in frags if not is_counterion(f)] or list(frags)
    return max(organic, key=lambda f: f.GetNumHeavyAtoms())


def isotope_layer(inchi: str) -> str:
    return inchi.partition("/i")[2]


def isotope_labels(mol: Chem.Mol) -> Tuple[Tuple[str, int], ...]:
    return tuple(sorted((a.GetSymbol(), a.GetIsotope()) for a in mol.GetAtoms() if a.GetIsotope()))


def standardize(frag: Chem.Mol) -> Tuple[Optional[str], Optional[str]]:
    """(SMILES, InChIKey) of a single component after neutralisation, removal of the
    isotope labels and tautomer canonicalisation. Stereochemistry is kept."""
    cache_key = Chem.MolToSmiles(frag)
    if cache_key not in _std_cache:
        m = Chem.Mol(neutral(frag))
        for a in m.GetAtoms():
            a.SetIsotope(0)
        # re-parsing drops former isotopic H atoms and the stereo which depended on them
        m = Chem.MolFromSmiles(Chem.MolToSmiles(m)) or m
        try:
            m = _canonicalizer.Canonicalize(m)
        except Exception:
            pass
        _std_cache[cache_key] = (Chem.MolToSmiles(m) or None, Chem.MolToInchiKey(m) or None)
    return _std_cache[cache_key]


def describe(smiles: Optional[str]) -> Dict[str, Any]:
    """Formula, weight, charge and component / isotope counts computed from a SMILES
    (for the databases which do not provide them)."""
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or mol.GetNumAtoms() == 0:
        return {}
    return {
        "form_formula": rdMolDescriptors.CalcMolFormula(mol),
        "form_mw": f"{Descriptors.MolWt(mol):.2f}",
        "form_charge": Chem.GetFormalCharge(mol),
        "form_n_components": len(Chem.GetMolFrags(mol)),
        "form_n_isotope_atoms": sum(1 for a in mol.GetAtoms() if a.GetIsotope()),
    }


class Query:
    """Query structure reduced to the parent form, plus its tautomers."""

    def __init__(self, smiles: str) -> None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError("cannot parse SMILES")
        self.inchikey = Chem.MolToInchiKey(mol)
        parent = neutral(main_component(mol))
        self.parent_smiles = Chem.MolToSmiles(parent)
        self.parent_inchi = Chem.MolToInchi(parent)
        self.parent_inchikey = Chem.MolToInchiKey(parent)
        if not self.inchikey or not self.parent_inchikey:
            raise ValueError("cannot generate InChIKey")
        self.block = self.parent_inchikey[:14]
        self.isotope = isotope_layer(self.parent_inchi)
        self.isotope_labels = isotope_labels(parent)
        self.group_smiles, self.group_key = standardize(parent)
        if not self.group_key:
            raise ValueError("cannot standardise the structure")
        self.family_key = self.group_key[:14]

        # tautomers which standard InChI does not merge with the parent
        self.tautomer_keys: Dict[str, str] = {}  # connectivity block -> full InChIKey
        try:
            enumerator = rdMolStandardize.TautomerEnumerator()
            enumerator.SetMaxTautomers(MAX_TAUTOMERS)
            for t in enumerator.Enumerate(parent):
                key = Chem.MolToInchiKey(t)
                if key and key[:14] != self.block:
                    self.tautomer_keys.setdefault(key[:14], key)
        except Exception:
            pass

    def columns(self) -> Dict[str, Any]:
        return {"query_inchikey": self.inchikey, "query_parent_inchikey": self.parent_inchikey,
                "query_group_key": self.group_key}


def classify(q: Query, smiles: Optional[str], inchikey: Optional[str] = None) -> Dict[str, Any]:
    """Describe a database compound relative to the query: form_type, form_std_smiles,
    form_group_key, form_family_key and salt_like (whether all the components which
    are not related to the query are counterions / solvents).
    form_type is None if no component of the compound is related to the query."""
    result: Dict[str, Any] = {"form_type": "unclassified", "form_std_smiles": None,
                              "form_group_key": None, "form_family_key": None, "salt_like": False}
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or mol.GetNumAtoms() == 0:
        return result

    # related components: (rank, tags, std smiles, group key, isotope labels)
    related: List[Tuple[int, List[str], Optional[str], str, Tuple[Tuple[str, int], ...]]] = []
    n_other = 0
    others_are_counterions = True
    for frag in Chem.GetMolFrags(mol, asMols=True):
        nfrag = neutral(frag)
        inchi = Chem.MolToInchi(nfrag) or ""
        block = (Chem.InchiToInchiKey(inchi) or "")[:14] if inchi else ""
        std_smiles, group_key = (None, None)
        if block and (block == q.block or block in q.tautomer_keys):
            std_smiles, group_key = standardize(frag)
        if not group_key:
            n_other += 1
            others_are_counterions = others_are_counterions and is_counterion(frag)
            continue
        labels = isotope_labels(nfrag)
        tags = []
        # a tautomer which does not converge to the canonical tautomer of the query
        # keeps its own key; its stereo cannot be compared then
        if group_key[:14] == q.family_key and group_key != q.group_key:
            tags.append("stereoisomer")
        if labels != q.isotope_labels or (block == q.block and isotope_layer(inchi) != q.isotope):
            tags.append("isotopologue")
        if block != q.block:
            tags.append("tautomer")
        related.append((len(tags) + 2 * (block != q.block), tags, std_smiles, group_key, labels))

    if not related:
        std_smiles, group_key = standardize(main_component(mol))
        result.update({"form_type": None, "form_std_smiles": std_smiles, "form_group_key": group_key,
                       "form_family_key": (group_key or "")[:14] or None})
        return result

    best = min(related, key=lambda r: r[0])
    tags = list(best[1])
    group_keys = sorted({r[3] for r in related})
    if len({(r[3], r[4]) for r in related}) > 1:
        tags.append("mixture")  # a mixture of forms of the query itself (e.g. R + S)
    elif n_other:
        tags.append("salt" if others_are_counterions else "mixture")
    elif Chem.GetFormalCharge(mol):
        tags.append("charged")

    if len(group_keys) > 1:
        std_smiles = ".".join(sorted({r[2] or "" for r in related}))
        group_key = "+".join(group_keys)
        family_key = "+".join(sorted({k[:14] for k in group_keys}))
    else:
        std_smiles, group_key, family_key = best[2], best[3], best[3][:14]

    if inchikey is None:
        inchikey = Chem.MolToInchiKey(mol)
    result.update({
        "form_type": "exact_match" if inchikey == q.inchikey else ("_".join(tags) or "parent"),
        "form_std_smiles": std_smiles, "form_group_key": group_key, "form_family_key": family_key,
        "salt_like": others_are_counterions,
    })
    return result


FORM_ORDER = ["exact_match", "parent", "charged", "salt", "stereoisomer", "isotopologue",
              "tautomer", "mixture"]


def form_rank(form_type: str) -> Tuple[int, int]:
    """Sort key: the closest forms first."""
    if form_type in ("exact_match", "parent"):
        return FORM_ORDER.index(form_type), 0
    if form_type in ("related", "unclassified"):
        return len(FORM_ORDER), 0
    tags = form_type.split("_")
    base = max((FORM_ORDER.index(t) for t in tags if t in FORM_ORDER[4:7]), default=2)
    state = max((FORM_ORDER.index(t) for t in tags if t in ("charged", "salt", "mixture")), default=0)
    return base, state
