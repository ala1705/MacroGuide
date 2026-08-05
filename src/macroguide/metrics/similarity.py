"""Novelty, uniqueness and diversity of the generated macrocycles.

Measured against GEOM-drug, the base model's training set.

Needs that dataset on disk (`data/geom_drug/`); the first run builds and
caches the training fingerprints, which is slow.
"""

from __future__ import annotations

from .populations import Population
from .registry import Cost, register

__all__ = ["GEOM_DRUG_CONFIG"]


# Matches the layout the original evaluation scripts expect under data/
GEOM_DRUG_CONFIG = {
    "name": "drug3d",
    "root": "./data/geom_drug",
    "path_dict": {
        "sdf": "sdf",
        "summary": "mol_summary.csv",
        "processed": "processed.lmdb",
    },
    "split": "split_by_molid.pt",
    "train_smiles": "train_smiles.pt",
    "train_finger": "train_finger.pkl",
    "val_smiles": "val_smiles.pt",
    "val_finger": "val_finger.pkl",
}


def _alias_moldiff_utils() -> None:
    """Make ``utils.data`` importable so ``processed.lmdb`` unpickles.

    The records in GEOM-drug's ``processed.lmdb`` are pickled ``Drug3DData``
    objects, and a pickle stores the class's module path as it was when written:
    ``utils.data``, from upstream MolDiff where ``utils/`` was top level. Here
    that module is ``MolDiff.utils.data``, so unpickling raises
    ``ModuleNotFoundError: No module named 'utils'`` without these aliases.
    """
    import importlib
    import sys

    import MolDiff.utils

    sys.modules.setdefault("utils", MolDiff.utils)
    sys.modules.setdefault("utils.data", importlib.import_module("MolDiff.utils.data"))


def _analyser(context):
    """Build (and cache on the context) the similarity analyser.

    Imported lazily so runs without similarity metrics skip the dataset
    machinery.
    """
    if getattr(context, "_similarity", None) is None:
        from easydict import EasyDict

        from MolDiff.utils.scoring_func import SimilarityAnalysis

        _alias_moldiff_utils()
        config = EasyDict(dict(GEOM_DRUG_CONFIG))
        if context.reference_root:
            config.root = context.reference_root
        context._similarity = SimilarityAnalysis(config)
    return context._similarity


@register(
    "novelty",
    population=Population.MACROCYCLIC,
    cost=Cost.MODERATE,
    group="similarity",
    description="Fraction of generated macrocycles absent from GEOM-drug train",
)
def novelty(mols, context) -> dict:
    """Novelty and uniqueness both come out of the same pass."""
    result = _analyser(context).get_novelty_and_uniqueness(mols)
    return dict(result) if isinstance(result, dict) else {"novelty": result}


@register(
    "diversity",
    population=Population.MACROCYCLIC,
    cost=Cost.MODERATE,
    group="similarity",
    description="Mean pairwise dissimilarity among generated macrocycles",
)
def diversity(mols, context) -> dict:
    result = _analyser(context).get_diversity(mols)
    return dict(result) if isinstance(result, dict) else {"diversity": result}
