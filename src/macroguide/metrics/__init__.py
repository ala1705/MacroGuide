"""Evaluation metrics for generated macrocycles.

    from macroguide.metrics import evaluate, EvalContext, format_report

    report = evaluate(mols, selection='all,-posebusters',
                      context=EvalContext(size_threshold=12))
    print(format_report(report))
"""

from .pose_busters import (LIGAND_TESTS, PAPER_POSEBUSTERS, PAPER_RDKIT,
                           PROTEIN_LIGAND_TESTS, VERSION_NOTE)
from .populations import (
    MoleculeRecord,
    Population,
    PopulationSet,
    build_populations,
    is_macrocyclic,
)
from .registry import REGISTRY, Cost, MetricSpec, register, resolve_selection
from .runner import EvalContext, evaluate, format_report

__all__ = [
    "Population",
    "PopulationSet",
    "MoleculeRecord",
    "build_populations",
    "is_macrocyclic",
    "Cost",
    "MetricSpec",
    "register",
    "resolve_selection",
    "REGISTRY",
    "EvalContext",
    "evaluate",
    "format_report",
    "LIGAND_TESTS",
    "PROTEIN_LIGAND_TESTS",
    "VERSION_NOTE",
    "PAPER_POSEBUSTERS",
    "PAPER_RDKIT",
]
