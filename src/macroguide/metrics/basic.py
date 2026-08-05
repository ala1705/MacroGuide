"""Counts, rates, distributions, and the macrocycle-specific drug-likeness rules.

Everything here is in the `cheap` cost tier.
"""

from __future__ import annotations

from collections import Counter
from typing import List

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski

from .populations import Population
from .registry import Cost, register

__all__ = ["headline", "count_large_rings"]


def headline(populations) -> dict:
    """Validity, connectivity, successfulness and macrocycle rate.

    Reported for every run regardless of metric selection. Note the
    denominators differ: the first three are over everything generated, the
    macrocycle rate is over the successful ones only.
    """
    return {**populations.counts(), **populations.rates()}


# --------------------------------------------------------------------------
# ring structure
# --------------------------------------------------------------------------


def count_large_rings(mol: Chem.Mol, size_threshold: int = 12) -> List[int]:
    """Sizes of all rings at or above the threshold."""
    return [len(r) for r in Chem.GetSymmSSSR(mol) if len(r) >= size_threshold]


@register(
    "ring_size_distribution",
    population=Population.MACROCYCLIC,
    cost=Cost.CHEAP,
    group="rings",
    description="Histogram of ring sizes across generated macrocycles",
)
def ring_size_distribution(mols, context) -> dict:
    """Raw histogram of every ring size present, plus the large-ring summary."""
    all_rings = Counter()
    largest = []
    for mol in mols:
        sizes = [len(r) for r in Chem.GetSymmSSSR(mol)]
        all_rings.update(sizes)
        large = [s for s in sizes if s >= context.size_threshold]
        if large:
            largest.append(max(large))

    total = sum(all_rings.values())
    return {
        "ring_size_counts": dict(sorted(all_rings.items())),
        "ring_size_fractions": {
            k: v / total for k, v in sorted(all_rings.items())
        } if total else {},
        "mean_largest_ring": sum(largest) / len(largest) if largest else None,
        "largest_ring_counts": dict(sorted(Counter(largest).items())),
    }


@register(
    "atom_type_distribution",
    population=Population.MACROCYCLIC,
    cost=Cost.CHEAP,
    group="atoms",
    description="Histogram of element types across generated macrocycles",
)
def atom_type_distribution(mols, context) -> dict:
    """Raw element histogram. Hydrogens are excluded (heavy atoms only)."""
    counts = Counter()
    for mol in mols:
        counts.update(
            atom.GetSymbol()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() != 1
        )
    total = sum(counts.values())
    return {
        "atom_type_counts": dict(counts.most_common()),
        "atom_type_fractions": {
            k: v / total for k, v in counts.most_common()
        } if total else {},
        "mean_heavy_atoms": total / len(mols) if mols else None,
    }


@register(
    "bicyclic_fraction",
    population=Population.MACROCYCLIC,
    cost=Cost.CHEAP,
    group="rings",
    description="Fraction of macrocycles containing two or more large rings",
)
def bicyclic_fraction(mols, context) -> dict:
    """Fraction with two or more large rings.

    ``min_shared_atoms`` controls how much overlap two large rings must have
    to count: 0 accepts any two large rings whether or not they touch (the
    default, matching the original behaviour and the paper's numbers), 1
    requires spiro or fused, 2 requires a shared edge.
    """
    threshold = context.size_threshold
    min_shared = context.min_shared_atoms

    def is_bicyclic(mol) -> bool:
        rings = [set(r) for r in Chem.GetSymmSSSR(mol) if len(r) >= threshold]
        if len(rings) < 2:
            return False
        if min_shared <= 0:
            return True
        return any(
            len(rings[i] & rings[j]) >= min_shared
            for i in range(len(rings))
            for j in range(i + 1, len(rings))
        )

    hits = [is_bicyclic(m) for m in mols]
    return {
        "bicyclic_fraction": sum(hits) / len(hits) if hits else 0.0,
        "n_bicyclic": int(sum(hits)),
        "bicyclic_min_shared_atoms": min_shared,
    }


# --------------------------------------------------------------------------
# drug-likeness, macrocycle rules
# --------------------------------------------------------------------------


@register(
    "macrocycle_lipinski",
    population=Population.MACROCYCLIC,
    cost=Cost.CHEAP,
    group="chem",
    description="Macrocycle-specific drug-likeness rules (not the generic Ro5)",
)
def macrocycle_lipinski(mols, context) -> dict:
    """Beyond-Rule-of-5 criteria appropriate to macrocycles.

    Macrocycles routinely and legitimately violate Lipinski's Rule of 5, so
    the generic rule set is not the right test. The standard beyond-Rule-of-5
    bounds for macrocycles are:

        HBD  <= 7            (Ro5: <= 5)
        MW   <= 1000         (Ro5: < 500)
        2.4 < logP < 6.0     (Ro5: -2 <= logP <= 5)

    Reported per-rule and as the fraction passing all three.
    """
    hbd_ok = mw_ok = logp_ok = all_ok = 0
    for mol in mols:
        hbd = Lipinski.NumHDonors(mol) <= 7
        mw = Descriptors.MolWt(mol) <= 1000
        logp_value = Crippen.MolLogP(mol)
        logp = 2.4 < logp_value < 6.0
        hbd_ok += hbd
        mw_ok += mw
        logp_ok += logp
        all_ok += hbd and mw and logp

    n = len(mols)
    if not n:
        return {}
    return {
        "lipinski_hbd_pass": hbd_ok / n,
        "lipinski_mw_pass": mw_ok / n,
        "lipinski_logp_pass": logp_ok / n,
        "lipinski_all_pass": all_ok / n,
    }
