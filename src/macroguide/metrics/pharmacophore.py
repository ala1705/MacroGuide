"""Pharmacophore satisfaction: conditional (pocket) runs only.

For each reference point, take the *single nearest* atom of the generated
molecule, not any atom of the right element, which is a weaker test that
inflates the result. It counts as matched only if its element equals the
reference point's and it lies within ``distance_threshold``. The molecule is
satisfied when at least ``match_fraction`` of the points match. Paper: 80%
within 1 Angstrom.
"""

from __future__ import annotations

import numpy as np

from .populations import Population
from .registry import Cost, register

__all__ = ["DEFAULT_MATCH_FRACTION", "DEFAULT_DISTANCE_THRESHOLD"]

DEFAULT_MATCH_FRACTION = 0.8      # 80% of reference points
DEFAULT_DISTANCE_THRESHOLD = 1.0  # Angstrom


def _matched_fraction(mol, ref_coords, ref_elements, threshold) -> float | None:
    """Fraction of reference points whose nearest atom matches element and distance."""
    if mol is None or mol.GetNumConformers() == 0:
        return None
    positions = mol.GetConformer().GetPositions()
    elements = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    if len(elements) == 0:
        return None

    satisfied = 0
    for point, element in zip(ref_coords, ref_elements):
        distances = np.linalg.norm(positions - point, axis=1)
        nearest = int(np.argmin(distances))
        if elements[nearest] == element and distances[nearest] < threshold:
            satisfied += 1
    return satisfied / len(ref_coords)


@register(
    "pharmacophore_satisfaction",
    population=Population.MACROCYCLIC,
    cost=Cost.CHEAP,
    group="pocket",
    description="Fraction of macrocycles matching >=80% of reference points within 1A",
    requires_pocket=True,
)
def pharmacophore_satisfaction(mols, context) -> dict:
    """Fraction of generated macrocycles that satisfy the conditioning.

    Reads the reference points from ``context.pharmacophore_reference``.
    Returns ``{}`` if they are missing or carry no elements, so an unusable
    reference does not read as a score of zero.
    """
    reference = context.pharmacophore_reference
    if reference is None:
        if context.logger:
            context.logger.warning(
                "pharmacophore_satisfaction: no reference points available; skipping"
            )
        return {}

    elements = reference.get("atomic_nums")
    if elements is None:
        if context.logger:
            context.logger.warning(
                "pharmacophore_satisfaction: reference carries no elements "
                "(label_space=%s); the metric is defined on elements, so skipping "
                "rather than scoring against pharmacophore families",
                reference.get("label_space", "unknown"),
            )
        return {}

    coords = np.asarray(reference["coords"], dtype=float)
    elements = np.asarray(elements).astype(int).reshape(-1)
    threshold = context.pharmacophore_distance
    fraction = context.pharmacophore_fraction

    matched = [f for f in (_matched_fraction(m, coords, elements, threshold)
                           for m in mols) if f is not None]
    if not matched:
        return {}

    return {
        "pharmacophore_satisfied": sum(f >= fraction for f in matched) / len(matched),
        "pharmacophore_mean_matched": float(np.mean(matched)),
        "pharmacophore_distance_threshold": threshold,
        "pharmacophore_match_fraction": fraction,
        "pharmacophore_n_reference_points": int(len(coords)),
    }
