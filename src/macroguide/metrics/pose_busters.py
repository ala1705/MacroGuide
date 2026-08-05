"""PoseBusters geometry checks.

The only expensive metric here.

Two modes:

    unconditional   the `mol` config: ligand-internal geometry only
    conditional     the `dock` config: the same plus protein-ligand tests
                    (distances to protein, cofactors and waters, and the
                    corresponding volume overlaps)

Individual tests keep PoseBusters' own names (prefixed ``pb_``); the
aggregates are ours:

    pb_all_ligand_tests_pass    every ligand-internal test passed
    pb_all_protein_tests_pass   every protein-ligand test passed
    pb_all_tests_pass           everything passed

Results are version-sensitive; see ``VERSION_NOTE`` below.
"""

from __future__ import annotations

import warnings
from typing import List, Optional

from .populations import Population
from .registry import Cost, register

__all__ = ["LIGAND_TESTS", "PROTEIN_LIGAND_TESTS", "VERSION_NOTE",
           "PAPER_POSEBUSTERS", "PAPER_RDKIT"]


PAPER_POSEBUSTERS = "0.4.6"
PAPER_RDKIT = "2026.03.1"   # what requirements-lock.txt pins, i.e. the paper's env

RDKIT_CHANGES_AT = "2026.03.5"   # older releases score similarly, so the check is a floor

VERSION_NOTE = (
    f"The paper's numbers were produced with PoseBusters {PAPER_POSEBUSTERS} and "
    f"rdkit {PAPER_RDKIT}; requirements-lock.txt pins both. Pass rates are NOT "
    "comparable across PoseBusters versions: newer releases add and change checks. "
    "rdkit matters through internal_steric_clash, which reads lower bounds from "
    f"rdDistGeom.GetMoleculeBoundsMatrix: {RDKIT_CHANGES_AT} relaxed them, moving "
    "that check from 0.73 to 1.00 on the paper's unconditional molecules. 2026.03.4 "
    f"scores the same as {PAPER_RDKIT}. Any version is fine as long as everything "
    "you compare was measured with the same one."
)


# The ligand-internal checks, present in both the `mol` and `dock` configs
LIGAND_TESTS = [
    "mol_pred_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "internal_energy",
]

# Added by the `dock` config: everything that needs the protein
PROTEIN_LIGAND_TESTS = [
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors",
    "minimum_distance_to_waters",
    "volume_overlap_with_protein",
    "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
    "volume_overlap_with_waters",
]


def _at_least(version: str, floor: str) -> bool:
    """Whether ``version`` is ``floor`` or newer, comparing numerically.

    rdkit reports "2026.03.4", so a string comparison would put "2026.03.10"
    before it.
    """
    def parts(v):
        out = []
        for chunk in v.split("."):
            digits = "".join(c for c in chunk if c.isdigit())
            out.append(int(digits) if digits else 0)
        return out

    return parts(version) >= parts(floor)


def _check_version(logger=None) -> Optional[str]:
    try:
        import posebusters
    except ImportError:
        return None
    version = getattr(posebusters, "__version__", "unknown")
    from rdkit import rdBase
    rdkit_version = rdBase.rdkitVersion
    off = []
    if version != PAPER_POSEBUSTERS:
        off.append(f"PoseBusters {version} (paper: {PAPER_POSEBUSTERS})")
    if _at_least(rdkit_version, RDKIT_CHANGES_AT):
        off.append(f"rdkit {rdkit_version} (paper: {PAPER_RDKIT})")
    if off:
        message = (
            f"{' and '.join(off)} installed; pass rates are not comparable "
            "with the paper's. See VERSION_NOTE."
        )
        (logger.warning if logger else warnings.warn)(message)
    return version


@register(
    "posebusters",
    population=Population.MACROCYCLIC,
    cost=Cost.EXPENSIVE,
    group="posebusters",
    description="PoseBusters geometry checks, per test and aggregated",
)
def posebusters(mols, context) -> dict:
    """Run PoseBusters over the generated macrocycles.

    Parameters
    ----------
    mols : list of rdkit.Chem.Mol
        The macrocycles to check, with 3D conformers.
    context : EvalContext
        A dataclass of evaluation settings, shared by every metric and defined
        in `metrics/runner.py`. This metric reads `context.protein_path`: when
        set, PoseBusters runs its `dock` checks, which test the ligand against
        the protein; otherwise `mol`, which tests the ligand on its own. The
        resulting dataframe is stashed back on `context.posebusters_frame` so
        later metrics can reuse it instead of re-running.

    Returns
    -------
    dict
        `posebusters_version`, `posebusters_config`, `n_busted`, one `pb_<test>`
        pass rate per test the config produced, and the `pb_all_*_tests_pass`
        aggregates. Only the version and `n_busted` when nothing was checked.
    """
    from posebusters import PoseBusters

    version = _check_version(context.logger)
    protein = context.protein_path
    config = "dock" if protein else "mol"

    buster = PoseBusters(config=config)
    if protein:
        frame = buster.bust(mols, None, protein)
    else:
        frame = buster.bust(mols, None, None)

    if frame is None or len(frame) == 0:
        return {"posebusters_version": version, "n_busted": 0}

    results = {
        "posebusters_version": version,
        "posebusters_config": config,
        "n_busted": len(frame),
    }

    # Per-test pass rates, for whichever tests this config produced
    present_ligand = [t for t in LIGAND_TESTS if t in frame.columns]
    present_protein = [t for t in PROTEIN_LIGAND_TESTS if t in frame.columns]
    for test in present_ligand + present_protein:
        results[f"pb_{test}"] = float(frame[test].mean())

    # `all(axis=1)` over an empty column list returns True, so each aggregate
    # is guarded on its tests being present.
    if present_ligand and present_protein:
        results["pb_all_ligand_tests_pass"] = float(
            frame[present_ligand].all(axis=1).mean())
        results["pb_all_protein_tests_pass"] = float(
            frame[present_protein].all(axis=1).mean())
        results["pb_all_tests_pass"] = float(
            frame[present_ligand + present_protein].all(axis=1).mean())
    elif present_ligand:
        # Unconditional: ligand tests are all there are, so the ligand-only and
        # overall aggregates would be identical, and only one is reported
        results["pb_all_tests_pass"] = float(frame[present_ligand].all(axis=1).mean())

    context.posebusters_frame = frame
    return results
