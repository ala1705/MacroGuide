"""The population a metric is computed over.

Populations are explicit and strictly nested:

    generated     every sampled object
    valid         parses and sanitises under RDKit
    connected     a single fragment (no '.' in the SMILES)
    successful    valid AND connected
    macrocyclic   successful AND contains a large unbridged ring

Everything downstream is over ``macrocyclic``. Each metric declares which
population it needs, and every reported value carries the size of the
population it came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, List, Optional

from rdkit import Chem

from ..cli import is_macrocycle as is_macrocyclic

__all__ = ["Population", "MoleculeRecord", "PopulationSet", "build_populations"]


class Population(str, Enum):
    GENERATED = "generated"
    VALID = "valid"
    CONNECTED = "connected"
    SUCCESSFUL = "successful"
    MACROCYCLIC = "macrocyclic"


@dataclass
class MoleculeRecord:
    """One sampled molecule and the classification flags derived from it."""

    index: int
    mol: Optional[Chem.Mol] = None
    smiles: Optional[str] = None
    is_valid: bool = False
    is_connected: bool = False
    is_macrocycle: bool = False
    source: Optional[str] = None  # pocket id, when conditional

    @property
    def is_successful(self) -> bool:
        return self.is_valid and self.is_connected


@dataclass
class PopulationSet:
    """The nested populations, plus the counts needed to report rates."""

    generated: List[MoleculeRecord] = field(default_factory=list)

    @property
    def valid(self) -> List[MoleculeRecord]:
        return [r for r in self.generated if r.is_valid]

    @property
    def connected(self) -> List[MoleculeRecord]:
        return [r for r in self.generated if r.is_connected]

    @property
    def successful(self) -> List[MoleculeRecord]:
        return [r for r in self.generated if r.is_successful]

    @property
    def macrocyclic(self) -> List[MoleculeRecord]:
        # Only ever drawn from `successful`; see build_populations, which
        # refuses to set is_macrocycle on a molecule that is not valid.
        return [r for r in self.generated if r.is_macrocycle]

    def get(self, population: Population) -> List[MoleculeRecord]:
        return getattr(self, population.value)

    def mols(self, population: Population) -> List[Chem.Mol]:
        return [r.mol for r in self.get(population) if r.mol is not None]

    def counts(self) -> dict:
        return {
            "n_generated": len(self.generated),
            "n_valid": len(self.valid),
            "n_connected": len(self.connected),
            "n_successful": len(self.successful),
            "n_macrocyclic": len(self.macrocyclic),
        }

    def rates(self) -> dict:
        """The headline rates, with MolDiff's denominators.

        ``connectivity`` is over ``valid``, not over ``generated``: a molecule
        that never parsed cannot be judged connected or not, so it is excluded
        rather than counted against the rate. MolDiff's ``calculate_validity``
        does the same, which keeps these numbers comparable with published
        MolDiff/MolSnapper runs. It is also why a reported connectivity can
        exceed the reported validity.

        ``validity`` and ``successfulness`` are over ``generated`` and already
        agreed with MolDiff.
        """
        n_gen = len(self.generated)
        n_valid = len(self.valid)
        n_success = len(self.successful)
        return {
            # over everything generated
            "validity": n_valid / n_gen if n_gen else 0.0,
            # over the ones that parsed
            "connectivity": len(self.connected) / n_valid if n_valid else 0.0,
            "successfulness": n_success / n_gen if n_gen else 0.0,
            # over the successful ones only
            "macrocycle_rate": (
                len(self.macrocyclic) / n_success if n_success else 0.0
            ),
        }


def build_populations(
    mols: Iterable,
    size_threshold: int = 12,
    sources: Optional[Iterable[str]] = None,
) -> PopulationSet:
    """Classify sampled molecules into the nested populations.

    ``mols`` may contain ``None`` (reconstruction failed) or unsanitisable
    molecules; both count towards ``generated`` and fail ``valid``.
    """
    sources = list(sources) if sources is not None else []
    population = PopulationSet()

    for i, mol in enumerate(mols):
        record = MoleculeRecord(
            index=i, source=sources[i] if i < len(sources) else None
        )

        if mol is None:
            population.generated.append(record)
            continue

        record.mol = mol
        try:
            Chem.SanitizeMol(mol)
            smiles = Chem.MolToSmiles(mol)
            record.smiles = smiles
            record.is_valid = smiles is not None and smiles != ""
        except Exception:
            record.is_valid = False

        if record.is_valid:
            record.is_connected = "." not in record.smiles

        if record.is_successful:
            try:
                record.is_macrocycle = is_macrocyclic(mol, size_threshold)
            except Exception:
                record.is_macrocycle = False

        population.generated.append(record)

    return population
