"""Small helpers shared by the sampling scripts."""

from __future__ import annotations

import os
from typing import Optional, Sequence

import yaml
from easydict import EasyDict
from rdkit import Chem

__all__ = ["apply_overrides", "is_macrocycle", "parse_trajectory_quota",
           "require_checkpoint", "resolve_seed"]


def resolve_seed(seed: Optional[int]) -> int:
    """Return the seed given, or a fresh random 32-bit one."""
    if seed is not None:
        return seed
    return int.from_bytes(os.urandom(4), "little")


def require_checkpoint(path: str) -> str:
    """Return ``path``, or raise ``SystemExit`` naming what to download.

    Weights are not in git, so a fresh clone reaches the samplers without them.
    """
    if os.path.isfile(path):
        return path
    raise SystemExit(
        f"checkpoint not found: {path}\n"
        "Download MolDiff.pt into ckpt/ (see ckpt/README.md), or point at an "
        "existing copy with --set model.checkpoint=/abs/path/to/MolDiff.pt")


def parse_trajectory_quota(value: str) -> float:
    """Turn ``--save_trajectory`` into a count of trajectories to save.

    ``'none'`` gives ``0``, ``'all'`` gives ``float('inf')``, otherwise a
    non-negative integer.  Raises ``SystemExit`` (i.e. a clean CLI error, no
    traceback) on anything else.
    """
    v = value.strip().lower()
    if v == "none":
        return 0
    if v == "all":
        return float("inf")
    try:
        n = int(v)
    except ValueError:
        raise SystemExit(
            f"--save_trajectory must be 'none', 'all', or an integer, got {value!r}")
    if n < 0:
        raise SystemExit(f"--save_trajectory count must be >= 0, got {n}")
    return n


def apply_overrides(config: EasyDict, overrides: Sequence[str]) -> EasyDict:
    """Apply ``a.b.c=value`` strings to a loaded config.

    Values are parsed as YAML; unknown paths raise errors.
    """
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)

        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node:
                raise KeyError(f"no such config section: {key!r} (at {part!r})")
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"no such config key: {key!r}")
        node[parts[-1]] = value
    return config


def is_macrocycle(mol, size_threshold: int = 12) -> bool:
    """Whether ``mol`` has a ring of at least ``size_threshold`` atoms with
    nothing cutting across it.

    Every atom must have exactly two ring-bond neighbours inside the ring, so a
    chord or bridge disqualifies it. Rings fused onto the outside are fine.
    """
    for ring in Chem.GetSymmSSSR(mol):
        if len(ring) < size_threshold:
            continue
        ring_atoms = list(ring)
        ring_set = set(ring_atoms)
        ok = True
        for atom_idx in ring_atoms:
            atom = mol.GetAtomWithIdx(atom_idx)
            n_in_ring = sum(
                1
                for nb in atom.GetNeighbors()
                if nb.GetIdx() in ring_set
                and mol.GetBondBetweenAtoms(atom_idx, nb.GetIdx()).IsInRing()
            )
            if n_in_ring != 2:
                ok = False
                break
        if ok:
            return True
    return False
