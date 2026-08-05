"""Pocket-conditioning references for MolSnapper sampling.

A pocket-conditioned run is anchored to a set of reference points (coordinates
+ per-point type) plus the pocket's heavy-atom coordinates. There are two ways to
build that reference set, both yielding a ``PocketReference``:

- ``load_single_pocket``: one pocket from a processed-pocket ``.pkl`` plus a
  reference ``.sdf``. With ``use_pharma=False`` (the default, and what the 1h00
  experiments used) the SDF atoms are the reference points; with
  ``use_pharma=True`` Donor/Acceptor pharmacophore features are extracted from the
  SDF ligand.
- ``pocket_from_loader_item``: one pocket from a ``get_test_dataloader``
  batch element (the crossdocked directory flow), where pharmacophores are
  computed and subsampled per ligand.

``prepare_pharma_batch`` then broadcasts a reference across a generation batch
into the ``(ref_coords, ref_type)`` tensors ``model.sample_in_pocket`` expects.

This is the single home for the logic ported from upstream MolSnapper's
``process_files`` / ``prepare_pharama_bacth``; both the CLI sampler and the demo
notebook build references through here.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

from MolSnapper.utils.utils_pharmacophores import FAMILY_MAPPING, getPharamacophoreCoords

__all__ = [
    "PocketReference",
    "load_single_pocket",
    "pocket_from_loader_item",
    "prepare_pharma_batch",
    "REF_TYPE_CLASSES",
]

# ``ref_type`` is a fixed-width one-hot. 8 covers both the pharmacophore family
# ids (Donor=1 / Acceptor=2) and the element node-type indices used by the
# ``use_pharma=False`` reference-point mode. Matches the upstream hard-coding.
REF_TYPE_CLASSES = 8


@dataclass
class PocketReference:
    """One pocket's conditioning inputs, in the original (pocket) coordinate frame."""

    uuid: str
    pharma_coords: torch.Tensor            # (P, 3) reference-point coordinates
    family_labels: torch.Tensor            # (P,)   integer family/element label per point
    pocket_x: torch.Tensor                 # (N, 3) pocket heavy-atom coordinates
    n_atoms: Optional[int] = None          # molecule size to generate (None: caller decides)
    protein_path: Optional[str] = None     # protein PDB, for viz / protein-aware metrics

    # What ``family_labels`` means differs by construction mode:
    # ``element`` holds node-type indices for the reference SDF's own atoms;
    # ``family`` holds Donor/Acceptor pharmacophore family ids.
    
    label_space: str = "element"
    atomic_nums: Optional[torch.Tensor] = None   # (P,) reference atomic numbers


def _float_tensor(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def load_single_pocket(pocket_path, ref_path, atomic_numbers, use_pharma=False,
                       uuid=None, protein_path=None, n_atoms=None) -> PocketReference:
    """Build a ``PocketReference`` from a processed-pocket pkl and a reference SDF.

    Ports upstream MolSnapper ``process_files``. ``use_pharma=False`` uses the SDF
    atoms verbatim as reference points (elements become node-type indices via
    ``atomic_numbers``); ``use_pharma=True`` extracts Donor/Acceptor features from
    the SDF ligand.
    """
    mol = Chem.SDMolSupplier(ref_path)[0]
    if mol is None:
        raise ValueError(f"Could not read a molecule from {ref_path!r}")

    if use_pharma:
        _, _, all_coords = getPharamacophoreCoords(mol)
        perm = np.random.permutation(len(all_coords["Coords"]))
        coords = np.array(all_coords["Coords"])[perm]
        positions, unique_idx = np.unique(coords, axis=0, return_index=True)
        family = np.array([FAMILY_MAPPING[f] for f in all_coords["Family"]])
        node_type = family[perm][unique_idx]
        label_space, atomic_nums = "family", None
    else:
        ele_to_nodetype = {ele: i for i, ele in enumerate(atomic_numbers)}
        node_type = np.array([ele_to_nodetype[a.GetAtomicNum()] for a in mol.GetAtoms()])
        positions = mol.GetConformer().GetPositions()
        label_space = "element"
        atomic_nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])

    with open(pocket_path, "rb") as fh:
        pocket_data = pickle.load(fh)
    pocket_x = np.asarray(pocket_data[0]["full_coord"])

    if uuid is None:
        uuid = os.path.splitext(os.path.basename(pocket_path))[0]

    return PocketReference(
        uuid=str(uuid),
        pharma_coords=_float_tensor(positions),
        family_labels=_float_tensor(node_type),
        pocket_x=_float_tensor(pocket_x),
        n_atoms=n_atoms,
        protein_path=protein_path,
        label_space=label_space,
        atomic_nums=(None if atomic_nums is None
                     else torch.as_tensor(atomic_nums, dtype=torch.long)),
    )


def pocket_from_loader_item(data, protein_path=None) -> PocketReference:
    """Build a ``PocketReference`` from one ``get_test_dataloader`` batch element.

    The loader computes Donor/Acceptor pharmacophores per reference ligand, so
    the labels are family ids with no per-point elements. Pharmacophore
    satisfaction is not defined for these, and the metric skips them.
    """
    return PocketReference(
        uuid=str(data["uuid"][0]),
        pharma_coords=_float_tensor(data["pharamacophore_coords"][0]),
        family_labels=_float_tensor(data["family_labels"][0]),
        pocket_x=_float_tensor(data["pocket_x"][0]),
        n_atoms=int(data["num_atoms"][0]),
        protein_path=protein_path,
        label_space="family",
    )


def prepare_pharma_batch(x_values, x_label, batch_numbers, device):
    """Broadcast one pocket's reference points across every graph in the batch.

    Each graph gets the reference coords/labels in its leading node slots, zeros
    elsewhere. ``x_values``/``x_label`` are expected on CPU (the accumulator is
    built on CPU, then moved to ``device``). ``ref_type`` is a fixed
    ``REF_TYPE_CLASSES``-wide one-hot.
    """
    x = torch.zeros(len(batch_numbers), 3)
    x_family = torch.zeros(len(batch_numbers))
    end_index = x_values.shape[0]
    prev_batch = None
    for i, batch in enumerate(batch_numbers):
        if batch != prev_batch:
            x[i:i + end_index] = x_values
            x_family[i:i + end_index] = x_label
        prev_batch = batch
    ref_type_one_hot = F.one_hot(x_family.to(torch.int64), REF_TYPE_CLASSES).float().clamp(min=1e-30)
    return x.to(device), ref_type_one_hot.to(device)
