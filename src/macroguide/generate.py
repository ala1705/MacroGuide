"""Sampling to rdmols, without the decode and reconstruct boilerplate.

``scripts/sample_moldiff.py`` and ``scripts/sample_molsnapper.py`` write run
directories and metrics; this is the same sampling path with the molecules
handed straight back, for a notebook or a quick script.
"""

from __future__ import annotations

from typing import List, Optional

from rdkit import Chem

from .metrics.populations import Population, build_populations

__all__ = ["load_model", "sample_molecules", "sample_in_pocket", "successful"]


def successful(mols) -> List[Chem.Mol]:
    """The valid, connected members of ``mols``.

    Keep the full list for ``evaluate``, which counts the failures; use this for
    anything that needs molecules to look at.
    """
    return build_populations(mols).mols(Population.SUCCESSFUL)


def sample_molecules(
    model,
    featurizer,
    n_atoms: int,
    n_graphs: int = 4,
    device: str = "cuda:0",
    guidance=None,
    keep: Optional[int] = None,
) -> List[Optional[Chem.Mol]]:
    """Sample molecules and reconstruct them.

    Returns every attempt, with ``None`` where reconstruction failed, since
    ``evaluate`` needs the failures to compute validity and connectivity. With
    ``keep`` set, batches of ``n_graphs`` are drawn until that many come back
    valid and connected, so the result can be longer than ``keep``.
    """
    from MolDiff.utils.reconstruct import (
        MolReconsError,
        reconstruct_from_generated_with_edges,
    )
    from MolDiff.utils.sample import seperate_outputs
    from MolDiff.utils.transforms import make_data_placeholder

    out: List[Optional[Chem.Mol]] = []
    while True:
        batch = make_data_placeholder(
            n_graphs=n_graphs, device=device, n_atoms=n_atoms)
        raw = model.sample(
            n_graphs=n_graphs,
            batch_node=batch["batch_node"],
            halfedge_index=batch["halfedge_index"],
            batch_halfedge=batch["batch_halfedge"],
            guidance=guidance,
        )
        raw = {k: [v.cpu().numpy() for v in vs] for k, vs in raw.items()}
        per_mol = seperate_outputs(
            raw, n_graphs,
            batch["batch_node"].cpu().numpy(),
            batch["halfedge_index"].cpu().numpy(),
            batch["batch_halfedge"].cpu().numpy(),
        )
        for one in per_mol:
            info = featurizer.decode_output(
                one["pred"][0], one["pred"][1], one["pred"][2],
                one["halfedge_index"])
            try:
                out.append(reconstruct_from_generated_with_edges(info))
            except MolReconsError:
                out.append(None)

        if keep is None or len(successful(out)) >= keep:
            return out


def load_model(checkpoint: str, device: str = "cuda:0", in_pocket: bool = False):
    """Load a base model and its featurizer from a checkpoint.

    ``in_pocket`` selects MolSnapper's class, which reuses the same weights and
    adds pocket conditioning at sampling time. Returns
    ``(model, featurizer, train_config)``; the train config carries
    ``chem.atomic_numbers``, which the pocket loaders need.
    """
    import torch

    from MolDiff.utils.transforms import FeaturizeMol

    if in_pocket:
        from MolSnapper.models.model import MolDiff as ModelClass
    else:
        from MolDiff.models.model import MolDiff as ModelClass

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    train_config = ckpt["config"]
    featurizer = FeaturizeMol(
        train_config.chem.atomic_numbers,
        train_config.chem.mol_bond_types,
        use_mask_node=train_config.transform.use_mask_node,
        use_mask_edge=train_config.transform.use_mask_edge,
    )
    model = ModelClass(
        config=train_config.model,
        num_node_types=featurizer.num_node_types,
        num_edge_types=featurizer.num_edge_types,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, featurizer, train_config


def sample_in_pocket(
    model,
    featurizer,
    pocket,
    n_atoms: int,
    n_graphs: int = 1,
    device: str = "cuda:0",
    guidance=None,
    clash_rate: float = 0.1,
    keep: Optional[int] = None,
):
    """Sample molecules inside a pocket, as ``(molecules, centre)``.

    Like ``sample_molecules``, the list is every attempt with ``None`` where
    reconstruction failed. ``centre`` shifts the molecules from the recentred
    frame back into the protein's.

    Reconstruction keeps only the largest fragment, matching
    ``scripts/sample_molsnapper.py``, so a molecule can come back an atom short
    where an atom held at a reference point never bonded in.
    """
    from .viz.trajectory import trajectories_in_pocket_from_model

    out: List[Optional[Chem.Mol]] = []
    centre = None
    while True:
        trajs, centre = trajectories_in_pocket_from_model(
            model, featurizer, pocket, n_atoms=n_atoms, n_graphs=n_graphs,
            device=device, guidance=guidance, clash_rate=clash_rate)
        out += [t.final_rdmol() for t in trajs]
        if keep is None or len(successful(out)) >= keep:
            return out, centre
