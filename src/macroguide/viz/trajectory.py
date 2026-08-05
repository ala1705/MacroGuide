"""The denoising trajectory, as something you can draw.

``model.sample()`` returns ``[node_traj, pos_traj, halfedge_traj]`` with time
on axis 0. ``Trajectory`` wraps that (for one molecule) and exposes a ``Frame``
at any step, resolving atom types and bonds the way the caller asks. Every
view consumes the same ``Frame``, so the ghost-atom and bond logic is defined
here once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .elements import ATOMIC_NUMBERS, SYMBOLS, frame_atom_types

__all__ = [
    "bond_cutoff",
    "Frame",
    "Trajectory",
    "single_trajectory_from_model",
    "single_trajectory_in_pocket_from_model",
    "trajectories_in_pocket_from_model",
]


# Covalent radii (Angstrom) for the vocabulary, for distance-based bonds
# Two atoms are bonded if their separation is under (r_i + r_j) * tolerance.
_COVALENT = {"C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
             "P": 1.07, "S": 1.05, "Cl": 1.02, "*": 0.75}
_BOND_TOLERANCE = 1.3


@dataclass
class Frame:
    """One step of a trajectory, ready to render."""

    symbols: List[str]          # element symbol per atom; "*" for a ghost
    coords: np.ndarray          # (N, 3)
    ghost_mask: np.ndarray      # (N,) bool; True where the atom is a ghost
    bonds: List[Tuple[int, int, int]]  # (i, j, order); order 1 for geometric
    step: int                   # denoising step index (0 = pure noise)
    ghost_mode: str = "ghost"   # how ghosts were resolved (drives visibility)

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    def visible(self) -> np.ndarray:
        """Mask of atoms a backend should draw.

        Only ``ghost_mode='hide'`` drops atoms (the still-ghost ones); under
        ``'ghost'`` they are drawn (translucent, via ``ghost_mask``) and under
        ``'resolved'`` there are no ghosts left.
        """
        if self.ghost_mode == "hide":
            return ~np.asarray(self.ghost_mask, dtype=bool)
        return np.ones(self.n_atoms, dtype=bool)


def bond_cutoff(sym_a: str, sym_b: str, tolerance: float = _BOND_TOLERANCE) -> float:
    """Distance beyond which two atoms are too far apart to draw as bonded."""
    return (_COVALENT.get(sym_a, 0.75) + _COVALENT.get(sym_b, 0.75)) * tolerance


def _geometric_bonds(symbols, coords, tolerance=_BOND_TOLERANCE):
    """Distance-based bonds, so a point cloud visibly closes a ring."""
    n = len(symbols)
    if n < 2:
        return []
    radii = np.array([_COVALENT.get(s, 0.75) for s in symbols])
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    cutoff = (radii[:, None] + radii[None, :]) * tolerance
    bonds = []
    for i in range(n):
        for j in range(i + 1, n):
            if 0.1 < dist[i, j] <= cutoff[i, j]:
                bonds.append((i, j, 1))
    return bonds


class Trajectory:
    """A single molecule's denoising path.

    ``node_traj`` ``(T, N, num_node_types)``, ``pos_traj`` ``(T, N, 3)``,
    ``halfedge_traj`` ``(T, E, num_edge_types)``, plus the half-edge index and
    the featurizer needed to decode a real rdmol from the final frame.

    ``largest_frag`` picks which base model's reconstruction ``final_rdmol``
    uses; see there.
    """

    def __init__(
        self,
        node_traj: np.ndarray,
        pos_traj: np.ndarray,
        halfedge_traj: Optional[np.ndarray] = None,
        halfedge_index: Optional[np.ndarray] = None,
        featurizer=None,
        num_element: int = len(ATOMIC_NUMBERS),
        largest_frag: bool = False,
    ):
        self.node_traj = np.asarray(node_traj)
        self.pos_traj = np.asarray(pos_traj)
        self.halfedge_traj = None if halfedge_traj is None else np.asarray(halfedge_traj)
        self.halfedge_index = None if halfedge_index is None else np.asarray(halfedge_index)
        self.featurizer = featurizer
        self.num_element = num_element
        self.largest_frag = largest_frag
        if len(self.node_traj) != len(self.pos_traj):
            raise ValueError("node_traj and pos_traj must have the same length")

    def __len__(self) -> int:
        return len(self.pos_traj)

    # -- construction ----------------------------------------------------

    @classmethod
    def from_sample_output(
        cls,
        outputs: dict,
        n_graphs: int,
        batch_node,
        halfedge_index,
        batch_halfedge,
        featurizer=None,
        mol_index: int = 0,
        num_element: int = len(ATOMIC_NUMBERS),
        largest_frag: bool = False,
    ) -> "Trajectory":
        """Pull one molecule's trajectory out of a raw ``model.sample`` output.

        Reuses ``seperate_outputs`` so the batch-splitting logic is not
        duplicated.  ``outputs`` values may be tensors or numpy arrays.
        """
        # Import lazily to avoid a hard dependency on the base model at module load
        try:
            from MolDiff.utils.sample import seperate_outputs
        except ImportError:
            from MolSnapper.utils.sample import seperate_outputs

        def _np(x):
            return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

        outputs = {k: [_np(v) for v in vs] for k, vs in outputs.items()}
        per_mol = seperate_outputs(
            outputs, n_graphs, _np(batch_node), _np(halfedge_index), _np(batch_halfedge)
        )
        one = per_mol[mol_index]
        node_traj, pos_traj, halfedge_traj = one["traj"]
        return cls(
            node_traj=node_traj,
            pos_traj=pos_traj,
            halfedge_traj=halfedge_traj,
            halfedge_index=one["halfedge_index"],
            featurizer=featurizer,
            num_element=num_element,
            largest_frag=largest_frag,
        )

    @classmethod
    def from_saved(cls, path: str, featurizer=None,
                   num_element: int = len(ATOMIC_NUMBERS),
                   largest_frag: bool = False) -> "Trajectory":
        """Load a trajectory written by ``--save_trajectory``.

        Set ``largest_frag`` for one from ``scripts/sample_molsnapper.py``, so
        the molecule is reconstructed the way that sampler does. Those files
        carry a ``centre`` key, which the unconditional ones do not.
        """
        import torch

        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            node_traj=np.asarray(data["node_traj"]),
            pos_traj=np.asarray(data["pos_traj"]),
            halfedge_traj=np.asarray(data.get("halfedge_traj"))
            if data.get("halfedge_traj") is not None else None,
            halfedge_index=np.asarray(data.get("halfedge_index"))
            if data.get("halfedge_index") is not None else None,
            featurizer=featurizer,
            num_element=num_element,
            largest_frag=largest_frag,
        )

    # -- frames ----------------------------------------------------------

    def frame(self, t: int, ghost_mode: str = "ghost", bonds: str = "geometric") -> Frame:
        """The renderable frame at step ``t``.

        ``bonds`` is one of ``"geometric"`` (distance-based, shows the ring
        closing), ``"decoded"`` (the model's own bond beliefs at ``t``, from
        ``halfedge_traj``), ``"final"`` (the bonds of the final decoded
        molecule, held fixed), or ``None``.
        """
        t = t % len(self)
        symbols, ghost_mask = frame_atom_types(
            self.node_traj[t], self.num_element, ghost_mode
        )
        return self._assemble(t, symbols, ghost_mask, ghost_mode, bonds)

    def _assemble(self, t, symbols, ghost_mask, ghost_mode, bonds) -> Frame:
        """A ``Frame`` from already-resolved symbols, with bonds to match."""
        coords = np.asarray(self.pos_traj[t], dtype=float)

        if bonds == "geometric":
            bond_list = _geometric_bonds(symbols, coords)
        elif bonds == "decoded":
            bond_list = self._decoded_bonds(t)
        elif bonds == "final":
            bond_list = self._final_bonds()
        elif bonds is None:
            bond_list = []
        else:
            raise ValueError(f"unknown bonds mode {bonds!r}")

        return Frame(symbols=symbols, coords=coords, ghost_mask=ghost_mask,
                     bonds=bond_list, step=t, ghost_mode=ghost_mode)

    def frames(self, ghost_mode="ghost", bonds="geometric", n=None) -> List[Frame]:
        """A list of frames, optionally subsampled to ``n`` roughly-even steps."""
        total = len(self)
        if n is None or n >= total:
            indices = range(total)
        else:
            indices = np.linspace(0, total - 1, n).round().astype(int)
        return [self.frame(int(t), ghost_mode, bonds) for t in indices]

    def _decoded_bonds(self, t: int) -> List[Tuple[int, int, int]]:
        if self.halfedge_traj is None or self.halfedge_index is None:
            return []
        edge_probs = self.halfedge_traj[t]
        edge_type = np.argmax(edge_probs, axis=-1)
        bonds = []
        for e, order in enumerate(edge_type):
            if order > 0:  # 0 = no bond; higher = single/double/... (or mask)
                i, j = int(self.halfedge_index[0, e]), int(self.halfedge_index[1, e])
                bonds.append((i, j, int(order)))
        return bonds

    def _final_bonds(self) -> List[Tuple[int, int, int]]:
        """Bond orders of the final molecule, indexed like the trajectory.

        Reconstructed with every fragment kept, whatever ``largest_frag`` says.
        Dropping a fragment renumbers the atoms, and these indices are used
        against frames that still hold all of them. Returns nothing if the
        counts differ anyway, so a misaligned bond is never drawn.
        """
        mol = self._reconstruct(largest_frag=False)
        if mol is None or mol.GetNumAtoms() != self.pos_traj.shape[1]:
            return []
        from rdkit import Chem
        kept = Chem.Mol(mol)
        try:
            Chem.Kekulize(kept, clearAromaticFlags=True)   # benzene gets real doubles
        except Exception:
            kept = mol
        return [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble()))
                for b in kept.GetBonds()]

    def _reconstruct(self, largest_frag: bool):
        """Decode the final frame into an rdmol, or ``None`` if it cannot.

            False   MolDiff's reconstruction, every fragment kept
            True    MolSnapper's, which keeps only the largest fragment
        """
        if self.featurizer is None or self.halfedge_index is None:
            return None

        if largest_frag:
            from MolSnapper.utils.reconstruct import (
                reconstruct_from_generated_with_edges,
            )
        else:
            from MolDiff.utils.reconstruct import (
                reconstruct_from_generated_with_edges,
            )

        try:
            mol_info = self.featurizer.decode_output(
                pred_node=self.node_traj[-1],
                pred_pos=self.pos_traj[-1],
                pred_halfedge=self.halfedge_traj[-1],
                halfedge_index=self.halfedge_index,
            )
            return reconstruct_from_generated_with_edges(mol_info)
        except Exception:
            return None

    def final_rdmol(self):
        """The molecule this trajectory produced, reconstructed like the sampler.

        The pocket path sets ``largest_frag``: conditioning holds an atom at a
        reference point that often never bonds into the main fragment, so
        MolDiff's reconstruction returns a molecule whose SMILES contains a '.',
        and a caller filtering on that would reject most of what it generates.
        ``scripts/sample_molsnapper.py`` uses MolSnapper's for the same reason.
        """
        return self._reconstruct(self.largest_frag)


def single_trajectory_from_model(
    model,
    featurizer,
    n_atoms: int,
    device: str = "cuda:0",
    guidance=None,
    num_element: int = len(ATOMIC_NUMBERS),
) -> Trajectory:
    """Sample one molecule and return its ``Trajectory``.

    A thin convenience for the notebook: makes a size-1 batch, runs
    ``model.sample``, and wraps the result. Reuses ``make_data_placeholder``.

    Note there is no ``bond_predictor`` argument: the macrocycle guidance is
    position-only (persistent homology), so the bond predictor plays no part in
    it. Bonds shown come from the model's own edge-diffusion channel.
    """
    try:
        from MolDiff.utils.transforms import make_data_placeholder
    except ImportError:
        from MolSnapper.utils.transforms import make_data_placeholder

    batch = make_data_placeholder(n_graphs=1, device=device, n_atoms=n_atoms)
    outputs = model.sample(
        n_graphs=1,
        batch_node=batch["batch_node"],
        halfedge_index=batch["halfedge_index"],
        batch_halfedge=batch["batch_halfedge"],
        guidance=guidance,
    )
    return Trajectory.from_sample_output(
        outputs, 1, batch["batch_node"], batch["halfedge_index"],
        batch["batch_halfedge"], featurizer=featurizer, num_element=num_element,
    )


def trajectories_in_pocket_from_model(
    model,
    featurizer,
    pocket,
    n_atoms: int,
    n_graphs: int = 1,
    device: str = "cuda:0",
    guidance=None,
    clash_rate: float = 0.1,
    num_element: int = len(ATOMIC_NUMBERS),
) -> Tuple[List["Trajectory"], np.ndarray]:
    """Sample ``n_graphs`` molecules inside a pocket, as ``(trajectories, centre)``.

    ``pocket`` is a ``macroguide.pockets.PocketReference`` (build one with
    ``load_single_pocket`` / ``pocket_from_loader_item``). Mirrors
    ``single_trajectory_from_model`` but conditions on the pocket via
    ``model.sample_in_pocket``.

    The returned trajectory's coordinates are in the pharmacophore-recentred
    frame; adding ``centre`` (the reference centroid) shifts them back into the
    pocket's original coordinate frame.
    """
    import torch

    try:
        from MolSnapper.utils.transforms import make_data_placeholder
    except ImportError:
        from MolDiff.utils.transforms import make_data_placeholder
    from ..pockets import prepare_pharma_batch

    centre = pocket.pharma_coords.mean(0)
    if pocket.pharma_coords.shape[0] == 1:            # jitter a single point
        centre = centre + torch.randn_like(centre)
    pharma_c = pocket.pharma_coords - centre          # CPU, recentred
    pocket_x = (pocket.pocket_x - centre).to(device)

    batch = make_data_placeholder(n_graphs=n_graphs, device=device, n_atoms=n_atoms)
    batch_node = batch["batch_node"]
    ref_coords, ref_type = prepare_pharma_batch(
        pharma_c, pocket.family_labels, batch_node, device)
    ref_mask = (ref_coords.sum(dim=-1) != 0).to(device)

    outputs = model.sample_in_pocket(
        n_graphs=n_graphs,
        batch_node=batch_node,
        halfedge_index=batch["halfedge_index"],
        batch_halfedge=batch["batch_halfedge"],
        guidance=guidance,
        ref_coords=ref_coords,
        ref_mask=ref_mask,
        ref_type=ref_type,
        condition_clash=True,
        pocket_x=pocket_x,
        clash_rate=clash_rate,
    )
    trajs = [
        Trajectory.from_sample_output(
            outputs, n_graphs, batch_node, batch["halfedge_index"],
            batch["batch_halfedge"], featurizer=featurizer, mol_index=i,
            num_element=num_element, largest_frag=True,
        )
        for i in range(n_graphs)
    ]
    return trajs, centre.cpu().numpy()


def single_trajectory_in_pocket_from_model(*args, **kwargs):
    """One in-pocket trajectory, as ``(trajectory, centre)``.

    A wrapper over ``trajectories_in_pocket_from_model``.
    """
    kwargs.pop("n_graphs", None)
    trajs, centre = trajectories_in_pocket_from_model(*args, n_graphs=1, **kwargs)
    return trajs[0], centre
