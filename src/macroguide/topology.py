"""Vietoris-Rips persistence, and the parts of a diagram the guidance needs."""

from __future__ import annotations

from typing import List, NamedTuple, Sequence

import torch
from torch_topological.nn import VietorisRipsComplex

__all__ = ["vr_persistence", "top_h1_features", "long_h0_edges", "RingFeature"]


# One layer, reused: it holds no per-call state
_VR_LAYER = VietorisRipsComplex(
    dim=1,          # H0 and H1, which is all the guidance reads
    p=2,
    threshold=torch.inf,
    keep_infinite_features=False,
)


class RingFeature(NamedTuple):
    """One H1 feature, with birth/death recomputed from the coordinates.

    The persistence diagram is detached from the autograd graph, so each
    critical value is re-derived as the distance between the two atoms that
    realise it, which carries gradient back to positions.
    """

    birth: torch.Tensor  # scalar
    death: torch.Tensor  # scalar


def vr_persistence(xyz: Sequence[torch.Tensor]):
    """Run VR persistence on a batch of point clouds.

    Returns one entry per molecule; entry ``[0]`` is H0 and ``[1]`` is H1.
    """
    return _VR_LAYER(xyz)


def top_h1_features(
    coords: torch.Tensor,
    h1_info,
    n_rings: int,
) -> List[RingFeature]:
    """The ``n_rings`` longest-lived H1 features of one molecule.

    Features are ranked by death time: the largest ring is the one that
    persists furthest up the filtration. Returns fewer than ``n_rings`` entries,
    possibly none, when the molecule has fewer H1 features.
    """
    pairing = h1_info.pairing
    diagram = h1_info.diagram

    n_available = len(pairing)
    if n_available == 0 or diagram.numel() == 0:
        return []

    deaths = diagram[:, 1]
    k = min(n_rings, n_available)
    order = torch.topk(deaths, k=k).indices

    features = []
    for idx in order:
        # pairing rows are [birth_u, birth_v, death_u, death_v]; recompute the
        # two critical distances so they carry gradient
        pair = pairing[idx]
        birth = torch.norm(coords[pair[1]] - coords[pair[0]])
        death = torch.norm(coords[pair[3]] - coords[pair[2]])
        features.append(RingFeature(birth=birth, death=death))
    return features


def long_h0_edges(coords: torch.Tensor, h0_info, l_star: float):
    """Distances of H0 features that die later than ``l_star``.

    Each over-long H0 death is two components merging across a gap wider than
    ``l_star``. Only the atom further from the molecule's centroid moves, so the
    guidance pulls stragglers inward instead of collapsing the whole cloud.

    Returns a 1-D tensor of the offending distances, empty if there are none.
    """
    diagram = torch.as_tensor(
        h0_info.diagram, device=coords.device, dtype=coords.dtype
    )
    pairing = torch.as_tensor(h0_info.pairing, device=coords.device, dtype=torch.long)

    if diagram.numel() == 0:
        return coords.new_zeros(0)

    mask = diagram[:, 1] > l_star
    if not torch.any(mask):
        return coords.new_zeros(0)

    edges = pairing[mask, 1:3]  # (K, 2): the (u, v) that merged
    u, v = edges[:, 0], edges[:, 1]

    centroid = coords.mean(0, keepdim=True)
    radial = torch.cdist(coords, centroid).squeeze(1)

    outer = torch.where(radial[u] >= radial[v], u, v)
    inner = torch.where(radial[u] >= radial[v], v, u)

    moving = coords[outer]
    anchored = coords[inner].detach()
    return torch.norm(moving - anchored, dim=1)
