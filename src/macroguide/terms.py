"""The three topological penalty terms.

Each function takes the batch of point clouds plus the persistence output and
returns a scalar loss.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from .config import H0DeathConfig, H1BirthConfig, H1DeathConfig
from .topology import long_h0_edges, top_h1_features

__all__ = ["h1_birth_loss", "h1_death_loss", "h0_death_loss", "window_hinge"]


def window_hinge(value: torch.Tensor, low: float, high: float, power: float):
    """Penalty for ``value`` falling outside ``[low, high]``, zero inside it."""
    below = F.relu(low - value)
    above = F.relu(value - high)
    return (below + above).pow(power)


def h1_birth_loss(
    coords_batch: Sequence[torch.Tensor],
    persistence,
    cfg: H1BirthConfig,
    n_rings: int,
) -> torch.Tensor:
    """Guided rings should be born at or below ``l_star``.

    A cycle's birth is the longest edge needed to close it. Above ``l_star``
    that edge exceeds bonding distance, so the cycle is one in the Vietoris-Rips
    complex but not a chemical ring. The penalty pushes birth down to
    ``l_star``.
    """
    total = coords_batch[0].new_tensor(0.0)
    for coords, info in zip(coords_batch, persistence):
        for feature in top_h1_features(coords, info[1], n_rings):
            total = total + F.relu(feature.birth - cfg.l_star).pow(cfg.power)
    return cfg.weight * total


def h1_death_loss(
    coords_batch: Sequence[torch.Tensor],
    persistence,
    cfg: H1DeathConfig,
    n_rings: int,
) -> torch.Tensor:
    """Guided rings should die inside the target window; this sets ring size."""
    total = coords_batch[0].new_tensor(0.0)
    for coords, info in zip(coords_batch, persistence):
        for feature in top_h1_features(coords, info[1], n_rings):
            total = total + window_hinge(
                feature.death, cfg.d_min, cfg.d_max, cfg.power
            )
    return cfg.weight * total


def h0_death_loss(
    coords_batch: Sequence[torch.Tensor],
    persistence,
    cfg: H0DeathConfig,
) -> torch.Tensor:
    """No component should need a gap wider than ``l_star`` to merge.

    Unlike the H1 terms this looks at every offending feature, not just the
    top few: any one of them is a fragmented molecule.
    """
    total = coords_batch[0].new_tensor(0.0)
    for coords, info in zip(coords_batch, persistence):
        distances = long_h0_edges(coords, info[0], cfg.l_star)
        if distances.numel() == 0:
            continue
        total = total + F.relu(distances - cfg.l_star).pow(cfg.power).sum()
    return cfg.weight * total
