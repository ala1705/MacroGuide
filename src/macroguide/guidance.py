"""MacroGuide: topological guidance for diffusion-based molecule generation.

The single entry point both base models call. Converts the batched node
positions into per-molecule point clouds, evaluates whichever topological terms
the config enables, and returns the displacement to add to the denoised
positions.

The H1 and H0 gradients are taken separately so the clamp applies to H0 alone.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from .config import GuidanceConfig
from .terms import h0_death_loss, h1_birth_loss, h1_death_loss
from .topology import vr_persistence

__all__ = ["MacroGuide", "split_by_molecule"]


def split_by_molecule(
    pos: torch.Tensor, batch_node: torch.Tensor
) -> List[torch.Tensor]:
    """Split a flat ``(n_nodes, 3)`` position tensor into per-molecule clouds."""
    return [pos[batch_node == i] for i in batch_node.unique(sorted=True)]


class MacroGuide:
    """Callable guidance module built from a ``GuidanceConfig``."""

    def __init__(self, config: GuidanceConfig):
        self.config = config

    # -- scheduling ------------------------------------------------------

    def active_at(self, step: int) -> bool:
        """Whether guidance applies at this denoising step.

        ``step`` counts down from the total number of steps, so ``step <
        from_step`` means "we have entered the guided part of the trajectory".
        """
        cfg = self.config
        if not cfg.is_active:
            return False
        return step < cfg.from_step and step % cfg.every == 0

    # -- the guidance itself ---------------------------------------------

    def delta(
        self,
        pos_in: torch.Tensor,
        batch_node: torch.Tensor,
    ) -> torch.Tensor:
        """Displacement to add to the predicted positions.

        The caller supplies ``pos_in`` as a leaf tensor with
        ``requires_grad=True``, inside ``torch.enable_grad()``.
        """
        cfg = self.config
        if not cfg.is_active:
            return torch.zeros_like(pos_in)

        coords_batch = split_by_molecule(pos_in, batch_node)
        if not coords_batch:
            return torch.zeros_like(pos_in)

        persistence = vr_persistence(coords_batch)
        n_rings = cfg.n_large_rings

        # --- H1: ring birth and ring size ---
        h1_loss = pos_in.new_tensor(0.0)
        if cfg.h1_birth.enabled:
            h1_loss = h1_loss + h1_birth_loss(
                coords_batch, persistence, cfg.h1_birth, n_rings
            )
        if cfg.h1_death.enabled:
            h1_loss = h1_loss + h1_death_loss(
                coords_batch, persistence, cfg.h1_death, n_rings
            )
        grad_h1 = self._grad(h1_loss, pos_in)

        # --- H0: stay connected ---
        grad_h0 = torch.zeros_like(pos_in)
        if cfg.h0_death.enabled:
            h0_loss = h0_death_loss(coords_batch, persistence, cfg.h0_death)
            grad_h0 = self._grad(h0_loss, pos_in)
            # Clamp then scale
            if cfg.h0_death.clamp is not None:
                limit = abs(cfg.h0_death.clamp)
                grad_h0 = torch.clamp(grad_h0, -limit, limit)
            if cfg.h0_death.scale != 1.0:
                grad_h0 = grad_h0 * cfg.h0_death.scale

        delta = -(grad_h1 + grad_h0)
        return delta * cfg.strength

    @staticmethod
    def _grad(loss: torch.Tensor, pos_in: torch.Tensor) -> torch.Tensor:
        """Gradient of ``loss`` w.r.t. positions, or zeros if the term is inert."""
        if not loss.requires_grad or float(loss) == 0.0:
            return torch.zeros_like(pos_in)
        return torch.autograd.grad(loss, pos_in, retain_graph=True)[0]

    # -- convenience ------------------------------------------------------

    @classmethod
    def from_config_dict(cls, raw) -> "MacroGuide":
        return cls(GuidanceConfig.from_dict(raw))

    def __repr__(self) -> str:
        return f"MacroGuide({self.config.describe()})"


def build_guidance(raw) -> Optional[MacroGuide]:
    """Build guidance from a config block, or ``None`` if it is disabled."""
    guide = MacroGuide.from_config_dict(raw)
    return guide if guide.config.is_active else None
