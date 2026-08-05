"""Element identities and colours.

The samplers work in an atom-type *index* space, not element symbols: the node
vocabulary is ``[6, 7, 8, 9, 15, 16, 17]`` (C N O F P S Cl) with one extra
"mask"/ghost class appended.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


__all__ = [
    "ATOMIC_NUMBERS",
    "SYMBOLS",
    "CPK_COLORS",
    "GHOST_COLOR",
    "frame_atom_types",
]


# The MolDiff / MolSnapper node vocabulary, in order. Index 7 (one past the end)
# is the mask/ghost class the diffusion process uses.
ATOMIC_NUMBERS = [6, 7, 8, 9, 15, 16, 17]
_Z_TO_SYMBOL = {6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl"}
SYMBOLS = [_Z_TO_SYMBOL[z] for z in ATOMIC_NUMBERS]

# Standard CPK hex colours
CPK_COLORS = {
    "C": "#909090",
    "N": "#3050F8",
    "O": "#FF0D0D",
    "F": "#90E050",
    "P": "#FF8000",
    "S": "#FFFF30",
    "Cl": "#1FF01F",
    "H": "#FFFFFF",
}

# A ghost/mask atom: the model has not committed to an element yet
GHOST_COLOR = "#D9DEE8"


def frame_atom_types(
    node_onehot: np.ndarray,
    num_element: int = len(ATOMIC_NUMBERS),
    ghost_mode: str = "ghost",
) -> Tuple[List[str], np.ndarray]:
    """Turn one trajectory frame's node block into symbols and a ghost mask.

    Parameters
    ----------
    node_onehot:
        ``(N, num_node_types)`` one-hot (or logit) block for a single frame.
    num_element:
        Number of real element classes; columns beyond it are the mask class.
    ghost_mode:
        How to treat atoms whose argmax is the mask class:

        ``"ghost"``    keep them, symbol ``"*"``, flagged in the mask so the
                       view can colour them apart (the default).
        ``"resolved"`` relabel them as their most-likely *real* element
                       (argmax over the real columns only), not flagged as
                       ghost.
        ``"hide"``     keep the ghost flag but leave the symbol ``"*"``; the
                       backend drops them until they resolve.

    Returns
    -------
    (symbols, ghost_mask) with ``len(symbols) == N`` and a boolean mask of the
    same length.  ``symbols`` are element strings; ghost atoms are ``"*"``
    except under ``"resolved"``.
    """
    if ghost_mode not in ("ghost", "resolved", "hide"):
        raise ValueError(
            f"ghost_mode must be 'ghost', 'resolved' or 'hide', got {ghost_mode!r}"
        )

    node_onehot = np.asarray(node_onehot)
    hard_type = np.argmax(node_onehot, axis=-1)
    ghost_mask = hard_type >= num_element

    if ghost_mode == "resolved":
        # Never assign the mask class: argmax over the real columns only
        resolved_type = np.argmax(node_onehot[:, :num_element], axis=-1)
        symbols = [SYMBOLS[t] for t in resolved_type]
        return symbols, np.zeros(len(symbols), dtype=bool)

    symbols = [
        "*" if is_ghost else SYMBOLS[t]
        for t, is_ghost in zip(hard_type, ghost_mask)
    ]
    return symbols, ghost_mask
