"""Visualization tools for MacroGuide.

Interactive, in-notebook views built on py3Dmol, all consuming the same
``Trajectory``/``Frame``: drag to rotate, scroll to zoom.

    from macroguide.viz import (
        show_molecule, animate_trajectory, show_pocket, Trajectory,
    )
"""

from .elements import CPK_COLORS, SYMBOLS, frame_atom_types
from .molecule import grid_2d, show_molecule
from .pocket import load_ref_points, shifted_mol, show_pocket
from .trajectory import (
    Frame, Trajectory, single_trajectory_from_model,
    single_trajectory_in_pocket_from_model, trajectories_in_pocket_from_model,
)
from .view3d import animate_trajectory

__all__ = [
    # data
    "Trajectory",
    "Frame",
    "single_trajectory_from_model",
    "single_trajectory_in_pocket_from_model",
    "trajectories_in_pocket_from_model",
    # interactive (py3Dmol)
    "show_molecule",
    "grid_2d",
    "animate_trajectory",
    "show_pocket",
    "load_ref_points",
    "shifted_mol",
    # helpers
    "frame_atom_types",
    "CPK_COLORS",
    "SYMBOLS",
]
