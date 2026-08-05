"""Interactive trajectory animation in a notebook (py3Dmol).

Shows the denoising process as a play-controllable animation.
"""

from __future__ import annotations

from typing import Optional

from .elements import CPK_COLORS, GHOST_COLOR
from .trajectory import Trajectory, bond_cutoff

__all__ = ["animate_trajectory"]


_GHOST_ELEMENT = "He"

# One radius for every sphere, and one colour map covering ghosts and elements.
# 3Dmol resolves a colourscheme per atom while a frame is drawn, so colour
# tracks the animation; anything else in a style is model-wide state.
_SPHERE_RADIUS = 0.38
_STICK_RADIUS = 0.12
_COLOR_SCHEME = {"prop": "elem",
                 "map": {**CPK_COLORS, _GHOST_ELEMENT: GHOST_COLOR}}


def _mol_block(frame) -> str:
    """One frame as a V2000 MOL record, carrying its bond orders.

    XYZ has no bond block, so 3Dmol infers bonds by distance and draws every one
    as single. A bond is written once both its atoms have resolved and have come
    within bonding distance of each other.
    """
    import numpy as np

    visible = frame.visible()
    keep = [i for i in range(frame.n_atoms) if visible[i]]
    remap = {old: new for new, old in enumerate(keep)}
    bonds = []
    for i, j, order in frame.bonds:
        if i not in remap or j not in remap:
            continue
        if frame.ghost_mask[i] or frame.ghost_mask[j]:
            continue
        span = float(np.linalg.norm(np.asarray(frame.coords[i], dtype=float)
                                    - np.asarray(frame.coords[j], dtype=float)))
        if span > bond_cutoff(frame.symbols[i], frame.symbols[j]):
            continue
        bonds.append((remap[i], remap[j], min(int(order), 3)))

    lines = ["", "  macroguide", "",
             f"{len(keep):3d}{len(bonds):3d}  0  0  0  0  0  0  0  0999 V2000"]
    for old in keep:
        x, y, z = frame.coords[old]
        sym = _GHOST_ELEMENT if frame.ghost_mask[old] else frame.symbols[old]
        lines.append(f"{x:10.4f}{y:10.4f}{z:10.4f} {sym:<3} 0  0")
    for i, j, order in bonds:
        lines.append(f"{i + 1:3d}{j + 1:3d}{order:3d}  0")
    lines += ["M  END", "$$$$"]
    return "\n".join(lines)


def animate_trajectory(
    traj: Trajectory,
    ghost_mode: str = "ghost",
    bonds: str = "final",
    n_frames: int = 60,
    width: int = 480,
    height: int = 360,
    interval: int = 120,
    background: str = "white",
    hold_end: float = 1.0,
    zoom: float = 0.8,
    protein_pdb: Optional[str] = None,
    centre=None,
    surface_radius: float = 6.0,
):
    """Animate a denoising trajectory with a play/loop control.

    ``ghost_mode`` and ``bonds`` are passed through to ``Trajectory.frame``
    (see there).  ``n_frames`` subsamples the (typically 1000-step) trajectory
    for a responsive animation.  ``hold_end`` holds the finished molecule for
    that many seconds before the loop restarts.  Returns the py3Dmol view.

    Ghost atoms are drawn pale grey under ``ghost_mode='ghost'`` and omitted
    under ``'hide'``; under ``'resolved'`` every atom already has a real element
    so nothing special happens.

    ``bonds='final'`` takes bond orders from the reconstructed molecule, which is
    kekulised. Each one is drawn only in the frames where its two atoms are close 
    enough to be bonded.
    
    ``zoom`` under 1 pulls the camera back from what ``zoomTo`` picks.

    ``protein_pdb`` draws the pocket around the animation, as a cartoon plus the
    molecular surface of the residues within ``surface_radius`` of the finished
    ligand. It needs ``centre`` from the in-pocket sampler, since the trajectory
    is in the pharmacophore-recentred frame. Early frames are a wide noise
    cloud and may reach outside the pocket.
    """
    import py3Dmol

    frames = traj.frames(ghost_mode=ghost_mode, bonds=bonds, n=n_frames)

    # py3Dmol animates one model shown as multiple frames, fed as concatenated
    # MOL records. Ghosts are written as the placeholder element.
    if protein_pdb is not None and centre is not None:
        import numpy as np

        shift = np.asarray(centre, dtype=float)
        for frame in frames:
            frame.coords = np.asarray(frame.coords, dtype=float) + shift

    blocks = [_mol_block(frame) for frame in frames]

    # Hold the finished molecule by repeating its block before the loop restarts
    n_hold = max(0, round(hold_end * 1000.0 / interval))
    blocks += [blocks[-1]] * n_hold

    view = py3Dmol.view(width=width, height=height)
    view.setBackgroundColor(background)

    traj_sel = {}
    if protein_pdb is not None:
        from .pocket import _lining_serials

        with open(protein_pdb) as fh:
            pdb_text = fh.read()
        view.addModel(pdb_text, "pdb")
        view.setStyle({"model": 0}, {"cartoon": {"color": "spectrum",
                                                 "thickness": 0.3,
                                                 "opacity": 0.85}})
        lining = _lining_serials(pdb_text, frames[-1].coords, surface_radius)
        if lining:
            view.addSurface(py3Dmol.MS, {"opacity": 0.45, "color": "white"},
                            {"model": 0, "serial": lining}, {"model": 0})
        traj_sel = {"model": 1}

    view.addModelsAsFrames("\n".join(blocks), "sdf")

    view.setStyle(traj_sel, {
        "sphere": {"radius": _SPHERE_RADIUS, "colorscheme": _COLOR_SCHEME},
        "stick": {"radius": _STICK_RADIUS, "colorscheme": _COLOR_SCHEME},
    })

    view.zoomTo(traj_sel)
    view.zoom(zoom)
    view.animate({"loop": "forward", "interval": interval})
    return view
