"""Interactive in-notebook molecule views (py3Dmol).

py3Dmol renders in the browser, so these are for looking at molecules in a
notebook: rotate with the mouse, real depth and bonds.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

from rdkit import Chem

from .elements import GHOST_COLOR
from .trajectory import Frame, Trajectory

__all__ = ["show_molecule", "grid_2d"]


def show_molecule(
    obj: Union[Chem.Mol, Frame, Trajectory],
    width: int = 560,
    height: int = 420,
    style: str = "ball_stick",
    background: str = "white",
    show_ghosts: bool = True,
):
    """Show a molecule interactively in 3D: drag to rotate, scroll to zoom.

    This is the notebook viewer (py3Dmol / WebGL): grab-and-spin, real depth, and
    proper bond orders. ``obj`` may be an rdmol, a ``Trajectory`` (its final
    molecule is shown), or a ``Frame`` (bonds come from the frame; ghost
    atoms drawn pale grey when ``show_ghosts``). Returns the py3Dmol view so a
    notebook renders it.
    """
    import py3Dmol

    if isinstance(obj, Trajectory):
        mol = obj.final_rdmol()
        if mol is None:
            raise ValueError("trajectory did not decode to a molecule to show")
        obj = mol

    view = py3Dmol.view(width=width, height=height)
    view.setBackgroundColor(background)

    if isinstance(obj, Chem.Mol):
        # MolToMolBlock kekulises by default, so aromatic rings carry explicit
        # double bonds and 3Dmol draws them as such.
        view.addModel(Chem.MolToMolBlock(obj), "mol")
        _apply_style(view, style)
    else:
        _add_frame(view, obj, style, show_ghosts)

    view.zoomTo()
    return view


def _apply_style(view, style, sel=None):
    sel = sel or {}
    if style == "stick":
        view.setStyle(sel, {"stick": {"radius": 0.12}, "sphere": {"scale": 0.22}})
    elif style == "sphere":
        view.setStyle(sel, {"sphere": {"scale": 0.35}})
    elif style == "ball_stick":
        view.setStyle(sel, {"stick": {"radius": 0.14}, "sphere": {"scale": 0.30}})
    elif style == "line":
        view.setStyle(sel, {"line": {}})
    else:
        raise ValueError(f"unknown style {style!r}")


def _add_frame(view, frame: Frame, style: str, show_ghosts: bool):
    """Add a Frame as an explicit atom/bond model with per-atom ghost styling."""
    real_idx = [i for i in range(frame.n_atoms)
                if frame.symbols[i] != "*" or (show_ghosts and frame.ghost_mask[i])]

    # Build a mol block by hand so bonds from the frame are honoured
    remap = {old: new for new, old in enumerate(real_idx)}
    n = len(real_idx)
    bonds = [(remap[i], remap[j], order)
             for (i, j, order) in frame.bonds
             if i in remap and j in remap]

    block = [
        "", "  macroguide", "",
        f"{n:3d}{len(bonds):3d}  0  0  0  0  0  0  0  0999 V2000",
    ]
    for old in real_idx:
        x, y, z = frame.coords[old]
        sym = frame.symbols[old]
        block.append(f"{x:10.4f}{y:10.4f}{z:10.4f} {('C' if sym=='*' else sym):<3} 0  0")
    for i, j, order in bonds:
        block.append(f"{i+1:3d}{j+1:3d}{min(int(order),3):3d}  0")
    block.append("M  END")
    view.addModel("\n".join(block), "mol")

    _apply_style(view, style)

    # Recolour ghosts individually
    if show_ghosts:
        for old in real_idx:
            if frame.ghost_mask[old]:
                serial = remap[old]
                view.setStyle(
                    {"serial": serial},
                    {"sphere": {"scale": 0.3, "color": GHOST_COLOR}},
                )


def grid_2d(mols: Sequence[Chem.Mol], mols_per_row: int = 6,
            sub_img_size=(240, 200), legends: Optional[List[str]] = None):
    """2D depiction grid of molecules (supersedes utils/visualize.show_mols)."""
    from rdkit.Chem import Draw

    flat = [Chem.MolFromSmiles(Chem.MolToSmiles(m)) for m in mols if m is not None]
    return Draw.MolsToGridImage(
        flat, molsPerRow=mols_per_row, subImgSize=sub_img_size,
        legends=legends[:len(flat)] if legends else None,
    )
