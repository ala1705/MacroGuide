"""Protein-pocket views (py3Dmol).

A ligand in place, with the protein as a thin cartoon and a translucent surface
on the residues lining the pocket. The camera is aimed down the pocket opening.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np
from rdkit import Chem

__all__ = ["show_pocket", "load_ref_points", "shifted_mol"]


def _atom_records(pdb_text: str):
    """``(serial, chain, residue, xyz)`` for every ATOM/HETATM line.

    ``serial`` is the file's own atom serial, which 3Dmol keeps on each parsed
    atom, so a selection can name these atoms inside the protein model.
    """
    records = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            serial = int(line[6:11])
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        records.append((serial, line[21], line[22:27].strip(), xyz))
    return records


def _lining_serials(pdb_text: str, ligand_coords: np.ndarray, radius: float):
    """Serials of the whole residues within ``radius`` of the ligand.

    3Dmol resolves a ``within`` selection against the atoms of one model, so it
    cannot pick protein atoms near a ligand held in a second model. The
    neighbourhood is worked out here and named by serial instead.
    """
    records = _atom_records(pdb_text)
    if not records or len(ligand_coords) == 0:
        return []
    coords = np.array([r[3] for r in records])
    nearest = np.linalg.norm(
        coords[:, None, :] - ligand_coords[None, :, :], axis=-1
    ).min(axis=1)
    lining = {r[1:3] for r, near in zip(records, nearest <= radius) if near}
    return [r[0] for r in records if r[1:3] in lining]


def shifted_mol(mol: Chem.Mol, offset) -> Chem.Mol:
    """Copy of ``mol`` with every atom moved by ``offset``.

    A generated ligand's coordinates are in the pharmacophore-recentred frame;
    adding the sampler's ``centre`` puts it back where the protein is.
    """
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    offset = np.asarray(offset, dtype=float)
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + offset[0], p.y + offset[1], p.z + offset[2]))
    return out


def _centroid_of_pdb(pdb_text: str) -> np.ndarray:
    """Alpha-carbon centroid of a PDB, as a rough protein centre."""
    coords = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
    if not coords:  # nothing nearby: use all atoms
        for line in pdb_text.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                try:
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                except ValueError:
                    continue
    return np.mean(coords, axis=0) if coords else np.zeros(3)


def _mol_centroid(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    return np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                      conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())]).mean(0)


def load_ref_points(path: str) -> Optional[Chem.Mol]:
    """Load reference pharmacophore points from an SDF, if present."""
    supplier = Chem.SDMolSupplier(path, sanitize=False, removeHs=False)
    mols = [m for m in supplier if m is not None]
    return mols[0] if mols else None


def show_pocket(
    protein_pdb: str,
    ligand: Optional[Union[Chem.Mol, str]] = None,
    ref_points: Optional[Union[Chem.Mol, str]] = None,
    style: str = "cartoon_surface",
    surface_radius: float = 6.0,
    width: int = 560,
    height: int = 460,
    background: str = "white",
):
    """Show a protein pocket with an optional ligand and reference points.

    Parameters
    ----------
    protein_pdb:
        Path to the protein PDB.
    ligand:
        rdmol or SDF path for the generated (or reference) ligand.
    ref_points:
        rdmol or SDF path of pharmacophore points, drawn as small spheres.
    style:
        ``"cartoon_surface"`` (thin cartoon + translucent surface near the
        ligand, the default), ``"cartoon"`` (cartoon only), or ``"surface"``
        (pocket surface only, no cartoon).
    surface_radius:
        Only residues within this many Angstrom of the ligand get a surface,
        so the whole protein is not coated.

    Returns the py3Dmol view.  The camera is aimed from the protein centroid
    towards the ligand centroid, so the pocket opening faces the viewer.
    """
    import py3Dmol

    if style not in ("cartoon_surface", "cartoon", "surface"):
        raise ValueError(f"unknown style {style!r}")

    with open(protein_pdb) as fh:
        pdb_text = fh.read()

    view = py3Dmol.view(width=width, height=height)
    view.setBackgroundColor(background)

    # Models are indexed in the order they are added, and referred to by that
    # index rather than -1, which would move as later models arrive.
    PROTEIN, LIGAND = 0, 1
    view.addModel(pdb_text, "pdb")

    # protein
    if style in ("cartoon_surface", "cartoon"):
        view.setStyle({"model": PROTEIN},
                      {"cartoon": {"color": "spectrum", "thickness": 0.3,
                                   "opacity": 0.85}})
    else:
        view.setStyle({"model": PROTEIN}, {})  # nothing; surface added below

    protein_centre = _centroid_of_pdb(pdb_text)

    # ligand
    ligand_mol = None
    if ligand is not None:
        ligand_mol = Chem.MolFromMolFile(ligand) if isinstance(ligand, str) else ligand
        if ligand_mol is not None:
            view.addModel(Chem.MolToMolBlock(ligand_mol), "mol")
            view.setStyle({"model": LIGAND},
                          {"stick": {"radius": 0.16}, "sphere": {"scale": 0.28}})

    # local surface near the ligand only
    if style in ("cartoon_surface", "surface") and ligand_mol is not None:
        conf = ligand_mol.GetConformer()
        ligand_coords = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
              conf.GetAtomPosition(i).z] for i in range(ligand_mol.GetNumAtoms())]
        )
        lining = _lining_serials(pdb_text, ligand_coords, surface_radius)
        if lining:
            # Molecular (solvent-excluded) surface
            view.addSurface(py3Dmol.MS,
                            {"opacity": 0.45, "color": "white"},
                            {"model": PROTEIN, "serial": lining},
                            {"model": PROTEIN})
        target = _mol_centroid(ligand_mol)
    elif ligand_mol is not None:
        target = _mol_centroid(ligand_mol)
    else:
        target = protein_centre

    # reference pharmacophore points
    if ref_points is not None:
        rp = load_ref_points(ref_points) if isinstance(ref_points, str) else ref_points
        if rp is not None and rp.GetNumConformers():
            conf = rp.GetConformer()
            for i in range(rp.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                view.addSphere({"center": {"x": p.x, "y": p.y, "z": p.z},
                                "radius": 0.4, "color": "magenta", "opacity": 0.8})

    # aim the camera: centre on the ligand/pocket, then rotate so that the
    # vector from protein_centre to target points towards the viewer, putting the
    # pocket opening in view
    view.zoomTo({"model": LIGAND} if ligand_mol is not None else {})
    axis = target - protein_centre
    if np.linalg.norm(axis) > 1e-3:
        # rotate about the vertical to bring the pocket opening into view
        view.rotate(25, "y")
        view.rotate(-15, "x")
    view.zoom(1.3)
    return view
