# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Analytical protein-field MMFF94s mechanics and orthosteric pocket burial scoring."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers

from scienting.openbind1.physics.types import (
    BONDI_RADII_BY_Z,
    BOX1_CENTER_29HN_ANG,
    MIN_SYM_CLEARANCE_ANG,
)
from scienting.openbind1.physics.xtb_runner import match_heavy_atoms_to_reference
from scienting.openbind1.prep.protonation import protonate_ligand_ph48
from scienting.openbind1.scoring import _is_aa, _std_aa_name

VDW_SCALE_HEAVY: float = 0.80
VDW_SCALE_NONPOLAR_H: float = 0.78
VDW_SCALE_POLAR_H: float = 0.62
DEFAULT_CORE_SLACK_ANG: float = 0.10
DEFAULT_CORE_K_POS: float = 80.0
BURIAL_DIST_ANG: float = 4.50
OVERHANG_DIST_ANG: float = 5.50


def vdw_radius_for_z(atomic_num: int) -> float:
    """Return Bondi van der Waals radius in Angstrom for ``atomic_num``."""
    return BONDI_RADII_BY_Z.get(int(atomic_num), 1.70)


def extract_heavy_xyz_and_z(mol: Chem.Mol) -> tuple[NDArray[np.float64], list[int]]:
    """Extract ``(N_heavy, 3)`` heavy-atom coordinates and heavy-atom indices from ``mol``."""
    conf = mol.GetConformer()
    idxs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if not idxs:
        return np.zeros((0, 3), dtype=np.float64), []
    pts = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in idxs
        ],
        dtype=np.float64,
    )
    return pts, idxs


def extract_receptor_heavy_atoms(
    rec_st: gemmi.Structure,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(all_xyz, all_rvdw, polar_xyz)`` for polymer heavy atoms in ``rec_st``."""
    all_pts: list[list[float]] = []
    all_rvdw: list[float] = []
    polar_pts: list[list[float]] = []
    if len(rec_st) > 0:
        for ch in rec_st[0]:
            for res in ch:
                if not _is_aa(res):
                    continue
                for atom in res.first_conformer():
                    if atom.is_hydrogen():
                        continue
                    z = int(atom.element.atomic_number)
                    xyz = [float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)]
                    all_pts.append(xyz)
                    all_rvdw.append(vdw_radius_for_z(z))
                    if z in (7, 8):
                        polar_pts.append(xyz)
    return (
        np.asarray(all_pts, dtype=np.float64) if all_pts else np.zeros((0, 3), dtype=np.float64),
        np.asarray(all_rvdw, dtype=np.float64) if all_rvdw else np.zeros((0,), dtype=np.float64),
        np.asarray(polar_pts, dtype=np.float64)
        if polar_pts
        else np.zeros((0, 3), dtype=np.float64),
    )


def _locate_subpocket_anchors(rec_st: gemmi.Structure) -> dict[str, NDArray[np.float64]]:
    anchors: dict[str, list[list[float]]] = {"asp_od": [], "oxyanion_n": [], "ser135_og": []}
    if len(rec_st) == 0:
        return {k: np.zeros((0, 3), dtype=np.float64) for k in anchors}
    for ch in rec_st[0]:
        for res in ch:
            if res.seqid.num is None:
                continue
            rnum = int(res.seqid.num)
            std = _std_aa_name(res.name)
            is_asp = (ch.name == "B" and rnum == 129) or (ch.name == "A" and rnum == 83)
            if is_asp and std == "ASP":
                for an in ("OD1", "OD2"):
                    if an in res:
                        p = res[an][0].pos
                        anchors["asp_od"].append([p.x, p.y, p.z])
            if ch.name == "B" and rnum in (133, 135) and "N" in res:
                p = res["N"][0].pos
                anchors["oxyanion_n"].append([p.x, p.y, p.z])
            if ch.name == "B" and rnum == 135 and "OG" in res:
                p = res["OG"][0].pos
                anchors["ser135_og"].append([p.x, p.y, p.z])
    return {
        k: (np.asarray(v, dtype=np.float64) if v else np.zeros((0, 3), dtype=np.float64))
        for k, v in anchors.items()
    }


def check_orthosteric_site_gate(
    lig_mol: Chem.Mol,
    *,
    center_ang: tuple[float, float, float] = BOX1_CENTER_29HN_ANG,
    max_centroid_dist_a: float = 10.5,
) -> bool:
    """Verify ligand heavy-atom centroid resides inside the orthosteric Box 1 pocket."""
    pts, _ = extract_heavy_xyz_and_z(lig_mol)
    if len(pts) == 0:
        return False
    dist = float(np.linalg.norm(np.mean(pts, axis=0) - np.asarray(center_ang)))
    return dist <= max_centroid_dist_a


def map_ph48_atom_properties(
    lig_mol: Chem.Mol,
    smiles: str,
) -> tuple[list[int], list[int]]:
    """Graph-map pH 4.8 formal charges and total H counts onto ``lig_mol`` heavy-atom indices."""
    mol_noh = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    n_ha = mol_noh.GetNumAtoms()
    charges = [int(a.GetFormalCharge()) for a in mol_noh.GetAtoms()]
    total_hs = [int(a.GetTotalNumHs()) for a in mol_noh.GetAtoms()]

    mol_ph48, _, _ = protonate_ligand_ph48(smiles)
    ph48_noh = Chem.RemoveAllHs(Chem.Mol(mol_ph48))
    if ph48_noh.GetNumAtoms() != n_ha:
        return charges, total_hs
    try:
        match = match_heavy_atoms_to_reference(mol_noh, ph48_noh)
    except ValueError:
        return charges, total_hs
    for ph_idx, lig_idx in enumerate(match):
        atom_p = ph48_noh.GetAtomWithIdx(ph_idx)
        charges[lig_idx] = int(atom_p.GetFormalCharge())
        total_hs[lig_idx] = int(atom_p.GetTotalNumHs())
    return charges, total_hs


def compute_pocket_contact_burial_score(
    lig_mol: Chem.Mol,
    rec_st: gemmi.Structure,
    smiles: str,
    *,
    sym_wall_xyz: NDArray[np.float64] | None = None,
) -> dict[str, float]:
    """Evaluate analytical pocket burial, H-bond, pH 4.8 salt-bridge, and clash score."""
    lig_noh = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    lig_xyz, _ = extract_heavy_xyz_and_z(lig_noh)
    if len(lig_xyz) == 0:
        return {
            "pocket_contact_score": -100.0,
            "min_pl_dist": float("inf"),
            "min_sym_dist": float("inf"),
        }

    rec_xyz, _, rec_polar = extract_receptor_heavy_atoms(rec_st)
    if len(rec_xyz) == 0:
        return {
            "pocket_contact_score": 0.0,
            "min_pl_dist": float("inf"),
            "min_sym_dist": float("inf"),
        }

    dmat = np.linalg.norm(lig_xyz[:, None, :] - rec_xyz[None, :, :], axis=-1)
    min_per_lig = np.min(dmat, axis=1)
    min_pl_dist = float(np.min(min_per_lig))
    min_sym_dist = (
        float(np.min(np.linalg.norm(lig_xyz[:, None, :] - sym_wall_xyz[None, :, :], axis=-1)))
        if (sym_wall_xyz is not None and len(sym_wall_xyz) > 0)
        else float("inf")
    )

    in_win = (dmat >= 2.60) & (dmat <= 4.70)
    gauss = np.where(in_win, np.exp(-((dmat - 3.75) ** 2) / (2.0 * 0.65**2)), 0.0)
    mean_fav = float(np.mean(np.minimum(np.sum(gauss, axis=1), 6.0)))
    buried_frac = float(np.mean(min_per_lig <= BURIAL_DIST_ANG))

    overhang_mask = min_per_lig > OVERHANG_DIST_ANG
    overhang_vals = np.where(
        overhang_mask, 0.35 + 0.90 * np.maximum(min_per_lig - OVERHANG_DIST_ANG, 0.0), 0.0
    )
    overhang_pen = float(np.sum(overhang_vals))

    polar_idxs = [a.GetIdx() for a in lig_noh.GetAtoms() if a.GetAtomicNum() in (7, 8)]
    n_hb = 0
    if polar_idxs and len(rec_polar) > 0:
        d_pol = np.linalg.norm(lig_xyz[polar_idxs, None, :] - rec_polar[None, :, :], axis=-1)
        min_pol = np.min(d_pol, axis=1)
        n_hb = int(np.sum((min_pol >= 2.45) & (min_pol <= 3.55)))

    anchors = _locate_subpocket_anchors(rec_st)
    salt_score = 0.0
    if len(anchors["asp_od"]) > 0:
        ph48_charges, _ = map_ph48_atom_properties(lig_noh, smiles)
        cat_idxs = [i for i, q in enumerate(ph48_charges) if q > 0 and i < len(lig_xyz)]
        if cat_idxs:
            d_sb = float(
                np.min(
                    np.linalg.norm(
                        lig_xyz[cat_idxs, None, :] - anchors["asp_od"][None, :, :], axis=-1
                    )
                )
            )
            salt_score = float(np.exp(-((d_sb - 3.1) ** 2) / (2.0 * 0.85**2)))

    oxy_score = 0.0
    if polar_idxs and len(anchors["oxyanion_n"]) > 0:
        d_ox = float(
            np.min(
                np.linalg.norm(
                    lig_xyz[polar_idxs, None, :] - anchors["oxyanion_n"][None, :, :], axis=-1
                )
            )
        )
        if d_ox <= 3.6:
            oxy_score = float(np.exp(-((d_ox - 3.0) ** 2) / (2.0 * 0.55**2)))

    clash_pen = 0.0
    if min_pl_dist < 2.25:
        clash_pen += 8.0 * (2.25 - min_pl_dist) ** 2 + 2.0 * (2.25 - min_pl_dist)
    if np.isfinite(min_sym_dist) and min_sym_dist < MIN_SYM_CLEARANCE_ANG:
        delta_s = MIN_SYM_CLEARANCE_ANG - min_sym_dist
        clash_pen += 10.0 * delta_s * delta_s + 2.5 * delta_s

    score = (
        0.55 * mean_fav
        + 2.40 * buried_frac
        - overhang_pen
        + 1.65 * salt_score
        + 1.10 * oxy_score
        + 0.45 * min(float(n_hb), 6.0)
        - clash_pen
    )
    return {
        "pocket_contact_score": round(score, 4),
        "buried_fraction": round(buried_frac, 4),
        "min_pl_dist": round(min_pl_dist, 4),
        "min_sym_dist": round(min_sym_dist, 4) if np.isfinite(min_sym_dist) else float("inf"),
        "clash_penalty": round(clash_pen, 4),
    }


def protein_field_mmff94_minimize(
    lig_mol: Chem.Mol,
    rec_st: gemmi.Structure,
    *,
    core_atom_indices: Sequence[int] | None = None,
    sym_wall_xyz: NDArray[np.float64] | None = None,
    cutoff_angstrom: float = 6.0,
    core_slack: float = DEFAULT_CORE_SLACK_ANG,
    k_pos: float = DEFAULT_CORE_K_POS,
    max_iters: int = 300,
) -> tuple[Chem.Mol, dict[str, float]]:
    """Minimize ligand via MMFF94s inside rigid protein + Chain D + explicit-H vdW wall."""
    input_has_h = any(a.GetAtomicNum() == 1 for a in lig_mol.GetAtoms())
    work_mol = Chem.Mol(lig_mol) if input_has_h else Chem.AddHs(Chem.Mol(lig_mol), addCoords=True)
    work_mol.GetConformer().SetId(0)
    conf = work_mol.GetConformer()
    n_atoms = work_mol.GetNumAtoms()
    all_xyz = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(n_atoms)
        ],
        dtype=np.float64,
    )

    rec_xyz, rec_rvdw, _ = extract_receptor_heavy_atoms(rec_st)
    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(work_mol, mmffVariant="MMFF94s")
    ff: Any = (
        rdForceFieldHelpers.MMFFGetMoleculeForceField(work_mol, mp)
        if mp is not None
        else rdForceFieldHelpers.UFFGetMoleculeForceField(work_mol)
    )
    if ff is None:
        return Chem.Mol(lig_mol), {"mmff_energy": float("nan"), "converged": 0.0}

    is_mmff = mp is not None
    heavy_idxs = [a.GetIdx() for a in work_mol.GetAtoms() if a.GetAtomicNum() > 1]
    h_idxs = [a.GetIdx() for a in work_mol.GetAtoms() if a.GetAtomicNum() == 1]

    def _add_dist(atom_idx: int, ep_idx: int, dmin: float, k_force: float) -> None:
        if is_mmff:
            ff.MMFFAddDistanceConstraint(atom_idx, ep_idx, False, float(dmin), 1e4, float(k_force))
        else:
            ff.UFFAddDistanceConstraint(atom_idx, ep_idx, False, float(dmin), 1e4, float(k_force))

    if len(rec_xyz) > 0 and n_atoms > 0:
        dmat = np.linalg.norm(all_xyz[:, None, :] - rec_xyz[None, :, :], axis=-1)
        near_rec = np.flatnonzero(np.min(dmat, axis=0) <= cutoff_angstrom)
        for j in near_rec:
            rj = float(rec_rvdw[j])
            pt = rec_xyz[j]
            ep_idx: int | None = None
            for i in heavy_idxs:
                if dmat[i, j] <= cutoff_angstrom:
                    if ep_idx is None:
                        ep_idx = (
                            int(
                                ff.AddExtraPoint(
                                    float(pt[0]), float(pt[1]), float(pt[2]), fixed=True
                                )
                            )
                            - 1
                        )
                    ri = vdw_radius_for_z(work_mol.GetAtomWithIdx(i).GetAtomicNum())
                    _add_dist(i, ep_idx, VDW_SCALE_HEAVY * (ri + rj), 100.0)
            for i in h_idxs:
                if dmat[i, j] <= 4.2:
                    if ep_idx is None:
                        ep_idx = (
                            int(
                                ff.AddExtraPoint(
                                    float(pt[0]), float(pt[1]), float(pt[2]), fixed=True
                                )
                            )
                            - 1
                        )
                    nbs = work_mol.GetAtomWithIdx(i).GetNeighbors()
                    is_polar_h = bool(nbs and nbs[0].GetAtomicNum() in (7, 8, 16))
                    scale = VDW_SCALE_POLAR_H if is_polar_h else VDW_SCALE_NONPOLAR_H
                    _add_dist(i, ep_idx, scale * (vdw_radius_for_z(1) + rj), 60.0)

    if sym_wall_xyz is not None and len(sym_wall_xyz) > 0 and len(heavy_idxs) > 0:
        d_sw = np.linalg.norm(all_xyz[heavy_idxs, None, :] - sym_wall_xyz[None, :, :], axis=-1)
        near_sw = np.flatnonzero(np.min(d_sw, axis=0) <= cutoff_angstrom)
        for s_j in near_sw:
            pt = sym_wall_xyz[s_j]
            ep_sw: int | None = None
            for k_idx, i in enumerate(heavy_idxs):
                if d_sw[k_idx, s_j] <= cutoff_angstrom:
                    if ep_sw is None:
                        ep_sw = (
                            int(
                                ff.AddExtraPoint(
                                    float(pt[0]), float(pt[1]), float(pt[2]), fixed=True
                                )
                            )
                            - 1
                        )
                    _add_dist(i, ep_sw, MIN_SYM_CLEARANCE_ANG + 0.15, 140.0)

    if core_atom_indices:
        for i in core_atom_indices:
            if 0 <= int(i) < n_atoms:
                if is_mmff:
                    ff.MMFFAddPositionConstraint(int(i), float(core_slack), float(k_pos))
                else:
                    ff.UFFAddPositionConstraint(int(i), float(core_slack), float(k_pos))

    ff.Initialize()
    rc = ff.Minimize(maxIts=int(max_iters))
    energy = float(ff.CalcEnergy())
    out_mol = work_mol if input_has_h else Chem.RemoveAllHs(work_mol)
    return out_mol, {"mmff_energy": round(energy, 4), "converged": 1.0 if rc == 0 else 0.0}
