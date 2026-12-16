# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""4-channel pharmacophore occupancy grid, trilinear gradients, and SO(3) kinematics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from scienting.openbind1.physics.mechanics import (
    extract_heavy_xyz_and_z,
    map_ph48_atom_properties,
)
from scienting.openbind1.physics.types import (
    BOX1_CENTER_29HN_ANG,
    KT_KCAL_298K,
    HoloTemplateRecord,
)

# 4 pharmacophore interaction channels: [hydrophobic/arom, donor, acceptor, cationic]
CHANNEL_ALPHA: NDArray[np.float64] = np.array([1.0, 1.4, 1.2, 2.2], dtype=np.float64)
GRID_SPACING_ANG: float = 0.50
GRID_HALF_EXTENT_ANG: tuple[float, float, float] = (10.0, 10.0, 11.0)
SPLAT_SIGMA_ANG: float = 0.75
CHAN_LOG_SCALE: float = 0.25
W_EXP_EPS: float = 0.05
W_EXP_RHO0: float = 0.50
W_EXP_BETA: float = 0.35


@dataclass(frozen=True, slots=True)
class EDensityAtlas:
    """4-channel multi-crystal pharmacophore occupancy field in the canonical 29HN Box 1 grid."""

    origin: NDArray[np.float64]
    grid_spacing: float
    channels: NDArray[np.float64]  # shape (4, nx, ny, nz)
    n_templates: int


def rotvec_to_matrix(omega: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rodrigues exponential map ``so(3) -> SO(3)``."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-10:
        wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
        skew = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + skew + 0.5 * (skew @ skew)
    k = omega / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * skew
        + (1.0 - math.cos(theta)) * (skew @ skew)
    )


def so3_left_jacobian(omega: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact ``SO(3)`` left Jacobian ``J_l(omega)`` for analytical SE(3) gradients."""
    theta = float(np.linalg.norm(omega))
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    skew = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)
    if theta < 1e-6:
        return np.eye(3, dtype=np.float64) + 0.5 * skew + (1.0 / 6.0) * (skew @ skew)
    t2 = theta * theta
    c1 = (1.0 - math.cos(theta)) / t2
    c2 = (theta - math.sin(theta)) / (t2 * theta)
    return np.eye(3, dtype=np.float64) + c1 * skew + c2 * (skew @ skew)


def type_ligand_atoms_ph48(lig_mol: Chem.Mol, smiles: str) -> NDArray[np.float64]:
    """Return ``(N_heavy, 4)`` channel weights ``[hydrophobe, donor, acceptor, cation]``."""
    mol_noh = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    n_ha = mol_noh.GetNumAtoms()
    weights = np.zeros((n_ha, 4), dtype=np.float64)

    prot_charges, prot_hs = map_ph48_atom_properties(mol_noh, smiles)
    for i, atom in enumerate(mol_noh.GetAtoms()):
        z = atom.GetAtomicNum()
        q = prot_charges[i]
        n_h = prot_hs[i]
        if q > 0:
            weights[i, 3] = 1.0
        if z in (7, 8) and n_h > 0:
            weights[i, 1] = 1.0
        if z in (7, 8) and q <= 0:
            weights[i, 2] = 1.0
        if z in (6, 16, 9, 17, 35, 53) and q == 0:
            weights[i, 0] = 1.0
    return weights


def build_edensity_atlas(templates: Sequence[HoloTemplateRecord]) -> EDensityAtlas:
    """Splat all closed holo crystal templates into a 4-channel Box-1 occupancy grid."""
    center = np.asarray(BOX1_CENTER_29HN_ANG, dtype=np.float64)
    half = np.asarray(GRID_HALF_EXTENT_ANG, dtype=np.float64)
    origin = center - half
    shape = tuple(round(2.0 * float(h) / GRID_SPACING_ANG) + 1 for h in half)
    grid = np.zeros((4, shape[0], shape[1], shape[2]), dtype=np.float64)

    inv_2s2 = 1.0 / (2.0 * SPLAT_SIGMA_ANG * SPLAT_SIGMA_ANG)
    rad_voxels = math.ceil(3.0 * SPLAT_SIGMA_ANG / GRID_SPACING_ANG)
    n_used = 0

    for tmpl in templates:
        suppl = Chem.SDMolSupplier(str(tmpl.sdf_path), removeHs=True, sanitize=True)
        if len(suppl) == 0 or suppl[0] is None:
            continue
        mol = Chem.RemoveAllHs(suppl[0])
        if mol.GetNumConformers() == 0:
            continue
        pts, _ = extract_heavy_xyz_and_z(mol)
        if len(pts) == 0:
            continue
        w_ac = type_ligand_atoms_ph48(mol, tmpl.smiles)
        n_used += 1

        for a_i in range(len(pts)):
            w_row = w_ac[a_i] * float(tmpl.w_xray)
            if not np.any(w_row > 0.0):
                continue
            rel = (pts[a_i] - origin) / GRID_SPACING_ANG
            ix0, iy0, iz0 = round(float(rel[0])), round(float(rel[1])), round(float(rel[2]))
            x_lo, x_hi = max(0, ix0 - rad_voxels), min(shape[0], ix0 + rad_voxels + 1)
            y_lo, y_hi = max(0, iy0 - rad_voxels), min(shape[1], iy0 + rad_voxels + 1)
            z_lo, z_hi = max(0, iz0 - rad_voxels), min(shape[2], iz0 + rad_voxels + 1)
            if x_lo >= x_hi or y_lo >= y_hi or z_lo >= z_hi:
                continue
            gx = origin[0] + np.arange(x_lo, x_hi, dtype=np.float64) * GRID_SPACING_ANG
            gy = origin[1] + np.arange(y_lo, y_hi, dtype=np.float64) * GRID_SPACING_ANG
            gz = origin[2] + np.arange(z_lo, z_hi, dtype=np.float64) * GRID_SPACING_ANG
            dx2 = (gx - pts[a_i, 0]) ** 2
            dy2 = (gy - pts[a_i, 1]) ** 2
            dz2 = (gz - pts[a_i, 2]) ** 2
            d2 = dx2[:, None, None] + dy2[None, :, None] + dz2[None, None, :]
            kern = np.exp(-inv_2s2 * d2)
            for c_i in range(4):
                if w_row[c_i] > 0.0:
                    grid[c_i, x_lo:x_hi, y_lo:y_hi, z_lo:z_hi] += w_row[c_i] * kern

    return EDensityAtlas(
        origin=origin,
        grid_spacing=GRID_SPACING_ANG,
        channels=grid,
        n_templates=n_used,
    )


def trilinear_eval_and_grad(
    channels: NDArray[np.float64],
    pts: NDArray[np.float64],
    origin: NDArray[np.float64],
    spacing: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate 4-channel trilinear density values ``(N, 4)`` and gradients ``(N, 4, 3)``."""
    n_pts = len(pts)
    vals = np.zeros((n_pts, 4), dtype=np.float64)
    grads = np.zeros((n_pts, 4, 3), dtype=np.float64)
    if n_pts == 0:
        return vals, grads

    _, nx, ny, nz = channels.shape
    u = (pts - origin[None, :]) / spacing
    ix = np.floor(u[:, 0]).astype(int)
    iy = np.floor(u[:, 1]).astype(int)
    iz = np.floor(u[:, 2]).astype(int)
    valid = (ix >= 0) & (ix < nx - 1) & (iy >= 0) & (iy < ny - 1) & (iz >= 0) & (iz < nz - 1)
    if not np.any(valid):
        return vals, grads

    v_idx = np.flatnonzero(valid)
    ix_v, iy_v, iz_v = ix[v_idx], iy[v_idx], iz[v_idx]
    fx = u[v_idx, 0] - ix_v
    fy = u[v_idx, 1] - iy_v
    fz = u[v_idx, 2] - iz_v
    omx, omy, omz = 1.0 - fx, 1.0 - fy, 1.0 - fz

    for c_i in range(4):
        ch = channels[c_i]
        c000 = ch[ix_v, iy_v, iz_v]
        c100 = ch[ix_v + 1, iy_v, iz_v]
        c010 = ch[ix_v, iy_v + 1, iz_v]
        c110 = ch[ix_v + 1, iy_v + 1, iz_v]
        c001 = ch[ix_v, iy_v, iz_v + 1]
        c101 = ch[ix_v + 1, iy_v, iz_v + 1]
        c011 = ch[ix_v, iy_v + 1, iz_v + 1]
        c111 = ch[ix_v + 1, iy_v + 1, iz_v + 1]

        vals[v_idx, c_i] = (
            c000 * omx * omy * omz
            + c100 * fx * omy * omz
            + c010 * omx * fy * omz
            + c110 * fx * fy * omz
            + c001 * omx * omy * fz
            + c101 * fx * omy * fz
            + c011 * omx * fy * fz
            + c111 * fx * fy * fz
        )
        grads[v_idx, c_i, 0] = (
            (c100 - c000) * omy * omz
            + (c110 - c010) * fy * omz
            + (c101 - c001) * omy * fz
            + (c111 - c011) * fy * fz
        ) / spacing
        grads[v_idx, c_i, 1] = (
            (c010 - c000) * omx * omz
            + (c110 - c100) * fx * omz
            + (c011 - c001) * omx * fz
            + (c111 - c101) * fx * fz
        ) / spacing
        grads[v_idx, c_i, 2] = (
            (c001 - c000) * omx * omy
            + (c101 - c100) * fx * omy
            + (c011 - c010) * omx * fy
            + (c111 - c110) * fx * fy
        ) / spacing

    return vals, grads


def eval_field_energy_and_grad(
    lig_xyz: NDArray[np.float64],
    atom_weights: NDArray[np.float64],
    atlas: EDensityAtlas,
) -> tuple[float, NDArray[np.float64]]:
    """Evaluate 4-channel log-occupancy + Boltzmann ``W_exp`` energy (kcal/mol) & gradient."""
    vals, grads = trilinear_eval_and_grad(atlas.channels, lig_xyz, atlas.origin, atlas.grid_spacing)
    vals_pos = np.maximum(0.0, vals)

    chan_pre = KT_KCAL_298K * CHANNEL_ALPHA[None, :] * atom_weights
    denom_c = CHAN_LOG_SCALE + vals_pos
    chan_e = float(-np.sum(chan_pre * np.log(denom_c / CHAN_LOG_SCALE), dtype=np.float64))
    d_chan = -np.sum((chan_pre / denom_c)[:, :, None] * grads, axis=1, dtype=np.float64)

    rho_tot = np.sum(vals_pos, axis=1, dtype=np.float64)
    grad_rho = np.sum(grads, axis=1, dtype=np.float64)
    denom_w = rho_tot + W_EXP_EPS
    w_exp_e = float(
        W_EXP_BETA * np.sum(-KT_KCAL_298K * np.log(denom_w / W_EXP_RHO0), dtype=np.float64)
    )
    d_wexp = (-W_EXP_BETA * KT_KCAL_298K / denom_w)[:, None] * grad_rho

    return chan_e + w_exp_e, d_chan + d_wexp


def score_pose_in_edensity_atlas(lig_mol: Chem.Mol, smiles: str, atlas: EDensityAtlas) -> float:
    """Compute scalar electron-density field energy (kcal/mol; lower is better) for ``lig_mol``."""
    pts, _ = extract_heavy_xyz_and_z(lig_mol)
    if len(pts) == 0:
        return 0.0
    w_ac = type_ligand_atoms_ph48(lig_mol, smiles)
    energy, _ = eval_field_energy_and_grad(pts, w_ac, atlas)
    return round(float(energy), 4)
