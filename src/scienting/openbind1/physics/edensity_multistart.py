# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Differentiable SE(3) multi-start placement in the 4-channel electron-density atlas."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from rdkit.Geometry import Point3D
from scipy.optimize import minimize

from scienting.openbind1.physics.conformer_guard import verify_3d_stereo_and_sp3
from scienting.openbind1.physics.mechanics import (
    check_orthosteric_site_gate,
    compute_pocket_contact_burial_score,
    extract_receptor_heavy_atoms,
    protein_field_mmff94_minimize,
    vdw_radius_for_z,
)
from scienting.openbind1.physics.se3_grid import (
    EDensityAtlas,
    eval_field_energy_and_grad,
    rotvec_to_matrix,
    score_pose_in_edensity_atlas,
    so3_left_jacobian,
    type_ligand_atoms_ph48,
)
from scienting.openbind1.physics.types import (
    BOX1_CENTER_29HN_ANG,
    MIN_SYM_CLEARANCE_ANG,
    PoseCandidate,
    ReceptorMicrostate,
)


def _steric_barrier(
    lig_xyz: NDArray[np.float64],
    lig_vdw: NDArray[np.float64],
    prot_xyz: NDArray[np.float64],
    prot_vdw: NDArray[np.float64],
    sym_xyz: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    e_st = 0.0
    g_st = np.zeros_like(lig_xyz)
    if len(prot_xyz) > 0:
        diff = lig_xyz[:, None, :] - prot_xyz[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        dmin = 0.78 * (lig_vdw[:, None] + prot_vdw[None, :])
        clash = d2 < (dmin * dmin)
        if np.any(clash):
            d = np.sqrt(np.maximum(d2, 1e-12))
            pen = np.where(clash, dmin - d, 0.0)
            e_st += 0.5 * 35.0 * float(np.sum(pen * pen))
            coeff = np.where(clash, -35.0 * pen / d, 0.0)
            g_st += np.sum(coeff[:, :, None] * diff, axis=1)
    if len(sym_xyz) > 0:
        diff_s = lig_xyz[:, None, :] - sym_xyz[None, :, :]
        d2_s = np.sum(diff_s * diff_s, axis=-1)
        clash_s = d2_s < (MIN_SYM_CLEARANCE_ANG * MIN_SYM_CLEARANCE_ANG)
        if np.any(clash_s):
            d_s = np.sqrt(np.maximum(d2_s, 1e-12))
            pen_s = np.where(clash_s, MIN_SYM_CLEARANCE_ANG - d_s, 0.0)
            e_st += 0.5 * 80.0 * float(np.sum(pen_s * pen_s))
            coeff_s = np.where(clash_s, -80.0 * pen_s / d_s, 0.0)
            g_st += np.sum(coeff_s[:, :, None] * diff_s, axis=1)
    return e_st, g_st


def _optimize_se3_start(
    x0_c: NDArray[np.float64],
    q0: NDArray[np.float64],
    w_ac: NDArray[np.float64],
    lig_vdw: NDArray[np.float64],
    atlas: EDensityAtlas,
    prot_xyz: NDArray[np.float64],
    prot_vdw: NDArray[np.float64],
    sym_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    def _obj(q: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        rot = rotvec_to_matrix(q[3:])
        p_rot = x0_c @ rot.T
        r_xyz = p_rot + q[:3][None, :]
        ef, gf = eval_field_energy_and_grad(r_xyz, w_ac, atlas)
        es, gs = _steric_barrier(r_xyz, lig_vdw, prot_xyz, prot_vdw, sym_arr)
        g_tot = gf + gs
        gt = np.sum(g_tot, axis=0)
        torque = np.sum(np.cross(p_rot, g_tot), axis=0)
        gom = so3_left_jacobian(q[3:]).T @ torque
        return ef + es, np.concatenate([gt, gom])

    res = minimize(_obj, q0, method="L-BFGS-B", jac=True, options={"maxiter": 60})
    rot_f = rotvec_to_matrix(res.x[3:])
    return np.asarray(x0_c @ rot_f.T + res.x[:3][None, :], dtype=np.float64)


def generate_edensity_multistart_poses(
    smiles: str,
    atlas: EDensityAtlas,
    microstates: dict[str, ReceptorMicrostate],
    *,
    sym_wall_xyz: NDArray[np.float64] | None = None,
    n_confs: int = 4,
    max_poses: int = 4,
) -> list[PoseCandidate]:
    """Generate SE(3) electron-density multi-start poses polished by protein-field MMFF94s."""
    qmol = Chem.MolFromSmiles(smiles)
    if qmol is None:
        return []
    mol_h = Chem.AddHs(qmol)
    params: Any = rdDistGeom.ETKDGv3()
    params.randomSeed = 2026
    params.useSmallRingTorsions = True
    params.numThreads = 1
    cids: list[int] = list(
        rdDistGeom.EmbedMultipleConfs(mol_h, numConfs=int(n_confs), params=params)
    )
    if not cids:
        params.useRandomCoords = True
        cids = list(rdDistGeom.EmbedMultipleConfs(mol_h, numConfs=int(n_confs), params=params))
    if not cids:
        return []

    noh = Chem.RemoveAllHs(mol_h)
    w_ac = type_ligand_atoms_ph48(noh, smiles)
    lig_vdw = np.array(
        [vdw_radius_for_z(a.GetAtomicNum()) for a in noh.GetAtoms()], dtype=np.float64
    )
    sym_arr = sym_wall_xyz if sym_wall_xyz is not None else np.zeros((0, 3), dtype=np.float64)
    box_c = np.asarray(BOX1_CENTER_29HN_ANG, dtype=np.float64)
    rot_seeds = (
        np.array([0.0, 0.0, 0.0]),
        np.array([math.pi, 0.0, 0.0]),
        np.array([0.0, math.pi, 0.0]),
        np.array([0.0, 0.0, math.pi]),
    )

    out_cands: list[PoseCandidate] = []
    for rk in sorted(microstates.keys())[:2]:
        rec_st = microstates[rk].read_clean_structure()
        prot_xyz, prot_vdw, _ = extract_receptor_heavy_atoms(rec_st)
        for ci, cid in enumerate(cids):
            conf = noh.GetConformer(cid)
            x0 = np.array(
                [
                    [
                        conf.GetAtomPosition(i).x,
                        conf.GetAtomPosition(i).y,
                        conf.GetAtomPosition(i).z,
                    ]
                    for i in range(noh.GetNumAtoms())
                ],
                dtype=np.float64,
            )
            x0_c = x0 - np.mean(x0, axis=0, keepdims=True)
            for ri, om0 in enumerate(rot_seeds):
                r_opt = _optimize_se3_start(
                    x0_c,
                    np.concatenate([box_c, om0]),
                    w_ac,
                    lig_vdw,
                    atlas,
                    prot_xyz,
                    prot_vdw,
                    sym_arr,
                )
                posed = Chem.Mol(noh)
                c_new = Chem.Conformer(posed.GetNumAtoms())
                for i in range(posed.GetNumAtoms()):
                    c_new.SetAtomPosition(
                        i, Point3D(float(r_opt[i, 0]), float(r_opt[i, 1]), float(r_opt[i, 2]))
                    )
                posed.RemoveAllConformers()
                posed.AddConformer(c_new, assignId=True)

                polished, _ = protein_field_mmff94_minimize(
                    posed, rec_st, sym_wall_xyz=sym_wall_xyz, max_iters=200
                )
                ok_st, _ = verify_3d_stereo_and_sp3(polished, smiles)
                if not ok_st:
                    continue
                ed_e = score_pose_in_edensity_atlas(polished, smiles, atlas)
                burial = compute_pocket_contact_burial_score(
                    polished, rec_st, smiles, sym_wall_xyz=sym_wall_xyz
                )
                min_sw = float(burial["min_sym_dist"])
                out_cands.append(
                    PoseCandidate(
                        pose_id=f"edensity_{rk}_c{ci}_r{ri}",
                        source="edensity_multistart",
                        receptor_key=rk,
                        tmpl_tag="edensity_multistart",
                        tmpl_tier="EDensity_MultiStart",
                        lig_mol=polished,
                        rec_st=rec_st,
                        q_cov=0.0,
                        sym_cov=0.0,
                        pocket_contact_score=float(burial["pocket_contact_score"]),
                        edensity_energy=ed_e,
                        site_gate_ok=check_orthosteric_site_gate(polished),
                        chirality_ok=True,
                        sym_clearance_ok=(not math.isfinite(min_sw))
                        or (min_sw >= MIN_SYM_CLEARANCE_ANG),
                        min_sym_dist_a=min_sw,
                    )
                )

    out_cands.sort(
        key=lambda c: (
            0 if (c.site_gate_ok and c.sym_clearance_ok) else 1,
            float(c.edensity_energy) if c.edensity_energy is not None else 0.0,
            -c.pocket_contact_score,
        )
    )
    return out_cands[:max_poses]
