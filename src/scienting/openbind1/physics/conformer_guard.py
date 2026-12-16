# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""RDKit 3D stereochemical guards, constrained ETKDGv3 embedding, and Box-1 fallback."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from rdkit.Geometry import Point3D

from scienting.openbind1.physics.mechanics import (
    check_orthosteric_site_gate,
    compute_pocket_contact_burial_score,
    extract_heavy_xyz_and_z,
    protein_field_mmff94_minimize,
)
from scienting.openbind1.physics.pocket_pca import select_best_clean_receptor
from scienting.openbind1.physics.types import (
    BOX1_CENTER_29HN_ANG,
    MIN_SYM_CLEARANCE_ANG,
    PoseCandidate,
    ReceptorMicrostate,
)
from scienting.openbind1.validation.gates import check_heavy_atom_3d_chirality

MIN_SP3_PYRAMID_HEIGHT_ANG: float = 0.15


def verify_3d_stereo_and_sp3(mol_3d: Chem.Mol, expected_smiles: str) -> tuple[bool, str]:
    """Verify non-legacy IUPAC 2013 3D CIP chirality, E/Z bonds, and sp3 pyramidal height."""
    ok_cip, msg = check_heavy_atom_3d_chirality(mol_3d, expected_smiles)
    if not ok_cip:
        return False, msg
    m = Chem.RemoveAllHs(Chem.Mol(mol_3d))
    if m.GetNumConformers() == 0:
        return False, "missing_conformer"
    conf = m.GetConformer()
    chem_any: Any = Chem
    centers = chem_any.FindMolChiralCenters(
        m, includeUnassigned=False, useLegacyImplementation=False
    )
    for idx, label in centers:
        if label not in ("R", "S", "r", "s"):
            continue
        atom = m.GetAtomWithIdx(idx)
        nbs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(nbs) < 3:
            continue
        pc = np.array(conf.GetAtomPosition(idx), dtype=np.float64)
        p0 = np.array(conf.GetAtomPosition(nbs[0]), dtype=np.float64)
        p1 = np.array(conf.GetAtomPosition(nbs[1]), dtype=np.float64)
        p2 = np.array(conf.GetAtomPosition(nbs[2]), dtype=np.float64)
        normal = np.cross(p1 - p0, p2 - p0)
        norm_n = float(np.linalg.norm(normal))
        if norm_n < 1e-8:
            return False, f"collinear_chiral_center:{idx}"
        height = abs(float(np.dot(pc - p0, normal))) / norm_n
        if height < MIN_SP3_PYRAMID_HEIGHT_ANG:
            return False, f"flat_sp3_center:{idx}(h={height:.3f}A)"
    return True, "ok"


def embed_constrained_with_chiral_guard(
    query_mol: Chem.Mol,
    expected_smiles: str,
    coord_map: dict[int, NDArray[np.float64]],
    *,
    num_confs: int = 8,
    seed: int = 42,
) -> list[Chem.Mol]:
    """Generate stereo-verified 3D conformers pinned to ``coord_map`` via ETKDGv3 + Kabsch."""
    rd_cmap = {int(k): Point3D(float(v[0]), float(v[1]), float(v[2])) for k, v in coord_map.items()}
    mol_h = Chem.AddHs(Chem.Mol(query_mol))
    params: Any = rdDistGeom.ETKDGv3()
    params.randomSeed = int(seed)
    params.useSmallRingTorsions = True
    params.ignoreSmoothingFailures = True
    params.numThreads = 1
    if len(rd_cmap) >= 3:
        params.SetCoordMap(rd_cmap)
    cids: list[int] = list(
        rdDistGeom.EmbedMultipleConfs(mol_h, numConfs=int(num_confs), params=params)
    )
    if not cids:
        params_fb: Any = rdDistGeom.ETKDGv3()
        params_fb.randomSeed = int(seed) + 101
        params_fb.useRandomCoords = True
        params_fb.numThreads = 1
        cids = list(rdDistGeom.EmbedMultipleConfs(mol_h, numConfs=int(num_confs), params=params_fb))
    if not cids:
        return []

    keys = sorted(coord_map.keys())
    q_ref = np.asarray([coord_map[k] for k in keys], dtype=np.float64) if len(keys) >= 3 else None
    out_mols: list[Chem.Mol] = []
    for cid in cids:
        single = Chem.Mol(mol_h)
        conf_c = Chem.Conformer(mol_h.GetConformer(cid))
        single.RemoveAllConformers()
        single.AddConformer(conf_c, assignId=True)
        if q_ref is not None:
            c0 = single.GetConformer()
            p_mob = np.asarray(
                [
                    [c0.GetAtomPosition(k).x, c0.GetAtomPosition(k).y, c0.GetAtomPosition(k).z]
                    for k in keys
                ],
                dtype=np.float64,
            )
            cp, cq = np.mean(p_mob, axis=0), np.mean(q_ref, axis=0)
            u_m, _, vt_m = np.linalg.svd((p_mob - cp).T @ (q_ref - cq))
            rot = vt_m.T @ u_m.T
            if np.linalg.det(rot) < 0.0:
                vt_m[-1, :] *= -1.0
                rot = vt_m.T @ u_m.T
            trans = cq - rot @ cp
            for idx in range(single.GetNumAtoms()):
                pt = np.array(c0.GetAtomPosition(idx), dtype=np.float64) @ rot.T + trans
                c0.SetAtomPosition(idx, Point3D(float(pt[0]), float(pt[1]), float(pt[2])))
        noh = Chem.RemoveAllHs(single)
        ok_st, _ = verify_3d_stereo_and_sp3(noh, expected_smiles)
        if ok_st:
            out_mols.append(noh)
    return out_mols


def build_unconstrained_fallback_pose(
    smiles: str,
    microstates: dict[str, ReceptorMicrostate],
    *,
    sym_wall_xyz: NDArray[np.float64] | None = None,
) -> PoseCandidate | None:
    """Create a Box-1-centered ETKDGv3 + protein-field MMFF94s fallback pose if MCS is empty."""
    qmol = Chem.MolFromSmiles(smiles)
    if qmol is None:
        return None
    mol_h = Chem.AddHs(qmol)
    params: Any = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.numThreads = 1
    if rdDistGeom.EmbedMolecule(mol_h, params) < 0:
        params.useRandomCoords = True
        if rdDistGeom.EmbedMolecule(mol_h, params) < 0:
            return None
    rdForceFieldHelpers.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=100)
    noh = Chem.RemoveAllHs(mol_h)
    pts, _ = extract_heavy_xyz_and_z(noh)
    shift = np.asarray(BOX1_CENTER_29HN_ANG, dtype=np.float64) - np.mean(pts, axis=0)
    conf = noh.GetConformer()
    for i in range(noh.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(
            i, Point3D(float(p.x + shift[0]), float(p.y + shift[1]), float(p.z + shift[2]))
        )

    rk, rec_st = select_best_clean_receptor(None, microstates)
    rel, _ = protein_field_mmff94_minimize(noh, rec_st, sym_wall_xyz=sym_wall_xyz)
    burial = compute_pocket_contact_burial_score(rel, rec_st, smiles, sym_wall_xyz=sym_wall_xyz)
    min_sw = float(burial["min_sym_dist"])
    return PoseCandidate(
        pose_id="box1_etkdg_fallback",
        source="etkdg_fallback",
        receptor_key=rk,
        tmpl_tag="box1_fallback",
        tmpl_tier="Fallback",
        lig_mol=rel,
        rec_st=rec_st,
        q_cov=0.0,
        sym_cov=0.0,
        pocket_contact_score=float(burial["pocket_contact_score"]),
        site_gate_ok=check_orthosteric_site_gate(rel),
        chirality_ok=verify_3d_stereo_and_sp3(rel, smiles)[0],
        sym_clearance_ok=(not math.isfinite(min_sw)) or (min_sw >= MIN_SYM_CLEARANCE_ANG),
        min_sym_dist_a=min_sw,
    )
