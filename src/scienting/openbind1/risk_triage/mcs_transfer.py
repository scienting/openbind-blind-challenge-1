# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""3D-coordinate-aware deterministic bounded MCS template-transfer pose generator (Bench-142 CV)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.spatial.distance import cdist

from scienting.openbind1.risk_triage.geometry import (
    align_coords_to_ref,
    apply_rigid_transform,
    compute_heavy_physical_geometry,
    extract_ca_map,
    kabsch_so3,
    mol_heavy_xyz_and_vdw,
)
from scienting.openbind1.risk_triage.types import CA_TIEBREAK_ANCHORS

_ALLCHEM: Any = AllChem
_MURCKO: Any = MurckoScaffold


def _relax_mmff_or_uff(
    mol_h: Chem.Mol,
    *,
    max_iters: int = 80,
    fixed_atoms: Sequence[int] = (),
) -> None:
    ff: Any = None
    if _ALLCHEM.MMFFHasAllMoleculeParams(mol_h):
        props = _ALLCHEM.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if props is not None:
            ff = _ALLCHEM.MMFFGetMoleculeForceField(mol_h, props)
    if ff is None:
        ff = _ALLCHEM.UFFGetMoleculeForceField(mol_h)
    if ff is None:
        return
    for idx in fixed_atoms:
        if hasattr(ff, "MMFFAddPositionConstraint"):
            ff.MMFFAddPositionConstraint(int(idx), 0.2, 50.0)
        else:
            ff.AddFixedPoint(int(idx))
    ff.Minimize(maxIts=max_iters)


def _centroid_fallback_pose(
    q_mol: Chem.Mol,
    target_centroid: NDArray[np.float64],
    *,
    seed: int,
) -> Chem.Mol:
    mol_h = Chem.AddHs(Chem.Mol(q_mol))
    ps = _ALLCHEM.ETKDGv3()
    ps.randomSeed = seed
    if _ALLCHEM.EmbedMolecule(mol_h, ps) != 0:
        _ALLCHEM.EmbedMolecule(mol_h, randomSeed=seed, useRandomCoords=True)
    _relax_mmff_or_uff(mol_h, max_iters=100)
    mol_no_h = Chem.RemoveAllHs(mol_h)
    conf = mol_no_h.GetConformer()
    pts = np.array([list(conf.GetAtomPosition(i)) for i in range(mol_no_h.GetNumAtoms())])
    shift = target_centroid - pts.mean(axis=0)
    for i in range(mol_no_h.GetNumAtoms()):
        p = pts[i] + shift
        conf.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))
    return mol_no_h


def build_3d_invariant_template_pose(
    query_smiles: str,
    tmpl_mol: Chem.Mol,
    tmpl_rec_st: gemmi.Structure,
    ref_ca: dict[tuple[str, int], NDArray[np.float64]],
    wall_xyz: NDArray[np.float64],
    wall_vdw: NDArray[np.float64],
    *,
    seed: int = 42,
    mcs_timeout_s: int = 2,
) -> tuple[Chem.Mol, float, float]:
    """Build deterministic 3D-automorphism-resolved template-transfer pose for Bench-142 CV."""
    q_raw = Chem.MolFromSmiles(query_smiles)
    if q_raw is None:
        msg = f"Invalid query SMILES: {query_smiles!r}"
        raise ValueError(msg)
    q_no_h = Chem.RemoveAllHs(q_raw)
    q_ranks: list[int] = list(Chem.CanonicalRankAtoms(q_no_h, breakTies=True))
    q_order = [0] * q_no_h.GetNumAtoms()
    for old_idx, rank in enumerate(q_ranks):
        q_order[rank] = old_idx
    q_mol = Chem.RenumberAtoms(q_no_h, q_order)

    t_no_h = Chem.RemoveAllHs(Chem.Mol(tmpl_mol))
    t_ranks_2d: list[int] = list(Chem.CanonicalRankAtoms(t_no_h, breakTies=False))
    mu_p, rot, mu_q = align_coords_to_ref(tmpl_rec_st, ref_ca)
    st_ca = extract_ca_map(tmpl_rec_st)
    anchors = np.array(
        [
            apply_rigid_transform(st_ca[k][None, :], mu_p, rot, mu_q)[0]
            if k in st_ca
            else ref_ca[k]
            for k in CA_TIEBREAK_ANCHORS
        ],
        dtype=np.float64,
    )
    t_xyz, _ = mol_heavy_xyz_and_vdw(t_no_h)
    t_al = apply_rigid_transform(t_xyz, mu_p, rot, mu_q)
    dists = cdist(t_al, anchors)
    t_keys = [
        (t_ranks_2d[i], tuple(round(float(d) * 1e4) for d in dists[i]))
        for i in range(t_no_h.GetNumAtoms())
    ]
    t_order = [idx for idx, _ in sorted(enumerate(t_keys), key=lambda kv: kv[1])]
    t_mol = Chem.RenumberAtoms(t_no_h, t_order)
    t_centroid = t_xyz.mean(axis=0) if len(t_xyz) > 0 else np.zeros(3, dtype=np.float64)

    t0 = time.perf_counter()
    params: Any = rdFMCS.MCSParameters()
    params.AtomTyper = rdFMCS.AtomCompare.CompareElements
    params.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    params.BondCompareParameters.RingMatchesRingOnly = True
    params.BondCompareParameters.CompleteRingsOnly = True
    params.Timeout = mcs_timeout_s
    res = rdFMCS.FindMCS([q_mol, t_mol], params)
    if res.canceled or res.numAtoms < 4:
        q_scaf = _MURCKO.GetScaffoldForMol(q_mol)
        t_scaf = _MURCKO.GetScaffoldForMol(t_mol)
        if q_scaf.GetNumAtoms() >= 4 and t_scaf.GetNumAtoms() >= 4:
            params.Timeout = 1
            res2 = rdFMCS.FindMCS([q_scaf, t_scaf], params)
            if res2.numAtoms > res.numAtoms:
                res = res2
    mcs_s = time.perf_counter() - t0
    if res.numAtoms < 4 or not res.smartsString:
        return _centroid_fallback_pose(q_mol, t_centroid, seed=seed), 0.0, mcs_s

    mcs_q = Chem.MolFromSmarts(res.smartsString)
    if mcs_q is None:
        return _centroid_fallback_pose(q_mol, t_centroid, seed=seed), 0.0, mcs_s

    q_matches = q_mol.GetSubstructMatches(mcs_q, uniquify=False, maxMatches=16)
    t_matches = t_mol.GetSubstructMatches(mcs_q, uniquify=False, maxMatches=16)
    if not q_matches or not t_matches:
        return _centroid_fallback_pose(q_mol, t_centroid, seed=seed), 0.0, mcs_s

    mcs_cov = float(mcs_q.GetNumAtoms() / max(1, q_mol.GetNumAtoms()))
    q_match = q_matches[0]
    t_conf = t_mol.GetConformer()
    seen_coords: list[NDArray[np.float64]] = []
    cand_t_matches: list[tuple[int, ...]] = []
    for tm in t_matches:
        c_arr = np.array([list(t_conf.GetAtomPosition(idx)) for idx in tm], dtype=np.float64)
        if not any(float(np.max(np.abs(c_arr - prev))) < 1e-2 for prev in seen_coords):
            seen_coords.append(c_arr)
            cand_t_matches.append(tm)
        if len(cand_t_matches) >= 6:
            break

    best_mol: Chem.Mol | None = None
    best_score: tuple[float, float] = (-1e9, -1e9)
    for tm in cand_t_matches:
        coord_map = {
            q_idx: t_conf.GetAtomPosition(t_idx) for q_idx, t_idx in zip(q_match, tm, strict=True)
        }
        mol_h = Chem.AddHs(Chem.Mol(q_mol))
        ps = _ALLCHEM.ETKDGv3()
        ps.randomSeed = seed
        ps.SetCoordMap(coord_map)
        cid = _ALLCHEM.EmbedMolecule(mol_h, ps)
        if cid != 0:
            cid = _ALLCHEM.EmbedMolecule(
                mol_h, coordMap=coord_map, randomSeed=seed, useRandomCoords=True
            )
        if cid != 0:
            mol_no_h = _centroid_fallback_pose(q_mol, t_centroid, seed=seed)
        else:
            conf_h = mol_h.GetConformer()
            p_sub = np.array([list(conf_h.GetAtomPosition(i)) for i in q_match], dtype=np.float64)
            q_sub = np.array([list(t_conf.GetAtomPosition(i)) for i in tm], dtype=np.float64)
            m_p, r_m, m_q = kabsch_so3(p_sub, q_sub)
            for a_i in range(mol_h.GetNumAtoms()):
                p0 = np.array(list(conf_h.GetAtomPosition(a_i)), dtype=np.float64)
                p1 = (p0 - m_p) @ r_m + m_q
                conf_h.SetAtomPosition(a_i, (float(p1[0]), float(p1[1]), float(p1[2])))
            _relax_mmff_or_uff(mol_h, max_iters=80, fixed_atoms=q_match)
            mol_no_h = Chem.RemoveAllHs(mol_h)
        rvdw, s1_den, _ = compute_heavy_physical_geometry(
            tmpl_rec_st, mol_no_h, ref_ca, wall_xyz, wall_vdw
        )
        sc = (round(rvdw, 4), round(s1_den, 4))
        if sc > best_score:
            best_score = sc
            best_mol = mol_no_h

    if best_mol is None:
        return _centroid_fallback_pose(q_mol, t_centroid, seed=seed), mcs_cov, mcs_s
    return best_mol, mcs_cov, mcs_s
