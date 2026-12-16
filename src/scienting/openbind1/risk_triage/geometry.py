# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""SE(3)-invariant Kabsch alignment, zero-leaderboard audit hook, and heavy-atom vdW geometry."""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem, RDLogger
from scipy.spatial.distance import cdist

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.types import (
    BONDI_VDW_RADII_AA,
    CONTACT_CUTOFF_AA,
    DEFAULT_VDW_RADIUS_AA,
    FORBIDDEN_LEADERBOARD_TOKENS,
    S1_ANCHOR_RESIDUES,
    LeaderboardAccessError,
)

_RDLOGGER: Any = RDLogger
_RDLOGGER.DisableLog("rdApp.*")


class ZeroLeaderboardTracker:
    """Explicit runtime tracker attached to a Python audit hook blocking leaderboard paths."""

    def __init__(self) -> None:
        self.access_count: int = 0
        self._installed: bool = False

    def install(self) -> None:
        """Install the zero-leaderboard audit hook once for the current interpreter process."""
        if self._installed:
            return
        watched_events = {"open", "os.stat", "os.listdir", "os.scandir", "pathlib.Path.glob"}

        def _hook(event: str, args: tuple[Any, ...]) -> None:
            if event not in watched_events:
                return
            target = str(args[0]).lower() if args else ""
            if any(tok in target for tok in FORBIDDEN_LEADERBOARD_TOKENS):
                self.access_count += 1
                msg = f"Zero-leaderboard guard blocked {event}({args[0]!r})"
                raise LeaderboardAccessError(msg)

        sys.addaudithook(_hook)
        self._installed = True


def vdw_radius_aa(element_symbol: str) -> float:
    """Return Bondi/Mantina atomic vdW radius in Angstroms (including Boron = 1.92 A)."""
    return BONDI_VDW_RADII_AA.get(element_symbol.upper().strip(), DEFAULT_VDW_RADIUS_AA)


def ligand_size_bin(n_heavy: int) -> str:
    """Map heavy-atom count to canonical S1 burial anchor size bin."""
    if n_heavy <= 15:
        return "le15"
    if n_heavy <= 25:
        return "16_25"
    return "gt25"


def kabsch_so3(
    pts_mobile: NDArray[np.float64],
    pts_target: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute proper-SO(3) det(U)=+1 Kabsch transform minimizing ||(P - mu_p) U + mu_q - Q||_F."""
    p64 = np.asarray(pts_mobile, dtype=np.float64)
    q64 = np.asarray(pts_target, dtype=np.float64)
    mu_p = np.asarray(p64.mean(axis=0), dtype=np.float64)
    mu_q = np.asarray(q64.mean(axis=0), dtype=np.float64)
    cov = (p64 - mu_p).T @ (q64 - mu_q)
    u_left, _, v_t = np.linalg.svd(cov)
    det_sign = 1.0 if float(np.linalg.det(u_left @ v_t)) >= 0.0 else -1.0
    rot = np.asarray(u_left @ np.diag([1.0, 1.0, det_sign]) @ v_t, dtype=np.float64)
    return mu_p, rot, mu_q


def extract_ca_map(st: gemmi.Structure) -> dict[tuple[str, int], NDArray[np.float64]]:
    """Extract canonical (chain, resnum) -> C-alpha xyz coordinate map from model 0."""
    out: dict[tuple[str, int], NDArray[np.float64]] = {}
    if len(st) == 0:
        return out
    for ch in st[0]:
        for res in ch:
            if not scoring._is_aa(res) or res.seqid.num is None:
                continue
            ca = res.find_atom("CA", "*")
            if ca is not None:
                out[(ch.name, int(res.seqid.num))] = np.array(
                    [ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64
                )
    return out


def align_coords_to_ref(
    st: gemmi.Structure,
    ref_ca: dict[tuple[str, int], NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute proper-SO(3) transform mapping ``st`` onto canonical reference C-alpha frame."""
    st_ca = extract_ca_map(st)
    common = sorted(k for k in st_ca if k in ref_ca)
    if len(common) < 3:
        msg = f"Insufficient common C-alpha atoms ({len(common)} < 3) for SO(3) Kabsch alignment"
        raise ValueError(msg)
    pts_p = np.array([st_ca[k] for k in common], dtype=np.float64)
    pts_q = np.array([ref_ca[k] for k in common], dtype=np.float64)
    return kabsch_so3(pts_p, pts_q)


def apply_rigid_transform(
    xyz: NDArray[np.float64],
    mu_p: NDArray[np.float64],
    rot: NDArray[np.float64],
    mu_q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply proper-SO(3) rigid transformation (xyz - mu_p) @ rot + mu_q."""
    if len(xyz) == 0:
        return np.asarray(xyz.copy(), dtype=np.float64)
    return np.asarray((np.asarray(xyz, dtype=np.float64) - mu_p) @ rot + mu_q, dtype=np.float64)


def align_structure_to_ref_ca(
    st: gemmi.Structure,
    ref_ca: dict[tuple[str, int], NDArray[np.float64]],
) -> gemmi.Structure:
    """Return a clone of ``st`` rigidly superposed onto ``ref_ca`` via proper-SO(3) Kabsch."""
    mu_p, rot, mu_q = align_coords_to_ref(st, ref_ca)
    out = st.clone()
    for ch in out[0]:
        for res in ch:
            for atom in res:
                pt = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
                aligned = (pt - mu_p) @ rot + mu_q
                atom.pos = gemmi.Position(float(aligned[0]), float(aligned[1]), float(aligned[2]))
    return out


def extract_protein_heavy(
    st: gemmi.Structure,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[tuple[str, int, str, str]]]:
    """Return polymer heavy-atom coordinates, Bondi vdW radii, and (chain, resnum, aa, atom)."""
    coords: list[list[float]] = []
    radii: list[float] = []
    meta: list[tuple[str, int, str, str]] = []
    if len(st) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64), meta
    for ch in st[0]:
        for res in ch:
            if not scoring._is_aa(res) or res.seqid.num is None:
                continue
            rname = scoring._std_aa_name(res.name)
            rnum = int(res.seqid.num)
            seen: set[str] = set()
            for atom in res.first_conformer():
                if atom.is_hydrogen():
                    continue
                aname = atom.name.strip()
                if aname in seen:
                    continue
                seen.add(aname)
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                radii.append(vdw_radius_aa(atom.element.name))
                meta.append((ch.name, rnum, rname, aname))
    if not coords:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64), meta
    return np.asarray(coords, dtype=np.float64), np.asarray(radii, dtype=np.float64), meta


def extract_wall_heavy(wall_pdb: pathlib.Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract symmetry-wall heavy-atom coordinates and Bondi vdW radii from PDB."""
    st = gemmi.read_structure(str(wall_pdb))
    coords: list[list[float]] = []
    radii: list[float] = []
    for ch in st[0]:
        for res in ch:
            for atom in res.first_conformer():
                if atom.is_hydrogen():
                    continue
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                radii.append(vdw_radius_aa(atom.element.name))
    return np.asarray(coords, dtype=np.float64), np.asarray(radii, dtype=np.float64)


def mol_heavy_xyz_and_vdw(mol: Chem.Mol) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return heavy-atom coordinates (N, 3) and Bondi vdW radii (N,) for an RDKit Mol."""
    mol_h = Chem.RemoveAllHs(Chem.Mol(mol))
    conf = mol_h.GetConformer()
    n_atoms = mol_h.GetNumAtoms()
    xyz = np.zeros((n_atoms, 3), dtype=np.float64)
    rad = np.zeros(n_atoms, dtype=np.float64)
    for idx in range(n_atoms):
        pos = conf.GetAtomPosition(idx)
        xyz[idx] = [pos.x, pos.y, pos.z]
        rad[idx] = vdw_radius_aa(mol_h.GetAtomWithIdx(idx).GetSymbol())
    return xyz, rad


def compute_heavy_physical_geometry(
    rec_st: gemmi.Structure,
    lig_mol: Chem.Mol,
    ref_ca: dict[tuple[str, int], NDArray[np.float64]],
    wall_xyz: NDArray[np.float64],
    wall_vdw: NDArray[np.float64],
) -> tuple[float, float, float]:
    """Compute SE(3)-invariant heavy-atom vdW clash and S1/total contact densities."""
    mu_p, rot, mu_q = align_coords_to_ref(rec_st, ref_ca)
    rec_xyz, rec_vdw, rec_meta = extract_protein_heavy(rec_st)
    lig_xyz, lig_vdw = mol_heavy_xyz_and_vdw(lig_mol)
    if len(lig_xyz) == 0 or len(rec_xyz) == 0:
        msg = "Empty ligand or receptor heavy atoms in compute_heavy_physical_geometry"
        raise ValueError(msg)
    rec_al = apply_rigid_transform(rec_xyz, mu_p, rot, mu_q)
    lig_al = apply_rigid_transform(lig_xyz, mu_p, rot, mu_q)
    env_xyz = np.vstack([rec_al, wall_xyz]) if len(wall_xyz) > 0 else rec_al
    env_vdw = np.concatenate([rec_vdw, wall_vdw]) if len(wall_vdw) > 0 else rec_vdw
    dmat_env = cdist(lig_al, env_xyz)
    r_vdw_env = float(np.min(dmat_env / (lig_vdw[:, None] + env_vdw[None, :])))

    dmat_rec = dmat_env[:, : len(rec_al)]
    s1_mask = np.array([(m[0], m[1]) in S1_ANCHOR_RESIDUES for m in rec_meta], dtype=bool)
    n_s1 = int(np.sum(dmat_rec[:, s1_mask] <= CONTACT_CUTOFF_AA)) if np.any(s1_mask) else 0
    n_tot = int(np.sum(dmat_rec <= CONTACT_CUTOFF_AA))
    n_ha = float(len(lig_xyz))
    return r_vdw_env, n_s1 / n_ha, n_tot / n_ha
