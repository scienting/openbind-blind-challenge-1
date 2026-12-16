# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Pocket-PCA holo receptor feature extraction, medoid selection, and P 4_3 2 2 wall."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import gemmi
import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.physics.types import (
    BANNED_RECEPTOR_PDB_IDS,
    BOX1_CENTER_29HN_ANG,
    CANONICAL_CHAIN_A_BOUNDS,
    CANONICAL_CHAIN_B_BOUNDS,
    CANONICAL_RECEPTOR_HEAVY_ATOMS,
    TYR161_MAJOR_PDB_ID,
    TYR161_MINOR_PDB_ID,
    ReceptorMicrostate,
    ReceptorPrepError,
)
from scienting.openbind1.scoring import _is_aa, _std_aa_name
from scienting.openbind1.validation.gates import (
    CANONICAL_29HN_CELL,
    CANONICAL_29HN_SG,
    check_protein_bond_integrity,
)

POCKET_PCA_RESIDUE_SPEC: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("A", 83, ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2")),
    ("A", 84, ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ")),
    ("B", 51, ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2")),
    ("B", 75, ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2")),
    ("B", 129, ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2")),
    ("B", 130, ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH")),
    ("B", 135, ("N", "CA", "C", "O", "CB", "OG")),
    ("B", 151, ("N", "CA", "C", "O")),
    ("B", 152, ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2")),
    ("B", 153, ("N", "CA", "C", "O")),
    ("B", 154, ("N", "CA", "C", "O", "CB", "CG1", "CG2")),
    ("B", 155, ("N", "CA", "C", "O", "CB", "CG1", "CG2")),
    ("B", 156, ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1")),
    ("B", 161, ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH")),
)

POCKET_PCA_CHI_SPEC: tuple[
    tuple[str, int, tuple[str, str, str, str], tuple[str, str, str, str] | None, float],
    ...,
] = (
    ("A", 83, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1"), 1.5),
    ("A", 84, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1"), 1.5),
    ("B", 51, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1"), 1.5),
    ("B", 75, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1"), 1.5),
    ("B", 129, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1"), 1.5),
    ("B", 130, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1"), 1.5),
    ("B", 135, ("N", "CA", "CB", "OG"), None, 1.5),
    ("B", 152, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1"), 1.5),
    ("B", 161, ("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1"), 3.0),
)


def compute_dihedral_deg(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> float:
    """Compute signed IUPAC dihedral angle in degrees in ``[-180, 180]``."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    norm_b1 = float(np.linalg.norm(b1))
    if norm_b1 < 1e-12:
        return 0.0
    b1_u = b1 / norm_b1
    v = b0 - float(np.dot(b0, b1_u)) * b1_u
    w = b2 - float(np.dot(b2, b1_u)) * b1_u
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1_u, v), w)), float(np.dot(v, w)))))


def check_full_protein_bond_integrity(
    rec_st: gemmi.Structure,
    *,
    min_peptide_cn_a: float = 1.15,
    max_peptide_cn_a: float = 1.55,
) -> tuple[bool, list[str]]:
    """Verify intra-residue covalent bonds and consecutive peptide C-N bonds."""
    intra_ok, viols = check_protein_bond_integrity(rec_st)
    all_viols = list(viols)
    if len(rec_st) > 0:
        for ch in rec_st[0]:
            res_list = [r for r in ch if r.seqid.num is not None and _is_aa(r)]
            for i in range(len(res_list) - 1):
                r1, r2 = res_list[i], res_list[i + 1]
                if r1.seqid.num is None or r2.seqid.num is None:
                    continue
                if int(r2.seqid.num) != int(r1.seqid.num) + 1:
                    continue
                if "C" in r1 and "N" in r2:
                    d_cn = float(r1["C"][0].pos.dist(r2["N"][0].pos))
                    if d_cn < min_peptide_cn_a or d_cn > max_peptide_cn_a:
                        all_viols.append(f"{ch.name}:{r1.seqid.num}C-{r2.seqid.num}N={d_cn:.3f}A")
    return bool(intra_ok and not all_viols), all_viols


def count_receptor_heavy_atoms(rec_st: gemmi.Structure) -> int:
    """Count non-hydrogen polymer atoms across model 0 of ``rec_st``."""
    if len(rec_st) == 0:
        return 0
    total = 0
    for ch in rec_st[0]:
        for res in ch:
            if not _is_aa(res):
                continue
            for atom in res.first_conformer():
                if not atom.is_hydrogen():
                    total += 1
    return total


def measure_tyr161_rotamer(rec_st: gemmi.Structure) -> tuple[bool, float, str]:
    """Measure NS3:Tyr161 chi1 angle (deg) and classify ``major`` vs ``minor`` cluster."""
    if len(rec_st) == 0:
        return False, 0.0, "unknown"
    ch_b = rec_st[0].find_chain("B")
    if ch_b is None:
        return False, 0.0, "unknown"
    for res in ch_b:
        if (
            res.seqid.num is not None
            and int(res.seqid.num) == 161
            and _std_aa_name(res.name) == "TYR"
        ):
            if not all(k in res for k in ("N", "CA", "CB", "CG")):
                return False, 0.0, "unknown"
            pts = [
                np.array([res[k][0].pos.x, res[k][0].pos.y, res[k][0].pos.z], dtype=np.float64)
                for k in ("N", "CA", "CB", "CG")
            ]
            chi1 = compute_dihedral_deg(pts[0], pts[1], pts[2], pts[3])
            # Major compact S1 sits near trans (|chi1| >= 165 deg, e.g. 7H1T/7H2O);
            # minor expanded S1 rotates toward -153 deg (|chi1| < 165 deg, e.g. 7I9N/7IA8).
            cluster = "minor" if abs(chi1) < 165.0 else "major"
            return True, chi1, cluster
    return False, 0.0, "unknown"


def extract_pocket_feature_vector(
    rec_st: gemmi.Structure,
    *,
    allow_partial: bool = False,
) -> NDArray[np.float64] | None:
    """Extract heavy-atom coordinates + weighted sin/cos(chi1, chi2) pocket feature vector."""
    res_map: dict[tuple[str, int], gemmi.Residue] = {}
    if len(rec_st) > 0:
        for ch in rec_st[0]:
            if ch.name not in ("A", "B"):
                continue
            for res in ch:
                if res.seqid.num is not None:
                    res_map[(ch.name, int(res.seqid.num))] = res

    feats: list[float] = []
    for ch_name, seq_num, atom_names in POCKET_PCA_RESIDUE_SPEC:
        found_res: gemmi.Residue | None = res_map.get((ch_name, seq_num))
        for aname in atom_names:
            if found_res is not None and aname in found_res:
                p = found_res[aname][0].pos
                feats.extend([float(p.x), float(p.y), float(p.z)])
            elif allow_partial:
                feats.extend([float("nan"), float("nan"), float("nan")])
            else:
                return None

    for ch_name, seq_num, chi1_atoms, chi2_atoms, weight in POCKET_PCA_CHI_SPEC:
        found_chi_res: gemmi.Residue | None = res_map.get((ch_name, seq_num))
        for chi_def in (chi1_atoms, chi2_atoms):
            if chi_def is None:
                continue
            if found_chi_res is not None and all(a in found_chi_res for a in chi_def):
                pts = [
                    np.array(
                        [
                            found_chi_res[a][0].pos.x,
                            found_chi_res[a][0].pos.y,
                            found_chi_res[a][0].pos.z,
                        ],
                        dtype=np.float64,
                    )
                    for a in chi_def
                ]
                ang_rad = math.radians(compute_dihedral_deg(pts[0], pts[1], pts[2], pts[3]))
                feats.extend([weight * math.sin(ang_rad), weight * math.cos(ang_rad)])
            elif allow_partial:
                feats.extend([float("nan"), float("nan")])
            else:
                return None

    return np.asarray(feats, dtype=np.float64)


def select_pocket_pca_medoids(
    candidates: Sequence[tuple[str, Path, float]],
    *,
    n_microstates: int = 5,
) -> list[str]:
    """Select orthogonal clean high-resolution Pocket-PCA medoids via SVD + PAM."""
    valid_ids: list[str] = []
    feats: list[NDArray[np.float64]] = []
    for pdb_id, pdb_path, res_a in candidates:
        if pdb_id.upper() in BANNED_RECEPTOR_PDB_IDS:
            continue
        if res_a > 2.0:
            continue
        st = gemmi.read_structure(str(pdb_path))
        st.setup_entities()
        st.remove_alternative_conformations()
        if count_receptor_heavy_atoms(st) != CANONICAL_RECEPTOR_HEAVY_ATOMS:
            continue
        ch_a = st[0].find_chain("A")
        ch_b = st[0].find_chain("B")
        if ch_a is None or ch_b is None:
            continue
        rnums_a = {int(r.seqid.num) for r in ch_a if _is_aa(r) and r.seqid.num is not None}
        rnums_b = {int(r.seqid.num) for r in ch_b if _is_aa(r) and r.seqid.num is not None}
        exp_a = set(range(CANONICAL_CHAIN_A_BOUNDS[0], CANONICAL_CHAIN_A_BOUNDS[1] + 1))
        exp_b = set(range(CANONICAL_CHAIN_B_BOUNDS[0], CANONICAL_CHAIN_B_BOUNDS[1] + 1))
        if rnums_a != exp_a or rnums_b != exp_b:
            continue
        ok_b, _ = check_full_protein_bond_integrity(st)
        if not ok_b:
            continue
        vec = extract_pocket_feature_vector(st, allow_partial=False)
        if vec is None:
            continue
        valid_ids.append(pdb_id)
        feats.append(vec)

    if not valid_ids:
        msg = "No clean high-resolution receptors available for Pocket-PCA selection."
        raise ReceptorPrepError(msg)

    chosen: list[str] = []
    for anchor in (TYR161_MAJOR_PDB_ID, TYR161_MINOR_PDB_ID):
        if anchor in valid_ids and anchor not in chosen:
            chosen.append(anchor)

    if len(valid_ids) <= n_microstates:
        for pid in valid_ids:
            if pid not in chosen:
                chosen.append(pid)
        return chosen[:n_microstates]

    mat = np.vstack(feats)
    centered = mat - np.mean(mat, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k_dim = min(6, vt.shape[0])
    proj = centered @ vt[:k_dim].T
    dmat = np.linalg.norm(proj[:, None, :] - proj[None, :, :], axis=2)

    chosen_idx = [valid_ids.index(pid) for pid in chosen]
    if not chosen_idx:
        chosen_idx.append(int(np.argmin(np.sum(dmat, axis=1))))
    while len(chosen_idx) < n_microstates:
        min_d = np.min(dmat[:, chosen_idx], axis=1)
        min_d[chosen_idx] = -1.0
        next_i = int(np.argmax(min_d))
        if min_d[next_i] <= 0.0:
            break
        chosen_idx.append(next_i)
    return [valid_ids[i] for i in chosen_idx]


def select_best_clean_receptor(
    donor_rec_st: gemmi.Structure | None,
    microstates: dict[str, ReceptorMicrostate],
) -> tuple[str, gemmi.Structure]:
    """Project donor receptor onto Pocket-PCA features and pick closest clean microstate."""
    if not microstates:
        msg = "Empty Pocket-PCA microstate ensemble."
        raise ReceptorPrepError(msg)
    ordered_keys = sorted(microstates.keys())
    if donor_rec_st is None:
        key0 = TYR161_MAJOR_PDB_ID if TYR161_MAJOR_PDB_ID in microstates else ordered_keys[0]
        return key0, microstates[key0].read_clean_structure()

    donor_vec = extract_pocket_feature_vector(donor_rec_st, allow_partial=True)
    if donor_vec is None:
        key0 = TYR161_MAJOR_PDB_ID if TYR161_MAJOR_PDB_ID in microstates else ordered_keys[0]
        return key0, microstates[key0].read_clean_structure()

    best_key = ordered_keys[0]
    best_dist = float("inf")
    for rk in ordered_keys:
        ms_st = microstates[rk].read_clean_structure()
        ms_vec = extract_pocket_feature_vector(ms_st, allow_partial=True)
        if ms_vec is None:
            continue
        mask = np.isfinite(donor_vec) & np.isfinite(ms_vec)
        if int(np.sum(mask)) < 12:
            continue
        dist = float(np.sqrt(np.mean((donor_vec[mask] - ms_vec[mask]) ** 2)))
        if dist < best_dist:
            best_dist = dist
            best_key = rk
    return best_key, microstates[best_key].read_clean_structure()


def extract_p4322_sym_wall_29hn(
    ref_29hn_cif: Path,
    *,
    center_ang: tuple[float, float, float] = BOX1_CENTER_29HN_ANG,
    radius_ang: float = 20.0,
) -> NDArray[np.float64]:
    """Extract non-identity P 4_3 2 2 crystallographic symmetry-mate heavy atoms around Box 1."""
    st = gemmi.read_structure(str(ref_29hn_cif))
    if not st.cell.is_crystal():
        st.cell = gemmi.UnitCell(*CANONICAL_29HN_CELL)
        st.spacegroup_hm = CANONICAL_29HN_SG
    st.setup_cell_images()
    ns = gemmi.NeighborSearch(st[0], st.cell, radius_ang + 2.0).populate(include_h=False)
    qp = gemmi.Position(*center_ang)
    pts: list[list[float]] = []
    for mark in ns.find_atoms(qp, "\0", radius=radius_ang):
        ch = st[0][mark.chain_idx]
        res = ch[mark.residue_idx]
        if not _is_aa(res):
            continue
        atom = res[mark.atom_idx]
        nim = st.cell.find_nearest_pbc_image(qp, atom.pos, mark.image_idx)
        if mark.image_idx == 0 and nim.same_asu():
            continue
        pos = st.cell.find_nearest_pbc_position(qp, atom.pos, mark.image_idx)
        pts.append([float(pos.x), float(pos.y), float(pos.z)])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)
