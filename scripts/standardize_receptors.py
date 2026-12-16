#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 Experiment M3: 154-Receptor Standardization, 4-Quadrant LOO LDDT-LP Ranking,
29HN Numbering Verification, and 80-Atom P4322 Symmetry Wall.

Outputs under data/holo_library/:
  - receptors_154/<PDB_ID>.pdb (154 standardized P4322 S1 holo receptors: exact 195 res
    A:50-88, B:16-171; 1,476 heavy atoms; WT cZiPro topology; local-Kabsch grafted missing
    surface sidechains/termini verified for 0 internal clashes < 1.2 A; single highest-occ
    altloc; 0 H; 2 TER records; 0 REMARK/header leaks)
  - p4322_154_lddt_lp_rank.csv (all 154 receptors ranked by LOO LDDT-LP descending, #1=7H2O,
    with Tyr161/Asp129 geometry, 4-quadrant annotation, resolution, RSCC, grafting/clash QC,
    and SHA-256)
  - p4322_symmetry_wall_trimmed80.pdb & p4322_symmetry_wall_trimmed80.json (D:GLU66 CG/CD/
    OE1/OE2 stripped; verified 0/154 < 2.2 A true P4322 crystal-ligand clashes)
  - receptor_standardization_telemetry.json (full per-crystal symmetry-wall telemetry,
    29HN numbering parity and quadrant annotation, LOO ceilings, mutation reversions,
    and scoring.py 142/142 check)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from build_holo_library import (  # noqa: E402
    PRIMARY_5_STATE_RECEPTORS,
    RAW_OPENBIND_DIR,
    compute_unit_to_7h2o_transform,
    find_protease_units,
    get_ca_pos,
    kabsch_superpose,
    select_best_altloc_atoms,
)
from scienting.openbind1.scoring import (  # noqa: E402
    _align_residue_pairs,
    compute_bisy_rmsd_and_lddt_pli,
    compute_lddt_lp,
)
from scienting.openbind1.validation.gates import _BACKBONE_BONDS, _SIDECHAIN_BONDS  # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUT_DIR = ROOT / "data" / "holo_library"
REC154_DIR = OUT_DIR / "receptors_154"
CATALOG_JSON = OUT_DIR / "s1_holo_catalog.json"
WALL84_PDB = OUT_DIR / "p4322_symmetry_wall.pdb"
WALL84_JSON = OUT_DIR / "p4322_symmetry_wall.json"
LDQ_PARQUET = ROOT / "data" / "processed" / "ligand_density_quality.parquet"
BENCH_TARGETS_CSV = ROOT / "data" / "benchmark_142" / "targets.csv"

WALL80_PDB = OUT_DIR / "p4322_symmetry_wall_trimmed80.pdb"
WALL80_JSON = OUT_DIR / "p4322_symmetry_wall_trimmed80.json"
RANK_CSV = OUT_DIR / "p4322_154_lddt_lp_rank.csv"
TELEMETRY_JSON = OUT_DIR / "receptor_standardization_telemetry.json"

STRIP_WALL_ATOMS: frozenset[tuple[str, int, str]] = frozenset(
    {
        ("D", 66, "CG"),
        ("D", 66, "CD"),
        ("D", 66, "OE1"),
        ("D", 66, "OE2"),
    }
)

_SYMMETRIC_SIDECHAIN_SWAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "ARG": (("NH1", "NH2"),),
    "VAL": (("CG1", "CG2"),),
    "LEU": (("CD1", "CD2"),),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def get_atom_map(
    res: gemmi.Residue,
    R: np.ndarray | None = None,
    t: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, gemmi.Element, float]]:
    out: dict[str, tuple[np.ndarray, gemmi.Element, float]] = {}
    for a in select_best_altloc_atoms(res, heavy_only=True):
        xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
        if R is not None and t is not None:
            xyz = xyz @ R.T + t
        out[a.name.strip()] = (xyz, a.element, float(a.b_iso))
    return out


def local_kabsch(
    ref_points_list: list[np.ndarray],
    tgt_points_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if len(ref_points_list) < 3:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    P = np.array(ref_points_list, dtype=np.float64)
    Q = np.array(tgt_points_list, dtype=np.float64)
    Rl, tl, _ = kabsch_superpose(P, Q)
    return Rl, tl


def rotate_about_axis(
    pts: np.ndarray,
    origin: np.ndarray,
    axis_end: np.ndarray,
    angle_rad: float,
) -> np.ndarray:
    """Rodrigues rigid rotation of points around the directed axis (origin -> axis_end)."""
    axis = axis_end - origin
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9 or abs(angle_rad) < 1e-12:
        return pts.copy()
    k = axis / norm
    v = pts - origin[None, :]
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kv = np.cross(k[None, :], v)
    kdotv = np.sum(v * k[None, :], axis=1, keepdims=True)
    return origin[None, :] + v * c + kv * s + k[None, :] * kdotv * (1.0 - c)


def build_nonbonded_mask(
    atoms_meta: list[tuple[str, int, str, str]],
) -> np.ndarray:
    """Return boolean matrix True for all non-bonded heavy-atom pairs (upper triangle)."""
    n = len(atoms_meta)
    key_to_idx = {(c, rn, an): i for i, (c, rn, _, an) in enumerate(atoms_meta)}
    bonded = np.zeros((n, n), dtype=bool)
    np.fill_diagonal(bonded, True)

    # Intra-residue covalent bonds
    by_res: dict[tuple[str, int, str], list[int]] = {}
    for i, (c, rn, rname, _) in enumerate(atoms_meta):
        by_res.setdefault((c, rn, rname), []).append(i)
    for (c, rn, rname), _ in by_res.items():
        bonds = _BACKBONE_BONDS + _SIDECHAIN_BONDS.get(rname, ())
        for a1, a2, _ in bonds:
            i1 = key_to_idx.get((c, rn, a1))
            i2 = key_to_idx.get((c, rn, a2))
            if i1 is not None and i2 is not None:
                bonded[i1, i2] = True
                bonded[i2, i1] = True
        # Peptide bond C(i) - N(i+1)
        ic = key_to_idx.get((c, rn, "C"))
        inext = key_to_idx.get((c, rn + 1, "N"))
        if ic is not None and inext is not None:
            bonded[ic, inext] = True
            bonded[inext, ic] = True

    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    return upper & (~bonded)


def standardize_receptor_154(
    pdb_id: str,
    unit: dict[str, Any],
    R: np.ndarray,
    t: np.ndarray,
    ref_A_map: dict[int, gemmi.Residue],
    ref_B_map: dict[int, gemmi.Residue],
    out_path: Path,
    nonbonded_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Standardize a closed P4322 unit into exact 7H2O topology (195 res, 1,476 heavy atoms)."""
    out_st = gemmi.Structure()
    out_st.name = pdb_id
    out_model = gemmi.Model("1")

    # First pass: collect present crystal heavy atoms in 7H2O frame so terminal-graft
    # collision checks can evaluate non-adjacent steric clearance before finalizing placement.
    present_crystal_pts: list[tuple[str, int, str, np.ndarray]] = []
    for ch_l, seq_range, umap, _ref_map, offset in [
        ("A", list(range(50, 89)), unit["mA"], ref_A_map, 50),
        ("B", list(range(16, 172)), unit["mB"], ref_B_map, 16),
    ]:
        for rnum in seq_range:
            idx = rnum - offset
            if idx in umap:
                src_am = get_atom_map(umap[idx], R, t)
                for an, (xyz, _, _) in src_am.items():
                    present_crystal_pts.append((ch_l, rnum, an, xyz))

    # Pre-compute contiguous missing-residue blocks per chain so multi-residue termini
    # (e.g. 7VLH B:16-17, 7H26 B:169-171) and internal gaps (9QSP B:30-31) transform as
    # single rigid blocks preserving every internal and junction C(i)-N(i+1) peptide bond.
    missing_block_coords: dict[tuple[str, int], dict[str, tuple[np.ndarray, float]]] = {}
    for ch_l, seq_range, umap, ref_map, offset in [
        ("A", list(range(50, 89)), unit["mA"], ref_A_map, 50),
        ("B", list(range(16, 172)), unit["mB"], ref_B_map, 16),
    ]:
        present_rnums = sorted(idx + offset for idx in umap)
        missing_rnums = [rn for rn in seq_range if (rn - offset) not in umap]
        blocks: list[list[int]] = []
        for rn in missing_rnums:
            if not blocks or rn != blocks[-1][-1] + 1:
                blocks.append([rn])
            else:
                blocks[-1].append(rn)

        for blk in blocks:
            left_cands = [rn for rn in present_rnums if rn < blk[0]]
            right_cands = [rn for rn in present_rnums if rn > blk[-1]]
            p_ref: list[np.ndarray] = []
            p_tgt: list[np.ndarray] = []
            if left_cands and right_cands:
                for anchor_rn in (max(left_cands), min(right_cands)):
                    r_adj = get_atom_map(ref_map[anchor_rn])
                    t_adj = get_atom_map(umap[anchor_rn - offset], R, t)
                    for an in ("N", "CA", "C"):
                        if an in r_adj and an in t_adj:
                            p_ref.append(r_adj[an][0])
                            p_tgt.append(t_adj[an][0])
            elif left_cands:
                anchor_rn = max(left_cands)
                r_adj = get_atom_map(ref_map[anchor_rn])
                t_adj = get_atom_map(umap[anchor_rn - offset], R, t)
                for an in ("CA", "C", "O"):
                    if an in r_adj and an in t_adj:
                        p_ref.append(r_adj[an][0])
                        p_tgt.append(t_adj[an][0])
            elif right_cands:
                anchor_rn = min(right_cands)
                r_adj = get_atom_map(ref_map[anchor_rn])
                t_adj = get_atom_map(umap[anchor_rn - offset], R, t)
                for an in ("N", "CA", "C"):
                    if an in r_adj and an in t_adj:
                        p_ref.append(r_adj[an][0])
                        p_tgt.append(t_adj[an][0])

            Rl, tl = local_kabsch(p_ref, p_tgt)
            blk_atom_keys: list[tuple[int, str, float]] = []
            blk_ref_pts: list[np.ndarray] = []
            for rn in blk:
                ref_r = ref_map[rn]
                ref_am = get_atom_map(ref_r)
                for ra in select_best_altloc_atoms(ref_r, heavy_only=True):
                    an = ra.name.strip()
                    xyz_r, _, biso = ref_am[an]
                    blk_atom_keys.append((rn, an, biso))
                    blk_ref_pts.append(xyz_r)

            g_pts = np.array(blk_ref_pts, dtype=np.float64) @ Rl.T + tl
            blk_set = set(blk)
            non_adj_pts = np.array(
                [
                    xyz
                    for c2, rn2, an2, xyz in present_crystal_pts
                    if not (
                        c2 == ch_l
                        and (
                            (rn2 == blk[0] - 1 and an2 == "C")
                            or (rn2 == blk[-1] + 1 and an2 == "N")
                        )
                    )
                    and not (c2 == ch_l and rn2 in blk_set)
                ],
                dtype=np.float64,
            )

            best_pts = g_pts
            best_clr = float(
                np.min(np.linalg.norm(g_pts[:, None, :] - non_adj_pts[None, :, :], axis=2))
            )
            idx_map = {(rn, an): k for k, (rn, an, _) in enumerate(blk_atom_keys)}
            # For internal missing loops (both flanks present, e.g. 9QSP B:30-31), rigidly
            # translate the block to close both junction peptide bonds C(L)-N(blk[0]) and
            # C(blk[-1])-N(R) to ideal 1.33 A while keeping every internal bond 100% rigid.
            if left_cands and right_cands:
                t_left = get_atom_map(umap[max(left_cands) - offset], R, t)
                t_right = get_atom_map(umap[min(right_cands) - offset], R, t)
                if (
                    "C" in t_left
                    and "N" in t_right
                    and (blk[0], "N") in idx_map
                    and (blk[-1], "C") in idx_map
                ):
                    c_left = t_left["C"][0]
                    n_right = t_right["N"][0]
                    n_first = best_pts[idx_map[(blk[0], "N")]]
                    c_last = best_pts[idx_map[(blk[-1], "C")]]
                    shift = np.zeros(3, dtype=np.float64)
                    for _ in range(250):
                        v1 = (n_first + shift) - c_left
                        d1 = float(np.linalg.norm(v1))
                        v2 = (c_last + shift) - n_right
                        d2 = float(np.linalg.norm(v2))
                        grad = 2.0 * (d1 - 1.33) * (v1 / max(d1, 1e-9)) + 2.0 * (d2 - 1.33) * (
                            v2 / max(d2, 1e-9)
                        )
                        shift -= 0.1 * grad
                    best_pts = best_pts + shift[None, :]
            # If local terminal anchor collides < 2.0 A, spin the entire rigid terminal block
            # around exact peptide-preserving axes (C-term: N->CA of blk[0]; N-term: CA->C of
            # blk[-1] and N->CA of right_anchor) so C(i)-N(i+1) stays exactly ~1.33 A!
            if best_clr < 2.0 and not (left_cands and right_cands):
                spin_axes: list[tuple[np.ndarray, np.ndarray]] = []
                if left_cands and (blk[0], "N") in idx_map and (blk[0], "CA") in idx_map:
                    spin_axes.append(
                        (g_pts[idx_map[(blk[0], "N")]], g_pts[idx_map[(blk[0], "CA")]])
                    )
                elif right_cands:
                    if (blk[-1], "CA") in idx_map and (blk[-1], "C") in idx_map:
                        spin_axes.append(
                            (g_pts[idx_map[(blk[-1], "CA")]], g_pts[idx_map[(blk[-1], "C")]])
                        )
                    anchor_rn = min(right_cands)
                    t_adj = get_atom_map(umap[anchor_rn - offset], R, t)
                    if "N" in t_adj and "CA" in t_adj:
                        spin_axes.append((t_adj["N"][0], t_adj["CA"][0]))
                for ax0, ax1 in spin_axes:
                    for deg in range(10, 360, 10):
                        sp = rotate_about_axis(g_pts, ax0, ax1, math.radians(deg))
                        s_clr = float(
                            np.min(np.linalg.norm(sp[:, None, :] - non_adj_pts[None, :, :], axis=2))
                        )
                        if s_clr > best_clr:
                            best_clr = s_clr
                            best_pts = sp

            for k_i, (rn, an, biso) in enumerate(blk_atom_keys):
                missing_block_coords.setdefault((ch_l, rn), {})[an] = (best_pts[k_i], biso)

    grafted_atoms: list[str] = []
    grafted_atom_set: set[tuple[str, int, str]] = set()
    grafted_whole_res: set[tuple[str, int]] = set(missing_block_coords.keys())
    mutated_reverted: list[dict[str, Any]] = []
    coords_flat: list[np.ndarray] = []

    for ch_l, seq_range, umap, ref_map, offset in [
        ("A", list(range(50, 89)), unit["mA"], ref_A_map, 50),
        ("B", list(range(16, 172)), unit["mB"], ref_B_map, 16),
    ]:
        out_ch = gemmi.Chain(ch_l)

        for rnum in seq_range:
            idx = rnum - offset
            ref_r = ref_map[rnum]
            ref_am = get_atom_map(ref_r)
            ref_ordered = select_best_altloc_atoms(ref_r, heavy_only=True)

            new_res = gemmi.Residue()
            new_res.name = ref_r.name
            new_res.seqid = gemmi.SeqId(rnum, " ")
            new_res.entity_type = gemmi.EntityType.Polymer

            if idx in umap:
                src_r = umap[idx]
                src_am = get_atom_map(src_r, R, t)
                same_aa = src_r.name == ref_r.name
                if same_aa:
                    keep_names = set(src_am.keys()) & set(ref_am.keys())
                else:
                    # Revert non-WT point mutation to WT cZiPro sidechain from 7H2O
                    bb_atoms = {"N", "CA", "C", "O", "CB"}
                    keep_names = set(src_am.keys()) & bb_atoms & set(ref_am.keys())
                    mutated_reverted.append(
                        {
                            "pdb_id": pdb_id,
                            "chain": ch_l,
                            "resseq": rnum,
                            "crystal_resname": src_r.name,
                            "wt_resname": ref_r.name,
                        }
                    )

                missing = [a.name.strip() for a in ref_ordered if a.name.strip() not in keep_names]
                Rl, tl = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
                if missing:
                    anchors = ["N", "CA", "C", "CB"] if "CB" in keep_names else ["N", "CA", "C"]
                    p_ref = [ref_am[n][0] for n in anchors if n in ref_am and n in src_am]
                    p_tgt = [src_am[n][0] for n in anchors if n in ref_am and n in src_am]
                    Rl, tl = local_kabsch(p_ref, p_tgt)

                    # Guard against partial-sidechain rotamer mismatch (both steric clash < 1.8 A
                    # AND stretched/compressed intra-residue covalent bonds > 0.15 A from ideal,
                    # e.g. 7ZLC/7O2M/7ZLD/7ZMI/7ZNO partial Lysines): drop distal kept atoms and
                    # graft the full sidechain beyond CB consistently from 7H2O in (N, CA, C, CB).
                    bb_cb = {"N", "CA", "C", "O", "CB"}
                    distal_kept = [n for n in keep_names if n not in bb_cb]
                    if distal_kept:
                        missing_set = set(missing)
                        proposed_pos = {
                            an: (src_am[an][0] if an in keep_names else ref_am[an][0] @ Rl.T + tl)
                            for an in ref_am
                        }
                        min_gk = min(
                            float(np.linalg.norm(proposed_pos[ga] - proposed_pos[ka]))
                            for ga in missing
                            for ka in distal_kept
                        )
                        res_bonds = _BACKBONE_BONDS + _SIDECHAIN_BONDS.get(ref_r.name, ())
                        bond_bad = any(
                            (a1 in missing_set or a2 in missing_set)
                            and a1 in proposed_pos
                            and a2 in proposed_pos
                            and abs(
                                float(np.linalg.norm(proposed_pos[a1] - proposed_pos[a2])) - ideal
                            )
                            > 0.15
                            for a1, a2, ideal in res_bonds
                        )
                        if min_gk < 1.8 or bond_bad:
                            keep_names = keep_names & bb_cb
                            anchors = (
                                ["N", "CA", "C", "CB"] if "CB" in keep_names else ["N", "CA", "C"]
                            )
                            p_ref = [ref_am[n][0] for n in anchors if n in ref_am and n in src_am]
                            p_tgt = [src_am[n][0] for n in anchors if n in ref_am and n in src_am]
                            Rl, tl = local_kabsch(p_ref, p_tgt)

                # Compute final residue atom coordinates, spinning chi1 (CA->CB) rigidly if a
                # grafted distal sidechain collides < 2.0 A with another crystal residue.
                res_xyz: dict[str, tuple[np.ndarray, float]] = {}
                for ra in ref_ordered:
                    an = ra.name.strip()
                    if an in keep_names:
                        xyz, _, biso = src_am[an]
                    else:
                        xyz_r, _, biso = ref_am[an]
                        xyz = xyz_r @ Rl.T + tl
                    res_xyz[an] = (xyz, biso)

                bb_cb_set = {"N", "CA", "C", "O", "CB"}
                grafted_distal = [
                    ra.name.strip()
                    for ra in ref_ordered
                    if ra.name.strip() not in keep_names and ra.name.strip() not in bb_cb_set
                ]
                if (
                    grafted_distal
                    and (keep_names <= bb_cb_set)
                    and "CA" in res_xyz
                    and "CB" in res_xyz
                ):
                    other_res_pts = np.array(
                        [
                            xyz
                            for c2, rn2, _, xyz in present_crystal_pts
                            if not (c2 == ch_l and rn2 == rnum)
                        ],
                        dtype=np.float64,
                    )
                    gd_arr = np.array([res_xyz[an][0] for an in grafted_distal], dtype=np.float64)
                    cur_clr = float(
                        np.min(
                            np.linalg.norm(gd_arr[:, None, :] - other_res_pts[None, :, :], axis=2)
                        )
                    )
                    if cur_clr < 2.0:
                        ca_p = res_xyz["CA"][0]
                        cb_p = res_xyz["CB"][0]
                        best_arr = gd_arr
                        best_clr = cur_clr
                        for deg in range(10, 360, 10):
                            rot_arr = rotate_about_axis(gd_arr, ca_p, cb_p, math.radians(deg))
                            clr = float(
                                np.min(
                                    np.linalg.norm(
                                        rot_arr[:, None, :] - other_res_pts[None, :, :], axis=2
                                    )
                                )
                            )
                            if clr > best_clr:
                                best_clr = clr
                                best_arr = rot_arr
                        for k_i, an in enumerate(grafted_distal):
                            res_xyz[an] = (best_arr[k_i], res_xyz[an][1])

                for ra in ref_ordered:
                    an = ra.name.strip()
                    xyz, biso = res_xyz[an]
                    na = gemmi.Atom()
                    na.name = an
                    na.element = ra.element
                    na.occ = 1.0
                    na.altloc = "\x00"
                    if an not in keep_names:
                        grafted_atoms.append(f"{ch_l}:{ref_r.name}{rnum}.{an}")
                        grafted_atom_set.add((ch_l, rnum, an))
                    na.b_iso = biso
                    na.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                    new_res.add_atom(na)
                    coords_flat.append(xyz)
            else:
                blk_map = missing_block_coords[(ch_l, rnum)]
                for ra in ref_ordered:
                    an = ra.name.strip()
                    xyz, biso = blk_map[an]
                    na = gemmi.Atom()
                    na.name = an
                    na.element = ra.element
                    na.occ = 1.0
                    na.altloc = "\x00"
                    na.b_iso = biso
                    na.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                    new_res.add_atom(na)
                    coords_flat.append(xyz)
                    grafted_atoms.append(f"{ch_l}:{ref_r.name}{rnum}.{an}")
                    grafted_atom_set.add((ch_l, rnum, an))

            out_ch.add_residue(new_res)
        out_model.add_chain(out_ch)

    out_st.add_model(out_model)
    out_st.add_entity_types()

    # Keep clean PDB records only (ATOM, TER, END; zero REMARK/CRYST1/HEADER leaks)
    raw_lines = out_st.make_pdb_string().splitlines()
    clean_lines = [ln for ln in raw_lines if ln.startswith(("ATOM  ", "TER", "END"))]
    ter_count = sum(1 for ln in clean_lines if ln.startswith("TER"))
    remark_count = sum(1 for ln in clean_lines if ln.startswith(("REMARK", "HEADER", "TITLE")))
    assert ter_count == 2, f"{pdb_id}: expected 2 TER records, got {ter_count}"
    assert remark_count == 0, f"{pdb_id}: unexpected REMARK/HEADER records"
    out_path.write_text("\n".join(clean_lines) + "\n")

    # Re-read from disk to verify exact counts on serialized %.3f coordinates
    chk = gemmi.read_structure(str(out_path))
    n_res_a = len(chk[0]["A"])
    n_res_b = len(chk[0]["B"])
    n_h = sum(1 for ch in chk[0] for r in ch for a in r if a.is_hydrogen())
    disk_pts = np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for ch in chk[0] for r in ch for a in r],
        dtype=np.float64,
    )
    assert n_res_a == 39 and n_res_b == 156 and (n_res_a + n_res_b) == 195
    assert len(disk_pts) == 1476, f"{pdb_id}: expected 1476 heavy atoms, got {len(disk_pts)}"
    assert n_h == 0, f"{pdb_id}: expected 0 H, got {n_h}"

    # Verify 0 internal non-bonded clashes < 1.2 A AND 0 grafted covalent-bond violations
    diff = disk_pts[:, None, :] - disk_pts[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))
    min_nonbonded = float(np.min(dmat[nonbonded_mask]))
    np.fill_diagonal(dmat, 999.0)
    min_all_pair = float(np.min(dmat))
    assert min_nonbonded >= 1.2, (
        f"{pdb_id}: internal non-bonded clash {min_nonbonded:.3f} A < 1.2 A"
    )
    grafted_bond_viols: list[str] = []
    for ch in chk[0]:
        for res in ch:
            rnum_c = int(res.seqid.num)
            bonds = _BACKBONE_BONDS + _SIDECHAIN_BONDS.get(res.name, ())
            for a1, a2, ideal in bonds:
                if (ch.name, rnum_c, a1) not in grafted_atom_set and (
                    ch.name,
                    rnum_c,
                    a2,
                ) not in grafted_atom_set:
                    continue
                if a1 in res and a2 in res:
                    d_b = float(res[a1][0].pos.dist(res[a2][0].pos))
                    if abs(d_b - ideal) > 0.15:
                        grafted_bond_viols.append(
                            f"{ch.name}:{res.name}{rnum_c}:{a1}-{a2}={d_b:.3f}A (ideal={ideal:.3f})"
                        )
    assert not grafted_bond_viols, (
        f"{pdb_id}: grafted covalent bond violations: {grafted_bond_viols}"
    )

    # Verify all grafted inter-residue peptide bonds C(i)-N(i+1) stay within 1.33 +/- 0.15 A
    peptide_bond_viols: list[str] = []
    for ch in chk[0]:
        res_list = list(ch)
        for k in range(len(res_list) - 1):
            r1, r2 = res_list[k], res_list[k + 1]
            rn1, rn2 = int(r1.seqid.num), int(r2.seqid.num)
            if (ch.name, rn1) not in grafted_whole_res and (ch.name, rn2) not in grafted_whole_res:
                continue
            if "C" in r1 and "N" in r2:
                d_cn = float(r1["C"][0].pos.dist(r2["N"][0].pos))
                if abs(d_cn - 1.33) > 0.15:
                    peptide_bond_viols.append(f"{ch.name}:{rn1}.C-{rn2}.N={d_cn:.4f}A")
    assert not peptide_bond_viols, (
        f"{pdb_id}: grafted peptide bond violations: {peptide_bond_viols}"
    )

    info = {
        "pdb_id": pdb_id,
        "n_residues_chain_A": n_res_a,
        "n_residues_chain_B": n_res_b,
        "n_residues": n_res_a + n_res_b,
        "n_heavy_atoms": len(disk_pts),
        "n_hydrogens": n_h,
        "n_ter_records": ter_count,
        "n_grafted_atoms": len(grafted_atoms),
        "grafted_atoms": grafted_atoms,
        "n_mutated_reverted_residues": len(mutated_reverted),
        "mutated_reverted": mutated_reverted,
        "min_internal_dist_a": round(min_nonbonded, 4),
        "min_all_pair_dist_a": round(min_all_pair, 4),
        "pdb_path": str(out_path.relative_to(ROOT)),
        "sha256": sha256_file(out_path),
    }
    return disk_pts, info


def classify_quadrant(
    tyr161_oh_shift_a: float,
    asp129_chi1_deg: float,
) -> tuple[str, str, str]:
    """Classify (Tyr161_state, Asp129_rotamer, 4-quadrant label).

    Tyr161 shows a clean bimodal gap in OH displacement from 7H2O (0.947 A -> 1.297 A):
      - compact:  OH_shift < 1.0 A (7H2O, 29HN, 7H1T, 7H26, 7ZLC)
      - expanded: OH_shift >= 1.0 A (7IA8, 7I9N, 7I9O)
    Asp129 follows Dunbrack chi1 bins:
      - t:  |chi1| >= 120 deg
      - g-: -120 < chi1 < 0 deg
      - g+: 0 <= chi1 < 120 deg (single crystal 7I9Z at +36.19 deg; grouped into compact_g-
            non-trans quadrant while retaining asp129_rotamer='g+')
    """
    y_state = "expanded" if tyr161_oh_shift_a >= 1.0 else "compact"
    if abs(asp129_chi1_deg) >= 120.0:
        d_rot = "t"
        d_quad = "t"
    elif asp129_chi1_deg < 0.0:
        d_rot = "g-"
        d_quad = "g-"
    else:
        d_rot = "g+"
        d_quad = "g-"
    return y_state, d_rot, f"{y_state}_{d_quad}"


def measure_pocket_geometry(
    pts: np.ndarray,
    idx_by_key: dict[tuple[str, int, str], int],
    ref_y161_oh: np.ndarray,
) -> dict[str, Any]:
    y_n = pts[idx_by_key[("B", 161, "N")]]
    y_ca = pts[idx_by_key[("B", 161, "CA")]]
    y_cb = pts[idx_by_key[("B", 161, "CB")]]
    y_cg = pts[idx_by_key[("B", 161, "CG")]]
    y_oh = pts[idx_by_key[("B", 161, "OH")]]
    yc = dihedral_deg(y_n, y_ca, y_cb, y_cg)
    yc_w = yc - 360.0 if yc > 0.0 else yc
    y_oh_shift = float(np.linalg.norm(y_oh - ref_y161_oh))

    d_n = pts[idx_by_key[("B", 129, "N")]]
    d_ca = pts[idx_by_key[("B", 129, "CA")]]
    d_cb = pts[idx_by_key[("B", 129, "CB")]]
    d_cg = pts[idx_by_key[("B", 129, "CG")]]
    dc = dihedral_deg(d_n, d_ca, d_cb, d_cg)

    y_state, d_rot, quad = classify_quadrant(y_oh_shift, dc)
    return {
        "tyr161_chi1_deg": round(yc, 2),
        "tyr161_chi1_wrapped_deg": round(yc_w, 2),
        "tyr161_oh_shift_a": round(y_oh_shift, 4),
        "tyr161_state": y_state,
        "asp129_chi1_deg": round(dc, 2),
        "asp129_rotamer": d_rot,
        "quadrant": quad,
    }


def build_trimmed_wall_80(
    p4322_entries: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Strip the 4 flexible D:GLU66 sidechain atoms (CG, CD, OE1, OE2) and audit 154 crystals."""
    wall_st = gemmi.read_structure(str(WALL84_PDB))
    wall84_meta = json.loads(WALL84_JSON.read_text())

    wall84_atoms: list[tuple[str, np.ndarray]] = []
    wall80_atoms: list[tuple[str, np.ndarray]] = []

    out_st = gemmi.Structure()
    out_st.name = "7H2O_P4322_SYMWALL_TRIMMED80"
    out_model = gemmi.Model("1")
    stripped_records: list[dict[str, Any]] = []

    for ch in wall_st[0]:
        new_ch = gemmi.Chain(ch.name)
        for res in ch:
            new_res = gemmi.Residue()
            new_res.name = res.name
            new_res.seqid = res.seqid
            new_res.entity_type = res.entity_type
            for a in res:
                label = f"{ch.name}:{res.name}{res.seqid.num}.{a.name.strip()}"
                xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                wall84_atoms.append((label, xyz))
                if (ch.name, int(res.seqid.num), a.name.strip()) in STRIP_WALL_ATOMS:
                    stripped_records.append(
                        {
                            "wall_chain_id": ch.name,
                            "res_name": res.name,
                            "res_seq": int(res.seqid.num),
                            "atom_name": a.name.strip(),
                            "b_iso": round(float(a.b_iso), 2),
                        }
                    )
                    continue
                new_res.add_atom(a.clone())
                wall80_atoms.append((label, xyz))
            if len(new_res) > 0:
                new_ch.add_residue(new_res)
        if len(new_ch) > 0:
            out_model.add_chain(new_ch)

    out_st.add_model(out_model)
    out_st.add_entity_types()
    clean_lines = [
        ln
        for ln in out_st.make_pdb_string().splitlines()
        if ln.startswith(("ATOM  ", "TER", "END"))
    ]
    WALL80_PDB.write_text("\n".join(clean_lines) + "\n")

    # Verify exact 80 atoms on disk
    chk_w = gemmi.read_structure(str(WALL80_PDB))
    n_atoms_disk = sum(1 for ch in chk_w[0] for r in ch for a in r)
    assert len(wall84_atoms) == 84, f"Expected 84 untrimmed wall atoms, got {len(wall84_atoms)}"
    assert len(stripped_records) == 4, f"Expected 4 stripped atoms, got {len(stripped_records)}"
    assert n_atoms_disk == 80, f"Expected 80 trimmed wall atoms on disk, got {n_atoms_disk}"

    w84_xyz = np.array([x[1] for x in wall84_atoms], dtype=np.float64)
    w80_xyz = np.array([x[1] for x in wall80_atoms], dtype=np.float64)

    per_crystal_wall: list[dict[str, Any]] = []
    clashes_84: list[dict[str, Any]] = []
    clashes_80: list[dict[str, Any]] = []

    for e in p4322_entries:
        mol = Chem.SDMolSupplier(str(ROOT / e["sdf_path"]), removeHs=True)[0]
        conf = mol.GetConformer()
        lpts = np.array(
            [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(mol.GetNumAtoms())
            ],
            dtype=np.float64,
        )
        d84 = np.linalg.norm(lpts[:, None, :] - w84_xyz[None, :, :], axis=2)
        min_d84 = float(np.min(d84))
        idx_w84 = int(np.argmin(np.min(d84, axis=0)))
        d80 = np.linalg.norm(lpts[:, None, :] - w80_xyz[None, :, :], axis=2)
        min_d80 = float(np.min(d80))
        idx_w80 = int(np.argmin(np.min(d80, axis=0)))

        rec = {
            "entry_id": e["entry_id"],
            "pdb_id": e["pdb_id"],
            "comp_id": e["comp_id"],
            "min_dist_wall84_a": round(min_d84, 4),
            "nearest_atom_wall84": wall84_atoms[idx_w84][0],
            "min_dist_wall80_a": round(min_d80, 4),
            "nearest_atom_wall80": wall80_atoms[idx_w80][0],
        }
        per_crystal_wall.append(rec)
        if min_d84 < 2.2:
            clashes_84.append(rec)
        if min_d80 < 2.2:
            clashes_80.append(rec)

    assert len(clashes_80) == 0, f"Expected 0 clashes < 2.2 A on 80-atom wall, got {clashes_80}"

    min_row_80 = min(per_crystal_wall, key=lambda r: r["min_dist_wall80_a"])
    min_row_84 = min(per_crystal_wall, key=lambda r: r["min_dist_wall84_a"])

    # Update residue & mate counts in wall80 json
    mates_out = []
    for m in wall84_meta["symmetry_mates"]:
        m2 = dict(m)
        if m2["wall_chain_id"] == "D":
            m2["n_atoms"] = int(m2["n_atoms"]) - 4
        mates_out.append(m2)
    residues_out = []
    for r in wall84_meta["residues"]:
        r2 = dict(r)
        if r2["wall_chain_id"] == "D" and int(r2["res_seq"]) == 66:
            r2["n_atoms_within_cutoff"] = int(r2["n_atoms_within_cutoff"]) - 4
            r2["stripped_flexible_atoms"] = ["CG", "CD", "OE1", "OE2"]
        residues_out.append(r2)

    wall80_json_payload = {
        "reference_pdb": wall84_meta["reference_pdb"],
        "space_group": wall84_meta["space_group"],
        "unit_cell": wall84_meta["unit_cell"],
        "cutoff_angstrom": wall84_meta["cutoff_angstrom"],
        "source_untrimmed_wall_pdb": str(WALL84_PDB.relative_to(ROOT)),
        "source_untrimmed_wall_sha256": sha256_file(WALL84_PDB),
        "stripped_atoms": stripped_records,
        "n_symmetry_mates": len(mates_out),
        "n_residues": len(residues_out),
        "n_heavy_atoms": n_atoms_disk,
        "pdb_path": str(WALL80_PDB.relative_to(ROOT)),
        "pdb_sha256": sha256_file(WALL80_PDB),
        "p4322_154_clash_audit": {
            "clash_cutoff_angstrom": 2.2,
            "n_p4322_crystals_tested": len(per_crystal_wall),
            "untrimmed84_n_clashes_lt_2p2": len(clashes_84),
            "untrimmed84_clashes": clashes_84,
            "untrimmed84_global_min_dist_a": min_row_84["min_dist_wall84_a"],
            "trimmed80_n_clashes_lt_2p2": len(clashes_80),
            "trimmed80_global_min_dist_a": min_row_80["min_dist_wall80_a"],
            "trimmed80_global_min_entry": min_row_80["entry_id"],
            "trimmed80_global_min_atom": min_row_80["nearest_atom_wall80"],
            "trimmed80_n_contacts_lt_4p0": sum(
                1 for r in per_crystal_wall if r["min_dist_wall80_a"] < 4.0
            ),
        },
        "symmetry_mates": mates_out,
        "residues": residues_out,
    }
    WALL80_JSON.write_text(json.dumps(wall80_json_payload, indent=2) + "\n")
    return wall80_json_payload, per_crystal_wall


def verify_scoring_sync_on_bench142() -> dict[str, Any]:
    """Verify synced src/scienting/openbind1/scoring.py on all 142 ZIKV-Bench-142 natives."""
    df = pd.read_csv(BENCH_TARGETS_CSV)
    n_pass = 0
    max_rmsd = 0.0
    min_pli = 1.0
    min_lp = 1.0
    failures: list[str] = []

    for r in df.itertuples():
        st = gemmi.read_structure(str(ROOT / r.native_complex_pdb))
        mol = Chem.SDMolSupplier(str(ROOT / r.native_ligand_sdf), removeHs=True)[0]
        rmsd, pli = compute_bisy_rmsd_and_lddt_pli(st, mol, st, mol, bs_radius=4.0)
        lp = compute_lddt_lp(st, st, ref_mol=mol, bs_radius=4.0)
        max_rmsd = max(max_rmsd, float(rmsd))
        min_pli = min(min_pli, float(pli))
        min_lp = min(min_lp, float(lp))
        if rmsd == 0.0 and pli == 1.0 and lp == 1.0:
            n_pass += 1
        else:
            failures.append(f"{r.target_id}: rmsd={rmsd}, pli={pli}, lp={lp}")

    assert n_pass == len(df), f"scoring.py native self-consistency failed: {failures[:5]}"
    return {
        "n_bench_targets": len(df),
        "n_exact_pass": n_pass,
        "max_bisy_rmsd": round(max_rmsd, 6),
        "min_lddt_pli": round(min_pli, 6),
        "min_lddt_lp": round(min_lp, 6),
        "tautomer_check_7h2h_passed": "7H2H_A1AJ4" in set(df["target_id"]),
    }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        description=(
            "Standardize all 154 P4322 WT receptors, compute LOO LDDT-LP rankings, "
            "and build the trimmed 80-atom P4322 symmetry wall."
        )
    ).parse_args(argv)
    REC154_DIR.mkdir(parents=True, exist_ok=True)
    for old_pdb in REC154_DIR.glob("*.pdb"):
        old_pdb.unlink()

    # 1. Load canonical 7H2O reference
    ref_st = gemmi.read_structure(str(RAW_OPENBIND_DIR / "pdb_00007h2o.cif.gz"))
    ref_A_res = [r for r in ref_st[0]["A"] if r.entity_type == gemmi.EntityType.Polymer]
    ref_B_res = [r for r in ref_st[0]["B"] if r.entity_type == gemmi.EntityType.Polymer]
    assert len(ref_A_res) == 39 and ref_A_res[0].seqid.num == 50 and ref_A_res[-1].seqid.num == 88
    assert len(ref_B_res) == 156 and ref_B_res[0].seqid.num == 16 and ref_B_res[-1].seqid.num == 171

    seq_A = gemmi.one_letter_code([r.name for r in ref_A_res])
    seq_B = gemmi.one_letter_code([r.name for r in ref_B_res])
    ref_A_ca = {
        i: np.array([p.x, p.y, p.z], dtype=np.float64)
        for i, r in enumerate(ref_A_res)
        if (p := get_ca_pos(r)) is not None
    }
    ref_B_ca = {
        i: np.array([p.x, p.y, p.z], dtype=np.float64)
        for i, r in enumerate(ref_B_res)
        if (p := get_ca_pos(r)) is not None
    }
    ref_A_map = {r.seqid.num: r for r in ref_A_res}
    ref_B_map = {r.seqid.num: r for r in ref_B_res}

    atoms_meta: list[tuple[str, int, str, str]] = []
    for ch_l, rlist in [("A", ref_A_res), ("B", ref_B_res)]:
        for r in rlist:
            for a in select_best_altloc_atoms(r, heavy_only=True):
                atoms_meta.append((ch_l, int(r.seqid.num), r.name, a.name.strip()))
    assert len(atoms_meta) == 1476
    idx_by_key = {(c, rn, an): i for i, (c, rn, _, an) in enumerate(atoms_meta)}
    res_ids = np.array([f"{c}:{rn}" for c, rn, _, _ in atoms_meta])
    _, res_idx = np.unique(res_ids, return_inverse=True)
    nonbonded_mask = build_nonbonded_mask(atoms_meta)

    # 2. Load 154 clean P4322 S1 holo entries and LDQ metadata (resolution & RSCC)
    cat = json.loads(CATALOG_JSON.read_text())
    p4322_entries = sorted(
        [e for e in cat["entries"] if e["space_group"] == "P 43 2 2"],
        key=lambda e: e["pdb_id"],
    )
    assert len(p4322_entries) == 154
    p4322_pdbs = [e["pdb_id"] for e in p4322_entries]
    assert len(set(p4322_pdbs)) == 154

    ldq = pd.read_parquet(LDQ_PARQUET)
    ldq_map: dict[tuple[str, str], tuple[float, float]] = {}
    for row in ldq.itertuples():
        key = (str(row.pdb_id).upper(), str(row.comp_id).upper())
        if key not in ldq_map and pd.notna(row.resolution_angstrom) and pd.notna(row.rscc):
            ldq_map[key] = (float(row.resolution_angstrom), float(row.rscc))

    # 3. Standardize all 154 P4322 S1 holo receptors into receptors_154/
    coords_list: list[np.ndarray] = []
    lig_pts_list: list[np.ndarray] = []
    rec_infos: list[dict[str, Any]] = []
    all_mutations_reverted: list[dict[str, Any]] = []

    for e in p4322_entries:
        pid = e["pdb_id"]
        st = gemmi.read_structure(str(RAW_OPENBIND_DIR / f"pdb_0000{pid.lower()}.cif.gz"))
        units = find_protease_units(st, seq_A, seq_B)
        closed = [u for u in units if u["d_closed"] is not None and u["d_closed"] <= 16.0]
        assert closed, f"No closed unit found for P4322 holo {pid}"
        u = closed[0]
        R, t, ca_rmsd, n_ca = compute_unit_to_7h2o_transform(u, ref_A_ca, ref_B_ca)

        disk_pts, info = standardize_receptor_154(
            pid,
            u,
            R,
            t,
            ref_A_map,
            ref_B_map,
            REC154_DIR / f"{pid}.pdb",
            nonbonded_mask,
        )
        res_a, rscc_v = ldq_map[(pid, e["comp_id"])]
        info["comp_id"] = e["comp_id"]
        info["resolution_a"] = round(res_a, 3)
        info["rscc"] = round(rscc_v, 4)
        info["superpose_ca_rmsd_a"] = round(ca_rmsd, 4)
        info["n_common_core_ca"] = int(n_ca)
        info["is_primary_5_state"] = pid in PRIMARY_5_STATE_RECEPTORS
        coords_list.append(disk_pts)
        rec_infos.append(info)
        all_mutations_reverted.extend(info["mutated_reverted"])

        mol = Chem.SDMolSupplier(str(ROOT / e["sdf_path"]), removeHs=True)[0]
        conf = mol.GetConformer()
        lig_pts_list.append(
            np.array(
                [
                    [
                        conf.GetAtomPosition(i).x,
                        conf.GetAtomPosition(i).y,
                        conf.GetAtomPosition(i).z,
                    ]
                    for i in range(mol.GetNumAtoms())
                ],
                dtype=np.float32,
            )
        )

    # 4. Measure Tyr161/Asp129 geometry & 4-quadrant annotation for all 154 receptors
    N = len(p4322_pdbs)
    i7h2o = p4322_pdbs.index("7H2O")
    coords_arr = np.stack(coords_list, axis=0).astype(np.float64)
    ref_y161_oh = coords_arr[i7h2o, idx_by_key[("B", 161, "OH")]]

    for i, info in enumerate(rec_infos):
        geom = measure_pocket_geometry(coords_arr[i], idx_by_key, ref_y161_oh)
        info.update(geom)

    # 5. Harmonize chemically equivalent symmetric sidechain atom naming to 7H2O
    #    (eliminates arbitrary CD1/CD2 or OD1/OD2 crystal naming swaps before pairwise LDDT-LP)
    coords_canon = coords_arr.astype(np.float32).copy()
    ref_pts_7h2o = coords_canon[i7h2o]
    for ch_l, rlist in [("A", ref_A_res), ("B", ref_B_res)]:
        for r in rlist:
            sw = _SYMMETRIC_SIDECHAIN_SWAPS.get(r.name)
            if not sw:
                continue
            pair_idxs = [
                (idx_by_key[(ch_l, int(r.seqid.num), a1)], idx_by_key[(ch_l, int(r.seqid.num), a2)])
                for a1, a2 in sw
            ]
            for i in range(N):
                d_orig = sum(
                    float(np.linalg.norm(coords_canon[i, k1] - ref_pts_7h2o[k1]))
                    + float(np.linalg.norm(coords_canon[i, k2] - ref_pts_7h2o[k2]))
                    for k1, k2 in pair_idxs
                )
                d_swap = sum(
                    float(np.linalg.norm(coords_canon[i, k1] - ref_pts_7h2o[k2]))
                    + float(np.linalg.norm(coords_canon[i, k2] - ref_pts_7h2o[k1]))
                    for k1, k2 in pair_idxs
                )
                if d_swap < d_orig:
                    for k1, k2 in pair_idxs:
                        tmp = coords_canon[i, k1].copy()
                        coords_canon[i, k1] = coords_canon[i, k2]
                        coords_canon[i, k2] = tmp

    # 6. Compute exact all-vs-all LOO LDDT-LP across all 154 P4322 receptors:
    #    - Primary `loo_lddt_lp`: exact OpenStructure / eval_benchmark_142.py definition
    #      (per-crystal native ligand bs_radius=4.0 A pocket residues, pocket-to-pocket R0=15 A)
    #    - Secondary `loo_lddt_lp_p2a`: scoring.py pocket-to-all-protein R0=15 A
    all_bs_res: set[int] = set()
    per_crys_bs_res: list[set[int]] = []
    for i in range(N):
        d_lig = np.min(
            np.linalg.norm(coords_canon[i][:, None, :] - lig_pts_list[i][None, :, :], axis=2),
            axis=1,
        )
        rset = set(res_idx[d_lig <= 4.0].tolist())
        per_crys_bs_res.append(rset)
        all_bs_res |= rset

    u_bs_atoms = np.where(np.isin(res_idx, sorted(all_bs_res)))[0]
    D_sub = np.empty((N, len(u_bs_atoms), 1476), dtype=np.float32)
    for i in range(N):
        diff = coords_canon[i][u_bs_atoms][:, None, :] - coords_canon[i][None, :, :]
        D_sub[i] = np.sqrt(np.sum(diff * diff, axis=2))

    diff_res_sub = res_idx[u_bs_atoms][:, None] != res_idx[None, :]
    D_p2p = D_sub[:, :, u_bs_atoms]
    diff_res_p2p = res_idx[u_bs_atoms][:, None] != res_idx[u_bs_atoms][None, :]
    triu_p2p = np.triu(diff_res_p2p, k=1)

    mat_p2p = np.zeros((N, N), dtype=np.float64)
    mat_p2a = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        in_i = np.isin(res_idx[u_bs_atoms], list(per_crys_bs_res[i]))
        m_p2p = triu_p2p & in_i[:, None] & in_i[None, :] & (D_p2p[i] <= 15.0) & (D_p2p[i] > 0.0)
        d_ref_p2p = D_p2p[i][m_p2p]
        diffs_p2p = np.abs(D_p2p[:, m_p2p] - d_ref_p2p[None, :])
        mat_p2p[i] = (
            (diffs_p2p < 0.5).mean(axis=1)
            + (diffs_p2p < 1.0).mean(axis=1)
            + (diffs_p2p < 2.0).mean(axis=1)
            + (diffs_p2p < 4.0).mean(axis=1)
        ) / 4.0

        m_p2a = diff_res_sub & in_i[:, None] & (D_sub[i] <= 15.0) & (D_sub[i] > 0.0)
        d_ref_p2a = D_sub[i][m_p2a]
        diffs_p2a = np.abs(D_sub[:, m_p2a] - d_ref_p2a[None, :])
        mat_p2a[i] = (
            (diffs_p2a < 0.5).mean(axis=1)
            + (diffs_p2a < 1.0).mean(axis=1)
            + (diffs_p2a < 2.0).mean(axis=1)
            + (diffs_p2a < 4.0).mean(axis=1)
        ) / 4.0

    loo_p2p = (mat_p2p.sum(axis=0) - np.diag(mat_p2p)) / (N - 1)
    loo_p2a = (mat_p2a.sum(axis=0) - np.diag(mat_p2a)) / (N - 1)

    for i, info in enumerate(rec_infos):
        info["loo_lddt_lp"] = round(float(loo_p2p[i]), 6)
        info["loo_lddt_lp_p2a"] = round(float(loo_p2a[i]), 6)

    # Sort descending by loo_lddt_lp (tie-break by loo_lddt_lp_p2a, then pdb_id)
    ranked_infos = sorted(
        rec_infos,
        key=lambda r: (-r["loo_lddt_lp"], -r["loo_lddt_lp_p2a"], r["pdb_id"]),
    )
    for rk, info in enumerate(ranked_infos, start=1):
        info["rank"] = rk

    assert ranked_infos[0]["pdb_id"] == "7H2O", (
        f"Expected #1 = 7H2O, got #{ranked_infos[0]['rank']} = {ranked_infos[0]['pdb_id']}"
    )

    # LOO ceilings for k=1, k=2, k=5, k=154
    def loo_ceiling(mat: np.ndarray, subset_pdbs: list[str]) -> float:
        idxs = [p4322_pdbs.index(p) for p in subset_pdbs]
        return round(
            float(np.mean([max(mat[i, j] for j in idxs if j != i) for i in range(N)])),
            6,
        )

    loo_ceilings = {
        "k1_7H2O_p2p": round(float(loo_p2p[i7h2o]), 6),
        "k2_7H2O_7IA8_p2p": loo_ceiling(mat_p2p, ["7H2O", "7IA8"]),
        "k5_ensemble_p2p": loo_ceiling(mat_p2p, PRIMARY_5_STATE_RECEPTORS),
        "k154_oracle_p2p": loo_ceiling(mat_p2p, p4322_pdbs),
        "k1_7H2O_p2a": round(float(loo_p2a[i7h2o]), 6),
        "k2_7H2O_7IA8_p2a": loo_ceiling(mat_p2a, ["7H2O", "7IA8"]),
        "k5_ensemble_p2a": loo_ceiling(mat_p2a, PRIMARY_5_STATE_RECEPTORS),
        "k154_oracle_p2a": loo_ceiling(mat_p2a, p4322_pdbs),
    }

    # Write p4322_154_lddt_lp_rank.csv
    csv_cols = [
        "rank",
        "pdb_id",
        "comp_id",
        "tyr161_chi1_deg",
        "tyr161_chi1_wrapped_deg",
        "tyr161_oh_shift_a",
        "tyr161_state",
        "asp129_chi1_deg",
        "asp129_rotamer",
        "quadrant",
        "loo_lddt_lp",
        "loo_lddt_lp_p2a",
        "resolution_a",
        "rscc",
        "n_grafted_atoms",
        "n_mutated_reverted_residues",
        "min_internal_dist_a",
        "min_all_pair_dist_a",
        "n_residues",
        "n_heavy_atoms",
        "n_hydrogens",
        "n_ter_records",
        "is_primary_5_state",
        "pdb_path",
        "sha256",
    ]
    with open(RANK_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in ranked_infos:
            w.writerow({c: r[c] for c in csv_cols})

    # 7. Verify 1-to-1 residue numbering & quadrant annotation of official closed reference 29HN
    st_29hn = gemmi.read_structure(str(RAW_OPENBIND_DIR / "pdb_000029hn.cif.gz"))
    st_7h2o_std = gemmi.read_structure(str(REC154_DIR / "7H2O.pdb"))

    map_7h2o = {
        (ch.name, int(r.seqid.num)): r.name
        for ch in st_7h2o_std[0]
        for r in ch
        if gemmi.find_tabulated_residue(r.name).is_amino_acid()
    }
    map_29hn = {
        (ch.name, int(r.seqid.num)): r.name
        for ch in st_29hn[0]
        for r in ch
        if r.entity_type == gemmi.EntityType.Polymer
        and gemmi.find_tabulated_residue(r.name).is_amino_acid()
    }
    shared_keys = sorted(set(map_7h2o) & set(map_29hn))
    seq_mismatches = [
        {"chain": c, "resseq": rn, "7H2O": map_7h2o[(c, rn)], "29HN": map_29hn[(c, rn)]}
        for c, rn in shared_keys
        if map_7h2o[(c, rn)] != map_29hn[(c, rn)]
    ]
    only_in_7h2o = [
        {"chain": c, "resseq": rn, "resname": map_7h2o[(c, rn)]}
        for c, rn in sorted(set(map_7h2o) - set(map_29hn))
    ]
    only_in_29hn = [
        {"chain": c, "resseq": rn, "resname": map_29hn[(c, rn)]}
        for c, rn in sorted(set(map_29hn) - set(map_7h2o))
    ]
    aligned_pairs_29hn = _align_residue_pairs(st_29hn, st_7h2o_std)
    n_exact_num_aligned = sum(
        1 for rr, pr in aligned_pairs_29hn if rr.seqid.num == pr.seqid.num and rr.name == pr.name
    )
    assert len(shared_keys) == 193 and len(seq_mismatches) == 0
    assert len(aligned_pairs_29hn) == 193 and n_exact_num_aligned == 193

    # Align 29HN to 7H2O and annotate 29HN quadrant + LDDT-LP against the 154 P4322 holos
    units_29hn = find_protease_units(st_29hn, seq_A, seq_B)
    u29 = next(u for u in units_29hn if u["d_closed"] is not None and u["d_closed"] <= 16.0)
    R29, t29, ca_rmsd_29, n_ca_29 = compute_unit_to_7h2o_transform(u29, ref_A_ca, ref_B_ca)
    # Build 29HN coordinate array in 7H2O atom order and track exact atoms present in 29HN
    # (excludes A:GLU88 & B:GLY16, which are absent in 29HN, from LDDT-LP P2A evaluation!)
    pts_29_list = []
    present_29_mask_list = []
    for _ch_l, seq_range, umap, ref_map, offset in [
        ("A", list(range(50, 89)), u29["mA"], ref_A_map, 50),
        ("B", list(range(16, 172)), u29["mB"], ref_B_map, 16),
    ]:
        for rnum in seq_range:
            idx = rnum - offset
            ref_r = ref_map[rnum]
            ref_am = get_atom_map(ref_r)
            if idx in umap:
                src_am = get_atom_map(umap[idx], R29, t29)
                for ra in select_best_altloc_atoms(ref_r, heavy_only=True):
                    an = ra.name.strip()
                    if an in src_am:
                        pts_29_list.append(src_am[an][0])
                        present_29_mask_list.append(True)
                    else:
                        pts_29_list.append(ref_am[an][0])
                        present_29_mask_list.append(False)
            else:
                for ra in select_best_altloc_atoms(ref_r, heavy_only=True):
                    pts_29_list.append(ref_am[ra.name.strip()][0])
                    present_29_mask_list.append(False)
    pts_29 = np.array(pts_29_list, dtype=np.float64)
    present_29_mask = np.array(present_29_mask_list, dtype=bool)
    present_29_bs = present_29_mask[u_bs_atoms]
    geom_29hn = measure_pocket_geometry(pts_29, idx_by_key, ref_y161_oh)
    # Harmonize 29HN symmetric sidechain names & compute LDDT-LP vs all 154 P4322 holos
    pts_29_canon = pts_29.astype(np.float32).copy()
    for ch_l, rlist in [("A", ref_A_res), ("B", ref_B_res)]:
        for r in rlist:
            sw = _SYMMETRIC_SIDECHAIN_SWAPS.get(r.name)
            if not sw:
                continue
            pair_idxs = [
                (idx_by_key[(ch_l, int(r.seqid.num), a1)], idx_by_key[(ch_l, int(r.seqid.num), a2)])
                for a1, a2 in sw
            ]
            d_o = sum(
                float(np.linalg.norm(pts_29_canon[k1] - ref_pts_7h2o[k1]))
                + float(np.linalg.norm(pts_29_canon[k2] - ref_pts_7h2o[k2]))
                for k1, k2 in pair_idxs
            )
            d_s = sum(
                float(np.linalg.norm(pts_29_canon[k1] - ref_pts_7h2o[k2]))
                + float(np.linalg.norm(pts_29_canon[k2] - ref_pts_7h2o[k1]))
                for k1, k2 in pair_idxs
            )
            if d_s < d_o:
                for k1, k2 in pair_idxs:
                    tmp = pts_29_canon[k1].copy()
                    pts_29_canon[k1] = pts_29_canon[k2]
                    pts_29_canon[k2] = tmp
    d29_sub = np.sqrt(
        np.sum(
            (pts_29_canon[u_bs_atoms][:, None, :] - pts_29_canon[None, :, :]) ** 2,
            axis=2,
        )
    )
    d29_p2p = d29_sub[:, u_bs_atoms]
    scores_29_p2p = []
    scores_29_p2a = []
    for i in range(N):
        in_i = np.isin(res_idx[u_bs_atoms], list(per_crys_bs_res[i]))
        m1 = (
            triu_p2p
            & in_i[:, None]
            & in_i[None, :]
            & present_29_bs[:, None]
            & present_29_bs[None, :]
            & (D_p2p[i] <= 15.0)
            & (D_p2p[i] > 0.0)
        )
        df1 = np.abs(d29_p2p[m1] - D_p2p[i][m1])
        scores_29_p2p.append(
            float((df1 < 0.5).mean() + (df1 < 1.0).mean() + (df1 < 2.0).mean() + (df1 < 4.0).mean())
            / 4.0
        )
        m2 = (
            diff_res_sub
            & in_i[:, None]
            & present_29_bs[:, None]
            & present_29_mask[None, :]
            & (D_sub[i] <= 15.0)
            & (D_sub[i] > 0.0)
        )
        df2 = np.abs(d29_sub[m2] - D_sub[i][m2])
        scores_29_p2a.append(
            float((df2 < 0.5).mean() + (df2 < 1.0).mean() + (df2 < 2.0).mean() + (df2 < 4.0).mean())
            / 4.0
        )

    ref_29hn_audit = {
        "pdb_id": "29HN",
        "role": "official_closed_cZiPro_apo_reference",
        "n_modeled_residues_29hn": len(map_29hn),
        "n_modeled_residues_chain_A_29hn": sum(1 for c, _ in map_29hn if c == "A"),
        "n_modeled_residues_chain_B_29hn": sum(1 for c, _ in map_29hn if c == "B"),
        "n_standardized_residues_7h2o_pool": len(map_7h2o),
        "n_shared_exact_chain_resseq_resname": len(shared_keys),
        "n_sequence_mismatches_on_shared": len(seq_mismatches),
        "only_in_7h2o_154_pool": only_in_7h2o,
        "only_in_29hn": only_in_29hn,
        "semiglobal_align_matched_pairs": len(aligned_pairs_29hn),
        "semiglobal_align_exact_1to1_numbering": n_exact_num_aligned,
        "superpose_to_7h2o_ca_rmsd_a": round(ca_rmsd_29, 4),
        "superpose_to_7h2o_n_ca": int(n_ca_29),
        "mean_lddt_lp_vs_154_p2p": round(float(np.mean(scores_29_p2p)), 6),
        "mean_lddt_lp_vs_154_p2a": round(float(np.mean(scores_29_p2a)), 6),
        **geom_29hn,
    }

    # 8. Build trimmed 80-atom P4322 symmetry wall and audit all 154 P4322 crystal ligands
    wall80_json, per_crystal_wall = build_trimmed_wall_80(p4322_entries)

    # 9. Verify synced scoring.py on all 142 ZIKV-Bench-142 natives
    scoring_sync_audit = verify_scoring_sync_on_bench142()

    # 10. Save full compact M3 telemetry JSON
    quad_counts = dict(Counter(r["quadrant"] for r in ranked_infos))
    rot_counts = dict(Counter(r["asp129_rotamer"] for r in ranked_infos))
    y_counts = dict(Counter(r["tyr161_state"] for r in ranked_infos))
    key_ranks = {
        r["pdb_id"]: {
            "rank": r["rank"],
            "loo_lddt_lp": r["loo_lddt_lp"],
            "loo_lddt_lp_p2a": r["loo_lddt_lp_p2a"],
            "quadrant": r["quadrant"],
            "tyr161_chi1_deg": r["tyr161_chi1_deg"],
            "tyr161_oh_shift_a": r["tyr161_oh_shift_a"],
            "asp129_chi1_deg": r["asp129_chi1_deg"],
            "asp129_rotamer": r["asp129_rotamer"],
            "n_grafted_atoms": r["n_grafted_atoms"],
            "min_internal_dist_a": r["min_internal_dist_a"],
        }
        for r in ranked_infos
        if r["pdb_id"] in {"7H2O", "7IA8", "7ZLC", "7H26", "7I9O", "7I9N", "7H1T", "7I9Z"}
    }

    telemetry = {
        "experiment": "M3_standardize_154_and_wall",
        "receptors_154_summary": {
            "n_receptors": N,
            "all_exact_195_res": all(r["n_residues"] == 195 for r in ranked_infos),
            "all_exact_1476_heavy_atoms": all(r["n_heavy_atoms"] == 1476 for r in ranked_infos),
            "all_zero_hydrogens": all(r["n_hydrogens"] == 0 for r in ranked_infos),
            "all_exact_2_ter_records": all(r["n_ter_records"] == 2 for r in ranked_infos),
            "n_internal_clashes_lt_1p2": sum(
                1 for r in ranked_infos if r["min_internal_dist_a"] < 1.2
            ),
            "global_min_internal_nonbonded_dist_a": round(
                min(r["min_internal_dist_a"] for r in ranked_infos), 4
            ),
            "n_receptors_with_grafted_atoms": sum(
                1 for r in ranked_infos if r["n_grafted_atoms"] > 0
            ),
            "total_grafted_atoms_across_154": sum(r["n_grafted_atoms"] for r in ranked_infos),
            "n_mutated_residues_reverted_to_wt": len(all_mutations_reverted),
            "mutated_residues_reverted": all_mutations_reverted,
            "top1_medoid": ranked_infos[0]["pdb_id"],
            "top5_medoids": [
                {"rank": r["rank"], "pdb_id": r["pdb_id"], "loo_lddt_lp": r["loo_lddt_lp"]}
                for r in ranked_infos[:5]
            ],
            "quadrant_counts_154": quad_counts,
            "tyr161_state_counts_154": y_counts,
            "asp129_rotamer_counts_154": rot_counts,
            "quadrant_definition": {
                "tyr161_expanded_rule": (
                    "tyr161_oh_shift_a >= 1.0 A from 7H2O (clean bimodal gap 0.947 -> 1.297 A)"
                ),
                "asp129_rotamer_rule": (
                    "t: |chi1| >= 120 deg; g-: -120 < chi1 < 0 deg; "
                    "g+: 0 <= chi1 < 120 deg (7I9Z grouped into compact_g- quadrant)"
                ),
            },
            "loo_lddt_lp_ceilings": loo_ceilings,
            "key_receptors": key_ranks,
            "rank_csv_path": str(RANK_CSV.relative_to(ROOT)),
            "rank_csv_sha256": sha256_file(RANK_CSV),
        },
        "ref_29hn_parity_and_quadrant": ref_29hn_audit,
        "symmetry_wall_trimmed80_summary": {
            "pdb_path": wall80_json["pdb_path"],
            "pdb_sha256": wall80_json["pdb_sha256"],
            "json_path": str(WALL80_JSON.relative_to(ROOT)),
            "json_sha256": sha256_file(WALL80_JSON),
            "n_heavy_atoms": wall80_json["n_heavy_atoms"],
            "stripped_atoms": wall80_json["stripped_atoms"],
            "p4322_154_clash_audit": wall80_json["p4322_154_clash_audit"],
        },
        "scoring_py_sync_verification": scoring_sync_audit,
        "per_crystal_wall_distances": per_crystal_wall,
    }
    TELEMETRY_JSON.write_text(json.dumps(telemetry, indent=2) + "\n")

    print("SUCCESS: Experiment M3 complete.")
    print(json.dumps(telemetry["receptors_154_summary"], indent=2))
    print(json.dumps(telemetry["ref_29hn_parity_and_quadrant"], indent=2))
    wall_audit = telemetry["symmetry_wall_trimmed80_summary"]["p4322_154_clash_audit"]
    print(json.dumps(wall_audit, indent=2))
    print(json.dumps(telemetry["scoring_py_sync_verification"], indent=2))


if __name__ == "__main__":
    main()
