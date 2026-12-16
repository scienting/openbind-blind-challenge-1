# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Closed-shell 5.5 A pH 4.8 pocket cutouts with single-atom H link caps and outer MM embedding.

Cleaved peptide bonds at the cutout boundary are saturated with single-atom H link caps
(``1.01 A`` along ``CA->N`` at N-termini and ``1.09 A`` along the ``C-(CA+O)`` bisector at
C-termini), NOT ACE/NME caps. Opt-in ``v2_boundary=True`` retains the complete outer ASU plus
whole-residue 8.0 A P4_322 symmetry mates and conserves deleted ``< 2.20 A`` boundary charge via
intra-residue redistribution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.physics.types import (
    AMBER_AA_NAMES,
    DEFAULT_BOUNDARY_CAP_CUTOFF_ANG,
    DEFAULT_CUTOUT_RADIUS_ANG,
    DEFAULT_OUTER_SYM_CUTOFF_ANG,
    DEFAULT_W03_W07_COORDS_ANG,
    DEFAULT_WATER_CLASH_CUTOFF_ANG,
    FIRST_SHELL_POLAR_RESIDUES,
    PH48_RESIDUE_CHARGES,
    PocketCutout,
    ReceptorMicrostate,
)
from scienting.openbind1.physics.xtb_runner import redistribute_boundary_charges_intra_residue
from scienting.openbind1.validation.gates import CANONICAL_29HN_CELL, CANONICAL_29HN_SG

_BACKBONE_ATOMS: frozenset[str] = frozenset(
    {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA", "HA2", "HA3"}
)


def _select_tetrahedral_anchors_1idx(
    coords_ang: NDArray[np.float64],
    candidate_0idx: Sequence[int],
) -> tuple[int, ...]:
    cands = [int(i) for i in candidate_0idx]
    if len(cands) <= 4:
        return tuple(i + 1 for i in cands)
    pts = coords_ang[cands]
    center = np.mean(pts, axis=0)
    i0 = int(np.argmax(np.linalg.norm(pts - center[None, :], axis=1)))
    i1 = int(np.argmax(np.linalg.norm(pts - pts[i0][None, :], axis=1)))
    v01 = pts[i1] - pts[i0]
    i2 = int(np.argmax(np.linalg.norm(np.cross(pts - pts[i0][None, :], v01[None, :]), axis=1)))
    vols = np.abs((pts - pts[i0][None, :]) @ np.cross(v01, pts[i2] - pts[i0]))
    for used in (i0, i1, i2):
        vols[used] = -1.0
    i3 = int(np.argmax(vols))
    return tuple(cands[loc] + 1 for loc in (i0, i1, i2, i3))


def _min_dists(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    out: NDArray[np.float64] = np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2), axis=1)
    return out


def _place_tip3p_water(
    o_xyz: NDArray[np.float64],
    env_xyz: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Place TIP3P H1/H2 (r_OH=0.9572 A, angle=104.52 deg) maximizing clearance to ``env_xyz``."""
    r_oh, half_ang = 0.9572, math.radians(104.52 * 0.5)
    cos_h, sin_h = math.cos(half_ang), math.sin(half_ang)
    best_xyz: NDArray[np.float64] | None = None
    best_clr = -1.0
    for phi_deg in range(0, 360, 45):
        for theta_deg in (30, 90, 150):
            phi, th = math.radians(phi_deg), math.radians(theta_deg)
            u = np.array([math.sin(th) * math.cos(phi), math.sin(th) * math.sin(phi), math.cos(th)])
            ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(u, ref)
            e1 /= float(np.linalg.norm(e1)) + 1e-12
            cand = np.vstack(
                [
                    o_xyz,
                    o_xyz + r_oh * (cos_h * u + sin_h * e1),
                    o_xyz + r_oh * (cos_h * u - sin_h * e1),
                ]
            )
            clr = float(np.min(_min_dists(cand[1:], env_xyz))) if len(env_xyz) else 9.9
            if clr > best_clr:
                best_clr, best_xyz = clr, cand
    assert best_xyz is not None
    return best_xyz


def _residues_bonded(r1: gemmi.Residue, r2: gemmi.Residue) -> bool:
    return "C" in r1 and "N" in r2 and float(r1["C"][0].pos.dist(r2["N"][0].pos)) <= 1.80


def _atom_vec(res: gemmi.Residue, name: str) -> NDArray[np.float64]:
    p = res[name][0].pos
    return np.array([p.x, p.y, p.z], dtype=np.float64)


def _collect_sym_mate_atoms(
    st_amb: gemmi.Structure,
    query_heavy_xyz: NDArray[np.float64],
    *,
    sym_cutoff_ang: float = DEFAULT_OUTER_SYM_CUTOFF_ANG,
    whole_residue: bool = True,
    cap_arr: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], list[int], list[tuple[Any, ...]]]:
    """Collect non-identity P4_322 symmetry-mate atoms (whole-residue or atom-sliced)."""
    st_sym = st_amb.clone()
    st_sym.cell = gemmi.UnitCell(*CANONICAL_29HN_CELL)
    st_sym.spacegroup_hm = CANONICAL_29HN_SG
    st_sym.setup_cell_images()
    atom_idx_map = {
        key: idx
        for idx, key in enumerate(
            (ci, ri, ai)
            for ci, ch in enumerate(st_sym[0])
            for ri, r in enumerate(ch)
            for ai in range(len(r))
        )
    }
    ns_sym = gemmi.NeighborSearch(st_sym[0], st_sym.cell, sym_cutoff_ang + 2.0).populate(
        include_h=True
    )
    pts: list[list[float]] = []
    g_idxs: list[int] = []
    rkeys: list[tuple[Any, ...]] = []
    matched_res: set[tuple[int, int, int, tuple[int, int, int]]] = set()
    sym_seen: set[tuple[int, int, tuple[int, int, int]]] = set()
    for q_pt in query_heavy_xyz:
        qp = gemmi.Position(float(q_pt[0]), float(q_pt[1]), float(q_pt[2]))
        for mk in ns_sym.find_atoms(qp, "\0", radius=sym_cutoff_ang):
            am = st_sym[0][mk.chain_idx][mk.residue_idx][mk.atom_idx]
            nim = st_sym.cell.find_nearest_pbc_image(qp, am.pos, mk.image_idx)
            if mk.image_idx == 0 and nim.same_asu():
                continue
            sh = (int(nim.pbc_shift[0]), int(nim.pbc_shift[1]), int(nim.pbc_shift[2]))
            if whole_residue:
                matched_res.add((int(mk.chain_idx), int(mk.residue_idx), int(mk.image_idx), sh))
                continue
            g_m = atom_idx_map.get((mk.chain_idx, mk.residue_idx, mk.atom_idx))
            if g_m is None or (g_m, int(mk.image_idx), sh) in sym_seen:
                continue
            pos = st_sym.cell.find_nearest_pbc_position(qp, am.pos, mk.image_idx)
            pt = np.array([float(pos.x), float(pos.y), float(pos.z)], dtype=np.float64)
            if (
                cap_arr is not None
                and len(cap_arr)
                and float(_min_dists(pt[None, :], cap_arr)[0]) < DEFAULT_BOUNDARY_CAP_CUTOFF_ANG
            ):
                continue
            sym_seen.add((g_m, int(mk.image_idx), sh))
            pts.append(pt.tolist())
            g_idxs.append(g_m)
            rkeys.append(("SYM", mk.chain_idx, mk.residue_idx, mk.image_idx, sh))

    for ci, ri, img_idx, sh in sorted(matched_res):
        rkey: tuple[Any, ...] = ("SYM", ci, ri, img_idx, sh)
        for ai, atom in enumerate(st_sym[0][ci][ri]):
            frac = st_sym.cell.fractionalize(atom.pos)
            if img_idx > 0:
                frac = st_sym.cell.images[img_idx - 1].apply(frac)
            pos = st_sym.cell.orthogonalize(
                gemmi.Fractional(frac.x + sh[0], frac.y + sh[1], frac.z + sh[2])
            )
            pts.append([float(pos.x), float(pos.y), float(pos.z)])
            g_idxs.append(atom_idx_map[(ci, ri, ai)])
            rkeys.append(rkey)
    xyz = np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
    return xyz, g_idxs, rkeys


def extract_intact_sym_mate_obc2_env(
    receptor: ReceptorMicrostate,
    query_heavy_xyz: NDArray[np.float64],
    *,
    sym_cutoff_ang: float = DEFAULT_OUTER_SYM_CUTOFF_ANG,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return intact un-sanitized ``(xyz, charges, radii, screens)`` for 8.0 A symmetry mates."""
    st_amb = gemmi.read_structure(str(receptor.amber_pdb_path))
    sym_xyz, g_idxs, _ = _collect_sym_mate_atoms(
        st_amb, query_heavy_xyz, sym_cutoff_ang=sym_cutoff_ang, whole_residue=True
    )
    if not g_idxs:
        empty = np.zeros((0,), dtype=np.float64)
        return np.zeros((0, 3), dtype=np.float64), empty, empty.copy(), empty.copy()
    prm = receptor.prmtop_data
    return (
        sym_xyz,
        prm.charges_e[g_idxs].copy(),
        prm.radii_ang[g_idxs].copy(),
        prm.screens[g_idxs].copy(),
    )


def compute_union_cutout_residues(
    receptors: Sequence[ReceptorMicrostate],
    query_heavy_xyz: NDArray[np.float64],
    *,
    radius_ang: float = DEFAULT_CUTOUT_RADIUS_ANG,
) -> frozenset[tuple[str, int]]:
    """Compute union of ``(chain, resnum)`` residues within ``radius_ang`` across microstates."""
    union_ids: set[tuple[str, int]] = set()
    for rec in receptors:
        aseq = 0
        for ch in gemmi.read_structure(str(rec.amber_pdb_path))[0]:
            for res in ch:
                aseq += 1
                meta = rec.amber_res_map.get(aseq)
                if meta is None or res.name.strip().upper() not in AMBER_AA_NAMES:
                    continue
                pts = np.array(
                    [[a.pos.x, a.pos.y, a.pos.z] for a in res if not a.is_hydrogen()],
                    dtype=np.float64,
                )
                if len(pts) and float(np.min(_min_dists(pts, query_heavy_xyz))) <= radius_ang:
                    union_ids.add((meta[0], meta[1]))
    return frozenset(union_ids)


def build_pocket_cutout(
    receptor: ReceptorMicrostate,
    query_heavy_xyz: NDArray[np.float64],
    *,
    label: str = "pocket_5.5A",
    radius_ang: float = DEFAULT_CUTOUT_RADIUS_ANG,
    water_coords: Sequence[tuple[float, float, float]] = DEFAULT_W03_W07_COORDS_ANG,
    water_clash_cutoff_ang: float = DEFAULT_WATER_CLASH_CUTOFF_ANG,
    forced_residue_ids: frozenset[tuple[str, int]] | None = None,
    include_outer_embedding: bool = True,
    v2_boundary: bool = False,
) -> PocketCutout:
    """Build closed-shell pH 4.8 pocket cutout with H link caps and outer MM point charges."""
    st_amb = gemmi.read_structure(str(receptor.amber_pdb_path))
    full_atoms: list[tuple[int, int, str, int, str, gemmi.Atom]] = []
    res_list: list[tuple[int, str, int, gemmi.Residue]] = []
    aseq = 0
    g_cursor = 0
    for ch in st_amb[0]:
        for res in ch:
            aseq += 1
            meta = receptor.amber_res_map.get(aseq)
            cid, rnum = (meta[0], meta[1]) if meta else (ch.name or "A", int(res.seqid.num or aseq))
            rname_u = res.name.strip().upper()
            if rname_u in AMBER_AA_NAMES:
                res_list.append((aseq, cid, rnum, res))
            for a in res:
                full_atoms.append((g_cursor, aseq, cid, rnum, rname_u, a))
                g_cursor += 1

    sel_keys = (
        set(forced_residue_ids)
        if forced_residue_ids is not None
        else set(compute_union_cutout_residues([receptor], query_heavy_xyz, radius_ang=radius_ang))
    )
    kept_by_aseq = {s_i: r for s_i, cid, rn, r in res_list if (cid, rn) in sel_keys}
    selected = [(s_i, cid, rn, r) for s_i, cid, rn, r in res_list if s_i in kept_by_aseq]

    nums: list[int] = []
    coords: list[list[float]] = []
    fixed_1idx, sc_heavy_1idx, wat_o_1idx = [], [], []
    cutout_to_full: dict[int, int] = {}
    cap_pts: list[NDArray[np.float64]] = []
    total_chg = 0
    atom_lookup = {(s_i, a.name.strip()): g_i for g_i, s_i, _, _, _, a in full_atoms}

    for s_i, cid, rn, res in selected:
        total_chg += PH48_RESIDUE_CHARGES.get(res.name.strip().upper(), 0)
        is_first_shell = (cid, rn) in FIRST_SHELL_POLAR_RESIDUES
        for a in res:
            an = a.name.strip()
            if an in ("H2", "H3", "OXT"):
                continue
            z, c_idx = int(a.element.atomic_number), len(nums)
            nums.append(z)
            coords.append([float(a.pos.x), float(a.pos.y), float(a.pos.z)])
            if (s_i, an) in atom_lookup:
                cutout_to_full[c_idx] = atom_lookup[(s_i, an)]
            if is_first_shell and an not in _BACKBONE_ATOMS:
                if z > 1:
                    sc_heavy_1idx.append(c_idx + 1)
            else:
                fixed_1idx.append(c_idx + 1)

        prev_r, next_r = kept_by_aseq.get(s_i - 1), kept_by_aseq.get(s_i + 1)
        new_caps: list[NDArray[np.float64]] = []
        if not (prev_r and _residues_bonded(prev_r, res)) and "N" in res and "CA" in res:
            np_a, cap_a = _atom_vec(res, "N"), _atom_vec(res, "CA")
            new_caps.append(
                np_a + 1.01 * (np_a - cap_a) / (float(np.linalg.norm(np_a - cap_a)) + 1e-8)
            )
        if not (next_r and _residues_bonded(res, next_r)) and all(
            k in res for k in ("C", "CA", "O")
        ):
            cp_a, cap_a, op_a = _atom_vec(res, "C"), _atom_vec(res, "CA"), _atom_vec(res, "O")
            v1 = (cp_a - cap_a) / (float(np.linalg.norm(cp_a - cap_a)) + 1e-8)
            v2 = (cp_a - op_a) / (float(np.linalg.norm(cp_a - op_a)) + 1e-8)
            new_caps.append(cp_a + 1.09 * (v1 + v2) / (float(np.linalg.norm(v1 + v2)) + 1e-8))
        for h_pt in new_caps:
            fixed_1idx.append(len(nums) + 1)
            nums.append(1)
            coords.append(h_pt.tolist())
            cap_pts.append(h_pt)

    env_xyz = (
        np.vstack([np.asarray(coords, dtype=np.float64), query_heavy_xyz])
        if coords
        else query_heavy_xyz
    )
    for w_o_raw in water_coords:
        w_o = np.asarray(w_o_raw, dtype=np.float64)
        if float(_min_dists(w_o[None, :], query_heavy_xyz)[0]) >= water_clash_cutoff_ang:
            w_xyz = _place_tip3p_water(w_o, env_xyz)
            wat_o_1idx.append(len(nums) + 1)
            nums.extend([8, 1, 1])
            coords.extend(w_xyz.tolist())
            env_xyz = np.vstack([env_xyz, w_xyz])

    n_elec = sum(nums) - total_chg
    if n_elec % 2 != 0:
        raise ValueError(f"Odd electron count in cutout {label}: n={len(nums)}, chg={total_chg}")

    coords_arr = np.asarray(coords, dtype=np.float64)
    anchors = _select_tetrahedral_anchors_1idx(
        coords_arr, [i - 1 for i in fixed_1idx if nums[i - 1] > 1]
    )
    full_xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for *_, a in full_atoms], dtype=np.float64)
    mm_xyz, mm_q = np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if include_outer_embedding and len(receptor.prmtop_data.charges_e) == len(full_atoms):
        in_qm_full = set(cutout_to_full.values())
        cap_arr = np.asarray(cap_pts, dtype=np.float64) if cap_pts else np.zeros((0, 3))
        prm = receptor.prmtop_data
        sym_xyz, sym_g, sym_rkeys = _collect_sym_mate_atoms(
            st_amb,
            query_heavy_xyz,
            whole_residue=v2_boundary,
            cap_arr=None if v2_boundary else cap_arr,
        )
        sym_q = prm.charges_e[sym_g].copy() if sym_g else np.zeros((0,), dtype=np.float64)
        if v2_boundary:
            outer_idx = [
                g_i
                for g_i, s_i, *_ in full_atoms
                if s_i not in kept_by_aseq and g_i not in in_qm_full
            ]
            asu_xyz = full_xyz[outer_idx] if outer_idx else np.zeros((0, 3), dtype=np.float64)
            asu_q = (
                prm.charges_e[outer_idx].copy() if outer_idx else np.zeros((0,), dtype=np.float64)
            )
            raw_xyz = np.vstack([asu_xyz, sym_xyz]) if len(sym_xyz) else asu_xyz
            raw_q = np.concatenate([asu_q, sym_q]) if len(sym_q) else asu_q
            raw_z = [int(prm.atomic_numbers[g_i]) for g_i in outer_idx + sym_g]
            raw_rkeys: list[tuple[Any, ...]] = [("ASU", full_atoms[g_i][1]) for g_i in outer_idx]
            raw_rkeys.extend(sym_rkeys)
            mm_xyz, mm_q, _ = redistribute_boundary_charges_intra_residue(
                raw_xyz, raw_q, raw_z, raw_rkeys, cap_arr
            )
        else:
            cand = np.array([g for g in range(len(full_atoms)) if g not in in_qm_full], dtype=int)
            if len(cand):
                ok = (
                    _min_dists(full_xyz[cand], query_heavy_xyz)
                    <= DEFAULT_OUTER_SYM_CUTOFF_ANG + 6.0
                )
                if len(cap_arr):
                    ok &= _min_dists(full_xyz[cand], cap_arr) >= DEFAULT_BOUNDARY_CAP_CUTOFF_ANG
                keep = cand[ok]
                if len(keep):
                    mm_xyz, mm_q = full_xyz[keep], prm.charges_e[keep].copy()
            if len(sym_xyz):
                mm_xyz = np.vstack([mm_xyz, sym_xyz]) if len(mm_xyz) else sym_xyz
                mm_q = np.concatenate([mm_q, sym_q]) if len(mm_q) else sym_q

    return PocketCutout(
        label=label,
        receptor_key=receptor.pdb_id,
        dg_rec0_prior_kcal=receptor.dg_rec0_prior_kcal,
        numbers=tuple(nums),
        coords_ang=coords_arr,
        charge=total_chg,
        n_electrons=n_elec,
        fixed_pocket_1idx=tuple(sorted(set(fixed_1idx))),
        tethered_sidechain_heavy_1idx=tuple(sorted(set(sc_heavy_1idx))),
        tethered_water_o_1idx=tuple(sorted(set(wat_o_1idx))),
        anchor_fixed_1idx=anchors,
        mm_xyz_ang=mm_xyz,
        mm_charges_unscreened_e=mm_q,
        cutout_to_full_amber_idx=cutout_to_full,
        full_amber_coords_ang=full_xyz,
        full_amber_charges_e=receptor.prmtop_data.charges_e,
        full_amber_radii_ang=receptor.prmtop_data.radii_ang,
        full_amber_screens=receptor.prmtop_data.screens,
        clean_receptor_pdb_path=receptor.clean_pdb_path,
    )
