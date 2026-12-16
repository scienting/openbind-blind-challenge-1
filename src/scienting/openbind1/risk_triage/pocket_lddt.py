# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Sequence-aligned OST-2.12.0-parity pocket lDDT-LP cache and vectorized scorer."""

from __future__ import annotations

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from scipy.spatial.distance import cdist

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.geometry import extract_protein_heavy, mol_heavy_xyz_and_vdw
from scienting.openbind1.risk_triage.types import (
    LDDT_LP_INCLUSION_RADIUS_AA,
    POCKET_MASK_RADIUS_AA,
    S1_ANCHOR_RESIDUES,
    SYMMETRIC_SIDECHAIN_SWAPS,
    CanonicalReceptorCache,
)


def compute_pocket_mask_for_ligand(
    st: gemmi.Structure,
    lig_mol: Chem.Mol,
    *,
    radius_aa: float = POCKET_MASK_RADIUS_AA,
) -> frozenset[tuple[str, int]]:
    """Build canonical target-plus-S1 pocket residue set P_i = S_pocket(L_i, 6 A) U S1_anchors."""
    rec_xyz, _, rec_meta = extract_protein_heavy(st)
    lig_xyz, _ = mol_heavy_xyz_and_vdw(lig_mol)
    res_set: set[tuple[str, int]] = set(S1_ANCHOR_RESIDUES)
    if len(rec_xyz) > 0 and len(lig_xyz) > 0:
        min_d = cdist(rec_xyz, lig_xyz).min(axis=1)
        for idx in np.where(min_d <= radius_aa)[0]:
            res_set.add((rec_meta[int(idx)][0], rec_meta[int(idx)][1]))
    return frozenset(res_set)


def build_canonical_receptor_template(
    ref_st: gemmi.Structure,
    pocket_residues: frozenset[tuple[str, int]],
) -> CanonicalReceptorCache:
    """Build canonical fixed-index pocket atom cache with 7-AA symmetric swap groups."""
    _, _, meta = extract_protein_heavy(ref_st)
    keys = [m for m in meta if (m[0], m[1]) in pocket_residues]
    res_map: dict[tuple[str, int], int] = {}
    res_ids = np.zeros(len(keys), dtype=np.int32)
    by_res: dict[int, dict[str, int]] = {}
    res_names: dict[int, str] = {}
    for idx, (ch, rnum, rname, aname) in enumerate(keys):
        rk = (ch, rnum)
        if rk not in res_map:
            res_map[rk] = len(res_map)
        rid = res_map[rk]
        res_ids[idx] = rid
        by_res.setdefault(rid, {})[aname] = idx
        res_names[rid] = rname
    swap_groups: list[tuple[int, tuple[tuple[int, int], ...]]] = []
    for rid, amap in by_res.items():
        rname = res_names[rid]
        if rname in SYMMETRIC_SIDECHAIN_SWAPS:
            pairs = tuple(
                (amap[a], amap[b])
                for a, b in SYMMETRIC_SIDECHAIN_SWAPS[rname]
                if a in amap and b in amap
            )
            if pairs:
                swap_groups.append((rid, pairs))
    return CanonicalReceptorCache(
        atom_keys=tuple(keys),
        res_ids=res_ids,
        swap_groups=tuple(swap_groups),
        ref_pdb_str=ref_st.make_pdb_string(),
    )


def project_receptor_to_cache(
    st: gemmi.Structure,
    cache: CanonicalReceptorCache,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Project receptor heavy atoms onto ``cache`` with sequence-aligned CIF fallback."""
    xyz, _, meta = extract_protein_heavy(st)
    lookup = {(m[0], m[1], m[2], m[3]): xyz[idx] for idx, m in enumerate(meta)}
    n_keys = len(cache.atom_keys)
    coords = np.zeros((n_keys, 3), dtype=np.float64)
    present = np.zeros(n_keys, dtype=np.bool_)
    for i, (ch, rnum, rname, aname) in enumerate(cache.atom_keys):
        pt = lookup.get((ch, rnum, rname, aname))
        if pt is not None:
            coords[i] = pt
            present[i] = True
    if n_keys > 0 and float(np.mean(present)) < 0.90 and cache.ref_pdb_str:
        ref_st = gemmi.read_pdb_string(cache.ref_pdb_str)
        ref_ns2b, ref_ns3 = scoring._get_polymer_residue_lists(ref_st[0])
        st_ns2b, st_ns3 = scoring._get_polymer_residue_lists(st[0])
        aln_lookup: dict[tuple[str, int, str], NDArray[np.float64]] = {}
        for ch_lbl, r_list, s_list in (("A", ref_ns2b, st_ns2b), ("B", ref_ns3, st_ns3)):
            if not r_list or not s_list:
                continue
            for rr, pr in scoring._align_single_chain(r_list, s_list, allow_mutations=True):
                if rr.seqid.num is None:
                    continue
                rnum = int(rr.seqid.num)
                for atom in pr.first_conformer():
                    if atom.is_hydrogen():
                        continue
                    k3 = (ch_lbl, rnum, atom.name.strip())
                    if k3 not in aln_lookup:
                        aln_lookup[k3] = np.array(
                            [atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64
                        )
        coords_aln = np.zeros((n_keys, 3), dtype=np.float64)
        present_aln = np.zeros(n_keys, dtype=np.bool_)
        for i, (ch, rnum, _, aname) in enumerate(cache.atom_keys):
            pt = aln_lookup.get((ch, rnum, aname))
            if pt is not None:
                coords_aln[i] = pt
                present_aln[i] = True
        if int(np.sum(present_aln)) > int(np.sum(present)):
            return coords_aln, present_aln
    return coords, present


def fast_lddt_lp_cached(
    ref_coords: NDArray[np.float64],
    ref_present: NDArray[np.bool_],
    mdl_coords: NDArray[np.float64],
    mdl_present: NDArray[np.bool_],
    cache: CanonicalReceptorCache,
    *,
    inclusion_radius_aa: float = LDDT_LP_INCLUSION_RADIUS_AA,
) -> float:
    """Compute exact OST-2.12.0-parity p2p pocket lDDT-LP with 7-AA symmetric sidechain swaps."""
    d_ref = cdist(ref_coords, ref_coords)
    inter_res = cache.res_ids[:, None] != cache.res_ids[None, :]
    valid_ref = (
        ref_present[:, None] & ref_present[None, :] & inter_res & (d_ref < inclusion_radius_aa)
    )
    tri = np.triu(valid_ref, k=1)
    n_pairs = int(np.sum(tri))
    if n_pairs == 0:
        return 0.0

    mc = mdl_coords.copy()
    mp = mdl_present.copy()
    d_mdl = cdist(mc, mc)
    both_p = mp[:, None] & mp[None, :]
    for _rid, pairs in cache.swap_groups:
        idxs = sorted({a for pair in pairs for a in pair})
        cur_score = 0.0
        for ii in idxs:
            mask = valid_ref[ii] & both_p[ii]
            if not np.any(mask):
                continue
            diff = np.abs(d_ref[ii, mask] - d_mdl[ii, mask])
            cur_score += float(
                np.sum(diff < 0.5) + np.sum(diff < 1.0) + np.sum(diff < 2.0) + np.sum(diff < 4.0)
            )
        mc_sw = mc.copy()
        mp_sw = mp.copy()
        for a, b in pairs:
            mc_sw[a], mc_sw[b] = mc[b].copy(), mc[a].copy()
            mp_sw[a], mp_sw[b] = mp[b], mp[a]
        sw_score = 0.0
        for ii in idxs:
            mask = valid_ref[ii] & (mp_sw[ii] & mp_sw)
            if not np.any(mask):
                continue
            d_row = np.linalg.norm(mc_sw[mask] - mc_sw[ii], axis=1)
            diff = np.abs(d_ref[ii, mask] - d_row)
            sw_score += float(
                np.sum(diff < 0.5) + np.sum(diff < 1.0) + np.sum(diff < 2.0) + np.sum(diff < 4.0)
            )
        if sw_score > cur_score:
            mc = mc_sw
            mp = mp_sw
            d_mdl = cdist(mc, mc)
            both_p = mp[:, None] & mp[None, :]

    eval_mask = tri & both_p
    if not np.any(eval_mask):
        return 0.0
    diff = np.abs(d_ref[eval_mask] - d_mdl[eval_mask])
    preserved = (
        int(np.sum(diff < 0.5))
        + int(np.sum(diff < 1.0))
        + int(np.sum(diff < 2.0))
        + int(np.sum(diff < 4.0))
    )
    return float(preserved / (4.0 * n_pairs))
