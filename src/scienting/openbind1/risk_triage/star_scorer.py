# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Directed OST-parity LOSO star-graph edge scoring with chiral-rebuilt raw-CIF handling."""

from __future__ import annotations

import math

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from scipy.spatial.distance import cdist

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.geometry import (
    align_coords_to_ref,
    apply_rigid_transform,
    extract_protein_heavy,
    mol_heavy_xyz_and_vdw,
)
from scienting.openbind1.risk_triage.pocket_lddt import (
    fast_lddt_lp_cached,
    project_receptor_to_cache,
)
from scienting.openbind1.risk_triage.types import (
    BISY_FAIL_THRESHOLD_AA,
    PLI_FAIL_THRESHOLD,
    CanonicalReceptorCache,
)


def _compute_achiral_bisy_and_pli(
    ref_st: gemmi.Structure,
    ref_mol: Chem.Mol,
    mdl_st: gemmi.Structure,
    mdl_mol: Chem.Mol,
) -> tuple[float, float]:
    """OST-parity BiSyRMSD/lDDT-PLI fallback when an unfixed raw co-fold CIF inverted chirality."""
    ref_clean = ref_st.clone()
    ref_clean.remove_alternative_conformations()
    pred_clean = mdl_st.clone()
    pred_clean.remove_alternative_conformations()

    ref_h = Chem.RemoveAllHs(Chem.Mol(ref_mol))
    pred_h = Chem.RemoveAllHs(Chem.Mol(mdl_mol))
    Chem.RemoveStereochemistry(ref_h)
    Chem.RemoveStereochemistry(pred_h)
    if ref_h.GetNumAtoms() != pred_h.GetNumAtoms():
        return 20.0, 0.0

    matches = pred_h.GetSubstructMatches(ref_h, uniquify=False, useChirality=False, maxMatches=256)
    if not matches:
        rn = scoring._neutralize_protonation_heavy(ref_h)
        pn = scoring._neutralize_protonation_heavy(pred_h)
        Chem.RemoveStereochemistry(rn)
        Chem.RemoveStereochemistry(pn)
        matches = pn.GetSubstructMatches(rn, uniquify=False, useChirality=False, maxMatches=256)
    if not matches:
        return 20.0, 0.0

    ref_conf = ref_h.GetConformer()
    ref_lig = np.array(
        [list(ref_conf.GetAtomPosition(i)) for i in range(ref_h.GetNumAtoms())], dtype=np.float64
    )
    pred_conf = pred_h.GetConformer()
    pred_raw = np.array(
        [list(pred_conf.GetAtomPosition(i)) for i in range(pred_h.GetNumAtoms())], dtype=np.float64
    )
    tr, aligned_pairs = scoring._binding_site_superpose(
        ref_clean, pred_clean, ref_lig, bs_radius=4.0, pred_lig_coords=pred_raw
    )
    pred_lig = np.array(
        [
            [
                tr.apply(gemmi.Position(float(p[0]), float(p[1]), float(p[2]))).x,
                tr.apply(gemmi.Position(float(p[0]), float(p[1]), float(p[2]))).y,
                tr.apply(gemmi.Position(float(p[0]), float(p[1]), float(p[2]))).z,
            ]
            for p in pred_raw
        ],
        dtype=np.float64,
    )
    best_rmsd = min(
        float(np.sqrt(np.mean(np.sum((pred_lig[list(m)] - ref_lig) ** 2, axis=1)))) for m in matches
    )
    ref_ns2b, ref_ns3 = scoring._get_polymer_residue_lists(ref_clean[0], ref_lig_coords=ref_lig)
    aligned_map: dict[int, gemmi.Residue] = {id(rr): pr for rr, pr in aligned_pairs}
    blocks: list[
        tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64], NDArray[np.bool_]]
    ] = []
    for rr in ref_ns2b + ref_ns3:
        heavy = [a for a in rr.first_conformer() if a.element.name not in ("H", "D")]
        if not heavy:
            continue
        r_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in heavy], dtype=np.float64)
        d_ref_res = cdist(r_pts, ref_lig)
        mask_ref = d_ref_res <= scoring.LDDT_INCLUSION_RADIUS
        pr = aligned_map.get(id(rr))
        p_pts = np.zeros((len(heavy), 3), dtype=np.float64)
        p_valid = np.zeros(len(heavy), dtype=np.bool_)
        if pr is not None:
            for idx, atom in enumerate(heavy):
                if atom.name in pr:
                    pp = tr.apply(pr[atom.name][0].pos)
                    p_pts[idx] = [pp.x, pp.y, pp.z]
                    p_valid[idx] = True
        if not bool(np.any(mask_ref)):
            if not bool(np.any(p_valid)):
                continue
            if not bool(np.any(cdist(p_pts[p_valid], pred_lig) <= scoring.LDDT_INCLUSION_RADIUS)):
                continue
        blocks.append((p_pts, p_valid, d_ref_res, mask_ref))
    if not blocks:
        return best_rmsd, 0.0
    best_lddt = 0.0
    for m in matches:
        mapped = pred_lig[list(m)]
        tot_hits = 0.0
        tot_pairs = 0
        for p_pts, p_valid, d_ref_res, mask_ref in blocks:
            d_pred = cdist(p_pts, mapped)
            if not bool(np.all(p_valid)):
                d_pred = np.where(p_valid[:, None], d_pred, np.inf)
            mask_res = mask_ref | (d_pred <= scoring.LDDT_INCLUSION_RADIUS)
            n_res = int(np.sum(mask_res))
            if n_res == 0:
                continue
            tot_pairs += n_res
            diffs = np.abs(d_pred[mask_res] - d_ref_res[mask_res])
            tot_hits += sum(float(np.sum(diffs < thr)) for thr in scoring.LDDT_THRESHOLDS)
        if tot_pairs > 0:
            best_lddt = max(best_lddt, tot_hits / (4.0 * tot_pairs))
    return float(best_rmsd), float(np.clip(best_lddt, 0.0, 1.0))


def score_directed_star_edge(
    ref_st: gemmi.Structure,
    ref_mol: Chem.Mol,
    mdl_st: gemmi.Structure,
    mdl_mol: Chem.Mol,
    ref_ca: dict[tuple[str, int], NDArray[np.float64]],
    pocket_cache: CanonicalReceptorCache,
    *,
    allow_raw_cif_chiral_fallback: bool = False,
) -> tuple[float, float, float, float]:
    """Evaluate directed star edge M(ref=x_{i,m}, mdl=X_i) = (F, BiSyRMSD, lDDT-PLI, lDDT-LP)."""
    ref_rec_xyz, _, ref_rec_meta = extract_protein_heavy(ref_st)
    ref_lig_xyz, _ = mol_heavy_xyz_and_vdw(ref_mol)
    mdl_lig_xyz, _ = mol_heavy_xyz_and_vdw(mdl_mol)

    ref_c, ref_p = project_receptor_to_cache(ref_st, pocket_cache)
    mdl_c, mdl_p = project_receptor_to_cache(mdl_st, pocket_cache)
    q_lp = fast_lddt_lp_cached(ref_c, ref_p, mdl_c, mdl_p, pocket_cache)

    if len(ref_rec_xyz) == 0 or len(ref_lig_xyz) == 0:
        return 1.0, 10.0, 0.0, q_lp
    dmat_rl = cdist(ref_rec_xyz, ref_lig_xyz)
    bs_res = {
        (ref_rec_meta[int(i)][0], ref_rec_meta[int(i)][1])
        for i in np.where(dmat_rl.min(axis=1) <= 4.0)[0]
    }
    if len(bs_res) < 3 or int(np.sum(dmat_rl < 6.0)) == 0:
        mu_r, rot_r, mu_q = align_coords_to_ref(ref_st, ref_ca)
        mu_m, rot_m, mu_qm = align_coords_to_ref(mdl_st, ref_ca)
        r_cent = apply_rigid_transform(ref_lig_xyz, mu_r, rot_r, mu_q).mean(axis=0)
        m_cent = apply_rigid_transform(mdl_lig_xyz, mu_m, rot_m, mu_qm).mean(axis=0)
        return 1.0, max(10.0, float(np.linalg.norm(r_cent - m_cent))), 0.0, q_lp

    bisy, pli = scoring.compute_bisy_rmsd_and_lddt_pli(
        ref_st, ref_mol, mdl_st, mdl_mol, bs_radius=4.0, add_mdl_contacts=True
    )
    if allow_raw_cif_chiral_fallback and abs(bisy - 20.0) < 1e-6 and pli == 0.0:
        bisy, pli = _compute_achiral_bisy_and_pli(ref_st, ref_mol, mdl_st, mdl_mol)
    if not (math.isfinite(bisy) and math.isfinite(pli)):
        return 1.0, 10.0, 0.0, q_lp

    fail = 1.0 if (bisy >= BISY_FAIL_THRESHOLD_AA or pli <= PLI_FAIL_THRESHOLD) else 0.0
    return fail, float(bisy), float(np.clip(pli, 0.0, 1.0)), float(np.clip(q_lp, 0.0, 1.0))
