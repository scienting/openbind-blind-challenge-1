# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Official OpenBind BC1 metric parity (DEF-503 & DEF-106): BiSyRMSD and symmetry lDDT-PLI."""

from __future__ import annotations

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from scienting.openbind1.scoring import (
    _SYMMETRIC_SIDECHAIN_SWAPS,
    _align_residue_pairs,
    _get_chiral_symmetry_matches,
    _get_polymer_residue_lists,
    _neutralize_protonation_heavy,
    _std_aa_name,
)
from scienting.openbind1.stage0_audit.resonance import (
    enumerate_resonance_automorphisms,
)
from scienting.openbind1.stage0_audit.types import (
    LDDT_PLI_INCLUSION_RADIUS_A,
    LDDT_PLI_THRESHOLDS_A,
    OFFICIAL_BINDING_SITE_RADIUS_A,
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    OfficialCompositeScore,
    Stage0AuditError,
)
from scienting.openbind1.structure_analysis.geometry import kabsch_superpose

FloatArray = NDArray[np.float64]


def _mol_heavy_coords(mol: Chem.Mol) -> FloatArray:
    """Extract ``(N, 3)`` heavy-atom coordinates from a conformer-bearing RDKit Mol."""
    mol_h = Chem.RemoveAllHs(Chem.Mol(mol))
    if mol_h.GetNumConformers() == 0:
        msg = "RDKit molecule has no 3D conformer for official metric evaluation"
        raise Stage0AuditError(msg)
    conf = mol_h.GetConformer()
    pts = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol_h.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(pts)):
        msg = "Non-finite ligand coordinates encountered in official metric evaluation"
        raise Stage0AuditError(msg)
    return pts


def _extract_aligned_ca_binding_site(
    ref_st: gemmi.Structure,
    pred_st: gemmi.Structure,
    ref_lig: FloatArray,
    pred_lig: FloatArray,
    *,
    bs_radius_a: float,
) -> tuple[FloatArray, FloatArray, list[tuple[gemmi.Residue, gemmi.Residue]]]:
    """Select per-ligand <= ``bs_radius_a`` binding-site CA pairs matching ``scoring.py``."""
    paired_res = _align_residue_pairs(
        ref_st,
        pred_st,
        ref_lig_coords=ref_lig,
        pred_lig_coords=pred_lig,
        allow_mutations=True,
    )
    if not paired_res:
        msg = "No sequence-aligned polymer residue pairs found between reference and prediction"
        raise Stage0AuditError(msg)

    bs_ref_ca: list[FloatArray] = []
    bs_pred_ca: list[FloatArray] = []
    all_ref_ca: list[FloatArray] = []
    all_pred_ca: list[FloatArray] = []

    for r_ref, r_pred in paired_res:
        if "CA" not in r_ref or "CA" not in r_pred:
            continue
        ca_r = r_ref["CA"][0].pos
        ca_p = r_pred["CA"][0].pos
        pr = np.array([ca_r.x, ca_r.y, ca_r.z], dtype=np.float64)
        pp = np.array([ca_p.x, ca_p.y, ca_p.z], dtype=np.float64)
        all_ref_ca.append(pr)
        all_pred_ca.append(pp)

        heavy_pts = [
            [a.pos.x, a.pos.y, a.pos.z]
            for a in r_ref.first_conformer()
            if a.element.name.upper() not in ("H", "D")
        ]
        if not heavy_pts:
            continue
        r_xyz = np.array(heavy_pts, dtype=np.float64)
        min_d = float(np.min(np.linalg.norm(r_xyz[:, None, :] - ref_lig[None, :, :], axis=2)))
        if min_d <= bs_radius_a:
            bs_ref_ca.append(pr)
            bs_pred_ca.append(pp)

    if len(bs_ref_ca) >= 4:
        return (
            np.array(bs_ref_ca, dtype=np.float64),
            np.array(bs_pred_ca, dtype=np.float64),
            paired_res,
        )
    if len(all_ref_ca) < 3:
        msg = "Fewer than 3 common polymer CA atoms available for binding-site superposition"
        raise Stage0AuditError(msg)
    return (
        np.array(all_ref_ca, dtype=np.float64),
        np.array(all_pred_ca, dtype=np.float64),
        paired_res,
    )


def _enumerate_official_ligand_matches(
    ref_mol: Chem.Mol,
    pred_mol: Chem.Mol,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate chirality-preserving ``Aut_res(G)`` matches with protonation/tautomer fallback."""
    perms = enumerate_resonance_automorphisms(ref_mol, pred_mol)
    if perms:
        return perms
    ref_n = _neutralize_protonation_heavy(ref_mol)
    pred_n = _neutralize_protonation_heavy(pred_mol)
    perms = enumerate_resonance_automorphisms(ref_n, pred_n)
    if perms:
        return perms
    return _get_chiral_symmetry_matches(ref_mol, pred_mol)


def _compute_official_lddt_pli(
    ref_st: gemmi.Structure,
    paired_res: list[tuple[gemmi.Residue, gemmi.Residue]],
    ref_lig: FloatArray,
    pred_lig: FloatArray,
    perms: tuple[tuple[int, ...], ...],
    *,
    inclusion_radius_a: float,
) -> float:
    """Compute OpenStructure-parity lDDT-PLI over all reference heterodimer atoms and ligand perms.

    Penalizes missing predicted residues and missing heavy atoms in the reference denominator,
    evaluates fixed-mask global hit counts for 7-AA symmetric sidechain swaps, and maximizes
    over all chirality-preserving ligand automorphisms (matching ``scoring.py`` within 1e-6).
    """
    ref_ns2b, ref_ns3 = _get_polymer_residue_lists(ref_st[0], ref_lig_coords=ref_lig)
    all_ref_res = ref_ns2b + ref_ns3
    aligned_map: dict[int, gemmi.Residue] = {id(rr): pr for rr, pr in paired_res}

    res_blocks: list[
        tuple[
            FloatArray,
            NDArray[np.bool_],
            FloatArray | None,
            NDArray[np.bool_] | None,
            FloatArray,
            NDArray[np.bool_],
        ]
    ] = []
    for rr in all_ref_res:
        heavy_atoms = [a for a in rr.first_conformer() if a.element.name.upper() not in ("H", "D")]
        if not heavy_atoms:
            continue
        r_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in heavy_atoms], dtype=np.float64)
        d_ref_res = np.linalg.norm(r_pts[:, None, :] - ref_lig[None, :, :], axis=2)
        mask_ref = d_ref_res <= inclusion_radius_a
        has_ref_contact = bool(np.any(mask_ref))

        pr = aligned_map.get(id(rr))
        n_at = len(heavy_atoms)
        p_pts = np.zeros((n_at, 3), dtype=np.float64)
        p_valid = np.zeros(n_at, dtype=bool)
        if pr is not None:
            for idx, atom in enumerate(heavy_atoms):
                if atom.name in pr:
                    pp = pr[atom.name][0].pos
                    p_pts[idx] = [pp.x, pp.y, pp.z]
                    p_valid[idx] = True

        if not has_ref_contact:
            if not bool(np.any(p_valid)):
                continue
            d_pred_any = np.linalg.norm(p_pts[p_valid, None, :] - pred_lig[None, :, :], axis=2)
            if not bool(np.any(d_pred_any <= inclusion_radius_a)):
                continue

        std_name = _std_aa_name(rr.name)
        swap_pairs = _SYMMETRIC_SIDECHAIN_SWAPS.get(std_name)
        p_pts_swap: FloatArray | None = None
        p_valid_swap: NDArray[np.bool_] | None = None
        if pr is not None and swap_pairs is not None:
            swap_map: dict[str, str] = {}
            for a1, a2 in swap_pairs:
                swap_map[a1] = a2
                swap_map[a2] = a1
            swap_keys = set(swap_map)
            need_swap = any(
                heavy_atoms[idx].name in swap_keys and bool(np.any(mask_ref[idx]))
                for idx in range(n_at)
            )
            if not need_swap and bool(np.any(p_valid)):
                for idx in range(n_at):
                    if (
                        heavy_atoms[idx].name in swap_keys
                        and p_valid[idx]
                        and bool(
                            np.any(
                                np.linalg.norm(pred_lig - p_pts[idx], axis=1) <= inclusion_radius_a
                            )
                        )
                    ):
                        need_swap = True
                        break
            if need_swap:
                p_pts_swap = np.zeros((n_at, 3), dtype=np.float64)
                p_valid_swap = np.zeros(n_at, dtype=bool)
                for idx, atom in enumerate(heavy_atoms):
                    target_name = swap_map.get(atom.name, atom.name)
                    if target_name in pr:
                        pp = pr[target_name][0].pos
                        p_pts_swap[idx] = [pp.x, pp.y, pp.z]
                        p_valid_swap[idx] = True

        res_blocks.append((p_pts, p_valid, p_pts_swap, p_valid_swap, d_ref_res, mask_ref))

    if not res_blocks:
        return 0.0

    best_lddt = 0.0
    n_thr = float(len(LDDT_PLI_THRESHOLDS_A))
    for perm in perms:
        mapped = pred_lig[list(perm)]
        total_hits = 0.0
        total_pairs = 0
        for p_pts, p_valid, p_pts_swap, p_valid_swap, d_ref_res, mask_ref in res_blocks:
            d_pred = np.linalg.norm(p_pts[:, None, :] - mapped[None, :, :], axis=2)
            if not bool(np.all(p_valid)):
                d_pred = np.where(p_valid[:, None], d_pred, np.inf)
            mask_res = mask_ref | (d_pred <= inclusion_radius_a)
            n_res_pairs = int(np.sum(mask_res))
            if n_res_pairs == 0:
                continue
            total_pairs += n_res_pairs
            diffs = np.abs(d_pred[mask_res] - d_ref_res[mask_res])
            best_res_hits = sum(float(np.sum(diffs < thr)) for thr in LDDT_PLI_THRESHOLDS_A)

            if p_pts_swap is not None and p_valid_swap is not None:
                d_pred_sw = np.linalg.norm(p_pts_swap[:, None, :] - mapped[None, :, :], axis=2)
                if not bool(np.all(p_valid_swap)):
                    d_pred_sw = np.where(p_valid_swap[:, None], d_pred_sw, np.inf)
                diffs_sw = np.abs(d_pred_sw[mask_res] - d_ref_res[mask_res])
                sw_hits = sum(float(np.sum(diffs_sw < thr)) for thr in LDDT_PLI_THRESHOLDS_A)
                if sw_hits > best_res_hits:
                    best_res_hits = sw_hits

            total_hits += best_res_hits

        if total_pairs > 0:
            score = total_hits / (n_thr * float(total_pairs))
            if score > best_lddt:
                best_lddt = score
    return float(best_lddt)


def evaluate_official_composite(
    ref_st: gemmi.Structure,
    ref_mol: Chem.Mol,
    pred_st: gemmi.Structure,
    pred_mol: Chem.Mol,
    *,
    pb_all_pass: bool,
    bs_radius_a: float = OFFICIAL_BINDING_SITE_RADIUS_A,
    inclusion_radius_a: float = LDDT_PLI_INCLUSION_RADIUS_A,
) -> OfficialCompositeScore:
    """Evaluate exact official OpenBind BC1 composite pass (BiSyRMSD < 1.50 & lDDT-PLI > 0.80 & PB).

    Args:
        ref_st: Reference receptor structure.
        ref_mol: Reference ligand RDKit molecule with 3D conformer.
        pred_st: Predicted receptor structure.
        pred_mol: Predicted ligand RDKit molecule with 3D conformer.
        pb_all_pass: Boolean PoseBusters all-checks pass verdict for the predicted pose.
        bs_radius_a: Per-ligand reference binding-site radius in Angstrom (default 4.0 A).
        inclusion_radius_a: lDDT-PLI contact inclusion radius in Angstrom (default 6.0 A).

    Returns:
        Frozen ``OfficialCompositeScore`` with exact BiSyRMSD, symmetry-aware lDDT-PLI, and pass.

    Raises:
        Stage0AuditError: If ligand graphs cannot be matched or coordinates are degenerate.
    """
    ref_lig = _mol_heavy_coords(ref_mol)
    pred_lig = _mol_heavy_coords(pred_mol)
    if ref_lig.shape != pred_lig.shape:
        msg = f"Ligand heavy-atom shape mismatch: ref={ref_lig.shape} vs pred={pred_lig.shape}"
        raise Stage0AuditError(msg)

    bs_ref_ca, bs_pred_ca, paired_res = _extract_aligned_ca_binding_site(
        ref_st, pred_st, ref_lig, pred_lig, bs_radius_a=bs_radius_a
    )
    rot, trans, _ = kabsch_superpose(bs_pred_ca, bs_ref_ca)
    pred_lig_aligned = pred_lig @ rot.T + trans

    perms = _enumerate_official_ligand_matches(ref_mol, pred_mol)
    if not perms:
        msg = "No chirality-preserving resonance automorphisms found between ref_mol and pred_mol"
        raise Stage0AuditError(msg)

    best_rmsd = float("inf")
    for perm in perms:
        aligned_perm = pred_lig_aligned[list(perm)]
        rmsd = float(np.sqrt(np.mean(np.sum((ref_lig - aligned_perm) ** 2, axis=1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd

    best_lddt = _compute_official_lddt_pli(
        ref_st,
        paired_res,
        ref_lig,
        pred_lig,
        perms,
        inclusion_radius_a=inclusion_radius_a,
    )
    comp_pass = bool(
        (best_rmsd < OFFICIAL_BISY_MAX_A) and (best_lddt > OFFICIAL_LDDT_PLI_MIN) and pb_all_pass
    )
    return OfficialCompositeScore(
        bisy_rmsd_a=best_rmsd,
        lddt_pli=best_lddt,
        pb_all_pass=pb_all_pass,
        composite_pass=comp_pass,
        n_binding_site_ca=int(bs_ref_ca.shape[0]),
    )
