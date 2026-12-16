# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Ensemble per-residue flexibility (RMSF, Z-scored B-factors) and Blind-400 chemistry audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from scienting.openbind1.structure_analysis.alignment import ReferenceFrame7H2O
from scienting.openbind1.structure_analysis.geometry import FloatArray
from scienting.openbind1.structure_analysis.interactions import compute_ligand_rdkit_descriptors
from scienting.openbind1.structure_analysis.metrics import AtomMap
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    CATALYTIC_TRIAD_RESIDUES,
    NS2B_COFACTOR_POCKET_RESIDUES,
    OXYANION_HOLE_RESIDUES,
    S1_POCKET_RESIDUES,
    S2_POCKET_RESIDUES,
    StructureAnalysisError,
)


def _subpocket_role(rk: tuple[str, int]) -> str:
    if rk in CATALYTIC_TRIAD_RESIDUES:
        return "catalytic_triad"
    if rk in OXYANION_HOLE_RESIDUES:
        return "oxyanion_hole"
    if rk in S1_POCKET_RESIDUES:
        return "s1_pocket"
    if rk in S2_POCKET_RESIDUES:
        return "s2_pocket"
    if rk in NS2B_COFACTOR_POCKET_RESIDUES:
        return "ns2b_cofactor"
    return "other"


def compute_residue_flexibility(
    *,
    ensemble_maps: list[tuple[str, AtomMap, dict[tuple[str, int], bool]]],
    ref: ReferenceFrame7H2O,
) -> pl.DataFrame:
    """Compute per-residue CA/backbone/heavy RMSF, Z-scored B-factors, and altloc frequencies.

    Args:
        ensemble_maps: List of ``(pdb_id, aligned_atom_map, altloc_flags)`` for closed
            ``P4_3 2 2`` ZIKV structures aligned to ``7H2O.pdb``.
        ref: Canonical ``7H2O`` reference frame.

    Returns:
        Polars DataFrame with one row per canonical residue (195 rows).
    """
    backbone_names = ("N", "CA", "C", "O")
    crystal_b_stats: dict[str, tuple[float, float]] = {}
    for pid, amap, _ in ensemble_maps:
        bs = [v[2] for res_d in amap.values() for v in res_d.values()]
        if bs:
            arr = np.array(bs, dtype=np.float64)
            crystal_b_stats[pid] = (float(np.mean(arr)), max(float(np.std(arr)), 1.0e-6))

    canonical_keys = [
        ("A", n) for n in range(CANONICAL_NS2B_RANGE[0], CANONICAL_NS2B_RANGE[1] + 1)
    ] + [("B", n) for n in range(CANONICAL_NS3_RANGE[0], CANONICAL_NS3_RANGE[1] + 1)]

    rows: list[dict[str, Any]] = []
    for rk in canonical_keys:
        ca_pts: list[FloatArray] = []
        atom_pts: dict[str, list[FloatArray]] = {}
        res_bs: list[float] = []
        res_zbs: list[float] = []
        res_occs: list[float] = []
        n_obs = 0
        n_alt = 0

        for pid, amap, aflags in ensemble_maps:
            res_d = amap.get(rk)
            if res_d is None:
                continue
            n_obs += 1
            if aflags.get(rk, False):
                n_alt += 1
            if "CA" in res_d:
                ca_pts.append(res_d["CA"][0])
            for an, (xyz, _, b_iso, occ) in res_d.items():
                atom_pts.setdefault(an, []).append(xyz)
                res_bs.append(b_iso)
                res_occs.append(occ)
                if pid in crystal_b_stats:
                    mu, sd = crystal_b_stats[pid]
                    res_zbs.append((b_iso - mu) / sd)

        ca_rmsf: float | None = None
        if len(ca_pts) >= 2:
            arr = np.array(ca_pts, dtype=np.float64)
            msq = float(np.mean(np.sum((arr - np.mean(arr, axis=0)) ** 2, axis=1)))
            ca_rmsf = round(float(np.sqrt(msq)), 4)

        bb_sq: list[float] = []
        hv_sq: list[float] = []
        max_dev = 0.0
        ref_res = ref.heavy_atoms.get(rk, {})
        for an, pts_list in atom_pts.items():
            if len(pts_list) < 2:
                continue
            arr = np.array(pts_list, dtype=np.float64)
            mean_pt = np.mean(arr, axis=0)
            mean_sq = float(np.mean(np.sum((arr - mean_pt) ** 2, axis=1)))
            hv_sq.append(mean_sq)
            if an in backbone_names:
                bb_sq.append(mean_sq)
            if an in ref_res:
                dev = float(np.max(np.linalg.norm(arr - ref_res[an][None, :], axis=1)))
                max_dev = max(max_dev, dev)

        rows.append(
            {
                "chain": rk[0],
                "resnum": rk[1],
                "subpocket_role": _subpocket_role(rk),
                "n_observed": n_obs,
                "ca_rmsf_a": ca_rmsf,
                "backbone_rmsf_a": round(float(np.sqrt(np.mean(bb_sq))), 4) if bb_sq else None,
                "heavy_rmsf_a": round(float(np.sqrt(np.mean(hv_sq))), 4) if hv_sq else None,
                "max_heavy_dev_from_7h2o_a": round(max_dev, 4) if n_obs > 0 else None,
                "mean_b_iso_a2": round(float(np.mean(res_bs)), 2) if res_bs else None,
                "mean_z_b_iso": round(float(np.mean(res_zbs)), 3) if res_zbs else None,
                "mean_occupancy": round(float(np.mean(res_occs)), 4) if res_occs else None,
                "altloc_freq_pct": round(100.0 * n_alt / max(n_obs, 1), 2),
            }
        )
    return pl.DataFrame(rows)


def audit_blind400_physicochemical(blinded_csv: Path) -> pl.DataFrame:
    """Compute comprehensive RDKit physicochemical and pH-4.8 charge descriptors for Blind-400."""
    if not blinded_csv.is_file():
        msg = f"Blind-400 SMILES CSV not found: {blinded_csv}"
        raise StructureAnalysisError(msg)
    df = pl.read_csv(blinded_csv)
    cols = {c.lower(): c for c in df.columns}
    id_col = cols.get("molecule_name") or cols.get("target_id") or cols.get("id")
    smi_col = cols.get("smiles") or cols.get("canonical_smiles")
    if id_col is None or smi_col is None:
        msg = f"Expected molecule_name and SMILES columns in {blinded_csv}, found {df.columns}"
        raise StructureAnalysisError(msg)

    rows: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        mol_id = str(row[id_col]).strip()
        smi = str(row[smi_col]).strip()
        desc = compute_ligand_rdkit_descriptors(smi)
        rows.append({"molecule_name": mol_id, "smiles": smi, **desc})
    return pl.DataFrame(rows)
