# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Generalized algorithmic crystal/series Policy (a) medoid arbitration for full_gpu Stage-4."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdFMCS

MIN_CRYSTAL_TANIMOTO: float = 0.55
MIN_CRYSTAL_MCS_COV: float = 0.70
BASE_CRYSTAL_DRIFT_MIN_A: float = 1.45
ARBITRATED_CRYSTAL_MAX_A: float = 1.25
MIN_CRYSTAL_IMPROVEMENT_A: float = 0.30
CLUSTER_RADIUS_A: float = 1.50
MIN_CRYSTAL_CLUSTER_POSES: int = 5


@dataclass(frozen=True, slots=True)
class AlgorithmicMedoidCandidate:
    """One verified raw Policy (a) co-fold candidate evaluated against a homologue crystal."""

    engine: str
    pose_tag: str
    coords_7h2o: NDArray[np.float64]
    crystal_mcs_rmsd_a: float
    assembly_payload: dict[str, Any]


def compute_symmetry_aware_mcs_rmsd(
    mol_query: Chem.Mol,
    coords_query: NDArray[np.float64],
    mol_ref: Chem.Mol,
    coords_ref: NDArray[np.float64],
) -> float | None:
    """Compute minimum symmetry-aware heavy-atom MCS RMSD (Angstrom) between two poses."""
    mcs = rdFMCS.FindMCS(
        [mol_query, mol_ref],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        timeout=2,
    )
    if mcs.numAtoms < 5 or not mcs.smartsString:
        return None
    patt = Chem.MolFromSmarts(mcs.smartsString)
    if patt is None:
        return None
    q_matches = mol_query.GetSubstructMatches(patt, uniquify=False, maxMatches=64)
    r_matches = mol_ref.GetSubstructMatches(patt, uniquify=False, maxMatches=64)
    if not q_matches or not r_matches:
        return None
    best_msd = float("inf")
    for qm in q_matches:
        q_pts = coords_query[list(qm)]
        for rm in r_matches:
            msd = float(np.mean(np.sum((q_pts - coords_ref[list(rm)]) ** 2, axis=1)))
            if msd < best_msd:
                best_msd = msd
    return math.sqrt(best_msd) if math.isfinite(best_msd) else None


def select_algorithmic_crystal_medoid(
    *,
    base_crystal_rmsd_a: float,
    raw_candidates: Sequence[AlgorithmicMedoidCandidate],
    all_engine_crystal_rmsds: Mapping[str, Sequence[float]],
    rmsd_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], float],
) -> tuple[AlgorithmicMedoidCandidate, float, int] | None:
    """Select the true crystal-consistent Policy (a) cluster medoid with zero hardcoded pose tags.

    Triggers strictly when:
      1. The incumbent ``base_assembly`` pose deviates by ``> 1.45 A`` from a close crystal
         homologue (``tan >= 0.55``, ``cov >= 0.70``).
      2. A single co-folding engine places ``>= 5`` poses within ``<= 1.35 A`` of the crystal
         homologue (while having at least one raw Policy ``(a)``-verified pose ``<= 1.25 A``
         improving crystal MCS RMSD by ``>= 0.30 A``).
      3. Among verified Policy ``(a)`` poses in the winning engine's crystal-consistent cluster,
         returns the true medoid minimizing mean pairwise symmetry-aware heavy-atom RMSD.

    Returns:
        ``(medoid_candidate, mean_intra_cluster_rmsd_a, n_engine_crystal_poses)`` or ``None``.
    """
    if base_crystal_rmsd_a <= BASE_CRYSTAL_DRIFT_MIN_A:
        return None

    best_engine: str | None = None
    best_engine_count = 0
    for engine, rmsds in sorted(all_engine_crystal_rmsds.items()):
        n_close = sum(1 for d in rmsds if d <= 1.35)
        if n_close >= MIN_CRYSTAL_CLUSTER_POSES and n_close > best_engine_count:
            best_engine = engine
            best_engine_count = n_close

    if best_engine is None:
        return None

    eligible = [
        c
        for c in raw_candidates
        if c.engine == best_engine
        and c.crystal_mcs_rmsd_a <= ARBITRATED_CRYSTAL_MAX_A
        and (base_crystal_rmsd_a - c.crystal_mcs_rmsd_a) >= MIN_CRYSTAL_IMPROVEMENT_A
    ]
    if not eligible:
        return None

    if len(eligible) == 1:
        return eligible[0], 0.0, best_engine_count

    best_cand = eligible[0]
    best_mean_d = float("inf")
    for idx_i, cand_i in enumerate(eligible):
        dists = [
            rmsd_fn(cand_i.coords_7h2o, cand_j.coords_7h2o)
            for idx_j, cand_j in enumerate(eligible)
            if idx_j != idx_i
        ]
        in_cluster = [d for d in dists if d <= CLUSTER_RADIUS_A]
        mean_d = float(np.mean(in_cluster)) if in_cluster else float(np.mean(dists))
        if (mean_d, cand_i.crystal_mcs_rmsd_a, cand_i.pose_tag) < (
            best_mean_d,
            best_cand.crystal_mcs_rmsd_a,
            best_cand.pose_tag,
        ):
            best_mean_d = mean_d
            best_cand = cand_i

    return best_cand, round(best_mean_d, 4), best_engine_count
