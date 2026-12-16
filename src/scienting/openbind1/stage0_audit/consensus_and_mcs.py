# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Consensus repair selector, deterministic MCS, and streaming planner (DEF-505/506/510)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdFMCS, rdRascalMCES

from scienting.openbind1.stage0_audit.resonance import (
    enumerate_resonance_automorphisms,
    resonance_invariant_rmsd,
)
from scienting.openbind1.stage0_audit.types import (
    AGREEMENT_CLUSTER_RADIUS_A,
    BLPR_CLEARANCE_MIN_A,
    BLPR_LOCAL_SHIFT_MIN_A,
    BLPR_TYR130_MAX_A,
    CLASH_ASU_CLEARANCE_MIN_A,
    CLASH_ASU_MAX_A,
    CLASH_SYM_BB_MAX_A,
    EXACT_FMCS_MAX_CYCLE_RANK,
    EXACT_FMCS_MAX_HEAVY_ATOMS,
    MIN_CROSS_FAMILY_COUNT,
    MIN_POCKET_CONTACTS,
    MIN_RESIDUE_JACCARD,
    MIN_TOTAL_CONSENSUS_COUNT,
    STAGE0_MAX_EXTRACTED_TARGETS,
    STAGE0_MAX_PB_EVALS,
    STAGE0_MAX_SCRATCH_GB,
    BudgetExceededError,
    CandidatePoseRecord,
    DefectSeverityRank,
    HardDefectFlags,
    Stage0AuditError,
    SwapDecision,
)

FloatArray = NDArray[np.float64]
BYTES_PER_GB: float = float(1024**3)


def _severity_and_deficit(flags: HardDefectFlags) -> tuple[DefectSeverityRank, float]:
    """Classify primary defect rank and worst distance deficit for deterministic sorting."""
    if flags.pb_all_pass is False:
        return DefectSeverityRank.PB_FAIL, max(0.0, CLASH_ASU_MAX_A - flags.min_asu_dist_a)
    if flags.clash_asu:
        return DefectSeverityRank.CLASH_ASU, max(0.0, CLASH_ASU_MAX_A - flags.min_asu_dist_a)
    if flags.clash_sym_bb:
        return (
            DefectSeverityRank.CLASH_SYM_BB,
            max(0.0, CLASH_SYM_BB_MAX_A - flags.min_sym_bb_dist_a),
        )
    if flags.blpr_tyr130:
        return DefectSeverityRank.BLPR_TYR130, max(0.0, BLPR_TYR130_MAX_A - flags.min_blpr_dist_a)
    msg = "Cannot classify severity rank for a pose with zero active defects"
    raise Stage0AuditError(msg)


def select_consensus_repair(
    *,
    target_id: str,
    s10_pose: CandidatePoseRecord,
    pool_candidates: Sequence[CandidatePoseRecord],
    ligand_mol: Chem.Mol,
    defect_atom_indices: frozenset[int] = frozenset(),
) -> SwapDecision | None:
    """Select an admissible existing-pool repair closing DEF-406 and DEF-506.

    Pre-filters strictly to ``HPD_pred == 0 AND PB == 1 AND schema_remap_ok`` BEFORE counting
    1.50 A pairwise agreement votes. Enforces local defect-atom clearance (never global
    whole-ligand > 1.50 A displacement), mandatory pocket-occupancy anchor (>= 12 contacts
    <= 4.50 A and residue Jaccard >= 0.40 vs S10), and strict cross-family consensus floor
    (``min(n_P1_adm, n_P2_adm) >= 1`` and ``n_total_adm_within_1.5A >= 3``).
    """
    if not s10_pose.defects.hpd_pred:
        return None
    severity, deficit_a = _severity_and_deficit(s10_pose.defects)
    s10_xyz = np.array(s10_pose.ligand_coords, dtype=np.float64)
    s10_res = s10_pose.contact_residues
    perms = enumerate_resonance_automorphisms(ligand_mol, ligand_mol)
    if not perms:
        msg = "No chirality-preserving Aut_res(G) permutations found for ligand_mol"
        raise Stage0AuditError(msg)

    admissible: list[tuple[CandidatePoseRecord, FloatArray, float, float]] = []
    for cand in pool_candidates:
        if (
            not cand.schema_remap_ok
            or cand.defects.pb_all_pass is not True
            or cand.defects.hpd_pred
        ):
            continue
        if cand.pocket_contact_count < MIN_POCKET_CONTACTS:
            continue
        union_res = s10_res | cand.contact_residues
        jaccard = (
            float(len(s10_res & cand.contact_residues)) / float(len(union_res))
            if union_res
            else 0.0
        )
        if jaccard < MIN_RESIDUE_JACCARD:
            continue

        cand_xyz = np.array(cand.ligand_coords, dtype=np.float64)
        if cand_xyz.shape != s10_xyz.shape:
            continue

        # Align candidate atom indices to s10_xyz under the minimum-RMSD Aut_res(G) automorphism
        # so symmetry-permuted identical poses yield 0.0 A local_shift (closes REV-010).
        best_perm = min(
            perms,
            key=lambda p: float(np.mean(np.sum((cand_xyz[list(p)] - s10_xyz) ** 2, axis=1))),
        )
        aligned_cand_xyz = cand_xyz[list(best_perm)]
        if defect_atom_indices:
            idx_list = sorted(defect_atom_indices)
            local_shift = float(
                np.max(np.linalg.norm(aligned_cand_xyz[idx_list] - s10_xyz[idx_list], axis=-1))
            )
        else:
            local_shift = float(np.max(np.linalg.norm(aligned_cand_xyz - s10_xyz, axis=-1)))

        if s10_pose.defects.blpr_tyr130 and (
            cand.defects.min_blpr_dist_a < BLPR_CLEARANCE_MIN_A
            or local_shift < BLPR_LOCAL_SHIFT_MIN_A
        ):
            continue
        if s10_pose.defects.clash_asu and cand.defects.min_asu_dist_a < CLASH_ASU_CLEARANCE_MIN_A:
            continue
        admissible.append((cand, cand_xyz, local_shift, jaccard))

    if len(admissible) < MIN_TOTAL_CONSENSUS_COUNT:
        return None

    n_adm = len(admissible)
    rmsd_mat = np.zeros((n_adm, n_adm), dtype=np.float64)
    for i in range(n_adm):
        for j in range(i + 1, n_adm):
            d_ij = resonance_invariant_rmsd(admissible[i][1], admissible[j][1], ligand_mol)
            rmsd_mat[i, j] = d_ij
            rmsd_mat[j, i] = d_ij

    best_key: tuple[int, int, float, str] | None = None
    best_decision: SwapDecision | None = None
    for i, (cand, _xyz, local_shift, jaccard) in enumerate(admissible):
        neighbors = [j for j in range(n_adm) if rmsd_mat[i, j] <= AGREEMENT_CLUSTER_RADIUS_A]
        n_p1 = sum(1 for j in neighbors if admissible[j][0].family.upper() == "P1")
        n_p2 = sum(1 for j in neighbors if admissible[j][0].family.upper() == "P2")
        n_tot = len(neighbors)
        if min(n_p1, n_p2) < MIN_CROSS_FAMILY_COUNT or n_tot < MIN_TOTAL_CONSENSUS_COUNT:
            continue
        rank_key = (min(n_p1, n_p2), n_tot, -cand.pocket_ca_rmsd_to_7h2o_a, cand.candidate_id)
        if (
            best_key is None
            or rank_key[:3] > best_key[:3]
            or (rank_key[:3] == best_key[:3] and cand.candidate_id < best_key[3])
        ):
            best_key = rank_key
            best_decision = SwapDecision(
                target_id=target_id,
                severity=severity,
                distance_deficit_a=deficit_a,
                selected_candidate_id=cand.candidate_id,
                n_p1_adm=n_p1,
                n_p2_adm=n_p2,
                n_total_adm_cluster=n_tot,
                local_defect_shift_a=local_shift,
                residue_jaccard=jaccard,
            )
    return best_decision


def compute_deterministic_mcs_coverage(
    query_mol: Chem.Mol,
    template_mol: Chem.Mol,
    *,
    max_bond_match_pairs: int = 2000,
) -> tuple[int, float, str]:
    """Compute zero-wall-clock-timeout bit-deterministic MCS coverage (closes DEF-510).

    Uses exact complete-rings ``rdFMCS.FindMCS`` with ``timeout=0`` (no wall-clock race) when
    both molecules satisfy ``heavy_atoms <= 45`` and cyclomatic rank ``<= 6``; falls back to
    deterministic pair-budgeted ``rdRascalMCES.FindMCES`` (``timeout=-1``) otherwise so
    ``P = 1`` and ``P = 24`` CPU executions produce 0 bit mismatches.
    """
    q_h = Chem.RemoveAllHs(Chem.Mol(query_mol))
    t_h = Chem.RemoveAllHs(Chem.Mol(template_mol))
    n_q = q_h.GetNumAtoms()
    if n_q == 0 or t_h.GetNumAtoms() == 0:
        return 0, 0.0, ""

    def _cycle_rank(m: Chem.Mol) -> int:
        n_comp = len(Chem.GetMolFrags(m))
        return max(0, m.GetNumBonds() - m.GetNumAtoms() + n_comp)

    use_exact_fmcs = (
        max(n_q, t_h.GetNumAtoms()) <= EXACT_FMCS_MAX_HEAVY_ATOMS
        and max(_cycle_rank(q_h), _cycle_rank(t_h)) <= EXACT_FMCS_MAX_CYCLE_RANK
    )
    if use_exact_fmcs:
        find_mcs: Any = rdFMCS.FindMCS
        res = find_mcs(
            [q_h, t_h],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=0,
        )
        n_atoms = int(res.numAtoms)
        return n_atoms, float(n_atoms) / float(n_q), str(res.smartsString)

    opts: Any = rdRascalMCES.RascalOptions()
    opts.timeout = -1
    opts.maxBondMatchPairs = max_bond_match_pairs
    opts.ringMatchesRingOnly = True
    opts.completeAromaticRings = True
    opts.completeSmallestRings = True
    opts.singleLargestFrag = True
    opts.similarityThreshold = 0.20
    mces_list = rdRascalMCES.FindMCES(q_h, t_h, opts)
    if not mces_list:
        return 0, 0.0, ""
    best = max(mces_list, key=lambda r: (len(r.atomMatches()), str(r.smartsString)))
    n_atoms = len(best.atomMatches())
    return n_atoms, float(n_atoms) / float(n_q), str(best.smartsString)


@dataclass(frozen=True, slots=True)
class StreamingPlanSummary:
    """Budget-audited single-pass streaming tar extraction & PoseBusters plan (DEF-505)."""

    n_unlocked_mcs_screened: int
    m_flip_targets: frozenset[str]
    extraction_targets: frozenset[str]
    estimated_pb_evals: int
    estimated_scratch_gb: float
    within_budget: bool


def plan_streaming_extraction_and_pb_budget(
    *,
    unlocked_s10_mcs_rmsd: Mapping[str, tuple[float, float, bool]],
    f_flag: frozenset[str],
    unseen17_targets: frozenset[str],
    d_soak_targets: frozenset[str],
    n_s10_total: int = 400,
    candidates_per_target: int = 21,
    bytes_per_target_extracted: int = 3_200_000,
    mcs_cov_min: float = 0.70,
    s10_mcs_flip_min_a: float = 2.50,
    enforce_budget: bool = True,
) -> StreamingPlanSummary:
    """Screen 100% of U_276 S10 poses for MCS flips before one streaming tar pass (DEF-505)."""
    m_flip: set[str] = set()
    for tid, (cov, rmsd_a, hpd_pred) in sorted(unlocked_s10_mcs_rmsd.items()):
        if (not hpd_pred) and cov >= mcs_cov_min and rmsd_a > s10_mcs_flip_min_a:
            m_flip.add(tid)

    extract_set = frozenset(f_flag | unseen17_targets | d_soak_targets | m_flip)
    m_flip_extra = m_flip - f_flag - unseen17_targets
    est_pb = (
        n_s10_total
        + len(unseen17_targets) * candidates_per_target
        + len(f_flag) * candidates_per_target
        + len(m_flip_extra)
    )
    est_scratch_gb = (len(extract_set) * float(bytes_per_target_extracted)) / BYTES_PER_GB
    within_budget = (
        len(extract_set) <= STAGE0_MAX_EXTRACTED_TARGETS
        and est_pb <= STAGE0_MAX_PB_EVALS
        and est_scratch_gb <= STAGE0_MAX_SCRATCH_GB
    )
    if enforce_budget and not within_budget:
        msg = (
            f"Streaming Stage-0 budget exceeded: targets={len(extract_set)} "
            f"(cap {STAGE0_MAX_EXTRACTED_TARGETS}), pb={est_pb} (cap {STAGE0_MAX_PB_EVALS}), "
            f"scratch={est_scratch_gb:.3f} GB (cap {STAGE0_MAX_SCRATCH_GB:.2f} GB)"
        )
        raise BudgetExceededError(msg)

    return StreamingPlanSummary(
        n_unlocked_mcs_screened=len(unlocked_s10_mcs_rmsd),
        m_flip_targets=frozenset(m_flip),
        extraction_targets=extract_set,
        estimated_pb_evals=est_pb,
        estimated_scratch_gb=est_scratch_gb,
        within_budget=within_budget,
    )
