# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Opt-in GATE-001 / HYP-005 Stage-0 physical-defect audit and routing subpackage."""

from scienting.openbind1.stage0_audit.archives_and_remap import (
    build_pb_first_flag_set,
    remap_canonical_195aa_metadata,
    sha256_file,
    verify_archive_manifest,
)
from scienting.openbind1.stage0_audit.consensus_and_mcs import (
    StreamingPlanSummary,
    compute_deterministic_mcs_coverage,
    plan_streaming_extraction_and_pb_budget,
    select_consensus_repair,
)
from scienting.openbind1.stage0_audit.defects import (
    FrozenCalibrationReport,
    evaluate_frozen_native_calibration,
    evaluate_hard_geometric_defects,
    extract_symmetry_wall_backbone_coords,
)
from scienting.openbind1.stage0_audit.gate_router import (
    evaluate_hyp001_def101_to_103_sanity,
    extract_locked_target_ids_from_telemetry,
    route_stage0_gate,
    select_top_k_swaps,
    verify_locked124_immutability,
)
from scienting.openbind1.stage0_audit.official_metrics import evaluate_official_composite
from scienting.openbind1.stage0_audit.resonance import (
    classify_non_donor_acceptor_atoms,
    enumerate_resonance_automorphisms,
    map_a_nd_to_pose_indices,
    resonance_invariant_rmsd,
)
from scienting.openbind1.stage0_audit.types import (
    ArchiveCheckResult,
    ArchiveIntegrityError,
    BudgetExceededError,
    CandidatePoseRecord,
    DefectSeverityRank,
    GateRoute,
    HardDefectFlags,
    Hyp001SanityMetrics,
    OfficialCompositeScore,
    SchemaRemapError,
    Stage0AuditError,
    Stage0GateMetrics,
    Stage0Verdict,
    SwapDecision,
)

__all__ = [
    "ArchiveCheckResult",
    "ArchiveIntegrityError",
    "BudgetExceededError",
    "CandidatePoseRecord",
    "DefectSeverityRank",
    "FrozenCalibrationReport",
    "GateRoute",
    "HardDefectFlags",
    "Hyp001SanityMetrics",
    "OfficialCompositeScore",
    "SchemaRemapError",
    "Stage0AuditError",
    "Stage0GateMetrics",
    "Stage0Verdict",
    "StreamingPlanSummary",
    "SwapDecision",
    "build_pb_first_flag_set",
    "classify_non_donor_acceptor_atoms",
    "compute_deterministic_mcs_coverage",
    "enumerate_resonance_automorphisms",
    "evaluate_frozen_native_calibration",
    "evaluate_hard_geometric_defects",
    "evaluate_hyp001_def101_to_103_sanity",
    "evaluate_official_composite",
    "extract_locked_target_ids_from_telemetry",
    "extract_symmetry_wall_backbone_coords",
    "map_a_nd_to_pose_indices",
    "plan_streaming_extraction_and_pb_budget",
    "remap_canonical_195aa_metadata",
    "resonance_invariant_rmsd",
    "route_stage0_gate",
    "select_consensus_repair",
    "select_top_k_swaps",
    "sha256_file",
    "verify_archive_manifest",
    "verify_locked124_immutability",
]
