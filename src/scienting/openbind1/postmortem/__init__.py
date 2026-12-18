# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Post-mortem evaluation, confidence calibration, crystal audit, and leaderboard analytics."""

from __future__ import annotations

from scienting.openbind1.postmortem.a5_merges import (
    build_a5_complex_pdb,
    evaluate_a5_merges_oracle,
)
from scienting.openbind1.postmortem.breakdowns import (
    build_risk_coverage_table,
    build_stratified_breakdown_table,
)
from scienting.openbind1.postmortem.calibration import (
    build_confidence_calibration_table,
    classify_failure_taxonomy,
)
from scienting.openbind1.postmortem.cofold_pool import evaluate_cofold_pool
from scienting.openbind1.postmortem.cofold_pool_io import (
    CofoldPoolPoseRecord,
    compute_calibrated_lig_confidence,
    parse_confidence_dict,
)
from scienting.openbind1.postmortem.cofold_pool_summary import summarize_cofold_pool_oracle
from scienting.openbind1.postmortem.counterfactual import (
    build_physics_vs_cofold_table,
    mcnemar_exact_p,
    summarize_physics_vs_cofold,
)
from scienting.openbind1.postmortem.crystals import (
    analyze_all_unblinded_crystals,
    analyze_unblinded_crystal,
)
from scienting.openbind1.postmortem.evaluator import (
    evaluate_all_targets,
    evaluate_target_complex,
)
from scienting.openbind1.postmortem.interactions_audit import (
    ComplexInteractionProfile,
    extract_complex_interactions,
    run_interaction_recovery_audit,
    set_prf_counts,
)
from scienting.openbind1.postmortem.leaderboard import (
    load_and_analyze_leaderboard,
    verify_local_vs_official_parity,
)
from scienting.openbind1.postmortem.pb27_audit import (
    run_archive_pb27_audit,
    run_cofold_pool_pb27_audit,
)
from scienting.openbind1.postmortem.pipeline import run_postmortem_analysis
from scienting.openbind1.postmortem.surgical_patches import (
    evaluate_surgical_patches_before_after,
)
from scienting.openbind1.postmortem.types import (
    EXPECTED_BASE_ASSEMBLY_SHA256,
    EXPECTED_TRACK1_PHYSICS_SHA256,
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    SCHEMA_VERSION,
    TRIAGE_BISY_MAX_A,
    TRIAGE_LDDT_PLI_MIN,
    PostmortemConfig,
    PostmortemError,
    TargetEvalRecord,
    UnblindedCrystalRecord,
)

__all__ = [
    "EXPECTED_BASE_ASSEMBLY_SHA256",
    "EXPECTED_TRACK1_PHYSICS_SHA256",
    "OFFICIAL_BISY_MAX_A",
    "OFFICIAL_LDDT_PLI_MIN",
    "SCHEMA_VERSION",
    "TRIAGE_BISY_MAX_A",
    "TRIAGE_LDDT_PLI_MIN",
    "CofoldPoolPoseRecord",
    "ComplexInteractionProfile",
    "PostmortemConfig",
    "PostmortemError",
    "TargetEvalRecord",
    "UnblindedCrystalRecord",
    "analyze_all_unblinded_crystals",
    "analyze_unblinded_crystal",
    "build_a5_complex_pdb",
    "build_confidence_calibration_table",
    "build_physics_vs_cofold_table",
    "build_risk_coverage_table",
    "build_stratified_breakdown_table",
    "classify_failure_taxonomy",
    "compute_calibrated_lig_confidence",
    "evaluate_a5_merges_oracle",
    "evaluate_all_targets",
    "evaluate_cofold_pool",
    "evaluate_surgical_patches_before_after",
    "evaluate_target_complex",
    "extract_complex_interactions",
    "load_and_analyze_leaderboard",
    "mcnemar_exact_p",
    "parse_confidence_dict",
    "run_archive_pb27_audit",
    "run_cofold_pool_pb27_audit",
    "run_interaction_recovery_audit",
    "run_postmortem_analysis",
    "set_prf_counts",
    "summarize_cofold_pool_oracle",
    "summarize_physics_vs_cofold",
    "verify_local_vs_official_parity",
]
