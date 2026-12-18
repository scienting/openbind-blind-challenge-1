# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Post-mortem evaluation, confidence calibration, crystal audit, and leaderboard analytics."""

from __future__ import annotations

from scienting.openbind1.postmortem.breakdowns import (
    build_risk_coverage_table,
    build_stratified_breakdown_table,
)
from scienting.openbind1.postmortem.calibration import (
    build_confidence_calibration_table,
    classify_failure_taxonomy,
)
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
from scienting.openbind1.postmortem.leaderboard import (
    load_and_analyze_leaderboard,
    verify_local_vs_official_parity,
)
from scienting.openbind1.postmortem.pipeline import run_postmortem_analysis
from scienting.openbind1.postmortem.types import (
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
    "OFFICIAL_BISY_MAX_A",
    "OFFICIAL_LDDT_PLI_MIN",
    "SCHEMA_VERSION",
    "TRIAGE_BISY_MAX_A",
    "TRIAGE_LDDT_PLI_MIN",
    "PostmortemConfig",
    "PostmortemError",
    "TargetEvalRecord",
    "UnblindedCrystalRecord",
    "analyze_all_unblinded_crystals",
    "analyze_unblinded_crystal",
    "build_confidence_calibration_table",
    "build_physics_vs_cofold_table",
    "build_risk_coverage_table",
    "build_stratified_breakdown_table",
    "classify_failure_taxonomy",
    "evaluate_all_targets",
    "evaluate_target_complex",
    "load_and_analyze_leaderboard",
    "mcnemar_exact_p",
    "run_postmortem_analysis",
    "summarize_physics_vs_cofold",
    "verify_local_vs_official_parity",
]
