# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Deterministic GATE-001 Stage-0 router, non-vacuous unseen17 guard, and Locked-124 verifier."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

from scienting.openbind1.stage0_audit.types import (
    EXPECTED_DEFECT_CLOSURE_UNIT_TESTS,
    HYP001_MAX_NATIVE_FALSE_REJECT_RATE,
    HYP001_MAX_RECEPTOR_DISTORTION_RATE,
    HYP001_MAX_STRAIN_OFFSET_KCAL_MOL,
    HYP001_MIN_CHARGED_SPEARMAN_RHO,
    HYP001_MIN_OVERALL_SPEARMAN_RHO,
    MAX_FFLAG_CALIBRATION_COUNT,
    MAX_HOLO154_NATIVE_FPR,
    MAX_SURGICAL_SWAPS,
    PIVOT_HYP001_LOOCV_MIN_GAIN,
    PIVOT_TYPE2_MCS_MIN_COUNT,
    PIVOT_TYPE2_SOAK_MIN_COUNT,
    SEVERITY_PRIORITY,
    STAGE0_MAX_MINUTES,
    STAGE0_MAX_PB_EVALS,
    STAGE0_MAX_SCRATCH_GB,
    STAGE0_MAX_VRAM_GB,
    DefectSeverityRank,
    GateRoute,
    Hyp001SanityMetrics,
    Stage0AuditError,
    Stage0GateMetrics,
    Stage0Verdict,
    SwapDecision,
)


def evaluate_hyp001_def101_to_103_sanity(metrics: Hyp001SanityMetrics) -> bool:
    """Evaluate all 6 DEF-101..103 & LOOCV sanity bounds required before PIVOT is authorized."""
    return bool(
        metrics.median_cofold_strain_offset_kcal_mol <= HYP001_MAX_STRAIN_OFFSET_KCAL_MOL
        and metrics.native_cofold_false_reject_rate <= HYP001_MAX_NATIVE_FALSE_REJECT_RATE
        and metrics.unseen17_overall_spearman_rho >= HYP001_MIN_OVERALL_SPEARMAN_RHO
        and metrics.unseen17_charged_spearman_rho >= HYP001_MIN_CHARGED_SPEARMAN_RHO
        and metrics.paired_receptor_distortion_override_rate <= HYP001_MAX_RECEPTOR_DISTORTION_RATE
        and metrics.unseen17_loocv_regressions == 0
    )


def route_stage0_gate(
    metrics: Stage0GateMetrics,
    *,
    proposed_hpd_geom_blind_swaps: int = 0,
    proposed_pb0_blind_swaps: int = 0,
    max_wall_clock_minutes: float = STAGE0_MAX_MINUTES,
    max_vram_gb: float = STAGE0_MAX_VRAM_GB,
    max_scratch_gb: float = STAGE0_MAX_SCRATCH_GB,
) -> Stage0Verdict:
    """Execute deterministic GATE-001 GO / PIVOT / KILL routing (DEF-501, DEF-101..103, DEF-112).

    Non-vacuous unseen17 enforcement (DEF-501):
      - HPD_geom-only blind edits are strictly BLOCKED whenever
        ``unseen17_hyp005_flagged_geom_count == 0`` (or unseen17 net gain < 1, or regressions > 0),
        forcing ``hyp005_unvalidated_hpd_geom_edit_count == 0`` and routing to
        ``GO_HYP005_HOLD_S10`` when no mathematically 0%-floor ``PB == 0`` repairs exist.
      - ``PIVOT_HYP001`` fires iff ``hyp001_def101_to_103_ok`` is True AND at least one of the
        3 verbatim ``pivot_to_fallback_any_triggers`` fires (and no hard KILL trigger fires).
      - ``KILL_BOTH_HOLD_S10`` takes strict precedence over GO and PIVOT on any invariant/budget
        breach or mutual failure.
    """
    u276_f_flag_full = metrics.u276_f_flag_full_count
    min_union = max(metrics.u276_f_flag_pb0_count, metrics.u276_f_flag_geom_count)
    max_union = metrics.u276_f_flag_pb0_count + metrics.u276_f_flag_geom_count
    if u276_f_flag_full < min_union or u276_f_flag_full > max_union:
        msg = (
            f"Invalid set-union cardinality u276_f_flag_full_count={u276_f_flag_full} "
            f"for pb0={metrics.u276_f_flag_pb0_count}, geom={metrics.u276_f_flag_geom_count}"
        )
        raise Stage0AuditError(msg)

    # 1. Evaluate HYP-001 DEF-101..103 sanity & gated pivot observables verbatim from GATE-001.
    hyp001_ok = evaluate_hyp001_def101_to_103_sanity(metrics.hyp001)
    hyp001_ok_int = 1 if hyp001_ok else 0

    if metrics.hyp001.unseen17_frozen_tau3_net_gain >= PIVOT_HYP001_LOOCV_MIN_GAIN:
        gated_loocv_gain = hyp001_ok_int * (
            metrics.hyp001.unseen17_loocv_net_gain
            - metrics.unseen17_hyp005_net_official_composite_gain
        )
    else:
        gated_loocv_gain = -999

    gated_mcs_count = (
        hyp001_ok_int * metrics.u276_type2_mcs_flip_raw_count
        if metrics.hyp001.unseen17_mcs_net_gain >= PIVOT_HYP001_LOOCV_MIN_GAIN
        else 0
    )
    gated_soak_count = (
        hyp001_ok_int * metrics.soaked73_type2_drift_raw_count
        if metrics.hyp001.unseen17_soak_net_degradation >= PIVOT_HYP001_LOOCV_MIN_GAIN
        else 0
    )

    # 2. Non-vacuous unseen17 HPD_geom surgical permission (DEF-501).
    allow_hpd_geom = bool(
        metrics.unseen17_hyp005_flagged_geom_count >= 1
        and metrics.unseen17_hyp005_net_official_composite_gain >= 1
        and metrics.unseen17_hyp005_official_composite_regressions == 0
    )
    # Mathematically 0%-floor PB==0 poses may be repaired only when calibration & unit gates pass.
    hyp005_calibrated = bool(
        metrics.holo154_hpd_geom_native_fpr <= MAX_HOLO154_NATIVE_FPR
        and metrics.unseen17_native_hpd_geom_fp_count == 0
        and u276_f_flag_full <= MAX_FFLAG_CALIBRATION_COUNT
        and metrics.unseen17_hyp005_official_composite_regressions == 0
    )
    allow_pb0 = bool(hyp005_calibrated and proposed_pb0_blind_swaps > 0)

    # Router strictly blocks unvalidated HPD_geom-only blind edits (DEF-501 invariant == 0).
    executed_unvalidated_geom = 0
    _ = proposed_hpd_geom_blind_swaps  # Audited only when allow_hpd_geom is True.

    # 3. Verbatim kill_both_any_triggers (highest priority).
    both_regressions_min = min(
        metrics.unseen17_hyp005_official_composite_regressions,
        metrics.hyp001.unseen17_loocv_regressions,
    )
    both_failed_or_uncal = int(
        (not hyp005_calibrated)
        and (
            (not hyp001_ok)
            or (
                gated_loocv_gain < PIVOT_HYP001_LOOCV_MIN_GAIN
                and gated_mcs_count < PIVOT_TYPE2_MCS_MIN_COUNT
                and gated_soak_count < PIVOT_TYPE2_SOAK_MIN_COUNT
            )
        )
    )

    kill_triggers: list[str] = []
    if metrics.archive_integrity_sha256_pass_rate < 1.0:
        kill_triggers.append("archive_integrity_sha256_pass_rate < 1.0")
    if metrics.official_metric_parity_check_failures >= 1:
        kill_triggers.append("official_metric_parity_check_failures >= 1")
    if metrics.stage0_wall_clock_minutes > max_wall_clock_minutes:
        kill_triggers.append(f"stage0_wall_clock_minutes > {max_wall_clock_minutes}")
    if metrics.stage0_peak_vram_gb > max_vram_gb:
        kill_triggers.append(f"stage0_peak_vram_gb > {max_vram_gb}")
    if metrics.stage0_peak_scratch_gb > max_scratch_gb:
        kill_triggers.append(f"stage0_peak_scratch_gb > {max_scratch_gb}")
    if metrics.locked124_sha256_mismatch_count >= 1:
        kill_triggers.append("locked124_sha256_mismatch_count >= 1")
    if both_regressions_min >= 1:
        kill_triggers.append("both_hyp005_and_hyp001_unseen17_regressions_min >= 1")
    if both_failed_or_uncal >= 1:
        kill_triggers.append("both_contenders_failed_or_uncalibrated >= 1")

    # 4. Verbatim pivot_to_fallback_any_triggers.
    pivot_triggers: list[str] = []
    if gated_loocv_gain >= PIVOT_HYP001_LOOCV_MIN_GAIN:
        pivot_triggers.append(f"gated_hyp001_loocv_net_gain >= {PIVOT_HYP001_LOOCV_MIN_GAIN}")
    if gated_mcs_count >= PIVOT_TYPE2_MCS_MIN_COUNT:
        pivot_triggers.append(f"gated_u276_type2_mcs_flip_count >= {PIVOT_TYPE2_MCS_MIN_COUNT}")
    if gated_soak_count >= PIVOT_TYPE2_SOAK_MIN_COUNT:
        pivot_triggers.append(f"gated_soaked73_type2_drift_count >= {PIVOT_TYPE2_SOAK_MIN_COUNT}")

    # 5. Verbatim go_all_must_pass (19 predicates).
    failed_go: list[str] = []
    checks: tuple[tuple[str, bool], ...] = (
        (
            f"stage0_wall_clock_minutes <= {max_wall_clock_minutes}",
            metrics.stage0_wall_clock_minutes <= max_wall_clock_minutes,
        ),
        (f"stage0_peak_vram_gb <= {max_vram_gb}", metrics.stage0_peak_vram_gb <= max_vram_gb),
        (
            f"stage0_peak_scratch_gb <= {max_scratch_gb}",
            metrics.stage0_peak_scratch_gb <= max_scratch_gb,
        ),
        (
            "stage0_total_posebusters_evals <= 1700",
            metrics.stage0_total_posebusters_evals <= STAGE0_MAX_PB_EVALS,
        ),
        (
            "archive_integrity_sha256_pass_rate == 1.0",
            metrics.archive_integrity_sha256_pass_rate == 1.0,
        ),
        (
            "defect_closure_unit_tests_passed == 8",
            metrics.defect_closure_unit_tests_passed == EXPECTED_DEFECT_CLOSURE_UNIT_TESTS,
        ),
        (
            "official_metric_sidechain_symmetry_max_drift == 0.0",
            metrics.official_metric_sidechain_symmetry_max_drift == 0.0,
        ),
        (
            "resonance_automorphism_serial_order_flip_count == 0",
            metrics.resonance_automorphism_serial_order_flip_count == 0,
        ),
        ("p1_vs_p24_mcs_bit_mismatch_count == 0", metrics.p1_vs_p24_mcs_bit_mismatch_count == 0),
        (
            "holo154_hpd_geom_native_fpr <= 0.02",
            metrics.holo154_hpd_geom_native_fpr <= MAX_HOLO154_NATIVE_FPR,
        ),
        ("unseen17_native_hpd_geom_fp_count == 0", metrics.unseen17_native_hpd_geom_fp_count == 0),
        (
            "unseen17_hyp005_official_composite_regressions == 0",
            metrics.unseen17_hyp005_official_composite_regressions == 0,
        ),
        (
            "unseen17_hyp005_net_official_composite_gain >= 0",
            metrics.unseen17_hyp005_net_official_composite_gain >= 0,
        ),
        ("hyp005_unvalidated_hpd_geom_edit_count == 0", executed_unvalidated_geom == 0),
        ("u276_f_flag_full_count <= 40", u276_f_flag_full <= MAX_FFLAG_CALIBRATION_COUNT),
        ("gated_hyp001_loocv_net_gain < 2", gated_loocv_gain < PIVOT_HYP001_LOOCV_MIN_GAIN),
        ("gated_u276_type2_mcs_flip_count < 12", gated_mcs_count < PIVOT_TYPE2_MCS_MIN_COUNT),
        ("gated_soaked73_type2_drift_count < 10", gated_soak_count < PIVOT_TYPE2_SOAK_MIN_COUNT),
        ("locked124_sha256_mismatch_count == 0", metrics.locked124_sha256_mismatch_count == 0),
    )
    for label, ok in checks:
        if not ok:
            failed_go.append(label)

    # 6. Mutually exclusive route assignment: KILL > PIVOT > GO(Branch B vs Branch A).
    if kill_triggers:
        route = GateRoute.KILL_BOTH_HOLD_S10
    elif pivot_triggers:
        route = GateRoute.PIVOT_HYP001
    elif not failed_go:
        has_authorized_swaps = (allow_hpd_geom and proposed_hpd_geom_blind_swaps > 0) or allow_pb0
        route = (
            GateRoute.GO_HYP005_SURGICAL_SWAP
            if has_authorized_swaps
            else GateRoute.GO_HYP005_HOLD_S10
        )
    else:
        route = GateRoute.KILL_BOTH_HOLD_S10

    return Stage0Verdict(
        route=route,
        allow_hpd_geom_blind_edits=bool(
            route == GateRoute.GO_HYP005_SURGICAL_SWAP and allow_hpd_geom
        ),
        allow_pb0_blind_edits=bool(route == GateRoute.GO_HYP005_SURGICAL_SWAP and allow_pb0),
        hyp005_unvalidated_hpd_geom_edit_count=executed_unvalidated_geom,
        hyp001_def101_to_103_ok=hyp001_ok,
        gated_hyp001_loocv_net_gain=gated_loocv_gain,
        gated_u276_type2_mcs_flip_count=gated_mcs_count,
        gated_soaked73_type2_drift_count=gated_soak_count,
        failed_go_predicates=tuple(failed_go),
        triggered_pivot_predicates=tuple(pivot_triggers),
        triggered_kill_predicates=tuple(kill_triggers),
    )


def select_top_k_swaps(
    decisions: Sequence[SwapDecision],
    *,
    allow_hpd_geom: bool,
    allow_pb0: bool,
    max_swaps: int = MAX_SURGICAL_SWAPS,
) -> list[SwapDecision]:
    """Select ranked top-``K_max`` swaps ordered strictly by defect severity (closes DEF-412)."""
    filtered: list[SwapDecision] = []
    for dec in decisions:
        if dec.severity == DefectSeverityRank.PB_FAIL:
            if allow_pb0:
                filtered.append(dec)
        elif allow_hpd_geom:
            filtered.append(dec)

    ranked = sorted(
        filtered,
        key=lambda d: (SEVERITY_PRIORITY[d.severity], -d.distance_deficit_a, d.target_id),
    )
    return ranked[:max_swaps]


def verify_locked124_immutability(
    baseline_zip: Path,
    candidate_zip: Path,
    locked_target_ids: frozenset[str],
) -> tuple[int, list[str]]:
    """Verify SHA-256 byte equality across all locked targets between two submission ZIPs."""
    if not locked_target_ids:
        msg = "locked_target_ids must be non-empty for Locked-124 immutability verification"
        raise Stage0AuditError(msg)
    if not baseline_zip.is_file() or not candidate_zip.is_file():
        msg = f"Both baseline ({baseline_zip}) and candidate ({candidate_zip}) ZIPs must exist"
        raise Stage0AuditError(msg)

    mismatches: list[str] = []
    with (
        zipfile.ZipFile(baseline_zip, "r") as z_base,
        zipfile.ZipFile(candidate_zip, "r") as z_cand,
    ):
        base_members = {Path(m).stem: m for m in z_base.namelist() if not m.endswith("/")}
        cand_members = {Path(m).stem: m for m in z_cand.namelist() if not m.endswith("/")}
        for tid in sorted(locked_target_ids):
            m_base = base_members.get(tid)
            m_cand = cand_members.get(tid)
            if m_base is None or m_cand is None:
                mismatches.append(tid)
                continue
            h_base = hashlib.sha256(z_base.read(m_base)).hexdigest()
            h_cand = hashlib.sha256(z_cand.read(m_cand)).hexdigest()
            if h_base != h_cand:
                mismatches.append(tid)
    return len(mismatches), mismatches


_LOCKED_TELEMETRY_MODES: frozenset[str] = frozenset(
    {
        "locked_verbatim_track1",
        "borderline_t1_split_kept_track1",
        "rule_a_reverted_track1",
    }
)


def extract_locked_target_ids_from_telemetry(telemetry_path: Path) -> frozenset[str]:
    """Extract Track-1 locked/reverted target IDs from ``submission.telemetry.json``.

    Reads the canonical ``per_target`` list schema emitted by ``scripts/build_final_release.py``
    (matching ``receptor_policy == 'hybrid_c_track1_verbatim'`` or ``mode`` in locked/reverted
    Track-1 policies, yielding exact ``124`` targets on the canonical S10 release).
    """
    if not telemetry_path.is_file():
        msg = f"Submission telemetry JSON not found: {telemetry_path}"
        raise Stage0AuditError(msg)
    payload = json.loads(telemetry_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("per_target"), list):
        msg = f"Expected 'per_target' list in submission telemetry JSON: {telemetry_path}"
        raise Stage0AuditError(msg)

    locked: set[str] = set()
    for rec in payload["per_target"]:
        if not isinstance(rec, dict):
            continue
        tid = rec.get("target_id")
        if not isinstance(tid, str) or not tid:
            continue
        if (
            rec.get("receptor_policy") == "hybrid_c_track1_verbatim"
            or rec.get("mode") in _LOCKED_TELEMETRY_MODES
        ):
            locked.add(tid)
    return frozenset(locked)
