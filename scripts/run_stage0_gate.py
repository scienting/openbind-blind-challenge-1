# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Opt-in CLI runner for GATE-001 Stage-0 audit (RUN-20261216-6006, TASK-08).

Executes real cryptographic archive verification (including all 6 co-fold chunk tarballs from
``results/cofold_chunks/SHA256SUMS.txt``), canonical ``submission.telemetry.json`` Locked-124
extraction & optional hash verification, strict CLI budget-cap enforcement, and fail-closed
``GO`` / ``PIVOT`` / ``KILL`` routing. Never fabricates passing Stage-0 metrics: unless an
empirical ``--metrics-json`` from executed Stage-0 benchmarks is provided and verified,
unmeasured audit predicates stay strictly fail-closed (routing to ``KILL_BOTH_HOLD_S10``).
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from scienting.openbind1.stage0_audit import (
    Hyp001SanityMetrics,
    Stage0AuditError,
    Stage0GateMetrics,
    extract_locked_target_ids_from_telemetry,
    route_stage0_gate,
    verify_archive_manifest,
    verify_locked124_immutability,
)
from scienting.openbind1.stage0_audit.types import (
    STAGE0_MAX_MINUTES,
    STAGE0_MAX_SCRATCH_GB,
    STAGE0_MAX_VRAM_GB,
)

EXPECTED_LOCKED_COUNT: int = 124


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        msg = f"Stage-0 gate config not found: {path}"
        raise FileNotFoundError(msg)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Invalid Stage-0 gate YAML config in {path}"
        raise ValueError(msg)
    return data


def _count_locked_targets(telemetry_path: Path) -> int:
    """Return count of canonical Track-1 locked/reverted targets from submission telemetry."""
    if not telemetry_path.is_file():
        return 0
    return len(extract_locked_target_ids_from_telemetry(telemetry_path))


def _verify_baseline_locked_member_presence(
    baseline_zip: Path,
    locked_target_ids: frozenset[str],
) -> tuple[int, list[str]]:
    """Verify all locked target PDB members exist and are non-empty inside ``baseline_zip``."""
    if not locked_target_ids:
        msg = "locked_target_ids must be non-empty for Locked-124 presence verification"
        raise Stage0AuditError(msg)
    if not baseline_zip.is_file():
        return len(locked_target_ids), sorted(locked_target_ids)
    missing_or_empty: list[str] = []
    with zipfile.ZipFile(baseline_zip, "r") as zf:
        members_by_stem = {
            Path(info.filename).stem: info
            for info in zf.infolist()
            if not info.filename.endswith("/")
        }
        for tid in sorted(locked_target_ids):
            info = members_by_stem.get(tid)
            if info is None or info.file_size <= 0 or len(zf.read(info.filename)) == 0:
                missing_or_empty.append(tid)
    return len(missing_or_empty), missing_or_empty


def _load_cofold_chunk_specs(paths_cfg: dict[str, Any]) -> dict[str, tuple[Path, str | None]]:
    """Resolve the 6 chunk tarballs + SHA-256 hashes from SHA256SUMS.txt (or explicit tar)."""
    specs: dict[str, tuple[Path, str | None]] = {}
    sums_raw = paths_cfg.get("cofold_chunks_sha256sums")
    if sums_raw:
        sums_path = Path(str(sums_raw))
        if not sums_path.is_file():
            specs["cofold_chunks_sha256sums"] = (sums_path, None)
            return specs
        base_dir = sums_path.parent
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            digest, rel_path = parts[0], parts[-1]
            if rel_path.endswith(".tar.gz"):
                specs[f"cofold_chunk:{Path(rel_path).name}"] = (base_dir / rel_path, digest)
        if not specs:
            specs["cofold_chunks_sha256sums"] = (sums_path, None)
        return specs
    if "raw_cofold_tar" in paths_cfg:
        specs["raw_cofold_tar"] = (Path(str(paths_cfg["raw_cofold_tar"])), None)
    return specs


def _fail_closed_unexecuted_metrics(
    *,
    elapsed_min: float,
    archive_pass_rate: float,
    locked_mismatches: int,
) -> Stage0GateMetrics:
    """Return strictly fail-closed metrics when full Stage-0 benchmarks were not executed."""
    return Stage0GateMetrics(
        stage0_wall_clock_minutes=round(elapsed_min, 6),
        stage0_peak_vram_gb=0.0,
        stage0_peak_scratch_gb=0.0,
        stage0_total_posebusters_evals=0,
        archive_integrity_sha256_pass_rate=archive_pass_rate,
        defect_closure_unit_tests_passed=0,
        official_metric_parity_check_failures=1,
        official_metric_sidechain_symmetry_max_drift=1.0,
        resonance_automorphism_serial_order_flip_count=1,
        p1_vs_p24_mcs_bit_mismatch_count=1,
        holo154_hpd_geom_native_fpr=1.0,
        unseen17_native_hpd_geom_fp_count=17,
        unseen17_hyp005_flagged_geom_count=0,
        unseen17_hyp005_official_composite_regressions=1,
        unseen17_hyp005_net_official_composite_gain=0,
        u276_f_flag_pb0_count=0,
        u276_f_flag_geom_count=0,
        u276_f_flag_full_count=0,
        u276_type2_mcs_flip_raw_count=0,
        soaked73_type2_drift_raw_count=0,
        locked124_sha256_mismatch_count=locked_mismatches,
        hyp001=Hyp001SanityMetrics(
            median_cofold_strain_offset_kcal_mol=9.72,
            native_cofold_false_reject_rate=1.0,
            unseen17_overall_spearman_rho=0.0,
            unseen17_charged_spearman_rho=0.0,
            paired_receptor_distortion_override_rate=1.0,
            unseen17_loocv_regressions=1,
            unseen17_frozen_tau3_net_gain=0,
            unseen17_loocv_net_gain=0,
            unseen17_mcs_net_gain=0,
            unseen17_soak_net_degradation=0,
        ),
    )


def _load_measured_metrics(
    metrics_json: Path,
    *,
    elapsed_min: float,
    archive_pass_rate: float,
    locked_mismatches: int,
) -> Stage0GateMetrics:
    """Hydrate Stage0GateMetrics from an empirical Stage-0 benchmark JSON (override live checks)."""
    if not metrics_json.is_file():
        msg = f"Empirical Stage-0 metrics JSON not found: {metrics_json}"
        raise FileNotFoundError(msg)
    raw = json.loads(metrics_json.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("hyp001"), dict):
        msg = f"Invalid empirical Stage-0 metrics JSON schema in {metrics_json}"
        raise Stage0AuditError(msg)
    h1 = raw["hyp001"]
    return Stage0GateMetrics(
        stage0_wall_clock_minutes=max(float(raw["stage0_wall_clock_minutes"]), elapsed_min),
        stage0_peak_vram_gb=float(raw["stage0_peak_vram_gb"]),
        stage0_peak_scratch_gb=float(raw["stage0_peak_scratch_gb"]),
        stage0_total_posebusters_evals=int(raw["stage0_total_posebusters_evals"]),
        archive_integrity_sha256_pass_rate=min(
            float(raw.get("archive_integrity_sha256_pass_rate", 1.0)), archive_pass_rate
        ),
        defect_closure_unit_tests_passed=int(raw["defect_closure_unit_tests_passed"]),
        official_metric_parity_check_failures=int(raw["official_metric_parity_check_failures"]),
        official_metric_sidechain_symmetry_max_drift=float(
            raw["official_metric_sidechain_symmetry_max_drift"]
        ),
        resonance_automorphism_serial_order_flip_count=int(
            raw["resonance_automorphism_serial_order_flip_count"]
        ),
        p1_vs_p24_mcs_bit_mismatch_count=int(raw["p1_vs_p24_mcs_bit_mismatch_count"]),
        holo154_hpd_geom_native_fpr=float(raw["holo154_hpd_geom_native_fpr"]),
        unseen17_native_hpd_geom_fp_count=int(raw["unseen17_native_hpd_geom_fp_count"]),
        unseen17_hyp005_flagged_geom_count=int(raw["unseen17_hyp005_flagged_geom_count"]),
        unseen17_hyp005_official_composite_regressions=int(
            raw["unseen17_hyp005_official_composite_regressions"]
        ),
        unseen17_hyp005_net_official_composite_gain=int(
            raw["unseen17_hyp005_net_official_composite_gain"]
        ),
        u276_f_flag_pb0_count=int(raw["u276_f_flag_pb0_count"]),
        u276_f_flag_geom_count=int(raw["u276_f_flag_geom_count"]),
        u276_f_flag_full_count=int(raw["u276_f_flag_full_count"]),
        u276_type2_mcs_flip_raw_count=int(raw["u276_type2_mcs_flip_raw_count"]),
        soaked73_type2_drift_raw_count=int(raw["soaked73_type2_drift_raw_count"]),
        locked124_sha256_mismatch_count=max(
            int(raw.get("locked124_sha256_mismatch_count", 0)), locked_mismatches
        ),
        hyp001=Hyp001SanityMetrics(
            median_cofold_strain_offset_kcal_mol=float(h1["median_cofold_strain_offset_kcal_mol"]),
            native_cofold_false_reject_rate=float(h1["native_cofold_false_reject_rate"]),
            unseen17_overall_spearman_rho=float(h1["unseen17_overall_spearman_rho"]),
            unseen17_charged_spearman_rho=float(h1["unseen17_charged_spearman_rho"]),
            paired_receptor_distortion_override_rate=float(
                h1["paired_receptor_distortion_override_rate"]
            ),
            unseen17_loocv_regressions=int(h1["unseen17_loocv_regressions"]),
            unseen17_frozen_tau3_net_gain=int(h1["unseen17_frozen_tau3_net_gain"]),
            unseen17_loocv_net_gain=int(h1["unseen17_loocv_net_gain"]),
            unseen17_mcs_net_gain=int(h1["unseen17_mcs_net_gain"]),
            unseen17_soak_net_degradation=int(h1["unseen17_soak_net_degradation"]),
        ),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Stage-0 GATE-001 execution."""
    parser = argparse.ArgumentParser(description="Execute opt-in Stage-0 GATE-001 audit.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/stage0_gate.yaml"),
        help="Path to Stage-0 gate YAML configuration.",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Optional measured Stage-0 benchmark JSON; if omitted, unexecuted audits fail closed.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Override output path for stage0_verdict.json.",
    )
    parser.add_argument(
        "--strict-budget-min",
        type=float,
        default=None,
        help=(
            "Hard Stage-0 wall-clock ceiling in minutes "
            "(defaults to config budget.max_wall_clock_minutes or 36.0)."
        ),
    )
    parser.add_argument(
        "--max-vram-gb",
        type=float,
        default=None,
        help="Hard Stage-0 VRAM cap in GB (defaults to config budget.max_vram_gb or 0.0).",
    )
    parser.add_argument(
        "--max-scratch-gb",
        type=float,
        default=None,
        help="Hard Stage-0 scratch cap in GB (defaults to config budget.max_scratch_gb or 0.50).",
    )
    parser.add_argument(
        "--verify-locked-sha256",
        action="store_true",
        help=(
            "Require exact 124 locked targets in telemetry; pairwise SHA-256 verify against "
            "--candidate-zip when supplied, else check non-empty member presence in baseline ZIP."
        ),
    )
    parser.add_argument(
        "--candidate-zip",
        type=Path,
        default=None,
        help=(
            "Optional candidate submission ZIP to pairwise SHA-256 compare against baseline ZIP "
            "across the 124 locked targets (never compares baseline_zip against itself)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run deterministic fail-closed Stage-0 verification and emit ``stage0_verdict.json``."""
    t0 = time.monotonic()
    args = parse_args(argv)
    cfg = _load_config(args.config)
    paths_cfg = cfg["paths"]
    budget_cfg = cfg.get("budget") or {}
    if not isinstance(budget_cfg, dict):
        msg = f"Invalid Stage-0 gate YAML 'budget' mapping in {args.config}"
        raise ValueError(msg)
    max_wall_clock_minutes = (
        args.strict_budget_min
        if args.strict_budget_min is not None
        else float(budget_cfg.get("max_wall_clock_minutes", STAGE0_MAX_MINUTES))
    )
    max_vram_gb = (
        args.max_vram_gb
        if args.max_vram_gb is not None
        else float(budget_cfg.get("max_vram_gb", STAGE0_MAX_VRAM_GB))
    )
    max_scratch_gb = (
        args.max_scratch_gb
        if args.max_scratch_gb is not None
        else float(budget_cfg.get("max_scratch_gb", STAGE0_MAX_SCRATCH_GB))
    )

    archive_specs: dict[str, tuple[Path, str | None]] = {
        "baseline_submission_zip": (
            Path(paths_cfg["baseline_submission_zip"]),
            str(paths_cfg.get("baseline_submission_sha256") or "") or None,
        ),
        "s8_backup_zip": (Path(paths_cfg["s8_backup_zip"]), None),
        "holo_catalog_csv": (Path(paths_cfg["holo_catalog_csv"]), None),
        "symmetry_wall_pdb": (Path(paths_cfg["symmetry_wall_pdb"]), None),
    }
    archive_specs.update(_load_cofold_chunk_specs(paths_cfg))
    archive_results, archive_pass_rate = verify_archive_manifest(archive_specs)

    unseen17_dir = Path(paths_cfg["unseen17_dir"])
    unseen17_present = unseen17_dir.is_dir() and any(unseen17_dir.iterdir())
    if not unseen17_present:
        archive_pass_rate = min(archive_pass_rate, 0.8)

    telemetry_path = Path(paths_cfg["submission_telemetry_json"])
    locked_ids = (
        extract_locked_target_ids_from_telemetry(telemetry_path)
        if telemetry_path.is_file()
        else frozenset()
    )
    locked_detected = len(locked_ids)

    locked_mismatches = 0
    locked_check_mode = "not_requested"
    if args.verify_locked_sha256:
        baseline_zip = Path(paths_cfg["baseline_submission_zip"])
        if args.candidate_zip is not None:
            locked_check_mode = "pairwise_sha256"
            if (
                locked_detected != EXPECTED_LOCKED_COUNT
                or not baseline_zip.is_file()
                or not args.candidate_zip.is_file()
            ):
                locked_mismatches = EXPECTED_LOCKED_COUNT
            elif baseline_zip.resolve() == args.candidate_zip.resolve():
                msg = (
                    "--candidate-zip must not resolve to the same archive as "
                    f"baseline_submission_zip ({baseline_zip}); omit --candidate-zip "
                    "for baseline member-presence verification."
                )
                raise Stage0AuditError(msg)
            else:
                locked_mismatches, _ = verify_locked124_immutability(
                    baseline_zip, args.candidate_zip, locked_ids
                )
        else:
            locked_check_mode = "baseline_member_presence_only"
            if locked_detected != EXPECTED_LOCKED_COUNT or not baseline_zip.is_file():
                locked_mismatches = EXPECTED_LOCKED_COUNT
            else:
                locked_mismatches, _ = _verify_baseline_locked_member_presence(
                    baseline_zip, locked_ids
                )

    elapsed_min = max((time.monotonic() - t0) / 60.0, 1.0e-6)
    empirical_metrics_loaded = args.metrics_json is not None
    if args.metrics_json is not None:
        metrics = _load_measured_metrics(
            args.metrics_json,
            elapsed_min=elapsed_min,
            archive_pass_rate=archive_pass_rate,
            locked_mismatches=locked_mismatches,
        )
    else:
        metrics = _fail_closed_unexecuted_metrics(
            elapsed_min=elapsed_min,
            archive_pass_rate=archive_pass_rate,
            locked_mismatches=locked_mismatches,
        )

    verdict = route_stage0_gate(
        metrics,
        max_wall_clock_minutes=max_wall_clock_minutes,
        max_vram_gb=max_vram_gb,
        max_scratch_gb=max_scratch_gb,
    )

    out_path = args.out if args.out is not None else Path(paths_cfg["out_verdict_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.1.0",
        "run_id": cfg.get("run_id", "RUN-20261216-6006"),
        "gate_id": cfg.get("gate_id", "GATE-001"),
        "empirical_metrics_loaded": empirical_metrics_loaded,
        "budget_caps": {
            "max_wall_clock_minutes": max_wall_clock_minutes,
            "max_vram_gb": max_vram_gb,
            "max_scratch_gb": max_scratch_gb,
        },
        "verify_locked_sha256_requested": bool(args.verify_locked_sha256),
        "locked_check_mode": locked_check_mode,
        "candidate_zip": str(args.candidate_zip) if args.candidate_zip is not None else None,
        "locked_targets_detected_in_telemetry": locked_detected,
        "locked124_sha256_mismatch_count": locked_mismatches,
        "unseen17_present": unseen17_present,
        "archive_checks": [asdict(r) for r in archive_results],
        "verdict": {
            "route": verdict.route.value,
            "allow_hpd_geom_blind_edits": verdict.allow_hpd_geom_blind_edits,
            "allow_pb0_blind_edits": verdict.allow_pb0_blind_edits,
            "hyp005_unvalidated_hpd_geom_edit_count": (
                verdict.hyp005_unvalidated_hpd_geom_edit_count
            ),
            "hyp001_def101_to_103_ok": verdict.hyp001_def101_to_103_ok,
            "failed_go_predicates": list(verdict.failed_go_predicates),
            "triggered_pivot_predicates": list(verdict.triggered_pivot_predicates),
            "triggered_kill_predicates": list(verdict.triggered_kill_predicates),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_verdict_json": str(out_path), "route": verdict.route.value}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
