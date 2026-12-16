# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TASK-07 unit tests closing DEF-501, DEF-112, and DEF-101..103 (non-vacuous GATE-001 router)."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from scienting.openbind1.stage0_audit import (
    DefectSeverityRank,
    GateRoute,
    Hyp001SanityMetrics,
    Stage0AuditError,
    Stage0GateMetrics,
    SwapDecision,
    extract_locked_target_ids_from_telemetry,
    route_stage0_gate,
    select_top_k_swaps,
    sha256_file,
    verify_locked124_immutability,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _baseline_go_metrics() -> Stage0GateMetrics:
    return Stage0GateMetrics(
        stage0_wall_clock_minutes=24.0,
        stage0_peak_vram_gb=0.0,
        stage0_peak_scratch_gb=0.35,
        stage0_total_posebusters_evals=1200,
        archive_integrity_sha256_pass_rate=1.0,
        defect_closure_unit_tests_passed=8,
        official_metric_parity_check_failures=0,
        official_metric_sidechain_symmetry_max_drift=0.0,
        resonance_automorphism_serial_order_flip_count=0,
        p1_vs_p24_mcs_bit_mismatch_count=0,
        holo154_hpd_geom_native_fpr=1.0 / 154.0,
        unseen17_native_hpd_geom_fp_count=0,
        unseen17_hyp005_flagged_geom_count=0,
        unseen17_hyp005_official_composite_regressions=0,
        unseen17_hyp005_net_official_composite_gain=0,
        u276_f_flag_pb0_count=0,
        u276_f_flag_geom_count=10,
        u276_f_flag_full_count=10,
        u276_type2_mcs_flip_raw_count=4,
        soaked73_type2_drift_raw_count=3,
        locked124_sha256_mismatch_count=0,
        hyp001=Hyp001SanityMetrics(
            median_cofold_strain_offset_kcal_mol=6.5,
            native_cofold_false_reject_rate=0.30,
            unseen17_overall_spearman_rho=0.22,
            unseen17_charged_spearman_rho=0.10,
            paired_receptor_distortion_override_rate=0.25,
            unseen17_loocv_regressions=2,
            unseen17_frozen_tau3_net_gain=0,
            unseen17_loocv_net_gain=-1,
            unseen17_mcs_net_gain=0,
            unseen17_soak_net_degradation=0,
        ),
    )


def test_zero_unseen17_flags_blocks_hpd_geom_edits() -> None:
    """Verify DEF-501: |F_flag_geom(unseen17)|==0 strictly blocks HPD_geom-only blind overwrites."""
    m = _baseline_go_metrics()
    verdict = route_stage0_gate(m, proposed_hpd_geom_blind_swaps=10, proposed_pb0_blind_swaps=0)
    assert verdict.route == GateRoute.GO_HYP005_HOLD_S10
    assert verdict.allow_hpd_geom_blind_edits is False
    assert verdict.hyp005_unvalidated_hpd_geom_edit_count == 0

    # Non-vacuous unseen17 flags (>=1) with >= +1/17 gain and 0 regressions unlock Branch B.
    m_val = replace(
        m,
        unseen17_hyp005_flagged_geom_count=2,
        unseen17_hyp005_net_official_composite_gain=1,
    )
    verdict_val = route_stage0_gate(
        m_val, proposed_hpd_geom_blind_swaps=10, proposed_pb0_blind_swaps=0
    )
    assert verdict_val.route == GateRoute.GO_HYP005_SURGICAL_SWAP
    assert verdict_val.allow_hpd_geom_blind_edits is True


def test_pb0_deterministic_floor_only() -> None:
    """Verify DEF-501/504: PB==0 repairs proceed even when unseen17 HPD_geom flags == 0."""
    m = replace(_baseline_go_metrics(), u276_f_flag_pb0_count=2, u276_f_flag_full_count=12)
    verdict = route_stage0_gate(m, proposed_hpd_geom_blind_swaps=10, proposed_pb0_blind_swaps=2)
    assert verdict.route == GateRoute.GO_HYP005_SURGICAL_SWAP
    assert verdict.allow_pb0_blind_edits is True
    assert verdict.allow_hpd_geom_blind_edits is False

    decisions = [
        SwapDecision("t_pb0", DefectSeverityRank.PB_FAIL, 0.3, "c1", 4, 4, 8, 0.9, 0.8),
        SwapDecision("t_blpr", DefectSeverityRank.BLPR_TYR130, 0.2, "c2", 4, 4, 8, 0.9, 0.8),
    ]
    selected = select_top_k_swaps(
        decisions,
        allow_hpd_geom=verdict.allow_hpd_geom_blind_edits,
        allow_pb0=verdict.allow_pb0_blind_edits,
    )
    assert [d.target_id for d in selected] == ["t_pb0"]


def test_def101_to_103_blocks_pivot() -> None:
    """Verify DEF-101..103: failing any fatal sanity bound blocks PIVOT despite raw counts."""
    clean_hyp001 = Hyp001SanityMetrics(
        median_cofold_strain_offset_kcal_mol=1.5,
        native_cofold_false_reject_rate=0.05,
        unseen17_overall_spearman_rho=0.48,
        unseen17_charged_spearman_rho=0.35,
        paired_receptor_distortion_override_rate=0.05,
        unseen17_loocv_regressions=0,
        unseen17_frozen_tau3_net_gain=3,
        unseen17_loocv_net_gain=3,
        unseen17_mcs_net_gain=3,
        unseen17_soak_net_degradation=0,
    )
    base_pivot = replace(
        _baseline_go_metrics(),
        u276_type2_mcs_flip_raw_count=18,
        hyp001=clean_hyp001,
    )
    v_pivot = route_stage0_gate(base_pivot)
    assert v_pivot.hyp001_def101_to_103_ok is True
    assert v_pivot.route == GateRoute.PIVOT_HYP001

    # Break DEF-103 (strain offset > 3.0 kcal/mol) -> PIVOT MUST be blocked.
    v_def103 = route_stage0_gate(
        replace(
            base_pivot,
            hyp001=replace(clean_hyp001, median_cofold_strain_offset_kcal_mol=4.2),
        )
    )
    assert v_def103.hyp001_def101_to_103_ok is False
    assert v_def103.route == GateRoute.GO_HYP005_HOLD_S10

    # Break DEF-102 (charged Spearman rho < 0.25) -> PIVOT MUST be blocked.
    v_def102 = route_stage0_gate(
        replace(
            base_pivot,
            hyp001=replace(clean_hyp001, unseen17_charged_spearman_rho=0.10),
        )
    )
    assert v_def102.hyp001_def101_to_103_ok is False
    assert v_def102.route == GateRoute.GO_HYP005_HOLD_S10

    # Break DEF-101 (receptor distortion > 0.10) -> PIVOT MUST be blocked.
    v_def101 = route_stage0_gate(
        replace(
            base_pivot,
            hyp001=replace(clean_hyp001, paired_receptor_distortion_override_rate=0.20),
        )
    )
    assert v_def101.hyp001_def101_to_103_ok is False
    assert v_def101.route == GateRoute.GO_HYP005_HOLD_S10


def test_go_pivot_kill_mutual_exclusivity() -> None:
    """Verify KILL strictly overrides PIVOT and GO on budget, archive, or Locked-124 breach."""
    m_kill_archive = replace(_baseline_go_metrics(), archive_integrity_sha256_pass_rate=0.8)
    assert route_stage0_gate(m_kill_archive).route == GateRoute.KILL_BOTH_HOLD_S10

    m_kill_locked = replace(_baseline_go_metrics(), locked124_sha256_mismatch_count=1)
    assert route_stage0_gate(m_kill_locked).route == GateRoute.KILL_BOTH_HOLD_S10

    m_kill_time = replace(_baseline_go_metrics(), stage0_wall_clock_minutes=38.0)
    assert route_stage0_gate(m_kill_time).route == GateRoute.KILL_BOTH_HOLD_S10


def test_overlapping_fflag_union_and_empty_locked_guard_rev008_rev019(tmp_path: Path) -> None:
    """CIVER REV-008/019: overlapping F_flag uses exact union <= 40; empty locked set fails."""
    m_overlap = replace(
        _baseline_go_metrics(),
        u276_f_flag_pb0_count=25,
        u276_f_flag_geom_count=25,
        u276_f_flag_full_count=25,
    )
    assert route_stage0_gate(m_overlap).route == GateRoute.GO_HYP005_HOLD_S10

    m_impossible = replace(
        _baseline_go_metrics(),
        u276_f_flag_pb0_count=25,
        u276_f_flag_geom_count=25,
        u276_f_flag_full_count=20,
    )
    with pytest.raises(Stage0AuditError, match="set-union"):
        route_stage0_gate(m_impossible)

    dummy_zip = tmp_path / "dummy.zip"
    with zipfile.ZipFile(dummy_zip, "w") as zf:
        zf.writestr("t1.pdb", "END\n")
    with pytest.raises(Stage0AuditError, match="non-empty"):
        verify_locked124_immutability(dummy_zip, dummy_zip, frozenset())


def test_cli_fail_closed_telemetry_124_and_packaging_guards_rev001_rev002(tmp_path: Path) -> None:
    """CIVER REV-001/002: CLI never fabricates GO, parses 124 locked IDs, blocks empty PB-400."""
    tel_path = REPO_ROOT / "results/releases/submission.telemetry.json"
    if tel_path.is_file():
        assert len(extract_locked_target_ids_from_telemetry(tel_path)) == 124

    # REV-001 PoC: dummy files + non-empty unseen17 + --strict-budget-min 0.0 MUST fail closed.
    base_zip = tmp_path / "base.zip"
    with zipfile.ZipFile(base_zip, "w") as zf:
        for i in range(1, 401):
            zf.writestr(f"target_{i:03d}.pdb", b"")
    dummy_csv = tmp_path / "cat.csv"
    dummy_csv.write_text("pdb_id\n7H2O\n", encoding="utf-8")
    dummy_pdb = tmp_path / "wall.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")
    unseen_dir = tmp_path / "unseen17"
    unseen_dir.mkdir()
    (unseen_dir / "dummy").write_text("x", encoding="utf-8")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_id": "TEST",
                "gate_id": "GATE-001",
                "paths": {
                    "baseline_submission_zip": str(base_zip),
                    "baseline_submission_sha256": sha256_file(base_zip),
                    "s8_backup_zip": str(base_zip),
                    "raw_cofold_tar": str(base_zip),
                    "holo_catalog_csv": str(dummy_csv),
                    "symmetry_wall_pdb": str(dummy_pdb),
                    "submission_telemetry_json": str(tel_path),
                    "unseen17_dir": str(unseen_dir),
                    "out_verdict_json": str(tmp_path / "verdict.json"),
                },
            }
        ),
        encoding="utf-8",
    )
    out_verdict = tmp_path / "verdict.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_stage0_gate.py"),
            "--config",
            str(cfg_path),
            "--out",
            str(out_verdict),
            "--strict-budget-min",
            "0.0",
            "--verify-locked-sha256",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    v_doc = json.loads(out_verdict.read_text(encoding="utf-8"))
    assert v_doc["verdict"]["route"] == "KILL_BOTH_HOLD_S10"
    assert v_doc["empirical_metrics_loaded"] is False
    assert v_doc["verdict"]["triggered_kill_predicates"]

    # REV-002 PoC: 400 zero-byte entries MUST fail BOTH --assert-locked-124 and --assert-pb-400.
    hold_verdict = tmp_path / "hold.json"
    hold_verdict.write_text(json.dumps({"verdict": {"route": "GO_HYP005_HOLD_S10"}}))
    for flag in ("--assert-locked-124", "--assert-pb-400"):
        pkg = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/package_and_verify_submission.py"),
                "--verdict",
                str(hold_verdict),
                "--baseline",
                str(base_zip),
                "--out-zip",
                str(tmp_path / "out.zip"),
                flag,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert pkg.returncode != 0
        assert "Stage0AuditError" in pkg.stderr
