# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Compact JSON summary builders for OpenBind Blind Challenge 1 post-mortem reports."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from scienting.openbind1.postmortem.metrics import wilson_ci95
from scienting.openbind1.postmortem.types import SCHEMA_VERSION


def _col_np(df: pl.DataFrame, col: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Extract finite float64 values from a Polars column as a 1D NumPy array."""
    arr = np.asarray(df[col].cast(pl.Float64).drop_nulls().to_numpy(), dtype=np.float64)
    return arr[np.isfinite(arr)]


def _sanitize_value(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/inf) into None for strict JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_value(v) for v in obj]
    return obj


def _sanitize_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Sanitize a top-level summary dictionary recursively for strict JSON output."""
    return {str(k): _sanitize_value(v) for k, v in payload.items()}


def _select_rows(df: pl.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    """Convert selected Polars columns into plain dictionaries."""
    return [dict(r) for r in df.select(cols).iter_rows(named=True)]


def _build_headline_block(df: pl.DataFrame) -> dict[str, Any]:
    """Compute headline accuracy, Wilson 95% CIs, calibration gap, and geometry summaries."""
    out: dict[str, Any] = {}
    for label, sub in (
        ("all_400", df),
        ("Track-1", df.filter(pl.col("track") == "Track-1")),
        ("Track-2", df.filter(pl.col("track") == "Track-2")),
    ):
        n = sub.height
        k_off = int(sub["pass_official"].cast(pl.Int64).sum())
        k_tri = int(sub["pass_triage_2p0"].cast(pl.Int64).sum())
        bisy = _col_np(sub, "bisy_rmsd_a")
        pli = _col_np(sub, "lddt_pli")
        lp = _col_np(sub, "lddt_lp")
        phat = _col_np(sub, "P_hat_fail")
        p_hat_mean = float(np.mean(phat)) if phat.size else math.nan
        out[label] = {
            "n": n,
            "official_1p5_hits": k_off,
            "official_1p5_rate": k_off / float(n),
            "official_1p5_wilson95": list(wilson_ci95(k_off, n)),
            "triage_2p0_hits": k_tri,
            "triage_2p0_rate": k_tri / float(n),
            "triage_2p0_wilson95": list(wilson_ci95(k_tri, n)),
            "expected_triage_2p0_pass_rate": 1.0 - p_hat_mean,
            "calibration_gap_2p0_pp": 100.0 * (p_hat_mean - (1.0 - k_tri / float(n))),
            "bisy_mean": float(np.mean(bisy)),
            "bisy_median": float(np.median(bisy)),
            "pli_mean": float(np.mean(pli)),
            "pli_median": float(np.median(pli)),
            "lp_mean": float(np.mean(lp)),
            "lp_median": float(np.median(lp)),
        }
    return out


def _group_counts(df: pl.DataFrame, col: str) -> dict[str, int]:
    """Return deterministically tie-broken descending frequency counts for a categorical column."""
    return {
        str(r[col]): int(r["len"])
        for r in df.group_by(col)
        .len()
        .sort(["len", col], descending=[True, False])
        .iter_rows(named=True)
    }


def _min_med_max(df: pl.DataFrame, col: str) -> list[float]:
    """Return ``[min, median, max]`` for finite float values in ``col``."""
    arr = _col_np(df, col)
    if arr.size == 0:
        return [math.nan, math.nan, math.nan]
    return [float(np.min(arr)), float(np.median(arr)), float(np.max(arr))]


def build_postmortem_summary(
    *,
    input_digests: dict[str, Any],
    parity: dict[str, Any],
    df_per_target: pl.DataFrame,
    df_crystals: pl.DataFrame,
    df_cal: pl.DataFrame,
    cal_summary: dict[str, Any],
    df_rc: pl.DataFrame,
    df_strat: pl.DataFrame,
    df_lb: pl.DataFrame,
    lb_summary: dict[str, Any],
    df_cf: pl.DataFrame | None = None,
    cf_summary: dict[str, Any] | None = None,
    df_pool: pl.DataFrame | None = None,
    pool_summary: dict[str, Any] | None = None,
    df_patches: pl.DataFrame | None = None,
    patches_summary: dict[str, Any] | None = None,
    df_a5: pl.DataFrame | None = None,
    a5_summary: dict[str, Any] | None = None,
    df_int: pl.DataFrame | None = None,
    int_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact machine-readable summary JSON across all post-mortem outputs."""
    phat_strata = ["all_400", "Track-1", "Track-2", "Track-2_excl_chiral_rebuilt_artifact"]
    phat_cols = [
        "threshold",
        "stratum",
        "n",
        "n_fail",
        "fail_rate",
        "auroc",
        "auroc_ci95_lo",
        "auroc_ci95_hi",
        "perm_p_auroc",
        "auprc",
        "brier",
        "bss",
        "logloss",
        "ece_uniform",
        "ece_adaptive",
        "cal_gap",
        "cal_intercept",
        "cal_slope",
        "spearman_bisy",
        "spearman_pli",
    ]
    phat_headline = _select_rows(
        df_cal.filter((pl.col("predictor") == "P_hat_fail") & pl.col("stratum").is_in(phat_strata)),
        phat_cols,
    )
    aurc_cols = ["threshold", "subset", "predictor", "n_total", "aurc", "e_aurc"]
    aurc_summary = _select_rows(
        df_rc.select(aurc_cols)
        .unique()
        .sort(["threshold", "subset", "e_aurc", "aurc", "predictor"]),
        aurc_cols,
    )
    stereo_cols = [
        "target_id",
        "track",
        "selected_engine",
        "crystal_stereo_mismatch_type",
        "input_cip_str",
        "crystal_cip_str",
        "bisy_rmsd_a",
        "lddt_pli",
        "pass_official",
        "P_hat_fail",
        "triage_tier",
    ]
    stereo_rows = _select_rows(
        df_per_target.filter(~pl.col("crystal_matches_input_stereo")).sort("target_id"),
        stereo_cols,
    )
    patch_cols = [
        "target_id",
        "surgical_patch_rule",
        "selected_engine",
        "receptor_policy",
        "bisy_rmsd_a",
        "lddt_pli",
        "lddt_lp",
        "pass_official",
        "P_hat_fail",
    ]
    patch_rows = _select_rows(
        df_per_target.filter(pl.col("was_surgically_patched")).sort("target_id"),
        patch_cols,
    )
    case_cols = [
        "target_id",
        "track",
        "selected_engine",
        "triage_tier",
        "P_hat_fail",
        "BiSyRMSD_hat",
        "bisy_rmsd_a",
        "lddt_pli",
        "lddt_lp",
        "failure_category_official",
        "primary_risk_driver",
    ]
    overconf = _select_rows(
        df_per_target.filter(pl.col("fail_official"))
        .sort(["P_hat_fail", "bisy_rmsd_a", "target_id"], descending=[False, True, False])
        .head(10),
        case_cols,
    )
    pessimistic = _select_rows(
        df_per_target.filter(pl.col("pass_official"))
        .sort(["P_hat_fail", "bisy_rmsd_a", "target_id"], descending=[True, False, False])
        .head(10),
        case_cols,
    )
    crys_summary = {
        "n_crystals": df_crystals.height,
        "n_p4322": int(df_crystals["is_p4322"].cast(pl.Int64).sum()),
        "resolution_min_median_max_a": _min_med_max(df_crystals, "resolution_angstrom"),
        "r_free_min_median_max": _min_med_max(df_crystals, "r_free"),
        "n_with_modeled_dmso": int(df_crystals["has_modeled_dmso"].cast(pl.Int64).sum()),
        "n_lig_altloc": int(df_crystals["lig_has_altloc"].cast(pl.Int64).sum()),
        "n_symmate_lt_4a": int(df_crystals["exp_has_symmate_contact_lt_4a"].cast(pl.Int64).sum()),
        "n_symmate_lt_3a": int(df_crystals["exp_has_symmate_contact_lt_3a"].cast(pl.Int64).sum()),
        "quadrant_counts": _group_counts(df_crystals, "exp_quadrant"),
    }
    artifacts: dict[str, list[int]] = {
        "postmortem_per_target.parquet": [df_per_target.height, df_per_target.width],
        "postmortem_unblinded_crystals.parquet": [df_crystals.height, df_crystals.width],
        "postmortem_confidence_calibration.parquet": [df_cal.height, df_cal.width],
        "postmortem_risk_coverage.parquet": [df_rc.height, df_rc.width],
        "postmortem_stratified_breakdown.parquet": [df_strat.height, df_strat.width],
        "postmortem_leaderboard.parquet": [df_lb.height, df_lb.width],
    }
    if df_cf is not None:
        artifacts["postmortem_physics_vs_cofold.parquet"] = [df_cf.height, df_cf.width]
    if df_pool is not None:
        artifacts["postmortem_cofold_pool_oracle.parquet"] = [df_pool.height, df_pool.width]
    if df_patches is not None:
        artifacts["postmortem_surgical_patches.parquet"] = [df_patches.height, df_patches.width]
    if df_a5 is not None:
        artifacts["postmortem_a5_merges.parquet"] = [df_a5.height, df_a5.width]
    if df_int is not None:
        artifacts["postmortem_interaction_recovery.parquet"] = [df_int.height, df_int.width]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_digests": input_digests,
        "scorer_parity": parity,
        "headline_performance": _build_headline_block(df_per_target),
        "crystal_stereo_discrepancies": stereo_rows,
        "surgical_patches_outcome": patch_rows,
        "confidence_calibration": {
            "p_hat_fail_headline": phat_headline,
            "pi_diagnostics": cal_summary["pi_diagnostics"],
            "flag_validation": cal_summary["flag_validation"],
            "head_to_head_delta_auroc": cal_summary["head_to_head_delta_auroc"],
            "triage_tier_trend": cal_summary["triage_tier_trend"],
            "aurc_ranking": aurc_summary,
        },
        "pocket_prior_validation": cal_summary["pocket_prior_validation"],
        "failure_taxonomy": {
            "official_1p5": _group_counts(df_per_target, "failure_category_official"),
            "triage_2p0": _group_counts(df_per_target, "failure_category_triage_2p0"),
        },
        "top_overconfident_misses": overconf,
        "top_pessimistic_surprises": pessimistic,
        "unblinded_crystals_summary": crys_summary,
        "leaderboard_summary": lb_summary,
        "output_artifacts": artifacts,
    }
    if cf_summary is not None:
        payload["physics_vs_cofold_counterfactual"] = cf_summary
    if pool_summary is not None:
        payload["cofold_pool_oracle"] = pool_summary
    if patches_summary is not None:
        payload["surgical_patches_before_after"] = patches_summary
    if a5_summary is not None:
        payload["a5_merges_oracle"] = a5_summary
    if int_summary is not None:
        payload["interaction_recovery"] = int_summary
    return _sanitize_dict(payload)
