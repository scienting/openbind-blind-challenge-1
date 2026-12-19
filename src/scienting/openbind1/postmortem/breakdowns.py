# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Risk-coverage curves, multi-dimensional stratified breakdowns, and shared Polars helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from scienting.openbind1.postmortem import metrics as pm

type FloatArray = NDArray[np.float64]


def split_spec(spec: str) -> list[str]:
    """Split a whitespace-delimited schema specification into column names."""
    return spec.split()


THRESHOLDS: tuple[tuple[str, str], ...] = (
    ("triage_2p0", "fail_triage_2p0"),
    ("official_1p5", "fail_official"),
)
_CONF_SPEC = split_spec(
    "1_minus_P_hat_fail:P_hat_fail:1m neg_BiSyRMSD_hat:BiSyRMSD_hat:neg "
    "lDDT_PLI_hat:lDDT_PLI_hat:id 1_minus_p_ens_loso:p_ens_loso:1m "
    "selected_cal_conf:selected_cal_conf:id selected_lig_iptm:selected_lig_iptm:id "
    "core_score:core_score:id consensus_score:consensus_score:id sub_cnn_raw:sub_cnn_raw:id "
    "neg_sub_vina_min:sub_vina_min:neg neg_min_mode_bisy:min_mode_bisy:neg "
    "max_tan_holo:max_tan_holo:id"
)
STRATIFIED_DIMENSIONS: list[str] = split_spec(
    "overall track selected_engine receptor_policy was_surgically_patched surgical_patch_rule "
    "chiral_rebuilt_winner a5_loaded tier_v2 size_bin tan_bin mcs_cov_bin formal_charge_ph48 "
    "charge_changed_at_ph48 needs_dual_protomer_tracking has_ring_nh_tautomer stereo_bin "
    "crystal_matches_input_stereo triage_tier resolution_bin occupancy_regime symmate_contact_bin "
    "has_modeled_dmso bridging_waters_bin exp_quadrant sub_matches_exp_quadrant exp_subpocket_class"
)
RC_COLS: list[str] = split_spec(
    "threshold subset predictor n_total coverage_target n_retained selective_fail_rate "
    "selective_pass_rate aurc e_aurc"
)
STRAT_COLS: list[str] = split_spec(
    "group_dimension group_value n n_pass_official pass_rate_official wilson95_lo_official "
    "wilson95_hi_official n_pass_triage_2p0 pass_rate_triage_2p0 bisy_mean bisy_median bisy_iqr "
    "pli_mean pli_median lp_mean lp_median mean_p_hat_fail calibration_gap_2p0"
)


def require_cols(df: pl.DataFrame, cols: Sequence[str], ctx: str) -> None:
    """Raise ValueError if any required column is absent from ``df``."""
    if missing := [c for c in cols if c not in df.columns]:
        raise ValueError(f"{ctx}: missing required columns {missing}")


def resolve_col(df: pl.DataFrame, primary: str, alias: str) -> str:
    """Resolve ``primary`` or ``alias`` column name, failing fast if absent."""
    if primary in df.columns or alias in df.columns:
        return primary if primary in df.columns else alias
    raise ValueError(f"Expected column {primary!r} or alias {alias!r}")


def extract_f64(df: pl.DataFrame, col: str, mode: str = "id") -> FloatArray:
    """Extract float64 array from ``df[col]`` with optional sign/complement transform."""
    arr = np.asarray(df[col].cast(pl.Float64).fill_null(math.nan).to_numpy(), dtype=np.float64)
    return -arr if mode == "neg" else (1.0 - arr if mode == "1m" else arr)


def priority_case(rules: Sequence[tuple[pl.Expr, str]], default: str) -> pl.Expr:
    """Build deterministic prioritized Polars ``when/then/otherwise`` string expression."""
    expr: pl.Expr = pl.lit(default)
    for cond, label in reversed(rules):
        expr = pl.when(cond).then(pl.lit(label)).otherwise(expr)
    return expr


def rate_ci(k: int, n: int, kk: str = "n_correct", kr: str = "accuracy") -> dict[str, Any]:
    """Build count, rate, and Wilson 95% CI summary dict."""
    return {"n": n, kk: k, kr: k / n if n else math.nan, "wilson95": list(pm.wilson_ci95(k, n))}


def build_risk_coverage_table(df: pl.DataFrame) -> pl.DataFrame:
    """Build selective risk-coverage curves, AURC, and excess E-AURC across thresholds/tracks."""
    require_cols(df, ("track", "fail_triage_2p0", "fail_official"), "build_risk_coverage_table")
    subsets = (
        ("all_400", pl.lit(True)),
        ("Track-1", pl.col("track") == "Track-1"),
        ("Track-2", pl.col("track") == "Track-2"),
    )
    conf_specs = [tuple(tok.split(":")) for tok in _CONF_SPEC]
    rows: list[tuple[Any, ...]] = []
    for tn, yc in THRESHOLDS:
        for sn, se in subsets:
            sub = df.filter(se)
            if sub.height == 0:
                continue
            y_all = extract_f64(sub, yc)
            tr_arr = np.asarray(sub["track"].to_list(), dtype=object)
            has_t1_t2 = bool(np.any(tr_arr == "Track-1") and np.any(tr_arr == "Track-2"))
            preds = [
                (pn, extract_f64(sub, col, md)) for pn, col, md in conf_specs if col in sub.columns
            ]
            preds.append(("oracle", 1.0 - y_all))
            for pn, conf in preds:
                m = np.isfinite(conf) & np.isfinite(y_all)
                if (
                    sn == "all_400"
                    and has_t1_t2
                    and not (
                        np.any(m & (tr_arr == "Track-1")) and np.any(m & (tr_arr == "Track-2"))
                    )
                ):
                    continue
                n_val = int(np.sum(m))
                if n_val < 10:
                    continue
                curve, aurc, e_aurc = pm.compute_risk_coverage_curve(y_all[m], conf[m])
                for pt in curve:
                    r_h = (tn, sn, pn, n_val, pt["coverage_target"], int(pt["n_retained"]))
                    rows.append(
                        (*r_h, pt["selective_fail_rate"], pt["selective_pass_rate"], aurc, e_aurc)
                    )
    return pl.DataFrame(rows, schema=RC_COLS, orient="row")


def _is_missing_num(col: str) -> pl.Expr:
    """Return True for Polars null or IEEE NaN in numeric column ``col``."""
    return pl.col(col).is_null() | pl.col(col).cast(pl.Float64).is_nan()


def _bin_num(
    df: pl.DataFrame,
    out_c: str,
    src: str,
    edges: tuple[float, ...],
    labels: Sequence[str],
    *,
    le: bool,
    null_label: str = "unknown",
) -> pl.Expr | None:
    """Build null/NaN-safe numeric bin expression if ``out_c`` is absent and ``src`` is present."""
    if out_c in df.columns or src not in df.columns:
        return None
    rules = [
        ((pl.col(src) <= e) if le else (pl.col(src) < e), lb)
        for e, lb in zip(edges, labels[:-1], strict=True)
    ]
    missing_rules = [
        (pl.col(src).cast(pl.Float64).is_nan(), "unknown"),
        (pl.col(src).is_null(), null_label),
    ]
    return priority_case([*missing_rules, *rules], labels[-1]).alias(out_c)


def _ensure_bin_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Attach standard categorical bin columns when not already materialized on ``df``."""
    h = resolve_col(df, "heavy_atoms", "n_heavy")
    cands = [
        _bin_num(
            df, "size_bin", h, (15, 20, 25), split_spec("<=15_fragment 16-20 21-25 >25"), le=True
        ),
        _bin_num(
            df,
            "tan_bin",
            "max_tan_holo",
            (0.3, 0.4, 0.5, 0.7),
            split_spec("<0.30 0.30-0.40 0.40-0.50 0.50-0.70 >=0.70"),
            le=False,
        ),
        _bin_num(
            df,
            "mcs_cov_bin",
            "mcs_s1_cov",
            (0.4, 0.6, 0.8),
            split_spec("<0.40 0.40-0.60 0.60-0.80 >=0.80"),
            le=False,
        ),
        _bin_num(
            df,
            "resolution_bin",
            "resolution_angstrom",
            (1.5, 1.8, 2.2),
            split_spec("<=1.5A 1.5-1.8A 1.8-2.2A >2.2A"),
            le=True,
        ),
        _bin_num(
            df,
            "symmate_contact_bin",
            "exp_min_symmate_dist_a",
            (3.0, 4.0),
            split_spec("<3.0A_tight 3.0-4.0A_contact >=4.0A_none"),
            le=False,
            null_label=">=4.0A_none",
        ),
        _bin_num(
            df,
            "bridging_waters_bin",
            "exp_n_bridging_waters_3p5a",
            (0, 1, 2),
            split_spec("0 1 2 >=3"),
            le=True,
        ),
    ]
    exprs = [e for e in cands if e is not None]
    if "stereo_bin" not in df.columns and "defined_stereo_centers" in df.columns:
        undef = (
            pl.col("undefined_stereo_centers").fill_null(0) > 0
            if "undefined_stereo_centers" in df.columns
            else pl.lit(False)
        )
        st = (
            (undef, "undefined_stereo"),
            (_is_missing_num("defined_stereo_centers"), "unknown"),
            (pl.col("defined_stereo_centers") == 0, "achiral"),
            (pl.col("defined_stereo_centers") == 1, "1_center"),
        )
        exprs.append(priority_case(st, ">=2_centers").alias("stereo_bin"))
    if "occupancy_regime" not in df.columns and "lig_mean_occupancy" in df.columns:
        alt = (
            pl.col("lig_has_altloc").fill_null(False)
            if "lig_has_altloc" in df.columns
            else pl.lit(False)
        )
        occ = (
            (alt, "altloc"),
            (_is_missing_num("lig_mean_occupancy"), "unknown"),
            (pl.col("lig_mean_occupancy") >= 0.99, "full_1.0"),
            (pl.col("lig_mean_occupancy") >= 0.80, "high_0.8-0.99"),
        )
        exprs.append(priority_case(occ, "partial_<0.8").alias("occupancy_regime"))
    return df.with_columns(exprs) if exprs else df


def build_stratified_breakdown_table(df: pl.DataFrame) -> pl.DataFrame:
    """Build multi-dimensional stratified success, geometry, and calibration breakdown table."""
    req = split_spec("pass_official pass_triage_2p0 bisy_rmsd_a lddt_pli lddt_lp P_hat_fail")
    require_cols(df, req, "build_stratified_breakdown_table")
    enr = _ensure_bin_columns(df).with_columns(pl.lit("all_400").alias("overall"))
    rows: list[tuple[Any, ...]] = []
    for dim in STRATIFIED_DIMENSIONS:
        if dim not in enr.columns:
            continue
        tmp = enr.with_columns(enr[dim].cast(pl.String).fill_null("null").alias("_gv"))
        for gval in sorted(tmp["_gv"].unique().to_list()):
            sub = tmp.filter(pl.col("_gv") == gval)
            n = sub.height
            n_off = int(sub["pass_official"].cast(pl.Int64).sum())
            n_tri = int(sub["pass_triage_2p0"].cast(pl.Int64).sum())
            w_lo, w_hi = pm.wilson_ci95(n_off, n)
            bisy, pli = extract_f64(sub, "bisy_rmsd_a"), extract_f64(sub, "lddt_pli")
            lp, phat = extract_f64(sub, "lddt_lp"), extract_f64(sub, "P_hat_fail")
            q25, q75 = np.percentile(bisy, [25.0, 75.0])
            ptri, mphat = n_tri / float(n), float(np.mean(phat))
            hdr = (dim, str(gval), n, n_off, n_off / float(n), w_lo, w_hi, n_tri, ptri)
            geo = (float(np.mean(bisy)), float(np.median(bisy)), float(q75 - q25))
            pl_lp = (
                float(np.mean(pli)),
                float(np.median(pli)),
                float(np.mean(lp)),
                float(np.median(lp)),
            )
            rows.append((*hdr, *geo, *pl_lp, mphat, mphat - (1.0 - ptri)))
    return pl.DataFrame(rows, schema=STRAT_COLS, orient="row")
