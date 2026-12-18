# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Failure taxonomy, prospective confidence calibration, and pocket-prior validation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from scienting.openbind1.postmortem import metrics as pm
from scienting.openbind1.postmortem.breakdowns import (
    THRESHOLDS,
    FloatArray,
    build_risk_coverage_table,
    build_stratified_breakdown_table,
    extract_f64,
    priority_case,
    rate_ci,
    require_cols,
    resolve_col,
    split_spec,
)

__all__ = [
    "build_confidence_calibration_table",
    "build_risk_coverage_table",
    "build_stratified_breakdown_table",
    "classify_failure_taxonomy",
]

OFFICIAL_BISY_MAX_A, TRIAGE_BISY_MAX_A, LDDT_PLI_MIN = 1.5, 2.0, 0.80
CENTROID_SUBPOCKET_A, INTERNAL_TAIL_A, HIGH_NEFF = 3.0, 1.0, 3.0
CHIRAL_REBUILT_IDS = frozenset(
    {"blind_challenge_186", "blind_challenge_211", "blind_challenge_287"}
)
TRIAGE_TIERS = ("Leave Alone / Safe", "Inspect / Borderline", "High-Risk Focus")
# (quadrant_label, prob_col, holo_train_rate [n=149], is_expanded, is_gminus)
_QUADRANTS = (
    ("compact_t", "p_compact_t", 77.0 / 149.0, False, False),
    ("expanded_t", "p_expanded_t", 36.0 / 149.0, True, False),
    ("compact_g-", "p_compact_gminus", 29.0 / 149.0, False, True),
    ("expanded_g-", "p_expanded_gminus", 7.0 / 149.0, True, True),
)
_RISK_SPEC = split_spec(
    "P_hat_fail:P_hat_fail:id:1 p_ens_loso:p_ens_loso:id:1 "
    "1_minus_selected_cal_conf:selected_cal_conf:1m:1 "
    "1_minus_selected_lig_iptm:selected_lig_iptm:1m:1 BiSyRMSD_hat:BiSyRMSD_hat:id:0 "
    "neg_lDDT_PLI_hat:lDDT_PLI_hat:neg:0 neg_core_score:core_score:neg:0 "
    "neg_consensus_score:consensus_score:neg:0 neg_sub_cnn_raw:sub_cnn_raw:neg:0 "
    "sub_vina_min:sub_vina_min:id:0 min_mode_bisy:min_mode_bisy:id:0 "
    "neg_max_tan_holo:max_tan_holo:neg:0 neg_mcs_s1_cov:mcs_s1_cov:neg:0"
)
CAL_COLS = split_spec(
    "threshold stratum predictor is_probability n n_fail fail_rate auroc auroc_ci95_lo "
    "auroc_ci95_hi perm_p_auroc auprc auprc_ci95_lo auprc_ci95_hi brier bss logloss ece_uniform "
    "ece_adaptive cal_gap cal_intercept cal_slope spearman_bisy kendall_bisy spearman_pli "
    "kendall_pli"
)
_FLAG_KEYS = split_spec(
    "n_total n_flagged n_fail_flagged n_fail_unflagged fail_rate_flagged fail_rate_unflagged "
    "precision recall f1 odds_ratio fisher_p"
)
_PEN_KEYS = split_spec(
    "n_matched n_mismatched bisy_mean_matched bisy_mean_mismatched bisy_median_matched "
    "bisy_median_mismatched delta_bisy_mean fisher_vs_failure"
)


def _strata_exprs(df: pl.DataFrame) -> list[tuple[str, pl.Expr]]:
    """Return ordered calibration strata filter expressions."""
    heavy, t2 = resolve_col(df, "heavy_atoms", "n_heavy"), pl.col("track") == "Track-2"
    no_art = ~pl.col("target_id").is_in(list(CHIRAL_REBUILT_IDS))
    return [
        ("all_400", pl.lit(True)),
        ("Track-1", pl.col("track") == "Track-1"),
        ("Track-2", t2),
        ("Track-2_excl_chiral_rebuilt_artifact", t2 & no_art),
        ("engine_protenix", pl.col("selected_engine") == "protenix"),
        ("engine_openfold3", pl.col("selected_engine") == "openfold3"),
        ("fragments_le15", pl.col(heavy) <= 15),
        ("leads_gt15", pl.col(heavy) > 15),
        ("novel_tan_lt_0p40", pl.col("max_tan_holo") < 0.40),
        ("close_tan_ge_0p50", pl.col("max_tan_holo") >= 0.50),
    ]


def classify_failure_taxonomy(df: pl.DataFrame) -> pl.DataFrame:
    """Append deterministic ``failure_category_official`` and ``failure_category_triage_2p0``."""
    req = split_spec(
        "pass_official pass_triage_2p0 crystal_matches_input_stereo bisy_rmsd_a lddt_pli "
        "lig_centroid_shift_a sub_matches_exp_quadrant exp_has_symmate_contact_lt_3a "
        "lig_internal_rmsd_a"
    )
    require_cols(df, req, "classify_failure_taxonomy")
    b, p, c = pl.col("bisy_rmsd_a"), pl.col("lddt_pli"), pl.col("lig_centroid_shift_a")
    q_mis = (~pl.col("sub_matches_exp_quadrant")) & (c < CENTROID_SUBPOCKET_A)
    near = (b >= OFFICIAL_BISY_MAX_A) & (b < TRIAGE_BISY_MAX_A) & (p > LDDT_PLI_MIN)
    tail = (
        (c >= CENTROID_SUBPOCKET_A, "subpocket_misplacement"),
        (q_mis, "receptor_quadrant_mismatch"),
        (pl.col("exp_has_symmate_contact_lt_3a"), "sym_mate_packing_contact"),
        (pl.col("lig_internal_rmsd_a") >= INTERNAL_TAIL_A, "conformer_tail_error"),
    )
    bad_st = (~pl.col("crystal_matches_input_stereo"), "crystal_stereo_mismatch")
    off_r = (
        (pl.col("pass_official"), "pass"),
        bad_st,
        ((b < OFFICIAL_BISY_MAX_A) & (p <= LDDT_PLI_MIN), "pli_only_failure"),
        (near, "near_miss_bisy_1p5_to_2p0"),
        *tail,
    )
    tri_r = (
        (pl.col("pass_triage_2p0"), "pass"),
        bad_st,
        ((b < TRIAGE_BISY_MAX_A) & (p <= LDDT_PLI_MIN), "pli_only_failure"),
        *tail,
    )
    return df.with_columns(
        priority_case(off_r, "orientation_flip_in_pocket").alias("failure_category_official"),
        priority_case(tri_r, "orientation_flip_in_pocket").alias("failure_category_triage_2p0"),
    )


def _eval_flag(flag: NDArray[np.bool_], y_fail: FloatArray) -> dict[str, Any]:
    """Compute binary flag rates, precision/recall/F1, odds ratio, and exact Fisher p-value."""
    fb = y_fail > 0.5
    tp, fp = int(np.sum(flag & fb)), int(np.sum(flag & ~fb))
    fn, tn = int(np.sum((~flag) & fb)), int(np.sum((~flag) & ~fb))
    n_f, n_u = tp + fp, fn + tn
    prec, rec = (tp / n_f if n_f else math.nan), (tp / (tp + fn) if (tp + fn) else math.nan)
    ok_pr = math.isfinite(prec) and math.isfinite(rec) and (prec + rec) > 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if ok_pr else math.nan
    odds, fpval = pm.exact_fisher_2x2(tp, fp, fn, tn)
    unfl = fn / n_u if n_u else math.nan
    vals: tuple[Any, ...] = (int(y_fail.size), n_f, tp, fn, prec, unfl, prec, rec, f1, odds, fpval)
    return dict(zip(_FLAG_KEYS, vals, strict=True))


def _pocket_prior_validation(df: pl.DataFrame) -> dict[str, Any]:
    """Validate prospective soft pocket prior and submitted receptor quadrants vs crystals."""
    mod_c = resolve_col(df, "prior_modal_quadrant", "modal_quadrant")
    neff_c = resolve_col(df, "effective_neighbor_count", "prior_effective_neighbor_count")
    labels = [q[0] for q in _QUADRANTS]
    sub = df.filter(pl.col("exp_quadrant").is_in(labels))
    n_std = sub.height
    exp_q = [str(v) for v in sub["exp_quadrant"].to_list()]
    mod_q = [str(v) for v in sub[mod_c].to_list()]
    neff = extract_f64(sub, neff_c)
    p_mat = np.column_stack([extract_f64(sub, q[1]) for q in _QUADRANTS])
    y_mat = np.zeros_like(p_mat)
    for i, q in enumerate(exp_q):
        y_mat[i, labels.index(q)] = 1.0
    trn = np.asarray([q[2] for q in _QUADRANTS], dtype=np.float64)
    emp = np.mean(y_mat, axis=0) if n_std else trn

    def _mc(p2: FloatArray) -> tuple[float, float]:
        brier = float(np.mean(np.sum((p2 - y_mat) ** 2, axis=1)))
        p_t = np.clip(np.sum(p2 * y_mat, axis=1), pm.DEFAULT_LOGLOSS_EPS, 1.0)
        return brier, float(-np.mean(np.log(p_t)))

    def _marg(yv: FloatArray, pv: FloatArray, tp: float) -> dict[str, float]:
        ep = float(np.mean(yv)) if yv.size else tp
        bm, bt = pm.compute_brier(yv, pv), pm.compute_brier(yv, np.full_like(yv, tp))
        be, au = pm.compute_brier(yv, np.full_like(yv, ep)), pm.compute_auroc(yv, pv)
        return {"brier_model": bm, "brier_train_null": bt, "brier_empirical_null": be, "auroc": au}

    def _sacc(fr: pl.DataFrame) -> dict[str, Any]:
        k = int(fr["sub_matches_exp_quadrant"].cast(pl.Int64).sum()) if fr.height else 0
        return rate_ci(k, fr.height, "n_match")

    b_m, l_m = _mc(p_mat)
    b_t, l_t = _mc(np.broadcast_to(trn, p_mat.shape))
    b_e, l_e = _mc(np.broadcast_to(emp, p_mat.shape))
    exp_s, gm_s = {q[0] for q in _QUADRANTS if q[3]}, {q[0] for q in _QUADRANTS if q[4]}
    y_tyr = np.asarray([1.0 if q in exp_s else 0.0 for q in exp_q], dtype=np.float64)
    y_asp = np.asarray([1.0 if q in gm_s else 0.0 for q in exp_q], dtype=np.float64)
    hi = [i for i, v in enumerate(neff) if v >= HIGH_NEFF]
    by_grp = {
        col: {
            str(v): _sacc(df.filter(pl.col(col) == v))
            for v in sorted(df[col].drop_nulls().unique().to_list(), key=str)
        }
        for col in ("track", "selected_engine", "receptor_policy")
    }
    bm = extract_f64(df.filter(pl.col("sub_matches_exp_quadrant")), "bisy_rmsd_a")
    bu = extract_f64(df.filter(~pl.col("sub_matches_exp_quadrant")), "bisy_rmsd_a")
    mis_b = ~np.asarray(df["sub_matches_exp_quadrant"].to_numpy(), dtype=bool)
    m_bm, m_bu = (
        (float(np.mean(bm)) if bm.size else math.nan),
        (float(np.mean(bu)) if bu.size else math.nan),
    )
    d_bm, d_bu = (
        (float(np.median(bm)) if bm.size else math.nan),
        (float(np.median(bu)) if bu.size else math.nan),
    )
    fish = {tn: _eval_flag(mis_b, extract_f64(df, fc)) for tn, fc in THRESHOLDS}
    pen_v = (int(bm.size), int(bu.size), m_bm, m_bu, d_bm, d_bu, m_bu - m_bm, fish)
    t_tyr, t_asp = sum(q[2] for q in _QUADRANTS if q[3]), sum(q[2] for q in _QUADRANTS if q[4])
    return {
        "n_standard_quadrant": n_std,
        "n_non_standard_quadrant": df.height - n_std,
        "empirical_quadrant_rates": {q: float(emp[i]) for i, q in enumerate(labels)},
        "prior_brier_quadrant": b_m,
        "prior_brier_quadrant_train_null": b_t,
        "prior_brier_quadrant_empirical_null": b_e,
        "prior_logloss_quadrant": l_m,
        "prior_logloss_quadrant_train_null": l_t,
        "prior_logloss_quadrant_empirical_null": l_e,
        "tyr161": _marg(y_tyr, extract_f64(sub, "p_tyr161_expanded"), t_tyr),
        "asp129": _marg(y_asp, extract_f64(sub, "p_asp129_gminus"), t_asp),
        "modal_accuracy_all": rate_ci(
            sum(m == e for m, e in zip(mod_q, exp_q, strict=True)), n_std
        ),
        "modal_accuracy_neff_ge_3": rate_ci(sum(mod_q[i] == exp_q[i] for i in hi), len(hi)),
        "submitted_quadrant_accuracy": {"overall": _sacc(df), **by_grp},
        "mismatch_penalty": dict(zip(_PEN_KEYS, pen_v, strict=True)),
    }


def _cal_row(
    meta_id: tuple[str, str, str, bool],
    arrs: tuple[FloatArray, FloatArray, FloatArray, FloatArray],
    sc_v: list[str],
    cfg: tuple[int, int, int],
) -> tuple[Any, ...]:
    """Compute one calibration row tuple for ``(threshold, stratum, predictor)``."""
    tn, sn, pn, is_prob = meta_id
    yv, sv, bv, pv = arrs
    nb, np_, sd = cfg
    alo, ahi = pm.murcko_cluster_bootstrap_ci(yv, sv, sc_v, pm.compute_auroc, n_boot=nb, seed=sd)
    plo, phi = pm.murcko_cluster_bootstrap_ci(yv, sv, sc_v, pm.compute_auprc, n_boot=nb, seed=sd)
    if is_prob:
        pc = np.clip(sv, 0.0, 1.0)
        ca, cb = pm.fit_logistic_recalibration(yv, pc)
        p1 = (pm.compute_brier(yv, pc), pm.compute_bss(yv, pc), pm.compute_logloss(yv, pc))
        p2 = (pm.compute_ece_uniform(yv, pc), pm.compute_ece_adaptive(yv, pc))
        p_m: tuple[float, ...] = (*p1, *p2, float(np.mean(pc) - np.mean(yv)), ca, cb)
    else:
        p_m = (math.nan,) * 8
    meta = (tn, sn, pn, is_prob, int(yv.size), int(np.sum(yv > 0.5)), float(np.mean(yv)))
    p_perm = pm.phipson_smyth_permutation_pvalue(yv, sv, n_perm=np_, seed=sd)
    disc = (pm.compute_auroc(yv, sv), alo, ahi, p_perm, pm.compute_auprc(yv, sv), plo, phi)
    c_b = (pm.compute_spearman_rho(sv, bv), pm.compute_kendall_tau_b(sv, bv))
    c_p = (pm.compute_spearman_rho(sv, pv), pm.compute_kendall_tau_b(sv, pv))
    return (*meta, *disc, *p_m, *c_b, *c_p)


def build_confidence_calibration_table(
    df: pl.DataFrame, *, n_boot: int = 1000, n_perm: int = 1000, seed: int = pm.DEFAULT_RANDOM_SEED
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build tidy prospective confidence calibration table and structured summary diagnostics."""
    req = split_spec(
        "target_id track selected_engine murcko_scaffold fail_triage_2p0 fail_official bisy_rmsd_a "
        "lddt_pli lddt_lp triage_tier P_hat_fail BiSyRMSD_lo90 BiSyRMSD_hi90 lDDT_PLI_lo90 "
        "lDDT_PLI_hi90 lDDT_LP_lo90 lDDT_LP_hi90 sub_matches_exp_quadrant exp_quadrant"
    )
    require_cols(df, req, "build_confidence_calibration_table")
    strata, cfg = _strata_exprs(df), (n_boot, n_perm, seed)
    risk_specs = [tuple(tok.split(":")) for tok in _RISK_SPEC]
    cal_rows: list[tuple[Any, ...]] = []
    for tn, yc in THRESHOLDS:
        for sn, se in strata:
            sub = df.filter(se)
            if sub.height == 0:
                continue
            y_all = extract_f64(sub, yc)
            b_all, p_all = extract_f64(sub, "bisy_rmsd_a"), extract_f64(sub, "lddt_pli")
            scaf = [str(v) for v in sub["murcko_scaffold"].fill_null("NONE").to_list()]
            tr_arr = np.asarray(sub["track"].to_list(), dtype=object)
            has_t1_t2 = bool(np.any(tr_arr == "Track-1") and np.any(tr_arr == "Track-2"))
            for pn, col, mode, pf in risk_specs:
                if col not in sub.columns:
                    continue
                vals = extract_f64(sub, col, mode)
                m = np.isfinite(vals) & np.isfinite(y_all)
                if (
                    sn == "all_400"
                    and has_t1_t2
                    and not (
                        np.any(m & (tr_arr == "Track-1")) and np.any(m & (tr_arr == "Track-2"))
                    )
                ):
                    continue
                if int(np.sum(m)) >= 10:
                    sc_v = [scaf[i] for i in np.flatnonzero(m)]
                    arrs = (y_all[m], vals[m], b_all[m], p_all[m])
                    cal_rows.append(_cal_row((tn, sn, pn, pf == "1"), arrs, sc_v, cfg))

    pi_s = (
        ("bisy", "bisy_rmsd_a", "BiSyRMSD_lo90", "BiSyRMSD_hi90"),
        ("pli", "lddt_pli", "lDDT_PLI_lo90", "lDDT_PLI_hi90"),
        ("lp", "lddt_lp", "lDDT_LP_lo90", "lDDT_LP_hi90"),
    )
    pi_diag = {
        sn: {
            k: pm.compute_pi_diagnostics(
                extract_f64(sub, o), extract_f64(sub, lo), extract_f64(sub, hi)
            )
            for k, o, lo, hi in pi_s
        }
        for sn, se in strata[:4]
        for sub in (df.filter(se),)
    }

    t2_bs = (pl.col("track") == "Track-2") & (pl.col("p_ens_loso").fill_null(1.0) <= 0.15)
    bs_expr = (
        pl.col("shared_cofold_blindspot_flag")
        if "shared_cofold_blindspot_flag" in df.columns
        else t2_bs & pl.col("GNINA_DISAGREE_FLAG").fill_null(False)
    )
    f_cols = split_spec(
        "ENGINE_SPLIT_FLAG GNINA_DISAGREE_FLAG CHEM_AMBIGUITY_FLAG CHIRAL_REBUILT_WINNER_FLAG"
    )
    f_specs = [(c, pl.col(c).fill_null(False)) for c in f_cols] + [
        ("shared_cofold_blindspot_flag", bs_expr.fill_null(False)),
        ("High-Risk Focus", pl.col("triage_tier") == "High-Risk Focus"),
    ]
    f_arrs = {
        fn: np.asarray(df.select(fe.cast(pl.Boolean)).to_series().to_numpy(), dtype=bool)
        for fn, fe in f_specs
    }
    flag_val = {
        tn: {fn: _eval_flag(a, extract_f64(df, yc)) for fn, a in f_arrs.items()}
        for tn, yc in THRESHOLDS
    }

    p_hat = extract_f64(df, "P_hat_fail")
    scaf_full = [str(v) for v in df["murcko_scaffold"].fill_null("NONE").to_list()]
    h2h_s = (
        ("p_ens_loso", "p_ens_loso", "id"),
        ("1_minus_selected_cal_conf", "selected_cal_conf", "1m"),
        ("neg_sub_cnn_raw", "sub_cnn_raw", "neg"),
        ("neg_max_tan_holo", "max_tan_holo", "neg"),
    )
    h2h_k = split_spec("n auroc_a auroc_b delta_auroc ci95_lo ci95_hi two_sided_boot_p")
    h2h: dict[str, dict[str, Any]] = {}
    for tn, yc in THRESHOLDS:
        yv, h2h[tn] = extract_f64(df, yc), {}
        for cn, col, mode in h2h_s:
            if col not in df.columns:
                continue
            comp = extract_f64(df, col, mode)
            m = np.isfinite(p_hat) & np.isfinite(comp) & np.isfinite(yv)
            sc_v = [scaf_full[i] for i in np.flatnonzero(m)]
            d_o, lo, hi, bp = pm.paired_murcko_bootstrap_delta(
                yv[m], p_hat[m], comp[m], sc_v, pm.compute_auroc, n_boot=n_boot, seed=seed
            )
            au_a, au_b = pm.compute_auroc(yv[m], p_hat[m]), pm.compute_auroc(yv[m], comp[m])
            h2h[tn][f"P_hat_fail_vs_{cn}"] = dict(
                zip(h2h_k, (int(np.sum(m)), au_a, au_b, d_o, lo, hi, bp), strict=True)
            )

    trend: dict[str, dict[str, Any]] = {}
    for tn, yc in THRESHOLDS:
        trend[tn] = {}
        for sn, se in strata[:3]:
            sub = df.filter(se)
            ks, ns, td = [], [], {}
            for tier in TRIAGE_TIERS:
                ts = sub.filter(pl.col("triage_tier") == tier)
                nt, kf = ts.height, int(ts[yc].cast(pl.Int64).sum()) if ts.height else 0
                ks.append(kf)
                ns.append(nt)
                td[tier] = rate_ci(kf, nt, "n_fail", "fail_rate")
            z_s, p_v = pm.cochran_armitage_trend_test(ks, ns, (0.0, 1.0, 2.0))
            trend[tn][sn] = {"tiers": td, "cochran_armitage_z": z_s, "cochran_armitage_p": p_v}

    summary = {
        "pi_diagnostics": pi_diag,
        "flag_validation": flag_val,
        "head_to_head_delta_auroc": h2h,
        "triage_tier_trend": trend,
        "pocket_prior_validation": _pocket_prior_validation(df),
    }
    return pl.DataFrame(cal_rows, schema=CAL_COLS, orient="row"), summary
