# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Nested Murcko-scaffold OOF CV, cluster bootstrap, conformal calibration, and triage tiering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from scienting.openbind1.risk_triage.glms import (
    compute_auroc,
    compute_bss,
    compute_ece,
    fit_monotone_glm_set,
    predict_monotone_glms,
    safe_spearman,
    sigmoid,
)
from scienting.openbind1.risk_triage.types import MonotoneGLMSet


def build_combined_feature_matrix(df: pd.DataFrame) -> NDArray[np.float64]:
    """Build strictly monotone 14-feature matrix [static(6) + gnina_vina(8)]."""

    def _imp(col: str, worst: float) -> NDArray[np.float64]:
        arr = np.asarray(df[col].to_numpy(dtype=np.float64), dtype=np.float64).copy()
        arr[~np.isfinite(arr)] = worst
        return arr

    return np.asarray(
        np.column_stack(
            [
                _imp("f1", 0.05),
                _imp("f2", 0.0),
                _imp("f3", 0.0),
                _imp("f4", 0.0),
                _imp("g1", 0.5),
                _imp("g2", 1.0),
                1.0 - np.clip(_imp("sub_cnn_raw", 0.0), 0.0, 1.0),
                _imp("delta_cnn_gap", 1.0),
                _imp("delta_vina_gap", 5.0),
                _imp("sub_min_rmsd", 3.0),
                _imp("min_mode_bisy", 8.0),
                1.0 - np.clip(_imp("vina_ens_pli", 0.0), 0.0, 1.0),
                1.0 - np.clip(_imp("gnina_ens_pli", 0.0), 0.0, 1.0),
                _imp("sub_vina_min", 0.0),
            ]
        ),
        dtype=np.float64,
    )


def select_lambda_and_conformal(
    x_all: NDArray[np.float64],
    y_fail: NDArray[np.float64],
    y_bisy: NDArray[np.float64],
    y_pli: NDArray[np.float64],
    folds: NDArray[np.integer[Any]],
    *,
    f4_col: int = 3,
    lambdas: Sequence[float] = (0.1, 1.0, 5.0, 10.0),
) -> tuple[float, float, float]:
    """Select L2 regularization via Murcko CV log-loss and return OOF 90% conformal quantiles."""
    best_lam = float(lambdas[0])
    best_ll = 1e9
    oof_errs: dict[float, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    unique_folds = sorted({int(v) for v in folds})
    for lam in lambdas:
        in_p = np.zeros(len(y_fail), dtype=np.float64)
        in_r = np.zeros(len(y_fail), dtype=np.float64)
        in_s = np.zeros(len(y_fail), dtype=np.float64)
        for f in unique_folds:
            te = folds == f
            tr = ~te
            mod = fit_monotone_glm_set(
                x_all[tr], y_fail[tr], y_bisy[tr], y_pli[tr], f4_col=f4_col, lam=float(lam)
            )
            in_p[te], in_r[te], in_s[te] = predict_monotone_glms(mod, x_all[te])
        eps = 1e-12
        ll = -float(
            np.mean(y_fail * np.log(in_p + eps) + (1.0 - y_fail) * np.log(1.0 - in_p + eps))
        )
        oof_errs[float(lam)] = (
            np.abs(np.log1p(y_bisy) - np.log1p(in_r)),
            np.abs(y_pli - in_s),
        )
        if ll < best_ll:
            best_ll = ll
            best_lam = float(lam)
    err_logr, err_pli = oof_errs[best_lam]
    q_idx = min(len(err_logr) - 1, math.ceil(0.90 * (len(err_logr) + 1)) - 1)
    return best_lam, float(np.sort(err_logr)[q_idx]), float(np.sort(err_pli)[q_idx])


def eval_nested_murcko_oof_suite(
    x_all: NDArray[np.float64],
    f4_col: int,
    folds: NDArray[np.integer[Any]],
    y_fail: NDArray[np.float64],
    y_bisy: NDArray[np.float64],
    y_pli: NDArray[np.float64],
    *,
    lambdas: Sequence[float] = (0.1, 1.0, 5.0, 10.0),
) -> dict[str, Any]:
    """Run strict nested 5-fold Murcko-scaffold OOF CV with nested 90% conformal intervals."""
    n = x_all.shape[0]
    oof_p = np.zeros(n, dtype=np.float64)
    oof_r = np.zeros(n, dtype=np.float64)
    oof_s = np.zeros(n, dtype=np.float64)
    cov_bisy = np.zeros(n, dtype=bool)
    cov_pli = np.zeros(n, dtype=bool)
    widths_bisy = np.zeros(n, dtype=np.float64)

    for f in sorted({int(v) for v in folds}):
        te = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        best_lam, qlr, qpl = select_lambda_and_conformal(
            x_all[tr],
            y_fail[tr],
            y_bisy[tr],
            y_pli[tr],
            folds[tr],
            f4_col=f4_col,
            lambdas=lambdas,
        )
        mod_f = fit_monotone_glm_set(
            x_all[tr], y_fail[tr], y_bisy[tr], y_pli[tr], f4_col=f4_col, lam=best_lam
        )
        pf, rf, sf = predict_monotone_glms(mod_f, x_all[te])
        oof_p[te], oof_r[te], oof_s[te] = pf, rf, sf
        blo = np.maximum(0.0, (1.0 + rf) * np.exp(-qlr) - 1.0)
        bhi = (1.0 + rf) * np.exp(qlr) - 1.0
        plo = np.clip(sf - qpl, 0.0, 1.0)
        phi = np.clip(sf + qpl, 0.0, 1.0)
        cov_bisy[te] = (y_bisy[te] >= blo) & (y_bisy[te] <= bhi)
        cov_pli[te] = (y_pli[te] >= plo) & (y_pli[te] <= phi)
        widths_bisy[te] = bhi - blo

    return {
        "auroc": compute_auroc(y_fail, oof_p),
        "bss": compute_bss(y_fail, oof_p),
        "ece": compute_ece(y_fail, oof_p, n_bins=10),
        "rho_bisy": safe_spearman(oof_r, y_bisy),
        "rho_pli": safe_spearman(oof_s, y_pli),
        "nested_bisy_cov90": float(np.mean(cov_bisy)),
        "nested_pli_cov90": float(np.mean(cov_pli)),
        "median_bisy_width": float(np.median(widths_bisy)),
        "oof_p": oof_p,
        "oof_r": oof_r,
        "oof_s": oof_s,
    }


def bootstrap_murcko_logistic_replicates(
    z_train: NDArray[np.float64],
    y_fail: NDArray[np.float64],
    exact_scaffolds: Sequence[str],
    full_model: MonotoneGLMSet,
    *,
    n_boot: int = 1000,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run B Murcko-scaffold cluster-bootstrap IRLS replicates for monotone logistic weights."""
    uniq_scafs = sorted(set(exact_scaffolds))
    scaf_to_idxs = {sc: [i for i, s in enumerate(exact_scaffolds) if s == sc] for sc in uniq_scafs}
    p_dim = z_train.shape[1]
    boot_b0 = np.zeros(n_boot, dtype=np.float64)
    boot_b = np.zeros((n_boot, p_dim), dtype=np.float64)
    eye_reg = 1e-6 * np.eye(p_dim + 1, dtype=np.float64)

    for b_idx in range(n_boot):
        chosen = rng.choice(len(uniq_scafs), size=len(uniq_scafs), replace=True)
        b_idxs = [idx for sc_i in chosen for idx in scaf_to_idxs[uniq_scafs[int(sc_i)]]]
        zb = z_train[b_idxs]
        yb = y_fail[b_idxs]
        n_b = max(1.0, float(len(yb)))
        lam_b = full_model.lam / n_b
        w = np.concatenate([[full_model.beta0], full_model.beta])
        x_aug = np.column_stack([np.ones(len(yb), dtype=np.float64), zb])
        pen_diag = np.diag([0.0] + [lam_b] * p_dim)
        for _ in range(4):
            pr = sigmoid(w[0] + zb @ w[1:])
            weights = np.maximum(1e-6, pr * (1.0 - pr))
            hess = (x_aug.T * weights) @ x_aug / n_b + pen_diag
            grad = x_aug.T @ (pr - yb) / n_b + np.concatenate([[0.0], lam_b * w[1:]])
            w = w - np.linalg.solve(hess + eye_reg, grad)
            w[1:] = np.maximum(0.0, w[1:])
            if full_model.f4_col >= 0:
                w[1 + full_model.f4_col] = min(1.0, float(w[1 + full_model.f4_col]))
        boot_b0[b_idx] = float(w[0])
        boot_b[b_idx] = w[1:]
    return boot_b0, boot_b


def classify_prospective_tier(
    *,
    p_hat: float,
    p_lo: float,
    p_hi: float,
    bisy_hat: float,
    pli_hat: float,
    mnar_status: str,
    engine_split: bool,
    pocket_conflict: bool,
    gnina_disagree: bool,
) -> str:
    """Assign deterministic prospective triage tier."""
    if (
        p_hat >= 0.50
        or p_lo >= 0.35
        or bisy_hat >= 2.00
        or pli_hat <= 0.80
        or mnar_status in {"SINGLE_ENGINE_COLLAPSE", "DUAL_ENGINE_COLLAPSE"}
    ):
        return "High-Risk Focus"
    if (
        p_hat <= 0.20
        and p_hi <= 0.40
        and bisy_hat < 1.50
        and pli_hat >= 0.85
        and not engine_split
        and not pocket_conflict
        and not gnina_disagree
    ):
        return "Leave Alone / Safe"
    return "Inspect / Borderline"


def format_risk_drivers(
    *,
    track: str,
    engine_split: bool,
    e_ptx_f: float,
    e_of3_f: float,
    p_ens_loso: float,
    gnina_disagree: bool,
    sub_cnn_raw: float,
    min_mode_bisy: float,
    delta_vina_gap: float,
    max_tan: float,
    f2_val: float,
    rvdw: float,
    pocket_conflict: bool,
    q_lp_ens: float,
    mu_lp: float,
    chem_ambig: bool,
) -> str:
    """Format concise human-readable prospective risk-driver annotations."""
    drivers: list[str] = []
    if track == "Track-2" and engine_split:
        drivers.append(f"engine_split(PTX={e_ptx_f:.2f},OF3={e_of3_f:.2f})")
    if track == "Track-2" and math.isfinite(p_ens_loso) and p_ens_loso >= 0.35 and not engine_split:
        drivers.append(f"cofold_dispersion(p_ens={p_ens_loso:.2f})")
    if gnina_disagree:
        drivers.append(
            f"gnina_disagree(CNN={sub_cnn_raw:.2f},minBiSy={min_mode_bisy:.1f}A,"
            f"dVina={delta_vina_gap:.1f})"
        )
    if track == "Track-1" and max_tan < 0.45:
        drivers.append(f"low_holo_tan({max_tan:.2f})")
    if f2_val > 0.0:
        drivers.append(f"steric_clash(rvdw={rvdw:.2f})")
    if pocket_conflict:
        drivers.append(f"pocket_conflict(|dLP|={abs(q_lp_ens - mu_lp):.2f})")
    if chem_ambig:
        drivers.append("chem_protomer_or_stereo_ambig")
    return "; ".join(drivers) if drivers else "clean_consensus"


def compute_raw_signal_diagnostics(
    df: pd.DataFrame,
    y_fail: NDArray[np.float64],
    y_bisy: NDArray[np.float64],
    y_pli: NDArray[np.float64],
) -> dict[str, dict[str, float]]:
    """Compute zero-parameter single-signal AUROC and Spearman rank baselines on Bench-142."""

    def _col(name: str, worst: float) -> NDArray[np.float64]:
        arr = np.asarray(df[name].to_numpy(dtype=np.float64), dtype=np.float64).copy()
        arr[~np.isfinite(arr)] = worst
        return arr

    best_tan = _col("best_tan", 0.0)
    cnn_risk = 1.0 - np.clip(_col("sub_cnn_raw", 0.0), 0.0, 1.0)
    delta_cnn = _col("delta_cnn_gap", 1.0)
    delta_vina = _col("delta_vina_gap", 5.0)
    gnina_bisy = _col("gnina_ens_bisy", 8.0)
    gnina_pli = np.clip(_col("gnina_ens_pli", 0.0), 0.0, 1.0)
    top1_bisy = _col("top1_cnn_bisy", 8.0)
    top1_pli = np.clip(_col("top1_cnn_pli", 0.0), 0.0, 1.0)
    vina_bisy = _col("vina_ens_bisy", 8.0)
    vina_pli = np.clip(_col("vina_ens_pli", 0.0), 0.0, 1.0)
    min_mode_bisy = _col("min_mode_bisy", 8.0)
    sub_min_rmsd = _col("sub_min_rmsd", 3.0)

    specs: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]] = [
        ("rung0_1_minus_tan", 1.0 - best_tan, best_tan),
        ("raw_1_minus_sub_cnn", cnn_risk, 1.0 - cnn_risk),
        ("raw_gnina_ens_bisy_pli", gnina_bisy, gnina_pli),
        ("raw_top1_cnn_bisy_pli", top1_bisy, top1_pli),
        ("raw_vina_ens_bisy", vina_bisy, vina_pli),
        ("raw_delta_vina_gap", delta_vina, -delta_vina),
        ("raw_delta_cnn_gap", delta_cnn, -delta_cnn),
        ("raw_min_mode_bisy", min_mode_bisy, -min_mode_bisy),
        ("raw_sub_min_rmsd", sub_min_rmsd, -sub_min_rmsd),
    ]
    return {
        name: {
            "auroc": compute_auroc(y_fail, risk_vec),
            "rho_bisy": safe_spearman(risk_vec, y_bisy),
            "rho_pli": safe_spearman(pli_vec, y_pli),
        }
        for name, risk_vec, pli_vec in specs
    }
