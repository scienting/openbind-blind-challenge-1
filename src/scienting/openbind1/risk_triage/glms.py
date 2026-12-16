# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Smooth strictly convex monotone GLMs and rank/calibration evaluation metrics."""

from __future__ import annotations

import hashlib
import math
import pathlib

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import spearmanr

from scienting.openbind1.risk_triage.types import (
    EXP_CLIP_HI,
    EXP_CLIP_LO,
    MIN_CONT_FEATURE_SD,
    SIGMOID_CLIP_BOUND,
    MonotoneGLMSet,
)


def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic sigmoid."""
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(x, -SIGMOID_CLIP_BOUND, SIGMOID_CLIP_BOUND))))


def standardize_features(
    features: NDArray[np.float64],
    model: MonotoneGLMSet,
) -> NDArray[np.float64]:
    """Standardize continuous feature columns with floored SD while keeping f4 unstandardized."""
    z_mat = np.zeros_like(features, dtype=np.float64)
    for slot, col in enumerate(model.cont_idx):
        z_mat[:, col] = (features[:, col] - model.mu_cont[slot]) / model.sd_cont[slot]
    if model.f4_col >= 0:
        z_mat[:, model.f4_col] = features[:, model.f4_col]
    return z_mat


def _fit_logistic_monotone(
    z_mat: NDArray[np.float64],
    y: NDArray[np.float64],
    lam: float,
    f4_col: int,
) -> tuple[float, NDArray[np.float64]]:
    p = z_mat.shape[1]
    n = max(1.0, float(len(y)))
    lam_eff = lam / n
    bounds: list[tuple[float | None, float | None]] = [(None, None)]
    bounds.extend((0.0, 1.0) if k == f4_col else (0.0, None) for k in range(p))

    def _obj(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        prob = sigmoid(w[0] + z_mat @ w[1:])
        eps = 1e-12
        loss = -float(np.mean(y * np.log(prob + eps) + (1.0 - y) * np.log(1.0 - prob + eps)))
        loss += 0.5 * lam_eff * float(np.sum(w[1:] ** 2))
        diff = (prob - y) / n
        grad = np.concatenate([[float(np.sum(diff))], z_mat.T @ diff + lam_eff * w[1:]])
        return loss, grad

    w0 = np.zeros(p + 1, dtype=np.float64)
    mean_y = max(1e-3, min(1.0 - 1e-3, float(np.mean(y))))
    w0[0] = math.log(mean_y / (1.0 - mean_y))
    res = minimize(_obj, w0, jac=True, method="L-BFGS-B", bounds=bounds)
    return float(res.x[0]), np.asarray(res.x[1:].copy(), dtype=np.float64)


def _fit_poisson_exp_monotone(
    z_mat: NDArray[np.float64],
    r_obs: NDArray[np.float64],
    lam: float,
    f4_col: int,
) -> tuple[float, NDArray[np.float64]]:
    p = z_mat.shape[1]
    n = max(1.0, float(len(r_obs)))
    lam_eff = lam / n
    r_pos = np.maximum(r_obs, 1e-6)
    bounds: list[tuple[float | None, float | None]] = [(None, None)]
    bounds.extend((0.0, 1.0) if k == f4_col else (0.0, None) for k in range(p))

    def _obj(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        eta = np.clip(w[0] + z_mat @ w[1:], EXP_CLIP_LO, EXP_CLIP_HI)
        mu = np.exp(eta)
        loss = float(np.mean(mu - r_pos * eta)) + 0.5 * lam_eff * float(np.sum(w[1:] ** 2))
        diff = (mu - r_pos) / n
        grad = np.concatenate([[float(np.sum(diff))], z_mat.T @ diff + lam_eff * w[1:]])
        return loss, grad

    w0 = np.zeros(p + 1, dtype=np.float64)
    w0[0] = math.log(max(0.05, float(np.mean(r_pos))))
    res = minimize(_obj, w0, jac=True, method="L-BFGS-B", bounds=bounds)
    return float(res.x[0]), np.asarray(res.x[1:].copy(), dtype=np.float64)


def _fit_quasibinomial_pli_monotone(
    z_mat: NDArray[np.float64],
    pli: NDArray[np.float64],
    lam: float,
    f4_col: int,
) -> tuple[float, NDArray[np.float64]]:
    p = z_mat.shape[1]
    n = max(1.0, float(len(pli)))
    lam_eff = lam / n
    y = np.clip(pli, 0.0, 1.0)
    bounds: list[tuple[float | None, float | None]] = [(None, None)]
    bounds.extend((0.0, 1.0) if k == f4_col else (0.0, None) for k in range(p))

    def _obj(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        s = sigmoid(w[0] - z_mat @ w[1:])
        eps = 1e-12
        loss = -float(np.mean(y * np.log(s + eps) + (1.0 - y) * np.log(1.0 - s + eps)))
        loss += 0.5 * lam_eff * float(np.sum(w[1:] ** 2))
        diff = (s - y) / n
        grad = np.concatenate([[float(np.sum(diff))], -(z_mat.T @ diff) + lam_eff * w[1:]])
        return loss, grad

    w0 = np.zeros(p + 1, dtype=np.float64)
    mean_y = max(1e-3, min(1.0 - 1e-3, float(np.mean(y))))
    w0[0] = math.log(mean_y / (1.0 - mean_y))
    res = minimize(_obj, w0, jac=True, method="L-BFGS-B", bounds=bounds)
    return float(res.x[0]), np.asarray(res.x[1:].copy(), dtype=np.float64)


def fit_monotone_glm_set(
    x_train: NDArray[np.float64],
    y_fail: NDArray[np.float64],
    y_bisy: NDArray[np.float64],
    y_pli: NDArray[np.float64],
    *,
    f4_col: int = 3,
    lam: float = 1.0,
) -> MonotoneGLMSet:
    """Fit smooth strictly convex monotone GLMs (Bernoulli, Poisson-exp, quasi-binomial)."""
    p = x_train.shape[1]
    cont_idx = tuple(c for c in range(p) if c != f4_col)
    mu_cont = np.array([float(np.mean(x_train[:, c])) for c in cont_idx], dtype=np.float64)
    sd_cont = np.array(
        [max(float(np.std(x_train[:, c])), MIN_CONT_FEATURE_SD) for c in cont_idx],
        dtype=np.float64,
    )
    stub = MonotoneGLMSet(
        cont_idx=cont_idx,
        f4_col=f4_col,
        mu_cont=mu_cont,
        sd_cont=sd_cont,
        lam=lam,
        beta0=0.0,
        beta=np.zeros(p, dtype=np.float64),
        alpha0=0.0,
        alpha=np.zeros(p, dtype=np.float64),
        gamma0=0.0,
        gamma=np.zeros(p, dtype=np.float64),
    )
    z_tr = standardize_features(x_train, stub)
    b0, b = _fit_logistic_monotone(z_tr, y_fail, lam, f4_col)
    a0, a = _fit_poisson_exp_monotone(z_tr, y_bisy, lam, f4_col)
    g0, g = _fit_quasibinomial_pli_monotone(z_tr, y_pli, lam, f4_col)
    return MonotoneGLMSet(
        cont_idx=cont_idx,
        f4_col=f4_col,
        mu_cont=mu_cont,
        sd_cont=sd_cont,
        lam=lam,
        beta0=b0,
        beta=b,
        alpha0=a0,
        alpha=a,
        gamma0=g0,
        gamma=g,
    )


def predict_monotone_glms(
    model: MonotoneGLMSet,
    features: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Predict (P_fail, BiSyRMSD_hat, lDDT_PLI_hat) from a calibrated MonotoneGLMSet."""
    z_mat = standardize_features(features, model)
    p_hat = sigmoid(model.beta0 + z_mat @ model.beta)
    r_hat = np.asarray(
        np.exp(np.clip(model.alpha0 + z_mat @ model.alpha, EXP_CLIP_LO, EXP_CLIP_HI)),
        dtype=np.float64,
    )
    s_hat = sigmoid(model.gamma0 - z_mat @ model.gamma)
    return p_hat, r_hat, s_hat


def compute_auroc(y_true: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
    """Compute exact rank-based ROC-AUC."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def compute_ece(
    y_true: NDArray[np.float64],
    probs: NDArray[np.float64],
    *,
    n_bins: int = 10,
) -> float:
    """Compute equal-width 10-bin Expected Calibration Error."""
    p = np.clip(probs, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for b in range(n_bins):
        mask = (p >= edges[b]) & (p < edges[b + 1] if b < n_bins - 1 else p <= edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(p[mask])))
    return float(ece)


def compute_bss(y_true: NDArray[np.float64], probs: NDArray[np.float64]) -> float:
    """Compute Brier Skill Score relative to climatological base-rate predictor."""
    p = np.clip(probs, 0.0, 1.0)
    brier = float(np.mean((p - y_true) ** 2))
    base = float(np.mean(y_true))
    return 1.0 - brier / max(1e-12, base * (1.0 - base))


def safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Compute Spearman rank correlation returning 0.0 on constant inputs."""
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    val = float(spearmanr(x, y).statistic)
    return 0.0 if not math.isfinite(val) else val


def sha256_file(path: pathlib.Path) -> str:
    """Return hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
