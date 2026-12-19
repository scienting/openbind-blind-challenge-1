# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Prediction-interval diagnostics and selective risk-coverage / AURC / E-AURC primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]

DEFAULT_RISK_COVERAGES: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(19))
_PI_S = "coverage frac_below_lo frac_above_hi mean_width median_width winkler_score"
_RC_S = "coverage_target n_retained actual_coverage selective_fail_rate selective_pass_rate"
_PI_KEYS: tuple[str, ...] = tuple(_PI_S.split())
_RC_KEYS: tuple[str, ...] = tuple(_RC_S.split())


def _pair_1d(a: FloatArray, b: FloatArray, na: str, nb: str) -> tuple[FloatArray, FloatArray]:
    """Validate two equal-length 1-D finite float64 arrays."""
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if xa.ndim != 1 or xb.ndim != 1 or xa.size != xb.size:
        raise ValueError(f"{na} {xa.shape} and {nb} {xb.shape} must be equal-length 1-D arrays")
    if xa.size > 0 and not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise ValueError(f"{na} or {nb} contains non-finite values")
    return xa, xb


def compute_pi_diagnostics(
    y_obs: FloatArray, y_lo: FloatArray, y_hi: FloatArray, *, alpha: float = 0.10
) -> dict[str, float]:
    """Compute empirical coverage, tail miss fractions, widths, and Winkler interval score."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    yo, lo = _pair_1d(y_obs, y_lo, "y_obs", "y_lo")
    _, hi = _pair_1d(yo, y_hi, "y_obs", "y_hi")
    if yo.size == 0:
        return dict.fromkeys(_PI_KEYS, math.nan)
    if np.any(lo > hi + 1.0e-12):
        raise ValueError("y_lo exceeds y_hi for at least one observation")
    bel, abv, w = yo < lo, yo > hi, np.maximum(0.0, hi - lo)
    wink = w + (2.0 / alpha) * (np.maximum(0.0, lo - yo) + np.maximum(0.0, yo - hi))
    r1 = (float(np.mean((~bel) & (~abv))), float(np.mean(bel)), float(np.mean(abv)))
    r2 = (float(np.mean(w)), float(np.median(w)), float(np.mean(wink)))
    return dict(zip(_PI_KEYS, (*r1, *r2), strict=True))


def compute_risk_coverage_curve(
    y_fail: FloatArray, confidence: FloatArray, *, coverages: Sequence[float] | None = None
) -> tuple[list[dict[str, float]], float, float]:
    """Compute tie-invariant selective risk-coverage curve, discrete AURC, and excess E-AURC."""
    y, conf = _pair_1d(y_fail, confidence, "y_fail", "confidence")
    if (n := y.size) == 0:
        return ([], math.nan, math.nan)
    cov_grid = DEFAULT_RISK_COVERAGES if coverages is None else tuple(float(c) for c in coverages)
    if any(not (0.0 < c <= 1.0) for c in cov_grid):
        raise ValueError("coverage targets must lie in (0, 1]")
    yb, order = (y > 0.5).astype(np.float64), np.argsort(-conf, kind="mergesort")
    cs, ys = conf[order], yb[order]
    starts = np.flatnonzero(np.concatenate(([True], cs[1:] != cs[:-1])))
    counts = np.diff(np.concatenate((starts, [n])))
    y_exp = np.repeat(np.add.reduceat(ys, starts) / counts, counts)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks, o_risks = np.cumsum(y_exp) / ks, np.cumsum(np.sort(yb)) / ks
    aurc, aurc_o = float(np.mean(risks)), float(np.mean(o_risks))
    curve = [
        dict(zip(_RC_KEYS, (c, float(nr), nr / n, fr, 1.0 - fr), strict=True))
        for c in cov_grid
        for nr in (max(1, min(n, round(c * n))),)
        for fr in (float(risks[nr - 1]),)
    ]
    return (curve, aurc, float(aurc - aurc_o))
