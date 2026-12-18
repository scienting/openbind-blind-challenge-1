# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy and stdlib statistical primitives for blind-challenge post-mortem evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type MetricFn = Callable[[FloatArray, FloatArray], float]

DEFAULT_LOGLOSS_EPS = 1.0e-12
DEFAULT_RECAL_EPS = DEFAULT_RECAL_RIDGE = 1.0e-6
DEFAULT_WILSON_Z95, FISHER_PROB_REL_TOL = 1.959963984540054, 1.0 + 1.0e-12
DEFAULT_RANDOM_SEED, MIN_VARIANCE_EPS = 20261218, 1.0e-15
SIGMOID_CLIP_BOUND, PROB_DOMAIN_TOL = 30.0, 1.0e-9
DEFAULT_RISK_COVERAGES = tuple(round(0.10 + 0.05 * i, 2) for i in range(19))
_PI_S = "coverage frac_below_lo frac_above_hi mean_width median_width winkler_score"
_RC_S = "coverage_target n_retained actual_coverage selective_fail_rate selective_pass_rate"
_PI_KEYS, _RC_KEYS = tuple(_PI_S.split()), tuple(_RC_S.split())


def _pair(a: FloatArray, b: FloatArray, na: str, nb: str) -> tuple[FloatArray, FloatArray]:
    """Validate two equal-length 1-D finite float64 arrays."""
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if xa.ndim != 1 or xb.ndim != 1 or xa.size != xb.size:
        raise ValueError(f"{na} {xa.shape} and {nb} {xb.shape} must be equal-length 1-D arrays")
    if xa.size > 0 and not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise ValueError(f"{na} or {nb} contains non-finite values")
    return xa, xb


def _probs(p: FloatArray) -> FloatArray:
    """Validate probabilities lie in [0, 1] within floating-point tolerance."""
    if p.size > 0 and (
        float(np.min(p)) < -PROB_DOMAIN_TOL or float(np.max(p)) > 1.0 + PROB_DOMAIN_TOL
    ):
        raise ValueError(f"probs outside [0, 1]: [{float(np.min(p)):.4g}, {float(np.max(p)):.4g}]")
    return np.clip(p, 0.0, 1.0)


def _average_ranks(arr: FloatArray) -> FloatArray:
    """Compute 1-based average ranks with exact tie handling in O(n log n)."""
    order = np.argsort(arr, kind="mergesort")
    sv = arr[order]
    starts = np.flatnonzero(np.concatenate(([True], sv[1:] != sv[:-1])))
    ends = np.concatenate((starts[1:], [arr.size]))
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[order] = np.repeat(0.5 * (starts + 1 + ends), ends - starts)
    return ranks


def compute_auroc(y_true: FloatArray, scores: FloatArray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC; returns ``nan`` on single-class inputs."""
    y, s = _pair(y_true, scores, "y_true", "scores")
    pos = y > 0.5
    n_pos = int(np.sum(pos))
    if n_pos == 0 or n_pos == y.size:
        return math.nan
    u = float(np.sum(_average_ranks(s)[pos])) - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * (y.size - n_pos)))


def compute_auprc(y_true: FloatArray, scores: FloatArray) -> float:
    """Compute tie-invariant exact average precision; returns ``nan`` if 0 positives."""
    y, s = _pair(y_true, scores, "y_true", "scores")
    yb = (y > 0.5).astype(np.float64)
    n_pos = float(np.sum(yb))
    if y.size == 0 or n_pos <= 0.0:
        return math.nan
    order = np.argsort(-s, kind="mergesort")
    ss, ys = s[order], yb[order]
    end_idx = np.flatnonzero(np.concatenate((ss[:-1] != ss[1:], [True])))
    cum_tp = np.cumsum(ys)[end_idx]
    return float(np.sum((np.diff(cum_tp, prepend=0.0) / n_pos) * (cum_tp / (end_idx + 1.0))))


def compute_brier(y_true: FloatArray, probs: FloatArray) -> float:
    """Compute mean squared probability error (Brier score)."""
    y, p = _pair(y_true, probs, "y_true", "probs")
    return math.nan if y.size == 0 else float(np.mean((_probs(p) - y) ** 2))


def compute_bss(y_true: FloatArray, probs: FloatArray) -> float:
    """Compute Brier Skill Score relative to climatology ``p_bar * (1 - p_bar)``."""
    y, p = _pair(y_true, probs, "y_true", "probs")
    if y.size == 0:
        return math.nan
    p_bar = float(np.mean(y))
    denom = p_bar * (1.0 - p_bar)
    return math.nan if denom <= 0.0 else float(1.0 - float(np.mean((_probs(p) - y) ** 2)) / denom)


def compute_logloss(
    y_true: FloatArray, probs: FloatArray, *, eps: float = DEFAULT_LOGLOSS_EPS
) -> float:
    """Compute binary cross-entropy log-loss with symmetric probability clipping."""
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must lie in (0, 0.5), got {eps}")
    y, p_raw = _pair(y_true, probs, "y_true", "probs")
    if y.size == 0:
        return math.nan
    p = np.clip(_probs(p_raw), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _ece_from_edges(y: FloatArray, p: FloatArray, edges: FloatArray) -> float:
    """Compute weighted bin calibration gap across sorted bin edges."""
    if edges.size <= 1:
        return abs(float(np.mean(y)) - float(np.mean(p)))
    ece, n_f, n_int = 0.0, float(y.size), edges.size - 1
    for b in range(n_int):
        mask = (p >= edges[b]) & (p <= edges[b + 1] if b == n_int - 1 else p < edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n_f) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def compute_ece_uniform(y_true: FloatArray, probs: FloatArray, *, n_bins: int = 10) -> float:
    """Compute equal-width Expected Calibration Error over ``n_bins`` bins in [0, 1]."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y, p = _pair(y_true, probs, "y_true", "probs")
    return math.nan if y.size == 0 else _ece_from_edges(y, _probs(p), np.linspace(0, 1, n_bins + 1))


def compute_ece_adaptive(y_true: FloatArray, probs: FloatArray, *, n_bins: int = 10) -> float:
    """Compute tie-invariant equal-mass quantile Expected Calibration Error."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y, p_raw = _pair(y_true, probs, "y_true", "probs")
    if y.size == 0:
        return math.nan
    p = _probs(p_raw)
    return _ece_from_edges(y, p, np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))))


def compute_spearman_rho(x: FloatArray, y: FloatArray) -> float:
    """Compute exact tie-corrected Spearman rank correlation; ``nan`` if n < 3 or constant."""
    xa, yb = _pair(x, y, "x", "y")
    if xa.size < 3:
        return math.nan
    dx, dy = _average_ranks(xa), _average_ranks(yb)
    dx, dy = dx - float(np.mean(dx)), dy - float(np.mean(dy))
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= MIN_VARIANCE_EPS:
        return math.nan
    return float(np.clip(float(np.dot(dx, dy)) / denom, -1.0, 1.0))


def compute_kendall_tau_b(x: FloatArray, y: FloatArray) -> float:
    """Compute exact tie-corrected Kendall's tau-b; ``nan`` if n < 3 or constant."""
    xa, yb = _pair(x, y, "x", "y")
    n = xa.size
    if n < 3:
        return math.nan
    n_pairs = n * (n - 1) // 2
    _, xc = np.unique(xa, return_counts=True)
    _, yc = np.unique(yb, return_counts=True)
    tx, ty = int(np.sum(xc * (xc - 1) // 2)), int(np.sum(yc * (yc - 1) // 2))
    denom_sq = float((n_pairs - tx) * (n_pairs - ty))
    if denom_sq <= 0.0:
        return math.nan
    s = sum(
        int(np.sum(np.sign(xa[i + 1 :] - xa[i]) * np.sign(yb[i + 1 :] - yb[i])))
        for i in range(n - 1)
    )
    return float(s / math.sqrt(denom_sq))


def fit_logistic_recalibration(
    y_true: FloatArray, probs: FloatArray, *, eps: float = DEFAULT_RECAL_EPS
) -> tuple[float, float]:
    """Fit ``logit(P(y=1)) = a + b * logit(clip(p, eps, 1 - eps))`` via damped Newton IRLS."""
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must lie in (0, 0.5), got {eps}")
    y, p_raw = _pair(y_true, probs, "y_true", "probs")
    p = np.clip(_probs(p_raw), eps, 1.0 - eps)
    n_pos = int(np.sum(y > 0.5))
    if y.size < 2 or n_pos == 0 or n_pos == y.size:
        return (math.nan, math.nan)
    x = np.log(p / (1.0 - p))
    if float(np.std(x)) <= MIN_VARIANCE_EPS:
        return (math.nan, math.nan)
    r, a, b = DEFAULT_RECAL_RIDGE, 0.0, 1.0
    cur = float(np.sum(np.logaddexp(0.0, x) - y * x) + 0.5 * r)
    for _ in range(100):
        pr = 1.0 / (1.0 + np.exp(-np.clip(a + b * x, -SIGMOID_CLIP_BOUND, SIGMOID_CLIP_BOUND)))
        w, diff = pr * (1.0 - pr), pr - y
        g0, g1 = float(np.sum(diff)) + r * a, float(np.dot(diff, x)) + r * b
        h00, h01, h11 = float(np.sum(w)) + r, float(np.dot(w, x)), float(np.dot(w, x * x)) + r
        det = h00 * h11 - h01 * h01
        if det <= 0.0:
            break
        da, db, step = (h11 * g0 - h01 * g1) / det, (-h01 * g0 + h00 * g1) / det, 1.0
        while step >= 1.0e-8:
            na, nb = a - step * da, b - step * db
            eta = na + nb * x
            cand = float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + 0.5 * r * (na * na + nb * nb)
            if cand <= cur + 1.0e-12:
                a, b, cur = na, nb, cand
                break
            step *= 0.5
        if max(abs(step * da), abs(step * db)) < 1.0e-10:
            break
    return (float(a), float(b))


def wilson_ci95(k: int, n: int, *, z: float = DEFAULT_WILSON_Z95) -> tuple[float, float]:
    """Compute exact Wilson 95% confidence interval clipped to ``[0, 1]``."""
    if n < 0 or k < 0 or k > n or z <= 0.0:
        raise ValueError(f"Invalid Wilson CI arguments: k={k}, n={n}, z={z}")
    if n == 0:
        return (math.nan, math.nan)
    p, z2, nf = float(k) / float(n), z * z, float(n)
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)
    return (max(0.0, center - half), min(1.0, center + half))


def _log_choose(n: int, k: int) -> float:
    """Compute log binomial coefficient via ``math.lgamma``."""
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def exact_fisher_2x2(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Compute exact two-sided Fisher test returning ``(odds_ratio, two_sided_p_value)``."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"Fisher 2x2 counts must be non-negative, got ({a}, {b}, {c}, {d})")
    odds = (math.nan if a == 0 or d == 0 else math.inf) if b == 0 or c == 0 else (a * d) / (b * c)
    r1, r2, c1 = a + b, c + d, a + c
    if r1 + r2 == 0:
        return (math.nan, 1.0)
    ld = _log_choose(r1 + r2, c1)
    p_thr = math.exp(_log_choose(r1, a) + _log_choose(r2, c1 - a) - ld) * FISHER_PROB_REL_TOL
    p_sum = 0.0
    for x in range(max(0, c1 - r2), min(r1, c1) + 1):
        if (px := math.exp(_log_choose(r1, x) + _log_choose(r2, c1 - x) - ld)) <= p_thr:
            p_sum += px
    return (float(odds), min(1.0, p_sum))


def cochran_armitage_trend_test(
    k_list: Sequence[int], n_list: Sequence[int], scores: Sequence[float]
) -> tuple[float, float]:
    """Compute asymptotic Cochran-Armitage trend test returning ``(z_stat, two_sided_p)``."""
    if not (len(k_list) == len(n_list) == len(scores)) or len(k_list) < 2:
        raise ValueError("k_list, n_list, and scores must have equal length >= 2")
    k, n, t = (np.asarray(v, dtype=np.float64) for v in (k_list, n_list, scores))
    if np.any(n < 0) or np.any(k < 0) or np.any(k > n) or not np.all(np.isfinite(t)):
        raise ValueError("Invalid Cochran-Armitage counts or non-finite scores")
    tot_n, tot_k = float(np.sum(n)), float(np.sum(k))
    if tot_n <= 0.0 or tot_k <= 0.0 or tot_k >= tot_n:
        return (math.nan, math.nan)
    dt = t - float(np.dot(n, t)) / tot_n
    var = (tot_k / tot_n) * (1.0 - tot_k / tot_n) * float(np.dot(n, dt * dt))
    if var <= 0.0:
        return (math.nan, math.nan)
    z_stat = float(np.dot(k, dt)) / math.sqrt(var)
    return (z_stat, float(math.erfc(abs(z_stat) / math.sqrt(2.0))))


def phipson_smyth_permutation_pvalue(
    y_true: FloatArray, scores: FloatArray, *, n_perm: int = 1000, seed: int = DEFAULT_RANDOM_SEED
) -> float:
    """Compute one-sided Phipson-Smyth permutation p-value ``(b + 1) / (n_perm + 1)`` for AUROC."""
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")
    y, s = _pair(y_true, scores, "y_true", "scores")
    pos = y > 0.5
    n_pos = int(np.sum(pos))
    if n_pos == 0 or n_pos == y.size:
        return math.nan
    ranks, rng = _average_ranks(s), np.random.default_rng(seed)
    obs = float(np.sum(ranks[pos])) - 1.0e-12
    n_ge = sum(float(np.sum(ranks[rng.permutation(y.size)[:n_pos]])) >= obs for _ in range(n_perm))
    return float((n_ge + 1) / (n_perm + 1))


def _iter_cluster_resamples(
    clusters: Sequence[str], n_rows: int, n_boot: int, seed: int
) -> Iterator[NDArray[np.intp]]:
    """Yield ``n_boot`` index arrays resampling deterministically ordered clusters."""
    if n_boot < 1 or len(clusters) != n_rows:
        raise ValueError(f"Invalid bootstrap args: n_boot={n_boot}, len={len(clusters)}/{n_rows}")
    buckets: dict[str, list[int]] = {}
    for i, cid in enumerate(clusters):
        buckets.setdefault(str(cid), []).append(i)
    c_idx = [np.asarray(buckets[k], dtype=np.intp) for k in sorted(buckets)]
    rng, nc = np.random.default_rng(seed), len(c_idx)
    for _ in range(n_boot):
        yield np.concatenate([c_idx[int(c)] for c in rng.integers(0, nc, size=nc)])


def murcko_cluster_bootstrap_ci(
    y_true: FloatArray,
    scores: FloatArray,
    clusters: Sequence[str],
    metric_fn: MetricFn,
    *,
    n_boot: int = 1000,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[float, float]:
    """Compute 95% Murcko-scaffold cluster-bootstrap percentile CI ignoring NaN replicates."""
    y, s = _pair(y_true, scores, "y_true", "scores")
    if y.size == 0:
        return (math.nan, math.nan)
    res = _iter_cluster_resamples(clusters, y.size, n_boot, seed)
    vals = [v for idx in res if math.isfinite(v := float(metric_fn(y[idx], s[idx])))]
    if not vals:
        return (math.nan, math.nan)
    lo, hi = np.percentile(np.asarray(vals, dtype=np.float64), [2.5, 97.5])
    return (float(lo), float(hi))


def paired_murcko_bootstrap_delta(
    y_true: FloatArray,
    scores_a: FloatArray,
    scores_b: FloatArray,
    clusters: Sequence[str],
    metric_fn: MetricFn,
    *,
    n_boot: int = 1000,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[float, float, float, float]:
    """Compute paired Murcko-cluster bootstrap ``(delta_obs, ci95_lo, ci95_hi, two_sided_p)``."""
    y, sa = _pair(y_true, scores_a, "y_true", "scores_a")
    _, sb = _pair(y, scores_b, "y_true", "scores_b")
    va, vb = (float(metric_fn(y, sa)), float(metric_fn(y, sb))) if y.size else (math.nan, math.nan)
    if not (math.isfinite(va) and math.isfinite(vb)):
        return (math.nan, math.nan, math.nan, math.nan)
    deltas: list[float] = []
    for idx in _iter_cluster_resamples(clusters, y.size, n_boot, seed):
        da, db = float(metric_fn(y[idx], sa[idx])), float(metric_fn(y[idx], sb[idx]))
        if math.isfinite(da) and math.isfinite(db):
            deltas.append(da - db)
    if not deltas:
        return (va - vb, math.nan, math.nan, math.nan)
    arr = np.asarray(deltas, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_min = min(int(np.sum(arr <= 0.0)), int(np.sum(arr >= 0.0)))
    return (va - vb, float(lo), float(hi), float(min(1.0, 2.0 * (p_min + 1) / (arr.size + 1))))


def compute_pi_diagnostics(
    y_obs: FloatArray, y_lo: FloatArray, y_hi: FloatArray, *, alpha: float = 0.10
) -> dict[str, float]:
    """Compute empirical coverage, tail miss fractions, widths, and Winkler interval score."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    yo, lo = _pair(y_obs, y_lo, "y_obs", "y_lo")
    _, hi = _pair(yo, y_hi, "y_obs", "y_hi")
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
    """Compute tie-invariant selective risk-coverage curve, trapezoidal AURC, and excess E-AURC."""
    y, conf = _pair(y_fail, confidence, "y_fail", "confidence")
    n = y.size
    if n == 0:
        return ([], math.nan, math.nan)
    cov_grid = DEFAULT_RISK_COVERAGES if coverages is None else tuple(float(c) for c in coverages)
    yb = (y > 0.5).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    cs, ys = conf[order], yb[order]
    starts = np.flatnonzero(np.concatenate(([True], cs[1:] != cs[:-1])))
    counts = np.diff(np.concatenate((starts, [n])))
    y_exp = np.repeat(np.add.reduceat(ys, starts) / counts, counts)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks, o_risks = np.cumsum(y_exp) / ks, np.cumsum(np.sort(yb)) / ks
    aurc = float(risks[0]) if n == 1 else float(np.trapezoid(risks, ks / float(n)))
    aurc_o = float(o_risks[0]) if n == 1 else float(np.trapezoid(o_risks, ks / float(n)))
    if any(not (0.0 < c <= 1.0) for c in cov_grid):
        raise ValueError("coverage targets must lie in (0, 1]")
    curve: list[dict[str, float]] = []
    for c in cov_grid:
        nr = max(1, min(n, round(c * n)))
        fr = float(risks[nr - 1])
        curve.append(dict(zip(_RC_KEYS, (c, float(nr), float(nr) / n, fr, 1.0 - fr), strict=True)))
    return (curve, aurc, float(aurc - aurc_o))
