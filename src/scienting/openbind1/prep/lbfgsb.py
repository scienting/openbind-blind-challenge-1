# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy box-projected two-loop L-BFGS optimizer for tethered soak relief."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def _numpy_lbfgsb_minimize(
    fun_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    *,
    max_iters: int = 160,
    gtol: float = 1e-5,
    memory: int = 10,
) -> tuple[np.ndarray, float, bool, int]:
    """Pure-NumPy box-projected two-loop L-BFGS optimizer."""
    n = len(x0)
    lo = np.full(n, -np.inf, dtype=np.float64)
    hi = np.full(n, np.inf, dtype=np.float64)
    if bounds is not None:
        for idx, (b_lo, b_hi) in enumerate(bounds):
            if b_lo is not None:
                lo[idx] = float(b_lo)
            if b_hi is not None:
                hi[idx] = float(b_hi)

    x = np.clip(np.asarray(x0, dtype=np.float64).copy(), lo, hi)
    f_val, grad = fun_and_grad(x)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    converged = False
    it = 0
    for step_idx in range(1, max_iters + 1):
        it = step_idx
        pg = grad.copy()
        pg = np.where((x <= lo + 1e-11) & (pg > 0.0), 0.0, pg)
        pg = np.where((x >= hi - 1e-11) & (pg < 0.0), 0.0, pg)
        if float(np.max(np.abs(pg))) <= gtol:
            converged = True
            break

        active_free = ~(((x <= lo + 1e-11) & (grad > 0.0)) | ((x >= hi - 1e-11) & (grad < 0.0)))
        q = pg.copy()
        m_cur = len(s_hist)
        alphas = np.zeros(m_cur, dtype=np.float64)
        for k in range(m_cur - 1, -1, -1):
            alphas[k] = rho_hist[k] * float(np.dot(s_hist[k], q))
            q -= alphas[k] * y_hist[k]
        if m_cur > 0:
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / max(yy, 1e-12)
            gamma = max(1e-6, min(1e4, gamma))
        else:
            gnorm = float(np.linalg.norm(pg))
            gamma = 1.0 / max(gnorm, 1.0)
        r = gamma * q
        for k in range(m_cur):
            beta = rho_hist[k] * float(np.dot(y_hist[k], r))
            r += s_hist[k] * (alphas[k] - beta)

        d = -np.where(active_free, r, 0.0)
        if float(np.dot(d, pg)) >= -1e-12:
            d = -pg

        step = 1.0
        accepted = False
        x_next = x
        f_next = f_val
        g_next = grad
        for _ in range(16):
            cand = np.clip(x + step * d, lo, hi)
            dx = cand - x
            f_try, g_try = fun_and_grad(cand)
            if math.isfinite(f_try) and f_try <= f_val + 1e-4 * float(np.dot(grad, dx)):
                x_next, f_next, g_next = cand, f_try, g_try
                accepted = True
                break
            step *= 0.5

        if not accepted:
            if s_hist:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                continue
            break

        s_vec = x_next - x
        y_vec = g_next - grad
        sy = float(np.dot(s_vec, y_vec))
        if sy > 1e-12 * float(np.dot(y_vec, y_vec) + 1e-16):
            if len(s_hist) >= memory:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / sy)

        if abs(f_val - f_next) < 1e-9 and float(np.linalg.norm(s_vec)) < 1e-7:
            x, f_val, grad = x_next, f_next, g_next
            converged = True
            break
        x, f_val, grad = x_next, f_next, g_next

    return x, float(f_val), converged, it
