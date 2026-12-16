# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Bessel-calibrated 2-level Track-2 LOSO bootstrap and bounded-pseudocount holo lDDT-LP draws."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.risk_triage.types import HoloClusterKernel, Track2EvalResult


def sample_holo_lp_mixture(
    lp_to_medoids: NDArray[np.float64],
    alpha_r: NDArray[np.float64],
    n_eff_holo: float,
    kernel: HoloClusterKernel,
    *,
    n_boot: int,
    rng: np.random.Generator,
    kappa0: float = 0.10,
) -> NDArray[np.float64]:
    """Sample bounded-pseudocount Law-of-Total-Variance lDDT-LP posterior-predictive draws."""
    conc = np.maximum(1e-6, n_eff_holo * alpha_r + kappa0 * kernel.pi0)
    alpha_b = rng.dirichlet(conc, size=n_boot)
    cdf = np.cumsum(alpha_b, axis=1)
    cdf[:, -1] = 1.0
    r_b = (rng.random(n_boot)[:, None] > cdf).sum(axis=1)
    means = lp_to_medoids[r_b]
    sds = np.sqrt(np.maximum(0.0, kernel.cluster_var[r_b]))
    return np.asarray(np.clip(means + rng.normal(0.0, 1.0, size=n_boot) * sds, 0.0, 1.0))


def aggregate_track2_with_bootstrap(
    ptx_clusters: Sequence[Sequence[tuple[float, float, float, float]]],
    of3_clusters: Sequence[Sequence[tuple[float, float, float, float]]],
    winner_engine: str | None,
    winner_cluster_idx: int | None,
    p_exc_draws: NDArray[np.float64],
    dr_exc_draws: NDArray[np.float64],
    dpli_exc_draws: NDArray[np.float64],
    *,
    r_t1: float,
    s_t1: float,
    mu_lp_holo: float,
    sigma_lp_tot_sq: float,
    lp_holo_draws: NDArray[np.float64],
    rng: np.random.Generator,
) -> Track2EvalResult:
    """Aggregate Track-2 LOSO star scores with MNAR sentinels and Bessel-calibrated bootstrap."""
    n_boot = len(p_exc_draws)
    ptx_loso = [list(c) for c in ptx_clusters]
    of3_loso = [list(c) for c in of3_clusters]
    uncorr_engine: str | None = None

    if (
        winner_engine == "protenix"
        and winner_cluster_idx is not None
        and 0 <= winner_cluster_idx < len(ptx_loso)
    ):
        if len(ptx_loso) >= 2:
            ptx_loso = [c for idx, c in enumerate(ptx_loso) if idx != winner_cluster_idx]
        else:
            uncorr_engine = "protenix"
            ptx_loso = []
    elif (
        winner_engine == "openfold3"
        and winner_cluster_idx is not None
        and 0 <= winner_cluster_idx < len(of3_loso)
    ):
        if len(of3_loso) >= 2:
            of3_loso = [c for idx, c in enumerate(of3_loso) if idx != winner_cluster_idx]
        else:
            uncorr_engine = "openfold3"
            of3_loso = []

    def _cmeans(clusters: list[list[tuple[float, float, float, float]]]) -> NDArray[np.float64]:
        if not clusters:
            return np.zeros((0, 4), dtype=np.float64)
        return np.array([np.mean(c, axis=0) for c in clusters], dtype=np.float64)

    m_ptx = _cmeans(ptx_loso)
    m_of3 = _cmeans(of3_loso)
    p_exc_pt = float(np.mean(p_exc_draws))
    dr_exc_pt = float(np.mean(dr_exc_draws))
    dpli_exc_pt = float(np.mean(dpli_exc_draws))

    has_ptx = len(m_ptx) >= 1
    has_of3 = len(m_of3) >= 1
    if has_ptx and has_of3:
        mnar_status = "OK"
        e_ptx = m_ptx.mean(axis=0)
        e_of3 = m_of3.mean(axis=0)
    elif uncorr_engine == "protenix" and has_of3:
        mnar_status = "UNCORROBORATED_WINNER"
        e_of3 = m_of3.mean(axis=0)
        e_ptx = np.array([max(float(e_of3[0]), p_exc_pt), e_of3[1], e_of3[2], e_of3[3]])
    elif uncorr_engine == "openfold3" and has_ptx:
        mnar_status = "UNCORROBORATED_WINNER"
        e_ptx = m_ptx.mean(axis=0)
        e_of3 = np.array([max(float(e_ptx[0]), p_exc_pt), e_ptx[1], e_ptx[2], e_ptx[3]])
    elif has_ptx and len(of3_clusters) == 0:
        mnar_status = "SINGLE_ENGINE_COLLAPSE"
        e_ptx = m_ptx.mean(axis=0)
        e_of3 = np.array(
            [
                1.0,
                max(float(e_ptx[1]), r_t1, 5.0),
                min(float(e_ptx[2]), s_t1, 0.30),
                min(float(e_ptx[3]), mu_lp_holo),
            ]
        )
    elif has_of3 and len(ptx_clusters) == 0:
        mnar_status = "SINGLE_ENGINE_COLLAPSE"
        e_of3 = m_of3.mean(axis=0)
        e_ptx = np.array(
            [
                1.0,
                max(float(e_of3[1]), r_t1, 5.0),
                min(float(e_of3[2]), s_t1, 0.30),
                min(float(e_of3[3]), mu_lp_holo),
            ]
        )
    else:
        mnar_status = "DUAL_ENGINE_COLLAPSE"
        sentinel = np.array([1.0, max(r_t1, 5.0), min(s_t1, 0.30), mu_lp_holo], dtype=np.float64)
        e_ptx, e_of3 = sentinel.copy(), sentinel.copy()

    p_ens = 0.5 * float(e_ptx[0] + e_of3[0])
    r_ens = 0.5 * float(e_ptx[1] + e_of3[1])
    pli_ens = 0.5 * float(e_ptx[2] + e_of3[2])
    q_lp_ens = 0.5 * float(e_ptx[3] + e_of3[3])

    p_hat = float(1.0 - (1.0 - p_ens) * (1.0 - p_exc_pt))
    r_hat = float(r_ens + dr_exc_pt)
    pli_hat = float(np.clip(pli_ens * (1.0 - dpli_exc_pt), 0.0, 1.0))

    if mnar_status == "DUAL_ENGINE_COLLAPSE":
        w_lp_ens = 0.0
    else:
        all_q = (
            np.concatenate([m_ptx[:, 3], m_of3[:, 3]])
            if (has_ptx or has_of3)
            else np.array([q_lp_ens])
        )
        sig_q_sq = float(np.var(all_q)) + 0.25 * float((e_ptx[3] - e_of3[3]) ** 2)
        prec_ens = 1.0 / (sig_q_sq + 1e-4)
        prec_holo = 1.0 / (sigma_lp_tot_sq + 1e-4)
        w_lp_ens = prec_ens / (prec_ens + prec_holo)
    lp_hat = float(np.clip(w_lp_ens * q_lp_ens + (1.0 - w_lp_ens) * mu_lp_holo, 0.0, 1.0))

    w_eng = rng.dirichlet([1.5, 1.5], size=n_boot)

    def _draw_u(m_cnt: int) -> NDArray[np.float64] | None:
        if m_cnt <= 0:
            return None
        if m_cnt == 1:
            return np.ones((n_boot, 1), dtype=np.float64)
        a_e = (m_cnt - 2.0) / float(m_cnt) if m_cnt >= 3 else 0.5
        return np.asarray(rng.dirichlet(np.full(m_cnt, a_e), size=n_boot), dtype=np.float64)

    u_ptx = _draw_u(len(m_ptx))
    u_of3 = _draw_u(len(m_of3))
    if u_ptx is not None:
        f_ptx_b = u_ptx @ m_ptx[:, 0]
    elif uncorr_engine == "protenix" and u_of3 is not None:
        f_ptx_b = np.maximum(u_of3 @ m_of3[:, 0], p_exc_draws)
    else:
        f_ptx_b = np.full(n_boot, float(e_ptx[0]))

    if u_of3 is not None:
        f_of3_b = u_of3 @ m_of3[:, 0]
    elif uncorr_engine == "openfold3" and u_ptx is not None:
        f_of3_b = np.maximum(u_ptx @ m_ptx[:, 0], p_exc_draws)
    else:
        f_of3_b = np.full(n_boot, float(e_of3[0]))

    p_fail_b = 1.0 - (1.0 - (w_eng[:, 0] * f_ptx_b + w_eng[:, 1] * f_of3_b)) * (1.0 - p_exc_draws)

    r_draw = np.zeros(n_boot, dtype=np.float64)
    p_draw = np.zeros(n_boot, dtype=np.float64)
    q_draw = np.zeros(n_boot, dtype=np.float64)

    def _draw_single(
        clusters: list[list[tuple[float, float, float, float]]],
        u_mat: NDArray[np.float64] | None,
        fallback: NDArray[np.float64],
        mask: NDArray[np.bool_],
    ) -> None:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return
        if not clusters or u_mat is None:
            r_draw[idxs], p_draw[idxs], q_draw[idxs] = fallback[1], fallback[2], fallback[3]
            return
        cdf = np.cumsum(u_mat[idxs], axis=1)
        cdf[:, -1] = 1.0
        chosen = (rng.random(len(idxs))[:, None] > cdf).sum(axis=1)
        for slot, b_i in enumerate(idxs):
            c_list = clusters[int(chosen[slot])]
            _, rv, pv, qv = c_list[int(rng.integers(0, len(c_list)))]
            r_draw[b_i], p_draw[b_i], q_draw[b_i] = rv, pv, qv

    choose_ptx = rng.random(n_boot) < w_eng[:, 0]
    if uncorr_engine == "protenix" and has_of3:
        _draw_single(of3_loso, u_of3, e_of3, np.ones(n_boot, dtype=np.bool_))
    elif uncorr_engine == "openfold3" and has_ptx:
        _draw_single(ptx_loso, u_ptx, e_ptx, np.ones(n_boot, dtype=np.bool_))
    else:
        _draw_single(ptx_loso, u_ptx, e_ptx, choose_ptx)
        _draw_single(of3_loso, u_of3, e_of3, ~choose_ptx)

    r_b = np.maximum(0.0, r_draw + dr_exc_draws)
    pli_b = np.clip(p_draw * (1.0 - dpli_exc_draws), 0.0, 1.0)
    lp_b = np.clip(np.where(rng.random(n_boot) < w_lp_ens, q_draw, lp_holo_draws), 0.0, 1.0)

    def _q90(arr: NDArray[np.float64], lo: float, hi: float | None) -> tuple[float, float]:
        q05, q95 = np.quantile(arr, [0.05, 0.95], method="weibull")
        return (max(lo, float(q05)), float(q95) if hi is None else min(hi, float(q95)))

    return Track2EvalResult(
        p_hat_fail=p_hat,
        p_fail_ci90=_q90(p_fail_b, 0.0, 1.0),
        bisy_hat=r_hat,
        bisy_pi90=_q90(r_b, 0.0, None),
        pli_hat=pli_hat,
        pli_pi90=_q90(pli_b, 0.0, 1.0),
        lp_hat=lp_hat,
        lp_pi90=_q90(lp_b, 0.0, 1.0),
        mnar_status=mnar_status,
        e_ptx_f=float(e_ptx[0]),
        e_of3_f=float(e_of3[0]),
        q_lp_ens=q_lp_ens,
    )
