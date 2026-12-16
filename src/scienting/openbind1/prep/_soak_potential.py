# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
r"""Smooth mixed MMFF94s/AMBER14 soak interaction potential, tether, and symmetric steric walls.

Implements Patch 1b nonbonded physics for `prep.soak.relax_ligand_in_soak_mmff94s`:
  - $C^2$ quintic switching $S(u)=1-10u^3+15u^4-6u^5$ over `[7.5, 8.5] A` applied smoothly to
    both LJ 12-6 and softened Coulomb $V_{\text{el}}(r)=83.015925\,q_i q_j/(r^2+0.36)$
    ($\varepsilon_{\text{eff}}(r)=4r+1.44/r$).
  - MMFF94s polar-H LJ floor (`sigma=2.3286 A`, `eps=0.021574 kcal/mol`; Halgren 1996b, DOI
    `10.1002/(SICI)1096-987X(199604)17:5/6<520::AID-JCC2>3.0.CO;2-W`) assigned to zero-LJ polar
    hydrogens before Lorentz-Berthelot mixing and `DARAD=0.80`/`DAEPS=0.50` scaling.
  - Symmetric H-to-heavy soft steric walls (`1.55 A` DA / `1.85 A` non-DA) and harmonic or
    opt-in flat-bottom heavy-atom positional tethering.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from scienting.openbind1.prep._soak_roles import (
    ELEM_LJ_FALLBACK,
    ELEM_RVDW,
    _classify_lig_hbond_roles,
    _classify_rec_hbond_roles,
    _extract_lig_mmff_nb,
)

__all__ = [
    "COULOMB_SOFT_PREFACTOR",
    "COULOMB_SOFT_R2_A2",
    "ELEM_LJ_FALLBACK",
    "ELEM_RVDW",
    "H_WALL_DA_FLOOR_A",
    "H_WALL_K_KCAL",
    "H_WALL_NONDA_FLOOR_A",
    "INTRA_HEAVY_FLOOR_A",
    "INTRA_HEAVY_K_KCAL",
    "LJ_CORE_SPLICE_FRAC",
    "MIN_DIST_EPS_A",
    "MMFF_DAEPS",
    "MMFF_DARAD",
    "POLAR_H_LJ_EPS_KCAL",
    "POLAR_H_LJ_RSTAR_A",
    "POLAR_H_LJ_SIGMA_A",
    "SOAK_CUTOFF_A",
    "SOAK_NEIGHBOR_PAD_A",
    "SOAK_SWITCH_ON_A",
    "_classify_lig_hbond_roles",
    "_classify_rec_hbond_roles",
    "_eval_heavy_tether_energy_and_grad",
    "_eval_soak_interaction_energy_and_grad",
    "_eval_steric_walls_energy_and_grad",
    "_extract_lig_mmff_nb",
    "_precompute_soak_pair_tables",
]

SOAK_SWITCH_ON_A: float = 7.5
SOAK_CUTOFF_A: float = 8.5
SOAK_NEIGHBOR_PAD_A: float = 11.0
COULOMB_SOFT_PREFACTOR: float = 83.015925  # 332.0637 / 4.0 kcal*A^2/(mol*e^2)
COULOMB_SOFT_R2_A2: float = 0.36  # 0.60^2 A^2 -> eps_eff(r) = 4r + 1.44/r
LJ_CORE_SPLICE_FRAC: float = 0.72  # C^1 linear core splice at r_lin = 0.72 * sigma_ij
MMFF_DARAD: float = 0.80  # Halgren (1996b) donor-acceptor radius scaling
MMFF_DAEPS: float = 0.50  # Halgren (1996b) donor-acceptor well-depth scaling
POLAR_H_LJ_RSTAR_A: float = 2.6138  # MMFF94s universal polar-H R* (A)
POLAR_H_LJ_SIGMA_A: float = 2.3286  # R* / 2^(1/6) (A)
POLAR_H_LJ_EPS_KCAL: float = 0.021574  # MMFF94s universal polar-H epsilon (kcal/mol)
H_WALL_DA_FLOOR_A: float = 1.55
H_WALL_NONDA_FLOOR_A: float = 1.85
H_WALL_K_KCAL: float = 40.0
INTRA_HEAVY_FLOOR_A: float = 2.15
INTRA_HEAVY_K_KCAL: float = 100.0
MIN_DIST_EPS_A: float = 1e-12
_LJ_EPS_ACTIVE_MIN: float = 1e-10
_QQ_ACTIVE_MIN: float = 1e-8


def _apply_polar_h_lj_floor(
    sig: np.ndarray,
    eps: np.ndarray,
    is_polar_h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign MMFF94s polar-H LJ floor to zero-LJ polar hydrogens before Lorentz-Berthelot."""
    sig_eff = np.asarray(sig, dtype=np.float64).copy()
    eps_eff = np.asarray(eps, dtype=np.float64).copy()
    zero_pol_h = (eps_eff <= 0.0) & is_polar_h
    sig_eff[zero_pol_h] = POLAR_H_LJ_SIGMA_A
    eps_eff[zero_pol_h] = POLAR_H_LJ_EPS_KCAL
    return sig_eff, eps_eff


def _precompute_soak_pair_tables(
    lig_q: np.ndarray,
    lig_sig: np.ndarray,
    lig_eps: np.ndarray,
    rec_q: np.ndarray,
    rec_sig: np.ndarray,
    rec_eps: np.ndarray,
    *,
    lig_is_polar_h: np.ndarray | None = None,
    lig_is_acceptor: np.ndarray | None = None,
    rec_is_polar_h: np.ndarray | None = None,
    rec_is_acceptor: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Precompute `(n_lig, n_rec)` Patch 1b LJ, polar-H floor, DARAD/DAEPS, and Coulomb tables.

    Args:
        lig_q: Ligand partial charges `(n_lig,)` in `e`.
        lig_sig: Ligand LJ sigmas `(n_lig,)` in `A`.
        lig_eps: Ligand LJ well depths `(n_lig,)` in `kcal/mol`.
        rec_q: Receptor partial charges `(n_rec,)` in `e`.
        rec_sig: Receptor LJ sigmas `(n_rec,)` in `A`.
        rec_eps: Receptor LJ well depths `(n_rec,)` in `kcal/mol`.
        lig_is_polar_h: Optional boolean mask `(n_lig,)` of ligand polar-H donors.
        lig_is_acceptor: Optional boolean mask `(n_lig,)` of ligand H-bond acceptors.
        rec_is_polar_h: Optional boolean mask `(n_rec,)` of receptor polar-H donors.
        rec_is_acceptor: Optional boolean mask `(n_rec,)` of receptor H-bond acceptors.

    Returns:
        Dictionary of `(n_lig, n_rec)` `float64`/`bool` pairwise arrays (`O(n_lig * n_rec)`).
    """
    n_l, n_r = len(lig_q), len(rec_q)
    l_pol_h = (
        np.zeros(n_l, dtype=bool)
        if lig_is_polar_h is None
        else np.asarray(lig_is_polar_h, dtype=bool)
    )
    l_acc = (
        np.zeros(n_l, dtype=bool)
        if lig_is_acceptor is None
        else np.asarray(lig_is_acceptor, dtype=bool)
    )
    r_pol_h = (
        np.zeros(n_r, dtype=bool)
        if rec_is_polar_h is None
        else np.asarray(rec_is_polar_h, dtype=bool)
    )
    r_acc = (
        np.zeros(n_r, dtype=bool)
        if rec_is_acceptor is None
        else np.asarray(rec_is_acceptor, dtype=bool)
    )

    lig_sig_eff, lig_eps_eff = _apply_polar_h_lj_floor(lig_sig, lig_eps, l_pol_h)
    rec_sig_eff, rec_eps_eff = _apply_polar_h_lj_floor(rec_sig, rec_eps, r_pol_h)
    is_da = (l_pol_h[:, None] & r_acc[None, :]) | (l_acc[:, None] & r_pol_h[None, :])

    sig_ij = 0.5 * (lig_sig_eff[:, None] + rec_sig_eff[None, :])
    eps_ij = np.sqrt(np.maximum(lig_eps_eff[:, None] * rec_eps_eff[None, :], 0.0))
    sig_ij = np.where(is_da, MMFF_DARAD * sig_ij, sig_ij)
    eps_ij = np.where(is_da, MMFF_DAEPS * eps_ij, eps_ij)

    r_lin = LJ_CORE_SPLICE_FRAC * sig_ij
    sr6_c = (1.0 / LJ_CORE_SPLICE_FRAC) ** 6
    sr12_c = sr6_c * sr6_c
    v_c = 4.0 * eps_ij * (sr12_c - sr6_c)
    dv_dr_c = 4.0 * eps_ij * (-12.0 * sr12_c + 6.0 * sr6_c) / np.maximum(r_lin, 1e-6)
    qq = np.asarray(lig_q, dtype=np.float64)[:, None] * np.asarray(rec_q, dtype=np.float64)[None, :]
    return {
        "sig_ij": sig_ij,
        "eps_ij": eps_ij,
        "has_lj": eps_ij > _LJ_EPS_ACTIVE_MIN,
        "is_da": is_da,
        "r_lin": r_lin,
        "v_c": v_c,
        "dv_dr_c": dv_dr_c,
        "has_el": np.abs(qq) > _QQ_ACTIVE_MIN,
        "c_val": COULOMB_SOFT_PREFACTOR * qq,
    }


def _eval_soak_interaction_energy_and_grad(
    x: np.ndarray,
    rec_xyz: np.ndarray,
    tables: dict[str, np.ndarray],
) -> tuple[float, np.ndarray]:
    r"""Evaluate $C^2$-switched LJ 12-6 + softened Coulomb ($\varepsilon_{\text{eff}}=4r+1.44/r$).

    Applies quintic switch $S(u)=1-10u^3+15u^4-6u^5$ over `[7.5, 8.5] A` with exact analytic
    product-rule gradient $\nabla_{\mathbf{x}_i}E = (S V'/r + S' V/r)(\mathbf{x}_i-\mathbf{x}_j)$.

    Args:
        x: Ligand coordinates `(n_lig, 3)` in `A` (`float64`).
        rec_xyz: Receptor coordinates `(n_rec, 3)` in `A` (`float64`).
        tables: Pairwise table dict returned by `_precompute_soak_pair_tables`.

    Returns:
        Tuple `(energy_kcal, grad_kcal_per_a)` with `grad` shape `(n_lig, 3)`.
    """
    if len(rec_xyz) == 0:
        return 0.0, np.zeros_like(x, dtype=np.float64)

    diff = x[:, None, :] - rec_xyz[None, :, :]
    r2 = np.sum(diff * diff, axis=-1, dtype=np.float64)
    r = np.sqrt(np.maximum(r2, MIN_DIST_EPS_A * MIN_DIST_EPS_A))
    within_cut = r < SOAK_CUTOFF_A

    sw = np.where(within_cut, 1.0, 0.0)
    dsw_dr = np.zeros_like(r)
    in_sw = (r > SOAK_SWITCH_ON_A) & within_cut
    if np.any(in_sw):
        inv_w = 1.0 / (SOAK_CUTOFF_A - SOAK_SWITCH_ON_A)
        u = (r[in_sw] - SOAK_SWITCH_ON_A) * inv_w
        u2 = u * u
        u3, u4 = u2 * u, u2 * u2
        sw[in_sw] = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u4 * u
        dsw_dr[in_sw] = (-30.0 * u2 + 60.0 * u3 - 30.0 * u4) * inv_w

    sig_ij, eps_ij, r_lin = tables["sig_ij"], tables["eps_ij"], tables["r_lin"]
    active_lj = tables["has_lj"] & within_cut
    e_lj = 0.0
    grad_coeff = np.zeros_like(r)

    if np.any(active_lj):
        in_core, out_core = active_lj & (r < r_lin), active_lj & (r >= r_lin)
        if np.any(out_core):
            r_o, sw_o, dsw_o = r[out_core], sw[out_core], dsw_dr[out_core]
            sr6 = (sig_ij[out_core] / r_o) ** 6
            sr12, e4 = sr6 * sr6, 4.0 * eps_ij[out_core]
            v_o = e4 * (sr12 - sr6)
            dv_over_r = e4 * (-12.0 * sr12 + 6.0 * sr6) / (r_o * r_o)
            e_lj += float(np.sum(sw_o * v_o, dtype=np.float64))
            grad_coeff[out_core] += sw_o * dv_over_r + dsw_o * (v_o / r_o)
        if np.any(in_core):
            r_i, sw_i, dsw_i = r[in_core], sw[in_core], dsw_dr[in_core]
            dv = tables["dv_dr_c"][in_core]
            v_i = tables["v_c"][in_core] + dv * (r_i - r_lin[in_core])
            e_lj += float(np.sum(sw_i * v_i, dtype=np.float64))
            grad_coeff[in_core] += sw_i * (dv / r_i) + dsw_i * (v_i / r_i)

    active_el = tables["has_el"] & within_cut
    e_el = 0.0
    if np.any(active_el):
        r_e, sw_e, dsw_e = r[active_el], sw[active_el], dsw_dr[active_el]
        denom = r2[active_el] + COULOMB_SOFT_R2_A2
        cv = tables["c_val"][active_el]
        v_e = cv / denom
        e_el = float(np.sum(sw_e * v_e, dtype=np.float64))
        grad_coeff[active_el] += sw_e * (-2.0 * cv / (denom * denom)) + dsw_e * (v_e / r_e)

    grad: np.ndarray = np.sum(grad_coeff[:, :, None] * diff, axis=1, dtype=np.float64)
    return float(e_lj + e_el), grad


def _eval_heavy_tether_energy_and_grad(
    x_heavy: np.ndarray,
    x0_heavy: np.ndarray,
    k_tether: float,
    tether_wall_a: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Evaluate harmonic (`tether_wall_a == 0`) or flat-bottom heavy-atom tether in `kcal/mol`."""
    if k_tether <= 0.0 or len(x_heavy) == 0:
        return 0.0, np.zeros_like(x_heavy, dtype=np.float64)
    dx = x_heavy - x0_heavy
    if tether_wall_a <= 0.0:
        return 0.5 * k_tether * float(np.sum(dx * dx, dtype=np.float64)), k_tether * dx
    dist = np.sqrt(np.sum(dx * dx, axis=-1, dtype=np.float64))
    excess = np.maximum(dist - tether_wall_a, 0.0)
    active = excess > 0.0
    if not np.any(active):
        return 0.0, np.zeros_like(x_heavy, dtype=np.float64)
    safe_dist = np.maximum(dist, MIN_DIST_EPS_A)
    e_tether = 0.5 * k_tether * float(np.sum(excess[active] ** 2, dtype=np.float64))
    return e_tether, np.where(active, k_tether * excess / safe_dist, 0.0)[:, None] * dx


def _add_inter_wall(
    grad: np.ndarray,
    lig_idx: np.ndarray,
    x: np.ndarray,
    ref_xyz: np.ndarray,
    floor: np.ndarray,
    k_wall: float,
) -> float:
    """Accumulate quadratic steric wall energy and gradient for `(lig_idx, ref_xyz)` pairs."""
    if len(lig_idx) == 0 or len(ref_xyz) == 0:
        return 0.0
    diff = x[lig_idx, None, :] - ref_xyz[None, :, :]
    dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1, dtype=np.float64), MIN_DIST_EPS_A**2))
    pen = floor - dist
    mask = pen > 0.0
    if not np.any(mask):
        return 0.0
    coeff = np.where(mask, -k_wall * pen / dist, 0.0)
    grad[lig_idx] += np.sum(coeff[:, :, None] * diff, axis=1, dtype=np.float64)
    return 0.5 * k_wall * float(np.sum(pen[mask] ** 2, dtype=np.float64))


def _eval_steric_walls_energy_and_grad(
    x: np.ndarray,
    heavy_idx: np.ndarray,
    h_idx: np.ndarray,
    rec_heavy_xyz: np.ndarray,
    rec_h_xyz: np.ndarray,
    rsum_hh: np.ndarray,
    h_floor_lh: np.ndarray,
    h_floor_lheavy: np.ndarray,
    hi_i: np.ndarray,
    hi_j: np.ndarray,
    vdw_ratio_target: float,
    k_vdw_wall: float,
) -> tuple[float, np.ndarray]:
    """Evaluate intermolecular heavy/symmetric-H walls and intramolecular 1-4+ heavy wall."""
    grad = np.zeros_like(x, dtype=np.float64)
    e_wall = _add_inter_wall(
        grad, heavy_idx, x, rec_heavy_xyz, vdw_ratio_target * rsum_hh, k_vdw_wall
    )
    e_wall += _add_inter_wall(grad, h_idx, x, rec_heavy_xyz, h_floor_lh, H_WALL_K_KCAL)
    e_wall += _add_inter_wall(grad, heavy_idx, x, rec_h_xyz, h_floor_lheavy, H_WALL_K_KCAL)
    if len(hi_i) > 0:
        diff_nb = x[hi_i] - x[hi_j]
        d_nb = np.sqrt(
            np.maximum(np.sum(diff_nb * diff_nb, axis=-1, dtype=np.float64), MIN_DIST_EPS_A**2)
        )
        pen_nb = INTRA_HEAVY_FLOOR_A - d_nb
        mask_nb = pen_nb > 0.0
        if np.any(mask_nb):
            e_wall += (
                0.5 * INTRA_HEAVY_K_KCAL * float(np.sum(pen_nb[mask_nb] ** 2, dtype=np.float64))
            )
            g_pair = np.where(mask_nb, -INTRA_HEAVY_K_KCAL * pen_nb / d_nb, 0.0)[:, None] * diff_nb
            np.add.at(grad, hi_i, g_pair)
            np.add.at(grad, hi_j, -g_pair)
    return e_wall, grad


def _make_soak_meta(
    *,
    relaxed_ok: bool,
    e_inter: float,
    e_strain: float,
    disp_rmsd: float,
    max_stretch: float,
    stereo_ok: bool,
    iters: int,
    evals: int,
    conv: bool,
    t0: float,
) -> dict[str, Any]:
    """Assemble standardized telemetry dict returned by `relax_ligand_in_soak_mmff94s`."""
    return {
        "relaxed_ok": bool(relaxed_ok),
        "e_inter_kcal": round(float(e_inter), 4),
        "e_strain_kcal": round(float(e_strain), 4),
        "e_total_soak_kcal": round(float(e_inter + e_strain), 4),
        "heavy_rmsd_disp_a": round(float(disp_rmsd), 4),
        "max_bond_stretch_a": round(float(max_stretch), 4),
        "stereo_ok": bool(stereo_ok),
        "lbfgs_iters": int(iters),
        "lbfgs_evals": int(evals),
        "lbfgs_converged": bool(conv),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
