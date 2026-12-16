# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Frozen monotonic HPD_geom, space-group-gated CLASH_SYM_bb, and calibration (DEF-507/509)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import gemmi
import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.scoring import _is_aa
from scienting.openbind1.stage0_audit.types import (
    BLPR_TYR130_MAX_A,
    CLASH_ASU_MAX_A,
    CLASH_SYM_BB_MAX_A,
    CONFIRMED_P4322_SPACEGROUP,
    MAX_HOLO154_NATIVE_FPR,
    SYMMETRY_BACKBONE_ATOMS,
    HardDefectFlags,
    Stage0AuditError,
)
from scienting.openbind1.structure_analysis.alignment import select_best_altloc_heavy_atoms

FloatArray = NDArray[np.float64]


def extract_symmetry_wall_backbone_coords(st: gemmi.Structure) -> FloatArray:
    """Extract altloc-deduplicated amino-acid backbone ``{N, CA, C, O}`` coords from a symwall."""
    if len(st) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    pts: list[FloatArray] = []
    for ch in st[0]:
        for res in ch:
            if not _is_aa(res):
                continue
            heavy = select_best_altloc_heavy_atoms(res)
            for aname in sorted(SYMMETRY_BACKBONE_ATOMS):
                entry = heavy.get(aname)
                if entry is not None:
                    pts.append(entry[0])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(pts, axis=0).astype(np.float64)


def _validate_coord_matrix(arr: FloatArray, name: str, *, allow_empty: bool) -> FloatArray:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != 3 or ((not allow_empty) and mat.shape[0] == 0):
        msg = f"Expected {'(M, 3)' if allow_empty else 'non-empty (N, 3)'} {name}, got {mat.shape}"
        raise Stage0AuditError(msg)
    if not np.all(np.isfinite(mat)):
        msg = f"Non-finite coordinates passed in {name}"
        raise Stage0AuditError(msg)
    return mat


def _normalize_space_group(space_group: str | None) -> str | None:
    if space_group is None:
        return None
    normalized = " ".join(space_group.strip().upper().split())
    return normalized or None


def evaluate_hard_geometric_defects(
    *,
    ligand_coords: FloatArray,
    a_nd_pose_indices: frozenset[int],
    tyr130_o_coord: FloatArray | None,
    receptor_asu_heavy_coords: FloatArray,
    confirmed_space_group: str | None,
    sym_wall_backbone_coords: FloatArray | None = None,
    pb_all_pass: bool | None = None,
) -> HardDefectFlags:
    """Evaluate frozen a priori monotonic ``HPD_geom`` (and optional ``HPD_pred``).

    ``CLASH_SYM_bb`` is evaluated strictly against symmetry-mate backbone ``{N, CA, C, O}``
    atoms and ONLY when ``confirmed_space_group == 'P 43 2 2'`` (unconditionally ``False`` on
    ``P 43 21 2`` polymorphs and all unknown-space-group blind predictions, closing DEF-507).
    """
    lig = _validate_coord_matrix(ligand_coords, "ligand_coords", allow_empty=False)
    rec = _validate_coord_matrix(
        receptor_asu_heavy_coords, "receptor_asu_heavy_coords", allow_empty=True
    )
    tyr_vec: FloatArray | None = None
    if tyr130_o_coord is not None:
        tyr_arr = np.asarray(tyr130_o_coord, dtype=np.float64)
        if tyr_arr.shape != (3,):
            msg = f"Expected shape (3,) tyr130_o_coord, got {tyr_arr.shape}"
            raise Stage0AuditError(msg)
        if not np.all(np.isfinite(tyr_arr)):
            msg = "Non-finite tyr130_o_coord passed to evaluate_hard_geometric_defects"
            raise Stage0AuditError(msg)
        tyr_vec = tyr_arr

    sym_mat: FloatArray | None = None
    if sym_wall_backbone_coords is not None:
        sym_mat = _validate_coord_matrix(
            sym_wall_backbone_coords, "sym_wall_backbone_coords", allow_empty=True
        )

    if any(i < 0 or i >= lig.shape[0] for i in a_nd_pose_indices):
        msg = f"a_nd_pose_indices out of bounds for ligand with {lig.shape[0]} atoms"
        raise Stage0AuditError(msg)

    if tyr_vec is not None and a_nd_pose_indices:
        a_pts = lig[sorted(a_nd_pose_indices)]
        min_blpr = float(np.min(np.linalg.norm(a_pts - tyr_vec[None, :], axis=-1)))
        blpr_flag = min_blpr < BLPR_TYR130_MAX_A
    else:
        min_blpr = float("inf")
        blpr_flag = False

    if rec.shape[0] > 0:
        d_asu = np.linalg.norm(lig[:, None, :] - rec[None, :, :], axis=-1)
        min_asu = float(np.min(d_asu))
        clash_asu = min_asu < CLASH_ASU_MAX_A
    else:
        min_asu = float("inf")
        clash_asu = False

    norm_sg = _normalize_space_group(confirmed_space_group)
    if norm_sg == CONFIRMED_P4322_SPACEGROUP and sym_mat is not None and sym_mat.shape[0] > 0:
        d_sym = np.linalg.norm(lig[:, None, :] - sym_mat[None, :, :], axis=-1)
        min_sym = float(np.min(d_sym))
        clash_sym_bb = min_sym < CLASH_SYM_BB_MAX_A
    else:
        min_sym = float("inf")
        clash_sym_bb = False

    return HardDefectFlags(
        blpr_tyr130=blpr_flag,
        min_blpr_dist_a=min_blpr,
        clash_asu=clash_asu,
        min_asu_dist_a=min_asu,
        clash_sym_bb=clash_sym_bb,
        min_sym_bb_dist_a=min_sym,
        pb_all_pass=pb_all_pass,
    )


@dataclass(frozen=True, slots=True)
class FrozenCalibrationReport:
    """Monotonic frozen-predicate calibration audit on native crystal suites (closes DEF-509)."""

    n_crystals: int
    n_hpd_geom_fp: int
    fpr_hpd_geom: float
    n_blpr_fp: int
    n_clash_asu_fp: int
    n_clash_sym_bb_fp: int
    passed: bool


def evaluate_frozen_native_calibration(
    crystal_flags: Sequence[HardDefectFlags],
    *,
    max_fpr: float = MAX_HOLO154_NATIVE_FPR,
) -> FrozenCalibrationReport:
    """Audit frozen monotonic ``HPD_geom`` FPR with zero post-hoc per-term disabling (DEF-509)."""
    n_total = len(crystal_flags)
    if n_total == 0:
        msg = "Cannot calibrate HPD_geom on an empty native crystal suite"
        raise Stage0AuditError(msg)
    n_hpd = sum(1 for f in crystal_flags if f.hpd_geom)
    n_blpr = sum(1 for f in crystal_flags if f.blpr_tyr130)
    n_asu = sum(1 for f in crystal_flags if f.clash_asu)
    n_sym = sum(1 for f in crystal_flags if f.clash_sym_bb)
    fpr = float(n_hpd) / float(n_total)
    return FrozenCalibrationReport(
        n_crystals=n_total,
        n_hpd_geom_fp=n_hpd,
        fpr_hpd_geom=fpr,
        n_blpr_fp=n_blpr,
        n_clash_asu_fp=n_asu,
        n_clash_sym_bb_fp=n_sym,
        passed=(fpr <= max_fpr),
    )
