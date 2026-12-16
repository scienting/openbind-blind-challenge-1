# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Exact periodic 3D crystallographic solvent-channel clearance field and percolation analysis."""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from scienting.openbind1.structure_analysis.alignment import select_best_altloc_heavy_atoms
from scienting.openbind1.structure_analysis.geometry import FloatArray, vdw_radius_for_element
from scienting.openbind1.structure_analysis.types import (
    WATER_PROBE_RADIUS_A,
    StructureAnalysisError,
)

DEFAULT_GRID_SPACING_A: float = 0.5
MAX_CLEARANCE_STAMP_A: float = 16.0
DEFAULT_PROBE_RADII_A: tuple[float, ...] = (1.4, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
BOTTLENECK_STEP_A: float = 0.05
DEFAULT_CONNECTIVITY: int = 26
DEFAULT_POCKET_SEARCH_RADIUS_VOXELS: int = 1
_VALID_CONNECTIVITIES: frozenset[int] = frozenset({6, 26})
_HALF_OFFSETS_26: tuple[tuple[int, int, int], ...] = tuple(
    (du, dv, dw)
    for du, dv, dw in itertools.product((-1, 0, 1), repeat=3)
    if (du, dv, dw) > (0, 0, 0)
)
_STRUCT_6: NDArray[np.bool_] = np.asarray(ndimage.generate_binary_structure(3, 1), dtype=bool)
_STRUCT_26: NDArray[np.bool_] = np.asarray(ndimage.generate_binary_structure(3, 3), dtype=bool)


@dataclass(frozen=True, slots=True)
class PercolationMetrics:
    """Periodic 3D percolation and active-site accessibility metrics at one probe radius."""

    probe_radius_a: float
    open_volume_frac: float
    percolating_volume_frac: float
    percolates: bool
    percolation_axes: tuple[bool, bool, bool]
    pocket_reachable_from_bulk: bool


def compute_periodic_clearance_grid(
    st: gemmi.Structure,
    *,
    grid_spacing_a: float = DEFAULT_GRID_SPACING_A,
    max_clearance_a: float = MAX_CLEARANCE_STAMP_A,
) -> gemmi.FloatGrid:
    """Compute exact periodic Euclidean clearance radius (in A) from protein vdW surface.

    Deduplicates altlocs via ``select_best_altloc_heavy_atoms``, expands crystal symmetry and
    periodic images, and queries element-grouped ``cKDTree``s, clamped to ``[0, max_clearance_a]``.

    Args:
        st: Crystallographic structure with valid unit cell and space group.
        grid_spacing_a: Target isotropic grid spacing in Angstrom (> 0).
        max_clearance_a: Upper cap on stored clearance radius in Angstrom (> 0).

    Returns:
        Symmetrized ``gemmi.FloatGrid`` of clearance radii in Angstrom.

    Raises:
        StructureAnalysisError: If crystal cell, spacegroup, parameters, or protein are invalid.
    """
    if not st.cell.is_crystal():
        msg = f"Structure {st.name!r} has no crystallographic unit cell"
        raise StructureAnalysisError(msg)
    if grid_spacing_a <= 0.0 or max_clearance_a <= 0.0:
        msg = f"Invalid grid parameters: spacing={grid_spacing_a}, max_clearance={max_clearance_a}"
        raise StructureAnalysisError(msg)
    sg = st.find_spacegroup()
    if sg is None:
        msg = f"Could not resolve spacegroup {st.spacegroup_hm!r} for {st.name!r}"
        raise StructureAnalysisError(msg)

    asu_pts: list[FloatArray] = []
    asu_rads: list[float] = []
    for ch in st[0]:
        for res in ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            for xyz, elem, _, _ in select_best_altloc_heavy_atoms(res).values():
                asu_pts.append(xyz)
                asu_rads.append(vdw_radius_for_element(elem))
    if not asu_pts:
        msg = f"No protein heavy atoms found in {st.name!r}"
        raise StructureAnalysisError(msg)

    grid = gemmi.FloatGrid()
    grid.spacegroup = sg
    grid.unit_cell = st.cell
    grid.set_size_from_spacing(grid_spacing_a, gemmi.GridSizeRounding.Up)
    arr = np.array(grid, copy=False)
    nu, nv, nw = arr.shape

    orth_mat = np.array(st.cell.orth.mat.tolist(), dtype=np.float64)
    frac_mat = np.array(st.cell.frac.mat.tolist(), dtype=np.float64)
    asu_frac = np.array(asu_pts, dtype=np.float64) @ frac_mat.T
    rad_arr = np.array(asu_rads, dtype=np.float64)

    seitz_mats = [np.array(op.float_seitz(), dtype=np.float64) for op in sg.operations()]
    sym_fracs = [(asu_frac @ s[:3, :3].T + s[:3, 3][None, :]) % 1.0 for s in seitz_mats]
    uc_frac = np.vstack(sym_fracs)
    uc_rads = np.tile(rad_arr, len(sym_fracs))

    pads = (max_clearance_a + float(np.max(rad_arr))) * np.linalg.norm(frac_mat, axis=1) + 1.0e-6
    ranges = [range(-max(1, math.ceil(float(p))), max(1, math.ceil(float(p))) + 1) for p in pads]
    all_fracs: list[FloatArray] = []
    all_rads: list[FloatArray] = []
    for su, sv, sw in itertools.product(*ranges):
        shifted = uc_frac + np.array([su, sv, sw], dtype=np.float64)
        keep = np.all((shifted >= -pads) & (shifted <= 1.0 + pads), axis=1)
        if np.any(keep):
            all_fracs.append(shifted[keep])
            all_rads.append(uc_rads[keep])

    padded_cart = np.vstack(all_fracs) @ orth_mat.T
    padded_rads = np.concatenate(all_rads)
    trees = [
        (rval, cKDTree(padded_cart[np.abs(padded_rads - rval) < 1.0e-4]))
        for rval in sorted({round(float(r), 4) for r in padded_rads})
    ]

    fu, fv, fw = (np.arange(n, dtype=np.float64) / float(n) for n in (nu, nv, nw))
    gu, gv = np.meshgrid(fu, fv, indexing="ij")
    base_uv = gu[:, :, None] * orth_mat[:, 0] + gv[:, :, None] * orth_mat[:, 1]
    for wi in range(nw):
        pts = (base_uv + fw[wi] * orth_mat[:, 2]).reshape(-1, 3)
        c_slice = np.full(pts.shape[0], max_clearance_a, dtype=np.float64)
        for rval, tree in trees:
            dists, _ = tree.query(pts, distance_upper_bound=max_clearance_a + rval)
            np.minimum(c_slice, np.asarray(dists, dtype=np.float64) - rval, out=c_slice)
        arr[:, :, wi] = np.maximum(0.0, c_slice).astype(np.float32).reshape(nu, nv)

    grid.symmetrize_min()
    return grid


def _axis_wrap_slices(delta: int, n_ax: int) -> list[tuple[slice, slice, int]]:
    """Return interior and periodic-wrap slice pairs for one offset component."""
    if delta == 0:
        return [(slice(None), slice(None), 0)]
    if delta == 1:
        return [(slice(0, n_ax - 1), slice(1, n_ax), 0), (slice(n_ax - 1, n_ax), slice(0, 1), 1)]
    return [(slice(1, n_ax), slice(0, n_ax - 1), 0), (slice(0, 1), slice(n_ax - 1, n_ax), -1)]


def _collect_periodic_component_edges(
    labels: NDArray[np.int32],
    n_comp: int,
    *,
    connectivity: int,
) -> dict[int, set[tuple[int, int, int, int]]]:
    """Build component adjacency across periodic unit-cell faces, edges, and corners."""
    nu, nv, nw = labels.shape
    adj: dict[int, set[tuple[int, int, int, int]]] = {i: set() for i in range(1, n_comp + 1)}

    def _add_edges(a1: NDArray[np.int32], a2: NDArray[np.int32], su: int, sv: int, sw: int) -> None:
        mask = (a1 > 0) & (a2 > 0)
        if not np.any(mask):
            return
        for c1, c2 in np.unique(np.stack([a1[mask], a2[mask]], axis=1), axis=0):
            i1, i2 = int(c1), int(c2)
            adj[i1].add((i2, su, sv, sw))
            adj[i2].add((i1, -su, -sv, -sw))

    if connectivity == 6:
        _add_edges(labels[-1, :, :], labels[0, :, :], 1, 0, 0)
        _add_edges(labels[:, -1, :], labels[:, 0, :], 0, 1, 0)
        _add_edges(labels[:, :, -1], labels[:, :, 0], 0, 0, 1)
        return adj

    for du, dv, dw in _HALF_OFFSETS_26:
        opts = (_axis_wrap_slices(du, nu), _axis_wrap_slices(dv, nv), _axis_wrap_slices(dw, nw))
        for (s1_u, s2_u, su), (s1_v, s2_v, sv), (s1_w, s2_w, sw) in itertools.product(*opts):
            if su or sv or sw:
                _add_edges(labels[s1_u, s1_v, s1_w], labels[s2_u, s2_v, s2_w], su, sv, sw)
    return adj


def analyze_periodic_percolation(
    clearance_arr: NDArray[np.float32],
    *,
    probe_radius_a: float,
    pocket_voxel: tuple[int, int, int] | None = None,
    connectivity: int = DEFAULT_CONNECTIVITY,
    search_radius_voxels: int = DEFAULT_POCKET_SEARCH_RADIUS_VOXELS,
    spherical_search: bool = True,
) -> tuple[PercolationMetrics, NDArray[np.bool_]]:
    """Identify periodic percolating channels via ``scipy.ndimage.label`` + component shift-BFS.

    Args:
        clearance_arr: 3D array ``(nu, nv, nw)`` of clearance radii in Angstrom.
        probe_radius_a: Probe sphere radius in Angstrom.
        pocket_voxel: Optional ``(u, v, w)`` voxel inside the orthosteric active site.
        connectivity: Voxel neighborhood connectivity (``6`` face or ``26`` face/edge/corner).
        search_radius_voxels: Periodic neighborhood radius around ``pocket_voxel`` (>= 0).
        spherical_search: Restrict pocket neighborhood to Euclidean ball when ``True``.

    Returns:
        Tuple ``(PercolationMetrics, percolating_mask)``.

    Raises:
        StructureAnalysisError: If ``connectivity`` is not 6/26 or ``search_radius_voxels < 0``.
    """
    if connectivity not in _VALID_CONNECTIVITIES:
        msg = f"connectivity must be 6 or 26, got {connectivity}"
        raise StructureAnalysisError(msg)
    if search_radius_voxels < 0:
        msg = f"search_radius_voxels must be >= 0, got {search_radius_voxels}"
        raise StructureAnalysisError(msg)

    nu, nv, nw = clearance_arr.shape
    open_mask = clearance_arr >= np.float32(probe_radius_a)
    total_voxels = int(open_mask.size)
    open_count = int(np.count_nonzero(open_mask))
    if open_count == 0:
        m0 = PercolationMetrics(
            round(probe_radius_a, 2), 0.0, 0.0, False, (False, False, False), False
        )
        return m0, np.zeros_like(open_mask, dtype=bool)

    labels_raw, n_comp = ndimage.label(
        open_mask, structure=_STRUCT_26 if connectivity == 26 else _STRUCT_6
    )
    labels = np.asarray(labels_raw, dtype=np.int32)
    adj = _collect_periodic_component_edges(labels, int(n_comp), connectivity=connectivity)

    visited: dict[int, int] = {}
    shifts: dict[int, tuple[int, int, int]] = {}
    perc_comps: set[int] = set()
    any_axes = [False, False, False]
    super_id = 0
    for start in range(1, int(n_comp) + 1):
        if start in visited:
            continue
        super_id += 1
        visited[start] = super_id
        shifts[start] = (0, 0, 0)
        queue: deque[int] = deque([start])
        members = [start]
        comp_axes = [False, False, False]
        while queue:
            cur = queue.popleft()
            cu, cv, cw = shifts[cur]
            for nxt, du, dv, dw in adj[cur]:
                ns = (cu + du, cv + dv, cw + dw)
                if nxt not in visited:
                    visited[nxt] = super_id
                    shifts[nxt] = ns
                    queue.append(nxt)
                    members.append(nxt)
                elif visited[nxt] == super_id:
                    os = shifts[nxt]
                    comp_axes = [a or (n != o) for a, n, o in zip(comp_axes, ns, os, strict=True)]
        if any(comp_axes):
            any_axes = [a or b for a, b in zip(any_axes, comp_axes, strict=True)]
            perc_comps.update(members)

    lut = np.zeros(int(n_comp) + 1, dtype=bool)
    if perc_comps:
        lut[list(perc_comps)] = True
    perc_mask = np.asarray(lut[labels], dtype=bool)

    pocket_ok = False
    if pocket_voxel is not None and perc_comps:
        pu, pv, pw = pocket_voxel[0] % nu, pocket_voxel[1] % nv, pocket_voxel[2] % nw
        r_vox = search_radius_voxels
        rng = np.arange(-r_vox, r_vox + 1, dtype=np.intp)
        du_g, dv_g, dw_g = np.meshgrid(rng, rng, rng, indexing="ij")
        if spherical_search:
            keep = (du_g * du_g + dv_g * dv_g + dw_g * dw_g) <= r_vox * r_vox
            du_g, dv_g, dw_g = du_g[keep], dv_g[keep], dw_g[keep]
        pocket_ok = bool(np.any(perc_mask[(pu + du_g) % nu, (pv + dv_g) % nv, (pw + dw_g) % nw]))

    perc_count = int(np.count_nonzero(perc_mask))
    metrics = PercolationMetrics(
        probe_radius_a=round(probe_radius_a, 2),
        open_volume_frac=round(open_count / float(total_voxels), 4),
        percolating_volume_frac=round(perc_count / float(total_voxels), 4),
        percolates=perc_count > 0,
        percolation_axes=(any_axes[0], any_axes[1], any_axes[2]),
        pocket_reachable_from_bulk=pocket_ok,
    )
    return metrics, perc_mask


def _bisect_highest_true(n_items: int, predicate: Callable[[int], bool]) -> int:
    """Return the largest index in ``[0, n_items - 1]`` where monotone ``predicate`` is True."""
    lo, hi, best = 0, n_items - 1, -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def compute_channel_percolation_profile(
    clearance_arr: NDArray[np.float32],
    *,
    pocket_voxel: tuple[int, int, int] | None = None,
    probe_radii_a: tuple[float, ...] = DEFAULT_PROBE_RADII_A,
    connectivity: int = DEFAULT_CONNECTIVITY,
    search_radius_voxels: int = DEFAULT_POCKET_SEARCH_RADIUS_VOXELS,
    spherical_search: bool = True,
    bottleneck_step_a: float = BOTTLENECK_STEP_A,
) -> tuple[dict[str, Any], NDArray[np.bool_]]:
    """Sweep probe radii and binary-search exact critical bulk/pocket soaking bottlenecks."""
    if bottleneck_step_a <= 0.0:
        msg = f"bottleneck_step_a must be > 0, got {bottleneck_step_a}"
        raise StructureAnalysisError(msg)

    def _run(
        r_probe: float, pv: tuple[int, int, int] | None = pocket_voxel
    ) -> tuple[PercolationMetrics, NDArray[np.bool_]]:
        return analyze_periodic_percolation(
            clearance_arr,
            probe_radius_a=r_probe,
            pocket_voxel=pv,
            connectivity=connectivity,
            search_radius_voxels=search_radius_voxels,
            spherical_search=spherical_search,
        )

    profile: list[dict[str, Any]] = []
    water_perc_mask = np.zeros_like(clearance_arr, dtype=bool)
    for r in probe_radii_a:
        m, mask = _run(r)
        if abs(r - WATER_PROBE_RADIUS_A) < 1.0e-6:
            water_perc_mask = mask
        profile.append(
            {
                "probe_radius_a": m.probe_radius_a,
                "channel_diameter_a": round(2.0 * m.probe_radius_a, 2),
                "open_volume_pct": round(100.0 * m.open_volume_frac, 2),
                "percolating_volume_pct": round(100.0 * m.percolating_volume_frac, 2),
                "percolates": m.percolates,
                "percolation_axes": list(m.percolation_axes),
                "pocket_reachable_from_bulk": m.pocket_reachable_from_bulk,
            }
        )

    r_max = float(np.max(clearance_arr))
    r_crit_bulk = 0.0
    r_crit_pocket = 0.0
    if r_max >= WATER_PROBE_RADIUS_A - 1.0e-6:
        n_steps = math.floor((r_max - WATER_PROBE_RADIUS_A) / bottleneck_step_a) + 1
        r_grid = [round(WATER_PROBE_RADIUS_A + i * bottleneck_step_a, 4) for i in range(n_steps)]
        bulk_idx = _bisect_highest_true(len(r_grid), lambda i: _run(r_grid[i], None)[0].percolates)
        if bulk_idx >= 0:
            r_crit_bulk = round(r_grid[bulk_idx], 2)
            if pocket_voxel is not None:
                pok_idx = _bisect_highest_true(
                    bulk_idx + 1, lambda i: _run(r_grid[i])[0].pocket_reachable_from_bulk
                )
                if pok_idx >= 0:
                    r_crit_pocket = round(r_grid[pok_idx], 2)

    summary: dict[str, Any] = {
        "max_channel_clearance_radius_a": round(r_max, 2),
        "critical_bulk_percolation_radius_a": r_crit_bulk,
        "critical_bulk_percolation_diameter_a": round(2.0 * r_crit_bulk, 2),
        "critical_pocket_access_radius_a": r_crit_pocket,
        "critical_pocket_access_diameter_a": round(2.0 * r_crit_pocket, 2),
        "probe_profile": profile,
    }
    return summary, water_perc_mask


def pocket_voxel_from_position(
    cell: gemmi.UnitCell,
    grid_shape: tuple[int, int, int],
    pos: FloatArray,
) -> tuple[int, int, int]:
    """Convert a native-frame Cartesian coordinate ``(3,)`` into its nearest grid voxel."""
    frac = cell.fractionalize(gemmi.Position(float(pos[0]), float(pos[1]), float(pos[2])))
    nu, nv, nw = grid_shape
    return (round(frac.x * nu) % nu, round(frac.y * nv) % nv, round(frac.z * nw) % nw)
