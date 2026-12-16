# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Pure 3D ring-geometry pi-stacking (PLIP) and sigma-hole halogen-bond (Auffinger) predicates."""

from __future__ import annotations

import math
from typing import Any

import gemmi
import numpy as np

from scienting.openbind1.structure_analysis.alignment import select_best_altloc_heavy_atoms
from scienting.openbind1.structure_analysis.geometry import FloatArray, vdw_radius_for_element
from scienting.openbind1.structure_analysis.types import (
    AROMATIC_RING_MAX_PLANE_DEV_A,
    HALOGEN_ACCEPTOR_ELEMENTS,
    HALOGEN_DONOR_ELEMENTS,
    HALOGEN_MIN_CXA_ANGLE_DEG,
    MIN_VECTOR_NORM_A,
    PI_STACK_MAX_ANGLE_DEV_DEG,
    PI_STACK_MAX_DIST_A,
    PI_STACK_MAX_OFFSET_A,
)

_PROTEIN_AROMATIC_RING_ATOMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "TYR": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "HIS": (("CG", "ND1", "CD2", "CE1", "NE2"),),
    "TRP": (
        ("CG", "CD1", "NE1", "CE2", "CD2"),
        ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    ),
}

# Standard covalent-radius bonding window (OpenBabel / RDKit / PLIP convention).
_MIN_COVALENT_BOND_A: float = 0.4
_COVALENT_BOND_TOL_A: float = 0.45


def ring_centroid_and_normal(pts: FloatArray) -> tuple[FloatArray, FloatArray, float] | None:
    """Fit ring centroid, unit plane normal, and max out-of-plane deviation via SVD.

    Args:
        pts: Heavy-atom ring coordinates of shape ``(K, 3)`` in Angstrom (``K >= 3``).

    Returns:
        Tuple ``(centroid_a, unit_normal, max_plane_dev_a)``, or ``None`` if points are
        collinear, coincident, non-finite, or rank-deficient (``s[1] < MIN_VECTOR_NORM_A``).
    """
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        return None
    centroid = np.mean(pts, axis=0)
    _, s_vals, vt = np.linalg.svd(pts - centroid)
    if s_vals.size < 2 or float(s_vals[1]) < MIN_VECTOR_NORM_A:
        return None
    unit_normal = vt[-1]
    max_dev = float(np.max(np.abs((pts - centroid) @ unit_normal)))
    return centroid, unit_normal, max_dev


def detect_planar_aromatic_rings(
    atom_map: dict[str, tuple[FloatArray, str, float, float]],
    *,
    max_plane_dev_a: float = AROMATIC_RING_MAX_PLANE_DEV_A,
) -> list[tuple[FloatArray, FloatArray]]:
    """Detect elementary planar 5- and 6-membered heavy-atom rings (including N/O/S).

    Args:
        atom_map: Mapping ``atom_name -> (xyz_a, element_upper, b_iso, occupancy)``.
        max_plane_dev_a: Maximum out-of-plane deviation in Angstrom for ring planarity.

    Returns:
        List of ``(centroid_a, unit_normal)`` tuples for each detected planar ring.
    """
    names = list(atom_map.keys())
    n_atoms = len(names)
    if n_atoms < 5:
        return []
    xyz = np.array([atom_map[k][0] for k in names], dtype=np.float64)
    cov_r = np.array([gemmi.Element(atom_map[k][1]).covalent_r for k in names], dtype=np.float64)

    adj: list[set[int]] = [set() for _ in range(n_atoms)]
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            dist = float(np.linalg.norm(xyz[i] - xyz[j]))
            if _MIN_COVALENT_BOND_A <= dist <= float(cov_r[i] + cov_r[j]) + _COVALENT_BOND_TOL_A:
                adj[i].add(j)
                adj[j].add(i)

    cycles: set[frozenset[int]] = set()
    for start in range(n_atoms):
        stack: list[tuple[int, list[int]]] = [(start, [start])]
        while stack:
            cur, path = stack.pop()
            plen = len(path)
            for nb in adj[cur]:
                if nb == start and plen in (5, 6):
                    pset = set(path)
                    if all(sum(1 for v in adj[u] if v in pset) == 2 for u in path):
                        cycles.add(frozenset(path))
                elif nb > start and nb not in path and plen < 6:
                    stack.append((nb, [*path, nb]))

    rings: list[tuple[FloatArray, FloatArray]] = []
    for rset in sorted(cycles, key=sorted):
        fitted = ring_centroid_and_normal(xyz[sorted(rset)])
        if fitted is None:
            continue
        cent, normal, max_dev = fitted
        if max_dev <= max_plane_dev_a:
            rings.append((cent, normal))
    return rings


def extract_protein_aromatic_rings(unit: dict[str, Any]) -> list[tuple[FloatArray, FloatArray]]:
    """Return ``(centroid, unit_normal)`` for every Phe/Tyr/His/Trp ring in ``unit``."""
    rings: list[tuple[FloatArray, FloatArray]] = []
    for umap in (unit["m_a"], unit["m_b"]):
        for res in umap.values():
            ring_specs = _PROTEIN_AROMATIC_RING_ATOMS.get(res.name.upper())
            if ring_specs is None:
                continue
            amap = select_best_altloc_heavy_atoms(res)
            for atom_names in ring_specs:
                if all(an in amap for an in atom_names):
                    pts = np.array([amap[an][0] for an in atom_names], dtype=np.float64)
                    fitted = ring_centroid_and_normal(pts)
                    if fitted is not None:
                        rings.append((fitted[0], fitted[1]))
    return rings


def is_plip_pi_stack(
    cent1: FloatArray,
    norm1: FloatArray,
    cent2: FloatArray,
    norm2: FloatArray,
) -> bool:
    """Return ``True`` if two aromatic rings satisfy exact PLIP pi-stacking criteria.

    Enforces finiteness, non-coincident centroids, non-zero unit-normalized ring normals, and
    PLIP's three simultaneous ring-level checks (Salentin et al., 2015):
      1. Ring centroid-to-centroid distance ``<= PI_STACK_MAX_DIST_A`` (5.5 A).
      2. Interplanar angle within ``PI_STACK_MAX_ANGLE_DEV_DEG`` (30 deg) of 0 or 90 deg.
      3. Minimum projected centroid lateral offset ``<= PI_STACK_MAX_OFFSET_A`` (2.0 A).
    """
    if not (
        np.all(np.isfinite(cent1))
        and np.all(np.isfinite(norm1))
        and np.all(np.isfinite(cent2))
        and np.all(np.isfinite(norm2))
    ):
        return False
    n1_len = float(np.linalg.norm(norm1))
    n2_len = float(np.linalg.norm(norm2))
    if n1_len < MIN_VECTOR_NORM_A or n2_len < MIN_VECTOR_NORM_A:
        return False
    u1 = norm1 / n1_len
    u2 = norm2 / n2_len

    vec = cent2 - cent1
    dist = float(np.linalg.norm(vec))
    if dist < MIN_VECTOR_NORM_A or dist > PI_STACK_MAX_DIST_A:
        return False
    cos_a = min(1.0, abs(float(np.dot(u1, u2))))
    angle_deg = math.degrees(math.acos(cos_a))
    if not (
        angle_deg <= PI_STACK_MAX_ANGLE_DEV_DEG
        or abs(angle_deg - 90.0) <= PI_STACK_MAX_ANGLE_DEV_DEG
    ):
        return False
    d_sq = dist * dist
    proj1 = float(np.dot(vec, u1))
    proj2 = float(np.dot(vec, u2))
    off1 = math.sqrt(max(0.0, d_sq - proj1 * proj1))
    off2 = math.sqrt(max(0.0, d_sq - proj2 * proj2))
    return min(off1, off2) <= PI_STACK_MAX_OFFSET_A


def is_auffinger_halogen_bond(
    c_xyz: FloatArray | None,
    x_xyz: FloatArray,
    x_elem: str,
    y_xyz: FloatArray,
    y_elem: str,
) -> bool:
    """Return ``True`` if ``C-X...Y`` satisfies Auffinger et al. (2004) sigma-hole geometry.

    Excludes fluorine (no electropositive sigma-hole), enforces exact Bondi vdW sum
    ``d(X...Y) <= r_vdw(X) + r_vdw(Y)``, and requires heavy-atom ``Theta1(C-X...Y) >= 120 deg``.
    """
    x_up = x_elem.strip().upper()
    y_up = y_elem.strip().upper()
    if x_up not in HALOGEN_DONOR_ELEMENTS or y_up not in HALOGEN_ACCEPTOR_ELEMENTS:
        return False
    if c_xyz is None:
        return False
    v_xy = y_xyz - x_xyz
    dist = float(np.linalg.norm(v_xy))
    if dist < MIN_VECTOR_NORM_A or dist > vdw_radius_for_element(x_up) + vdw_radius_for_element(
        y_up
    ):
        return False
    v_xc = c_xyz - x_xyz
    n_xc = float(np.linalg.norm(v_xc))
    if n_xc < MIN_VECTOR_NORM_A:
        return False
    cos_t = max(-1.0, min(1.0, float(np.dot(v_xc, v_xy)) / (n_xc * dist)))
    theta1_deg = math.degrees(math.acos(cos_t))
    return theta1_deg >= HALOGEN_MIN_CXA_ANGLE_DEG
