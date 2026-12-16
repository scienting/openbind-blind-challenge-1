# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Pure structural geometry, Kabsch superposition, torsion, quadrant, and SASA primitives."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.structure_analysis.types import (
    ASP129_TRANS_MIN_ABS_CHI1_DEG,
    BONDI_VDW_RADII_A,
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    CIS_PEPTIDE_OMEGA_MAX_DEG,
    DEFAULT_HEAVY_VDW_RADIUS_A,
    IDEAL_PEPTIDE_CN_BOND_A,
    IDEAL_PEPTIDE_CN_BOND_PRO_A,
    KABSCH_MIN_POINTS,
    MAX_COVALENT_PEPTIDE_CN_DIST_A,
    MIN_VECTOR_NORM_A,
    SASA_FIBONACCI_POINTS,
    TRANS_PEPTIDE_OMEGA_MIN_DEG,
    TYR161_COMPACT_MAX_SHIFT_A,
    WATER_PROBE_RADIUS_A,
    Asp129Rotamer,
    StructureAnalysisError,
    Tyr161State,
)

FloatArray = NDArray[np.float64]

# Chemically equivalent C2-symmetric heavy-atom pairs subject to 180 deg labeling ambiguity.
SYMMETRIC_SIDECHAIN_ATOM_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "ARG": (("NH1", "NH2"),),
}


def canonicalize_symmetric_sidechain_atoms(
    resname: str,
    atom_map: dict[str, tuple[FloatArray, str, float, float]],
    ref_atoms: dict[str, FloatArray],
) -> dict[str, tuple[FloatArray, str, float, float]]:
    """Canonicalize symmetric ring/carboxylate/guanidinium atom labels against a reference.

    Preserves the exact ``(xyz_a, element, b_iso_a2, occupancy)`` 4-tuple so B-factors and
    occupancies travel with swapped atoms. Coupled aromatic pairs (``CD1/CD2`` and
    ``CE1/CE2`` on Phe/Tyr) are evaluated and swapped jointly to preserve covalent connectivity.

    Args:
        resname: Three-letter residue name (case-insensitive).
        atom_map: Aligned atom map ``atom_name -> (xyz, elem, b_iso, occ)``.
        ref_atoms: Reference coordinates ``atom_name -> xyz`` in the same frame.

    Returns:
        New atom map with symmetric labels canonicalized to minimize squared distance to
        ``ref_atoms``.
    """
    pairs = SYMMETRIC_SIDECHAIN_ATOM_PAIRS.get(resname.strip().upper())
    if not pairs:
        return dict(atom_map)
    d2_keep = 0.0
    d2_swap = 0.0
    valid: list[tuple[str, str]] = []
    for a1, a2 in pairs:
        if a1 in atom_map and a2 in atom_map and a1 in ref_atoms and a2 in ref_atoms:
            p1, p2 = atom_map[a1][0], atom_map[a2][0]
            r1, r2 = ref_atoms[a1], ref_atoms[a2]
            d2_keep += float(np.sum((p1 - r1) ** 2) + np.sum((p2 - r2) ** 2))
            d2_swap += float(np.sum((p1 - r2) ** 2) + np.sum((p2 - r1) ** 2))
            valid.append((a1, a2))
    out = dict(atom_map)
    if valid and d2_swap < d2_keep:
        for a1, a2 in valid:
            out[a1], out[a2] = atom_map[a2], atom_map[a1]
    return out


def kabsch_superpose(
    mobile: FloatArray,
    target: FloatArray,
) -> tuple[FloatArray, FloatArray, float]:
    """Compute exact rigid-body ``(R, t)`` minimizing ``||(mobile @ R.T + t) - target||_F``.

    Args:
        mobile: Source coordinates of shape ``(N, 3)`` in Angstrom.
        target: Reference coordinates of shape ``(N, 3)`` in Angstrom.

    Returns:
        Tuple ``(R, t, rmsd_a)`` with proper rotation ``det(R) == +1``, translation
        ``t`` of shape ``(3,)``, and root-mean-square deviation in Angstrom.

    Raises:
        StructureAnalysisError: If inputs have mismatched shapes, non-3D columns,
            fewer than ``KABSCH_MIN_POINTS`` atoms, or non-finite coordinates.
    """
    if mobile.ndim != 2 or target.ndim != 2 or mobile.shape != target.shape or mobile.shape[1] != 3:
        msg = f"Expected matching (N, 3) arrays, got {mobile.shape} and {target.shape}"
        raise StructureAnalysisError(msg)
    if mobile.shape[0] < KABSCH_MIN_POINTS:
        msg = f"Kabsch superposition requires >= {KABSCH_MIN_POINTS} points, got {mobile.shape[0]}"
        raise StructureAnalysisError(msg)
    if not (np.all(np.isfinite(mobile)) and np.all(np.isfinite(target))):
        msg = "Non-finite coordinates passed to kabsch_superpose"
        raise StructureAnalysisError(msg)

    c_mob = np.mean(mobile, axis=0)
    c_tgt = np.mean(target, axis=0)
    cov = (mobile - c_mob).T @ (target - c_tgt)
    u_mat, _, vt_mat = np.linalg.svd(cov)
    rot = vt_mat.T @ u_mat.T
    if float(np.linalg.det(rot)) < 0.0:
        vt_corr = vt_mat.copy()
        vt_corr[-1, :] *= -1.0
        rot = vt_corr.T @ u_mat.T
    trans = c_tgt - rot @ c_mob
    diff = (mobile @ rot.T + trans) - target
    rmsd_a = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rot, trans, rmsd_a


def dihedral_deg(p0: FloatArray, p1: FloatArray, p2: FloatArray, p3: FloatArray) -> float:
    """Compute signed IUPAC torsion angle in degrees in ``[-180, 180]``.

    Args:
        p0: First atom position ``(3,)`` in Angstrom.
        p1: Second atom position ``(3,)`` in Angstrom.
        p2: Third atom position ``(3,)`` in Angstrom.
        p3: Fourth atom position ``(3,)`` in Angstrom.

    Returns:
        Signed dihedral angle in degrees.

    Raises:
        StructureAnalysisError: If the central bond ``p2 - p1`` is degenerate or collinear.
    """
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm < MIN_VECTOR_NORM_A:
        msg = f"Degenerate central bond norm ({b1_norm:.3e} A) in dihedral_deg"
        raise StructureAnalysisError(msg)
    b1_unit = b1 / b1_norm
    v_proj = b0 - float(np.dot(b0, b1_unit)) * b1_unit
    w_proj = b2 - float(np.dot(b2, b1_unit)) * b1_unit
    if (
        float(np.linalg.norm(v_proj)) < MIN_VECTOR_NORM_A
        or float(np.linalg.norm(w_proj)) < MIN_VECTOR_NORM_A
    ):
        msg = "Collinear atoms encountered in dihedral_deg"
        raise StructureAnalysisError(msg)
    y_val = float(np.dot(np.cross(b1_unit, v_proj), w_proj))
    x_val = float(np.dot(v_proj, w_proj))
    return float(math.degrees(math.atan2(y_val, x_val)))


def classify_quadrant(
    *,
    tyr161_oh_shift_a: float | None,
    asp129_chi1_deg: float | None,
) -> tuple[Tyr161State, Asp129Rotamer, str]:
    """Classify ``(Tyr161State, Asp129Rotamer, 4-quadrant)`` matching Stage-1 canonical rules.

    Args:
        tyr161_oh_shift_a: Distance in Angstrom from canonical ``7H2O`` ``B:Tyr161.OH``.
        asp129_chi1_deg: Signed ``B:Asp129`` ``chi1`` dihedral in degrees.

    Returns:
        Tuple ``(tyr161_state, asp129_rotamer, quadrant_label)``.
    """
    if tyr161_oh_shift_a is None:
        y_state = Tyr161State.MISSING
    elif tyr161_oh_shift_a >= TYR161_COMPACT_MAX_SHIFT_A:
        y_state = Tyr161State.EXPANDED
    else:
        y_state = Tyr161State.COMPACT

    if asp129_chi1_deg is None:
        d_rot = Asp129Rotamer.MISSING
        d_quad = "missing"
    elif abs(asp129_chi1_deg) >= ASP129_TRANS_MIN_ABS_CHI1_DEG:
        d_rot = Asp129Rotamer.TRANS
        d_quad = "t"
    elif asp129_chi1_deg < 0.0:
        d_rot = Asp129Rotamer.GAUCHE_MINUS
        d_quad = "g-"
    else:
        # Audited against 7I9Z wwPDB validation report (see stages/02_structure_analysis/README.md):
        # B:Asp129 (+36.19 deg) is rotamer-valid but the #1 worst RSRZ outlier in 7I9Z (RSRZ=2.8,
        # carboxylate B=70-74 A^2, ligand RSCC=0.78), so we preserve asp129_rotamer='g+' while
        # grouping into the non-trans 'g-' quadrant for Stage-1 4-quadrant parity.
        d_rot = Asp129Rotamer.GAUCHE_PLUS
        d_quad = "g-"

    if y_state is Tyr161State.MISSING or d_quad == "missing":
        return y_state, d_rot, "missing"
    return y_state, d_rot, f"{y_state.value}_{d_quad}"


def fibonacci_unit_sphere(n_points: int = SASA_FIBONACCI_POINTS) -> FloatArray:
    """Generate quasi-uniform points on the unit sphere via the golden-angle spiral.

    Args:
        n_points: Number of surface quadrature points (must be >= 12).

    Returns:
        Unit vectors of shape ``(n_points, 3)``.

    Raises:
        StructureAnalysisError: If ``n_points < 12``.
    """
    if n_points < 12:
        msg = f"Shrake-Rupley sphere requires >= 12 points, got {n_points}"
        raise StructureAnalysisError(msg)
    indices = np.arange(n_points, dtype=np.float64)
    z_coords = 1.0 - 2.0 * (indices + 0.5) / float(n_points)
    radial = np.sqrt(np.maximum(0.0, 1.0 - z_coords * z_coords))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden_angle * indices
    return np.stack([radial * np.cos(theta), radial * np.sin(theta), z_coords], axis=1)


def compute_shrake_rupley_sasa(
    coords: FloatArray,
    radii: FloatArray,
    *,
    subset_indices: NDArray[np.intp] | None = None,
    probe_radius_a: float = WATER_PROBE_RADIUS_A,
    n_sphere_points: int = SASA_FIBONACCI_POINTS,
) -> FloatArray:
    """Compute exact Shrake-Rupley solvent-accessible surface area per atom in ``A^2``.

    Args:
        coords: All occluding atom coordinates ``(N, 3)`` in Angstrom.
        radii: Atomic van der Waals radii ``(N,)`` in Angstrom.
        subset_indices: Optional integer indices of atoms to evaluate (default: all).
        probe_radius_a: Spherical solvent probe radius in Angstrom.
        n_sphere_points: Number of Fibonacci-sphere quadrature points per atom.

    Returns:
        Per-atom SASA array in ``A^2`` aligned with ``subset_indices`` (or length ``N``).

    Raises:
        StructureAnalysisError: If array shapes are invalid or probe radius is negative.
    """
    if coords.ndim != 2 or coords.shape[1] != 3 or radii.shape != (coords.shape[0],):
        msg = f"Invalid coords/radii shapes: {coords.shape} vs {radii.shape}"
        raise StructureAnalysisError(msg)
    if probe_radius_a < 0.0:
        msg = f"probe_radius_a must be >= 0, got {probe_radius_a}"
        raise StructureAnalysisError(msg)

    n_atoms = coords.shape[0]
    eval_idx = np.arange(n_atoms, dtype=np.intp) if subset_indices is None else subset_indices
    if eval_idx.size == 0:
        return np.zeros(0, dtype=np.float64)

    sphere = fibonacci_unit_sphere(n_sphere_points)
    r_ext = radii + probe_radius_a
    r_ext_sq = r_ext * r_ext
    sasa_out = np.zeros(eval_idx.size, dtype=np.float64)

    for out_pos, atom_i in enumerate(eval_idx):
        ri = float(r_ext[atom_i])
        ci = coords[atom_i]
        deltas = coords - ci[None, :]
        dist_sq = np.sum(deltas * deltas, axis=1)
        cutoff_sq = (ri + r_ext) ** 2
        nbrs = np.flatnonzero((dist_sq < cutoff_sq) & (np.arange(n_atoms) != atom_i))
        if nbrs.size == 0:
            sasa_out[out_pos] = 4.0 * math.pi * ri * ri
            continue
        pts = ci[None, :] + ri * sphere
        diff = pts[:, None, :] - coords[nbrs][None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        exposed = ~np.any(d2 < r_ext_sq[nbrs][None, :], axis=1)
        frac = float(np.count_nonzero(exposed)) / float(n_sphere_points)
        sasa_out[out_pos] = 4.0 * math.pi * ri * ri * frac
    return sasa_out


def vdw_radius_for_element(element_symbol: str) -> float:
    """Return Bondi van der Waals radius in Angstrom for an element symbol."""
    return BONDI_VDW_RADII_A.get(element_symbol.strip().upper(), DEFAULT_HEAVY_VDW_RADIUS_A)


def compute_backbone_peptide_stats(
    amap: dict[tuple[str, int], dict[str, tuple[FloatArray, str, float, float]]],
    src_seqids: dict[tuple[str, int], int],
    resnames: dict[tuple[str, int], str] | None = None,
) -> tuple[float, int, int]:
    """Measure bonded peptide C(i)-N(i+1) deviations, cis (|w|<=30), and twisted (30<|w|<150).

    Requires contiguous source polymer sequence numbers (``seq2 == seq1 + 1``, sourced from mmCIF
    ``label_seq`` when present to handle PDB insertion codes) so missing-residue gaps and linkers
    are skipped. Consecutive stretched bonds (``d(C, N) > MAX_COVALENT_PEPTIDE_CN_DIST_A``) are
    always recorded in ``max_peptide_bond_dev_a`` (never silently masked) while ``omega`` torsions
    are evaluated only when ``d(C, N) <= MAX_COVALENT_PEPTIDE_CN_DIST_A``. Uses Engh & Huber
    (1991) Proline-aware ideal peptide bond lengths (``1.341 A`` when residue ``i+1`` is ``PRO``,
    else ``1.329 A``) when ``resnames`` is supplied.

    Args:
        amap: Aligned atom map keyed by canonical ``(chain, resnum)``.
        src_seqids: Monotonic source sequence index (``label_seq`` or ``seqid.num``) keyed by
            canonical ``(chain, resnum)``.
        resnames: Optional mapping ``(chain, resnum) -> 3-letter resname`` enabling Proline-aware
            ``X-PRO`` ideal ``C(i)-N(i+1)`` bond lengths; defaults to ``1.329 A`` when ``None``.

    Returns:
        Tuple ``(max_peptide_bond_dev_a, n_cis_peptides, n_twisted_peptides)``.
    """
    max_dev, n_cis, n_twisted = 0.0, 0, 0
    for ch, (r0, r1) in (("A", CANONICAL_NS2B_RANGE), ("B", CANONICAL_NS3_RANGE)):
        for rn in range(r0, r1):
            seq1 = src_seqids.get((ch, rn))
            seq2 = src_seqids.get((ch, rn + 1))
            if seq1 is None or seq2 != seq1 + 1:
                continue
            r_cur = amap.get((ch, rn))
            r_nxt = amap.get((ch, rn + 1))
            if r_cur is None or r_nxt is None or "C" not in r_cur or "N" not in r_nxt:
                continue
            c_i, n_nx = r_cur["C"][0], r_nxt["N"][0]
            nxt_res = resnames.get((ch, rn + 1), "").strip().upper() if resnames is not None else ""
            ideal_cn = IDEAL_PEPTIDE_CN_BOND_PRO_A if nxt_res == "PRO" else IDEAL_PEPTIDE_CN_BOND_A
            d_cn = float(np.linalg.norm(c_i - n_nx))
            max_dev = max(max_dev, abs(d_cn - ideal_cn))
            if d_cn > MAX_COVALENT_PEPTIDE_CN_DIST_A:
                continue
            if "CA" not in r_cur or "CA" not in r_nxt:
                continue
            ca_i, ca_nx = r_cur["CA"][0], r_nxt["CA"][0]
            b1 = n_nx - c_i
            b1_n = float(np.linalg.norm(b1))
            if b1_n < MIN_VECTOR_NORM_A:
                continue
            b1_u = b1 / b1_n
            vp = -(c_i - ca_i) - float(np.dot(-(c_i - ca_i), b1_u)) * b1_u
            wp = (ca_nx - n_nx) - float(np.dot(ca_nx - n_nx, b1_u)) * b1_u
            if (
                float(np.linalg.norm(vp)) < MIN_VECTOR_NORM_A
                or float(np.linalg.norm(wp)) < MIN_VECTOR_NORM_A
            ):
                continue
            aom = abs(dihedral_deg(ca_i, c_i, n_nx, ca_nx))
            if aom <= CIS_PEPTIDE_OMEGA_MAX_DEG:
                n_cis += 1
            elif aom < TRANS_PEPTIDE_OMEGA_MIN_DEG:
                n_twisted += 1
    return round(max_dev, 4), n_cis, n_twisted
