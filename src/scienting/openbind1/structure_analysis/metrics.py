# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Per-structure pocket geometry, rotamers, SASA, B-factors, backbone, and crystal metrics."""

from __future__ import annotations

from typing import Any

import gemmi
import numpy as np

from scienting.openbind1.structure_analysis.alignment import (
    ReferenceFrame7H2O,
    residue_has_altloc,
    select_best_altloc_heavy_atoms,
)
from scienting.openbind1.structure_analysis.geometry import (
    FloatArray,
    canonicalize_symmetric_sidechain_atoms,
    classify_quadrant,
    compute_backbone_peptide_stats,
    compute_shrake_rupley_sasa,
    dihedral_deg,
    vdw_radius_for_element,
)
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    CATALYTIC_TRIAD_RESIDUES,
    CLOSED_COFACTOR_MAX_ASP75_GLY82_CA_A,
    MAX_ALIGNMENT_CA_RMSD_CLOSED_A,
    MIN_VECTOR_NORM_A,
    NS2B_COFACTOR_POCKET_RESIDUES,
    ORTHOSTERIC_POCKET_RESIDUES,
    POLAR_ELEMENTS,
    S1_FLOOR_RESIDUES,
    S2_CATALYTIC_ANCHOR_RESIDUES,
    SYMMATE_CLOSE_4A,
    SYMMATE_CLOSE_5A,
    SYMMATE_SEARCH_RADIUS_A,
    AlignmentTransform,
)

AtomMap = dict[tuple[str, int], dict[str, tuple[FloatArray, str, float, float]]]


def _xyz(amap: AtomMap, rk: tuple[str, int], atom: str) -> FloatArray | None:
    res = amap.get(rk)
    return None if (res is None or atom not in res) else res[atom][0]


def _dist(p1: FloatArray | None, p2: FloatArray | None) -> float | None:
    return None if (p1 is None or p2 is None) else round(float(np.linalg.norm(p1 - p2)), 4)


def _min_dist(p1: FloatArray | None, cands: list[FloatArray | None]) -> float | None:
    if p1 is None:
        return None
    ds = [float(np.linalg.norm(p1 - c)) for c in cands if c is not None]
    return round(min(ds), 4) if ds else None


def _tor(
    p0: FloatArray | None,
    p1: FloatArray | None,
    p2: FloatArray | None,
    p3: FloatArray | None,
) -> float | None:
    if p0 is None or p1 is None or p2 is None or p3 is None:
        return None
    b1 = p2 - p1
    b1_n = float(np.linalg.norm(b1))
    if b1_n < MIN_VECTOR_NORM_A:
        return None
    b1_u = b1 / b1_n
    vp = -(p1 - p0) - float(np.dot(-(p1 - p0), b1_u)) * b1_u
    wp = (p3 - p2) - float(np.dot(p3 - p2, b1_u)) * b1_u
    if (
        float(np.linalg.norm(vp)) < MIN_VECTOR_NORM_A
        or float(np.linalg.norm(wp)) < MIN_VECTOR_NORM_A
    ):
        return None
    return round(dihedral_deg(p0, p1, p2, p3), 2)


def _chi(amap: AtomMap, rk: tuple[str, int], atoms: tuple[str, str, str, str]) -> float | None:
    return _tor(
        _xyz(amap, rk, atoms[0]),
        _xyz(amap, rk, atoms[1]),
        _xyz(amap, rk, atoms[2]),
        _xyz(amap, rk, atoms[3]),
    )


def _phi_psi(amap: AtomMap, ch: str, rn: int) -> tuple[float | None, float | None]:
    cp, n, ca, c, nn = (
        _xyz(amap, (ch, rn - 1), "C"),
        _xyz(amap, (ch, rn), "N"),
        _xyz(amap, (ch, rn), "CA"),
        _xyz(amap, (ch, rn), "C"),
        _xyz(amap, (ch, rn + 1), "N"),
    )
    return _tor(cp, n, ca, c), _tor(n, ca, c, nn)


def _subset_rmsd(
    amap: AtomMap,
    ref: ReferenceFrame7H2O,
    residues: frozenset[tuple[str, int]],
    *,
    ca_only: bool,
) -> float | None:
    sq: list[float] = []
    for rk in residues:
        rm, ref_rm = amap.get(rk), ref.heavy_atoms.get(rk)
        if rm is None or ref_rm is None:
            continue
        for an in ("CA",) if ca_only else tuple(ref_rm):
            if an in rm and an in ref_rm:
                d = rm[an][0] - ref_rm[an]
                sq.append(float(np.dot(d, d)))
    return round(float(np.sqrt(np.mean(sq))), 4) if sq else None


def _symmate_pocket_metrics(
    st: gemmi.Structure,
    native_pocket: dict[tuple[str, int], gemmi.Residue],
) -> tuple[float | None, int, int]:
    if not st.cell.is_crystal():
        return None, 0, 0
    ns = gemmi.NeighborSearch(st[0], st.cell, SYMMATE_SEARCH_RADIUS_A).populate(include_h=False)
    gmin, n4, n5 = float("inf"), 0, 0
    for res in native_pocket.values():
        rmin = float("inf")
        for atom in res:
            if atom.element.name == "H":
                continue
            for mk in ns.find_atoms(atom.pos, "\0", radius=SYMMATE_SEARCH_RADIUS_A):
                mres = st[0][mk.chain_idx][mk.residue_idx]
                if not gemmi.find_tabulated_residue(mres.name).is_amino_acid():
                    continue
                nim = st.cell.find_nearest_pbc_image(atom.pos, mres[mk.atom_idx].pos, mk.image_idx)
                if mk.image_idx == 0 and nim.same_asu():
                    continue
                rmin = min(rmin, float(nim.dist()))
        gmin = min(gmin, rmin)
        n4 += int(rmin < SYMMATE_CLOSE_4A)
        n5 += int(rmin < SYMMATE_CLOSE_5A)
    return (round(gmin, 4) if gmin < float("inf") else None), n4, n5


def _pocket_sasa_and_bfactors(amap: AtomMap) -> dict[str, float | None]:
    coords: list[FloatArray] = []
    radii: list[float] = []
    elems: list[str] = []
    p_idx: list[int] = []
    b_all: list[float] = []
    b_a: list[float] = []
    b_b: list[float] = []
    b_p: list[float] = []
    occ_p: list[float] = []
    p_pts: list[FloatArray] = []
    for rk, rm in amap.items():
        in_p = rk in ORTHOSTERIC_POCKET_RESIDUES
        for _, (xyz, el, b_iso, occ) in rm.items():
            idx = len(coords)
            coords.append(xyz)
            radii.append(vdw_radius_for_element(el))
            elems.append(el)
            b_all.append(b_iso)
            (b_a if rk[0] == "A" else b_b).append(b_iso)
            if in_p:
                p_idx.append(idx)
                b_p.append(b_iso)
                occ_p.append(occ)
                p_pts.append(xyz)

    s_tot = s_pol = s_apo = p_frac = p_rg = None
    if p_idx:
        ps = compute_shrake_rupley_sasa(
            np.array(coords, dtype=np.float64),
            np.array(radii, dtype=np.float64),
            subset_indices=np.array(p_idx, dtype=np.intp),
        )
        pol = np.array([elems[i] in POLAR_ELEMENTS for i in p_idx], dtype=bool)
        s_tot, s_pol, s_apo = (
            round(float(np.sum(ps)), 2),
            round(float(np.sum(ps[pol])), 2),
            round(float(np.sum(ps[~pol])), 2),
        )
        p_frac = round(s_pol / s_tot, 4) if s_tot > 0.0 else None
        pa = np.array(p_pts, dtype=np.float64)
        p_rg = round(float(np.sqrt(np.mean(np.sum((pa - np.mean(pa, axis=0)) ** 2, axis=1)))), 4)

    mb_all = round(float(np.mean(b_all)), 2) if b_all else None
    mb_p = round(float(np.mean(b_p)), 2) if b_p else None
    b_rat = round(mb_p / mb_all, 4) if (mb_p is not None and mb_all and mb_all > 0.0) else None
    return {
        "mean_b_all_a2": mb_all,
        "median_b_all_a2": round(float(np.median(b_all)), 2) if b_all else None,
        "std_b_all_a2": round(float(np.std(b_all)), 2) if b_all else None,
        "mean_b_ns2b_a2": round(float(np.mean(b_a)), 2) if b_a else None,
        "mean_b_ns3_a2": round(float(np.mean(b_b)), 2) if b_b else None,
        "mean_b_pocket_a2": mb_p,
        "b_pocket_to_global_ratio": b_rat,
        "mean_pocket_occupancy": round(float(np.mean(occ_p)), 4) if occ_p else None,
        "pocket_sasa_total_a2": s_tot,
        "pocket_sasa_polar_a2": s_pol,
        "pocket_sasa_apolar_a2": s_apo,
        "pocket_polar_frac": p_frac,
        "pocket_rg_a": p_rg,
    }


def extract_structure_geometry_metrics(
    *,
    st: gemmi.Structure,
    unit: dict[str, Any],
    xform: AlignmentTransform,
    rot: FloatArray,
    trans: FloatArray,
    ref: ReferenceFrame7H2O,
) -> tuple[dict[str, Any], AtomMap, dict[tuple[str, int], bool]]:
    """Extract pocket geometry, SASA, B-factor, backbone, and native crystal metrics."""
    amap: AtomMap = {}
    native_pocket: dict[tuple[str, int], gemmi.Residue] = {}
    aflags: dict[tuple[str, int], bool] = {}
    src_seqids: dict[tuple[str, int], int] = {}
    resnames: dict[tuple[str, int], str] = {}

    for ch, off, umap in (
        ("A", CANONICAL_NS2B_RANGE[0], unit["m_a"]),
        ("B", CANONICAL_NS3_RANGE[0], unit["m_b"]),
    ):
        for idx, res in umap.items():
            rk = (ch, idx + off)
            raw = select_best_altloc_heavy_atoms(res)
            aligned = {an: (xyz @ rot.T + trans, el, b, oc) for an, (xyz, el, b, oc) in raw.items()}
            ref_res = ref.heavy_atoms.get(rk)
            amap[rk] = (
                canonicalize_symmetric_sidechain_atoms(res.name, aligned, ref_res)
                if ref_res is not None
                else aligned
            )
            aflags[rk] = residue_has_altloc(res)
            resnames[rk] = res.name.upper()
            seq_idx = res.label_seq if res.label_seq is not None else res.seqid.num
            if seq_idx is not None:
                src_seqids[rk] = int(seq_idx)
            if rk in ORTHOSTERIC_POCKET_RESIDUES:
                native_pocket[rk] = res

    max_pep_dev, n_cis, n_twisted = compute_backbone_peptide_stats(
        amap, src_seqids, resnames=resnames
    )
    d_asp75_gly82 = _dist(_xyz(amap, ("B", 75), "CA"), _xyz(amap, ("A", 82), "CA"))
    is_closed_conf = bool(
        xform.ca_rmsd_a <= MAX_ALIGNMENT_CA_RMSD_CLOSED_A
        and all(rk in amap for rk in NS2B_COFACTOR_POCKET_RESIDUES)
        and d_asp75_gly82 is not None
        and d_asp75_gly82 < CLOSED_COFACTOR_MAX_ASP75_GLY82_CA_A
    )
    y_oh = _xyz(amap, ("B", 161), "OH")
    y_shift = _dist(y_oh, ref.tyr161_oh)
    y_c1 = _chi(amap, ("B", 161), ("N", "CA", "CB", "CG"))
    y_c1w = round(y_c1 - 360.0, 2) if (y_c1 is not None and y_c1 > 0.0) else y_c1
    d_c1 = _chi(amap, ("B", 129), ("N", "CA", "CB", "CG"))
    d_ods = [_xyz(amap, ("B", 129), "OD1"), _xyz(amap, ("B", 129), "OD2")]
    y_state, d_rot, quad = classify_quadrant(tyr161_oh_shift_a=y_shift, asp129_chi1_deg=d_c1)

    miss_p = sum(
        len(set(ref.heavy_atoms[rk]) - set(amap.get(rk, {}))) for rk in ORTHOSTERIC_POCKET_RESIDUES
    )
    n_alt_p = sum(1 for rk in ORTHOSTERIC_POCKET_RESIDUES if aflags.get(rk, False))
    n_res_p = sum(1 for rk in ORTHOSTERIC_POCKET_RESIDUES if rk in amap)
    min_sym, n_sym4, n_sym5 = _symmate_pocket_metrics(st, native_pocket)
    s135_phi, s135_psi = _phi_psi(amap, "B", 135)
    h51_phi, h51_psi = _phi_psi(amap, "B", 51)
    g133_phi, g133_psi = _phi_psi(amap, "B", 133)
    y161_phi, y161_psi = _phi_psi(amap, "B", 161)

    def _rb(rk: tuple[str, int]) -> float | None:
        rm = amap.get(rk)
        return round(float(np.mean([v[2] for v in rm.values()])), 2) if rm else None

    ns2b_k = frozenset(
        ("A", n) for n in range(CANONICAL_NS2B_RANGE[0], CANONICAL_NS2B_RANGE[1] + 1)
    )
    ns3_k = frozenset(("B", n) for n in range(CANONICAL_NS3_RANGE[0], CANONICAL_NS3_RANGE[1] + 1))
    row: dict[str, Any] = {
        "pdb_id": xform.pdb_id,
        "source_dataset": xform.source_dataset,
        "unit_index": xform.unit_index,
        "chain_ns2b": xform.chain_ns2b,
        "chain_ns3": xform.chain_ns3,
        "space_group": st.spacegroup_hm.strip(),
        "is_p4322": "P 43 2 2" in st.spacegroup_hm,
        "cell_a_a": round(float(st.cell.a), 3),
        "cell_b_a": round(float(st.cell.b), 3),
        "cell_c_a": round(float(st.cell.c), 3),
        "cell_alpha_deg": round(float(st.cell.alpha), 2),
        "cell_beta_deg": round(float(st.cell.beta), 2),
        "cell_gamma_deg": round(float(st.cell.gamma), 2),
        "cell_volume_a3": round(float(st.cell.volume), 1) if st.cell.is_crystal() else None,
        "ns3_seq_identity_pct": xform.ns3_seq_identity_pct,
        "n_aligned_ca": xform.n_aligned_ca,
        "ca_rmsd_to_7h2o_a": xform.ca_rmsd_a,
        "is_closed_conformation": is_closed_conf,
        "ns2b_ca_rmsd_a": _subset_rmsd(amap, ref, ns2b_k, ca_only=True),
        "ns3_ca_rmsd_a": _subset_rmsd(amap, ref, ns3_k, ca_only=True),
        "pocket_ca_rmsd_a": _subset_rmsd(amap, ref, ORTHOSTERIC_POCKET_RESIDUES, ca_only=True),
        "pocket_heavy_rmsd_a": _subset_rmsd(amap, ref, ORTHOSTERIC_POCKET_RESIDUES, ca_only=False),
        "catalytic_triad_heavy_rmsd_a": _subset_rmsd(
            amap, ref, CATALYTIC_TRIAD_RESIDUES, ca_only=False
        ),
        "s1_floor_heavy_rmsd_a": _subset_rmsd(amap, ref, S1_FLOOR_RESIDUES, ca_only=False),
        "s2_catalytic_anchor_heavy_rmsd_a": _subset_rmsd(
            amap, ref, S2_CATALYTIC_ANCHOR_RESIDUES, ca_only=False
        ),
        "n_resolved_ns2b_res": len(unit["m_a"]),
        "n_resolved_ns3_res": len(unit["m_b"]),
        "missing_pocket_atoms_count": miss_p,
        "d_asp75_gly82_ca_a": d_asp75_gly82,
        "d_ser135_asp83_ca_a": _dist(_xyz(amap, ("B", 135), "CA"), _xyz(amap, ("A", 83), "CA")),
        "d_his51_asp75_ca_a": _dist(_xyz(amap, ("B", 51), "CA"), _xyz(amap, ("B", 75), "CA")),
        "d_his51_ser135_ca_a": _dist(_xyz(amap, ("B", 51), "CA"), _xyz(amap, ("B", 135), "CA")),
        "pocket_opening_width_a": _dist(_xyz(amap, ("A", 84), "CA"), _xyz(amap, ("B", 161), "CA")),
        "d_ser135_og_his51_ne2_a": _dist(
            _xyz(amap, ("B", 135), "OG"), _xyz(amap, ("B", 51), "NE2")
        ),
        "d_his51_nd1_asp75_od_min_a": _min_dist(
            _xyz(amap, ("B", 51), "ND1"),
            [_xyz(amap, ("B", 75), "OD1"), _xyz(amap, ("B", 75), "OD2")],
        ),
        "d_asp129_od_tyr161_oh_min_a": _min_dist(y_oh, d_ods),
        "d_asp83_od_his51_nd1_min_a": _min_dist(
            _xyz(amap, ("B", 51), "ND1"),
            [_xyz(amap, ("A", 83), "OD1"), _xyz(amap, ("A", 83), "OD2")],
        ),
        "d_gly133_n_ser135_og_a": _dist(_xyz(amap, ("B", 133), "N"), _xyz(amap, ("B", 135), "OG")),
        "d_asn152_od1_tyr161_oh_a": _dist(_xyz(amap, ("B", 152), "OD1"), y_oh),
        "d_tyr130_oh_asp129_od_min_a": _min_dist(_xyz(amap, ("B", 130), "OH"), d_ods),
        "tyr161_chi1_deg": y_c1,
        "tyr161_chi1_wrapped_deg": y_c1w,
        "tyr161_chi2_deg": _chi(amap, ("B", 161), ("CA", "CB", "CG", "CD1")),
        "tyr161_oh_shift_a": y_shift,
        "tyr161_state": y_state.value,
        "asp129_chi1_deg": d_c1,
        "asp129_chi2_deg": _chi(amap, ("B", 129), ("CA", "CB", "CG", "OD1")),
        "asp129_od_min_shift_a": _min_dist(ref.asp129_od_centroid, d_ods),
        "asp129_rotamer": d_rot.value,
        "quadrant": quad,
        "his51_chi1_deg": _chi(amap, ("B", 51), ("N", "CA", "CB", "CG")),
        "ser135_chi1_deg": _chi(amap, ("B", 135), ("N", "CA", "CB", "OG")),
        "asp75_chi1_deg": _chi(amap, ("B", 75), ("N", "CA", "CB", "CG")),
        "asn152_chi1_deg": _chi(amap, ("B", 152), ("N", "CA", "CB", "CG")),
        "tyr150_chi1_deg": _chi(amap, ("B", 150), ("N", "CA", "CB", "CG")),
        "asp83_chi1_deg": _chi(amap, ("A", 83), ("N", "CA", "CB", "CG")),
        "phe84_chi1_deg": _chi(amap, ("A", 84), ("N", "CA", "CB", "CG")),
        "ser135_phi_deg": s135_phi,
        "ser135_psi_deg": s135_psi,
        "his51_phi_deg": h51_phi,
        "his51_psi_deg": h51_psi,
        "gly133_phi_deg": g133_phi,
        "gly133_psi_deg": g133_psi,
        "tyr161_phi_deg": y161_phi,
        "tyr161_psi_deg": y161_psi,
        "max_peptide_bond_dev_a": max_pep_dev,
        "n_cis_peptides": n_cis,
        "n_twisted_peptides": n_twisted,
        "n_altloc_pocket_residues": n_alt_p,
        "frac_pocket_altloc": round(n_alt_p / max(n_res_p, 1), 4),
        "tyr161_mean_b_a2": _rb(("B", 161)),
        "asp129_mean_b_a2": _rb(("B", 129)),
        "ser135_mean_b_a2": _rb(("B", 135)),
        "min_pocket_symmate_dist_a": min_sym,
        "n_pocket_residues_symmate_lt_4a": n_sym4,
        "n_pocket_residues_symmate_lt_5a": n_sym5,
        **_pocket_sasa_and_bfactors(amap),
    }
    return row, amap, aflags
