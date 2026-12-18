# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Unblinded crystal quality, lattice symmetry-mate, pocket plasticity, and subpocket profiling."""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray

from scienting.openbind1 import scoring
from scienting.openbind1.postmortem import types as pm_types
from scienting.openbind1.postmortem.types import PostmortemError, UnblindedCrystalRecord
from scienting.openbind1.structure_analysis import alignment as sa_align
from scienting.openbind1.structure_analysis import geometry as sa_geom
from scienting.openbind1.structure_analysis import types as sa_types

FloatArray = NDArray[np.float64]
_AtomMap = dict[tuple[str, int], dict[str, tuple[FloatArray, str, float, float]]]

_RE_RES = re.compile(r"^REMARK\s+2\s+RESOLUTION\.\s+([0-9.]+)\s+ANGSTROMS", re.M | re.I)
_RE_RW = re.compile(r"^REMARK\s+3\s+R VALUE\s+\(WORKING SET\)\s*:\s*([0-9.]+)", re.M)
_RE_RF = re.compile(r"^REMARK\s+3\s+FREE R VALUE\s*:\s*([0-9.]+)", re.M)
_RE_AB = re.compile(r"best refinement for F,SIGF with R/Rfree\s+([0-9.]+)/([0-9.]+)", re.I)
_WATER_NAMES: frozenset[str] = frozenset({"HOH", "WAT", "DOD"})
_S1_KEYS: tuple[tuple[str, int], ...] = (("B", 51), ("B", 129), ("B", 135), ("B", 161))
_S2_KEYS: frozenset[tuple[str, int]] = frozenset(
    (("A", n) if 81 <= n <= 84 else ("B", n)) for n in pm_types.S2_POCKET_RESSEQS
)
_LOOP_KEYS: frozenset[tuple[str, int]] = frozenset(("B", n) for n in pm_types.LOOP157_159_RESSEQS)
_WORKER_REF_7H2O: sa_align.ReferenceFrame7H2O | None = None


def _r4(val: float | None) -> float | None:
    """Round an optional float to 4 decimal places."""
    return None if val is None else round(val, 4)


def _min_d(a: FloatArray, b: FloatArray) -> float:
    """Return minimum Euclidean distance between two ``(N, 3)`` point clouds."""
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


def _parse_headers(pdb_text: str) -> tuple[float | None, float | None, float | None]:
    """Parse resolution, R-work, and R-free from REMARK 2/3 and autoBUSTER headers."""
    res, rw, rf = (
        float(m.group(1)) if (m := rx.search(pdb_text)) else None
        for rx in (_RE_RES, _RE_RW, _RE_RF)
    )
    if (rw is None or rf is None) and (m_ab := _RE_AB.search(pdb_text)):
        rw = float(m_ab.group(1)) if rw is None else rw
        rf = float(m_ab.group(2)) if rf is None else rf
    return res, rw, rf


def _symmate_contacts(
    st: gemmi.Structure, lig_atoms: list[gemmi.Atom]
) -> tuple[float, bool, bool, int]:
    """Compute minimum heavy-atom crystal symmetry-mate distance to ``LIG`` within 12 A."""
    rad, cut4 = pm_types.SYMMATE_SEARCH_RADIUS_A, pm_types.SYMMATE_CONTACT_CUTOFF_A
    ns = gemmi.NeighborSearch(st[0], st.cell, rad).populate(include_h=False)
    min_d, close_4a = rad, set[tuple[int, int, int, int, tuple[int, int, int]]]()
    for atom in lig_atoms:
        for mk in ns.find_atoms(atom.pos, "\0", radius=rad):
            mres = st[0][mk.chain_idx][mk.residue_idx]
            matom = mres[mk.atom_idx]
            if mres.name.upper() in _WATER_NAMES or matom.element.name.upper() in ("H", "D"):
                continue
            nim = st.cell.find_nearest_pbc_image(atom.pos, matom.pos, mk.image_idx)
            if mk.image_idx == 0 and nim.same_asu():
                continue
            dist = float(nim.dist())
            min_d = min(min_d, dist)
            if dist < cut4:
                sh = (int(nim.pbc_shift[0]), int(nim.pbc_shift[1]), int(nim.pbc_shift[2]))
                close_4a.add((mk.chain_idx, mk.residue_idx, mk.atom_idx, mk.image_idx, sh))
    return round(min_d, 4), min_d < cut4, min_d < pm_types.SYMMATE_TIGHT_CUTOFF_A, len(close_4a)


def _solvent_and_bridges(
    st: gemmi.Structure, lig_xyz: FloatArray, prot_xyz: FloatArray
) -> tuple[int, bool, int, str, int]:
    """Count waters, DMSO, cosolvents, and protein-ligand bridging waters (<= 3.5 A)."""
    w_pts, n_dmso, cosolv = list[list[float]](), 0, set[str]()
    for ch in st[0]:
        for res in ch:
            rn = res.name.strip().upper()
            if rn in _WATER_NAMES:
                for a in res.first_conformer():
                    if a.element.name.upper() not in ("H", "D"):
                        w_pts.append([a.pos.x, a.pos.y, a.pos.z])
                        break
            elif (
                rn != "LIG"
                and not gemmi.find_tabulated_residue(scoring._std_aa_name(rn)).is_amino_acid()
            ):
                n_dmso += int(rn == "DMS")
                cosolv.add(rn)
    n_bridge = 0
    if w_pts and lig_xyz.size > 0 and prot_xyz.size > 0:
        w_arr, cut = np.asarray(w_pts, dtype=np.float64), pm_types.BRIDGING_WATER_CUTOFF_A
        d_l = np.min(np.linalg.norm(w_arr[:, None, :] - lig_xyz[None, :, :], axis=2), axis=1)
        near = w_arr[d_l <= cut]
        if near.shape[0] > 0:
            d_p = np.min(np.linalg.norm(near[:, None, :] - prot_xyz[None, :, :], axis=2), axis=1)
            n_bridge = int(np.count_nonzero(d_p <= cut))
    return len(w_pts), n_dmso > 0, n_dmso, ",".join(sorted(cosolv)), n_bridge


def _safe_chi1(amap: _AtomMap, rk: tuple[str, int]) -> float | None:
    """Return signed chi1 dihedral (N-CA-CB-CG) in degrees, or ``None`` if unavailable."""
    rm = amap.get(rk)
    if rm is None or not {"N", "CA", "CB", "CG"} <= rm.keys():
        return None
    try:
        return round(sa_geom.dihedral_deg(rm["N"][0], rm["CA"][0], rm["CB"][0], rm["CG"][0]), 2)
    except sa_types.StructureAnalysisError:
        return None


def _subset_rmsd(
    amap: _AtomMap,
    ref: sa_align.ReferenceFrame7H2O,
    keys: frozenset[tuple[str, int]],
    *,
    ca_only: bool,
) -> float | None:
    """Compute 7H2O-frame CA or heavy-atom RMSD across a canonical residue subset."""
    sq = [
        float(np.sum((rm[an][0] - ref_rm[an]) ** 2))
        for rk in keys
        if (rm := amap.get(rk)) is not None and (ref_rm := ref.heavy_atoms.get(rk)) is not None
        for an in (("CA",) if ca_only else tuple(ref_rm))
        if an in rm and an in ref_rm
    ]
    return round(float(np.sqrt(np.mean(sq))), 4) if sq else None


def _atom_dist(
    amap: _AtomMap, rk1: tuple[str, int], a1: str, rk2: tuple[str, int], a2: str
) -> float | None:
    """Return rounded Euclidean distance between two canonical receptor atoms, or ``None``."""
    r1, r2 = amap.get(rk1), amap.get(rk2)
    if r1 is None or r2 is None or a1 not in r1 or a2 not in r2:
        return None
    return round(float(np.linalg.norm(r1[a1][0] - r2[a2][0])), 4)


def _classify_subpocket(d_asp129: float | None, d_his51: float | None) -> str:
    """Classify orthosteric binding mode from Asp129 (S1) and His51 (S2/catalytic) distances."""
    cut = pm_types.SUBPOCKET_CONTACT_CUTOFF_A
    da = float("inf") if d_asp129 is None else d_asp129
    dh = float("inf") if d_his51 is None else d_his51
    if da <= cut:
        return "s1_deep" if dh > cut else "s1_s2_bridging"
    return "s2_his51_shifted" if dh <= cut else "rim_solvent_exposed"


def _build_maps(
    unit: dict[str, Any], rot: FloatArray, trans: FloatArray, ref_7h2o: sa_align.ReferenceFrame7H2O
) -> tuple[_AtomMap, dict[tuple[str, int], FloatArray], list[float], FloatArray]:
    """Build 7H2O-aligned canonicalized atom map, native coords, pocket B-factors, and protein."""
    amap, native = _AtomMap(), dict[tuple[str, int], FloatArray]()
    pocket_bs, chunks = list[float](), list[FloatArray]()
    sel = sa_align.select_best_altloc_heavy_atoms
    canon = sa_geom.canonicalize_symmetric_sidechain_atoms
    ns2b_0, ns3_0 = sa_types.CANONICAL_NS2B_RANGE[0], sa_types.CANONICAL_NS3_RANGE[0]
    for ch, st_n, umap in (("A", ns2b_0, unit["m_a"]), ("B", ns3_0, unit["m_b"])):
        for off, res in umap.items():
            rk, raw = (ch, st_n + off), sel(res)
            if raw:
                pts = np.array([v[0] for v in raw.values()], dtype=np.float64)
                native[rk] = pts
                chunks.append(pts)
            aln = {an: (x @ rot.T + trans, el, b, oc) for an, (x, el, b, oc) in raw.items()}
            ref_r = ref_7h2o.heavy_atoms.get(rk)
            amap[rk] = canon(res.name, aln, ref_r) if ref_r else aln
            if rk in sa_types.ORTHOSTERIC_POCKET_RESIDUES:
                pocket_bs.extend(v[2] for v in raw.values())
    return amap, native, pocket_bs, (np.vstack(chunks) if chunks else np.empty((0, 3)))


def analyze_unblinded_crystal(
    *, target_id: str, pdb_text: str, ref_7h2o: sa_align.ReferenceFrame7H2O
) -> UnblindedCrystalRecord:
    """Characterize crystallographic quality, pocket plasticity, and subpocket occupancy.

    Args:
        target_id: Challenge target identifier.
        pdb_text: Full PDB text of the unblinded crystal structure.
        ref_7h2o: Preloaded canonical ``7H2O`` reference frame.

    Returns:
        Frozen ``UnblindedCrystalRecord`` with scalar crystallographic, pocket-state, and
        subpocket features (zero raw 3D coordinates and zero filesystem paths).

    Raises:
        PostmortemError: If parsing, cell validation, ``LIG`` extraction, or alignment fails.
    """
    try:
        st = gemmi.read_pdb_string(pdb_text)
    except Exception as err:
        raise PostmortemError(f"Failed to parse crystal PDB for {target_id}: {err}") from err
    if len(st) == 0 or not st.cell.is_crystal():
        raise PostmortemError(f"Crystal {target_id} has empty model or missing CRYST1 unit cell")
    sg, (res_a, rw, rf) = st.spacegroup_hm.strip(), _parse_headers(pdb_text)
    r_gap = round(rf - rw, 6) if (rw is not None and rf is not None) else None

    lig_cands = [r for ch in st[0] for r in ch if r.name.upper() == "LIG"]
    if not lig_cands:
        raise PostmortemError(f"Ligand LIG not found in unblinded crystal {target_id}")
    _cd = scoring._chain_min_dist_to_points
    s1_pts = scoring._all_ns3_s1_quartet_coords(st[0]) if len(lig_cands) > 1 else np.empty((0, 3))
    lig_res = min(lig_cands, key=lambda r: _cd([r], s1_pts)) if len(s1_pts) > 0 else lig_cands[0]
    lig_has_alt = any(a.has_altloc() for a in lig_res)
    lig_atoms = [a for a in lig_res.first_conformer() if a.element.name.upper() not in ("H", "D")]
    if not lig_atoms:
        raise PostmortemError(f"Ligand LIG has zero heavy atoms in {target_id}")
    lig_xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in lig_atoms], dtype=np.float64)
    lig_occs = [float(a.occ) for a in lig_atoms]
    lig_mean_b = float(np.mean([float(a.b_iso) for a in lig_atoms]))
    min_sym, has_sym4, has_sym3, n_sym4 = _symmate_contacts(st, lig_atoms)

    st_norm = st.clone()
    for ch in st_norm[0]:
        for r in ch:
            if (std := scoring._std_aa_name(r.name)) != r.name:
                r.name = std
    units = sa_align.find_protease_units(st_norm, ref_7h2o)
    if not units:
        raise PostmortemError(f"No canonical ZIKV protease unit in crystal {target_id}")
    unit = min(units, key=lambda u: _cd([*u["m_a"].values(), *u["m_b"].values()], lig_xyz))
    xform, rot, trans = sa_align.align_unit_to_7h2o(
        pdb_id=target_id, source_dataset="unblinded", unit_index=0, unit=unit, ref=ref_7h2o
    )
    amap, native, pocket_bs, prot_xyz = _build_maps(unit, rot, trans, ref_7h2o)
    w_cnt, has_dmso, n_dmso, cosolv_csv, n_bridge = _solvent_and_bridges(st, lig_xyz, prot_xyz)
    pocket_b = round(float(np.mean(pocket_bs)), 4) if pocket_bs else None
    b_ratio = round(lig_mean_b / pocket_b, 4) if (pocket_b and pocket_b > 0.0) else None

    tyr_rm, asp_rm = amap.get(("B", 161)), amap.get(("B", 129))
    tyr_oh = tyr_rm["OH"][0] if (tyr_rm and "OH" in tyr_rm) else None
    tyr_sh = _r4(float(np.linalg.norm(tyr_oh - ref_7h2o.tyr161_oh))) if tyr_oh is not None else None
    tyr_c1, asp_c1 = _safe_chi1(amap, ("B", 161)), _safe_chi1(amap, ("B", 129))
    y_st, d_rot, exp_quad = sa_geom.classify_quadrant(
        tyr161_oh_shift_a=tyr_sh, asp129_chi1_deg=asp_c1
    )
    ods = [asp_rm[a][0] for a in ("OD1", "OD2") if a in asp_rm] if asp_rm else []
    d_dt = (
        _r4(min(float(np.linalg.norm(tyr_oh - o)) for o in ods))
        if (tyr_oh is not None and ods)
        else None
    )

    def _dmin(keys: frozenset[tuple[str, int]] | tuple[tuple[str, int], ...]) -> float | None:
        chks = [native[rk] for rk in keys if rk in native and native[rk].size > 0]
        return _min_d(np.vstack(chks), lig_xyz) if chks else None

    d_h51, d_d129, d_y161, d_s135 = (_dmin((("B", n),)) for n in (51, 129, 161, 135))
    if (d_s1q := _dmin(_S1_KEYS)) is None:
        raise PostmortemError(f"No S1 quartet atoms aligned in unblinded crystal {target_id}")
    d_ns2b = _dmin(tuple(rk for rk in native if rk[0] == "A"))
    d_triad, d_s2 = _dmin(sa_types.CATALYTIC_TRIAD_RESIDUES), _dmin(_S2_KEYS)
    cut, ortho_res = pm_types.CONTACT_CUTOFF_A, sa_types.ORTHOSTERIC_POCKET_RESIDUES
    n_cres = sum(1 for pts in native.values() if _min_d(pts, lig_xyz) <= cut)
    lig_c7 = np.mean(lig_xyz @ rot.T + trans, axis=0)
    d_ortho = float(np.linalg.norm(lig_c7 - ref_7h2o.orthosteric_centroid))

    return UnblindedCrystalRecord(
        target_id=target_id,
        space_group=sg,
        is_p4322="P 43 2 2" in sg,
        resolution_angstrom=_r4(res_a),
        r_work=_r4(rw),
        r_free=_r4(rf),
        r_gap=r_gap,
        cell_a_a=round(float(st.cell.a), 3),
        cell_b_a=round(float(st.cell.b), 3),
        cell_c_a=round(float(st.cell.c), 3),
        cell_volume_a3=round(float(st.cell.volume), 1),
        lig_heavy_atoms=len(lig_atoms),
        lig_mean_occupancy=round(float(np.mean(lig_occs)), 4),
        lig_min_occupancy=round(float(np.min(lig_occs)), 4),
        lig_has_altloc=lig_has_alt,
        lig_mean_b_a2=round(lig_mean_b, 4),
        pocket_mean_b_a2=pocket_b,
        lig_b_ratio=b_ratio,
        water_count=w_cnt,
        has_modeled_dmso=has_dmso,
        n_dmso=n_dmso,
        cosolvents_csv=cosolv_csv,
        exp_min_symmate_dist_a=min_sym,
        exp_has_symmate_contact_lt_4a=has_sym4,
        exp_has_symmate_contact_lt_3a=has_sym3,
        exp_n_symmate_atoms_lt_4a=n_sym4,
        exp_ca_rmsd_to_7h2o_a=round(float(xform.ca_rmsd_a), 4),
        exp_pocket_ca_rmsd_to_7h2o_a=_subset_rmsd(amap, ref_7h2o, ortho_res, ca_only=True),
        exp_pocket_heavy_rmsd_to_7h2o_a=_subset_rmsd(amap, ref_7h2o, ortho_res, ca_only=False),
        exp_tyr161_oh_shift_a=tyr_sh,
        exp_tyr161_chi1_deg=tyr_c1,
        exp_tyr161_state=y_st.value,
        exp_asp129_chi1_deg=asp_c1,
        exp_asp129_rotamer=d_rot.value,
        exp_quadrant=exp_quad,
        exp_loop157_159_ca_shift_a=_subset_rmsd(amap, ref_7h2o, _LOOP_KEYS, ca_only=True),
        exp_d_ser135_his51_a=_atom_dist(amap, ("B", 135), "OG", ("B", 51), "NE2"),
        exp_d_asp129_tyr161_a=d_dt,
        exp_d_asp75_gly82_ca_a=_atom_dist(amap, ("B", 75), "CA", ("A", 82), "CA"),
        exp_lig_min_d_s1_quartet_a=round(d_s1q, 4),
        exp_lig_min_d_his51_a=_r4(d_h51),
        exp_lig_min_d_asp129_a=_r4(d_d129),
        exp_lig_min_d_tyr161_a=_r4(d_y161),
        exp_lig_min_d_ser135_a=_r4(d_s135),
        exp_lig_min_d_ns2b_a=_r4(d_ns2b),
        exp_lig_dist_to_7h2o_ortho_centroid_a=round(d_ortho, 4),
        exp_n_contact_residues_4a=n_cres,
        exp_contacts_tyr161=d_y161 is not None and d_y161 <= cut,
        exp_contacts_asp129=d_d129 is not None and d_d129 <= cut,
        exp_contacts_catalytic_triad=d_triad is not None and d_triad <= cut,
        exp_contacts_ns2b=d_ns2b is not None and d_ns2b <= cut,
        exp_contacts_s2_pocket=d_s2 is not None and d_s2 <= cut,
        exp_n_bridging_waters_3p5a=n_bridge,
        exp_subpocket_class=_classify_subpocket(d_d129, d_h51),
    )


def _init_crystal_worker(ref_7h2o_pdb_str: str) -> None:
    """Initialize per-process canonical 7H2O frame in crystal analysis workers."""
    global _WORKER_REF_7H2O
    _WORKER_REF_7H2O = sa_align.load_reference_7h2o(Path(ref_7h2o_pdb_str))


def _crystal_worker(task: tuple[str, str]) -> UnblindedCrystalRecord:
    """Characterize a single unblinded crystal inside a worker process."""
    if _WORKER_REF_7H2O is None:
        raise PostmortemError("Crystal worker invoked before 7H2O reference initialization")
    return analyze_unblinded_crystal(target_id=task[0], pdb_text=task[1], ref_7h2o=_WORKER_REF_7H2O)


def analyze_all_unblinded_crystals(
    *, unblinded_dir: Path, ref_7h2o_pdb: Path, workers: int = 8
) -> list[UnblindedCrystalRecord]:
    """Characterize all unblinded crystal PDB structures in ``unblinded_dir``.

    Args:
        unblinded_dir: Directory containing ``*.pdb`` unblinded crystal structures.
        ref_7h2o_pdb: Path to canonical ``7H2O`` reference receptor PDB.
        workers: Number of worker processes (``<= 1`` runs sequentially in-process).

    Returns:
        List of ``UnblindedCrystalRecord`` sorted deterministically by ``target_id``.

    Raises:
        PostmortemError: If inputs are missing, empty, or any crystal fails characterization.
    """
    if not unblinded_dir.is_dir() or not ref_7h2o_pdb.is_file():
        raise PostmortemError("Required crystal analysis input path missing")
    pdb_paths = sorted(unblinded_dir.glob("*.pdb"))
    if not pdb_paths:
        raise PostmortemError(f"No PDB files found in unblinded directory: {unblinded_dir}")
    tasks = [(p.stem, p.read_text(encoding="utf-8", errors="replace")) for p in pdb_paths]
    if workers <= 1:
        ref = sa_align.load_reference_7h2o(ref_7h2o_pdb)
        return [analyze_unblinded_crystal(target_id=t, pdb_text=x, ref_7h2o=ref) for t, x in tasks]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_crystal_worker, initargs=(str(ref_7h2o_pdb),)
    ) as pool:
        return sorted(pool.map(_crystal_worker, tasks), key=lambda rec: rec.target_id)
