# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Falsifiable Go/No-Go verification suite for Stage-02 manifold & structure_analysis hardening."""

from __future__ import annotations

import importlib.util
import itertools
import math
from collections import deque
from pathlib import Path

import gemmi
import numpy as np
import polars as pl
import pytest

from scienting.openbind1.experimental_benchmark import (
    _load_density_maps,
    evaluate_conformation_state,
)
from scienting.openbind1.structure_analysis.alignment import (
    align_unit_to_7h2o,
    find_protease_units,
    load_reference_7h2o,
    select_best_altloc_heavy_atoms,
)
from scienting.openbind1.structure_analysis.ensemble import compute_residue_flexibility
from scienting.openbind1.structure_analysis.geometry import (
    canonicalize_symmetric_sidechain_atoms,
    compute_backbone_peptide_stats,
)
from scienting.openbind1.structure_analysis.interactions import extract_ligand_interactions
from scienting.openbind1.structure_analysis.metrics import extract_structure_geometry_metrics
from scienting.openbind1.structure_analysis.solvent_channels import (
    analyze_periodic_percolation,
    compute_channel_percolation_profile,
    compute_periodic_clearance_grid,
    pocket_voxel_from_position,
)
from scienting.openbind1.structure_analysis.types import (
    CORE_LEAD_POCKET_RESIDUES,
    EXTENDED_POCKET_RESIDUES,
    ORTHOSTERIC_POCKET_RESIDUES,
    StructureAnalysisError,
)
from scienting.openbind1.triage import _get_polymer_chains, _load_structure

REPO_ROOT = Path(__file__).resolve().parents[1]
REF_7H2O_PDB = REPO_ROOT / "data" / "holo_library" / "receptors_154" / "7H2O.pdb"
COMMITTED_29HN_CIF = REPO_ROOT / "data" / "holo_library" / "pdb_000029hn.cif.gz"
RAW_7H2O_CIF = REPO_ROOT / "data" / "raw" / "openbind1_inputs" / "files" / "pdb_00007h2o.cif.gz"
RAW_7H2O_SF = REPO_ROOT / "data" / "raw" / "openbind1_inputs" / "files" / "pdb_00007h2o.sf.cif.gz"


def _make_peptide_pair(
    d_cn: float,
    omega_deg: float = 180.0,
) -> tuple[
    dict[str, tuple[np.ndarray, str, float, float]],
    dict[str, tuple[np.ndarray, str, float, float]],
]:
    rad = math.radians(omega_deg)
    r1 = {
        "CA": (np.array([0.0, 1.5, 0.0], dtype=np.float64), "C", 20.0, 1.0),
        "C": (np.array([0.0, 0.0, 0.0], dtype=np.float64), "C", 20.0, 1.0),
    }
    r2 = {
        "N": (np.array([d_cn, 0.0, 0.0], dtype=np.float64), "N", 20.0, 1.0),
        "CA": (
            np.array([d_cn, 1.5 * math.cos(rad), 1.5 * math.sin(rad)], dtype=np.float64),
            "C",
            20.0,
            1.0,
        ),
    }
    return r1, r2


def _voxel_bfs_reference_oracle(
    open_mask: np.ndarray,
    *,
    connectivity: int,
) -> tuple[bool, tuple[bool, bool, bool], np.ndarray]:
    """Rung-1 brute-force voxel-level periodic shift-BFS oracle for parity tests."""
    nu, nv, nw = open_mask.shape
    neighbors = (
        ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        if connectivity == 6
        else tuple(
            (du, dv, dw)
            for du, dv, dw in itertools.product((-1, 0, 1), repeat=3)
            if (du, dv, dw) != (0, 0, 0)
        )
    )
    visited = np.zeros((nu, nv, nw), dtype=np.int32)
    su = np.zeros((nu, nv, nw), dtype=np.int16)
    sv = np.zeros((nu, nv, nw), dtype=np.int16)
    sw = np.zeros((nu, nv, nw), dtype=np.int16)
    perc_mask = np.zeros((nu, nv, nw), dtype=bool)
    any_axes = [False, False, False]
    comp_id = 0
    for u0, v0, w0 in np.argwhere(open_mask):
        iu0, iv0, iw0 = int(u0), int(v0), int(w0)
        if visited[iu0, iv0, iw0] != 0:
            continue
        comp_id += 1
        visited[iu0, iv0, iw0] = comp_id
        q: deque[tuple[int, int, int]] = deque([(iu0, iv0, iw0)])
        comp_vox = [(iu0, iv0, iw0)]
        comp_axes = [False, False, False]
        while q:
            u, v, w = q.popleft()
            cu, cv, cw = int(su[u, v, w]), int(sv[u, v, w]), int(sw[u, v, w])
            for du, dv, dw in neighbors:
                nu_i, nv_i, nw_i = u + du, v + dv, w + dw
                nsu = cu + (1 if nu_i >= nu else (-1 if nu_i < 0 else 0))
                nsv = cv + (1 if nv_i >= nv else (-1 if nv_i < 0 else 0))
                nsw = cw + (1 if nw_i >= nw else (-1 if nw_i < 0 else 0))
                wu, wv, ww = nu_i % nu, nv_i % nv, nw_i % nw
                if not open_mask[wu, wv, ww]:
                    continue
                if visited[wu, wv, ww] == 0:
                    visited[wu, wv, ww] = comp_id
                    su[wu, wv, ww], sv[wu, wv, ww], sw[wu, wv, ww] = nsu, nsv, nsw
                    q.append((wu, wv, ww))
                    comp_vox.append((wu, wv, ww))
                elif visited[wu, wv, ww] == comp_id:
                    comp_axes[0] |= nsu != int(su[wu, wv, ww])
                    comp_axes[1] |= nsv != int(sv[wu, wv, ww])
                    comp_axes[2] |= nsw != int(sw[wu, wv, ww])
        if any(comp_axes):
            for ax in range(3):
                any_axes[ax] |= comp_axes[ax]
            for vx, vy, vz in comp_vox:
                perc_mask[vx, vy, vz] = True
    return bool(np.any(perc_mask)), (any_axes[0], any_axes[1], any_axes[2]), perc_mask


def test_canonicalize_symmetric_sidechain_atoms_preserves_b_and_occ_and_drops_tyr150_flip() -> None:
    """Verify ring/carboxylate/guanidinium swap keeps (b_iso, occ) and fixes 29HN B:TYR150 flip."""
    ref_tyr = {
        "CG": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "CD1": np.array([1.2, 0.7, 0.0], dtype=np.float64),
        "CD2": np.array([1.2, -0.7, 0.0], dtype=np.float64),
        "CE1": np.array([2.6, 0.7, 0.0], dtype=np.float64),
        "CE2": np.array([2.6, -0.7, 0.0], dtype=np.float64),
        "CZ": np.array([3.8, 0.0, 0.0], dtype=np.float64),
    }
    # Inverted CD1<->CD2 and CE1<->CE2 with distinct (b_iso, occ) payloads.
    inverted_tyr = {
        "CG": (ref_tyr["CG"].copy(), "C", 15.0, 1.0),
        "CD1": (ref_tyr["CD2"].copy(), "C", 11.0, 0.85),
        "CD2": (ref_tyr["CD1"].copy(), "C", 22.0, 0.95),
        "CE1": (ref_tyr["CE2"].copy(), "C", 33.0, 0.65),
        "CE2": (ref_tyr["CE1"].copy(), "C", 44.0, 0.75),
        "CZ": (ref_tyr["CZ"].copy(), "C", 18.0, 1.0),
    }
    canon = canonicalize_symmetric_sidechain_atoms("TYR", inverted_tyr, ref_tyr)

    sq_err = [float(np.sum((canon[k][0] - ref_tyr[k]) ** 2)) for k in ref_tyr]
    assert math.sqrt(float(np.mean(sq_err))) < 1.0e-12
    # Verify (b_iso, occ) travel with swapped atoms and original mapping is not mutated.
    assert canon["CD1"][2] == 22.0 and canon["CD1"][3] == 0.95
    assert canon["CD2"][2] == 11.0 and canon["CD2"][3] == 0.85
    assert canon["CE1"][2] == 44.0 and canon["CE1"][3] == 0.75
    assert canon["CE2"][2] == 33.0 and canon["CE2"][3] == 0.65
    assert inverted_tyr["CD1"][2] == 11.0

    # Verify ASP carboxylate, GLU carboxylate, and ARG guanidinium symmetry swaps too.
    for resname, (a1, a2) in (
        ("ASP", ("OD1", "OD2")),
        ("GLU", ("OE1", "OE2")),
        ("ARG", ("NH1", "NH2")),
    ):
        elem = "N" if resname == "ARG" else "O"
        ref_map = {
            a1: np.array([1.0, 1.0, 0.0], dtype=np.float64),
            a2: np.array([1.0, -1.0, 0.0], dtype=np.float64),
        }
        mob_map = {
            a1: (ref_map[a2].copy(), elem, 21.5, 0.60),
            a2: (ref_map[a1].copy(), elem, 34.5, 0.90),
        }
        out_map = canonicalize_symmetric_sidechain_atoms(resname, mob_map, ref_map)
        assert np.allclose(out_map[a1][0], ref_map[a1], atol=1.0e-12)
        assert out_map[a1][2] == 34.5 and out_map[a1][3] == 0.90
        assert out_map[a2][2] == 21.5 and out_map[a2][3] == 0.60

    # Real-crystal regression on committed 7H2O + 29HN (29HN carries a native B:TYR150 ring flip).
    ref = load_reference_7h2o(REF_7H2O_PDB)
    ensemble = []
    for pid, path in (("7H2O", REF_7H2O_PDB), ("29HN", COMMITTED_29HN_CIF)):
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        unit = find_protease_units(st, ref)[0]
        xf, rot, trans = align_unit_to_7h2o(
            pdb_id=pid, source_dataset="unit_test", unit_index=0, unit=unit, ref=ref
        )
        _, amap, aflags = extract_structure_geometry_metrics(
            st=st, unit=unit, xform=xf, rot=rot, trans=trans, ref=ref
        )
        ensemble.append((pid, amap, aflags))

    rmsf_df = compute_residue_flexibility(ensemble_maps=ensemble, ref=ref)
    tyr150 = rmsf_df.filter((pl.col("chain") == "B") & (pl.col("resnum") == 150)).to_dicts()[0]
    assert float(tyr150["heavy_rmsf_a"]) < 0.25


def test_backbone_peptide_stats_proline_aware_via_resnames() -> None:
    """Verify Proline-aware 1.341 A peptide bond via optional resnames without ZIKV hardcoding."""
    r1, r2 = _make_peptide_pair(d_cn=1.341)
    amap = {("B", 130): r1, ("B", 131): r2}
    seqs = {("B", 130): 130, ("B", 131): 131}

    # Explicit PRO at B:131 matches Engh & Huber 1.341 A to < 1e-4 A.
    dev_pro, n_cis, n_tw = compute_backbone_peptide_stats(amap, seqs, resnames={("B", 131): "PRO"})
    assert dev_pro < 1.0e-4 and n_cis == 0 and n_tw == 0

    # Backward compatibility when resnames=None uses 1.329 A ideal (|1.341 - 1.329| = 0.012 A).
    dev_default, _, _ = compute_backbone_peptide_stats(amap, seqs, resnames=None)
    assert abs(dev_default - 0.012) < 1.0e-4

    # WNV homolog Proline at B:157 works dynamically with zero ZIKV residue-number hardcoding.
    dev_wnv, _, _ = compute_backbone_peptide_stats(
        {("B", 156): r1, ("B", 157): r2},
        {("B", 156): 156, ("B", 157): 157},
        resnames={("B", 157): "PRO"},
    )
    assert dev_wnv < 1.0e-4

    # Hallucinated non-PRO positions (A:73, B:169) MUST stay 1.329 A when resnames says non-PRO.
    r_np1, r_np2 = _make_peptide_pair(d_cn=1.329)
    dev_nonpro, _, _ = compute_backbone_peptide_stats(
        {("A", 72): r_np1, ("A", 73): r_np2, ("B", 168): r_np1, ("B", 169): r_np2},
        {("A", 72): 72, ("A", 73): 73, ("B", 168): 168, ("B", 169): 169},
        resnames={("A", 73): "GLY", ("B", 169): "ARG"},
    )
    assert dev_nonpro < 1.0e-4


def test_clearance_grid_deduplicates_altlocs() -> None:
    """Verify compute_periodic_clearance_grid ignores minor altlocs blocking a solvent channel."""
    st = gemmi.Structure()
    st.name = "ALT_TEST"
    st.cell = gemmi.UnitCell(20.0, 20.0, 20.0, 90.0, 90.0, 90.0)
    st.spacegroup_hm = "P 1"

    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name = "ALA"
    res.seqid = gemmi.SeqId("1")

    # Major conformer A (occ=0.7) sits at origin; minor conformer B (occ=0.3) blocks channel center.
    atom_a = gemmi.Atom()
    atom_a.name = "CA"
    atom_a.altloc = "A"
    atom_a.occ = 0.7
    atom_a.element = gemmi.Element("C")
    atom_a.pos = gemmi.Position(0.0, 0.0, 0.0)
    res.add_atom(atom_a)

    atom_b = gemmi.Atom()
    atom_b.name = "CA"
    atom_b.altloc = "B"
    atom_b.occ = 0.3
    atom_b.element = gemmi.Element("C")
    atom_b.pos = gemmi.Position(10.0, 10.0, 10.0)
    res.add_atom(atom_b)

    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)

    grid = compute_periodic_clearance_grid(st, grid_spacing_a=1.0)
    arr = np.array(grid, copy=False)
    v_origin = pocket_voxel_from_position(st.cell, arr.shape, np.array([0.0, 0.0, 0.0]))
    v_center = pocket_voxel_from_position(st.cell, arr.shape, np.array([10.0, 10.0, 10.0]))
    assert float(arr[v_origin]) == 0.0
    # Periodic distance from (10,10,10) to (0,0,0) in 20^3 cell is 10*sqrt(3)=17.32 A; minus 1.70 A
    # C vdW radius gives 15.62 A (strictly > 10.0 A; would be 0.0 A if minor altloc B leaked in!).
    assert float(arr[v_center]) > 10.0


def test_periodic_percolation_26conn_diagonal_and_trapped_cavity_regression() -> None:
    """Verify 26-conn diagonal cylinder recovery, trapped-cavity guard, oracle parity, and 7H2O."""
    # (i) Analytical R=4.20 A periodic (1, 1, 1) diagonal cylinder on 20^3 grid at 1.0 A spacing.
    size = 20
    radius_a = 4.20
    coords = np.arange(size, dtype=np.float64)
    u, v, w = np.meshgrid(coords, coords, coords, indexing="ij")
    # Minimum periodic perpendicular distance to the (1, 1, 1) diagonal line through the origin.
    du_v = ((u - v + size / 2.0) % size) - size / 2.0
    dv_w = ((v - w + size / 2.0) % size) - size / 2.0
    dw_u = ((w - u + size / 2.0) % size) - size / 2.0
    d_perp = np.sqrt((du_v * du_v + dv_w * dv_w + dw_u * dw_u) / 3.0)
    cyl_clear = np.maximum(0.0, radius_a - d_perp).astype(np.float32)

    prof_26, _ = compute_channel_percolation_profile(cyl_clear, connectivity=26)
    prof_6, _ = compute_channel_percolation_profile(cyl_clear, connectivity=6)
    assert prof_26["critical_bulk_percolation_radius_a"] >= 4.10
    assert prof_6["critical_bulk_percolation_radius_a"] <= 3.50

    m26, _ = analyze_periodic_percolation(cyl_clear, probe_radius_a=4.15, connectivity=26)
    assert m26.percolates is True
    assert m26.percolation_axes == (True, True, True)

    # (ii) Trapped-bubble regression with explicit search_radius_voxels=1 stays False.
    trap_grid = np.zeros((10, 10, 10), dtype=np.float32)
    trap_grid[5, 5, :] = 3.5
    trap_grid[1, 1, 1] = 3.5
    m_trap, _ = analyze_periodic_percolation(
        trap_grid, probe_radius_a=2.0, pocket_voxel=(1, 1, 1), search_radius_voxels=1
    )
    assert m_trap.pocket_reachable_from_bulk is False
    m_tube, _ = analyze_periodic_percolation(
        trap_grid, probe_radius_a=2.0, pocket_voxel=(5, 5, 5), search_radius_voxels=1
    )
    assert m_tube.pocket_reachable_from_bulk is True

    # Invalid connectivity / negative search radius fail fast.
    with pytest.raises(StructureAnalysisError):
        analyze_periodic_percolation(trap_grid, probe_radius_a=2.0, connectivity=18)
    with pytest.raises(StructureAnalysisError):
        analyze_periodic_percolation(trap_grid, probe_radius_a=2.0, search_radius_voxels=-1)

    # (iii) Exact parity vs brute-force voxel shift-BFS oracle on random periodic 8^3 grid.
    rng = np.random.default_rng(2026)
    rand_clear = rng.uniform(0.0, 3.0, size=(8, 8, 8)).astype(np.float32)
    for conn in (6, 26):
        fast_m, fast_mask = analyze_periodic_percolation(
            rand_clear, probe_radius_a=1.65, connectivity=conn
        )
        ref_perc, ref_axes, ref_mask = _voxel_bfs_reference_oracle(
            rand_clear >= np.float32(1.65), connectivity=conn
        )
        assert fast_m.percolates is ref_perc
        assert fast_m.percolation_axes == ref_axes
        assert np.array_equal(fast_mask, ref_mask)

    # (iv) Live 7H2O 0.5 A pocket-cavity query when raw mmCIF is materialized; plus committed 29HN.
    if RAW_7H2O_CIF.is_file():
        spec = importlib.util.spec_from_file_location(
            "export_molstar_channels", REPO_ROOT / "scripts" / "export_molstar_channels.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _extract_asu_chains = mod._extract_asu_chains

        st7 = gemmi.read_structure(str(RAW_7H2O_CIF))
        st7.setup_entities()
        _, _, _, pocket_pos, _ = _extract_asu_chains(st7, REF_7H2O_PDB)
        grid7 = compute_periodic_clearance_grid(st7, grid_spacing_a=0.5)
        arr7 = np.array(grid7, copy=False)
        pv7 = pocket_voxel_from_position(st7.cell, arr7.shape, pocket_pos)
        assert float(arr7[pv7]) > 2.0
        prof7, _ = compute_channel_percolation_profile(
            arr7,
            pocket_voxel=pv7,
            connectivity=26,
            search_radius_voxels=7,
            spherical_search=True,
        )
        assert prof7["critical_pocket_access_radius_a"] >= 3.0
    else:
        st29 = gemmi.read_structure(str(COMMITTED_29HN_CIF))
        st29.setup_entities()
        grid29 = compute_periodic_clearance_grid(st29, grid_spacing_a=1.0)
        arr29 = np.array(grid29, copy=False)
        prof29, _ = compute_channel_percolation_profile(arr29, connectivity=26)
        assert prof29["critical_bulk_percolation_radius_a"] >= 5.0


def test_ligand_matched_altloc_preserves_tuple_order_and_sidechain_fallback() -> None:
    """Verify preferred_altloc preserves (xyz, elem, b_iso, occ) and per-atom sidechain fallback."""
    res = gemmi.Residue()
    res.name = "TYR"
    res.seqid = gemmi.SeqId("161")

    def _add(
        name: str, elem: str, xyz: tuple[float, float, float], alt: str, b: float, occ: float
    ) -> None:
        a = gemmi.Atom()
        a.name = name
        a.element = gemmi.Element(elem)
        a.pos = gemmi.Position(*xyz)
        a.altloc = alt if alt else "\x00"
        a.b_iso = b
        a.occ = occ
        res.add_atom(a)

    # Unsplit backbone (alt="").
    for name, elem, xyz in (
        (" N  ", "N", (0.0, 0.0, 0.0)),
        (" CA ", "C", (1.4, 0.0, 0.0)),
        (" C  ", "C", (2.1, 1.3, 0.0)),
        (" O  ", "O", (1.5, 2.4, 0.0)),
    ):
        _add(name, elem, xyz, "", 20.0, 1.0)

    # Split sidechain with A (b=25, occ=0.7) and B (b=30, occ=0.3); padded names test .strip().
    sc_specs = (
        (" CB ", "C", (1.8, -1.2, 0.5)),
        (" CG ", "C", (3.2, -1.5, 0.5)),
        (" OH ", "O", (6.0, -2.0, 0.5)),
    )
    for name, elem, (x, y, z) in sc_specs:
        _add(name, elem, (x, y, z), "A", 25.0, 0.7)
        _add(name, elem, (x, y, z + 2.0), "B", 30.0, 0.3)

    # Query absent preferred_altloc="C": all sidechain atoms fall back to A with exact tuple order.
    sel_c = select_best_altloc_heavy_atoms(res, preferred_altloc="C")
    assert set(sel_c.keys()) == {"N", "CA", "C", "O", "CB", "CG", "OH"}
    for bb in ("N", "CA", "C", "O"):
        assert sel_c[bb][2] == 20.0 and sel_c[bb][3] == 1.0
    for sc in ("CB", "CG", "OH"):
        assert sel_c[sc][2] == pytest.approx(25.0, abs=1.0e-5)  # b_iso at index 2 (NEVER swapped!)
        assert sel_c[sc][3] == pytest.approx(0.7, abs=1.0e-5)  # occ at index 3
        assert sel_c[sc][0][2] == pytest.approx(0.5)

    # Query present preferred_altloc="B": sidechain chooses B even though occ 0.3 < 0.7.
    sel_b = select_best_altloc_heavy_atoms(res, preferred_altloc="B")
    assert set(sel_b.keys()) == {"N", "CA", "C", "O", "CB", "CG", "OH"}
    for sc in ("CB", "CG", "OH"):
        assert sel_b[sc][2] == pytest.approx(30.0, abs=1.0e-5)
        assert sel_b[sc][3] == pytest.approx(0.3, abs=1.0e-5)
        assert sel_b[sc][0][2] == pytest.approx(2.5)

    # Verify extract_ligand_interactions pairs a ligand in altloc "B" with protein conformer "B".
    ref = load_reference_7h2o(REF_7H2O_PDB)
    anchor = ref.orthosteric_centroid.copy()
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch_b = gemmi.Chain("B")
    prot_res = gemmi.Residue()
    prot_res.name = "TYR"
    prot_res.seqid = gemmi.SeqId("161")
    # Protein conformer A (occ=0.7) is 8 A away; conformer B (occ=0.3) H-bonds at 2.8 A.
    for alt, occ, shift_x in (("A", 0.7, 8.0), ("B", 0.3, 2.8)):
        a_oh = gemmi.Atom()
        a_oh.name = "OH"
        a_oh.element = gemmi.Element("O")
        a_oh.altloc = alt
        a_oh.occ = occ
        a_oh.b_iso = 25.0
        a_oh.pos = gemmi.Position(*(anchor + np.array([shift_x, 0.0, 0.0])).tolist())
        prot_res.add_atom(a_oh)
    ch_b.add_residue(prot_res)

    lig_res = gemmi.Residue()
    lig_res.name = "LIG"
    lig_res.seqid = gemmi.SeqId("401")
    for idx, (el, off) in enumerate(
        (
            ("N", np.array([0.0, 0.0, 0.0])),
            ("C", np.array([-1.4, 0.0, 0.0])),
            ("C", np.array([-2.1, 1.2, 0.0])),
            ("C", np.array([-2.1, -1.2, 0.0])),
            ("C", np.array([-3.5, 1.2, 0.0])),
            ("C", np.array([-3.5, -1.2, 0.0])),
        )
    ):
        at = gemmi.Atom()
        at.name = f"{el}{idx}"
        at.element = gemmi.Element(el)
        at.altloc = "B"
        at.occ = 0.35
        at.pos = gemmi.Position(*(anchor + off).tolist())
        lig_res.add_atom(at)
    ch_b.add_residue(lig_res)
    model.add_chain(ch_b)
    st.add_model(model)

    rows = extract_ligand_interactions(
        pdb_id="MOCK",
        source_dataset="unit_test",
        st=st,
        unit={"unit_index": 0, "m_a": {}, "m_b": {145: prot_res}},
        rot=np.eye(3, dtype=np.float64),
        trans=np.zeros(3, dtype=np.float64),
        ref=ref,
    )
    assert len(rows) == 1
    assert rows[0]["n_hbond_atom_pairs"] >= 1


def test_load_density_maps_recovers_pdbx_delphwt(tmp_path: Path) -> None:
    """Verify _load_density_maps loads pdbx_DELPHWT (synthetic always + raw 7H2O when present)."""
    sf_good = tmp_path / "synthetic_good.sf.cif"
    sf_good.write_text(
        "data_rTESTsf\n"
        "_cell.length_a 20.0\n"
        "_cell.length_b 20.0\n"
        "_cell.length_c 20.0\n"
        "_cell.angle_alpha 90.0\n"
        "_cell.angle_beta 90.0\n"
        "_cell.angle_gamma 90.0\n"
        "_symmetry.space_group_name_H-M 'P 1'\n"
        "loop_\n"
        "_refln.index_h\n"
        "_refln.index_k\n"
        "_refln.index_l\n"
        "_refln.pdbx_FWT\n"
        "_refln.pdbx_PHWT\n"
        "_refln.pdbx_DELFWT\n"
        "_refln.pdbx_DELPHWT\n"
        "1 0 0 100.0 0.0 25.0 45.0\n"
        "0 1 0 80.0 90.0 18.0 120.0\n"
        "0 0 1 60.0 180.0 15.0 210.0\n"
        "1 1 0 50.0 45.0 12.0 300.0\n"
        "1 1 1 40.0 135.0 10.0 60.0\n",
        encoding="utf-8",
    )
    map_2fofc, map_fofc = _load_density_maps(sf_good)
    assert map_2fofc is not None
    assert map_fofc is not None
    assert float(np.max(np.abs(np.array(map_fofc, copy=False)))) > 1.0

    # Regression guard: the broken legacy typo pdbx_PHDELWT must NOT load as pdbx_DELPHWT.
    sf_typo = tmp_path / "synthetic_typo.sf.cif"
    sf_typo.write_text(
        sf_good.read_text(encoding="utf-8").replace("pdbx_DELPHWT", "pdbx_PHDELWT"),
        encoding="utf-8",
    )
    map_2f_typo, map_fo_typo = _load_density_maps(sf_typo)
    assert map_2f_typo is not None
    assert map_fo_typo is None

    if RAW_7H2O_SF.is_file():
        raw_2f, raw_fo = _load_density_maps(RAW_7H2O_SF)
        assert raw_2f is not None
        assert raw_fo is not None
        assert float(np.max(np.abs(np.array(raw_fo, copy=False)))) > 1.0


def test_extended_pocket_ontologies_and_conformation_state_alignment() -> None:
    """Verify extended pocket residue sets and multi-dimer closed vs open conformation_state."""
    core_added = CORE_LEAD_POCKET_RESIDUES - ORTHOSTERIC_POCKET_RESIDUES
    ext_added = EXTENDED_POCKET_RESIDUES - CORE_LEAD_POCKET_RESIDUES
    assert len(ORTHOSTERIC_POCKET_RESIDUES) == 18
    assert ORTHOSTERIC_POCKET_RESIDUES < CORE_LEAD_POCKET_RESIDUES
    assert core_added == {("B", 153), ("B", 155), ("B", 159)}
    assert CORE_LEAD_POCKET_RESIDUES < EXTENDED_POCKET_RESIDUES
    assert ext_added == {("B", 36), ("B", 52), ("B", 154)}
    assert ("A", 86) not in EXTENDED_POCKET_RESIDUES

    # Build synthetic 2-dimer non-P4322 crystal (exact failure mode of 5GJ4/5GPI/7IAQ-7IAU).
    st_29hn = _load_structure(COMMITTED_29HN_CIF)
    ref_ns2b, ref_ns3 = _get_polymer_chains(st_29hn[0])
    assert ref_ns2b is not None and ref_ns3 is not None

    cs_p4322, rmsd_p4322, _ = evaluate_conformation_state(
        st_29hn, ref_ns2b, ref_ns3, primary_method="X-RAY DIFFRACTION", is_p4322=True
    )
    assert cs_p4322 == "closed_p4322" and rmsd_p4322 is not None and rmsd_p4322 < 1.0e-3

    # Duplicate both chains to form a 2-dimer P 21 21 21 ASU (A,B + C,D).
    st_dimer = st_29hn.clone()
    st_dimer.spacegroup_hm = "P 21 21 21"
    ch_c = ref_ns2b.clone()
    ch_c.name = "C"
    ch_d = ref_ns3.clone()
    ch_d.name = "D"
    shift = gemmi.Transform(gemmi.Mat33(), gemmi.Vec3(40.0, 0.0, 0.0))
    for ch_extra in (ch_c, ch_d):
        for r in ch_extra:
            for a in r:
                a.pos = gemmi.Position(shift.apply(a.pos))
        st_dimer[0].add_chain(ch_extra)
    cs_other, rmsd_other, _ = evaluate_conformation_state(
        st_dimer, ref_ns2b, ref_ns3, primary_method="X-RAY DIFFRACTION", is_p4322=False
    )
    assert cs_other == "closed_other_sg" and rmsd_other is not None and rmsd_other < 0.05

    # Displacing NS2B hairpin A:81-85 by +25 A must classify as open_or_displaced.
    st_open = st_29hn.clone()
    st_open.spacegroup_hm = "P 41 21 2"
    open_ns2b, _ = _get_polymer_chains(st_open[0])
    assert open_ns2b is not None
    for r in open_ns2b:
        if r.seqid.num is not None and 80 <= r.seqid.num <= 88:
            for a in r:
                a.pos = gemmi.Position(a.pos.x + 25.0, a.pos.y, a.pos.z)
    cs_open, _, _ = evaluate_conformation_state(
        st_open, ref_ns2b, ref_ns3, primary_method="X-RAY DIFFRACTION", is_p4322=False
    )
    assert cs_open == "open_or_displaced"

    cs_em, rmsd_em, tr_em = evaluate_conformation_state(
        st_29hn, ref_ns2b, ref_ns3, primary_method="ELECTRON MICROSCOPY", is_p4322=False
    )
    assert cs_em == "cryo_em" and rmsd_em is None and tr_em is None
