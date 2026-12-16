#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Export periodic P 4_3 2 2 crystallographic solvent-channel analysis and Mol* .mvsx scene.

Computes the exact periodic Euclidean clearance radius field (Angstrom from nearest crystal-lattice
protein vdW surface) across the full P 4_3 2 2 unit cell, runs periodic 3D shift-vector BFS
percolation to discard isolated trapped cavities and determine the exact critical soaking
bottleneck radius, and packages:

- ``results/molstar/channels/10_p4322_crystal_packing.cif`` (native-frame ASU + surrounding
  P 4_3 2 2 symmetry-mate protein shell forming the channel walls),
- ``results/molstar/channels/10_p4322_channel_clearance.ccp4`` (percolating clearance field in A),
- ``results/molstar/channels/10_p4322_solvent_channels.mvsx`` (one-click styled Mol* scene with
  nested outer water-accessible channel and inner ligand-diffusable soaking highway),
- ``results/molstar/channels/solvent_channels_summary.json`` (quantitative percolation profile).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.structure_analysis import load_reference_7h2o
from scienting.openbind1.structure_analysis.alignment import (
    find_protease_units,
    select_best_altloc_heavy_atoms,
)
from scienting.openbind1.structure_analysis.molstar_mvs import load_molstar_style
from scienting.openbind1.structure_analysis.molstar_solvents import build_channels_mvsx
from scienting.openbind1.structure_analysis.solvent_channels import (
    DEFAULT_CONNECTIVITY,
    DEFAULT_GRID_SPACING_A,
    compute_channel_percolation_profile,
    compute_periodic_clearance_grid,
    pocket_voxel_from_position,
)
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    CATALYTIC_TRIAD_RESIDUES,
    S1_POCKET_RESIDUES,
    StructureAnalysisError,
)
from scienting.openbind1.triage import EXCLUDE_SOLVENTS_IONS

SYMMATE_CONTACT_CUTOFF_A: float = 14.0
CHANNEL_MAP_PADDING_A: float = 16.0
# Physical spherical pocket-cavity query radius around bound-ligand / S1-triad anchor (3.5 A =
# 7 voxels at 0.5 A spacing), replacing +/-1 voxel truncation without leaving the orthosteric cleft.
DEFAULT_POCKET_SEARCH_RADIUS_A: float = 3.5


def _extract_asu_chains(
    st: gemmi.Structure,
    ref_7h2o_pdb: Path,
) -> tuple[gemmi.Chain, gemmi.Chain, gemmi.Chain | None, NDArray[np.float64], str]:
    """Extract native-frame canonical ASU chains (A=NS2B, B=NS3, C=bound S1 ligand)."""
    ref = load_reference_7h2o(ref_7h2o_pdb)
    units = find_protease_units(st, ref)
    if not units:
        msg = f"No ZIKV protease unit found in {st.name!r}"
        raise StructureAnalysisError(msg)
    unit = units[0]

    ch_a = gemmi.Chain("A")
    ch_b = gemmi.Chain("B")
    pocket_pts: list[list[float]] = []

    for cid, offset, umap, dst in (
        ("A", CANONICAL_NS2B_RANGE[0], unit["m_a"], ch_a),
        ("B", CANONICAL_NS3_RANGE[0], unit["m_b"], ch_b),
    ):
        for idx, res in sorted(umap.items()):
            can_num = idx + offset
            rcopy = res.clone()
            rcopy.seqid = gemmi.SeqId(can_num, " ")
            dst.add_residue(rcopy)
            if (cid, can_num) in CATALYTIC_TRIAD_RESIDUES or (cid, can_num) in S1_POCKET_RESIDUES:
                ca = res.find_atom("CA", "*")
                if ca is not None:
                    pocket_pts.append([ca.pos.x, ca.pos.y, ca.pos.z])

    if not pocket_pts:
        msg = f"Could not locate canonical pocket anchor atoms in {st.name!r}"
        raise StructureAnalysisError(msg)
    pocket_ref = np.mean(np.array(pocket_pts, dtype=np.float64), axis=0)

    best_lig: gemmi.Residue | None = None
    best_dist = float("inf")
    best_centroid = pocket_ref
    for ch in st[0]:
        for res in ch:
            rname = res.name.upper()
            if (
                gemmi.find_tabulated_residue(rname).is_amino_acid()
                or rname in EXCLUDE_SOLVENTS_IONS
            ):
                continue
            amap = select_best_altloc_heavy_atoms(res)
            if len(amap) < 6:
                continue
            pts = np.array([v[0] for v in amap.values()], dtype=np.float64)
            centroid = np.mean(pts, axis=0)
            dist = float(np.linalg.norm(centroid - pocket_ref))
            if dist < best_dist and dist <= 12.0:
                best_dist = dist
                best_lig = res
                best_centroid = centroid

    ch_c: gemmi.Chain | None = None
    anchor_source = "canonical_s1_triad_ca_centroid"
    if best_lig is not None:
        ch_c = gemmi.Chain("C")
        lcopy = best_lig.clone()
        lcopy.seqid = gemmi.SeqId(1, " ")
        ch_c.add_residue(lcopy)
        anchor_source = f"bound_orthosteric_ligand:{best_lig.name}"

    return ch_a, ch_b, ch_c, best_centroid, anchor_source


def _build_crystal_packing_cif(
    *,
    st: gemmi.Structure,
    ch_a: gemmi.Chain,
    ch_b: gemmi.Chain,
    ch_c: gemmi.Chain | None,
    out_cif: Path,
    contact_cutoff_a: float = SYMMATE_CONTACT_CUTOFF_A,
) -> tuple[list[str], gemmi.FractionalBox]:
    """Write native-frame ASU + surrounding P 4_3 2 2 symmetry-mate protein shell to mmCIF."""
    sg = st.find_spacegroup()
    if sg is None:
        msg = f"Cannot resolve spacegroup {st.spacegroup_hm!r} for {st.name!r}"
        raise StructureAnalysisError(msg)

    asu_coords = np.array(
        [
            [a.pos.x, a.pos.y, a.pos.z]
            for ch in (ch_a, ch_b)
            for res in ch
            for a in res
            if a.element.name != "H"
        ],
        dtype=np.float64,
    )
    asu_frac = np.array(
        [[f.x, f.y, f.z] for f in (st.cell.fractionalize(gemmi.Position(*p)) for p in asu_coords)],
        dtype=np.float64,
    )
    asu_centroid = np.mean(asu_coords, axis=0)
    orth_mat = np.array(st.cell.orth.mat.tolist(), dtype=np.float64)

    out_st = gemmi.Structure()
    out_st.name = f"{st.name}_p4322_packing"
    out_st.cell = st.cell
    out_st.spacegroup_hm = st.spacegroup_hm
    model = gemmi.Model(1)
    model.add_chain(ch_a.clone())
    model.add_chain(ch_b.clone())
    if ch_c is not None:
        model.add_chain(ch_c.clone())

    sym_chain_ids: list[str] = []
    mate_idx = 0
    for op in sg.operations():
        seitz = np.array(op.float_seitz(), dtype=np.float64)
        rot = seitz[:3, :3]
        trans = seitz[:3, 3]
        base_frac = asu_frac @ rot.T + trans[None, :]
        is_id = op.triplet() == "x,y,z"

        for ti in (-1, 0, 1):
            for tj in (-1, 0, 1):
                for tk in (-1, 0, 1):
                    if is_id and ti == 0 and tj == 0 and tk == 0:
                        continue
                    shift = np.array([ti, tj, tk], dtype=np.float64)
                    mate_cart = (base_frac + shift[None, :]) @ orth_mat.T
                    if float(np.linalg.norm(np.mean(mate_cart, axis=0) - asu_centroid)) > 65.0:
                        continue
                    sub_d2 = np.sum(
                        (mate_cart[::2, None, :] - asu_coords[None, ::2, :]) ** 2, axis=2
                    )
                    if float(np.sqrt(np.min(sub_d2))) > contact_cutoff_a + 2.0:
                        continue
                    exact_d2 = np.sum((mate_cart[:, None, :] - asu_coords[None, :, :]) ** 2, axis=2)
                    if float(np.sqrt(np.min(exact_d2))) > contact_cutoff_a:
                        continue

                    mate_idx += 1
                    for suffix, src_ch in (("A", ch_a), ("B", ch_b)):
                        cid = f"M{mate_idx:02d}{suffix}"
                        mch = gemmi.Chain(cid)
                        for res in src_ch:
                            rc = res.clone()
                            for atom in rc:
                                f = st.cell.fractionalize(atom.pos)
                                tf = op.apply_to_xyz([f.x, f.y, f.z])
                                atom.pos = st.cell.orthogonalize(
                                    gemmi.Fractional(tf[0] + ti, tf[1] + tj, tf[2] + tk)
                                )
                            mch.add_residue(rc)
                        model.add_chain(mch)
                        sym_chain_ids.append(cid)

    out_st.add_model(model)
    out_st.setup_entities()
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_st.make_mmcif_document().write_file(str(out_cif))

    # Fractional bounding box covering ASU + channel padding around the lattice walls.
    mins = np.min(asu_coords, axis=0) - CHANNEL_MAP_PADDING_A
    maxs = np.max(asu_coords, axis=0) + CHANNEL_MAP_PADDING_A
    fbox = gemmi.FractionalBox()
    for x in (float(mins[0]), float(maxs[0])):
        for y in (float(mins[1]), float(maxs[1])):
            for z in (float(mins[2]), float(maxs[2])):
                fbox.extend(st.cell.fractionalize(gemmi.Position(x, y, z)))
    return sym_chain_ids, fbox


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb-id", type=str, default="7H2O")
    parser.add_argument(
        "--raw-files-dir", type=Path, default=Path("data/raw/openbind1_inputs/files")
    )
    parser.add_argument(
        "--ref-7h2o-pdb", type=Path, default=Path("data/holo_library/receptors_154/7H2O.pdb")
    )
    parser.add_argument("--style-yaml", type=Path, default=Path("config/molstar_style.yaml"))
    parser.add_argument("--grid-spacing-a", type=float, default=DEFAULT_GRID_SPACING_A)
    parser.add_argument("--connectivity", type=int, choices=(6, 26), default=DEFAULT_CONNECTIVITY)
    parser.add_argument(
        "--pocket-search-radius-a", type=float, default=DEFAULT_POCKET_SEARCH_RADIUS_A
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/molstar/channels"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pid = args.pdb_id.upper()
    cif_gz = args.raw_files_dir / f"pdb_0000{pid.lower()}.cif.gz"
    if not cif_gz.is_file():
        msg = f"Raw crystallographic mmCIF not found for {pid}: {cif_gz}"
        raise StructureAnalysisError(msg)

    style = load_molstar_style(args.style_yaml)
    st = gemmi.read_structure(str(cif_gz))
    st.setup_entities()

    ch_a, ch_b, ch_c, pocket_pos, anchor_source = _extract_asu_chains(st, args.ref_7h2o_pdb)
    clearance_grid = compute_periodic_clearance_grid(st, grid_spacing_a=args.grid_spacing_a)
    clearance_arr = np.array(clearance_grid, copy=False)
    pocket_voxel = pocket_voxel_from_position(st.cell, clearance_arr.shape, pocket_pos)
    search_radius_voxels = max(1, round(args.pocket_search_radius_a / args.grid_spacing_a))
    percolation_summary, water_perc_mask = compute_channel_percolation_profile(
        clearance_arr,
        pocket_voxel=pocket_voxel,
        connectivity=args.connectivity,
        search_radius_voxels=search_radius_voxels,
        spherical_search=True,
    )

    # Mask out isolated trapped internal voids so only crystal-spanning channels appear in Mol*.
    perc_grid = gemmi.FloatGrid()
    perc_grid.spacegroup = clearance_grid.spacegroup
    perc_grid.unit_cell = clearance_grid.unit_cell
    perc_grid.set_size(*clearance_arr.shape)
    perc_arr = np.array(perc_grid, copy=False)
    perc_arr[:] = np.where(water_perc_mask, clearance_arr, np.float32(0.0))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cif_path = args.out_dir / "10_p4322_crystal_packing.cif"
    ccp4_path = args.out_dir / "10_p4322_channel_clearance.ccp4"
    mvsx_path = args.out_dir / "10_p4322_solvent_channels.mvsx"

    sym_chain_ids, fbox = _build_crystal_packing_cif(
        st=st, ch_a=ch_a, ch_b=ch_b, ch_c=ch_c, out_cif=cif_path
    )

    ccp4 = gemmi.Ccp4Map()
    ccp4.grid = perc_grid
    ccp4.update_ccp4_header()
    ccp4.set_extent(fbox)
    ccp4.write_ccp4_map(str(ccp4_path))

    build_channels_mvsx(
        pdb_id=pid,
        cif_path=cif_path,
        ccp4_path=ccp4_path,
        has_ligand=ch_c is not None,
        sym_chain_ids=sym_chain_ids,
        summary=percolation_summary,
        style=style,
        out_mvsx=mvsx_path,
    )

    summary_payload: dict[str, Any] = {
        "pdb_id": pid,
        "spacegroup": st.spacegroup_hm,
        "unit_cell_a_b_c_angstrom": [round(st.cell.a, 3), round(st.cell.b, 3), round(st.cell.c, 3)],
        "unit_cell_angles_deg": [
            round(st.cell.alpha, 2),
            round(st.cell.beta, 2),
            round(st.cell.gamma, 2),
        ],
        "grid_shape": list(clearance_arr.shape),
        "grid_spacing_a": args.grid_spacing_a,
        "connectivity": args.connectivity,
        "pocket_search_radius_a": args.pocket_search_radius_a,
        "pocket_search_radius_voxels": search_radius_voxels,
        "pocket_anchor_source": anchor_source,
        "pocket_voxel": list(pocket_voxel),
        "n_symmetry_mate_copies": len(sym_chain_ids) // 2,
        "isosurface_contours_a": {
            "water_channel": style.channel_water_isovalue_a,
            "ligand_highway": style.channel_ligand_isovalue_a,
        },
        "mvsx_file": mvsx_path.name,
        "mvsx_bytes": mvsx_path.stat().st_size,
        **percolation_summary,
    }
    (args.out_dir / "solvent_channels_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
