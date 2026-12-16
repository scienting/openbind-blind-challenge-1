# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Curated Mol* water/DMSO cluster and P4_3 2 2 symmetry-wall scene builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl

from scienting.openbind1.structure_analysis.molstar_helpers import find_aligned_ligand
from scienting.openbind1.structure_analysis.molstar_mvs import (
    MolstarStyle,
    build_absolute_volume_node,
    build_structure_download_node,
    make_component,
    write_mvsx_archive,
)
from scienting.openbind1.structure_analysis.types import StructureAnalysisError

DMSO_CLUSTER_RADIUS_A: float = 2.0
MAX_DMSO_CLUSTERS: int = 8
MAX_STRUCTURAL_WATERS: int = 7
MAX_WATER_ORTHO_DIST_A: float = 10.5
SYMMATE_SHOWCASE_MAX_A: float = 3.5


def export_waters_and_dmso_scene(
    *,
    ref_pdb: Path,
    raw_dir: Path,
    waters_df: pl.DataFrame,
    cosolvents_df: pl.DataFrame,
    transforms: dict[str, gemmi.Transform],
    style: MolstarStyle,
    out_dir: Path,
) -> dict[str, int]:
    """Export top Structural/Bridging/Displaceable waters and clustered cleft DMSO medoids."""
    st = gemmi.read_structure(str(ref_pdb))
    tr_29hn = transforms.get("29HN")
    if tr_29hn is None:
        msg = "Missing 29HN alignment transform in alignment_transforms.parquet"
        raise StructureAnalysisError(msg)

    ch_w, ch_x, ch_y = gemmi.Chain("W"), gemmi.Chain("X"), gemmi.Chain("Y")
    near_w = waters_df.filter(pl.col("dist_orthosteric_angstrom") <= MAX_WATER_ORTHO_DIST_A).sort(
        "conservation_pct", descending=True
    )
    n_struct = 0
    for row in near_w.iter_rows(named=True):
        role = str(row["functional_role"])
        if "Bridging" in role:
            tch = ch_x
        elif "Displaceable" in role:
            tch = ch_y
        else:
            if n_struct >= MAX_STRUCTURAL_WATERS:
                continue
            tch = ch_w
            n_struct += 1
        pos = tr_29hn.apply(gemmi.Position(float(row["x"]), float(row["y"]), float(row["z"])))
        res = gemmi.Residue()
        res.name = "HOH"
        res.seqid = gemmi.SeqId(str(len(tch) + 1))
        atom = gemmi.Atom()
        atom.name = "O"
        atom.element = gemmi.Element("O")
        atom.pos = gemmi.Position(pos)
        atom.occ = 1.0
        atom.b_iso = round(float(row["conservation_pct"]), 2)
        res.add_atom(atom)
        tch.add_residue(res)

    dms_df = cosolvents_df.filter(
        pl.col("in_orthosteric_cleft") & (pl.col("comp_id") == "DMS")
    ).sort("mean_b_factor")
    clusters: list[tuple[np.ndarray, gemmi.Residue]] = []
    for row in dms_df.iter_rows(named=True):
        if len(clusters) >= MAX_DMSO_CLUSTERS:
            break
        pid = str(row["pdb_id"]).upper()
        tr = transforms.get(pid)
        if tr is None:
            continue
        dms_res = find_aligned_ligand(
            raw_dir, pid, "DMS", str(row["auth_asym_id"]), str(row["auth_seq_id"]), tr
        )
        if dms_res is None:
            continue
        c_xyz = np.mean(
            [[a.pos.x, a.pos.y, a.pos.z] for a in dms_res if a.element.name != "H"], axis=0
        )
        if all(float(np.linalg.norm(c_xyz - pc)) >= DMSO_CLUSTER_RADIUS_A for pc, _ in clusters):
            clusters.append((c_xyz, dms_res))

    ch_d = gemmi.Chain("D")
    for idx, (_, res) in enumerate(clusters, 1):
        rc = res.clone()
        rc.seqid = gemmi.SeqId(str(idx))
        ch_d.add_residue(rc)
    for ch in (ch_w, ch_x, ch_y, ch_d):
        if len(ch) > 0:
            st[0].add_chain(ch)

    pdb_path = out_dir / "08_waters_and_dmso_clusters.pdb"
    st.write_pdb(str(pdb_path))
    pal = style.palette
    node = build_structure_download_node(
        filename=pdb_path.name,
        fmt="pdb",
        structure_children=[
            make_component({"auth_asym_id": "A"}, rep_type="cartoon", color=pal["ns2b_scaffold"]),
            make_component({"auth_asym_id": "B"}, rep_type="cartoon", color=pal["ns3_scaffold"]),
            make_component(
                {"auth_asym_id": "W"},
                rep_type="spacefill",
                color=pal["water_structural"],
                size_factor=0.6,
            ),
            make_component(
                {"auth_asym_id": "X"},
                rep_type="spacefill",
                color=pal["water_bridging"],
                size_factor=0.6,
            ),
            make_component(
                {"auth_asym_id": "Y"},
                rep_type="spacefill",
                color=pal["water_displaceable"],
                size_factor=0.6,
            ),
            make_component(
                {"auth_asym_id": "D"}, rep_type="ball_and_stick", color=pal["dmso_hotspot"]
            ),
        ],
    )
    write_mvsx_archive(
        out_mvsx=pdb_path.with_suffix(".mvsx"),
        title="Orthosteric Conserved Waters & Clustered DMSO Hotspots",
        description=(
            "Non-overlapping Structural (W), Bridging (X), Displaceable (Y) waters "
            "+ clustered DMSO medoids (D)."
        ),
        style=style,
        root_children=[node],
        bundled_files={pdb_path.name: pdb_path},
    )
    return {
        "n_structural_waters": len(ch_w),
        "n_bridging_waters": len(ch_x),
        "n_displaceable_waters": len(ch_y),
        "n_dmso_clusters": len(ch_d),
    }


def export_symmetry_wall_scene(
    *,
    ref_pdb: Path,
    symwall_pdb: Path,
    raw_dir: Path,
    ldq_df: pl.DataFrame,
    transforms: dict[str, gemmi.Transform],
    style: MolstarStyle,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Export 7H2O + 6-span capped P4_3 2 2 wall + 2 clearest crystal-contact ligands."""
    if not symwall_pdb.is_file():
        msg = f"Capped symmetry-wall PDB not found: {symwall_pdb}"
        raise StructureAnalysisError(msg)
    st = gemmi.read_structure(str(ref_pdb))
    st_wall = gemmi.read_structure(str(symwall_pdb))
    wall_chains = [ch.name for ch in st_wall[0]]
    for ch in st_wall[0]:
        st[0].add_chain(ch.clone())

    base = ldq_df.filter(
        pl.col("is_p4322")
        & pl.col("site").str.starts_with("Box 1")
        & pl.col("min_sym_contact_dist_angstrom").is_not_null()
        & (pl.col("min_sym_contact_dist_angstrom") < SYMMATE_SHOWCASE_MAX_A)
    ).sort("min_sym_contact_dist_angstrom")

    ch_l = gemmi.Chain("L")
    chosen: list[dict[str, Any]] = []
    for role, sub in (
        ("closest_fragment", base.filter(pl.col("heavy_atoms") <= 16)),
        ("closest_lead", base.filter(pl.col("heavy_atoms") > 16)),
    ):
        for row in sub.iter_rows(named=True):
            pid = str(row["pdb_id"]).upper()
            if pid not in transforms:
                continue
            res = find_aligned_ligand(
                raw_dir,
                pid,
                str(row["comp_id"]),
                str(row["auth_asym_id"]),
                str(row["auth_seq_id"]),
                transforms[pid],
            )
            if res is None:
                continue
            res.seqid = gemmi.SeqId(str(len(ch_l) + 1))
            ch_l.add_residue(res)
            chosen.append(
                {
                    "role": role,
                    "pdb_id": pid,
                    "comp_id": str(row["comp_id"]),
                    "min_sym_dist_a": float(row["min_sym_contact_dist_angstrom"]),
                }
            )
            break
    if len(ch_l) > 0:
        st[0].add_chain(ch_l)

    pdb_path = out_dir / "09_p4322_symmetry_wall_context.pdb"
    st.write_pdb(str(pdb_path))
    pal = style.palette
    node = build_structure_download_node(
        filename=pdb_path.name,
        fmt="pdb",
        structure_children=[
            make_component({"auth_asym_id": "A"}, rep_type="cartoon", color=pal["ns2b_scaffold"]),
            make_component({"auth_asym_id": "B"}, rep_type="cartoon", color=pal["ns3_scaffold"]),
            make_component(
                [{"auth_asym_id": cid} for cid in wall_chains],
                rep_type="surface",
                color=pal["symmetry_wall"],
                opacity=style.symmetry_wall_opacity,
            ),
            make_component(
                {"auth_asym_id": "L"}, rep_type="ball_and_stick", color=pal["ligand_symmate"]
            ),
        ],
    )
    write_mvsx_archive(
        out_mvsx=pdb_path.with_suffix(".mvsx"),
        title="P4_3 2 2 Crystallographic Symmetry-Mate Exclusion Wall",
        description="6-span capped symmetry wall with closest fragment & lead crystal contacts.",
        style=style,
        root_children=[node],
        bundled_files={pdb_path.name: pdb_path},
    )
    return chosen


def build_channels_mvsx(
    *,
    pdb_id: str,
    cif_path: Path,
    ccp4_path: Path,
    has_ligand: bool,
    sym_chain_ids: list[str],
    summary: dict[str, Any],
    style: MolstarStyle,
    out_mvsx: Path,
) -> None:
    """Package crystal packing mmCIF + percolating clearance CCP4 map into a styled .mvsx."""
    pal = style.palette
    struct_children: list[dict[str, Any]] = [
        make_component({"auth_asym_id": "A"}, rep_type="cartoon", color=pal["ns2b_scaffold"]),
        make_component({"auth_asym_id": "B"}, rep_type="cartoon", color=pal["ns3_scaffold"]),
        make_component(
            [{"auth_asym_id": "B", "auth_seq_id": rn} for rn in (51, 75, 135)],
            rep_type="ball_and_stick",
            color=pal["catalytic_triad"],
        ),
        make_component(
            {"auth_asym_id": "B", "auth_seq_id": 161},
            rep_type="ball_and_stick",
            color=pal["tyr161"],
        ),
        make_component(
            {"auth_asym_id": "B", "auth_seq_id": 129},
            rep_type="ball_and_stick",
            color=pal["asp129"],
        ),
    ]
    if has_ligand:
        struct_children.append(
            make_component(
                {"auth_asym_id": "C"},
                rep_type="ball_and_stick",
                color=pal["ligand_orthosteric"],
            )
        )
    if sym_chain_ids:
        struct_children.append(
            make_component(
                [{"auth_asym_id": cid} for cid in sym_chain_ids],
                rep_type="cartoon",
                color=pal["symmetry_wall"],
                opacity=style.symmetry_wall_opacity,
            )
        )

    struct_node = build_structure_download_node(
        filename=cif_path.name,
        fmt="mmcif",
        structure_children=struct_children,
    )
    iso_specs = [
        (style.channel_water_isovalue_a, pal["channel_water"], style.channel_water_opacity, False),
        (
            style.channel_ligand_isovalue_a,
            pal["channel_ligand"],
            style.channel_ligand_opacity,
            False,
        ),
    ]
    vol_node = build_absolute_volume_node(filename=ccp4_path.name, isosurfaces=iso_specs)
    desc = (
        f"Periodic P 4_3 2 2 solvent channels ({pdb_id}): "
        f"water >= {style.channel_water_isovalue_a:.1f} A, "
        f"ligand >= {style.channel_ligand_isovalue_a:.1f} A "
        f"(bulk R_crit={summary['critical_bulk_percolation_radius_a']:.1f} A, "
        f"pocket R_crit={summary['critical_pocket_access_radius_a']:.1f} A)."
    )
    write_mvsx_archive(
        out_mvsx=out_mvsx,
        title=f"ZIKV cZiPro P 4_3 2 2 Crystallographic Solvent Channels ({pdb_id})",
        description=desc,
        style=style,
        root_children=[struct_node, vol_node],
        bundled_files={cif_path.name: cif_path, ccp4_path.name: ccp4_path},
    )
