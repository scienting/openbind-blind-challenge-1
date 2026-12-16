#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Export curated Mol* subpocket, chemotype, water/DMSO cluster, and symmetry-wall .mvsx scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gemmi
import polars as pl

from scienting.openbind1.structure_analysis import load_reference_7h2o
from scienting.openbind1.structure_analysis.molstar_helpers import (
    find_aligned_ligand,
    load_transform_lookup,
    write_multimodel_cif,
)
from scienting.openbind1.structure_analysis.molstar_mvs import (
    MolstarStyle,
    build_structure_download_node,
    load_molstar_style,
    make_component,
    write_mvsx_archive,
)
from scienting.openbind1.structure_analysis.molstar_solvents import (
    export_symmetry_wall_scene,
    export_waters_and_dmso_scene,
)
from scienting.openbind1.structure_analysis.types import (
    CATALYTIC_TRIAD_RESIDUES,
    NS2B_COFACTOR_POCKET_RESIDUES,
    OXYANION_HOLE_RESIDUES,
    S1_POCKET_RESIDUES,
    S2_POCKET_RESIDUES,
)


def _subpocket_chain(ch: str, rn: int) -> str:
    rk = (ch, rn)
    if rk in CATALYTIC_TRIAD_RESIDUES:
        return "T"
    if rk in OXYANION_HOLE_RESIDUES:
        return "O"
    if rk in S1_POCKET_RESIDUES:
        return "1"
    if rk in S2_POCKET_RESIDUES:
        return "2"
    if rk in NS2B_COFACTOR_POCKET_RESIDUES:
        return "N"
    return ch


def _export_subpockets(ref_pdb: Path, style: MolstarStyle, out_dir: Path) -> None:
    st_ref = gemmi.read_structure(str(ref_pdb))
    m_out = gemmi.Model("1")
    chains = {cid: gemmi.Chain(cid) for cid in ("A", "B", "T", "O", "1", "2", "N")}
    for ch in st_ref[0]:
        for res in ch:
            if res.seqid.num is not None:
                chains[_subpocket_chain(ch.name, int(res.seqid.num))].add_residue(res.clone())
    for cid in ("A", "B", "T", "O", "1", "2", "N"):
        if len(chains[cid]) > 0:
            m_out.add_chain(chains[cid])
    cif_path = out_dir / "06_pocket_subpockets.cif"
    write_multimodel_cif([m_out], "pocket_subpockets", cif_path)

    pal = style.palette
    node = build_structure_download_node(
        filename=cif_path.name,
        fmt="mmcif",
        structure_children=[
            make_component({"auth_asym_id": "A"}, rep_type="cartoon", color=pal["ns2b_scaffold"]),
            make_component({"auth_asym_id": "B"}, rep_type="cartoon", color=pal["ns3_scaffold"]),
            make_component(
                {"auth_asym_id": "T"}, rep_type="ball_and_stick", color=pal["catalytic_triad"]
            ),
            make_component(
                {"auth_asym_id": "O"}, rep_type="ball_and_stick", color=pal["oxyanion_hole"]
            ),
            make_component(
                {"auth_asym_id": "1"}, rep_type="ball_and_stick", color=pal["s1_pocket"]
            ),
            make_component(
                {"auth_asym_id": "2"}, rep_type="ball_and_stick", color=pal["s2_pocket"]
            ),
            make_component(
                {"auth_asym_id": "N"}, rep_type="ball_and_stick", color=pal["ns2b_cofactor"]
            ),
        ],
    )
    write_mvsx_archive(
        out_mvsx=cif_path.with_suffix(".mvsx"),
        title="ZIKV cZiPro Functional Subpocket Anatomy",
        description="Triad (T), Oxyanion (O), S1 (1), S2 (2), and NS2B cofactor (N).",
        style=style,
        root_children=[node],
        bundled_files={cif_path.name: cif_path},
    )


def _export_representative_chemotypes(
    *,
    ref_pdb: Path,
    raw_dir: Path,
    ldq_df: pl.DataFrame,
    plasticity_df: pl.DataFrame,
    transforms: dict[str, gemmi.Transform],
    style: MolstarStyle,
    out_dir: Path,
) -> list[dict[str, Any]]:
    qmap = {
        str(r["pdb_id"]).upper(): str(r["quadrant"])
        for r in plasticity_df.filter(
            (pl.col("source_dataset") == "openbind1_inputs") & (pl.col("unit_index") == 0)
        ).iter_rows(named=True)
    }
    p4 = ldq_df.filter(pl.col("is_p4322") & pl.col("rscc").is_not_null()).with_columns(
        pl.col("pdb_id").replace_strict(qmap, default="unknown").alias("quadrant")
    )
    b1 = pl.col("site").str.starts_with("Box 1")
    nc = ~pl.col("is_covalent")
    specs: list[tuple[str, pl.DataFrame]] = [
        (
            "top_s1_fragment",
            p4.filter(b1 & (pl.col("heavy_atoms") <= 16) & nc).sort("rscc", descending=True),
        ),
        (
            "top_compact_t_lead",
            p4.filter(
                b1 & (pl.col("heavy_atoms") > 16) & (pl.col("quadrant") == "compact_t") & nc
            ).sort("rscc", descending=True),
        ),
        (
            "top_expanded_t_lead",
            p4.filter(b1 & (pl.col("quadrant") == "expanded_t") & nc).sort("rscc", descending=True),
        ),
        (
            "top_compact_gminus",
            p4.filter(b1 & (pl.col("quadrant") == "compact_g-") & nc).sort("rscc", descending=True),
        ),
        (
            "top_covalent_warhead",
            p4.filter(b1 & pl.col("is_covalent")).sort("rscc", descending=True),
        ),
        (
            "top_box2_allosteric",
            p4.filter(pl.col("site").str.starts_with("Box 2")).sort("rscc", descending=True),
        ),
    ]

    st_ref = gemmi.read_structure(str(ref_pdb))
    models: list[gemmi.Model] = []
    nodes: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    seen: set[str] = set()
    cif_path = out_dir / "07_representative_chemotypes.cif"

    for role, cdf in specs:
        picked: tuple[dict[str, Any], gemmi.Residue] | None = None
        for row in cdf.iter_rows(named=True):
            pid = str(row["pdb_id"]).upper()
            if pid in seen or pid not in transforms:
                continue
            res = find_aligned_ligand(
                raw_dir,
                pid,
                str(row["comp_id"]),
                str(row["auth_asym_id"]),
                str(row["auth_seq_id"]),
                transforms[pid],
            )
            if res is not None:
                picked = (row, res)
                seen.add(pid)
                break
        if picked is None:
            continue

        row_d, res_obj = picked
        idx = len(meta)
        m_out = gemmi.Model(str(idx + 1))
        for ch in st_ref[0]:
            m_out.add_chain(ch.clone())
        cid = "D" if role == "top_box2_allosteric" else "C"
        ch_lig = gemmi.Chain(cid)
        rl = res_obj.clone()
        rl.seqid = gemmi.SeqId("1")
        ch_lig.add_residue(rl)
        m_out.add_chain(ch_lig)
        models.append(m_out)

        color = (
            style.palette["ligand_allosteric"]
            if cid == "D"
            else style.model_colors[idx % len(style.model_colors)]
        )
        children = [make_component({"auth_asym_id": cid}, rep_type="ball_and_stick", color=color)]
        if idx == 0:
            children = [
                make_component(
                    {"auth_asym_id": "A"}, rep_type="cartoon", color=style.palette["ns2b_scaffold"]
                ),
                make_component(
                    {"auth_asym_id": "B"}, rep_type="cartoon", color=style.palette["ns3_scaffold"]
                ),
                *children,
            ]
        nodes.append(
            build_structure_download_node(
                filename=cif_path.name, fmt="mmcif", model_index=idx, structure_children=children
            )
        )
        meta.append(
            {
                "model": idx + 1,
                "role": role,
                "pdb_id": str(row_d["pdb_id"]),
                "comp_id": str(row_d["comp_id"]),
                "rscc": float(row_d["rscc"]),
            }
        )

    write_multimodel_cif(models, "representative_chemotypes", cif_path)
    write_mvsx_archive(
        out_mvsx=cif_path.with_suffix(".mvsx"),
        title="Representative ZIKV Chemotypes (6 Clean Non-Overlapping Models)",
        description="Curated fragment, compact/expanded/g- leads, covalent, and Box-2 binder.",
        style=style,
        root_children=nodes,
        bundled_files={cif_path.name: cif_path},
    )
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-files-dir", type=Path, default=Path("data/raw/openbind1_inputs/files")
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--ref-7h2o-pdb", type=Path, default=Path("data/holo_library/receptors_154/7H2O.pdb")
    )
    parser.add_argument(
        "--symwall-pdb", type=Path, default=Path("data/holo_library/p4322_symwall_6span_capped.pdb")
    )
    parser.add_argument("--style-yaml", type=Path, default=Path("config/molstar_style.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/molstar"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    style = load_molstar_style(args.style_yaml)
    _ = load_reference_7h2o(args.ref_7h2o_pdb)
    transforms = load_transform_lookup(args.processed_dir)
    ldq_df = pl.read_parquet(args.processed_dir / "ligand_density_quality.parquet")
    plasticity_df = pl.read_parquet(args.processed_dir / "pocket_plasticity.parquet")
    waters_df = pl.read_parquet(args.processed_dir / "conserved_water_network.parquet")
    cosolvents_df = pl.read_parquet(args.processed_dir / "solvent_cosolvent_inventory.parquet")

    _export_subpockets(args.ref_7h2o_pdb, style, args.out_dir)
    chemotypes = _export_representative_chemotypes(
        ref_pdb=args.ref_7h2o_pdb,
        raw_dir=args.raw_files_dir,
        ldq_df=ldq_df,
        plasticity_df=plasticity_df,
        transforms=transforms,
        style=style,
        out_dir=args.out_dir,
    )
    solv = export_waters_and_dmso_scene(
        ref_pdb=args.ref_7h2o_pdb,
        raw_dir=args.raw_files_dir,
        waters_df=waters_df,
        cosolvents_df=cosolvents_df,
        transforms=transforms,
        style=style,
        out_dir=args.out_dir,
    )
    sym_picks = export_symmetry_wall_scene(
        ref_pdb=args.ref_7h2o_pdb,
        symwall_pdb=args.symwall_pdb,
        raw_dir=args.raw_files_dir,
        ldq_df=ldq_df,
        transforms=transforms,
        style=style,
        out_dir=args.out_dir,
    )
    summary: dict[str, Any] = {
        "representative_chemotypes": chemotypes,
        **solv,
        "symmetry_wall_examples": sym_picks,
    }
    (args.out_dir / "pocket_features_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
