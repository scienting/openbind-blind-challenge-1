#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Export curated Mol* ensembles and flexibility scenes styled via config/molstar_style.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gemmi
import polars as pl

from scienting.openbind1.structure_analysis import load_reference_7h2o
from scienting.openbind1.structure_analysis.alignment import (
    ReferenceFrame7H2O,
    align_unit_to_7h2o,
    find_protease_units,
)
from scienting.openbind1.structure_analysis.molstar_helpers import (
    build_aligned_model,
    export_bfactor_pdb_and_mvsx,
    raw_cif_path,
    rot_trans_to_gemmi,
    select_plasticity_medoids,
    write_multimodel_cif,
)
from scienting.openbind1.structure_analysis.molstar_mvs import (
    MolstarStyle,
    build_structure_download_node,
    load_molstar_style,
    make_component,
    write_mvsx_archive,
)

QUADRANT_REPRESENTATIVES: tuple[tuple[str, str], ...] = (
    ("29HN", "apo_compact_t"),
    ("7H2O", "holo_compact_t_loo1"),
    ("7H1T", "holo_compact_t_track1"),
    ("7I9N", "holo_expanded_t_track1"),
    ("7H26", "holo_compact_gminus"),
    ("7I9O", "holo_expanded_gminus"),
)

OPEN_VS_CLOSED_PDBS: tuple[str, ...] = ("7H2O", "29HN", "5T1V", "9TPG")


def _export_all_ensembles(
    raw_files_dir: Path,
    plasticity_df: pl.DataFrame,
    ref: ReferenceFrame7H2O,
    style: MolstarStyle,
    out_dir: Path,
) -> dict[str, Any]:
    quad_models: list[gemmi.Model] = []
    quad_meta: list[dict[str, Any]] = []
    quad_nodes: list[dict[str, Any]] = []
    quad_cif = out_dir / "01_apo_vs_holo_4quadrants.cif"
    for idx, (pid, label) in enumerate(QUADRANT_REPRESENTATIVES):
        st = gemmi.read_structure(str(raw_cif_path(raw_files_dir, pid)))
        st.setup_entities()
        st.remove_alternative_conformations()
        unit = find_protease_units(st, ref)[0]
        xform, rot, trans = align_unit_to_7h2o(
            pdb_id=pid, source_dataset="openbind1_inputs", unit_index=0, unit=unit, ref=ref
        )
        quad_models.append(
            build_aligned_model(
                model_name=str(idx + 1),
                st=st,
                unit=unit,
                tr=rot_trans_to_gemmi(rot, trans),
                ref=ref,
                pocket_only=False,
                include_ligand=True,
            )
        )
        color = style.model_colors[idx % len(style.model_colors)]
        quad_nodes.append(
            build_structure_download_node(
                filename=quad_cif.name,
                fmt="mmcif",
                model_index=idx,
                structure_children=[
                    make_component(
                        "polymer", rep_type="cartoon", color=color, opacity=0.35 if idx > 0 else 0.9
                    ),
                    make_component(
                        [
                            {"auth_asym_id": "B", "auth_seq_id": 161},
                            {"auth_asym_id": "B", "auth_seq_id": 129},
                        ],
                        rep_type="ball_and_stick",
                        color=color,
                    ),
                    make_component({"auth_asym_id": "C"}, rep_type="ball_and_stick", color=color),
                ],
            )
        )
        quad_meta.append(
            {"model": idx + 1, "pdb_id": pid, "label": label, "rmsd_a": xform.ca_rmsd_a}
        )
    write_multimodel_cif(quad_models, "apo_vs_holo_4quadrants", quad_cif)
    write_mvsx_archive(
        out_mvsx=quad_cif.with_suffix(".mvsx"),
        title="ZIKV cZiPro Apo vs. Holo 4-Quadrant States",
        description="6-model overlay in 7H2O frame highlighting Tyr161/Asp129 switch.",
        style=style,
        root_children=quad_nodes,
        bundled_files={quad_cif.name: quad_cif},
    )

    open_models: list[gemmi.Model] = []
    open_meta: list[dict[str, Any]] = []
    open_nodes: list[dict[str, Any]] = []
    open_cif = out_dir / "02_closed_vs_open_ns2b.cif"
    for idx, pid in enumerate(OPEN_VS_CLOSED_PDBS):
        st = gemmi.read_structure(str(raw_cif_path(raw_files_dir, pid)))
        st.setup_entities()
        st.remove_alternative_conformations()
        unit = find_protease_units(st, ref)[0]
        xform, rot, trans = align_unit_to_7h2o(
            pdb_id=pid,
            source_dataset="openbind1_inputs",
            unit_index=0,
            unit={**unit, "m_a": {}},
            ref=ref,
        )
        open_models.append(
            build_aligned_model(
                model_name=str(idx + 1),
                st=st,
                unit=unit,
                tr=rot_trans_to_gemmi(rot, trans),
                ref=ref,
                pocket_only=False,
                include_ligand=False,
            )
        )
        open_nodes.append(
            build_structure_download_node(
                filename=open_cif.name,
                fmt="mmcif",
                model_index=idx,
                structure_children=[
                    make_component(
                        {"auth_asym_id": "B"},
                        rep_type="cartoon",
                        color=style.palette["ns3_scaffold"],
                        opacity=0.85 if idx == 0 else 0.25,
                    ),
                    make_component(
                        {"auth_asym_id": "A"},
                        rep_type="cartoon",
                        color=style.model_colors[idx % len(style.model_colors)],
                    ),
                ],
            )
        )
        open_meta.append({"model": idx + 1, "pdb_id": pid, "ns3_ca_rmsd_a": xform.ca_rmsd_a})
    write_multimodel_cif(open_models, "closed_vs_open_ns2b", open_cif)
    write_mvsx_archive(
        out_mvsx=open_cif.with_suffix(".mvsx"),
        title="ZIKV NS2B Closed vs. Open Conformational Switch",
        description="4-model NS3-aligned overlay contrasting closed vs. open NS2B.",
        style=style,
        root_children=open_nodes,
        bundled_files={open_cif.name: open_cif},
    )

    medoid_picks = select_plasticity_medoids(plasticity_df)
    med_models: list[gemmi.Model] = []
    med_nodes: list[dict[str, Any]] = []
    med_cif = out_dir / "03_pocket_plasticity_medoids.cif"
    for idx, (pid, _role) in enumerate(medoid_picks):
        st = gemmi.read_structure(str(raw_cif_path(raw_files_dir, pid)))
        st.setup_entities()
        st.remove_alternative_conformations()
        unit = find_protease_units(st, ref)[0]
        _, rot, trans = align_unit_to_7h2o(
            pdb_id=pid, source_dataset="openbind1_inputs", unit_index=0, unit=unit, ref=ref
        )
        med_models.append(
            build_aligned_model(
                model_name=str(idx + 1),
                st=st,
                unit=unit,
                tr=rot_trans_to_gemmi(rot, trans),
                ref=ref,
                pocket_only=True,
                include_ligand=False,
            )
        )
        color = style.model_colors[idx % len(style.model_colors)]
        med_nodes.append(
            build_structure_download_node(
                filename=med_cif.name,
                fmt="mmcif",
                model_index=idx,
                structure_children=[
                    make_component("polymer", rep_type="ball_and_stick", color=color)
                ],
            )
        )
    write_multimodel_cif(med_models, "pocket_plasticity_medoids", med_cif)
    write_mvsx_archive(
        out_mvsx=med_cif.with_suffix(".mvsx"),
        title="P4_3 2 2 Orthosteric Pocket Plasticity Envelope (7 Medoids/Extrema)",
        description="Curated 7-crystal pocket ensemble spanning Tyr161/Asp129 extrema.",
        style=style,
        root_children=med_nodes,
        bundled_files={med_cif.name: med_cif},
    )

    return {
        "quadrant_models": quad_meta,
        "open_vs_closed_models": open_meta,
        "plasticity_medoids": [
            {"model": i + 1, "pdb_id": p, "role": r} for i, (p, r) in enumerate(medoid_picks)
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-files-dir", type=Path, default=Path("data/raw/openbind1_inputs/files")
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--ref-7h2o-pdb", type=Path, default=Path("data/holo_library/receptors_154/7H2O.pdb")
    )
    parser.add_argument("--style-yaml", type=Path, default=Path("config/molstar_style.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/molstar"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    style = load_molstar_style(args.style_yaml)
    ref = load_reference_7h2o(args.ref_7h2o_pdb)
    rmsf_df = pl.read_parquet(args.processed_dir / "residue_rmsf.parquet")
    plasticity_df = pl.read_parquet(args.processed_dir / "pocket_plasticity.parquet")

    summary = _export_all_ensembles(args.raw_files_dir, plasticity_df, ref, style, args.out_dir)
    export_bfactor_pdb_and_mvsx(
        ref_7h2o_pdb=args.ref_7h2o_pdb,
        rmsf_df=rmsf_df,
        column="heavy_rmsf_a",
        out_stem=args.out_dir / "04_rmsf_heavy_bfactor",
        title="cZiPro Heavy-Atom RMSF (167 Closed P4_3 2 2 Crystals)",
        style=style,
    )
    export_bfactor_pdb_and_mvsx(
        ref_7h2o_pdb=args.ref_7h2o_pdb,
        rmsf_df=rmsf_df,
        column="mean_z_b_iso",
        out_stem=args.out_dir / "05_zb_factor_bfactor",
        title="cZiPro Mean Z-Scored Crystallographic B-Factor",
        style=style,
    )
    (args.out_dir / "ensembles_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
