#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Export native-frame mmCIF + trimmed 2Fo-Fc CCP4 maps + one-click .mvsx scenes for Mol*.

Each ``.mvsx`` archive bundles the native-frame ``.cif`` and trimmed ``2Fo-Fc`` ``.ccp4``
map with unified Scienting styling from ``config/molstar_style.yaml`` so drag-and-dropping
a single ``.mvsx`` into Mol* immediately renders the colored receptor, ligand, and
contoured electron-density mesh.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import gemmi
import polars as pl

from scienting.openbind1.experimental_benchmark import _load_density_maps
from scienting.openbind1.structure_analysis import load_reference_7h2o
from scienting.openbind1.structure_analysis.alignment import find_protease_units
from scienting.openbind1.structure_analysis.molstar_mvs import (
    MolstarStyle,
    build_structure_download_node,
    build_volume_download_node,
    load_molstar_style,
    make_component,
    write_mvsx_archive,
)
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    ORTHOSTERIC_POCKET_RESIDUES,
    StructureAnalysisError,
)
from scienting.openbind1.triage import EXCLUDE_SOLVENTS_IONS

DENSITY_BOX_PADDING_A: float = 6.0

FOCUSED_DENSITY_MEDOIDS: tuple[tuple[str, str], ...] = (
    ("7H1T", "compact_t_track1"),
    ("7I9N", "expanded_t_track1"),
    ("7H26", "compact_gminus"),
)
EMPTY_S1_CANDIDATES: tuple[str, ...] = ("7H1K", "7H1P", "7H2B", "7H2E", "7H2I", "7H2M")


def _select_density_targets(
    methods_df: pl.DataFrame,
    ldq_df: pl.DataFrame,
) -> list[tuple[str, str]]:
    fwt_pids = set(
        methods_df.filter(pl.col("has_fwt_map_coeffs"))["pdb_id"].cast(pl.String).to_list()
    )
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()

    for pid, role in FOCUSED_DENSITY_MEDOIDS:
        if pid in fwt_pids and pid not in seen:
            selected.append((pid, role))
            seen.add(pid)

    empty_s1 = (
        methods_df.filter(
            pl.col("pdb_id").is_in(list(EMPTY_S1_CANDIDATES)) & pl.col("has_fwt_map_coeffs")
        )
        .sort("resolution_angstrom")
        .head(1)
    )
    if empty_s1.height > 0 and str(empty_s1["pdb_id"][0]) not in seen:
        pid = str(empty_s1["pdb_id"][0])
        selected.append((pid, "empty_s1_dmso"))
        seen.add(pid)

    gold = (
        ldq_df.filter(
            (pl.col("benchmark_tier") == "Gold_P4322_Benchmark")
            & pl.col("pdb_id").is_in(list(fwt_pids))
            & ~pl.col("pdb_id").is_in(list(seen))
            & pl.col("rscc").is_not_null()
        )
        .sort(["rscc", "ediam"], descending=[True, True])
        .head(1)
    )
    if gold.height > 0:
        pid = str(gold["pdb_id"][0])
        selected.append((pid, "gold_high_rscc"))
        seen.add(pid)

    silver = (
        ldq_df.filter(
            (pl.col("benchmark_tier") == "Silver_PanDDA_PartialOcc")
            & pl.col("site").str.starts_with("Box 1")
            & pl.col("pdb_id").is_in(list(fwt_pids))
            & ~pl.col("pdb_id").is_in(list(seen))
            & pl.col("mean_occupancy").is_not_null()
            & (pl.col("mean_occupancy") <= 0.65)
            & pl.col("map_2fofc_mean_sigma").is_not_null()
        )
        .sort("mean_occupancy")
        .head(1)
    )
    if silver.height > 0:
        selected.append((str(silver["pdb_id"][0]), "silver_pandda_partial_occ"))

    return selected


def _pocket_fractional_box(
    st: gemmi.Structure,
    ref_7h2o_pdb: Path,
    padding_a: float = DENSITY_BOX_PADDING_A,
) -> gemmi.FractionalBox:
    ref = load_reference_7h2o(ref_7h2o_pdb)
    units = find_protease_units(st, ref)
    if not units:
        msg = f"No protease unit found in {st.name} while computing density box"
        raise StructureAnalysisError(msg)
    unit = units[0]
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    for chain_id, offset, umap in (
        ("A", CANONICAL_NS2B_RANGE[0], unit["m_a"]),
        ("B", CANONICAL_NS3_RANGE[0], unit["m_b"]),
    ):
        for idx, res in umap.items():
            if (chain_id, idx + offset) in ORTHOSTERIC_POCKET_RESIDUES:
                for atom in res:
                    if atom.element.name != "H":
                        xs.append(atom.pos.x)
                        ys.append(atom.pos.y)
                        zs.append(atom.pos.z)

    for ch in st[0]:
        for res in ch:
            rname = res.name.upper()
            if (
                not gemmi.find_tabulated_residue(rname).is_amino_acid()
                and rname not in EXCLUDE_SOLVENTS_IONS
                and len(res) >= 6
            ):
                for atom in res:
                    if atom.element.name != "H":
                        xs.append(atom.pos.x)
                        ys.append(atom.pos.y)
                        zs.append(atom.pos.z)

    fbox = gemmi.FractionalBox()
    for x in (min(xs) - padding_a, max(xs) + padding_a):
        for y in (min(ys) - padding_a, max(ys) + padding_a):
            for z in (min(zs) - padding_a, max(zs) + padding_a):
                fbox.extend(st.cell.fractionalize(gemmi.Position(x, y, z)))
    return fbox


def _build_density_mvsx(
    *,
    pid: str,
    role: str,
    cif_path: Path,
    ccp4_path: Path,
    style: MolstarStyle,
) -> Path:
    pal = style.palette
    struct_node = build_structure_download_node(
        filename=cif_path.name,
        fmt="mmcif",
        structure_children=[
            make_component("polymer", rep_type="cartoon", color=pal["ns3_scaffold"]),
            make_component("ligand", rep_type="ball_and_stick", color=pal["ligand_orthosteric"]),
            make_component(
                "water", rep_type="spacefill", color=pal["water_structural"], size_factor=0.35
            ),
        ],
    )
    vol_node = build_volume_download_node(filename=ccp4_path.name, style=style)
    out_mvsx = cif_path.with_suffix(".mvsx")
    write_mvsx_archive(
        out_mvsx=out_mvsx,
        title=f"{pid} ({role}) - Native 2Fo-Fc Electron Density",
        description=f"Trimmed 2Fo-Fc CCP4 map contoured at {style.density_2fofc_sigma} sigma.",
        style=style,
        root_children=[struct_node, vol_node],
        bundled_files={cif_path.name: cif_path, ccp4_path.name: ccp4_path},
    )
    return out_mvsx


def _write_molstar_readme(out_dir: Path, density_records: list[dict[str, Any]]) -> None:
    lines = [
        "# Mol* Visualization Assets (`results/molstar/`, Gitignored)",
        "",
        "Drag-and-drop any self-contained `.mvsx` archive directly into "
        "[Mol* Viewer](https://molstar.org/viewer/) for instant pre-styled scenes.",
        "All colors and contour levels are governed centrally by `config/molstar_style.yaml`.",
        "",
        "## 1. Curated Ensembles & Flexibility (`7H2O` Frame)",
        "",
        "| Scene (`.mvsx`) | Contents |",
        "|---|---|",
        (
            "| `01_apo_vs_holo_4quadrants.mvsx` | 6-model Apo `29HN` + 4-quadrant holo medoids "
            "(`Tyr161`/`Asp129` switch) |"
        ),
        (
            "| `02_closed_vs_open_ns2b.mvsx` | 4-model NS3-aligned closed (`7H2O`/`29HN`) "
            "vs. open (`5T1V`/`9TPG`) NS2B |"
        ),
        (
            "| `03_pocket_plasticity_medoids.mvsx` | 7-model pocket-extremum ensemble "
            "(unique `g+` `7I9Z` + max `Tyr161`) |"
        ),
        (
            "| `04_rmsf_heavy_bfactor.mvsx` | `7H2O` with heavy-atom RMSF (A) in B-factor "
            "(Color -> Uncertainty/Disorder) |"
        ),
        "| `05_zb_factor_bfactor.mvsx` | `7H2O` with mean Z-scored B-factor in B-factor column |",
        "",
        "## 2. Pocket Anatomy, Representative Chemotypes, Solvents & Lattice Wall (`7H2O` Frame)",
        "",
        "| Scene (`.mvsx`) | Contents |",
        "|---|---|",
        (
            "| `06_pocket_subpockets.mvsx` | Functional subpockets "
            "(`T` Triad, `O` Oxyanion, `1` S1, `2` S2, `N` NS2B) |"
        ),
        (
            "| `07_representative_chemotypes.mvsx` | 6 clean non-overlapping models "
            "(fragment, compact/expanded/g- leads, covalent, Box-2) |"
        ),
        (
            "| `08_waters_and_dmso_clusters.mvsx` | Top conserved Structural/Bridging/"
            "Displaceable waters + clustered DMSO medoids |"
        ),
        (
            "| `09_p4322_symmetry_wall_context.mvsx` | Translucent 6-span `P4_3 2 2` wall "
            "+ closest fragment & lead crystal contacts |"
        ),
        "",
        "## 3. Native-Frame Real-Space `2Fo-Fc` Electron Density (`results/molstar/density/`)",
        "",
        (
            "Each `.mvsx` bundles the native-frame `.cif` and trimmed `2Fo-Fc` `.ccp4` map "
            "pre-contoured at `1.2` sigma."
        ),
        "",
        "| PDB | Role | Resolution (A) | RSCC | EDIAm | `2Fo-Fc` Mean (sigma) | One-Click Scene |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for rec in density_records:
        rscc_s = f"{rec['rscc']:.3f}" if rec["rscc"] is not None else "-"
        ediam_s = f"{rec['ediam']:.3f}" if rec["ediam"] is not None else "-"
        sig_s = (
            f"{rec['map_2fofc_mean_sigma']:.2f}" if rec["map_2fofc_mean_sigma"] is not None else "-"
        )
        lines.append(
            f"| `{rec['pdb_id']}` | `{rec['role']}` | {rec['resolution_a']:.2f} | "
            f"{rscc_s} | {ediam_s} | {sig_s} | `{rec['mvsx_file']}` |"
        )
    lines.extend(
        [
            "",
            "## 4. `P 4_3 2 2` Crystallographic Solvent Channels (`results/molstar/channels/`)",
            "",
            "| Scene (`.mvsx`) | Contents |",
            "|---|---|",
            (
                "| `channels/10_p4322_solvent_channels.mvsx` | Native-frame `7H2O` ASU + "
                "surrounding `P 4_3 2 2` symmetry-mate shell + periodic percolating clearance map "
                "(outer water channel >= `1.4` A, inner ligand soaking highway >= `3.0` A) |"
            ),
            "",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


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
    density_dir = args.out_dir / "density"
    density_dir.mkdir(parents=True, exist_ok=True)

    methods_df = pl.read_parquet(args.processed_dir / "experimental_methods_audit.parquet")
    ldq_df = pl.read_parquet(args.processed_dir / "ligand_density_quality.parquet")
    targets = _select_density_targets(methods_df, ldq_df)

    records: list[dict[str, Any]] = []
    for pid, role in targets:
        cif_gz = args.raw_files_dir / f"pdb_0000{pid.lower()}.cif.gz"
        sf_gz = args.raw_files_dir / f"pdb_0000{pid.lower()}.sf.cif.gz"
        if not cif_gz.is_file() or not sf_gz.is_file():
            msg = f"Missing model or SF mmCIF for {pid}: {cif_gz}, {sf_gz}"
            raise StructureAnalysisError(msg)

        map_2fofc, _ = _load_density_maps(sf_gz)
        if map_2fofc is None:
            msg = f"Expected FWT/PHWT map coefficients in {sf_gz}, got None"
            raise StructureAnalysisError(msg)

        st = gemmi.read_structure(str(cif_gz))
        st.setup_entities()
        fbox = _pocket_fractional_box(st, args.ref_7h2o_pdb)

        cif_path = density_dir / f"{pid}_{role}.cif"
        ccp4_path = density_dir / f"{pid}_{role}_2fofc.ccp4"
        with gzip.open(cif_gz, "rb") as gz_in:
            cif_path.write_bytes(gz_in.read())

        ccp4 = gemmi.Ccp4Map()
        ccp4.grid = map_2fofc
        ccp4.update_ccp4_header()
        ccp4.set_extent(fbox)
        ccp4.write_ccp4_map(str(ccp4_path))

        mvsx_path = _build_density_mvsx(
            pid=pid, role=role, cif_path=cif_path, ccp4_path=ccp4_path, style=style
        )

        mrow = methods_df.filter(pl.col("pdb_id") == pid).to_dicts()[0]
        lrows = ldq_df.filter(
            (pl.col("pdb_id") == pid) & pl.col("site").str.starts_with("Box 1")
        ).to_dicts()
        lmeta = lrows[0] if lrows else {}
        records.append(
            {
                "pdb_id": pid,
                "role": role,
                "resolution_a": float(mrow["resolution_angstrom"]),
                "comp_id": lmeta.get("comp_id"),
                "rscc": lmeta.get("rscc"),
                "ediam": lmeta.get("ediam"),
                "map_2fofc_mean_sigma": lmeta.get("map_2fofc_mean_sigma"),
                "mean_occupancy": lmeta.get("mean_occupancy"),
                "cif_file": cif_path.name,
                "ccp4_file": ccp4_path.name,
                "mvsx_file": mvsx_path.name,
                "mvsx_bytes": mvsx_path.stat().st_size,
            }
        )

    (density_dir / "density_manifest.json").write_text(
        json.dumps({"density_pairs": records}, indent=2) + "\n", encoding="utf-8"
    )
    _write_molstar_readme(args.out_dir, records)
    print(
        json.dumps(
            {"n_density_pairs": len(records), "targets": [r["pdb_id"] for r in records]}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
