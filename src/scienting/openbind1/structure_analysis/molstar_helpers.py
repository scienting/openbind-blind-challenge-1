# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Shared gemmi alignment, ligand-extraction, and multi-model export helpers for Mol* scenes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl

from scienting.openbind1.structure_analysis.alignment import ReferenceFrame7H2O
from scienting.openbind1.structure_analysis.molstar_mvs import (
    MolstarStyle,
    build_structure_download_node,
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


def raw_cif_path(raw_files_dir: Path, pdb_id: str) -> Path:
    """Resolve and validate raw ``pdb_0000xxxx.cif.gz`` path."""
    path = raw_files_dir / f"pdb_0000{pdb_id.lower()}.cif.gz"
    if not path.is_file():
        msg = f"Raw mmCIF not found for {pdb_id}: {path}"
        raise StructureAnalysisError(msg)
    return path


def rot_trans_to_gemmi(rot: np.ndarray, trans: np.ndarray) -> gemmi.Transform:
    """Convert NumPy ``(3, 3)`` rotation and ``(3,)`` translation to ``gemmi.Transform``."""
    tr = gemmi.Transform()
    tr.mat.fromlist(rot.tolist())
    tr.vec.fromlist(trans.tolist())
    return tr


def load_transform_lookup(processed_dir: Path) -> dict[str, gemmi.Transform]:
    """Load per-PDB rigid transforms into the ``7H2O`` frame from alignment_transforms.parquet."""
    df = pl.read_parquet(processed_dir / "alignment_transforms.parquet").filter(
        (pl.col("source_dataset") == "openbind1_inputs") & (pl.col("unit_index") == 0)
    )
    out: dict[str, gemmi.Transform] = {}
    for row in df.iter_rows(named=True):
        tr = gemmi.Transform()
        tr.mat.fromlist(
            [
                [float(row["r00"]), float(row["r01"]), float(row["r02"])],
                [float(row["r10"]), float(row["r11"]), float(row["r12"])],
                [float(row["r20"]), float(row["r21"]), float(row["r22"])],
            ]
        )
        tr.vec.fromlist([float(row["tx_a"]), float(row["ty_a"]), float(row["tz_a"])])
        out[str(row["pdb_id"]).upper()] = tr
    return out


def find_aligned_ligand(
    raw_files_dir: Path,
    pdb_id: str,
    comp_id: str,
    auth_asym: str,
    auth_seq: str,
    tr: gemmi.Transform,
) -> gemmi.Residue | None:
    """Extract one ligand residue from a raw mmCIF and transform it into the ``7H2O`` frame."""
    cif_path = raw_files_dir / f"pdb_0000{pdb_id.lower()}.cif.gz"
    if not cif_path.is_file():
        return None
    st = gemmi.read_structure(str(cif_path))
    st.remove_alternative_conformations()
    ch = st[0].find_chain(auth_asym)
    if ch is None:
        return None
    for res in ch:
        if res.name.upper() == comp_id.upper() and str(res.seqid.num) == auth_seq:
            rc = res.clone()
            for atom in rc:
                atom.pos = gemmi.Position(tr.apply(atom.pos))
            return rc
    return None


def build_aligned_model(
    *,
    model_name: str,
    st: gemmi.Structure,
    unit: dict[str, Any],
    tr: gemmi.Transform,
    ref: ReferenceFrame7H2O,
    pocket_only: bool,
    include_ligand: bool,
) -> gemmi.Model:
    """Build a canonical 3-chain (A=NS2B, B=NS3, C=orthosteric ligand) model in ``7H2O`` frame."""
    model = gemmi.Model(int(model_name))
    for chain_id, offset, umap in (
        ("A", CANONICAL_NS2B_RANGE[0], unit["m_a"]),
        ("B", CANONICAL_NS3_RANGE[0], unit["m_b"]),
    ):
        ch_out = gemmi.Chain(chain_id)
        for idx in sorted(umap):
            rnum = idx + offset
            if pocket_only and (chain_id, rnum) not in ORTHOSTERIC_POCKET_RESIDUES:
                continue
            rc = umap[idx].clone()
            rc.seqid = gemmi.SeqId(str(rnum))
            for atom in rc:
                atom.pos = gemmi.Position(tr.apply(atom.pos))
            ch_out.add_residue(rc)
        if len(ch_out) > 0:
            model.add_chain(ch_out)

    if include_ligand:
        ch_lig = gemmi.Chain("C")
        lig_idx = 1
        for ch in st[0]:
            for res in ch:
                rname = res.name.upper()
                if (
                    gemmi.find_tabulated_residue(rname).is_amino_acid()
                    or rname in EXCLUDE_SOLVENTS_IONS
                ):
                    continue
                hatoms = [a for a in res if a.element.name != "H"]
                if len(hatoms) < 6:
                    continue
                pts = np.array(
                    [[tr.apply(a.pos).x, tr.apply(a.pos).y, tr.apply(a.pos).z] for a in hatoms],
                    dtype=np.float64,
                )
                if float(np.linalg.norm(np.mean(pts, axis=0) - ref.orthosteric_centroid)) > 16.0:
                    continue
                rc = res.clone()
                rc.seqid = gemmi.SeqId(str(lig_idx))
                for atom in rc:
                    atom.pos = gemmi.Position(tr.apply(atom.pos))
                ch_lig.add_residue(rc)
                lig_idx += 1
        if len(ch_lig) > 0:
            model.add_chain(ch_lig)
    return model


def write_multimodel_cif(models: list[gemmi.Model], name: str, out_path: Path) -> None:
    """Write a multi-model mmCIF file with clean entity and sequence numbering."""
    st_out = gemmi.Structure()
    st_out.name = name
    for model in models:
        st_out.add_model(model)
    st_out.setup_entities()
    st_out.assign_label_seq_id()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    st_out.make_mmcif_document().write_file(str(out_path))


def export_bfactor_pdb_and_mvsx(
    *,
    ref_7h2o_pdb: Path,
    rmsf_df: pl.DataFrame,
    column: str,
    out_stem: Path,
    title: str,
    style: MolstarStyle,
) -> None:
    """Write ``7H2O`` with a per-residue metric in the B-factor column + styled ``.mvsx``."""
    val_map: dict[tuple[str, int], float] = {
        (str(r["chain"]), int(r["resnum"])): float(r[column])
        for r in rmsf_df.iter_rows(named=True)
        if r.get(column) is not None
    }
    st = gemmi.read_structure(str(ref_7h2o_pdb))
    for ch in st[0]:
        for res in ch:
            if res.seqid.num is None:
                continue
            b_val = val_map.get((ch.name, int(res.seqid.num)), 0.0)
            for atom in res:
                atom.b_iso = round(b_val, 3)
    pdb_path = out_stem.with_suffix(".pdb")
    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    st.write_pdb(str(pdb_path))

    struct_node = build_structure_download_node(
        filename=pdb_path.name,
        fmt="pdb",
        structure_children=[
            make_component("polymer", rep_type="cartoon", color=style.palette["ns3_scaffold"]),
            make_component(
                {"auth_asym_id": "B", "auth_seq_id": 161},
                rep_type="ball_and_stick",
                color=style.palette["tyr161"],
            ),
            make_component(
                {"auth_asym_id": "B", "auth_seq_id": 129},
                rep_type="ball_and_stick",
                color=style.palette["asp129"],
            ),
            make_component(
                [
                    {"auth_asym_id": "B", "auth_seq_id": 51},
                    {"auth_asym_id": "B", "auth_seq_id": 75},
                    {"auth_asym_id": "B", "auth_seq_id": 135},
                ],
                rep_type="ball_and_stick",
                color=style.palette["catalytic_triad"],
            ),
        ],
    )
    write_mvsx_archive(
        out_mvsx=out_stem.with_suffix(".mvsx"),
        title=title,
        description=f"7H2O B-factor stores {column}; color cartoon by Uncertainty/Disorder.",
        style=style,
        root_children=[struct_node],
        bundled_files={pdb_path.name: pdb_path},
    )


def select_plasticity_medoids(plasticity_df: pl.DataFrame) -> list[tuple[str, str]]:
    """Select 7 representative pocket medoids/extrema spanning all Tyr161/Asp129 states."""
    if "is_closed_conformation" not in plasticity_df.columns:
        msg = (
            "pocket_plasticity DataFrame is missing required 'is_closed_conformation' column; "
            "regenerate data/processed/pocket_plasticity.parquet with schema >= 2.0.0"
        )
        raise StructureAnalysisError(msg)
    closed = plasticity_df.filter(
        (pl.col("source_dataset") == "openbind1_inputs")
        & (pl.col("unit_index") == 0)
        & pl.col("is_p4322")
        & pl.col("is_closed_conformation")
    )
    picks: list[tuple[str, str]] = [
        ("7H2O", "ref_compact_t"),
        ("7H1T", "track1_compact_t"),
        ("7I9N", "track1_expanded_t"),
        ("7H26", "compact_gminus"),
        ("7I9O", "expanded_gminus"),
    ]
    seen = {p for p, _ in picks}
    gplus = closed.filter(pl.col("asp129_rotamer") == "g+").head(1)
    if gplus.height > 0 and str(gplus["pdb_id"][0]) not in seen:
        pid = str(gplus["pdb_id"][0])
        picks.append((pid, "unique_asp129_gplus"))
        seen.add(pid)
    max_y = closed.sort("tyr161_oh_shift_a", descending=True).head(1)
    if max_y.height > 0 and str(max_y["pdb_id"][0]) not in seen:
        picks.append((str(max_y["pdb_id"][0]), "max_tyr161_shift"))
    return picks
