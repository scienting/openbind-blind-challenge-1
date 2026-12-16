# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Stage-1 raw structure analysis orchestrator (two-frame native + 7H2O)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gemmi
import polars as pl

from scienting.openbind1.experimental_benchmark import run_experimental_benchmark
from scienting.openbind1.structure_analysis.alignment import (
    align_unit_to_7h2o,
    find_protease_units,
    load_reference_7h2o,
)
from scienting.openbind1.structure_analysis.ensemble import (
    audit_blind400_physicochemical,
    compute_residue_flexibility,
)
from scienting.openbind1.structure_analysis.interactions import (
    compute_ligand_rdkit_descriptors,
    extract_ligand_interactions,
)
from scienting.openbind1.structure_analysis.metrics import (
    AtomMap,
    extract_structure_geometry_metrics,
)
from scienting.openbind1.structure_analysis.summary_report import build_crystallographic_stats_json
from scienting.openbind1.structure_analysis.types import (
    EXCLUDED_NON_PROTEASE_PDBS,
    StructureAnalysisConfig,
    StructureAnalysisError,
    StructureAnalysisSummary,
)
from scienting.openbind1.triage import run_phase0_triage


def _list_model_mmcifs(files_dir: Path) -> list[tuple[str, Path]]:
    """Return sorted ``(PDB_ID, cif_path)`` pairs excluding SF and validation files."""
    if not files_dir.is_dir():
        msg = f"Raw mmCIF directory does not exist: {files_dir}"
        raise StructureAnalysisError(msg)
    out: list[tuple[str, Path]] = []
    for path in sorted(files_dir.glob("pdb_*.cif.gz")):
        name = path.name
        if name.endswith((".sf.cif.gz", ".validation.cif.gz")):
            continue
        stem = name.removesuffix(".cif.gz")
        pdb_id = stem[-4:].upper() if stem.startswith("pdb_0000") else stem.upper()
        out.append((pdb_id, path))
    return out


def _transform_to_row(
    pdb_id: str,
    source_dataset: str,
    unit_index: int,
    chain_ns2b: str | None,
    chain_ns3: str,
    ns3_seq_identity_pct: float,
    n_aligned_ca: int,
    ca_rmsd_a: float,
    rot_matrix: tuple[
        tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
    ],
    translation_a: tuple[float, float, float],
) -> dict[str, Any]:
    return {
        "pdb_id": pdb_id,
        "source_dataset": source_dataset,
        "unit_index": unit_index,
        "chain_ns2b": chain_ns2b,
        "chain_ns3": chain_ns3,
        "ns3_seq_identity_pct": ns3_seq_identity_pct,
        "n_aligned_ca": n_aligned_ca,
        "ca_rmsd_to_7h2o_a": ca_rmsd_a,
        "r00": rot_matrix[0][0],
        "r01": rot_matrix[0][1],
        "r02": rot_matrix[0][2],
        "r10": rot_matrix[1][0],
        "r11": rot_matrix[1][1],
        "r12": rot_matrix[1][2],
        "r20": rot_matrix[2][0],
        "r21": rot_matrix[2][1],
        "r22": rot_matrix[2][2],
        "tx_a": translation_a[0],
        "ty_a": translation_a[1],
        "tz_a": translation_a[2],
    }


def run_structure_analysis(config: StructureAnalysisConfig) -> StructureAnalysisSummary:
    """Execute complete Stage-1 crystallographic structure, density, and chemical analysis.

    Preserves native crystallographic coordinates for structure-factor electron-density
    interpolation and periodic symmetry-mate distances while computing rigid-body
    ``(R, t)`` transforms onto canonical ``7H2O.pdb`` for pocket geometry, SASA, and
    ensemble RMSF analysis.

    Args:
        config: Explicit paths and verification options.

    Returns:
        ``StructureAnalysisSummary`` with entry, unit, and ligand counts.

    Raises:
        StructureAnalysisError: If required raw datasets or reference files are missing.
    """
    for req_path, label in (
        (config.openbind_lock, "openbind1_inputs.lock"),
        (config.openbind_raw_dir, "openbind1_inputs raw export"),
        (config.ccd_raw_dir, "zikv_ccd raw export"),
        (config.ref_7h2o_pdb, "canonical 7H2O.pdb"),
        (config.blinded_csv, "Blind-400 SMILES CSV"),
    ):
        if not req_path.exists():
            msg = f"Missing required {label}: {req_path}"
            raise StructureAnalysisError(msg)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.stats_json_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Core crystallographic triage (5 Parquets) & experimental/density benchmark (4 Parquets).
    triage_summary = run_phase0_triage(
        lock_path=config.openbind_lock,
        raw_export_dir=config.openbind_raw_dir,
        processed_dir=config.processed_dir,
        structures_dir=None,
        ccd_export_dir=config.ccd_raw_dir,
        verify_lock=config.verify_lock,
    )
    bench_summary = run_experimental_benchmark(
        raw_dir=config.openbind_raw_dir,
        ccd_dir=config.ccd_raw_dir,
        processed_dir=config.processed_dir,
    )

    # 2. Load canonical 7H2O reference and sweep all ZIKV + flavivirus homolog raw mmCIFs.
    ref = load_reference_7h2o(config.ref_7h2o_pdb)
    raw_sources: list[tuple[str, Path]] = [("openbind1_inputs", config.openbind_raw_dir / "files")]
    if (config.homolog_raw_dir / "files").is_dir():
        raw_sources.append(("flavivirus_homolog_holo", config.homolog_raw_dir / "files"))

    transform_rows: list[dict[str, Any]] = []
    pocket_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []
    p4322_closed_ensemble: list[tuple[str, AtomMap, dict[tuple[str, int], bool]]] = []
    entries_seen: set[str] = set()

    for source_name, files_dir in raw_sources:
        for pdb_id, cif_path in _list_model_mmcifs(files_dir):
            entries_seen.add(f"{source_name}:{pdb_id}")
            if pdb_id in EXCLUDED_NON_PROTEASE_PDBS:
                continue
            st = gemmi.read_structure(str(cif_path))
            st.setup_entities()
            units = find_protease_units(st, ref)
            for unit_idx, unit in enumerate(units):
                xform, rot, trans = align_unit_to_7h2o(
                    pdb_id=pdb_id,
                    source_dataset=source_name,
                    unit_index=unit_idx,
                    unit=unit,
                    ref=ref,
                )
                transform_rows.append(
                    _transform_to_row(
                        pdb_id=xform.pdb_id,
                        source_dataset=xform.source_dataset,
                        unit_index=xform.unit_index,
                        chain_ns2b=xform.chain_ns2b,
                        chain_ns3=xform.chain_ns3,
                        ns3_seq_identity_pct=xform.ns3_seq_identity_pct,
                        n_aligned_ca=xform.n_aligned_ca,
                        ca_rmsd_a=xform.ca_rmsd_a,
                        rot_matrix=xform.rot_matrix,
                        translation_a=xform.translation_a,
                    )
                )
                geom_row, aligned_maps, altloc_flags = extract_structure_geometry_metrics(
                    st=st,
                    unit=unit,
                    xform=xform,
                    rot=rot,
                    trans=trans,
                    ref=ref,
                )
                pocket_rows.append(geom_row)
                if (
                    source_name == "openbind1_inputs"
                    and unit_idx == 0
                    and geom_row["is_p4322"]
                    and geom_row["is_closed_conformation"]
                ):
                    p4322_closed_ensemble.append((pdb_id, aligned_maps, altloc_flags))

                if unit_idx == 0:
                    interaction_rows.extend(
                        extract_ligand_interactions(
                            pdb_id=pdb_id,
                            source_dataset=source_name,
                            st=st,
                            unit=unit,
                            rot=rot,
                            trans=trans,
                            ref=ref,
                        )
                    )

    transforms_df = pl.DataFrame(transform_rows)
    pocket_df = pl.DataFrame(pocket_rows)
    interactions_df = pl.DataFrame(interaction_rows)
    rmsf_df = compute_residue_flexibility(ensemble_maps=p4322_closed_ensemble, ref=ref)
    blind_desc_df = audit_blind400_physicochemical(config.blinded_csv)

    # 3. Enrich crystal ligands (ligand_density_quality.parquet) with full RDKit 2D descriptors.
    ldq_df = pl.read_parquet(config.processed_dir / "ligand_density_quality.parquet")
    crystal_chem_rows: list[dict[str, Any]] = []
    seen_comp_smi: set[tuple[str, str]] = set()
    for lrow in ldq_df.iter_rows(named=True):
        comp_id = str(lrow["comp_id"])
        smi = lrow.get("smiles")
        if not smi or (comp_id, str(smi)) in seen_comp_smi:
            continue
        seen_comp_smi.add((comp_id, str(smi)))
        desc = compute_ligand_rdkit_descriptors(str(smi))
        crystal_chem_rows.append({"comp_id": comp_id, "smiles": str(smi), **desc})
    crystal_chem_df = pl.DataFrame(crystal_chem_rows)

    transforms_df.write_parquet(config.processed_dir / "alignment_transforms.parquet")
    pocket_df.write_parquet(config.processed_dir / "pocket_plasticity.parquet")
    interactions_df.write_parquet(config.processed_dir / "ligand_interactions.parquet")
    rmsf_df.write_parquet(config.processed_dir / "residue_rmsf.parquet")
    blind_desc_df.write_parquet(config.processed_dir / "blind400_physicochemical.parquet")
    crystal_chem_df.write_parquet(config.processed_dir / "crystal_ligands_physicochemical.parquet")

    # 4. Write compact, Git-tracked report statistics JSON.
    methods_df = pl.read_parquet(config.processed_dir / "experimental_methods_audit.parquet")
    waters_df = pl.read_parquet(config.processed_dir / "conserved_water_network.parquet")
    cosolvents_df = pl.read_parquet(config.processed_dir / "solvent_cosolvent_inventory.parquet")
    triage_df = pl.read_parquet(config.processed_dir / "blinded_ligand_triage.parquet")

    stats_payload = build_crystallographic_stats_json(
        ref=ref,
        methods_df=methods_df,
        ldq_df=ldq_df,
        waters_df=waters_df,
        cosolvents_df=cosolvents_df,
        pocket_df=pocket_df,
        rmsf_df=rmsf_df,
        interactions_df=interactions_df,
        blind_desc_df=blind_desc_df,
        triage_df=triage_df,
        triage_summary=triage_summary,
        bench_summary=bench_summary,
    )
    config.stats_json_path.write_text(
        json.dumps(stats_payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    return StructureAnalysisSummary(
        entries_analyzed=len(entries_seen),
        protease_units_aligned=int(transforms_df.height),
        p4322_closed_units=len(p4322_closed_ensemble),
        ligands_analyzed=int(interactions_df.height),
        blind_ligands_audited=int(blind_desc_df.height),
        processed_dir=config.processed_dir,
        stats_json_path=config.stats_json_path,
    )
