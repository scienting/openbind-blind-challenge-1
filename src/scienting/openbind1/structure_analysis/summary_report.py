# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Compact, Git-tracked crystallographic statistics JSON builder for downstream reports."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from scienting.openbind1.structure_analysis.alignment import ReferenceFrame7H2O
from scienting.openbind1.structure_analysis.types import (
    CANONICAL_NS2B_RANGE,
    CANONICAL_NS3_RANGE,
    PEPTIDE_BOND_DEV_WARN_A,
)


def _numeric_summary(series: pl.Series) -> dict[str, float | int | None]:
    vals = series.drop_nulls().cast(pl.Float64).to_numpy()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
        }
    q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    return {
        "n": int(vals.size),
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals)), 4),
        "min": round(float(np.min(vals)), 4),
        "q25": round(float(q25), 4),
        "median": round(float(med), 4),
        "q75": round(float(q75), 4),
        "max": round(float(np.max(vals)), 4),
    }


def _sym_rate(sub: pl.DataFrame, cutoff: float) -> float | None:
    if sub.height == 0:
        return None
    hits = float(
        (
            sub["min_sym_contact_dist_angstrom"].is_not_null()
            & (sub["min_sym_contact_dist_angstrom"] < cutoff)
        ).sum()
    )
    return round(100.0 * hits / sub.height, 2)


def build_crystallographic_stats_json(
    *,
    ref: ReferenceFrame7H2O,
    methods_df: pl.DataFrame,
    ldq_df: pl.DataFrame,
    waters_df: pl.DataFrame,
    cosolvents_df: pl.DataFrame,
    pocket_df: pl.DataFrame,
    rmsf_df: pl.DataFrame,
    interactions_df: pl.DataFrame,
    blind_desc_df: pl.DataFrame,
    triage_df: pl.DataFrame,
    triage_summary: dict[str, Any],
    bench_summary: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the compact, Git-tracked report statistics JSON from all processed tables."""
    p4322_closed = pocket_df.filter(
        (pl.col("source_dataset") == "openbind1_inputs")
        & (pl.col("unit_index") == 0)
        & pl.col("is_p4322")
        & pl.col("is_closed_conformation")
    )
    p4322_methods = methods_df.filter(pl.col("is_p4322"))

    ortho_p4322_ligs = ldq_df.filter(pl.col("is_p4322") & pl.col("site").str.starts_with("Box 1"))
    frag_ligs = ortho_p4322_ligs.filter(pl.col("heavy_atoms") <= 16)
    lead_ligs = ortho_p4322_ligs.filter(pl.col("heavy_atoms") > 16)

    pep_outliers = (
        p4322_closed.filter(pl.col("max_peptide_bond_dev_a") > PEPTIDE_BOND_DEV_WARN_A)
        .select(["pdb_id", "max_peptide_bond_dev_a"])
        .sort("max_peptide_bond_dev_a", descending=True)
        .to_dicts()
    )
    top_flex = (
        rmsf_df.filter(pl.col("subpocket_role") != "other")
        .sort("heavy_rmsf_a", descending=True)
        .head(10)
        .select(
            [
                "chain",
                "resnum",
                "subpocket_role",
                "ca_rmsf_a",
                "heavy_rmsf_a",
                "mean_z_b_iso",
                "altloc_freq_pct",
            ]
        )
        .to_dicts()
    )
    triad_rmsf = rmsf_df.filter(pl.col("subpocket_role") == "catalytic_triad")

    ph_nonnull = p4322_methods.filter(pl.col("crystallization_ph").is_not_null())
    n_ph_46_48 = int(
        ph_nonnull.filter(
            (pl.col("crystallization_ph") >= 4.55) & (pl.col("crystallization_ph") <= 4.85)
        ).height
    )
    cleft_dms = cosolvents_df.filter(pl.col("in_orthosteric_cleft") & (pl.col("comp_id") == "DMS"))
    cleft_so4 = cosolvents_df.filter(pl.col("in_orthosteric_cleft") & (pl.col("comp_id") == "SO4"))

    homolog_n = int(
        pocket_df.filter(pl.col("source_dataset") == "flavivirus_homolog_holo")["pdb_id"].n_unique()
    )
    ph48_charge_counts = {
        str(k): int(v)
        for k, v in sorted(Counter(blind_desc_df["formal_charge_ph48"].to_list()).items())
    }

    return {
        "schema_version": "2.0.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference_frame_7h2o": {
            "reference_pdb": "data/holo_library/receptors_154/7H2O.pdb",
            "canonical_ns2b_range": list(CANONICAL_NS2B_RANGE),
            "canonical_ns3_range": list(CANONICAL_NS3_RANGE),
            "orthosteric_pocket_centroid_a": [round(float(x), 4) for x in ref.orthosteric_centroid],
            "catalytic_triad_centroid_a": [round(float(x), 4) for x in ref.triad_centroid],
            "tyr161_oh_xyz_a": [round(float(x), 4) for x in ref.tyr161_oh],
            "note": (
                "Subtract orthosteric_pocket_centroid_a from 7H2O-frame coordinates "
                "for origin-centered plotting."
            ),
        },
        "dataset_curation_funnel": {
            "zikv_entries_total": int(methods_df.height),
            "homolog_entries_aligned": homolog_n,
            "space_group_counts_zikv": dict(Counter(methods_df["space_group"].to_list())),
            "conformation_state_counts_zikv": dict(
                Counter(methods_df["conformation_state"].to_list())
            ),
            "construct_class_counts_zikv": dict(Counter(methods_df["construct_class"].to_list())),
            "p4322_entries_total": int(p4322_methods.height),
            "p4322_closed_units_analyzed": int(p4322_closed.height),
            "p4322_holo_complexes": int(triage_summary.get("p4322_holo_complexes", 0)),
            "ligand_instances_total": int(ldq_df.height),
            "benchmark_tier_counts": bench_summary.get("benchmark_tiers", {}),
        },
        "experimental_methods_p4322": {
            "resolution_a": _numeric_summary(p4322_methods["resolution_angstrom"]),
            "r_work": _numeric_summary(p4322_methods["r_work"]),
            "r_free": _numeric_summary(p4322_methods["r_free"]),
            "r_gap": _numeric_summary(p4322_methods["r_gap"]),
            "clashscore": _numeric_summary(p4322_methods["clashscore"]),
            "ramachandran_outliers_pct": _numeric_summary(
                p4322_methods["ramachandran_outliers_pct"]
            ),
            "rotamer_outliers_pct": _numeric_summary(p4322_methods["rotamer_outliers_pct"]),
            "crystallization_ph": _numeric_summary(p4322_methods["crystallization_ph"]),
            "ph_46_to_48_count": n_ph_46_48,
            "ph_recorded_count": int(ph_nonnull.height),
            "ph_46_to_48_pct": round(100.0 * n_ph_46_48 / max(ph_nonnull.height, 1), 2),
            "diffraction_temp_k": _numeric_summary(p4322_methods["diffraction_temp_k"]),
            "matthews_coeff": _numeric_summary(p4322_methods["matthews_coeff"]),
            "solvent_content_pct": _numeric_summary(p4322_methods["solvent_content_pct"]),
            "has_fwt_map_coeffs_count": int(p4322_methods["has_fwt_map_coeffs"].sum()),
            "has_modeled_dmso_count": int(p4322_methods["has_modeled_dmso"].sum()),
            "has_peg_count": int(p4322_methods["has_peg"].sum()),
            "has_ammonium_sulfate_count": int(p4322_methods["has_ammonium_sulfate"].sum()),
        },
        "electron_density_quality": {
            "all_p4322_orthosteric": {
                "rscc": _numeric_summary(ortho_p4322_ligs["rscc"]),
                "ediam": _numeric_summary(ortho_p4322_ligs["ediam"]),
                "opia": _numeric_summary(ortho_p4322_ligs["opia"]),
                "map_2fofc_mean_sigma": _numeric_summary(ortho_p4322_ligs["map_2fofc_mean_sigma"]),
                "map_2fofc_min_sigma": _numeric_summary(ortho_p4322_ligs["map_2fofc_min_sigma"]),
                "map_fofc_max_abs_sigma": _numeric_summary(
                    ortho_p4322_ligs["map_fofc_max_abs_sigma"]
                ),
                "b_factor_ratio": _numeric_summary(ortho_p4322_ligs["b_factor_ratio"]),
                "mean_occupancy": _numeric_summary(ortho_p4322_ligs["mean_occupancy"]),
            },
            "symmetry_mate_proximity": {
                "n_orthosteric_p4322": int(ortho_p4322_ligs.height),
                "n_fragments_ha_le_16": int(frag_ligs.height),
                "n_leads_ha_gt_16": int(lead_ligs.height),
                "all_lt_4a_pct": _sym_rate(ortho_p4322_ligs, 4.0),
                "fragments_lt_4a_pct": _sym_rate(frag_ligs, 4.0),
                "leads_lt_4a_pct": _sym_rate(lead_ligs, 4.0),
                "all_lt_3p5a_pct": _sym_rate(ortho_p4322_ligs, 3.5),
                "all_lt_3p2a_pct": _sym_rate(ortho_p4322_ligs, 3.2),
            },
        },
        "pocket_plasticity_p4322_closed": {
            "tyr161_state_counts": dict(Counter(p4322_closed["tyr161_state"].to_list())),
            "asp129_rotamer_counts": dict(Counter(p4322_closed["asp129_rotamer"].to_list())),
            "quadrant_counts": dict(Counter(p4322_closed["quadrant"].to_list())),
            "tyr161_oh_shift_a": _numeric_summary(p4322_closed["tyr161_oh_shift_a"]),
            "asp129_od_min_shift_a": _numeric_summary(p4322_closed["asp129_od_min_shift_a"]),
            "catalytic_triad_heavy_rmsd_a": _numeric_summary(
                p4322_closed["catalytic_triad_heavy_rmsd_a"]
            ),
            "s1_floor_heavy_rmsd_a": _numeric_summary(p4322_closed["s1_floor_heavy_rmsd_a"]),
            "s2_catalytic_anchor_heavy_rmsd_a": _numeric_summary(
                p4322_closed["s2_catalytic_anchor_heavy_rmsd_a"]
            ),
            "d_asp75_gly82_ca_a": _numeric_summary(p4322_closed["d_asp75_gly82_ca_a"]),
            "d_ser135_asp83_ca_a": _numeric_summary(p4322_closed["d_ser135_asp83_ca_a"]),
            "d_ser135_og_his51_ne2_a": _numeric_summary(p4322_closed["d_ser135_og_his51_ne2_a"]),
            "d_his51_nd1_asp75_od_min_a": _numeric_summary(
                p4322_closed["d_his51_nd1_asp75_od_min_a"]
            ),
            "pocket_opening_width_a": _numeric_summary(p4322_closed["pocket_opening_width_a"]),
            "pocket_sasa_total_a2": _numeric_summary(p4322_closed["pocket_sasa_total_a2"]),
            "pocket_polar_frac": _numeric_summary(p4322_closed["pocket_polar_frac"]),
            "pocket_rg_a": _numeric_summary(p4322_closed["pocket_rg_a"]),
            "b_pocket_to_global_ratio": _numeric_summary(p4322_closed["b_pocket_to_global_ratio"]),
            "peptide_bond_outliers_gt_0p15a": pep_outliers,
            "n_cis_peptides_total": int(p4322_closed["n_cis_peptides"].sum()),
            "n_twisted_peptides_total": int(p4322_closed["n_twisted_peptides"].sum()),
            "catalytic_triad_mean_heavy_rmsf_a": _numeric_summary(triad_rmsf["heavy_rmsf_a"]),
            "top10_flexible_pocket_residues": top_flex,
        },
        "water_and_cosolvent_network": {
            "highres_p4322_structures": int(bench_summary.get("highres_p4322_structures", 0)),
            "conserved_water_clusters": int(waters_df.height),
            "water_role_counts": bench_summary.get("water_roles", {}),
            "cleft_dmso_count": int(cleft_dms.height),
            "cleft_dmso_unique_pdbs": int(cleft_dms["pdb_id"].n_unique()),
            "cleft_so4_count": int(cleft_so4.height),
        },
        "ligand_interactions_summary": {
            "n_complex_ligand_instances": int(interactions_df.height),
            "ligand_buried_sasa_a2": _numeric_summary(interactions_df["ligand_buried_sasa_a2"]),
            "ligand_buried_frac": _numeric_summary(interactions_df["ligand_buried_frac"]),
            "n_hbond_atom_pairs": _numeric_summary(interactions_df["n_hbond_atom_pairs"]),
            "n_hydrophobic_atom_pairs": _numeric_summary(
                interactions_df["n_hydrophobic_atom_pairs"]
            ),
            "n_salt_bridge_atom_pairs": _numeric_summary(
                interactions_df["n_salt_bridge_atom_pairs"]
            ),
            "n_halogen_bonds": _numeric_summary(interactions_df["n_halogen_bonds"]),
            "n_pi_stack_interactions": _numeric_summary(interactions_df["n_pi_stack_interactions"]),
            "n_contact_residues_4a": _numeric_summary(interactions_df["n_contact_residues_4a"]),
        },
        "blind400_chemical_space": {
            "n_ligands": int(blind_desc_df.height),
            "triage_tier_counts": dict(Counter(triage_df["tier"].to_list())),
            "formal_charge_ph48_counts": ph48_charge_counts,
            "charge_changed_at_ph48_count": int(blind_desc_df["charge_changed_at_ph48"].sum()),
            "ro3_fragment_pass_count": int(blind_desc_df["ro3_fragment_pass"].sum()),
            "heavy_atoms": _numeric_summary(blind_desc_df["heavy_atoms"]),
            "molecular_weight_da": _numeric_summary(blind_desc_df["molecular_weight_da"]),
            "clogp": _numeric_summary(blind_desc_df["clogp"]),
            "tpsa_a2": _numeric_summary(blind_desc_df["tpsa_a2"]),
            "qed": _numeric_summary(blind_desc_df["qed"]),
            "fsp3": _numeric_summary(blind_desc_df["fsp3"]),
            "max_tanimoto_vs_public_ccd": _numeric_summary(triage_df["max_tanimoto"]),
        },
    }
