#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Deterministically build and verify ``results/audit/checkpoint_manifest.json``.

Indexes every Stage 01-10 pipeline checkpoint across three storage classes:

- ``git_tracked``: Every concrete file under ``data/`` and ``results/`` (excluding
  ``.gitkeep`` placeholders, Markdown documentation ``*.md``, and
  ``results/audit/checkpoint_manifest.json`` itself), with exact SHA-256 and byte size.
- ``release_asset``: All 7 large external companion release archives (6 dual-engine
  raw co-fold tarballs and Stage-08 base assembly), pinned by exact SHA-256 and
  byte size. Both the Track-1 pure-physics trunk archive
  (``results/releases/track1_physics_trunk.zip``) and the final certified submission
  archive (``results/releases/submission.zip``) are tracked directly in Git and
  mirrored on GitHub Releases.
- ``generated_on_demand``: Reproducible raw exports, full receptor/soak directories,
  Mol* visualizations, and intermediate replay telemetry/archives (``sha256: null``,
  ``bytes: null``).

Usage::

    python scripts/build_checkpoint_manifest.py
    python scripts/build_checkpoint_manifest.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

StorageClass = Literal["git_tracked", "release_asset", "generated_on_demand"]

SCHEMA_VERSION = "1.0.0"
REPO_NAME = "openbind-blind-challenge-1"
DEFAULT_OUTPUT_REL = Path("results/audit/checkpoint_manifest.json")
GIT_TRACKED_ROOTS: tuple[str, ...] = ("data", "results")
EXCLUDED_FILENAMES: frozenset[str] = frozenset({".gitkeep"})
EXCLUDED_SUFFIXES: frozenset[str] = frozenset({".md"})
EXCLUDED_PATHS: frozenset[str] = frozenset({"results/audit/checkpoint_manifest.json"})
STORAGE_CLASS_ORDER: dict[str, int] = {
    "git_tracked": 0,
    "release_asset": 1,
    "generated_on_demand": 2,
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
STAGE_IDS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(1, 11))


@dataclass(frozen=True)
class CheckpointSpec:
    """Metadata descriptor for a single pipeline checkpoint entry."""

    stage: str
    rule: str
    path: str
    storage_class: StorageClass
    sha256: str | None
    size_bytes: int | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint entry to canonical JSON dictionary."""
        return {
            "stage": self.stage,
            "rule": self.rule,
            "path": self.path,
            "storage_class": self.storage_class,
            "sha256": self.sha256,
            "bytes": self.size_bytes,
            "description": self.description,
        }


# Exact metadata map for individual git-tracked checkpoint files under data/ and results/.
EXACT_TRACKED_META: dict[str, tuple[str, str, str]] = {
    # Stage 01: Data provenance, raw input manifests, offline 195-aa MSA, bootstrap 7H2O
    "data/manifests/flavivirus_homolog_holo.lock": (
        "01",
        "fetch_provsnap_dataset",
        "Cryptographic provsnap lockfile for 28 flavivirus protease homolog structures.",
    ),
    "data/manifests/flavivirus_homolog_holo.toml": (
        "01",
        "fetch_provsnap_dataset",
        "Provsnap recipe pinning public flavivirus protease homolog RCSB PDB entries.",
    ),
    "data/manifests/flavivirus_homolog_pdb_ids.txt": (
        "01",
        "fetch_provsnap_dataset",
        "Pinned PDB ID list for flavivirus protease structural homologs.",
    ),
    "data/manifests/openbind1_inputs.lock": (
        "01",
        "fetch_provsnap_dataset",
        "Cryptographic provsnap lockfile for 711 RCSB ZIKV structures and Blind-400 CSV.",
    ),
    "data/manifests/openbind1_inputs.toml": (
        "01",
        "fetch_provsnap_dataset",
        "Provsnap recipe for OpenBind Blind Challenge 1 RCSB and Hugging Face raw inputs.",
    ),
    "data/manifests/zikv_ccd.lock": (
        "01",
        "fetch_provsnap_dataset",
        "Cryptographic provsnap lockfile for 216 RCSB CCD ligand definitions.",
    ),
    "data/manifests/zikv_ccd.toml": (
        "01",
        "fetch_provsnap_dataset",
        "Provsnap recipe pinning RCSB Chemical Component Dictionary entries for ZIKV.",
    ),
    "data/manifests/zikv_pdb_ids.txt": (
        "01",
        "fetch_provsnap_dataset",
        "Pinned RCSB PDB ID list for ZIKV NS2B-NS3 protease crystallographic structures.",
    ),
    "data/msa/195aa/manifest.json": (
        "01",
        "verify_msa_cache",
        "SHA-256 manifest for the offline 195-aa cZiPro paired and unpaired MSA cache.",
    ),
    "data/msa/195aa/chain_A/colabfold_main.a3m": (
        "01",
        "verify_msa_cache",
        "OpenFold3 symlink to canonical 195-aa Chain A (NS2B 50-88) unpaired MSA.",
    ),
    "data/msa/195aa/chain_A/colabfold_paired.a3m": (
        "01",
        "verify_msa_cache",
        "OpenFold3 symlink to canonical 195-aa Chain A (NS2B 50-88) paired MSA.",
    ),
    "data/msa/195aa/chain_A/non_pairing.a3m": (
        "01",
        "verify_msa_cache",
        "Canonical offline 195-aa Chain A (NS2B 50-88) unpaired MSA (.a3m).",
    ),
    "data/msa/195aa/chain_A/pairing.a3m": (
        "01",
        "verify_msa_cache",
        "Canonical offline 195-aa Chain A (NS2B 50-88) paired MSA (.a3m).",
    ),
    "data/msa/195aa/chain_B/colabfold_main.a3m": (
        "01",
        "verify_msa_cache",
        "OpenFold3 symlink to canonical 195-aa Chain B (NS3 16-171) unpaired MSA.",
    ),
    "data/msa/195aa/chain_B/colabfold_paired.a3m": (
        "01",
        "verify_msa_cache",
        "OpenFold3 symlink to canonical 195-aa Chain B (NS3 16-171) paired MSA.",
    ),
    "data/msa/195aa/chain_B/non_pairing.a3m": (
        "01",
        "verify_msa_cache",
        "Canonical offline 195-aa Chain B (NS3 16-171) unpaired MSA (.a3m).",
    ),
    "data/msa/195aa/chain_B/pairing.a3m": (
        "01",
        "verify_msa_cache",
        "Canonical offline 195-aa Chain B (NS3 16-171) paired MSA (.a3m).",
    ),
    "data/holo_library/ref_7h2o_canonical.pdb": (
        "01",
        "bootstrap_reference_7h2o",
        "Canonical 195-aa (1,476 heavy-atom) 7H2O reference PDB extracted from raw mmCIF.",
    ),
    "data/holo_library/pdb_000029hn.cif.gz": (
        "01",
        "standalone_pinned_input",
        "Pinned offline copy of high-resolution apo P4_3 2 2 ZIKV reference mmCIF "
        "(PDB 29HN, 1.774 A; byte-identical to provsnap openbind1_inputs).",
    ),
    "data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv": (
        "01",
        "standalone_pinned_input",
        "Pinned offline copy of official OpenBind Blind Challenge 1 input table "
        "(400 blinded ligand SMILES; byte-identical to provsnap openbind1_inputs).",
    ),
    # Stage 02: Native-frame crystallographic structure analysis
    "data/processed/alignment_transforms.parquet": (
        "02",
        "analyze_raw_structures",
        "Per-structure rigid-body Kabsch transforms into the canonical 7H2O frame.",
    ),
    "data/processed/blind400_physicochemical.parquet": (
        "02",
        "analyze_raw_structures",
        "Physicochemical and descriptor table across all 400 blinded OpenBind ligands.",
    ),
    "data/processed/blinded_ligand_triage.parquet": (
        "02",
        "analyze_raw_structures",
        "Initial Stage-02 blinded ligand similarity table retained for triage diff audit.",
    ),
    "data/processed/conserved_water_network.parquet": (
        "02",
        "analyze_raw_structures",
        "Crystallographic water occupancy and cluster table across closed P4_3 2 2 PDBs.",
    ),
    "data/processed/crystal_ligands_physicochemical.parquet": (
        "02",
        "analyze_raw_structures",
        "Physicochemical descriptors across crystallographic ZIKV orthosteric ligands.",
    ),
    "data/processed/experimental_methods_audit.parquet": (
        "02",
        "analyze_raw_structures",
        "Experimental crystallography metadata audit (resolution, pH, space group, dates).",
    ),
    "data/processed/ligand_density_quality.parquet": (
        "02",
        "analyze_raw_structures",
        "Real-space electron density quality (RSCC, EDIAm, occupancy, B-factors) per ligand.",
    ),
    "data/processed/ligand_interactions.parquet": (
        "02",
        "analyze_raw_structures",
        "Native-frame protein-ligand H-bond, salt-bridge, and pi-stacking interaction table.",
    ),
    "data/processed/ns3_lattice_and_open_shift.parquet": (
        "02",
        "analyze_raw_structures",
        "NS2B-NS3 lattice packing and closed-vs-open conformational shift metrics.",
    ),
    "data/processed/p4322_holo_ligands.parquet": (
        "02",
        "analyze_raw_structures",
        "Catalog of non-covalent P4_3 2 2 S1 orthosteric holo ligands and contacts.",
    ),
    "data/processed/p4322_residue_contacts.parquet": (
        "02",
        "analyze_raw_structures",
        "Per-residue heavy-atom contact frequencies across P4_3 2 2 ZIKV holo structures.",
    ),
    "data/processed/pocket_plasticity.parquet": (
        "02",
        "analyze_raw_structures",
        "Pocket plasticity metrics (Tyr161, Asp129, and NS2B conformational classes).",
    ),
    "data/processed/residue_rmsf.parquet": (
        "02",
        "analyze_raw_structures",
        "Per-residue heavy-atom and CA RMSF plus normalized B-factors in P4_3 2 2.",
    ),
    "data/processed/solvent_cosolvent_inventory.parquet": (
        "02",
        "analyze_raw_structures",
        "Orthosteric DMSO/SO4/cosolvent inventory used for Stage-05 MSCS hotspots.",
    ),
    "data/processed/zikv_entries_catalog.parquet": (
        "02",
        "analyze_raw_structures",
        "Master RCSB catalog of ZIKV NS2B-NS3 depositions with public release dates.",
    ),
    "results/audit/crystallographic_stats.json": (
        "02",
        "analyze_raw_structures",
        "Summary crystallographic statistics JSON across the ZIKV protease corpus.",
    ),
    "results/molstar/channels/solvent_channels_summary.json": (
        "02",
        "export_molstar_channels",
        "P4_3 2 2 7H2O crystal solvent-channel percolation and pocket-access geometry summary.",
    ),
    # Stage 03: Categorized mmCIF catalog, clean S1 holo library, Bench-142, 154-receptor std
    "data/holo_library/mmcif_categorized/CATALOG.csv": (
        "03",
        "categorize_mmcifs",
        "243-row categorization catalog of ZIKV and flavivirus mmCIFs by site and SG.",
    ),
    "data/holo_library/s1_holo_catalog.csv": (
        "03",
        "build_holo_library",
        "Tabular catalog of 187 clean S1 orthosteric ZIKV holo templates in 7H2O frame.",
    ),
    "data/holo_library/s1_holo_catalog.json": (
        "03",
        "build_holo_library",
        "Structured JSON catalog of 187 clean S1 orthosteric ZIKV holo templates.",
    ),
    "data/holo_library/p4322_symmetry_wall.pdb": (
        "03",
        "build_holo_library",
        "Untrimmed 84-atom P4_3 2 2 crystallographic symmetry-mate pocket wall PDB.",
    ),
    "data/holo_library/p4322_symmetry_wall.json": (
        "03",
        "build_holo_library",
        "Metadata and contact provenance JSON for the untrimmed P4_3 2 2 symmetry wall.",
    ),
    "data/holo_library/water_sites.json": (
        "03",
        "build_holo_library",
        "Canonical conserved crystallographic water site definitions in the 7H2O frame.",
    ),
    "data/benchmark_142/targets.csv": (
        "03",
        "build_benchmark_142",
        "Frozen 142-target non-covalent P4_3 2 2 orthosteric benchmark (ZIKV-Bench-142).",
    ),
    "data/holo_library/p4322_154_lddt_lp_rank.csv": (
        "03",
        "standardize_receptors",
        "154 standardized closed WT P4_3 2 2 receptors ranked by LOO LDDT-LP.",
    ),
    "data/holo_library/p4322_symmetry_wall_trimmed80.pdb": (
        "03",
        "standardize_receptors",
        "Trimmed 80-atom P4_3 2 2 symmetry wall (D:GLU66 stripped; 0/154 clashes).",
    ),
    "data/holo_library/p4322_symmetry_wall_trimmed80.json": (
        "03",
        "standardize_receptors",
        "Metadata JSON companion to the trimmed 80-atom P4_3 2 2 symmetry wall.",
    ),
    "data/holo_library/receptor_standardization_telemetry.json": (
        "03",
        "standardize_receptors",
        "Full 154-receptor standardization, 29HN parity, and symmetry-wall QC telemetry.",
    ),
    # Stage 04: Blind-400 triage, zero-leakage splits, receptor mapping, compatibility, ligand prep
    "data/triage/blind400_triage.csv": (
        "04",
        "build_triage",
        "Clean S1-only Blind-400 chemical triage table (tiers T1-T3/F1-F2 and anchors).",
    ),
    "data/triage/blind400_triage.json": (
        "04",
        "build_triage",
        "Detailed JSON output of clean S1-only Blind-400 triage and anchor provenance.",
    ),
    "data/benchmark_142/benchmark_splits.json": (
        "04",
        "build_benchmark_splits",
        "Zero-leakage Crystal-LOO, Series-LOO, subgraph, and temporal Bench-142 splits.",
    ),
    "data/benchmark_142/unseen17_manifest.csv": (
        "04",
        "build_benchmark_splits",
        "Post-2025-06-30 temporal OOD manifest (17 clean S1 holos with mutation flags).",
    ),
    "data/holo_library/receptor_mapping_per_target.csv": (
        "04",
        "map_receptors",
        "Per-target receptor-mapping telemetry (142 targets x 2 splits x 6 policies).",
    ),
    "data/holo_library/receptor_mapping_summary.json": (
        "04",
        "map_receptors",
        "Zero-leakage receptor-mapping policy benchmark and Diagnostic D2 drift summary.",
    ),
    "data/triage/blind400_starting_structure_map.csv": (
        "04",
        "build_compatibility_matrix",
        "Canonical Blind-400 routing map (122 Track-1 locked vs 278 co-fold unlocked).",
    ),
    "data/triage/bench142_compatibility.csv": (
        "04",
        "build_compatibility_matrix",
        "ZIKV-Bench-142 per-target Crystal-LOO and Series-LOO compatibility (284 rows).",
    ),
    "data/triage/compatibility_pair_telemetry.csv.gz": (
        "04",
        "build_compatibility_matrix",
        "Gzipped pairwise 3D compatibility telemetry across Bench-142 and Blind-400.",
    ),
    "data/triage/compatibility_matrix_summary.json": (
        "04",
        "build_compatibility_matrix",
        "Aggregate Stage-04 compatibility summary, LOO leakage audit, and digests.",
    ),
    "data/triage/ligand_prep_telemetry.csv": (
        "04",
        "audit_ligand_prep",
        "542-ligand (Blind-400 + Bench-142) stereochemistry and pH 4.8 prep telemetry.",
    ),
    "data/triage/ligand_prep_audit.json": (
        "04",
        "audit_ligand_prep",
        "Diagnostic D1 serialization/PoseBusters audit and 542-ligand prep summary.",
    ),
    # Stage 05: Conserved waters, 5-state ablation, MSCS hotspots, protomers, soak shells
    "data/holo_library/water_manifest_154.json": (
        "05",
        "prepare_waters_and_ensemble",
        "Geometry-gated Tier-1/Tier-2 crystallographic water manifest for 154 receptors.",
    ),
    "data/holo_library/five_state_ensemble_ablation.json": (
        "05",
        "prepare_waters_and_ensemble",
        "OST-2.12.0-exact 5-state P4_3 2 2 receptor ensemble ablation and bootstrap JSON.",
    ),
    "data/holo_library/zicpro_mscs_hotspots.json": (
        "05",
        "build_mscs_hotspots",
        "131-DMSO (0-SO4) all-atom crystallographic MSCS hotspot map in the 7H2O frame.",
    ),
    "data/triage/protomer_pairs_175.json": (
        "05",
        "prepare_protomers",
        "175 pKa-ambiguous Blind-400 protomer pairs with exact telemetry SHA-256 parity.",
    ),
    "data/triage/ring_nh_tautomers_blind400.json": (
        "05",
        "prepare_protomers",
        "Blind-400 asymmetric neutral ring-NH tautomer table (82 pH 4.8 + 3 deprot).",
    ),
    "data/holo_library/p4322_symwall_6span_capped.pdb": (
        "05",
        "build_soak_shells",
        "ACE/NME-capped 6-span P4_3 2 2 symmetry wall PDB for soak relaxation and gating.",
    ),
    # Stage 06: Track-1 pure-physics semiempirical QM trunk archive
    "results/releases/track1_physics_trunk.zip": (
        "06",
        "build_track1_physics_trunk",
        "Track-1 pure-physics cQM-IntCycle (GFN2-xTB+ALPB) 400-target frozen trunk archive (S5).",
    ),
    # Stage 07: Co-folding manifests, A5 merges, Batch-0 validation
    "results/cofold_chunks/SHA256SUMS.txt": (
        "07",
        "verify_cofold_chunks",
        "Immutable SHA-256 ledger for all 6 dual-engine co-fold tarballs and manifests.",
    ),
    "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json": (
        "07",
        "build_fragment_merges",
        "Manifest indexing all 81 crystallographic 2-fragment A5 merge SDFs on Blind-400.",
    ),
    "results/poses/batch0_cofold_validation.json": (
        "07",
        "standalone_validate_batch0",
        "Post-cutoff Batch-0 (5 P4_3 2 2 crystals) co-fold validation produced by "
        "scripts/select_and_assemble.py --validate-batch0 and read by Stage-08 "
        "apply_hygiene_rules.",
    ),
    # Stage 08: Submission assembly archive and telemetry
    "results/releases/base_assembly.telemetry.json": (
        "08",
        "assemble_base",
        "Intermediate 400-target Stage-08 base assembly telemetry JSON "
        "(CORE v2.2 + Hybrid cascade).",
    ),
    "results/releases/submission.telemetry.json": (
        "08",
        "build_submission",
        "Canonical 400-target submission telemetry, 7 patches, and 4-way certification.",
    ),
    "results/releases/submission.zip": (
        "08",
        "build_submission",
        "Final 400-target certified OpenBind Blind Challenge 1 submission archive (S10).",
    ),
    # Stage 09: Certification and provenance audits
    "results/audit/MODEL_PROVENANCE.json": (
        "09",
        "manual_release_record",
        "Master release provenance manifest pinning weights, MSA digests, locks, and "
        "archives (curated Stage-09 audit record verified by tests).",
    ),
    "results/audit/submission_leaderboard.json": (
        "09",
        "manual_release_record",
        "Final Blind Challenge 1 Blind-400 standings and live Public-200 leaderboard metrics "
        "for submission.zip (curated Stage-09 evaluation record).",
    ),
    # Stage 10: Opt-in GATE-001 Stage-0 and soft pocket-prior audits
    "results/audit/stage0_verdict.json": (
        "10",
        "run_stage0_gate_audit",
        "Opt-in GATE-001 Stage-0 falsification verdict confirming NO-GO for rescoring.",
    ),
    "results/audit/pocket_prior_summary.json": (
        "10",
        "run_pocket_prior_audit",
        "Pre-cutoff soft Tyr161/Asp129 receptor-state prior CV and Blind-400 summary.",
    ),
    "results/audit/blind400_pocket_prior.parquet": (
        "10",
        "run_pocket_prior_audit",
        "Per-target soft Tyr161/Asp129 posterior probabilities across Blind-400.",
    ),
    "results/audit/bench142_gnina_oof_report.json": (
        "10",
        "extract_gnina_vina_loso_diagnostics",
        "Strict Murcko-scaffold OOF validation of post-hoc CPU GNINA+Vina diagnostic GLMs on "
        "ZIKV-Bench-142 (AUROC 0.902, zero leaderboard access; strictly diagnostic).",
    ),
    "results/audit/blind400_prospective_risk_triage.csv": (
        "10",
        "run_prospective_risk_triage_audit",
        "Pre-registered zero-leaderboard prospective failure-risk triage table across all 400 "
        "Blind-400 complexes (GNINA+Vina post-hoc diagnostic + 5,520-CIF Track-2 LOSO).",
    ),
    "results/audit/blind400_prospective_risk_manifest.json": (
        "10",
        "run_prospective_risk_triage_audit",
        "Cryptographic pre-registration manifest and summary for the Blind-400 prospective "
        "failure-risk triage audit (leaderboard_file_accessed=0; strictly diagnostic).",
    ),
    "data/processed/postmortem_per_target.parquet": (
        "10",
        "run_postmortem_analysis",
        "Post-mortem 400-target evaluation, error decomposition, stereo audit, pre-registered "
        "confidence/PI residuals, pocket-state match, and failure taxonomy.",
    ),
    "data/processed/postmortem_unblinded_crystals.parquet": (
        "10",
        "run_postmortem_analysis",
        "Coordinate-free post-mortem crystallographic quality, P4_3 2 2 lattice, symmetry-mate "
        "contact, bridging-water, and 7H2O-frame pocket plasticity table (400 crystals).",
    ),
    "data/processed/postmortem_confidence_calibration.parquet": (
        "10",
        "run_postmortem_analysis",
        "Post-mortem discrimination, calibration, Brier/BSS, ECE, and Murcko-bootstrap CI table "
        "across thresholds (1.5 A & 2.0 A), strata, and confidence predictors.",
    ),
    "data/processed/postmortem_risk_coverage.parquet": (
        "10",
        "run_postmortem_analysis",
        "Post-mortem selective-prediction risk-coverage curves, AURC, and excess E-AURC "
        "comparing prospective risk, co-fold confidence, GNINA/Vina, and chemical baselines.",
    ),
    "data/processed/postmortem_stratified_breakdown.parquet": (
        "10",
        "run_postmortem_analysis",
        "Post-mortem multi-dimensional accuracy, geometry, and calibration breakdown across "
        "tracks, engines, policies, chemistry, triage tiers, and crystal confounders.",
    ),
    "data/processed/postmortem_leaderboard.parquet": (
        "10",
        "run_postmortem_analysis",
        "Cleaned 56-entry final Blind-400 leaderboard with explicit SE columns, continuous-metric "
        "ranks, CLD equivalence, and deltas vs scient.ing.",
    ),
    "data/processed/postmortem_physics_vs_cofold.parquet": (
        "10",
        "run_postmortem_analysis",
        "Paired 400-target pure-physics (S5) vs. hybrid co-folding (S10) counterfactual table "
        "with direct pose-to-pose RMSD, induced-fit deltas, and 2x2 McNemar outcomes.",
    ),
    "data/processed/postmortem_cofold_pool_oracle.parquet": (
        "10",
        "run_postmortem_analysis",
        "Coordinate-free 5,560-pose raw dual-engine co-fold pool OST-parity evaluation table "
        "(278 unlocked targets x 20 poses) supporting oracle ceilings and causal E2 soak audits.",
    ),
    "data/processed/postmortem_surgical_patches.parquet": (
        "10",
        "run_postmortem_analysis",
        "Exact before/after post-mortem evaluation of the 7 Stage-08 surgical refinements "
        "(base_assembly.zip vs. submission.zip with 393 unchanged byte-identical targets).",
    ),
    "data/processed/postmortem_a5_merges.parquet": (
        "10",
        "run_postmortem_analysis",
        "Post-mortem oracle evaluation of all 81 hygiene-passing A5 two-fragment crystallographic "
        "merge SDFs scored against unblinded crystals, S5, and S10.",
    ),
    "data/processed/postmortem_interaction_recovery.parquet": (
        "10",
        "run_postmortem_analysis",
        "Native-frame 3D interaction, key ZIKV pharmacophore, and buried-SASA recovery table "
        "comparing S5 and S10 against all 400 unblinded crystals.",
    ),
    "results/audit/postmortem_summary.json": (
        "10",
        "run_postmortem_analysis",
        "Post-mortem master audit ledger pinning cryptographic anchors, official scorer parity, "
        "confidence calibration, pocket-prior validation, S5-vs-S10 counterfactual, 5,560-pose "
        "PB-27-certified co-fold pool oracle and causal E2 soak audit, exact +7 surgical-patch "
        "audit, 81-SDF A5 merge oracle, native 3D interaction recovery, and leaderboard summary.",
    ),
    "results/audit/cofold_pool_posebusters.json": (
        "10",
        "run_postmortem_analysis",
        "Coordinate-free PoseBusters v0.6.5 (redock, 27 non-RMSD checks) 5,560-pose audit ledger "
        "over all 278 unlocked dual-engine raw co-fold CIFs.",
    ),
    "results/audit/track1_physics_trunk_posebusters.json": (
        "10",
        "run_postmortem_analysis",
        "Coordinate-free PoseBusters v0.6.5 (redock, 27 non-RMSD checks) 400/400 audit ledger "
        "for frozen Track-1 physics trunk results/releases/track1_physics_trunk.zip.",
    ),
}

# Pinned large external companion release assets (Stages 07, 08).
RELEASE_ASSETS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        stage="07",
        rule="run_cofold_chunk",
        path=(
            "results/cofold_chunks/ob1_stage2_chunk00_analysis/"
            "ob1_stage2_chunk00_raw_cofold_outputs.tar.gz"
        ),
        storage_class="release_asset",
        sha256="db3766a15765c2dd11344b7c3926a77bee36f88dfbf02b61b9485e08f340dc2b",
        size_bytes=43151683,
        description=(
            "Dual-engine (Protenix-v1 + OpenFold3) raw co-fold CIF tarball for "
            "Chunk 00 (47 targets x 20 poses)."
        ),
    ),
    CheckpointSpec(
        stage="07",
        rule="run_cofold_chunk",
        path=(
            "results/cofold_chunks/ob1_stage2_chunk01_analysis/"
            "ob1_stage2_chunk01_raw_cofold_outputs.tar.gz"
        ),
        storage_class="release_asset",
        sha256="6fa79ea72ddfe0b64354139624166e8500e59e1119fb168f979e0210226b3b6d",
        size_bytes=43450290,
        description=(
            "Dual-engine (Protenix-v1 + OpenFold3) raw co-fold CIF tarball for "
            "Chunk 01 (47 targets x 20 poses)."
        ),
    ),
    CheckpointSpec(
        stage="07",
        rule="run_cofold_chunk",
        path=(
            "results/cofold_chunks/ob1_stage2_chunk02_analysis/"
            "ob1_stage2_chunk02_raw_cofold_outputs.tar.gz"
        ),
        storage_class="release_asset",
        sha256="ae4a5e419bff2de8933f7c972bd8ff96434572b6c23d768c71d27590ae732bbb",
        size_bytes=43577731,
        description=(
            "Dual-engine (Protenix-v1 + OpenFold3) raw co-fold CIF tarball for "
            "Chunk 02 (47 targets x 20 poses)."
        ),
    ),
    CheckpointSpec(
        stage="07",
        rule="run_cofold_chunk",
        path=(
            "results/cofold_chunks/ob1_stage2_chunk03_analysis/"
            "ob1_stage2_chunk03_raw_cofold_outputs.tar.gz"
        ),
        storage_class="release_asset",
        sha256="1d74b96596b4b0d26fae9b1420a98b83e5225b40d6fc1846abf1a2d79de67296",
        size_bytes=43577851,
        description=(
            "Dual-engine (Protenix-v1 + OpenFold3) raw co-fold CIF tarball for "
            "Chunk 03 (47 targets x 20 poses)."
        ),
    ),
    CheckpointSpec(
        stage="07",
        rule="run_cofold_chunk",
        path=(
            "results/cofold_chunks/ob1_stage2_chunk04_analysis/"
            "ob1_stage2_chunk04_raw_cofold_outputs.tar.gz"
        ),
        storage_class="release_asset",
        sha256="c1e2b767daf7c3d19fa6852a717aa4cb4eefbb701cc85a5688f69fa5e0d551ea",
        size_bytes=43402030,
        description=(
            "Dual-engine (Protenix-v1 + OpenFold3) raw co-fold CIF tarball for "
            "Chunk 04 (47 targets x 20 poses)."
        ),
    ),
    CheckpointSpec(
        stage="07",
        rule="run_cofold_chunk",
        path=(
            "results/cofold_chunks/ob1_stage2_chunk05_analysis/"
            "ob1_stage2_chunk05_raw_cofold_outputs.tar.gz"
        ),
        storage_class="release_asset",
        sha256="fca9582c903cae898c56cf09f841e4339a8f7874fbf2a5df02fe7c337ab6ab86",
        size_bytes=39649998,
        description=(
            "Dual-engine (Protenix-v1 + OpenFold3) raw co-fold CIF tarball for "
            "Chunk 05 (43 targets x 20 poses)."
        ),
    ),
    CheckpointSpec(
        stage="08",
        rule="assemble_base",
        path="results/releases/base_assembly.zip",
        storage_class="release_asset",
        sha256="2eeebd3e9144550c325564008370b1c067013c27962b3028dacce31f55ce3dd4",
        size_bytes=11904652,
        description=(
            "Intermediate 400-target Stage-08 base assembly archive (CORE v2.2 + Hybrid cascade)."
        ),
    ),
)

# Reproducible artifacts generated locally on demand (never tracked in Git).
GENERATED_ON_DEMAND: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        stage="01",
        rule="fetch_provsnap_dataset",
        path="data/raw/openbind1_inputs/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Provsnap-materialized RCSB ZIKV mmCIF/SF-mmCIF structures and "
            "Blind-400 CSV (711 files)."
        ),
    ),
    CheckpointSpec(
        stage="01",
        rule="fetch_provsnap_dataset",
        path="data/raw/flavivirus_homolog_holo/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Provsnap-materialized flavivirus protease structural homolog mmCIFs (28 files)."
        ),
    ),
    CheckpointSpec(
        stage="01",
        rule="fetch_provsnap_dataset",
        path="data/raw/zikv_ccd/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Provsnap-materialized RCSB Chemical Component Dictionary definitions (216 files)."
        ),
    ),
    CheckpointSpec(
        stage="01",
        rule="verify_provenance",
        path="logs/01_provenance_verified.ok",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description="Stage-01 lockfile, raw export, and offline 195-aa MSA verification sentinel.",
    ),
    CheckpointSpec(
        stage="02",
        rule="export_molstar_{ensembles,pocket_features,density,channels}",
        path="results/molstar/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Styled Mol* (.mvsx) scenes, trimmed CCP4 density maps, solvent channels, "
            "and manifests from all 4 Stage-02 export_molstar_* rules (~19 MB; "
            "solvent_channels_summary.json is git_tracked)."
        ),
    ),
    CheckpointSpec(
        stage="03",
        rule="categorize_mmcifs",
        path=(
            "data/holo_library/mmcif_categorized/"
            "{apo,holo_*,non_protease,homologs_flavivirus}/**/*.cif.gz"
        ),
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Categorized gzipped mmCIF symlink mirror (243 entries in CATALOG.csv, "
            "31.96 MB target footprint; CATALOG.csv is git_tracked)."
        ),
    ),
    CheckpointSpec(
        stage="03",
        rule="standardize_receptors",
        path="data/holo_library/receptors_154/*.pdb (remaining 144)",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Remaining 144 standardized P4_3 2 2 receptors beyond the 10 git-tracked "
            "medoid/Track-1 PDBs (17.25 MB)."
        ),
    ),
    CheckpointSpec(
        stage="03",
        rule="build_benchmark_142",
        path="data/benchmark_142/{native_complexes,native_ligands,splits.json}",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Extracted native ZIKV-Bench-142 complex PDBs, native ligand SDFs, and base "
            "splits.json."
        ),
    ),
    CheckpointSpec(
        stage="05",
        rule="prepare_protomers",
        path="data/holo_library/receptors_prot_ph48/*.pdb",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description="Full 154 OpenMM pH 4.8 protonated Track-B receptor PDBs (35.99 MB).",
    ),
    CheckpointSpec(
        stage="05",
        rule="build_soak_shells",
        path="data/holo_library/receptors_soak_ph48/*.pdb (remaining 147)",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Remaining 147 pH 4.8 crystal-soak shell PDBs beyond the 7 git-tracked "
            "medoids+ref (39.38 MB)."
        ),
    ),
    CheckpointSpec(
        stage="06",
        rule="build_track1_physics_trunk",
        path="data/interim/track1_physics/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Intermediate Track-1 GFN2-xTB+ALPB cutout and physics optimization scratch directory."
        ),
    ),
    CheckpointSpec(
        stage="06",
        rule="build_track1_physics_trunk",
        path="results/releases/track1_physics_trunk.telemetry.json",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description="Track-1 pure-physics build telemetry JSON emitted under mode=full_gpu.",
    ),
    CheckpointSpec(
        stage="06",
        rule="verify_track1_physics_trunk",
        path="logs/06_physics_trunk_verified.ok",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description="Stage-06 Track-1 physics trunk SHA-256 verification sentinel.",
    ),
    CheckpointSpec(
        stage="07",
        rule="run_cofold_chunk",
        path=(
            "results/cofold_chunks/ob1_stage2_chunk0{0..5}_analysis/"
            "{exported_pdbs/**,stage2_poses.csv,gpu_sys_metrics.jsonl}"
        ),
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Optional Colab-side exported PDBs and GPU runtime logs "
            "(never read by Stage-08 replay)."
        ),
    ),
    CheckpointSpec(
        stage="07",
        rule="verify_cofold_chunks",
        path="logs/07_cofold_chunks_verified.ok",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Stage-07 6-chunk dual-engine raw co-fold tarball SHA-256 verification sentinel."
        ),
    ),
    CheckpointSpec(
        stage="08",
        rule="apply_hygiene_rules",
        path="results/releases/hygiene_stage/hygiene_rules_ab.zip",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Intermediate Stage-08 hygiene Rules (a)+(b) archive regenerated during replay."
        ),
    ),
    CheckpointSpec(
        stage="08",
        rule="apply_hygiene_rules",
        path="results/releases/hygiene_stage/hygiene_rules_ab_summary.json",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Stage-08 hygiene Rules (a)+(b) diagnostic and Batch-0 regression summary JSON."
        ),
    ),
    CheckpointSpec(
        stage="09",
        rule="verification_gate",
        path="logs/09_verification_passed.ok",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description="Stage-09 archive certification, pytest suite, and static checks sentinel.",
    ),
    CheckpointSpec(
        stage="10",
        rule="run_stage0_gate_audit",
        path="results/releases/S8.zip",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Optional local Stage-10 GATE-001 historical baseline archive "
            "(not required for S10 replay)."
        ),
    ),
    CheckpointSpec(
        stage="10",
        rule="run_stage0_gate_audit",
        path="data/validation/unseen17/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Optional local post-cutoff Unseen-17 validation cache for Stage-10 GATE-001 runs."
        ),
    ),
    CheckpointSpec(
        stage="10",
        rule="extract_gnina_vina_loso_diagnostics",
        path="results/audit/risk_triage_cache/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Intermediate post-hoc GNINA+Vina feature Parquets, JSONL resume caches, and "
            "5,520-CIF Track-2 LOSO diagnostic cache (strictly diagnostic, never candidate poses)."
        ),
    ),
    CheckpointSpec(
        stage="10",
        rule="run_postmortem_analysis",
        path="data/raw/structure-dataset-unblinded/**",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Externally supplied local gitignored 400-crystal unblinded experimental XChem "
            "P4_3 2 2 reference PDBs (read-only opt-in Stage-10 post-mortem input; never "
            "committed and not regenerated by mode=full_gpu)."
        ),
    ),
    CheckpointSpec(
        stage="10",
        rule="run_postmortem_analysis",
        path="data/raw/structure_leaderboard*.csv",
        storage_class="generated_on_demand",
        sha256=None,
        size_bytes=None,
        description=(
            "Externally supplied local gitignored full 56-entry Blind-400 leaderboard CSV "
            "(read-only opt-in Stage-10 post-mortem input; never committed and not "
            "regenerated by mode=full_gpu)."
        ),
    ),
)

_CHUNK_FILE_DESCRIPTIONS: dict[str, str] = {
    "openfold3_runner.yml": "OpenFold3 runner YAML configuration for co-fold chunk {chunk}.",
    "stage2_manifest.json": "SHA-256-pinned dual-engine co-fold chunk {chunk} execution manifest.",
    "stage2_targets_summary.csv": "Per-target dual-engine co-fold summary table for chunk {chunk}.",
    "env_manifest.json": "SHA-256-pinned Colab runtime environment manifest for chunk {chunk}.",
    "preflight_report.json": (
        "SHA-256-pinned GPU/MSA preflight verification report for chunk {chunk}."
    ),
    "step_timings.json": "Per-step wall-clock execution timings JSON for chunk {chunk}.",
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file (following symlinks)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_included_checkpoint(rel_path: str) -> bool:
    """Return True if ``rel_path`` under data/ or results/ belongs in git_tracked manifest."""
    path = Path(rel_path)
    if not path.parts or path.parts[0] not in GIT_TRACKED_ROOTS:
        return False
    if path.name in EXCLUDED_FILENAMES:
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return rel_path not in EXCLUDED_PATHS


def classify_tracked_checkpoint(rel_path: str) -> tuple[str, str, str]:
    """Return ``(stage, rule, description)`` for a concrete tracked checkpoint path.

    Raises:
        KeyError: If ``rel_path`` does not match any canonical Stage 01-10 checkpoint family.
    """
    if rel_path in EXACT_TRACKED_META:
        return EXACT_TRACKED_META[rel_path]

    p = Path(rel_path)
    parts = p.parts

    # Stage 03 bulk families
    if parts[:3] == ("data", "holo_library", "aligned_s1_ligands") and p.suffix == ".sdf":
        return (
            "03",
            "build_holo_library",
            f"7H2O-aligned clean S1 orthosteric holo ligand template ({p.stem}).",
        )
    if parts[:3] == ("data", "holo_library", "receptors") and p.suffix == ".pdb":
        return (
            "03",
            "build_holo_library",
            f"5-state P4_3 2 2 reference holo receptor PDB ({p.stem}).",
        )
    if parts[:3] == ("data", "holo_library", "receptors_154") and p.suffix == ".pdb":
        return (
            "03",
            "standardize_receptors",
            f"Selectively git-tracked standardized 195-aa P4_3 2 2 receptor PDB ({p.stem}).",
        )
    if parts[:3] == ("data", "benchmark_142", "ost_parity") and p.name.endswith("_ost.json"):
        target = p.name.removesuffix("_ost.json")
        return (
            "03",
            "standalone_prepare_msa_and_ost",
            f"Reference OpenStructure 2.12.0 ligand parity output JSON ({target}; "
            "generated by standalone scripts/prepare_msa_and_ost.py).",
        )

    # Stage 05 bulk family (7 selectively tracked pH 4.8 soak shells)
    if parts[:3] == ("data", "holo_library", "receptors_soak_ph48") and p.suffix == ".pdb":
        return (
            "05",
            "build_soak_shells",
            f"Selectively git-tracked OpenMM pH 4.8 crystal-soak receptor shell PDB ({p.stem}).",
        )

    # Stage 07 bulk families (cofold chunk manifests/inputs/telemetry + A5 merge SDFs)
    if (
        len(parts) >= 4
        and parts[:2] == ("results", "cofold_chunks")
        and parts[2].startswith("ob1_stage2_chunk")
        and parts[2].endswith("_analysis")
    ):
        chunk = parts[2].removeprefix("ob1_stage2_chunk").removesuffix("_analysis")
        if p.name in _CHUNK_FILE_DESCRIPTIONS:
            return (
                "07",
                "run_cofold_chunk",
                _CHUNK_FILE_DESCRIPTIONS[p.name].format(chunk=chunk),
            )
        if len(parts) == 5 and parts[3] == "chunk_inputs" and p.suffix == ".json":
            return (
                "07",
                "run_cofold_chunk",
                f"Dual-engine co-fold input specification JSON ({p.name}) for chunk {chunk}.",
            )
    if parts[:3] == ("results", "poses", "a5_merges_blind400") and p.name.endswith("_a5.sdf"):
        target = p.name.removesuffix("_a5.sdf")
        return (
            "07",
            "build_fragment_merges",
            f"2-fragment crystallographic A5 tie-breaker merge candidate SDF ({target}).",
        )

    msg = f"Unclassified checkpoint file under data/ or results/: {rel_path}"
    raise KeyError(msg)


def _git_ls_files(repo_root: Path, extra_args: list[str]) -> list[str] | None:
    """Run ``git ls-files`` inside ``repo_root``; return None if not a git worktree."""
    try:
        out = subprocess.check_output(
            ["git", "ls-files", *extra_args, *GIT_TRACKED_ROOTS],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line.strip() for line in out.splitlines() if line.strip()]


def _git_check_ignored(repo_root: Path, rel_paths: list[str]) -> set[str]:
    """Return subset of ``rel_paths`` matched by gitignore rules (empty outside git repos)."""
    if not rel_paths:
        return set()
    proc = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=repo_root,
        input="\n".join(rel_paths) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        return set()
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def discover_tracked_checkpoint_paths(
    repo_root: Path,
    *,
    include_untracked: bool = True,
) -> list[str]:
    """Discover all concrete checkpoint files under data/ and results/."""
    cached = _git_ls_files(repo_root, [])
    if cached is not None:
        raw_paths = set(cached)
        if include_untracked:
            others = _git_ls_files(repo_root, ["--others", "--exclude-standard"]) or []
            raw_paths.update(others)
        return [
            p for p in sorted(raw_paths) if is_included_checkpoint(p) and (repo_root / p).is_file()
        ]

    # Fallback for source tarballs without .git metadata.
    found: list[str] = []
    for root_name in GIT_TRACKED_ROOTS:
        root_dir = repo_root / root_name
        if not root_dir.exists():
            continue
        for fpath in sorted(root_dir.rglob("*")):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(repo_root).as_posix()
            if is_included_checkpoint(rel):
                found.append(rel)
    return sorted(found)


def build_manifest(
    repo_root: Path,
    *,
    tracked_paths: list[str] | None = None,
    include_untracked: bool = True,
) -> dict[str, Any]:
    """Build canonical Stage 01-10 checkpoint manifest dictionary."""
    repo_root = repo_root.resolve()
    rel_paths = (
        sorted(tracked_paths)
        if tracked_paths is not None
        else discover_tracked_checkpoint_paths(repo_root, include_untracked=include_untracked)
    )

    entries: list[CheckpointSpec] = []
    for rel in rel_paths:
        stage, rule, description = classify_tracked_checkpoint(rel)
        full_path = repo_root / rel
        if not full_path.is_file():
            msg = f"Expected checkpoint file missing on disk: {rel}"
            raise FileNotFoundError(msg)
        entries.append(
            CheckpointSpec(
                stage=stage,
                rule=rule,
                path=rel,
                storage_class="git_tracked",
                sha256=sha256_file(full_path),
                size_bytes=int(full_path.stat().st_size),
                description=description,
            )
        )

    entries.extend(RELEASE_ASSETS)
    entries.extend(GENERATED_ON_DEMAND)

    entries.sort(key=lambda e: (e.stage, STORAGE_CLASS_ORDER[e.storage_class], e.path))

    seen_paths: set[str] = set()
    for entry in entries:
        if entry.path in seen_paths:
            msg = f"Duplicate checkpoint path in manifest: {entry.path}"
            raise ValueError(msg)
        seen_paths.add(entry.path)

    counts_by_storage_class = {
        cls: sum(1 for e in entries if e.storage_class == cls)
        for cls in ("git_tracked", "release_asset", "generated_on_demand")
    }
    stage_counter = Counter(e.stage for e in entries)
    counts_by_stage = {stg: int(stage_counter.get(stg, 0)) for stg in STAGE_IDS}

    git_tracked_bytes = sum(
        int(e.size_bytes)
        for e in entries
        if e.storage_class == "git_tracked" and e.size_bytes is not None
    )
    release_asset_bytes = sum(
        int(e.size_bytes)
        for e in entries
        if e.storage_class == "release_asset" and e.size_bytes is not None
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "repo": REPO_NAME,
        "inclusion_policy": {
            "git_tracked_roots": list(GIT_TRACKED_ROOTS),
            "excluded_filenames": sorted(EXCLUDED_FILENAMES),
            "excluded_suffixes": sorted(EXCLUDED_SUFFIXES),
            "excluded_paths": sorted(EXCLUDED_PATHS),
        },
        "summary": {
            "total_entries": len(entries),
            "counts_by_storage_class": counts_by_storage_class,
            "counts_by_stage": counts_by_stage,
            "git_tracked_total_bytes": git_tracked_bytes,
            "release_asset_total_bytes": release_asset_bytes,
        },
        "checkpoints": [e.to_dict() for e in entries],
    }


def render_manifest_json(manifest: dict[str, Any]) -> str:
    """Serialize manifest dictionary deterministically with trailing newline."""
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def check_manifest(repo_root: Path, manifest_path: Path) -> list[str]:
    """Verify an existing checkpoint manifest against files on disk and git tracking.

    Returns:
        List of human-readable error strings (empty list means 100% pass).
    """
    repo_root = repo_root.resolve()
    errors: list[str] = []

    if not manifest_path.is_file():
        return [f"Missing checkpoint manifest: {manifest_path}"]

    raw_text = manifest_path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON in {manifest_path}: {exc}"]

    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version: {data.get('schema_version')!r} != {SCHEMA_VERSION!r}"
        )
    if data.get("repo") != REPO_NAME:
        errors.append(f"Unexpected repo: {data.get('repo')!r} != {REPO_NAME!r}")

    checkpoints = data.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        errors.append("Manifest 'checkpoints' must be a non-empty list.")
        return errors

    tracked_manifest_paths: list[str] = []
    seen_paths: set[str] = set()

    for idx, entry in enumerate(checkpoints):
        if not isinstance(entry, dict):
            errors.append(f"Entry #{idx} is not an object.")
            continue
        path_val = entry.get("path")
        stage = entry.get("stage")
        rule = entry.get("rule")
        storage_class = entry.get("storage_class")
        sha_val = entry.get("sha256")
        size_val = entry.get("bytes")
        desc = entry.get("description")

        if not isinstance(path_val, str) or not path_val:
            errors.append(f"Entry #{idx} has invalid path: {path_val!r}")
            continue
        if path_val in seen_paths:
            errors.append(f"Duplicate checkpoint path: {path_val}")
        seen_paths.add(path_val)

        if stage not in STAGE_IDS:
            errors.append(f"{path_val}: invalid stage {stage!r}")
        if not isinstance(rule, str) or not rule:
            errors.append(f"{path_val}: empty rule")
        if not isinstance(desc, str) or not desc:
            errors.append(f"{path_val}: empty description")

        if storage_class == "git_tracked":
            tracked_manifest_paths.append(path_val)
            full_path = repo_root / path_val
            if not full_path.is_file():
                errors.append(f"git_tracked file missing on disk: {path_val}")
                continue
            actual_size = int(full_path.stat().st_size)
            actual_sha = sha256_file(full_path)
            if size_val != actual_size:
                errors.append(
                    f"{path_val}: byte size mismatch (manifest={size_val}, disk={actual_size})"
                )
            if sha_val != actual_sha:
                errors.append(
                    f"{path_val}: SHA-256 mismatch (manifest={sha_val}, disk={actual_sha})"
                )
        elif storage_class == "release_asset":
            if not isinstance(sha_val, str) or not SHA256_RE.match(sha_val):
                errors.append(f"{path_val}: invalid release_asset sha256 {sha_val!r}")
            if not isinstance(size_val, int) or size_val <= 0:
                errors.append(f"{path_val}: invalid release_asset bytes {size_val!r}")
            full_path = repo_root / path_val
            if full_path.is_file():
                actual_size = int(full_path.stat().st_size)
                actual_sha = sha256_file(full_path)
                if size_val != actual_size:
                    errors.append(
                        f"{path_val}: local release_asset size mismatch "
                        f"(manifest={size_val}, disk={actual_size})"
                    )
                if sha_val != actual_sha:
                    errors.append(
                        f"{path_val}: local release_asset SHA-256 mismatch "
                        f"(manifest={sha_val}, disk={actual_sha})"
                    )
        elif storage_class == "generated_on_demand":
            if sha_val is not None or size_val is not None:
                errors.append(
                    f"{path_val}: generated_on_demand must have sha256=null and bytes=null"
                )
        else:
            errors.append(f"{path_val}: unknown storage_class {storage_class!r}")

    # Verify zero gitignored git_tracked entries and zero omitted git-tracked files.
    ignored = _git_check_ignored(repo_root, tracked_manifest_paths)
    for ig_path in sorted(ignored):
        errors.append(f"git_tracked manifest entry is matched by .gitignore: {ig_path}")

    cached_git_files = _git_ls_files(repo_root, [])
    if cached_git_files is not None:
        tracked_set = set(tracked_manifest_paths)
        for rel in cached_git_files:
            if is_included_checkpoint(rel) and rel not in tracked_set:
                errors.append(f"Git-tracked checkpoint missing from manifest: {rel}")

    # Verify deterministic byte-exact parity against freshly rebuilt manifest.
    if not errors:
        rebuilt = build_manifest(repo_root, tracked_paths=tracked_manifest_paths)
        if render_manifest_json(rebuilt) != raw_text:
            errors.append(
                f"{manifest_path} is out of date with build_checkpoint_manifest.py; "
                "re-run without --check to regenerate."
            )

    return errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_REL,
        help="Manifest output path relative to --repo-root (or absolute path).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing manifest against disk, gitignore rules, and pinned release assets.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building or verifying the checkpoint manifest."""
    args = parse_args(argv)
    repo_root: Path = args.repo_root.resolve()
    manifest_path = args.output if args.output.is_absolute() else (repo_root / args.output)

    if args.check:
        errors = check_manifest(repo_root, manifest_path)
        if errors:
            for err in errors:
                print(f"[ERROR] {err}", file=sys.stderr)
            print(
                f"Checkpoint manifest check FAILED with {len(errors)} error(s).",
                file=sys.stderr,
            )
            return 1
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = data["summary"]
        print(
            "Checkpoint manifest check PASSED: "
            f"{summary['total_entries']} entries "
            f"(git_tracked={summary['counts_by_storage_class']['git_tracked']}, "
            f"release_asset={summary['counts_by_storage_class']['release_asset']}, "
            f"generated_on_demand={summary['counts_by_storage_class']['generated_on_demand']})."
        )
        return 0

    manifest = build_manifest(repo_root, include_untracked=True)
    rendered = render_manifest_json(manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(rendered, encoding="utf-8")
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
