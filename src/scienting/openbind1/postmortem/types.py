# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Domain contracts, physical constants, and record schemas for Blind Challenge 1 post-mortem."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION: str = "1.0.0"

# Official OpenBind Blind Challenge 1 and prospective risk-triage success thresholds.
OFFICIAL_BISY_MAX_A: float = 1.5
OFFICIAL_LDDT_PLI_MIN: float = 0.80
TRIAGE_BISY_MAX_A: float = 2.0
TRIAGE_LDDT_PLI_MIN: float = 0.80

# Crystallographic contact and solvent-bridge geometric cutoffs (Angstrom).
SYMMATE_CONTACT_CUTOFF_A: float = 4.0
SYMMATE_TIGHT_CUTOFF_A: float = 3.0
SYMMATE_SEARCH_RADIUS_A: float = 12.0
BRIDGING_WATER_CUTOFF_A: float = 3.5
CONTACT_CUTOFF_A: float = 4.0
SUBPOCKET_CONTACT_CUTOFF_A: float = 4.5
CHIRAL_FALLBACK_PENALTY_RMSD_A: float = 20.0

# Canonical ZIKV NS2B-NS3 loop residue sequences (7H2O numbering).
LOOP157_159_RESSEQS: tuple[int, ...] = (157, 158, 159)

# Frozen Track-1 pure-physics trunk and Stage-08 base assembly SHA-256 anchors.
EXPECTED_TRACK1_PHYSICS_SHA256: str = (
    "a9272c59fc0bb54034c201cce89ab10164e9078b1df08ebd0445dbc923a2f16f"
)
EXPECTED_BASE_ASSEMBLY_SHA256: str = (
    "2eeebd3e9144550c325564008370b1c067013c27962b3028dacce31f55ce3dd4"
)

# Deterministic resampling defaults for post-mortem statistical inference.
DEFAULT_BOOTSTRAP_REPLICATES: int = 1000
DEFAULT_PERMUTATION_REPLICATES: int = 1000
DEFAULT_RANDOM_SEED: int = 20261218


class PostmortemError(RuntimeError):
    """Raised when a post-mortem evaluation or crystal characterization invariant is violated."""


@dataclass(frozen=True, slots=True)
class PostmortemConfig:
    """Explicit input/output configuration for OpenBind Blind Challenge 1 post-mortem analysis.

    Attributes:
        unblinded_dir: Directory containing the 400 unblinded reference PDB structures.
        leaderboard_csv: Full challenge leaderboard CSV with per-team metrics and CLD groups.
        submission_zip: Archive containing the 400 submitted protein-ligand complex PDBs.
        track1_physics_zip: Frozen 400-target Track-1 pure-physics trunk archive (``S5``).
        track1_physics_pb27_json: Coordinate-free PoseBusters v0.6.5 PB-27 audit ledger for ``S5``.
        submission_telemetry_json: Per-target assembly and selection telemetry JSON.
        risk_triage_csv: Prospective risk-triage predictions CSV (``P_hat_fail``, tiers).
        risk_manifest_json: Prospective risk-triage manifest JSON.
        pocket_prior_parquet: Pre-submission ligand-conditioned pocket prior Parquet table.
        blind_triage_csv: Blind-400 triage metadata CSV (tracks, scaffolds, Tanimoto).
        starting_map_csv: Blind-400 starting holo template mapping CSV.
        ligand_prep_csv: Blind-400 ligand preparation telemetry CSV.
        blind_physicochem_parquet: Blind-400 physicochemical descriptor Parquet table.
        protomer_pairs_json: Dual-protomer tracking manifest JSON.
        ring_nh_tautomers_json: Ring-NH tautomer audit manifest JSON.
        a5_manifest_json: A5 surgical merge manifest JSON.
        ref_7h2o_pdb: Canonical ``7H2O`` reference receptor PDB in the standard frame.
        submission_leaderboard_json: Recorded Public-200 submission leaderboard snapshot JSON.
        processed_dir: Output directory for generated ``postmortem_*.parquet`` tables.
        out_summary_json: Output path for the compact post-mortem summary JSON.
        workers: Number of worker processes for parallel per-target evaluation.
        n_boot: Number of Murcko-cluster bootstrap replicates.
        n_perm: Number of Phipson-Smyth permutation replicates.
        seed: Deterministic random seed for bootstrap and permutation inference.
    """

    unblinded_dir: Path = Path("data/raw/structure-dataset-unblinded")
    leaderboard_csv: Path = Path("data/raw/structure_leaderboard_rpahli8m.csv")
    submission_zip: Path = Path("results/releases/submission.zip")
    track1_physics_zip: Path = Path("results/releases/track1_physics_trunk.zip")
    track1_physics_pb27_json: Path = Path("results/audit/track1_physics_trunk_posebusters.json")
    cofold_pool_pb27_json: Path = Path("results/audit/cofold_pool_posebusters.json")
    submission_telemetry_json: Path = Path("results/releases/submission.telemetry.json")
    base_assembly_telemetry_json: Path = Path("results/releases/base_assembly.telemetry.json")
    risk_triage_csv: Path = Path("results/audit/blind400_prospective_risk_triage.csv")
    risk_manifest_json: Path = Path("results/audit/blind400_prospective_risk_manifest.json")
    pocket_prior_parquet: Path = Path("results/audit/blind400_pocket_prior.parquet")
    blind_triage_csv: Path = Path("data/triage/blind400_triage.csv")
    starting_map_csv: Path = Path("data/triage/blind400_starting_structure_map.csv")
    ligand_prep_csv: Path = Path("data/triage/ligand_prep_telemetry.csv")
    blind_physicochem_parquet: Path = Path("data/processed/blind400_physicochemical.parquet")
    protomer_pairs_json: Path = Path("data/triage/protomer_pairs_175.json")
    ring_nh_tautomers_json: Path = Path("data/triage/ring_nh_tautomers_blind400.json")
    a5_manifest_json: Path = Path(
        "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json"
    )
    ref_7h2o_pdb: Path = Path("data/holo_library/ref_7h2o_canonical.pdb")
    receptors_154_dir: Path = Path("data/holo_library/receptors_154")
    submission_leaderboard_json: Path = Path("results/audit/submission_leaderboard.json")
    cofold_chunks_dir: Path | None = Path("results/cofold_chunks")
    cofold_sha256sums: Path = Path("results/cofold_chunks/SHA256SUMS.txt")
    base_assembly_zip: Path | None = Path("results/releases/base_assembly.zip")
    require_release_assets: bool = False
    processed_dir: Path = Path("data/processed")
    out_summary_json: Path = Path("results/audit/postmortem_summary.json")
    workers: int = 8
    n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES
    n_perm: int = DEFAULT_PERMUTATION_REPLICATES
    seed: int = DEFAULT_RANDOM_SEED


@dataclass(frozen=True, slots=True)
class TargetEvalRecord:
    """Per-target structural accuracy, stereochemical parity, and error decomposition record.

    Notes:
        Contains scalar metrics and categorical summaries only; stores zero raw 3D coordinates
        and zero filesystem paths.
    """

    target_id: str
    bisy_rmsd_a: float
    lddt_pli: float
    lddt_lp: float
    bisy_rmsd_chiral_a: float
    lddt_pli_chiral: float
    used_nonchiral_fallback: bool
    n_chiral_matches: int
    n_nonchiral_matches: int
    crystal_matches_input_stereo: bool
    crystal_stereo_mismatch_type: str
    input_cip_str: str
    pred_cip_str: str
    crystal_cip_str: str
    lig_centroid_shift_a: float
    lig_internal_rmsd_a: float
    lig_rotational_component_a: float
    pred_pocket_ca_rmsd_a: float
    pred_pocket_heavy_rmsd_a: float
    pred_tyr161_oh_err_a: float | None
    pred_asp129_od_err_a: float | None
    pred_loop157_159_ca_rmsd_a: float | None
    sub_quadrant: str
    sub_tyr161_oh_shift_a: float | None
    sub_tyr161_state: str
    sub_asp129_chi1_deg: float | None
    sub_asp129_rotamer: str


@dataclass(frozen=True, slots=True)
class UnblindedCrystalRecord:
    """Per-target crystallographic quality, pocket plasticity, and subpocket occupancy record.

    Notes:
        Contains scalar crystallographic metrics and categorical labels only; stores zero raw
        3D coordinates and zero private/filesystem path strings from PDB headers.
    """

    target_id: str
    space_group: str
    is_p4322: bool
    resolution_angstrom: float | None
    r_work: float | None
    r_free: float | None
    r_gap: float | None
    cell_a_a: float
    cell_b_a: float
    cell_c_a: float
    cell_volume_a3: float
    lig_heavy_atoms: int
    lig_mean_occupancy: float
    lig_min_occupancy: float
    lig_has_altloc: bool
    lig_mean_b_a2: float
    pocket_mean_b_a2: float | None
    lig_b_ratio: float | None
    water_count: int
    has_modeled_dmso: bool
    n_dmso: int
    cosolvents_csv: str
    exp_min_symmate_dist_a: float | None
    exp_has_symmate_contact_lt_4a: bool
    exp_has_symmate_contact_lt_3a: bool
    exp_n_symmate_atoms_lt_4a: int
    exp_ca_rmsd_to_7h2o_a: float
    exp_pocket_ca_rmsd_to_7h2o_a: float | None
    exp_pocket_heavy_rmsd_to_7h2o_a: float | None
    exp_tyr161_oh_shift_a: float | None
    exp_tyr161_chi1_deg: float | None
    exp_tyr161_state: str
    exp_asp129_chi1_deg: float | None
    exp_asp129_rotamer: str
    exp_quadrant: str
    exp_loop157_159_ca_shift_a: float | None
    exp_d_ser135_his51_a: float | None
    exp_d_asp129_tyr161_a: float | None
    exp_d_asp75_gly82_ca_a: float | None
    exp_lig_min_d_s1_quartet_a: float
    exp_lig_min_d_his51_a: float | None
    exp_lig_min_d_asp129_a: float | None
    exp_lig_min_d_tyr161_a: float | None
    exp_lig_min_d_ser135_a: float | None
    exp_lig_min_d_ns2b_a: float | None
    exp_lig_dist_to_7h2o_ortho_centroid_a: float
    exp_n_contact_residues_4a: int
    exp_contacts_tyr161: bool
    exp_contacts_asp129: bool
    exp_contacts_catalytic_triad: bool
    exp_contacts_ns2b: bool
    exp_contacts_s2_pocket: bool
    exp_n_bridging_waters_3p5a: int
    exp_subpocket_class: str
