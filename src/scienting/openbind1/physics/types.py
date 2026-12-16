# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Domain types, physical constants, and error taxonomy for Track-1 pure physics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

# ---------------------------------------------------------------------------
# Physical & Thermodynamic Constants (with explicit units)
# ---------------------------------------------------------------------------
HARTREE_TO_KCAL: float = 627.5094740631
BOHR_TO_ANG: float = 0.529177210903
KCAL_A2_TO_EH_BOHR2: float = (BOHR_TO_ANG * BOHR_TO_ANG) / HARTREE_TO_KCAL
COULOMB_KCAL_ANG_E2: float = 332.063713
KB_KCAL_PER_MOL_K: float = 0.001987204259
KT_KCAL_298K: float = KB_KCAL_PER_MOL_K * 298.15
AMBER_PRMTOP_CHARGE_SCALE: float = 18.2223  # sqrt(332.0522173)

# Canonical 29HN P 4_3 2 2 orthosteric pocket coordinates (Angstrom)
BOX1_CENTER_29HN_ANG: tuple[float, float, float] = (10.84, 18.24, 17.02)
W03_COORD_29HN_ANG: tuple[float, float, float] = (14.82, 21.79, 10.80)
W07_COORD_29HN_ANG: tuple[float, float, float] = (9.17, 19.34, 5.63)
DEFAULT_W03_W07_COORDS_ANG: tuple[tuple[float, float, float], ...] = (
    W03_COORD_29HN_ANG,
    W07_COORD_29HN_ANG,
)

# Canonical 195-aa receptor residue bounds (NS2B Chain A, NS3 Chain B)
CANONICAL_CHAIN_A_BOUNDS: tuple[int, int] = (50, 88)
CANONICAL_CHAIN_B_BOUNDS: tuple[int, int] = (16, 171)
CANONICAL_RECEPTOR_HEAVY_ATOMS: int = 1476
MIN_CLEAN_RECEPTOR_HEAVY_ATOMS: int = CANONICAL_RECEPTOR_HEAVY_ATOMS

# Dual NS3:Tyr161 microstate prior (7H1T major vs 7I9N minor; -kT ln(46/132) = +0.63 kcal/mol)
TYR161_MAJOR_PDB_ID: str = "7H1T"
TYR161_MINOR_PDB_ID: str = "7I9N"
TYR161_MAJOR_PRIOR_KCAL: float = 0.00
TYR161_MINOR_PRIOR_KCAL: float = 0.63

# Four outlier crystal receptors permanently banned across all stages (see Stage-2 README)
BANNED_RECEPTOR_PDB_IDS: frozenset[str] = frozenset({"7IAD", "7H22", "7I9Q", "7I9O"})

# First-shell polar residues allowed to relax during tethered cQM-Relax
FIRST_SHELL_POLAR_RESIDUES: frozenset[tuple[str, int]] = frozenset(
    {
        ("A", 83),
        ("B", 51),
        ("B", 129),
        ("B", 135),
        ("B", 152),
        ("B", 161),
    }
)

# Physical thresholds & cutoffs (Angstrom / kcal/mol)
MIN_SYM_CLEARANCE_ANG: float = 2.35
DEFAULT_CUTOUT_RADIUS_ANG: float = 5.5
DEFAULT_OUTER_SYM_CUTOFF_ANG: float = 8.0
DEFAULT_WATER_CLASH_CUTOFF_ANG: float = 2.15
DEFAULT_BOUNDARY_CAP_CUTOFF_ANG: float = 2.20
DEFAULT_EMBEDDING_EPS: float = 10.0
DEFAULT_FULL_PROTEIN_GB_EPS_IN: float = 4.0
DEFAULT_MCS_TETHER_K_KCAL_A2: float = 15.0
DEFAULT_SIDECHAIN_TETHER_K_KCAL_A2: float = 25.0
DEFAULT_MAX_MCS_DRIFT_ANG: float = 0.50
DEFAULT_CQM_RELAX_MAXCYCLE: int = 35
DEFAULT_CQM_HIGH_COV_MIN_HA: int = 18
DEFAULT_CQM_HIGH_COV_MIN_COV: float = 0.80
DEFAULT_EDENSITY_COV_CUTOFF: float = 0.80
DEFAULT_EDENSITY_WEIGHT: float = 0.50

# Bondi van der Waals radii (Angstrom) by atomic number
BONDI_RADII_BY_Z: dict[int, float] = {
    1: 1.20,
    5: 1.92,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    14: 2.10,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    34: 1.90,
    35: 1.85,
    53: 1.98,
}

# OBC2 (igb=5) screening parameters by atomic number
OBC2_SCREEN_BY_Z: dict[int, float] = {
    1: 0.85,
    5: 0.80,
    6: 0.72,
    7: 0.79,
    8: 0.85,
    9: 0.88,
    14: 0.80,
    15: 0.86,
    16: 0.96,
    17: 0.80,
    34: 0.85,
    35: 0.80,
    53: 0.80,
}

# pH 4.8 formal residue charges for Amber ff14SB protonated protease
PH48_RESIDUE_CHARGES: dict[str, int] = {
    "ASP": -1,
    "GLU": -1,
    "CYM": -1,
    "LYS": 1,
    "ARG": 1,
    "HIP": 1,
    "HIE": 0,
    "HID": 0,
    "HIS": 0,
    "ASH": 0,
    "GLH": 0,
    "LYN": 0,
}

AMBER_AA_NAMES: frozenset[str] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "ASH",
        "CYS",
        "CYX",
        "CYM",
        "GLN",
        "GLU",
        "GLH",
        "GLY",
        "HIS",
        "HID",
        "HIE",
        "HIP",
        "ILE",
        "LEU",
        "LYS",
        "LYN",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)


# ---------------------------------------------------------------------------
# Domain Error Hierarchy
# ---------------------------------------------------------------------------
class Track1PhysicsError(RuntimeError):
    """Base error raised by the Track-1 pure-physics modeling pipeline."""


class ReceptorPrepError(Track1PhysicsError):
    """Raised when receptor canonicalization, PCA selection, or tleap prep fails."""


class XTBExecutionError(Track1PhysicsError):
    """Raised when an xTB quantum-chemistry invocation fails or cannot be located."""


# ---------------------------------------------------------------------------
# Immutable Value Objects & Pipeline Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Track1Config:
    """Configuration for end-to-end Stage-2 Track-1 pure-physics generation."""

    raw_openbind_dir: Path = Path("data/raw/openbind1_inputs/files")
    raw_ccd_dir: Path = Path("data/raw/zikv_ccd/files/ccd")
    ref_29hn_cif: Path = Path("data/holo_library/pdb_000029hn.cif.gz")
    ldq_parquet: Path = Path("data/processed/ligand_density_quality.parquet")
    entries_parquet: Path = Path("data/processed/zikv_entries_catalog.parquet")
    blinded_csv: Path = Path(
        "data/raw/openbind1_inputs/files/huggingface/dataset/openadmet/"
        "openbind-blind-challenge-1/openbind-blind-challenge-1-TEST-BLINDED.csv"
    )
    work_dir: Path = Path("data/interim/track1_physics")
    out_zip: Path = Path("results/releases/track1_physics_trunk.zip")
    out_telemetry: Path = Path("results/releases/track1_physics_trunk.telemetry.json")
    n_pca_microstates: int = 5
    run_gfn2_scoring: bool = True
    run_cqm_intcycle: bool = True
    run_posebusters: bool = True
    max_workers: int = 8
    xtb_bin: Path | None = None
    tleap_bin: Path | None = None


@dataclass(frozen=True, slots=True)
class HoloTemplateRecord:
    """One ik14-deduplicated closed holo crystal template aligned to the 29HN frame."""

    tag: str
    pdb_id: str
    comp_id: str
    ik14: str
    smiles: str
    heavy_atoms: int
    rscc: float
    resolution_angstrom: float
    benchmark_tier: str
    space_group: str
    tyr161_cluster: str
    w_xray: float
    sdf_path: Path
    rec_pdb_path: Path


@dataclass(frozen=True, slots=True)
class AmberPrmtopData:
    """Verified Amber ff14SB atomic charges, Born radii, and GB screening factors."""

    prmtop_path: Path
    atom_names: tuple[str, ...]
    atomic_numbers: tuple[int, ...]
    charges_e: NDArray[np.float64]
    radii_ang: NDArray[np.float64]
    screens: NDArray[np.float64]
    total_charge_e: float


@dataclass(frozen=True, slots=True)
class ReceptorMicrostate:
    """Standardized pH 4.8 Pocket-PCA holo receptor microstate."""

    pdb_id: str
    state_key: str
    rotamer_label: str
    tyr161_chi1_deg: float
    dg_rec0_prior_kcal: float
    clean_pdb_path: Path
    amber_pdb_path: Path
    prmtop_path: Path
    amber_res_map: dict[int, tuple[str, int, str]]
    n_clean_heavy_atoms: int
    n_amber_all_atoms: int
    prmtop_data: AmberPrmtopData

    def read_clean_structure(self) -> gemmi.Structure:
        """Load the clean heavy-atom receptor structure from disk."""
        st = gemmi.read_structure(str(self.clean_pdb_path))
        st.setup_entities()
        st.remove_alternative_conformations()
        return st


@dataclass(frozen=True, slots=True)
class DualTyr161Ensemble:
    """Verified iso-stoichiometric dual NS3:Tyr161 receptor pair (7H1T major + 7I9N minor)."""

    major: ReceptorMicrostate
    minor: ReceptorMicrostate


@dataclass(frozen=True, slots=True)
class PocketCutout:
    """Closed-shell pH 4.8 pocket cutout with 1st-shell partition and outer MM embedding."""

    label: str
    receptor_key: str
    dg_rec0_prior_kcal: float
    numbers: tuple[int, ...]
    coords_ang: NDArray[np.float64]
    charge: int
    n_electrons: int
    fixed_pocket_1idx: tuple[int, ...]
    tethered_sidechain_heavy_1idx: tuple[int, ...]
    tethered_water_o_1idx: tuple[int, ...]
    anchor_fixed_1idx: tuple[int, ...]
    mm_xyz_ang: NDArray[np.float64]
    mm_charges_unscreened_e: NDArray[np.float64]
    cutout_to_full_amber_idx: dict[int, int]
    full_amber_coords_ang: NDArray[np.float64] | None = None
    full_amber_charges_e: NDArray[np.float64] | None = None
    full_amber_radii_ang: NDArray[np.float64] | None = None
    full_amber_screens: NDArray[np.float64] | None = None
    clean_receptor_pdb_path: Path | None = None

    @property
    def n_atoms(self) -> int:
        return len(self.numbers)


@dataclass(slots=True)
class PoseCandidate:
    """One pure-physics candidate pose carrying receptor assignment and physical telemetry."""

    pose_id: str
    source: str
    receptor_key: str
    tmpl_tag: str
    tmpl_tier: str
    lig_mol: Chem.Mol
    rec_st: gemmi.Structure
    q_cov: float
    sym_cov: float
    tanimoto: float = 0.0
    core_atom_indices: tuple[int, ...] = ()
    pocket_contact_score: float = 0.0
    edensity_energy: float | None = None
    e_gfn2_55_kcal: float | None = None
    combined_energy_kcal: float | None = None
    site_gate_ok: bool = True
    chirality_ok: bool = True
    sym_clearance_ok: bool = True
    posebusters_ok: bool | None = None
    min_sym_dist_a: float = float("inf")
    is_base_rank1: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CQMRelaxResult:
    """Output of Stage-4A soft-tethered heavy-atom + 1st-shell cQM-Relax."""

    pocket_coords_star_ang: NDArray[np.float64]
    lig_coords_star_ang: NDArray[np.float64]
    lig_mol_star: Chem.Mol | None
    heavy_rmsd_drift_ang: float
    mcs_rmsd_drift_ang: float
    timed_out: bool
    fell_back: bool
    fallback_reason: str
    chirality_ok: bool
    posebusters_ok: bool
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class CQMInteractionResult:
    """Output of Stage-4B strict subtraction cycle + OBC2 polar desolvation diagnostic."""

    ok: bool
    de_int_kcal: float | None
    dg_strain_lig_kcal: float | None
    de_rec_reorg_kcal: float | None
    dg_rec0_prior_kcal: float
    dg_bind_cqm_kcal: float | None
    ddg_pol_full_obc2_kcal: float | None
    e_cplx_eh: float | None
    e_pock_star_eh: float | None
    e_lig_star_eh: float | None
    elapsed_s: float
