# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Domain types, physical constants, and error taxonomy for Stage-10 prospective risk triage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Physical and evaluation constants (explicit units).
BONDI_VDW_RADII_AA: dict[str, float] = {
    "H": 1.20,
    "B": 1.92,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SI": 2.10,
    "SE": 1.90,
}
DEFAULT_VDW_RADIUS_AA: float = 1.70
CONTACT_CUTOFF_AA: float = 4.5
POCKET_MASK_RADIUS_AA: float = 6.0
LDDT_LP_INCLUSION_RADIUS_AA: float = 15.0
BISY_FAIL_THRESHOLD_AA: float = 2.0
PLI_FAIL_THRESHOLD: float = 0.80
VINA_BOLTZMANN_KT_KCAL_MOL: float = 0.60
MIN_CONT_FEATURE_SD: float = 0.05
SIGMOID_CLIP_BOUND: float = 30.0
EXP_CLIP_LO: float = -15.0
EXP_CLIP_HI: float = 10.0

# Conserved ZIKV NS2B-NS3 S1 anchor residues (canonical 7H2O / 29HN numbering).
S1_ANCHOR_RESIDUES: frozenset[tuple[str, int]] = frozenset(
    {
        ("B", 129),  # Asp129
        ("B", 130),  # Tyr130
        ("B", 51),  # His51
        ("B", 135),  # Ser135
        ("B", 150),  # Tyr150
        ("B", 151),  # Gly151
        ("B", 152),  # Asn152
        ("B", 153),  # Gly153
        ("B", 161),  # Tyr161
        ("A", 83),  # Asp83*
    }
)

# Five canonical C-alpha anchors for SE(3)-invariant 3D template atom tie-breaking.
CA_TIEBREAK_ANCHORS: tuple[tuple[str, int], ...] = (
    ("B", 129),
    ("B", 161),
    ("B", 135),
    ("B", 51),
    ("A", 83),
)

# Seven-amino-acid chemically equivalent sidechain swaps (matching OST 2.12.0 & scoring.py).
SYMMETRIC_SIDECHAIN_SWAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "ARG": (("NH1", "NH2"),),
    "VAL": (("CG1", "CG2"),),
    "LEU": (("CD1", "CD2"),),
}

FORBIDDEN_LEADERBOARD_TOKENS: tuple[str, ...] = (
    "submission_leaderboard",
    "structure_leaderboard",
)


class RiskTriageError(RuntimeError):
    """Base domain exception for Stage-10 prospective risk triage."""


class LeaderboardAccessError(PermissionError):
    """Raised when runtime zero-leaderboard audit hook blocks a forbidden leaderboard path."""


class GninaBinaryNotFoundError(RiskTriageError):
    """Raised when the optional post-hoc diagnostic GNINA binary cannot be resolved."""


class GninaOracleError(RiskTriageError):
    """Raised when a post-hoc GNINA/Vina diagnostic invocation fails or times out."""


@dataclass(frozen=True, slots=True)
class CanonicalReceptorCache:
    """Compact fixed-index heavy-atom pocket template for sequence-aligned OST-parity lDDT-LP."""

    atom_keys: tuple[tuple[str, int, str, str], ...]
    res_ids: NDArray[np.int32]
    swap_groups: tuple[tuple[int, tuple[tuple[int, int], ...]], ...]
    ref_pdb_str: str = ""


@dataclass(frozen=True, slots=True)
class HoloClusterKernel:
    """Fold-isolated all-ligand holo kernel preserving exact cluster multiplicities."""

    holo_indices: NDArray[np.int32]
    medoid_global_idx: NDArray[np.int32]
    cluster_of_local_h: NDArray[np.int32]
    cluster_n: NDArray[np.float64]
    cluster_var: NDArray[np.float64]
    pi0: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MonotoneGLMSet:
    """Calibrated smooth strictly convex monotone GLMs with unstandardized bounded f4."""

    cont_idx: tuple[int, ...]
    f4_col: int
    mu_cont: NDArray[np.float64]
    sd_cont: NDArray[np.float64]
    lam: float
    beta0: float
    beta: NDArray[np.float64]
    alpha0: float
    alpha: NDArray[np.float64]
    gamma0: float
    gamma: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class GninaOracleConfig:
    """Configuration for pure-CPU post-hoc diagnostic GNINA + Vina scoring and redocking."""

    gnina_bin: str
    ld_library_path: str | None = None
    exhaustiveness: int = 8
    num_modes: int = 10
    autobox_add_aa: float = 5.0
    cnn_preset: str | None = "fast"
    timeout_score_s: int = 30
    timeout_dock_s: int = 120


@dataclass(frozen=True, slots=True)
class GninaOracleSummary:
    """Post-hoc diagnostic GNINA + Vina features for one submitted complex (never a candidate)."""

    gnina_ok: bool
    gnina_err: str
    n_docked_modes: int
    sub_vina_raw: float
    sub_cnn_raw: float
    sub_cnnaff_raw: float
    sub_cnnvs_raw: float
    sub_cnnvar_raw: float
    sub_vina_min: float
    sub_min_rmsd: float
    sub_cnn_min: float
    sub_cnnaff_min: float
    sub_vina_le: float
    top1_cnn_score: float
    top1_cnn_aff: float
    top1_cnn_vina: float
    top1_cnn_bisy: float
    top1_cnn_pli: float
    top1_vina_score: float
    top1_vina_cnn: float
    top1_vina_bisy: float
    top1_vina_pli: float
    gnina_ens_bisy: float
    gnina_ens_pli: float
    gnina_ens_fail: float
    gnina_ens_bisy_std: float
    vina_ens_bisy: float
    vina_ens_pli: float
    vina_ens_fail: float
    delta_vina_gap: float
    delta_cnn_gap: float
    delta_cnnaff_gap: float
    min_mode_bisy: float
    frac_modes_agree_2a: float
    gnina_wall_s: float
    top1_cnn_mol_block: str = ""


@dataclass(frozen=True, slots=True)
class Track2EvalResult:
    """Track-2 LOSO star-graph ensemble estimate and 2-level posterior-predictive 90% intervals."""

    p_hat_fail: float
    p_fail_ci90: tuple[float, float]
    bisy_hat: float
    bisy_pi90: tuple[float, float]
    pli_hat: float
    pli_pi90: tuple[float, float]
    lp_hat: float
    lp_pi90: tuple[float, float]
    mnar_status: str
    e_ptx_f: float
    e_of3_f: float
    q_lp_ens: float
