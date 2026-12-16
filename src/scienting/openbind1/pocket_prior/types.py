# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Domain contracts, constants, and error taxonomy for soft Tyr161/Asp129 receptor-state priors."""

from __future__ import annotations

from dataclasses import dataclass

QUADRANT_LABELS: tuple[str, ...] = (
    "compact_t",
    "expanded_t",
    "compact_g-",
    "expanded_g-",
)
EXPANDED_QUADRANTS: frozenset[str] = frozenset({"expanded_t", "expanded_g-"})
ASP129_GMINUS_QUADRANTS: frozenset[str] = frozenset({"compact_g-", "expanded_g-"})

# Empirical-Bayes similarity-kernel hyperparameters (calibrated for small-N cZiPro holo library)
TEMPORAL_CUTOFF_ISO: str = "2025-06-30"
MORGAN_RADIUS: int = 2
MORGAN_NBITS: int = 2048
DEFAULT_LAPLACE_PRIOR_WEIGHT: float = 1.5
DEFAULT_TANIMOTO_BANDWIDTH: float = 0.25
DEFAULT_CHARGE_MISMATCH_PENALTY: float = 0.35
DEFAULT_BULK_MISMATCH_PENALTY: float = 0.15
DEFAULT_MIN_SIMILARITY_CUTOFF: float = 0.20

# Advisory co-fold induced-fit discrepancy thresholds
DISCREPANCY_MIN_NEFF: float = 3.0
DISCREPANCY_MAX_OBSERVED_PROB: float = 0.15
DISCREPANCY_MIN_MODAL_PROB: float = 0.75


class PocketPriorError(ValueError):
    """Typed domain error raised by the soft receptor-state prior or pocket audit."""


@dataclass(frozen=True, slots=True)
class S1LigandDescriptor:
    """pH-4.8-standardized chemical, steric-bulk, and ECFP4 features for S1 induced-fit priors.

    ``ecfp4_on_bits``, ``formal_charge_ph48``, ``labute_asa``, and ``murcko_scaffold`` drive the
    empirical-Bayes similarity kernel and leave-one-scaffold-out CV; the remaining physicochemical
    and S1-motif flags are retained as auditable chemotype telemetry.
    """

    canonical_smiles: str
    murcko_scaffold: str
    formal_charge_ph48: int
    heavy_atoms: int
    aromatic_ring_count: int
    fsp3: float
    labute_asa: float
    tpsa: float
    has_amidine_guanidine: bool
    has_aliphatic_cation: bool
    has_basic_heterocycle: bool
    has_acidic_group: bool
    ecfp4_on_bits: frozenset[int]


@dataclass(frozen=True, slots=True)
class HoloTrainingExample:
    """One pre-cutoff closed P 4_3 2 2 holo complex paired with its observed pocket state."""

    entry_id: str
    pdb_id: str
    comp_id: str
    quadrant: str
    tyr161_oh_shift_a: float
    asp129_chi1_deg: float
    descriptor: S1LigandDescriptor


@dataclass(frozen=True, slots=True)
class QuadrantPriorPrediction:
    """Calibrated soft receptor-state posterior for one query ligand."""

    query_id: str
    quadrant_probs: dict[str, float]
    p_tyr161_expanded: float
    p_asp129_gminus: float
    modal_quadrant: str
    shannon_entropy_bits: float
    effective_neighbor_count: float
    max_tanimoto_to_holo: float
    nearest_holo_entry_id: str | None


@dataclass(frozen=True, slots=True)
class ScaffoldCVSummary:
    """Strict leave-one-Murcko-scaffold-out cross-validation performance summary."""

    n_examples: int
    n_unique_scaffolds: int
    quadrant_brier_model: float
    quadrant_brier_null: float
    tyr161_brier_model: float
    tyr161_brier_null: float
    asp129_brier_model: float
    asp129_brier_null: float
    quadrant_logloss_model: float
    quadrant_logloss_null: float
    mean_effective_neighbor_count: float


@dataclass(frozen=True, slots=True)
class CofoldPocketAuditRecord:
    """Advisory comparison between a co-folded receptor's observed state and the soft prior."""

    target_id: str
    observed_quadrant: str
    observed_tyr161_oh_shift_a: float | None
    observed_asp129_chi1_deg: float | None
    prior_modal_quadrant: str
    p_observed_quadrant: float
    p_modal_quadrant: float
    effective_neighbor_count: float
    is_induced_fit_discrepancy: bool
