# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Domain contracts, frozen constants, and error taxonomy for Stage-0 GATE-001 auditing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# ---------------------------------------------------------------------------
# Official OpenBind BC1 evaluation thresholds (strictly < 1.50 A, > 0.80)
# ---------------------------------------------------------------------------
OFFICIAL_BISY_MAX_A: float = 1.50
OFFICIAL_LDDT_PLI_MIN: float = 0.80
OFFICIAL_BINDING_SITE_RADIUS_A: float = 4.0
BLIND_LOCAL_FRAME_RADIUS_A: float = 6.0
LDDT_PLI_INCLUSION_RADIUS_A: float = 6.0
LDDT_PLI_THRESHOLDS_A: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

# ---------------------------------------------------------------------------
# Frozen a priori HYP-005 geometric defect & local-clearance constants
# ---------------------------------------------------------------------------
BLPR_TYR130_MAX_A: float = 2.80
BLPR_CLEARANCE_MIN_A: float = 3.20
BLPR_LOCAL_SHIFT_MIN_A: float = 0.60
CLASH_ASU_MAX_A: float = 2.20
CLASH_ASU_CLEARANCE_MIN_A: float = 2.50
CLASH_SYM_BB_MAX_A: float = 1.80
SYMMETRY_BACKBONE_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O"})
CONFIRMED_P4322_SPACEGROUP: str = "P 43 2 2"

# ---------------------------------------------------------------------------
# Consensus floor, pocket-occupancy anchor, and MCS determinism bounds
# ---------------------------------------------------------------------------
AGREEMENT_CLUSTER_RADIUS_A: float = 1.50
POCKET_CONTACT_RADIUS_A: float = 4.50
MIN_POCKET_CONTACTS: int = 12
MIN_RESIDUE_JACCARD: float = 0.40
MIN_CROSS_FAMILY_COUNT: int = 1
MIN_TOTAL_CONSENSUS_COUNT: int = 3
MAX_AUTOMORPHISM_MATCHES: int = 4096
EXACT_FMCS_MAX_HEAVY_ATOMS: int = 45
EXACT_FMCS_MAX_CYCLE_RANK: int = 6
MAX_TAUTOMERS_ENUMERATED: int = 64

# ---------------------------------------------------------------------------
# GATE-001 Stage-0 budget, calibration, and routing ceilings (verbatim)
# ---------------------------------------------------------------------------
STAGE0_MAX_MINUTES: float = 36.0
STAGE0_MAX_VRAM_GB: float = 0.0
STAGE0_MAX_SCRATCH_GB: float = 0.50
STAGE0_MAX_PB_EVALS: int = 1700
STAGE0_MAX_EXTRACTED_TARGETS: int = 150
MAX_HOLO154_NATIVE_FPR: float = 0.02
MAX_FFLAG_CALIBRATION_COUNT: int = 40
MAX_SURGICAL_SWAPS: int = 15
EXPECTED_DEFECT_CLOSURE_UNIT_TESTS: int = 8
PIVOT_HYP001_LOOCV_MIN_GAIN: int = 2
PIVOT_TYPE2_MCS_MIN_COUNT: int = 12
PIVOT_TYPE2_SOAK_MIN_COUNT: int = 10

# HYP-001 DEF-101..103 sanity bounds (all 6 required before PIVOT is allowed)
HYP001_MAX_STRAIN_OFFSET_KCAL_MOL: float = 3.0
HYP001_MAX_NATIVE_FALSE_REJECT_RATE: float = 0.10
HYP001_MIN_OVERALL_SPEARMAN_RHO: float = 0.35
HYP001_MIN_CHARGED_SPEARMAN_RHO: float = 0.25
HYP001_MAX_RECEPTOR_DISTORTION_RATE: float = 0.10


class Stage0AuditError(ValueError):
    """Base typed domain error raised on Stage-0 audit contract or invariant violation."""


class ArchiveIntegrityError(Stage0AuditError):
    """Raised when a required archive or checksum manifest fails verification."""


class SchemaRemapError(Stage0AuditError):
    """Raised when metadata remapping alters coordinates or breaks canonical 195-aa parity."""


class BudgetExceededError(Stage0AuditError):
    """Raised when Stage-0 PoseBusters count, scratch footprint, or wall-clock exceeds cap."""


class GateRoute(StrEnum):
    """Mutually exclusive routing verdict emitted by Stage-0 GATE-001."""

    GO_HYP005_HOLD_S10 = "GO_HYP005_HOLD_S10"
    GO_HYP005_SURGICAL_SWAP = "GO_HYP005_SURGICAL_SWAP"
    PIVOT_HYP001 = "PIVOT_HYP001"
    KILL_BOTH_HOLD_S10 = "KILL_BOTH_HOLD_S10"


class DefectSeverityRank(StrEnum):
    """Strict severity priority order for Branch B top-K_max swap selection."""

    PB_FAIL = "pb_fail"
    CLASH_ASU = "clash_asu"
    CLASH_SYM_BB = "clash_sym_bb"
    BLPR_TYR130 = "blpr_tyr130"


SEVERITY_PRIORITY: dict[DefectSeverityRank, int] = {
    DefectSeverityRank.PB_FAIL: 0,
    DefectSeverityRank.CLASH_ASU: 1,
    DefectSeverityRank.CLASH_SYM_BB: 2,
    DefectSeverityRank.BLPR_TYR130: 3,
}


@dataclass(frozen=True, slots=True)
class OfficialCompositeScore:
    """Official OpenBind BC1 composite evaluation result for a predicted complex."""

    bisy_rmsd_a: float
    lddt_pli: float
    pb_all_pass: bool
    composite_pass: bool
    n_binding_site_ca: int


@dataclass(frozen=True, slots=True)
class HardDefectFlags:
    """Frozen monotonic geometric and prediction defect indicators (zero post-hoc disabling)."""

    blpr_tyr130: bool
    min_blpr_dist_a: float
    clash_asu: bool
    min_asu_dist_a: float
    clash_sym_bb: bool
    min_sym_bb_dist_a: float
    pb_all_pass: bool | None = None

    @property
    def hpd_geom(self) -> bool:
        """Return native-crystal geometric hard-defect disjunction."""
        return self.blpr_tyr130 or self.clash_asu or self.clash_sym_bb

    @property
    def hpd_pred(self) -> bool:
        """Return candidate-prediction hard-defect disjunction including PoseBusters."""
        if self.pb_all_pass is None:
            msg = "hpd_pred requires pb_all_pass to be evaluated (not None)"
            raise Stage0AuditError(msg)
        return self.hpd_geom or (not self.pb_all_pass)


@dataclass(frozen=True, slots=True)
class ArchiveCheckResult:
    """Cryptographic verification record for one required input archive."""

    name: str
    path: str
    exists: bool
    sha256_actual: str | None
    sha256_expected: str | None
    crc_ok: bool
    passed: bool


@dataclass(frozen=True, slots=True)
class CandidatePoseRecord:
    """Pre-evaluated candidate pose inside an unlocked target's existing sibling pool."""

    candidate_id: str
    family: str
    ligand_coords: tuple[tuple[float, float, float], ...]
    defects: HardDefectFlags
    pocket_contact_count: int
    contact_residues: frozenset[tuple[str, int]]
    pocket_ca_rmsd_to_7h2o_a: float
    schema_remap_ok: bool


@dataclass(frozen=True, slots=True)
class SwapDecision:
    """Selected existing-pool repair candidate for one flagged unlocked target."""

    target_id: str
    severity: DefectSeverityRank
    distance_deficit_a: float
    selected_candidate_id: str
    n_p1_adm: int
    n_p2_adm: int
    n_total_adm_cluster: int
    local_defect_shift_a: float
    residue_jaccard: float


@dataclass(frozen=True, slots=True)
class Hyp001SanityMetrics:
    """Empirical DEF-101..103 Stage-0 diagnostic metrics gating fallback PIVOT."""

    median_cofold_strain_offset_kcal_mol: float
    native_cofold_false_reject_rate: float
    unseen17_overall_spearman_rho: float
    unseen17_charged_spearman_rho: float
    paired_receptor_distortion_override_rate: float
    unseen17_loocv_regressions: int
    unseen17_frozen_tau3_net_gain: int
    unseen17_loocv_net_gain: int
    unseen17_mcs_net_gain: int
    unseen17_soak_net_degradation: int


@dataclass(frozen=True, slots=True)
class Stage0GateMetrics:
    """Complete quantitative input vector for deterministic GATE-001 routing."""

    stage0_wall_clock_minutes: float
    stage0_peak_vram_gb: float
    stage0_peak_scratch_gb: float
    stage0_total_posebusters_evals: int
    archive_integrity_sha256_pass_rate: float
    defect_closure_unit_tests_passed: int
    official_metric_parity_check_failures: int
    official_metric_sidechain_symmetry_max_drift: float
    resonance_automorphism_serial_order_flip_count: int
    p1_vs_p24_mcs_bit_mismatch_count: int
    holo154_hpd_geom_native_fpr: float
    unseen17_native_hpd_geom_fp_count: int
    unseen17_hyp005_flagged_geom_count: int
    unseen17_hyp005_official_composite_regressions: int
    unseen17_hyp005_net_official_composite_gain: int
    u276_f_flag_pb0_count: int
    u276_f_flag_geom_count: int
    u276_f_flag_full_count: int
    u276_type2_mcs_flip_raw_count: int
    soaked73_type2_drift_raw_count: int
    locked124_sha256_mismatch_count: int
    hyp001: Hyp001SanityMetrics


@dataclass(frozen=True, slots=True)
class Stage0Verdict:
    """Auditable deterministic verdict emitted by GATE-001."""

    route: GateRoute
    allow_hpd_geom_blind_edits: bool
    allow_pb0_blind_edits: bool
    hyp005_unvalidated_hpd_geom_edit_count: int
    hyp001_def101_to_103_ok: bool
    gated_hyp001_loocv_net_gain: int
    gated_u276_type2_mcs_flip_count: int
    gated_soaked73_type2_drift_count: int
    failed_go_predicates: tuple[str, ...]
    triggered_pivot_predicates: tuple[str, ...]
    triggered_kill_predicates: tuple[str, ...]
