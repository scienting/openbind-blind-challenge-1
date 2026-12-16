# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Domain contracts, cited physical constants, and ontologies for ZIKV NS2B-NS3 analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

# ---------------------------------------------------------------------------
# Backbone & side-chain geometry constants (literature + Stage-1/4 parity)
# ---------------------------------------------------------------------------
# Engh & Huber (1991) Acta Cryst. A 47:392-400 ideal non-Pro peptide C(i)-N(i+1) bond length
# (1.329 A, sigma=0.014 A; Pro=1.341 A; cf. wwPDB-VP / Engh & Huber 2001 C-N ideal 1.33 A with
# residue-dependent sigma ~0.010-0.015 A, |Z|>5 at ~0.055-0.075 A).
# PEPTIDE_BOND_DEV_WARN_A=0.15 A is an intentional coarse pipeline-parity gate (~10-15 sigma;
# empirically audited against wwPDB validation reports for 7HP2, 7HOY, and 7HOT; see
# stages/02_structure_analysis/README.md) isolating severe distortions and chain breaks (e.g.,
# 7HOT B:ASN152-GLY153 at 1.63 A) without false-flagging wwPDB-clean PanDDA entries (7HP2),
# matching scripts/apply_hygiene_rules.py & validation/gates.py.
# MAX_COVALENT_PEPTIDE_CN_DIST_A guards against missing-residue chain breaks.
IDEAL_PEPTIDE_CN_BOND_A: float = 1.329
IDEAL_PEPTIDE_CN_BOND_PRO_A: float = 1.341
PEPTIDE_BOND_DEV_WARN_A: float = 0.15
MAX_COVALENT_PEPTIDE_CN_DIST_A: float = 2.0
# wwPDB Format v3.3 (CISPEP / REMARK 500), MolProbity / phenix.omegalyze (Williams et al., 2018),
# and IUPAC Gold Book Klyne-Prelog torsion bounds:
# cis (synperiplanar): |omega| <= 30 deg; trans (antiperiplanar): |omega| >= 150 deg;
# twisted peptide outliers: 30 deg < |omega| < 150 deg.
CIS_PEPTIDE_OMEGA_MAX_DEG: float = 30.0
TRANS_PEPTIDE_OMEGA_MIN_DEG: float = 150.0
# Empirical bimodal gap in Euclidean distance of B:Tyr161.OH relative to canonical 7H2O.pdb
# across closed P4_3 2 2 ZIKV structures (max_compact=0.9467 A [7HOQ], min_expanded=1.2974 A
# [7IAD], empty gap 0.3507 A, midpoint 1.122 A); 1.0 A matches scripts/standardize_receptors.py.
# Audited against wwPDB validation reports (see stages/02_structure_analysis/README.md): 7IAD is
# cleanly resolved (0 bond/angle/RSRZ outliers on B:161, ligand RSCC=0.86), whereas sole boundary
# compact crystal 7HOQ has B:161 TYR as #4 RSRZ outlier (RSRZ=3.8, B=76 A^2, ligand RSCC=0.64).
# Re-verify if newly deposited crystals populate [0.95, 1.30] A.
TYR161_COMPACT_MAX_SHIFT_A: float = 1.0
# Dunbrack & Karplus (1993) / Shapovalov & Dunbrack (2011) staggered chi1 bin boundary.
ASP129_TRANS_MIN_ABS_CHI1_DEG: float = 120.0

# ---------------------------------------------------------------------------
# Alignment, chain detection & closed-state criteria (Stage-1 parity)
# ---------------------------------------------------------------------------
# Matches scripts/build_holo_library.py (find_protease_units, compute_unit_to_7h2o_transform);
# reflection correction det(R)==+1 is enforced in geometry.kabsch_superpose.
KABSCH_INLIER_CUTOFF_A: float = 5.0
KABSCH_MIN_INLIERS: int = 100
KABSCH_MIN_POINTS: int = 3  # Mathematical minimum non-collinear points for SE(3) in R^3.
# Practical float64 Euclidean vector-norm singularity guard (~4.5e6 * eps; units of Angstrom).
MIN_VECTOR_NORM_A: float = 1.0e-9
# Closed-state gate requires BOTH outlier-trimmed CA RMSD <= 1.5 A (matching
# experimental_benchmark.py) AND explicit NS2B cofactor engagement (ordered A:81-85 hairpin +
# CA(B:Asp75)-CA(A:Gly82) < 10.0 A; 5.796 A in 7H2O) so open/super-open crystals with disordered
# or unwrapped NS2B (e.g., 5T1V, 9TPG) cannot pass as closed.
MAX_ALIGNMENT_CA_RMSD_CLOSED_A: float = 1.5
CLOSED_COFACTOR_MAX_ASP75_GLY82_CA_A: float = 10.0
# BLOSUM62 sequence-identity/length thresholds accepting all 6 pinned flavivirus homologs in
# data/manifests/flavivirus_homolog_pdb_ids.txt (WNV: 2YOL, 3E90, 5IDK; DENV-2: 6MO0, 6MO1, 6MO2)
# plus divergent flaviviruses (YFV 30.8%, TBEV 24.4%) and truncated NS2B chains (6MO0-6MO2: 20/39
# aligned residues -> 25.64% full-length identity) while rejecting non-homologous noise (<=10.3%).
MIN_NS3_SEQ_IDENTITY_PCT: float = 40.0
MIN_NS3_ALIGNED_RESIDUES: int = 100
# VERIFY-MANUAL: Re-verify 20.0% NS2B floor if ultra-divergent flavivirus homologs (<20% full-length
# identity against canonical 39-aa ZIKV NS2B) are added beyond WNV/DENV/YFV/TBEV.
MIN_NS2B_SEQ_IDENTITY_PCT: float = 20.0
MIN_NS2B_ALIGNED_RESIDUES: int = 15

# ---------------------------------------------------------------------------
# Shrake-Rupley SASA & Bondi van der Waals radii
# ---------------------------------------------------------------------------
# Lee & Richards (1971) J. Mol. Biol. 55:379-400 water probe radius (1.4 A) paired with a
# Shrake & Rupley (1973) J. Mol. Biol. 79:351-371 dot-sphere surface integration using a 200-point
# golden-angle Fibonacci spiral (upgraded from the 1973 92-point geodesic count; reduces 30-rot
# SO(3) free-SASA std on 12-atom UWD from 4.92 A^2 to 2.15 A^2, ~0.18 A^2/atom). Note: all-atom
# Bondi radii applied to heavy-atom-only X-ray coordinates yield slightly lower absolute SASA than
# united-atom (NACCESS/FreeSASA) radii.
WATER_PROBE_RADIUS_A: float = 1.4
# VERIFY-MANUAL: 200-point golden-spiral SASA with all-atom Bondi radii on heavy-atom-only X-ray
# coordinates differs from united-atom (NACCESS/FreeSASA) absolute areas; manually verify parity
# before comparing absolute SASA across external tools (buried fraction is insensitive).
SASA_FIBONACCI_POINTS: int = 200
# Bondi (1964) J. Phys. Chem. 68:441-451; B=1.92 A from Mantina et al. (2009) J. Phys. Chem. A.
BONDI_VDW_RADII_A: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SE": 1.90,
    "H": 1.20,
}
# VERIFY-MANUAL: Fallback to Bondi carbon (1.70 A) for unlisted heavy elements; manually verify
# if future ligands introduce organosilicon (Si=2.10 A) or non-excluded metal ions.
DEFAULT_HEAVY_VDW_RADIUS_A: float = 1.70

# ---------------------------------------------------------------------------
# Native crystal symmetry-mate & heavy-atom protein-ligand interaction contracts
# ---------------------------------------------------------------------------
# 6.0 A search matches experimental_benchmark.py & validation/gates.py; 4.0 A matches
# standardize_receptors.py & triage.py. Upstream EXCLUDE_SOLVENTS_IONS filters DMSO/buffers.
SYMMATE_SEARCH_RADIUS_A: float = 6.0
SYMMATE_CLOSE_4A: float = 4.0
SYMMATE_CLOSE_5A: float = 5.0
# Ligand must have at least one heavy atom within 5.0 A of the protease unit to be bound.
MAX_LIGAND_PROTEIN_CONTACT_DIST_A: float = 5.0
# Heavy-atom distance-only pair proxies (X-ray mmCIFs lack explicit H; column names *_atom_pairs):
# - H-bond proxy N/O..N/O <= 3.5 A: Baker & Hubbard (1984) Prog. Biophys. Mol. Biol. 44:97-179
#   (distance-only proxy omitting >= 90 deg antecedent angles and donor/acceptor typing).
# - Hydrophobic proxy C..C <= 4.0 A: PLIP HYDROPH_DIST_MAX (Salentin et al., 2015) & triage.py
#   (untyped all-carbon pair proxy omitting PLIP C-bonded-to-C/H typing and dedup clustering).
# - Salt-bridge proxy <= 4.0 A: Barlow & Thornton (1983) J. Mol. Biol. 168:867-885 atom-atom limit.
# VERIFY-MANUAL: Heavy-atom pair proxies below omit explicit H, Baker & Hubbard (>=90 deg)
# antecedent angles, PLIP C-bonded-to-C/H typing/dedup, and physiological His51 protonation
# equilibria. Manually verify before citing counts as full typed PLIP interactions in manuscripts.
HBOND_MAX_DIST_A: float = 3.5
HYDROPHOBIC_MAX_DIST_A: float = 4.0
SALT_BRIDGE_MAX_DIST_A: float = 4.0
# PLIP aromatic pi-stacking ring-geometry contract (McGaughey et al., 1998; Salentin et al., 2015):
# ring centroid-to-centroid <= 5.5 A, projected lateral offset <= 2.0 A, and interplanar normal
# angle within 30 deg of parallel (0 deg) or T-shaped (90 deg), including ring heteroatoms N/O/S.
PI_STACK_MAX_DIST_A: float = 5.5
PI_STACK_MAX_OFFSET_A: float = 2.0
PI_STACK_MAX_ANGLE_DEV_DEG: float = 30.0
# VERIFY-MANUAL: Pure-3D heavy-atom planar 5/6-ring detector avoids external CCD dependencies;
# manually verify edge cases (flat non-aromatic lactams/quinones or distorted low-res rings).
AROMATIC_RING_MAX_PLANE_DEV_A: float = 0.05
# Auffinger et al. (2004) PNAS 101(48):16789-16794 halogen-bond contract:
# carbon-bonded donor C-X with X in {Cl, Br, I} (excluding F, which lacks an electropositive
# sigma-hole), Lewis-base acceptor Y in {O, N, S} (excluding protonated/non-Lewis-base protein
# nitrogens: backbone N, Lys NZ, Arg NE/NH1/NH2, Trp NE1, Asn ND2, Gln NE2),
# d(X..Y) <= r_vdw(X) + r_vdw(Y), and heavy-atom angle Theta1(C-X..Y) >= 120 deg.
# VERIFY-MANUAL: Heavy-atom Auffinger proxy omits acceptor approach angle Theta2(X..Y-Z) and
# assumes neutral His51 imidazole N availability; verify hits visually for manuscript claims.
HALOGEN_DONOR_ELEMENTS: frozenset[str] = frozenset({"CL", "BR", "I"})
HALOGEN_ACCEPTOR_ELEMENTS: frozenset[str] = frozenset({"O", "N", "S"})
HALOGEN_MIN_CXA_ANGLE_DEG: float = 120.0
HALOGEN_MIN_COVALENT_BOND_A: float = 0.4
HALOGEN_MAX_COVALENT_BOND_A: float = 2.3
HALOGEN_NON_ACCEPTOR_PROTEIN_ATOMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("LYS", "NZ"),
        ("ARG", "NE"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("TRP", "NE1"),
        ("ASN", "ND2"),
        ("GLN", "NE2"),
    }
)

# ---------------------------------------------------------------------------
# Canonical 7H2O cZiPro topology & ZIKV NS2B-NS3 subpocket ontologies
# (Ni et al., 2025 Nat. Commun. 16:8930 for bicistronic cZiPro / 7H2O;
#  Phoo et al., 2016 Nat. Commun. 7:13410 & Lei et al., 2016 Science 353:503 for subpockets)
# ---------------------------------------------------------------------------
# Closed inclusive intervals [start, end] matching 7H2O/8PN6 modeled residues (39 + 156 = 195 aa)
# in unlinked cZiPro/bZiPro dimers (Chain A = NS2B, Chain B = NS3).
CANONICAL_NS2B_RANGE: tuple[int, int] = (50, 88)
CANONICAL_NS3_RANGE: tuple[int, int] = (16, 171)

CATALYTIC_TRIAD_RESIDUES: frozenset[tuple[str, int]] = frozenset({("B", 51), ("B", 75), ("B", 135)})
OXYANION_HOLE_RESIDUES: frozenset[tuple[str, int]] = frozenset({("B", 133), ("B", 134), ("B", 135)})
S1_POCKET_RESIDUES: frozenset[tuple[str, int]] = frozenset(
    {("B", 129), ("B", 130), ("B", 131), ("B", 132), ("B", 135), ("B", 150), ("B", 151), ("B", 161)}
)
# S1 pocket floor & rigid wall anchored by B:Asp129 (excludes mobile B:Tyr161 & catalytic B:Ser135).
S1_FLOOR_RESIDUES: frozenset[tuple[str, int]] = frozenset(
    {("B", 129), ("B", 130), ("B", 131), ("B", 132), ("B", 150), ("B", 151)}
)
S2_POCKET_RESIDUES: frozenset[tuple[str, int]] = frozenset(
    {("A", 83), ("A", 84), ("B", 51), ("B", 75), ("B", 152)}
)
# Combined S2 subpocket + catalytic triad anchor frame (6 residues).
S2_CATALYTIC_ANCHOR_RESIDUES: frozenset[tuple[str, int]] = (
    S2_POCKET_RESIDUES | CATALYTIC_TRIAD_RESIDUES
)
NS2B_COFACTOR_POCKET_RESIDUES: frozenset[tuple[str, int]] = frozenset(
    {("A", 81), ("A", 82), ("A", 83), ("A", 84), ("A", 85)}
)
# VERIFY-MANUAL: Core 18-residue S1-S2-triad-oxyanion-NS2B orthosteric hotspot; manually verify
# whether extended hit-to-lead analyses need B:Gly153, S1' (Val52/Lys54), or S3/S4 (Val154/Val155).
ORTHOSTERIC_POCKET_RESIDUES: frozenset[tuple[str, int]] = (
    CATALYTIC_TRIAD_RESIDUES
    | OXYANION_HOLE_RESIDUES
    | S1_POCKET_RESIDUES
    | S2_POCKET_RESIDUES
    | NS2B_COFACTOR_POCKET_RESIDUES
)
# Expanded 21-residue hit-to-lead pocket adding empirical high-frequency P4_3 2 2 contact walls:
# B:Gly153 (35.6% leads), B:Val155 (31.1% all / 27.9% leads), and B:Gly159 (14.3% all).
CORE_LEAD_POCKET_RESIDUES: frozenset[tuple[str, int]] = ORTHOSTERIC_POCKET_RESIDUES | frozenset(
    {("B", 153), ("B", 155), ("B", 159)}
)
# Extended 24-residue S1'-S3-S4 envelope (+B:Val154, B:Val36, B:Val52; omits 0-hit A:Leu86).
EXTENDED_POCKET_RESIDUES: frozenset[tuple[str, int]] = CORE_LEAD_POCKET_RESIDUES | frozenset(
    {("B", 36), ("B", 52), ("B", 154)}
)

POLAR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "S", "P"})
HALOGEN_ELEMENTS: frozenset[str] = HALOGEN_DONOR_ELEMENTS
AROMATIC_RESIDUES: frozenset[str] = frozenset({"PHE", "TYR", "TRP", "HIS"})
ACIDIC_RESIDUES: frozenset[str] = frozenset({"ASP", "GLU"})
BASIC_RESIDUES: frozenset[str] = frozenset({"ARG", "LYS", "HIS"})
ACIDIC_SIDECHAIN_O_ATOMS: frozenset[str] = frozenset({"OD1", "OD2", "OE1", "OE2"})
BASIC_SIDECHAIN_N_ATOMS: frozenset[str] = frozenset({"NE", "NH1", "NH2", "NZ", "ND1", "NE2"})

# Cryo-EM ZIKV Envelope/Fab depositions (RCSB polyprotein sequence match only; no NS3 built).
# Matches scripts/build_holo_library.py & scripts/categorize_mmcifs.py.
EXCLUDED_NON_PROTEASE_PDBS: frozenset[str] = frozenset({"8CXG", "8CXH", "8CXI"})


class StructureAnalysisError(RuntimeError):
    """Raised when a crystallographic structure analysis invariant is violated."""


class Tyr161State(StrEnum):
    """Bimodal NS3:Tyr161 OH displacement state relative to canonical 7H2O."""

    COMPACT = "compact"
    EXPANDED = "expanded"
    MISSING = "missing"


class Asp129Rotamer(StrEnum):
    """Dunbrack chi1 rotamer classification for NS3:Asp129."""

    TRANS = "t"
    GAUCHE_MINUS = "g-"
    GAUCHE_PLUS = "g+"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class StructureAnalysisConfig:
    """Explicit input/output configuration for Stage-1 raw structure analysis.

    Attributes:
        openbind_lock: Path to ``openbind1_inputs.lock``.
        openbind_raw_dir: Exported directory for ``openbind1_inputs``.
        homolog_raw_dir: Exported directory for ``flavivirus_homolog_holo``.
        ccd_raw_dir: Exported directory for ``zikv_ccd``.
        ref_7h2o_pdb: Canonical ``7H2O.pdb`` reference receptor in the ``7H2O`` frame.
        blinded_csv: Blind-400 SMILES CSV table.
        processed_dir: Output directory for analysis Parquet tables.
        stats_json_path: Output path for the compact Git-tracked summary JSON.
        verify_lock: Whether to run cryptographic ``provsnap.verify`` before analysis.
    """

    openbind_lock: Path = Path("data/manifests/openbind1_inputs.lock")
    openbind_raw_dir: Path = Path("data/raw/openbind1_inputs")
    homolog_raw_dir: Path = Path("data/raw/flavivirus_homolog_holo")
    ccd_raw_dir: Path = Path("data/raw/zikv_ccd")
    ref_7h2o_pdb: Path = Path("data/holo_library/receptors_154/7H2O.pdb")
    blinded_csv: Path = Path("data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv")
    processed_dir: Path = Path("data/processed")
    stats_json_path: Path = Path("results/audit/crystallographic_stats.json")
    verify_lock: bool = True


@dataclass(frozen=True, slots=True)
class AlignmentTransform:
    """Rigid-body transformation mapping a raw mmCIF protease unit into the 7H2O frame.

    Applies as ``xyz_7h2o = xyz_native @ R.T + t`` (all coordinates in Angstrom).
    """

    pdb_id: str
    source_dataset: str
    unit_index: int
    chain_ns2b: str | None
    chain_ns3: str
    ns3_seq_identity_pct: float
    n_aligned_ca: int
    ca_rmsd_a: float
    rot_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    translation_a: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class StructureAnalysisSummary:
    """High-level return contract from ``run_structure_analysis``."""

    entries_analyzed: int
    protease_units_aligned: int
    p4322_closed_units: int
    ligands_analyzed: int
    blind_ligands_audited: int
    processed_dir: Path
    stats_json_path: Path
