# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-08 Offline Multi-Engine Consensus Selector, Hybrid (a)->(b)->(c) Assembler & Packager.

Implements the offline consensus selection and receptor assembly pipeline:

1. Offline Raw-CIF + Multi-Source Ingestion (12-16 CPU workers):
   - Reads ALL raw co-folded CIFs per target (10 Protenix + 10 OpenFold3 = 20 poses/target in
     Stage-07 co-folding; 2 + 2 = 4 in Batch-0) directly from extracted directories OR
     `raw_cofold_outputs*.tar.gz` archives.
   - Ingests optional Track-1 physics trunk zip pose + receptor and optional `A5` 2-fragment
     merge SDFs (`--a5-manifest`).
   - Permanently BANS `7IAD`, `7H22`, `7I9Q`, `7I9O`, `w195`/`vina_w03w07` decoys, global
     `loo_lddt_lp` sorting, and `argmax(min_vdw_ratio)` grafting.
2. Pre-Clustering Quality & In-Frame 3D Stereo Rebuild:
   - Extracts non-polymer ligand by heavy-atom count from each raw CIF.
   - Verifies strict cleared-tag non-legacy IUPAC 2013 3D CIP + E/Z + tetrahedral volume
     (`|V| >= 0.35 A^3`) and runs deterministic in-frame rebuild inside `pred_st`'s own polymer
     coordinate frame BEFORE clustering.
   - Aligns each candidate into the canonical `7H2O` frame via `< 4.0 A` heavy-contact CA
     Kabsch superposition; checks S1 confinement (`d_D129 <= 7.5 A` or `d_S135 <= 4.5 A`) and
     6-span symmetry-wall clearance (`>= 2.35 A`).
3. Heavy-Atom Symmetry-Aware CORE Score (`sigma = 1.5 A`) + Multi-Signal Consensus:
   - Exact heavy-atom automorphism-invariant RMSD matrix via RDKit `GetSubstructMatches`.
   - Extracts engine- and size-calibrated protein-ligand `chain_pair_iptm(B, C)` (`lig_iptm`)
     from companion Protenix/OpenFold3 JSONs, weighting `CORE` neighbors by `w_j in [0.5, 1.0]`
     and combining `CORE` + cross-engine (`Protenix x OF3`) agreement + `A5` 2-fragment merge
     agreement + charge-invariant `SuCOS` + `131-DMSO` MSCS (`w <= 0.25`) + `S1-IFP` +
     calibrated `lig_iptm` + native-chirality fidelity (`-0.08` on rebuilt inversions).
4. Coverage-Tiered Lock & Override Guards (`--locked-policy {verbatim_track1, consensus_override}`):
   - `verbatim_track1` (default): All 122 locked targets (and any unlocked target without
     co-fold CIFs) stay strictly verbatim on Track-1 physics pose + receptor (fixing missing
     `TER`s + `flavor=4` `CONECT`, `0.0000 A` drift).
   - `consensus_override`: Keep Track-1 pose on locked targets UNLESS `>= 60%` of BOTH
     Protenix AND OpenFold3 agree `<= 1.5 A` on a `> 2.0 A` alternate S1 pose passing PB-27 +
     sym-wall.
5. Pillar-1 Hybrid `(a) -> (b) -> (c)` Receptor Policy:
   - (a) Primary (Co-Folded Winning Pose): Canonicalize winning co-folded protein to exact
         `1,476` heavy atoms (`A:50-88`, `B:16-171`, `OXT` stripped, `0` H, aligned to `7H2O`).
         Accept directly iff reloaded `flavor=4` PDB passes `27/27 PoseBusters v0.6.5 (redock)` +
         `27-CA pocket RMSD <= 0.60 A` vs `7H2O` + closed `A:ASP83-B:HIS51 <= 12.0 A` +
         `ns2b_asp83_closed` + `check_protein_bond_integrity` (`[1.15, 1.65] A`, re-verified
         after `%8.3f` PDB rounding) + `P 43 2 2` symmetry clearance `>= 2.35 A` + 0 stereo
         defects + strain gate (default: H-relaxed vacuum MMFF94s `<= 25.0 kcal/mol`; opt-in
         `--soak-v2`: Calib-A `micro_conf <= 5.0 + 0.20 * N_HA` and `sp/HA <= 2.00 kcal/mol`).
   - (b) Fallback (Two-Pass Tethered All-MMFF94s Soak Relief & In-Quadrant Medoid Grafting):
         First attempt two-pass receptor-aware all-`MMFF94s` soak relief inside a frozen `7.0 A`
         protein + `D..I` sym-wall + `Chain W` water (`>= 2.2 A`) shell (`k=80.0 kcal/(mol*A^2)`,
         `maxIts=150`, `nonBondedThresh=10.0 A`): Pass 1 (`tether_wall_a=0.20 A`,
         `max_heavy_rmsd_a=0.25 A`), escalating to Pass 2 (`tether_wall_a=0.45 A`,
         `max_heavy_rmsd_a=0.45 A`, `allow_bond_repair=True`) on intramolecular/clash PB-27
         failures or high raw strain. Default production runs RDKit vacuum `dielModel=1,
         dielConst=1.0` with 6 rollback predicates (`inv1_pb`, `inv2_bond` with
         `allow_bond_repair` bypass, `inv3_vdw`, `inv4_energy` on total supermolecule energy,
         `inv5_sb` checking `AtomicNum==7` vs `B:ASP129`/`A:ASP83` `OD1/OD2` with `<= 3.50 ->
         > 3.70 A` deadband, and `inv_rmsd`) plus post-soak ceiling `MAX_UNRELIEVED_STRAIN_KCAL
         = 50.0 kcal/mol`. Opt-in `--soak-v2` switches to screened `(dielModel=2, dielConst=4.0)`,
         truthful `inv2_bond_lt008` / `inv2_bond_repaired`, complete-pairlist (`100.0 A`)
         `delta_E_inter` gating, and a 7-residue active-site H-bond guard. If co-fold soak
         still fails, Policy (b2) grafts via `< 4.0 A` heavy-contact CA onto the co-fold-predicted
         in-quadrant crystal medoid (`7H1T`/`7H28`/`7H2O`/`7ZLC` with cross-quadrant fallbacks;
         `7H26` ONLY if `>= 70%` co-fold poses agree on `Asp129 g-`, else default `Asp129 -> t`)
         with the same two-pass soak fallback and `MAX_UNRELIEVED_STRAIN_KCAL = 50.0` ceiling.
   - (c) Locked / Track-1 Trunk Poses: Retain the Track-1 proven receptor verbatim (`2 TER`s,
         `flavor=4`, `0.0000 A` drift).
6. Validation & Packaging Modes:
   - `--validate-batch0`: Evaluates all 5 real P4322 Batch-0 targets (`9RM4, 9RM6, 9RM7, 9QS2,
     9QSP`) from all 20 raw CIFs using OST-2.12.0-exact Scorer v2 and writes
     `results/poses/batch0_cofold_validation.json`.
   - `--dry-run-blind400`: Full 400-target dry-run assembly + exhaustive 400/400 byte-level
     zip audit into a non-official scratch path.
   - `--assemble-zip <OUT.zip>`: Production zip assembly + 400/400 byte-level release gate.
   - `--soak-v2`: Opt-in Stage-08 v2 soak & Calib-A strain hardening (off by default so
     `mode=replay` reproduces canonical `submission.zip` byte-identically).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

# Pin single-threaded BLAS/OpenMP BEFORE numpy so Linux forked workers stay deterministic (RC-O27)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_compatibility_matrix as m2  # noqa: E402
import build_mscs_hotspots as s5  # noqa: E402
from cofold_utils import (  # noqa: E402
    ELEM_RVDW,
    POCKET_27_RESIDUES,
    SYMWALL_CHAINS,
    WATER_CHAIN,
    compute_e5_fold_closure_metrics,
    compute_max_bond_stretch,
    compute_min_vdw_ratio,
    extract_cofold_ligand_mol,
    extract_structure_polymer_heavy_atoms,
    get_heavy_coords,
    get_heavy_rvdw,
    kabsch_superpose,
    map_predicted_chain_residues_0based,
)
from prepare_msa_and_ost import BATCH0_P4322_TARGETS  # noqa: E402
from scienting.openbind1.prep.protonation import protonate_ligand_ph48  # noqa: E402
from scienting.openbind1.prep.soak import compute_sucos_charge_invariant  # noqa: E402
from scienting.openbind1.scoring import (  # noqa: E402
    _neutralize_protonation_heavy,
    compute_bisy_rmsd_and_lddt_pli,
    compute_lddt_lp,
    extract_ligand_mol_from_structure,
    run_posebusters_22,
)
from scienting.openbind1.validation.gates import (  # noqa: E402
    check_p4322_symmetry_clearance,
    check_protein_bond_integrity,
    validate_submission_zip,
)

MAX_COFOLD_RAW_STRAIN_KCAL = 25.0
MAX_UNRELIEVED_STRAIN_KCAL = 50.0
P4322_GATE_MIN_CLEARANCE_A = 2.35
TRACK1_KNOWN_RECEPTORS = ("7I9N", "7H1T", "7I9O", "7HOL", "7H1J", "7H2R")
from scienting.openbind1.triage import _load_structure  # noqa: E402

# ---------------------------------------------------------------------------
# Canonical Paths, Hard Bans & Protocol Constants
# ---------------------------------------------------------------------------

HOLO_DIR = REPO_ROOT / "data" / "holo_library"
REC154_DIR = HOLO_DIR / "receptors_154"
SOAK_DIR = HOLO_DIR / "receptors_soak_ph48"
ALIGNED_LIG_DIR = HOLO_DIR / "aligned_s1_ligands"
REF_7H2O_PDB = REC154_DIR / "7H2O.pdb"
SYMWALL_6SPAN_PDB = HOLO_DIR / "p4322_symwall_6span_capped.pdb"
MSCS_JSON = HOLO_DIR / "zicpro_mscs_hotspots.json"

DEFAULT_STARTING_MAP_CSV = REPO_ROOT / "data" / "triage" / "blind400_starting_structure_map.csv"
_RAW_BLINDED_CSV = (
    REPO_ROOT
    / "data"
    / "raw"
    / "openbind1_inputs"
    / "files"
    / "huggingface"
    / "dataset"
    / "openadmet"
    / "openbind-blind-challenge-1"
    / "openbind-blind-challenge-1-TEST-BLINDED.csv"
)
_LOCAL_BLINDED_CSV = REPO_ROOT / "data" / "triage" / "openbind-blind-challenge-1-TEST-BLINDED.csv"
DEFAULT_BLINDED_CSV = _RAW_BLINDED_CSV if _RAW_BLINDED_CSV.exists() else _LOCAL_BLINDED_CSV
DEFAULT_TRACK1_ZIP = REPO_ROOT / "results" / "releases" / "track1_physics_trunk.zip"
DEFAULT_A5_MANIFEST = (
    REPO_ROOT / "results" / "poses" / "a5_merges_blind400" / "a5_merges_blind400_manifest.json"
)
BATCH0_RAW_DIR = REPO_ROOT / "results" / "poses" / "phase_b_batch0" / "raw_cofold_outputs"
BATCH0_LEGACY_REPORT = (
    REPO_ROOT
    / "results"
    / "poses"
    / "phase_b_batch0"
    / "ob1_phase_b_results"
    / "gate_b0b_report.json"
)
BATCH0_VAL_JSON = REPO_ROOT / "results" / "poses" / "batch0_cofold_validation.json"

# PERMANENTLY BANNED RECEPTORS (crystal outlier audit: NEVER select!)
BANNED_RECEPTORS: frozenset[str] = frozenset({"7IAD", "7H22", "7I9Q", "7I9O"})

# Verified true in-quadrant crystal medoids (ordered by in-quadrant OST-P2P LDDT-LP; NEVER global
# loo_lddt_lp and NEVER argmax(min_vdw_ratio)!).
QUADRANT_MEDOID_ORDER: dict[str, tuple[str, ...]] = {
    "compact_t": ("7H1T", "7H28", "7H2O", "7ZLC", "7I9N", "7IA8"),
    "expanded_t": ("7I9N", "7IA8", "7H1T", "7H28", "7H2O"),
    "compact_g-": ("7H26", "7H1T", "7H28", "7H2O"),
    "expanded_g-": ("7IA8", "7I9N", "7H1T", "7H28"),
}
for _q_name, _q_list in QUADRANT_MEDOID_ORDER.items():
    assert not (set(_q_list) & BANNED_RECEPTORS), f"Banned receptor in {_q_name}: {_q_list}"

ZIP_FIXED_DT = (2026, 1, 1, 0, 0, 0)
_FORBIDDEN_PDB_PREFIXES = ("HEADER", "TITLE", "REMARK", "CRYST1", "COMPND")
_EZ_DEFINED = (
    Chem.BondStereo.STEREOE,
    Chem.BondStereo.STEREOZ,
    Chem.BondStereo.STEREOTRANS,
    Chem.BondStereo.STEREOCIS,
)
_VALID_CIP = ("R", "S", "r", "s")

# Quantitative thresholds & weights
CORE_SIGMA_A = 1.5
MSCS_WEIGHT = 0.20  # Strictly capped <= 0.25 per MSCS hotspot audit
assert MSCS_WEIGHT <= 0.25
MIN_TETRAHEDRAL_VOL_A3 = 0.35
MIN_SYMWALL_CLEARANCE_A = P4322_GATE_MIN_CLEARANCE_A
S1_MAX_D129_A = 7.5
S1_MAX_S135_A = 4.5
MAX_27CA_POCKET_RMSD_A = 0.60
MAX_ASP83_HIS51_CA_A = 12.0
ASP129_GMINUS_MIN_VOTE = 0.70
SOAK_TETHER_WALL_A = 0.20
SOAK_TETHER_K = 80.0
MAX_SOAK_HEAVY_RMSD_A = 0.25
MAX_BOND_STRETCH_A = 0.08
LOCKED_OVERRIDE_MIN_ENGINE_FRAC = 0.60
LOCKED_OVERRIDE_AGREE_RMSD_A = 1.50
LOCKED_OVERRIDE_MIN_DEPART_A = 2.00

# Opt-in --soak-v2 constants (screened MMFF94s, Calib-A strain gate, complete-pairlist dE_inter)
SOAK_V2_DIEL_MODEL = 2
SOAK_V2_DIEL_CONST = 4.0
SOAK_V2_MICRO_SLACK_A = 0.08
SOAK_V2_MICRO_K_KCAL = 200.0
SOAK_V2_MICRO_CONF_INTERCEPT_KCAL = 5.0
SOAK_V2_MICRO_CONF_SLOPE_KCAL_PER_HA = 0.20
SOAK_V2_SP_PER_HA_GATE_KCAL = 2.00
SOAK_V2_COMPLETE_PAIRLIST_THRESH_A = 100.0
SOAK_V2_MAX_DELTA_E_INTER_KCAL = 2.0
SOAK_V2_MAX_DELTA_E_INTER_REPAIR_KCAL = 3.0
SOAK_V2_HIGH_INTRA_REPAIR_THRESHOLD_KCAL = 50.0
SOAK_V2_POLAR_CONTACT_RAW_MAX_A = 3.50
SOAK_V2_POLAR_CONTACT_REL_MAX_A = 3.70
SOAK_V2_SALT_BRIDGE_LEN_RAW_MAX_A = 3.30
SOAK_V2_SALT_BRIDGE_LEN_REL_MAX_A = 3.60
SOAK_V2_ACTIVE_SITE_RESIDUES: tuple[tuple[str, str, int, tuple[str, ...]], ...] = (
    ("B:ASP129", "B", 129, ("OD1", "OD2", "N", "O")),
    ("A:ASP83", "A", 83, ("OD1", "OD2", "N", "O")),
    ("B:SER135", "B", 135, ("OG", "N", "O")),
    ("B:GLY151", "B", 151, ("N", "O")),
    ("B:HIS51", "B", 51, ("ND1", "NE2", "N", "O")),
    ("B:TYR161", "B", 161, ("OH", "N", "O")),
    ("B:TYR130", "B", 130, ("OH", "N", "O")),
)

# Opt-in --core-v22-hardened & --his51-state constants (Report #4 & #3; default off for replay)
CORE_V22_HARDENED_CHOW_SIGMA_A = 0.85
CORE_V22_HARDENED_CHOW_NEIGHBOR_RMSD_A = 1.25
CORE_V22_HARDENED_CHOW_MIN_DISTINCT_SEEDS = 2
CORE_V22_HARDENED_CHOW_MIN_CORE_EXCL = 0.25
CORE_V22_HARDENED_CROSS_EPS = 0.10
CORE_V22_HARDENED_MSCS_STD_FLOOR = 0.50
VALID_HIS51_STATES: tuple[str, ...] = ("hid", "hip")

_WORKER_CTX: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Basic Utilities & Strict Cleared-Tag 3D Stereo (CIP + E/Z + |V| >= 0.35 A^3)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_ez(st: Chem.BondStereo) -> str:
    if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
        return "E"
    if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
        return "Z"
    return "NONE"


def make_ref_3d_mol(smiles: str) -> Chem.Mol:
    """Create a deterministic 3D reference ligand for PoseBusters v0.6.5 identity checks."""
    ref = Chem.MolFromSmiles(smiles)
    if ref is None:
        msg = f"Invalid SMILES: {smiles}"
        raise ValueError(msg)
    mol_h = Chem.AddHs(Chem.Mol(ref))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.numThreads = 1
    if AllChem.EmbedMolecule(mol_h, params) < 0:
        params.useRandomCoords = True
        AllChem.EmbedMolecule(mol_h, params)
    return Chem.RemoveAllHs(mol_h)


def _compute_heavy_tetrahedral_volume_a3(mol_noh: Chem.Mol, atom_idx: int) -> tuple[float, int]:
    """Compute heavy-atom tetrahedral volume magnitude |V| in A^3 (without synthetic AddHs).

    - Quaternary (deg-4 heavy) centers: 4-neighbor simplex |det(r1-r0, r2-r0, r3-r0)|/6.
    - Tertiary CH (deg-3 heavy) centers: apex pyramid |det(r1-c, r2-c, r3-c)|/6
      directly from the 3 heavy neighbors (avoids AddHs perpendicular-H defeat).
    """
    atom = mol_noh.GetAtomWithIdx(atom_idx)
    nbs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
    conf = mol_noh.GetConformer()
    if len(nbs) == 4:
        p0 = np.array(conf.GetAtomPosition(nbs[0]), dtype=np.float64)
        vecs = [np.array(conf.GetAtomPosition(n), dtype=np.float64) - p0 for n in nbs[1:]]
        return abs(float(np.linalg.det(np.vstack(vecs)))) / 6.0, 4
    if len(nbs) == 3:
        pc = np.array(conf.GetAtomPosition(atom_idx), dtype=np.float64)
        vecs = [np.array(conf.GetAtomPosition(n), dtype=np.float64) - pc for n in nbs]
        return abs(float(np.linalg.det(np.vstack(vecs)))) / 6.0, 3
    return 1.0, len(nbs)


def check_strict_3d_stereo_and_volume(
    mol_3d: Chem.Mol,
    expected_smiles: str,
    min_tetrahedral_vol_a3: float = MIN_TETRAHEDRAL_VOL_A3,
) -> dict[str, Any]:
    """Strict cleared-tag non-legacy IUPAC 2013 3D CIP + E/Z + heavy tetrahedral volume check.

    Clears ALL existing chiral/bond stereo tags before calling
    `AssignStereochemistryFrom3D(m, replaceExistingTags=True)` so stereo is derived purely from
    3D coordinates. Evaluates heavy-atom tetrahedral volume directly without synthetic AddHs.
    """
    tmpl = Chem.RemoveAllHs(Chem.MolFromSmiles(expected_smiles))
    if tmpl is None:
        return {
            "stereo_ok": False,
            "n_bad_cip": 999,
            "n_flat_centers": 0,
            "min_tet_vol_a3": 0.0,
            "ez_ok": False,
            "bad_center_indices": [],
            "best_automorphism": None,
        }
    Chem.AssignStereochemistry(tmpl, cleanIt=True, force=True)
    exp_ez_tags = sorted(
        _norm_ez(b.GetStereo())
        for b in tmpl.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED
    )
    exp_cip_map = dict(
        Chem.FindMolChiralCenters(tmpl, includeUnassigned=True, useLegacyImplementation=False)
    )
    defined_cip_atoms = {k: v for k, v in exp_cip_map.items() if v in _VALID_CIP}

    m = Chem.RemoveAllHs(Chem.Mol(mol_3d))
    if m.GetNumConformers() == 0:
        return {
            "stereo_ok": False,
            "n_bad_cip": 999,
            "n_flat_centers": 0,
            "min_tet_vol_a3": 0.0,
            "ez_ok": False,
            "bad_center_indices": list(defined_cip_atoms.keys()),
            "best_automorphism": None,
        }

    # Clear ALL pre-existing atom/bond stereo tags before deriving strictly from 3D coordinates
    for a in m.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for prop in ("_CIPCode", "_ChiralityPossible"):
            if a.HasProp(prop):
                a.ClearProp(prop)
    for b in m.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)

    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)

    obs_cip_list = Chem.FindMolChiralCenters(
        m, includeUnassigned=True, useLegacyImplementation=False
    )
    obs_cip_map = dict(obs_cip_list)
    n_undetermined = sum(1 for _, tag in obs_cip_list if tag == "?")

    all_auto = m.GetSubstructMatches(tmpl, uniquify=False, useChirality=False)
    if not all_auto:
        return {
            "stereo_ok": False,
            "n_bad_cip": 999,
            "n_flat_centers": 0,
            "min_tet_vol_a3": 0.0,
            "ez_ok": False,
            "bad_center_indices": list(defined_cip_atoms.keys()),
            "best_automorphism": None,
        }

    # Compute heavy-atom tetrahedral volumes directly without synthetic AddHs (R2-04 fix)
    vol_cache: dict[int, tuple[float, int]] = {}
    if defined_cip_atoms:
        for m_idx in all_auto:
            for t_at in defined_cip_atoms:
                q_at = int(m_idx[t_at])
                if q_at not in vol_cache:
                    vol_cache[q_at] = _compute_heavy_tetrahedral_volume_a3(m, q_at)

    best_auto = all_auto[0]
    best_bad_list: list[int] = []
    best_inv = 999
    best_flat = 999
    best_min_vol = 999.0

    if defined_cip_atoms:
        for m_idx in all_auto:
            bad_here: list[int] = []
            inv_i = 0
            flat_i = 0
            min_v_i = 999.0
            for t_at, exp_tag in defined_cip_atoms.items():
                q_at = int(m_idx[t_at])
                v, heavy_deg = vol_cache[q_at]
                # Calibrated heavy-atom thresholds: deg-4 >= 0.35 A^3 (real min 1.76),
                # deg-3 tertiary CH apex pyramid >= 0.20 A^3 (real Blind-400 min 0.342, planar 0.06)
                vol_thr = (
                    min(min_tetrahedral_vol_a3, 0.20) if heavy_deg == 3 else min_tetrahedral_vol_a3
                )
                min_v_i = min(min_v_i, v)
                if obs_cip_map.get(q_at) != exp_tag:
                    inv_i += 1
                    bad_here.append(t_at)
                elif v < vol_thr:
                    flat_i += 1
                    bad_here.append(t_at)
            if (inv_i + flat_i, -min_v_i) < (best_inv + best_flat, -best_min_vol):
                best_inv = inv_i
                best_flat = flat_i
                best_min_vol = min_v_i
                best_bad_list = bad_here
                best_auto = m_idx
    else:
        best_inv = 0
        best_flat = 0
        best_min_vol = 999.0

    ez_ok = True
    if exp_ez_tags:
        # Decouple E/Z double-bond check from tetrahedral CIP chirality (R2-10 fix)
        obs_ez_tags = sorted(
            _norm_ez(b.GetStereo())
            for b in m.GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED
        )
        tmpl_ez_only = Chem.Mol(tmpl)
        for a in tmpl_ez_only.GetAtoms():
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        m_ez_only = Chem.Mol(m)
        for a in m_ez_only.GetAtoms():
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        ez_matches = m_ez_only.GetSubstructMatches(tmpl_ez_only, uniquify=False, useChirality=True)
        ez_ok = (obs_ez_tags == exp_ez_tags) and (len(ez_matches) > 0)

    n_bad_cip = best_inv + n_undetermined + best_flat
    stereo_ok = (n_bad_cip == 0) and ez_ok
    return {
        "stereo_ok": bool(stereo_ok),
        "n_bad_cip": int(n_bad_cip),
        "n_cip_inverted": int(best_inv),
        "n_undetermined": int(n_undetermined),
        "n_flat_centers": int(best_flat),
        "min_tet_vol_a3": round(float(best_min_vol), 4) if best_min_vol < 900.0 else None,
        "ez_ok": bool(ez_ok),
        "bad_center_indices": sorted(set(best_bad_list)),
        "best_automorphism": tuple(int(x) for x in best_auto),
    }


def reorder_mol_to_canonical_smiles(mol_3d: Chem.Mol, canonical_smiles: str) -> Chem.Mol:
    """Renumber heavy atoms of `mol_3d` onto canonical `canonical_smiles` atom order."""
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(canonical_smiles))
    if ref_mol is None:
        msg = f"Invalid canonical SMILES: {canonical_smiles}"
        raise ValueError(msg)
    m = Chem.RemoveAllHs(Chem.Mol(mol_3d))
    chk = check_strict_3d_stereo_and_volume(m, canonical_smiles)
    auto = chk.get("best_automorphism")
    if auto is not None and len(auto) == ref_mol.GetNumHeavyAtoms():
        return Chem.RenumberAtoms(m, list(auto))
    match = m.GetSubstructMatch(ref_mol)
    if len(match) == ref_mol.GetNumHeavyAtoms():
        return Chem.RenumberAtoms(m, list(match))
    return m


def check_and_rebuild_3d_stereo_in_frame(
    mol_3d: Chem.Mol,
    canonical_smiles: str,
    *,
    guide_rec_xyz: np.ndarray | None = None,
    guide_rec_rvdw: np.ndarray | None = None,
    min_tetrahedral_vol_a3: float = MIN_TETRAHEDRAL_VOL_A3,
    num_confs: int = 20,
) -> tuple[Chem.Mol, bool, dict[str, Any]]:
    """Verify strict 3D CIP/E-Z + `|V| >= 0.35 A^3`; rebuild IN-FRAME if any stereo defect.

    Must be called BEFORE clustering in `pred_st`'s own polymer coordinate frame with
    `guide_rec_xyz, guide_rec_rvdw = extract_structure_polymer_heavy_atoms(pred_st)`.
    """
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(canonical_smiles))
    if ref_mol is None:
        msg = f"Invalid canonical SMILES: {canonical_smiles}"
        raise ValueError(msg)
    Chem.AssignStereochemistry(ref_mol, cleanIt=True, force=True)

    mol_ord = reorder_mol_to_canonical_smiles(mol_3d, canonical_smiles)
    init_chk = check_strict_3d_stereo_and_volume(
        mol_ord, canonical_smiles, min_tetrahedral_vol_a3=min_tetrahedral_vol_a3
    )
    if init_chk["stereo_ok"]:
        return mol_ord, False, init_chk

    bad_centers = list(init_chk["bad_center_indices"])
    bad_ez = not init_chk["ez_ok"]
    lig_rvdw = get_heavy_rvdw(ref_mol)
    conf_old = mol_ord.GetConformer()

    def _run_rebuild_pass(unpin_ring_neighbors: bool) -> tuple[Chem.Mol, dict[str, Any]]:
        unpin: set[int] = set(bad_centers)
        for ba in bad_centers:
            for nb in ref_mol.GetAtomWithIdx(ba).GetNeighbors():
                if unpin_ring_neighbors or not nb.IsInRing():
                    unpin.add(nb.GetIdx())
        if bad_ez:
            for bond in ref_mol.GetBonds():
                if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetStereo() in _EZ_DEFINED:
                    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    unpin.add(i)
                    unpin.add(j)
                    for idx in (i, j):
                        for nb in ref_mol.GetAtomWithIdx(idx).GetNeighbors():
                            if unpin_ring_neighbors or not nb.IsInRing():
                                unpin.add(nb.GetIdx())

        coord_map: dict[int, Point3D] = {}
        for i in range(ref_mol.GetNumHeavyAtoms()):
            if i not in unpin:
                p = conf_old.GetAtomPosition(i)
                coord_map[i] = Point3D(p.x, p.y, p.z)

        mol_reb = Chem.AddHs(Chem.Mol(ref_mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = 2026 if not unpin_ring_neighbors else 4052
        params.useSmallRingTorsions = True
        params.ignoreSmoothingFailures = True
        params.numThreads = 1
        if len(coord_map) >= 3:
            params.SetCoordMap(coord_map)
        cids = list(AllChem.EmbedMultipleConfs(mol_reb, numConfs=num_confs, params=params))
        if not cids:
            params_fb = AllChem.ETKDGv3()
            params_fb.randomSeed = 2026
            params_fb.useRandomCoords = True
            params_fb.numThreads = 1
            cids = list(AllChem.EmbedMultipleConfs(mol_reb, numConfs=num_confs, params=params_fb))
        if not cids:
            return mol_ord, init_chk

        idxs = sorted(coord_map.keys())
        q_ref = (
            np.array([[coord_map[i].x, coord_map[i].y, coord_map[i].z] for i in idxs])
            if len(idxs) >= 3
            else None
        )
        best_cid = cids[0]
        best_score = -1e9

        for cid in cids:
            c_new = mol_reb.GetConformer(cid)
            if q_ref is not None:
                p_mob = np.array(
                    [
                        [
                            c_new.GetAtomPosition(i).x,
                            c_new.GetAtomPosition(i).y,
                            c_new.GetAtomPosition(i).z,
                        ]
                        for i in idxs
                    ],
                    dtype=np.float64,
                )
                r_mat, t_vec, rmsd = kabsch_superpose(p_mob, q_ref)
                for i in range(mol_reb.GetNumAtoms()):
                    pos = c_new.GetAtomPosition(i)
                    xyz = np.array([pos.x, pos.y, pos.z], dtype=np.float64) @ r_mat.T + t_vec
                    c_new.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
            else:
                rmsd = 0.0

            sub_m = Chem.Mol(mol_reb)
            c_keep = Chem.Conformer(sub_m.GetConformer(cid))
            sub_m.RemoveAllConformers()
            sub_m.AddConformer(c_keep, assignId=True)
            chk_c = check_strict_3d_stereo_and_volume(
                Chem.RemoveAllHs(sub_m),
                canonical_smiles,
                min_tetrahedral_vol_a3=min_tetrahedral_vol_a3,
            )
            penalty = 100.0 * chk_c["n_bad_cip"] + (100.0 if not chk_c["ez_ok"] else 0.0)
            sc = -rmsd - penalty
            if guide_rec_xyz is not None and guide_rec_rvdw is not None and len(guide_rec_xyz) > 0:
                h_xyz = get_heavy_coords(mol_reb, conf_id=cid)
                vdw_c = compute_min_vdw_ratio(h_xyz, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
                sc += 2.0 * min(vdw_c, 0.90)
            if sc > best_score:
                best_score = sc
                best_cid = cid

        chosen_conf = Chem.Conformer(mol_reb.GetConformer(best_cid))
        mol_reb.RemoveAllConformers()
        mol_reb.AddConformer(chosen_conf, assignId=True)
        if len(idxs) >= 3:
            props = AllChem.MMFFGetMoleculeProperties(mol_reb, mmffVariant="MMFF94s")
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol_reb, props)
                if ff is not None:
                    for i in idxs:
                        ff.MMFFAddPositionConstraint(i, 0.20, 50.0)
                    ff.Minimize(maxIts=200)

        clean = Chem.RemoveAllHs(mol_reb)
        final_chk = check_strict_3d_stereo_and_volume(
            clean, canonical_smiles, min_tetrahedral_vol_a3=min_tetrahedral_vol_a3
        )
        return clean, final_chk

    clean_1, chk_1 = _run_rebuild_pass(unpin_ring_neighbors=False)
    if chk_1["stereo_ok"]:
        return clean_1, True, chk_1
    clean_2, chk_2 = _run_rebuild_pass(unpin_ring_neighbors=True)
    if chk_2["stereo_ok"] or chk_2["n_bad_cip"] < chk_1["n_bad_cip"]:
        return clean_2, True, chk_2
    return clean_1, True, chk_1


# ---------------------------------------------------------------------------
# Canonical 1,476-Atom Receptor Formatting & Reloaded flavor=4 PDB Verifier
# ---------------------------------------------------------------------------


def clean_receptor_pdb_lines_1476(rec_st: gemmi.Structure) -> tuple[list[str], int]:
    """Emit canonical 0-H, 0-OXT Chain A (50-88) & B (16-171) ATOM/TER lines (exact 2 TERs)."""
    out_st = gemmi.Structure()
    out_model = gemmi.Model(1)
    n_heavy = 0
    for ch_name in ("A", "B"):
        src_ch = rec_st[0].find_chain(ch_name)
        if src_ch is None:
            continue
        new_ch = gemmi.Chain(ch_name)
        for res in src_ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            nr = gemmi.Residue()
            nr.name = res.name
            nr.seqid = res.seqid
            nr.entity_type = gemmi.EntityType.Polymer
            seen: set[str] = set()
            for a in res.first_conformer():
                if a.is_hydrogen():
                    continue
                an = a.name.strip().upper()
                if an == "OXT" or an in seen:
                    continue
                seen.add(an)
                na = a.clone()
                na.altloc = "\x00"
                na.occ = 1.0
                nr.add_atom(na)
                n_heavy += 1
            new_ch.add_residue(nr)
        out_model.add_chain(new_ch)
    out_st.add_model(out_model)
    out_st.add_entity_types()
    lines = [ln for ln in out_st.make_pdb_string().splitlines() if ln.startswith(("ATOM  ", "TER"))]
    return lines, n_heavy


def serialize_canonical_flavor4_pdb(rec_lines: list[str], lig_mol: Chem.Mol) -> str:
    """Serialize 0-H %.3f 3-chain PDB (A/B + 2 TERs + C:LIG with flavor=4 CONECT, 0 headers)."""
    m = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    counts: dict[str, int] = {}
    for atom in m.GetAtoms():
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        raw = f"{sym.upper()}{counts[sym]}"
        pname = f" {raw:<3s}" if (len(sym) == 1 and len(raw) <= 3) else f"{raw:<4s}"[:4]
        info = Chem.AtomPDBResidueInfo()
        info.SetResidueName("LIG")
        info.SetChainId("C")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        info.SetName(pname)
        info.SetOccupancy(1.0)
        info.SetTempFactor(20.0)
        atom.SetMonomerInfo(info)

    max_ser = max(
        int(ln[6:11])
        for ln in rec_lines
        if ln.startswith(("ATOM  ", "TER")) and ln[6:11].strip().isdigit()
    )
    lig_block = Chem.MolToPDBBlock(m, flavor=4)
    out_lines = list(rec_lines)
    for ln in lig_block.splitlines():
        if ln.startswith(("HETATM", "ATOM  ")):
            ser = int(ln[6:11]) + max_ser
            out_lines.append(f"{ln[:6]}{ser:5d}{ln[11:]}")
        elif ln.startswith("CONECT"):
            toks = [
                int(ln[i : i + 5]) + max_ser
                for i in range(6, len(ln), 5)
                if ln[i : i + 5].strip().isdigit()
            ]
            out_lines.append("CONECT" + "".join(f"{t:5d}" for t in toks))
    out_lines.append("END")
    return "\n".join(out_lines) + "\n"


def compute_bs4_transform_to_receptor(
    pred_st: gemmi.Structure,
    pred_mol: Chem.Mol,
    target_rec_st: gemmi.Structure,
    *,
    construct: str = "195aa",
    bs_radius_a: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Compute `< 4.0 A` heavy-contact CA Kabsch (R, t, ca_rmsd, n_ca) mapping pred_st -> rec."""
    pred_res_map = map_predicted_chain_residues_0based(pred_st, construct=construct)
    lig_xyz = get_heavy_coords(pred_mol)

    rec_ca_map: dict[tuple[str, int], np.ndarray] = {}
    for ch_id in ("A", "B"):
        ch = target_rec_st[0].find_chain(ch_id)
        if ch is None:
            continue
        for res in ch:
            ca = res.find_atom("CA", "*")
            if ca is not None:
                rec_ca_map[(ch_id, res.seqid.num)] = np.array(
                    [ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64
                )

    p_ca: list[np.ndarray] = []
    q_ca: list[np.ndarray] = []
    for key, res in pred_res_map.items():
        if key not in rec_ca_map:
            continue
        r_pts = np.array(
            [
                [a.pos.x, a.pos.y, a.pos.z]
                for a in res.first_conformer()
                if a.element.name.upper() not in ("H", "D")
            ],
            dtype=np.float64,
        )
        if len(r_pts) == 0:
            continue
        dmin = float(np.min(np.linalg.norm(r_pts[:, None, :] - lig_xyz[None, :, :], axis=-1)))
        if dmin <= bs_radius_a:
            ca = res.find_atom("CA", "*")
            if ca is not None:
                p_ca.append(np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64))
                q_ca.append(rec_ca_map[key])

    if len(p_ca) < 4:
        p_ca, q_ca = [], []
        for key in POCKET_27_RESIDUES:
            if key in pred_res_map and key in rec_ca_map:
                ca = pred_res_map[key].find_atom("CA", "*")
                if ca is not None:
                    p_ca.append(np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64))
                    q_ca.append(rec_ca_map[key])

    r_mat, t_vec, ca_rmsd = kabsch_superpose(np.asarray(p_ca), np.asarray(q_ca))
    return r_mat, t_vec, ca_rmsd, len(p_ca)


def apply_rigid_transform_to_mol(mol: Chem.Mol, r_mat: np.ndarray, t_vec: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i in range(out.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        xyz = np.array([pos.x, pos.y, pos.z], dtype=np.float64) @ r_mat.T + t_vec
        conf.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    return out


def canonicalize_cofold_receptor_to_7h2o(
    pred_st: gemmi.Structure,
    r_mat: np.ndarray,
    t_vec: np.ndarray,
    *,
    construct: str = "195aa",
) -> tuple[gemmi.Structure, list[str], int]:
    """Canonicalize raw co-fold protein to exact 1,476 heavy atoms (A:50-88, B:16-171, 0 OXT)."""
    pred_map = map_predicted_chain_residues_0based(pred_st, construct=construct)
    out_st = gemmi.Structure()
    model = gemmi.Model(1)
    for ch_id, start_num, count in (("A", 50, 39), ("B", 16, 156)):
        new_ch = gemmi.Chain(ch_id)
        for offset in range(count):
            resnum = start_num + offset
            src_res = pred_map.get((ch_id, resnum))
            if src_res is None:
                continue
            nr = gemmi.Residue()
            nr.name = src_res.name
            nr.seqid = gemmi.SeqId(resnum, " ")
            nr.entity_type = gemmi.EntityType.Polymer
            seen: set[str] = set()
            for a in src_res.first_conformer():
                if a.is_hydrogen():
                    continue
                an = a.name.strip().upper()
                if an == "OXT" or an in seen:
                    continue
                seen.add(an)
                na = a.clone()
                xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) @ r_mat.T + t_vec
                na.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                na.altloc = "\x00"
                na.occ = 1.0
                nr.add_atom(na)
            new_ch.add_residue(nr)
        model.add_chain(new_ch)
    out_st.add_model(model)
    out_st.add_entity_types()
    rec_lines, n_heavy = clean_receptor_pdb_lines_1476(out_st)
    return out_st, rec_lines, n_heavy


def reload_and_verify_pdb_text(
    pdb_text: str,
    expected_smiles: str,
    ref_3d_mol: Chem.Mol,
    rec_pdb_path: Path | None = None,
) -> dict[str, Any]:
    """Verify serialized %.3f flavor=4 PDB bytes: format, cleared-tag 3D stereo, and 27/27 PB."""
    lines = pdb_text.splitlines()
    n_header_leaks = sum(1 for ln in lines if ln.startswith(_FORBIDDEN_PDB_PREFIXES))
    n_ter = sum(1 for ln in lines if ln.startswith("TER"))
    first_het = next(
        (
            i
            for i, ln in enumerate(lines)
            if ln.startswith("HETATM")
            or (ln.startswith("ATOM  ") and len(ln) >= 22 and ln[21:22] == "C")
        ),
        len(lines),
    )
    n_ter_before_c = sum(1 for ln in lines[:first_het] if ln.startswith("TER"))

    st = gemmi.read_pdb_string(pdb_text)
    st.setup_entities()
    chains = [ch.name for ch in st[0]]
    n_rec_heavy = 0
    n_rec_h = 0
    n_lig_res = 0
    for ch in st[0]:
        for res in ch:
            if res.name.strip().upper() == "LIG":
                n_lig_res += 1
            elif ch.name in ("A", "B"):
                for a in res:
                    if a.is_hydrogen():
                        n_rec_h += 1
                    else:
                        n_rec_heavy += 1

    lig_lines = [ln for ln in lines if ln.startswith(("HETATM", "CONECT"))]
    has_conect = any(ln.startswith("CONECT") for ln in lig_lines)
    lig_block = "\n".join([*lig_lines, "END"]) + "\n"
    raw_mol = Chem.MolFromPDBBlock(
        lig_block, sanitize=False, removeHs=True, proximityBonding=not has_conect
    )
    if raw_mol is None:
        return {
            "ok": False,
            "fmt_ok": False,
            "pb_pass": False,
            "pb_n_fail": 27,
            "pb_fails": "rdkit_pdb_reload_failed",
            "stereo_ok": False,
            "n_bad_cip": 999,
            "ez_ok": False,
            "n_header_leaks": n_header_leaks,
            "n_ter": n_ter,
            "n_ter_before_c": n_ter_before_c,
            "n_rec_heavy": n_rec_heavy,
            "n_rec_h": n_rec_h,
            "chains": chains,
            "n_lig_res": n_lig_res,
            "mol_reloaded": None,
        }

    tmpl = Chem.RemoveAllHs(Chem.MolFromSmiles(expected_smiles))
    raw_charges = sorted(
        (a.GetSymbol(), int(a.GetFormalCharge()))
        for a in raw_mol.GetAtoms()
        if a.GetAtomicNum() > 1 and a.GetFormalCharge() != 0
    )
    exp_charges = sorted(
        (a.GetSymbol(), int(a.GetFormalCharge()))
        for a in tmpl.GetAtoms()
        if a.GetAtomicNum() > 1 and a.GetFormalCharge() != 0
    )
    if raw_charges != exp_charges:
        return {
            "ok": False,
            "fmt_ok": False,
            "pb_pass": False,
            "pb_n_fail": 27,
            "pb_fails": f"ligand_formal_charge_mismatch:pdb={raw_charges},expected={exp_charges}",
            "stereo_ok": False,
            "n_bad_cip": 999,
            "ez_ok": False,
            "n_header_leaks": n_header_leaks,
            "n_ter": n_ter,
            "n_ter_before_c": n_ter_before_c,
            "n_rec_heavy": n_rec_heavy,
            "n_rec_h": n_rec_h,
            "chains": chains,
            "n_lig_res": n_lig_res,
            "mol_reloaded": None,
        }
    try:
        mol_bo = Chem.RemoveAllHs(AllChem.AssignBondOrdersFromTemplate(tmpl, raw_mol))
        Chem.SanitizeMol(mol_bo)
    except Exception as exc:
        return {
            "ok": False,
            "fmt_ok": False,
            "pb_pass": False,
            "pb_n_fail": 27,
            "pb_fails": f"assign_bond_orders_failed:{type(exc).__name__}",
            "stereo_ok": False,
            "n_bad_cip": 999,
            "ez_ok": False,
            "n_header_leaks": n_header_leaks,
            "n_ter": n_ter,
            "n_ter_before_c": n_ter_before_c,
            "n_rec_heavy": n_rec_heavy,
            "n_rec_h": n_rec_h,
            "chains": chains,
            "n_lig_res": n_lig_res,
            "mol_reloaded": None,
        }

    stereo_res = check_strict_3d_stereo_and_volume(mol_bo, expected_smiles)
    for a in mol_bo.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for prop in ("_CIPCode", "_ChiralityPossible"):
            if a.HasProp(prop):
                a.ClearProp(prop)
    for b in mol_bo.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.AssignStereochemistryFrom3D(mol_bo, replaceExistingTags=True)
    Chem.AssignStereochemistry(mol_bo, cleanIt=True, force=True)

    # PoseBusters v0.6.5 (redock) against the exact receptor atoms in pdb_text
    if rec_pdb_path is not None:
        pb_pass, pb_n_fail, pb_fails = run_posebusters_22(mol_bo, ref_3d_mol, rec_pdb_path)
    else:
        rec_only_lines = [ln for ln in lines[:first_het] if ln.startswith(("ATOM  ", "TER"))] + [
            "END"
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".pdb", encoding="utf-8", delete=False
        ) as tf:
            tf.write("\n".join(rec_only_lines) + "\n")
            tmp_rec = Path(tf.name)
        try:
            pb_pass, pb_n_fail, pb_fails = run_posebusters_22(mol_bo, ref_3d_mol, tmp_rec)
        finally:
            if tmp_rec.exists():
                tmp_rec.unlink()

    fmt_ok = (
        n_header_leaks == 0
        and n_ter == 2
        and n_ter_before_c == 2
        and chains == ["A", "B", "C"]
        and n_lig_res == 1
        and n_rec_heavy == 1476
        and n_rec_h == 0
    )
    return {
        "ok": bool(fmt_ok and stereo_res["stereo_ok"] and pb_pass),
        "fmt_ok": bool(fmt_ok),
        "pb_pass": bool(pb_pass),
        "pb_n_fail": int(pb_n_fail),
        "pb_fails": str(pb_fails),
        "stereo_ok": bool(stereo_res["stereo_ok"]),
        "n_bad_cip": int(stereo_res["n_bad_cip"]),
        "ez_ok": bool(stereo_res["ez_ok"]),
        "min_tet_vol_a3": stereo_res["min_tet_vol_a3"],
        "n_header_leaks": int(n_header_leaks),
        "n_ter": int(n_ter),
        "n_ter_before_c": int(n_ter_before_c),
        "n_rec_heavy": int(n_rec_heavy),
        "n_rec_h": int(n_rec_h),
        "chains": chains,
        "n_lig_res": int(n_lig_res),
        "mol_reloaded": mol_bo,
    }


# ---------------------------------------------------------------------------
# Receptor-Aware Tethered MMFF94s Soak Relief (5-Invariant Transactional Gate)
# ---------------------------------------------------------------------------


def _salt_bridge_distances_st(rec_st: gemmi.Structure, mol: Chem.Mol) -> dict[str, float]:
    conf = mol.GetConformer()
    n_pts = np.asarray(
        [
            [
                conf.GetAtomPosition(a.GetIdx()).x,
                conf.GetAtomPosition(a.GetIdx()).y,
                conf.GetAtomPosition(a.GetIdx()).z,
            ]
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 7
        ],
        dtype=np.float64,
    )
    out: dict[str, float] = {}
    for label, ch_id, resnum in (("B:ASP129", "B", 129), ("A:ASP83", "A", 83)):
        if len(n_pts) == 0:
            out[label] = 999.0
            continue
        od_pts: list[list[float]] = []
        ch = rec_st[0].find_chain(ch_id)
        if ch is not None:
            for res in ch:
                if res.seqid.num == resnum and res.name.strip().upper() in ("ASP", "ASH"):
                    for a in res.first_conformer():
                        if a.name.strip().upper() in ("OD1", "OD2"):
                            od_pts.append([float(a.pos.x), float(a.pos.y), float(a.pos.z)])
        if not od_pts:
            out[label] = 999.0
            continue
        od_arr = np.asarray(od_pts, dtype=np.float64)
        out[label] = float(np.min(np.linalg.norm(n_pts[:, None, :] - od_arr[None, :, :], axis=-1)))
    return out


def _extract_heavy_xyz_rvdw_from_st(
    st: gemmi.Structure, chains: set[str] | frozenset[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    pts: list[list[float]] = []
    rvdw: list[float] = []
    for ch in st[0]:
        if chains is not None and ch.name not in chains:
            continue
        for res in ch:
            for a in res.first_conformer():
                el = a.element.name.upper()
                if el in ("H", "D"):
                    continue
                pts.append([a.pos.x, a.pos.y, a.pos.z])
                rvdw.append(ELEM_RVDW.get(el, 1.70))
    if not pts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64), np.asarray(rvdw, dtype=np.float64)


def build_cofold_soak_structure(
    cofold_rec_st: gemmi.Structure,
    symwall_st: gemmi.Structure,
    water_soak_st: gemmi.Structure | None = None,
) -> gemmi.Structure:
    """Combine canonical 7H2O-aligned co-fold A/B + 6-span sym-wall D..I (+ conserved W)."""
    st = gemmi.Structure()
    model = gemmi.Model(1)
    for ch_id in ("A", "B"):
        ch = cofold_rec_st[0].find_chain(ch_id)
        if ch is not None:
            model.add_chain(ch.clone())
    for ch in symwall_st[0]:
        if ch.name in SYMWALL_CHAINS:
            model.add_chain(ch.clone())
    if water_soak_st is not None:
        w_ch = water_soak_st[0].find_chain(WATER_CHAIN)
        if w_ch is not None:
            model.add_chain(w_ch.clone())
    st.add_model(model)
    st.add_entity_types()
    return st


def _compute_hrel_mmff_strain_kcal(mol_noh: Chem.Mol) -> float | None:
    """Compute default production H-relaxed vacuum MMFF94s internal ligand strain.

    Evaluates single-point H-relaxed intramolecular strain in RDKit vacuum MMFF94s
    (`dielModel=1`, `dielConst=1.0`, heavy atoms fixed via `AddFixedPoint`, H relaxation
    `maxIts=300`) minus unconstrained MMFF94s minimization (`maxIts=500`):
    `strain = max(0.0, E_hrel - E_min)` in `kcal/mol`.

    Used by default (`soak_v2=False`) against `MAX_COFOLD_RAW_STRAIN_KCAL = 25.0` (Policy a
    raw gate) and `MAX_UNRELIEVED_STRAIN_KCAL = 50.0` (post-soak / fallback ceiling). Under
    opt-in `--soak-v2`, replaced by `_compute_covalent_stripped_strain_metrics`.

    Args:
        mol_noh: Heavy-atom RDKit ligand molecule with a 3D conformer (coordinates in Angstroms).

    Returns:
        Non-negative strain energy in `kcal/mol`, or `None` if MMFF94s parameterization fails.
    """
    try:
        m_h = Chem.AddHs(Chem.RemoveAllHs(Chem.Mol(mol_noh)), addCoords=True)
        props = AllChem.MMFFGetMoleculeProperties(m_h, mmffVariant="MMFF94s")
        if props is None:
            return None
        ff_h = AllChem.MMFFGetMoleculeForceField(m_h, props)
        if ff_h is None:
            return None
        for a in m_h.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff_h.AddFixedPoint(a.GetIdx())
        ff_h.Minimize(maxIts=300)
        e_hrel = float(ff_h.CalcEnergy())

        m_min = Chem.Mol(m_h)
        props_min = AllChem.MMFFGetMoleculeProperties(m_min, mmffVariant="MMFF94s")
        if props_min is None:
            return None
        ff_min = AllChem.MMFFGetMoleculeForceField(m_min, props_min)
        if ff_min is None:
            return None
        ff_min.Minimize(maxIts=500)
        e_min = float(ff_min.CalcEnergy())
        return max(0.0, e_hrel - e_min)
    except Exception:
        return None


def _compute_covalent_stripped_strain_metrics(
    mol_noh: Chem.Mol,
) -> dict[str, float | bool] | None:
    """Compute Calib-A covalent-stripped screened MMFF94s strain metrics for `--soak-v2`.

    Runs three-stage screened RDKit `MMFF94s` (`SetMMFFDielectricModel(2)` and
    `SetMMFFDielectricConstant(4.0)` on every `MMFFGetMoleculeProperties` call; all energies
    in `kcal/mol`, coordinates in Angstroms):

    1. Step A (`e_sp`): fix all heavy atoms via `AddFixedPoint`, relax hydrogens (`maxIts=300`),
       and evaluate pure intramolecular energy `e_sp`.
    2. Step B (`e_micro`): apply `0.08 A` flat-bottom heavy-atom positional constraints
       (`k = 200.0 kcal/(mol*A^2)`, `maxIts=300`) to strip stiff covalent bond/angle noise, then
       instantiate a FRESH unconstrained `MMFFGetMoleculeForceField` on `m_micro` to evaluate
       pure intramolecular `e_micro` with zero positional-restraint energy leakage.
    3. Step C (`e_free`): minimize unconstrained `m_free` (`maxIts=500`) from `m_micro`,
       recording local-basin convergence `free_converged = (rc == 0)`.

    Applies empirically calibrated Calib-A gates:
    `micro_conf_gate_kcal = 5.0 + 0.20 * N_HA`, `sp_per_ha_gate_kcal = 2.00`,
    `policy_a_strain_ok = (micro_conf_strain <= micro_conf_gate) and (sp_per_ha <= 2.00)`,
    and `unrelieved_strain_ok = (micro_conf_strain <= 2.0 * micro_conf_gate)`.

    Note:
        Unconstrained `m_free` minimizes from `m_micro` into its local conformational basin
        (no global conformer search), so barrier-separated local minima (e.g., cis-amide) are
        not globally enumerated.

    Args:
        mol_noh: RDKit ligand molecule with at least one 3D conformer (coordinates in Angstroms).

    Returns:
        Dictionary of strain metrics (`float` and `bool` values) or `None` if the molecule has
        no conformer, zero heavy atoms, or fails MMFF94s parameterization.
    """
    if mol_noh is None or mol_noh.GetNumConformers() == 0:
        return None
    m_base = Chem.RemoveAllHs(Chem.Mol(mol_noh))
    n_ha = sum(1 for a in m_base.GetAtoms() if a.GetAtomicNum() > 1)
    if n_ha <= 0:
        return None

    m_h = Chem.AddHs(m_base, addCoords=True)
    Chem.GetSymmSSSR(m_h)

    # Step A: H-relaxed single-point energy (heavy atoms fixed, zero restraint penalty)
    p_sp = AllChem.MMFFGetMoleculeProperties(m_h, mmffVariant="MMFF94s")
    if p_sp is None:
        return None
    p_sp.SetMMFFDielectricModel(SOAK_V2_DIEL_MODEL)
    p_sp.SetMMFFDielectricConstant(SOAK_V2_DIEL_CONST)
    ff_sp = AllChem.MMFFGetMoleculeForceField(m_h, p_sp)
    if ff_sp is None:
        return None
    for a in m_h.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff_sp.AddFixedPoint(a.GetIdx())
    ff_sp.Minimize(maxIts=300)
    e_sp = float(ff_sp.CalcEnergy())

    # Step B: 0.08 A flat-bottom heavy-atom micro-relaxation + fresh unconstrained evaluation
    m_micro = Chem.Mol(m_h)
    p_micro = AllChem.MMFFGetMoleculeProperties(m_micro, mmffVariant="MMFF94s")
    if p_micro is None:
        return None
    p_micro.SetMMFFDielectricModel(SOAK_V2_DIEL_MODEL)
    p_micro.SetMMFFDielectricConstant(SOAK_V2_DIEL_CONST)
    ff_micro = AllChem.MMFFGetMoleculeForceField(m_micro, p_micro)
    if ff_micro is None:
        return None
    for a in m_micro.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff_micro.MMFFAddPositionConstraint(
                a.GetIdx(), SOAK_V2_MICRO_SLACK_A, SOAK_V2_MICRO_K_KCAL
            )
    ff_micro.Minimize(maxIts=300)

    # Fresh unconstrained force field eliminates positional-restraint energy leakage
    p_micro_eval = AllChem.MMFFGetMoleculeProperties(m_micro, mmffVariant="MMFF94s")
    if p_micro_eval is None:
        return None
    p_micro_eval.SetMMFFDielectricModel(SOAK_V2_DIEL_MODEL)
    p_micro_eval.SetMMFFDielectricConstant(SOAK_V2_DIEL_CONST)
    ff_micro_eval = AllChem.MMFFGetMoleculeForceField(m_micro, p_micro_eval)
    if ff_micro_eval is None:
        return None
    e_micro = float(ff_micro_eval.CalcEnergy())

    # Step C: Unconstrained local-basin minimization
    m_free = Chem.Mol(m_micro)
    p_free = AllChem.MMFFGetMoleculeProperties(m_free, mmffVariant="MMFF94s")
    if p_free is None:
        return None
    p_free.SetMMFFDielectricModel(SOAK_V2_DIEL_MODEL)
    p_free.SetMMFFDielectricConstant(SOAK_V2_DIEL_CONST)
    ff_free = AllChem.MMFFGetMoleculeForceField(m_free, p_free)
    if ff_free is None:
        return None
    rc = int(ff_free.Minimize(maxIts=500))
    free_converged = rc == 0
    e_free = float(ff_free.CalcEnergy())

    sp_strain_kcal = max(0.0, e_sp - e_free)
    sp_strain_per_ha_kcal = sp_strain_kcal / float(n_ha)
    micro_conf_strain_kcal = max(0.0, e_micro - e_free)
    covalent_stripped_kcal = max(0.0, e_sp - e_micro)
    micro_conf_gate_kcal = (
        SOAK_V2_MICRO_CONF_INTERCEPT_KCAL + SOAK_V2_MICRO_CONF_SLOPE_KCAL_PER_HA * float(n_ha)
    )
    sp_per_ha_gate_kcal = SOAK_V2_SP_PER_HA_GATE_KCAL
    policy_a_strain_ok = bool(
        micro_conf_strain_kcal <= micro_conf_gate_kcal
        and sp_strain_per_ha_kcal <= sp_per_ha_gate_kcal
    )
    unrelieved_strain_ok = bool(micro_conf_strain_kcal <= 2.0 * micro_conf_gate_kcal)

    return {
        "n_heavy_atoms": float(n_ha),
        "e_sp_kcal": e_sp,
        "e_micro_kcal": e_micro,
        "e_free_kcal": e_free,
        "covalent_stripped_kcal": covalent_stripped_kcal,
        "sp_strain_kcal": sp_strain_kcal,
        "sp_strain_per_ha_kcal": sp_strain_per_ha_kcal,
        "micro_conf_strain_kcal": micro_conf_strain_kcal,
        "micro_conf_gate_kcal": micro_conf_gate_kcal,
        "sp_per_ha_gate_kcal": sp_per_ha_gate_kcal,
        "free_converged": free_converged,
        "policy_a_strain_ok": policy_a_strain_ok,
        "unrelieved_strain_ok": unrelieved_strain_ok,
    }


def _protonate_lig_in_place_ph48(mol_noh: Chem.Mol) -> Chem.Mol:
    """Protonate a 3D ligand for pH 4.8 soak relief while preserving exact mol_noh atom order.

    Mutates formal charges directly onto a copy of `mol_noh` (never returning `prot_2d`'s
    canonicalized atom order) so 0-motion heavy_rmsd, bond-stretch, and lig_rvdw arrays
    remain strictly index-aligned with `mol_raw` (PR1-01 fix).
    """
    try:
        smi = Chem.MolToSmiles(mol_noh, isomericSmiles=True, canonical=True)
        prot_2d, _q, _ = protonate_ligand_ph48(smi)
        if prot_2d.GetNumAtoms() != mol_noh.GetNumAtoms():
            return Chem.Mol(mol_noh)
        # Match via charge-neutralized graph preserving bond orders & aromaticity
        q_in = _neutralize_protonation_heavy(mol_noh)
        q_pr = _neutralize_protonation_heavy(prot_2d)
        match = q_in.GetSubstructMatch(q_pr, useChirality=True)
        if not match:
            match = q_in.GetSubstructMatch(q_pr, useChirality=False)
        if not match or len(match) != mol_noh.GetNumAtoms():
            return Chem.Mol(mol_noh)
        out = Chem.Mol(mol_noh)
        for pr_i, in_i in enumerate(match):
            pr_atom = prot_2d.GetAtomWithIdx(pr_i)
            out_atom = out.GetAtomWithIdx(in_i)
            out_atom.SetFormalCharge(int(pr_atom.GetFormalCharge()))
            out_atom.SetNumExplicitHs(int(pr_atom.GetNumExplicitHs()))
            out_atom.SetNoImplicit(bool(pr_atom.GetNoImplicit()))
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return Chem.Mol(mol_noh)


def _prepare_ph48_soak_shell_mol(pdb_block: str, *, his51_state: str = "hid") -> Chem.Mol:
    """Parse frozen pocket shell preserving ZIKV pH 4.8 formal charges per residue (RC-O02 fix).

    Computes hydrogen presence PER RESIDUE (`res_has_hs`) so mixed shells combining 0-H
    co-folded protein Chains A/B + 0-H symmetry wall Chains D..I with H-bearing Chain W
    conserved waters NEVER lock 0-H protein atoms as `NoImplicit=True` radicals.

    Args:
        pdb_block: PDB text for the extracted pocket shell.
        his51_state: Protonation state for 0-H catalytic ``B:HIS51`` (``"hid"`` default neutral
            replay state, or opt-in ``"hip"`` doubly protonated ``+1`` imidazolium).

    Raises:
        ValueError: If ``his51_state`` is not ``"hid"`` or ``"hip"``.
        RuntimeError: If RDKit fails to parse or sanitize the pocket shell.
    """
    his51_norm = his51_state.strip().lower()
    if his51_norm not in VALID_HIS51_STATES:
        msg = f"Invalid his51_state={his51_state!r}; expected one of {VALID_HIS51_STATES}"
        raise ValueError(msg)
    raw = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=False)
    if raw is None:
        raw = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    if raw is None:
        msg = "RDKit failed to parse frozen soak pocket shell"
        raise RuntimeError(msg)

    rw = Chem.RWMol(raw)
    by_res: dict[tuple[str, int, str], dict[str, int]] = {}
    for a in rw.GetAtoms():
        inf = a.GetPDBResidueInfo()
        if inf is None:
            continue
        key = (
            inf.GetChainId().strip(),
            inf.GetResidueNumber(),
            inf.GetResidueName().strip().upper(),
        )
        by_res.setdefault(key, {})[inf.GetName().strip().upper()] = a.GetIdx()

    res_has_hs_map: dict[tuple[str, int, str], bool] = {}
    for key, amap in by_res.items():
        res_has_hs_map[key] = any(
            rw.GetAtomWithIdx(idx).GetAtomicNum() == 1
            or any(nb.GetAtomicNum() == 1 for nb in rw.GetAtomWithIdx(idx).GetNeighbors())
            for idx in amap.values()
        )

    for (ch, rnum, rname), amap in by_res.items():
        res_has_hs = res_has_hs_map[(ch, rnum, rname)]
        if rname == "ASP" and "OD1" in amap and "OD2" in amap:
            od1, od2 = rw.GetAtomWithIdx(amap["OD1"]), rw.GetAtomWithIdx(amap["OD2"])
            hs = sum(1 for a in (od1, od2) for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1)
            if hs == 0:
                od2.SetFormalCharge(-1)
                od2.SetNoImplicit(True)
        elif rname == "GLU" and "OE1" in amap and "OE2" in amap:
            oe1, oe2 = rw.GetAtomWithIdx(amap["OE1"]), rw.GetAtomWithIdx(amap["OE2"])
            hs = sum(1 for a in (oe1, oe2) for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1)
            if hs == 0:
                oe2.SetFormalCharge(-1)
                oe2.SetNoImplicit(True)
        elif rname == "HIS" and {"ND1", "CE1", "NE2"}.issubset(amap):
            nd1 = rw.GetAtomWithIdx(amap["ND1"])
            ce1 = rw.GetAtomWithIdx(amap["CE1"])
            ne2 = rw.GetAtomWithIdx(amap["NE2"])
            b_nd = rw.GetBondBetweenAtoms(nd1.GetIdx(), ce1.GetIdx())
            b_ne = rw.GetBondBetweenAtoms(ne2.GetIdx(), ce1.GetIdx())
            if res_has_hs:
                hd1 = any(nb.GetAtomicNum() == 1 for nb in nd1.GetNeighbors())
                he2 = any(nb.GetAtomicNum() == 1 for nb in ne2.GetNeighbors())
                if hd1 and not he2:
                    if b_nd is not None:
                        b_nd.SetBondType(Chem.BondType.SINGLE)
                    if b_ne is not None:
                        b_ne.SetBondType(Chem.BondType.DOUBLE)
                    nd1.SetFormalCharge(0)
                    ne2.SetFormalCharge(0)
                elif he2 and not hd1:
                    if b_nd is not None:
                        b_nd.SetBondType(Chem.BondType.DOUBLE)
                    if b_ne is not None:
                        b_ne.SetBondType(Chem.BondType.SINGLE)
                    nd1.SetFormalCharge(0)
                    ne2.SetFormalCharge(0)
                elif hd1 and he2:
                    if b_nd is not None:
                        b_nd.SetBondType(Chem.BondType.DOUBLE)
                    if b_ne is not None:
                        b_ne.SetBondType(Chem.BondType.SINGLE)
                    nd1.SetFormalCharge(1)
                    ne2.SetFormalCharge(0)
            elif ch == "B" and rnum == 51:
                if his51_norm == "hip":
                    # Opt-in --his51-state hip: doubly protonated +1 imidazolium HIP on 0-H B:HIS51
                    if b_nd is not None:
                        b_nd.SetBondType(Chem.BondType.DOUBLE)
                    if b_ne is not None:
                        b_ne.SetBondType(Chem.BondType.SINGLE)
                    nd1.SetFormalCharge(1)
                    ne2.SetFormalCharge(0)
                    nd1.SetNoImplicit(False)
                    ne2.SetNoImplicit(False)
                else:
                    # Catalytic NS3:HIS51 is neutral HID at pH 4.8 (H on ND1, lone pair on NE2)
                    if b_nd is not None:
                        b_nd.SetBondType(Chem.BondType.SINGLE)
                    if b_ne is not None:
                        b_ne.SetBondType(Chem.BondType.DOUBLE)
                    nd1.SetFormalCharge(0)
                    ne2.SetFormalCharge(0)
                    ne2.SetNoImplicit(True)
        elif not res_has_hs and rname == "LYS" and "NZ" in amap:
            rw.GetAtomWithIdx(amap["NZ"]).SetFormalCharge(1)
        elif not res_has_hs and rname == "ARG" and "NH2" in amap:
            nh2 = rw.GetAtomWithIdx(amap["NH2"])
            if any(b.GetBondType() == Chem.BondType.DOUBLE for b in nh2.GetBonds()):
                nh2.SetFormalCharge(1)
        if "OXT" in amap:
            oxt = rw.GetAtomWithIdx(amap["OXT"])
            if not any(nb.GetAtomicNum() == 1 for nb in oxt.GetNeighbors()):
                oxt.SetFormalCharge(-1)
                oxt.SetNoImplicit(True)

    # Lock NoImplicit ONLY on non-backbone-cut atoms belonging to ALREADY-protonated residues
    for a in rw.GetAtoms():
        inf = a.GetPDBResidueInfo()
        if inf is None:
            continue
        key = (
            inf.GetChainId().strip(),
            inf.GetResidueNumber(),
            inf.GetResidueName().strip().upper(),
        )
        if res_has_hs_map.get(key, False) and inf.GetName().strip().upper() not in ("N", "C"):
            a.SetNoImplicit(True)

    mol_fixed = rw.GetMol()
    try:
        Chem.SanitizeMol(mol_fixed)
    except Exception:
        # Fallback if a non-canonical co-fold residue has unusual valence
        mol_fixed = Chem.MolFromPDBBlock(pdb_block, sanitize=True, removeHs=False)
        if mol_fixed is None:
            mol_fixed = Chem.MolFromPDBBlock(pdb_block, sanitize=True, removeHs=True)
        if mol_fixed is None:
            msg = "RDKit failed to sanitize frozen soak pocket shell"
            raise RuntimeError(msg) from None
        return Chem.AddHs(mol_fixed, addCoords=True)

    # Add Hs to ALL atoms of 0-H residues + backbone cut atoms (N/C) of pre-protonated residues
    add_h_idxs: list[int] = []
    for a in mol_fixed.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        inf = a.GetPDBResidueInfo()
        if inf is None:
            add_h_idxs.append(a.GetIdx())
            continue
        key = (
            inf.GetChainId().strip(),
            inf.GetResidueNumber(),
            inf.GetResidueName().strip().upper(),
        )
        if not res_has_hs_map.get(key, False) or inf.GetName().strip().upper() in ("N", "C"):
            add_h_idxs.append(a.GetIdx())
    return (
        Chem.AddHs(mol_fixed, addCoords=True, onlyOnAtoms=add_h_idxs) if add_h_idxs else mol_fixed
    )


def _build_soak_shell_mol(
    mol_ref: Chem.Mol,
    soak_st: gemmi.Structure,
    *,
    shell_radius_a: float = 7.0,
    water_clash_cutoff_a: float = 2.2,
    his51_state: str = "hid",
) -> tuple[Chem.Mol, dict[str, Any]]:
    """Extract and pH 4.8-protonate the frozen pocket shell within `shell_radius_a` of `mol_ref`.

    Args:
        mol_ref: Reference ligand molecule whose heavy atoms define the shell inclusion sphere.
        soak_st: Receptor + symmetry-wall + water structure in Angstroms.
        shell_radius_a: Heavy-atom residue inclusion radius in Angstroms (default `7.0`).
        water_clash_cutoff_a: Waters closer than this distance in Angstroms are pruned (`2.2`).

    Returns:
        Tuple `(shell_mol, shell_meta)` with the protonated RDKit shell and counts metadata.
    """
    lig_xyz = get_heavy_coords(mol_ref)
    sub = gemmi.Structure()
    model = gemmi.Model(1)
    chains_in_shell: set[str] = set()
    n_waters_kept = 0
    n_res_shell = 0

    for ch in soak_st[0]:
        new_ch = gemmi.Chain(ch.name)
        for res in ch:
            pts = np.array(
                [
                    [a.pos.x, a.pos.y, a.pos.z]
                    for a in res.first_conformer()
                    if a.element.name.upper() not in ("H", "D")
                ],
                dtype=np.float64,
            )
            if len(pts) == 0:
                continue
            dmin = float(np.min(np.linalg.norm(pts[:, None, :] - lig_xyz[None, :, :], axis=-1)))
            if dmin > shell_radius_a:
                continue
            if ch.name == WATER_CHAIN or res.name.strip().upper() == "HOH":
                if dmin < water_clash_cutoff_a:
                    continue
                n_waters_kept += 1
            new_ch.add_residue(res.clone())
            n_res_shell += 1
        if len(new_ch) > 0:
            chains_in_shell.add(ch.name)
            model.add_chain(new_ch)
    sub.add_model(model)

    pdb_block = sub.make_pdb_string()
    shell_mol = _prepare_ph48_soak_shell_mol(pdb_block, his51_state=his51_state)
    meta: dict[str, Any] = {
        "n_shell_residues": n_res_shell,
        "n_waters_kept": n_waters_kept,
        "chains_in_shell": sorted(chains_in_shell),
    }
    if his51_state.strip().lower() != "hid":
        meta["his51_state"] = his51_state.strip().lower()
    return shell_mol, meta


def _active_site_polar_contacts_st(
    rec_st: gemmi.Structure,
    mol: Chem.Mol,
) -> dict[str, float]:
    """Compute minimum ligand-polar (N/O) to active-site residue polar (N/O) heavy-atom distances.

    Monitors all 7 key ZIKV NS2B-NS3 active-site residues: `B:ASP129`, `A:ASP83`, `B:SER135`,
    `B:GLY151`, `B:HIS51`, `B:TYR161`, and `B:TYR130`.

    Args:
        rec_st: Receptor structure containing Chains A and B in Angstroms.
        mol: Ligand RDKit molecule with a 3D conformer in Angstroms.

    Returns:
        Mapping from residue label (e.g. `"B:SER135"`) to minimum polar heavy-atom distance in
        Angstroms (`999.0` if either side lacks polar heavy atoms).
    """
    conf = mol.GetConformer()
    lig_polar_pts = np.asarray(
        [
            [
                conf.GetAtomPosition(a.GetIdx()).x,
                conf.GetAtomPosition(a.GetIdx()).y,
                conf.GetAtomPosition(a.GetIdx()).z,
            ]
            for a in mol.GetAtoms()
            if a.GetAtomicNum() in (7, 8)
        ],
        dtype=np.float64,
    )
    out: dict[str, float] = {}
    for label, ch_id, resnum, polar_names in SOAK_V2_ACTIVE_SITE_RESIDUES:
        if len(lig_polar_pts) == 0:
            out[label] = 999.0
            continue
        res_pts: list[list[float]] = []
        ch = rec_st[0].find_chain(ch_id)
        if ch is not None:
            for res in ch:
                if res.seqid.num == resnum:
                    for a in res.first_conformer():
                        aname = a.name.strip().upper()
                        el = a.element.name.upper()
                        if aname in polar_names or el in ("N", "O"):
                            res_pts.append([float(a.pos.x), float(a.pos.y), float(a.pos.z)])
        if not res_pts:
            out[label] = 999.0
            continue
        res_arr = np.asarray(res_pts, dtype=np.float64)
        out[label] = float(
            np.min(np.linalg.norm(lig_polar_pts[:, None, :] - res_arr[None, :, :], axis=-1))
        )
    return out


def _check_active_site_hbonds_v2(
    rec_st: gemmi.Structure,
    mol_raw: Chem.Mol,
    mol_rel: Chem.Mol,
) -> dict[str, Any]:
    """Evaluate expanded 7-residue active-site H-bond and salt-bridge guard for `--soak-v2`.

    Blocks:
    - Residue-level polar heavy-atom contact loss (`d_raw <= 3.50 A` and `d_rel > 3.70 A`)
      across `B:ASP129`, `A:ASP83`, `B:SER135`, `B:GLY151`, `B:HIS51`, `B:TYR161`, `B:TYR130`.
    - Salt-bridge contact loss (`sb_raw <= 3.50 A` and `sb_rel > 3.70 A`) or severe
      salt-bridge lengthening (`sb_raw <= 3.30 A` and `sb_rel > 3.60 A`) on `B:ASP129`/`A:ASP83`.

    Args:
        rec_st: Receptor structure containing Chains A and B in Angstroms.
        mol_raw: Pre-soak ligand molecule with a 3D conformer.
        mol_rel: Post-soak ligand molecule with a 3D conformer.

    Returns:
        Dictionary with `inv5_hbonds_ok`, `sb_broken`, `polar_contact_lost_residues`,
        `salt_bridge_lengthened_residues`, and per-residue distance maps in Angstroms.
    """
    sb_raw = _salt_bridge_distances_st(rec_st, mol_raw)
    sb_rel = _salt_bridge_distances_st(rec_st, mol_rel)
    polar_raw = _active_site_polar_contacts_st(rec_st, mol_raw)
    polar_rel = _active_site_polar_contacts_st(rec_st, mol_rel)

    sb_broken = any(
        sb_raw[k] <= SOAK_V2_POLAR_CONTACT_RAW_MAX_A and sb_rel[k] > SOAK_V2_POLAR_CONTACT_REL_MAX_A
        for k in ("B:ASP129", "A:ASP83")
    )
    sb_lengthened = [
        k
        for k in ("B:ASP129", "A:ASP83")
        if sb_raw[k] <= SOAK_V2_SALT_BRIDGE_LEN_RAW_MAX_A
        and sb_rel[k] > SOAK_V2_SALT_BRIDGE_LEN_REL_MAX_A
    ]
    polar_lost = [
        label
        for label, _, _, _ in SOAK_V2_ACTIVE_SITE_RESIDUES
        if polar_raw[label] <= SOAK_V2_POLAR_CONTACT_RAW_MAX_A
        and polar_rel[label] > SOAK_V2_POLAR_CONTACT_REL_MAX_A
    ]
    inv5_ok = (not sb_broken) and (len(polar_lost) == 0) and (len(sb_lengthened) == 0)
    return {
        "inv5_hbonds_ok": bool(inv5_ok),
        "sb_broken": bool(sb_broken),
        "polar_contact_lost_residues": polar_lost,
        "salt_bridge_lengthened_residues": sb_lengthened,
        "sb_raw_A": sb_raw,
        "sb_rel_A": sb_rel,
        "polar_raw_A": polar_raw,
        "polar_rel_A": polar_rel,
    }


def _check_bond_stretch_and_repair(
    mol_raw: Chem.Mol,
    mol_rel: Chem.Mol,
    *,
    max_stretch_a: float = MAX_BOND_STRETCH_A,
) -> dict[str, Any]:
    """Split truthful `< 0.08 A` bond-stretch check from MMFF94s ideal-length repair verification.

    Computes `inv2_bond_lt008 = (max_bond_stretch < max_stretch_a)` truthfully regardless of
    `allow_bond_repair`. When any heavy-heavy covalent bond changes by `>= max_stretch_a`,
    verifies against MMFF94s ideal bond length `r0` that EVERY such bond moved strictly closer
    to equilibrium (`|d_rel - r0| < |d_raw - r0|`).

    Args:
        mol_raw: Pre-soak ligand molecule with a 3D conformer in Angstroms.
        mol_rel: Post-soak ligand molecule (atom-order aligned with `mol_raw`) in Angstroms.
        max_stretch_a: Maximum non-repair bond stretch threshold in Angstroms (default `0.08`).

    Returns:
        Dictionary containing `max_bond_stretch_A`, `inv2_bond_lt008`, `inv2_bond_repaired`,
        and `stretched_bonds` per-bond audit entries.
    """
    raw_noh = Chem.RemoveAllHs(Chem.Mol(mol_raw))
    rel_noh = Chem.RemoveAllHs(Chem.Mol(mol_rel))
    c_raw = raw_noh.GetConformer()
    c_rel = rel_noh.GetConformer()

    max_delta = 0.0
    large_changes: list[tuple[int, int, float, float, float]] = []
    for bond in raw_noh.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if raw_noh.GetAtomWithIdx(i).GetAtomicNum() <= 1:
            continue
        if raw_noh.GetAtomWithIdx(j).GetAtomicNum() <= 1:
            continue
        d_raw = float(c_raw.GetAtomPosition(i).Distance(c_raw.GetAtomPosition(j)))
        d_rel = float(c_rel.GetAtomPosition(i).Distance(c_rel.GetAtomPosition(j)))
        delta = abs(d_rel - d_raw)
        max_delta = max(max_delta, delta)
        if delta >= max_stretch_a:
            large_changes.append((i, j, d_raw, d_rel, delta))

    inv2_bond_lt008 = bool(max_delta < max_stretch_a)
    if not large_changes:
        return {
            "max_bond_stretch_A": float(max_delta),
            "inv2_bond_lt008": inv2_bond_lt008,
            "inv2_bond_repaired": False,
            "stretched_bonds": [],
        }

    m_mmff = Chem.AddHs(_protonate_lig_in_place_ph48(raw_noh), addCoords=True)
    Chem.GetSymmSSSR(m_mmff)
    props = AllChem.MMFFGetMoleculeProperties(m_mmff, mmffVariant="MMFF94s")
    details: list[dict[str, Any]] = []
    all_repaired = True
    for i, j, d_raw, d_rel, delta in large_changes:
        params = props.GetMMFFBondStretchParams(m_mmff, i, j) if props is not None else None
        if params is None:
            all_repaired = False
            details.append(
                {
                    "atoms": [i, j],
                    "d_raw_A": round(d_raw, 4),
                    "d_rel_A": round(d_rel, 4),
                    "r0_A": None,
                    "delta_A": round(delta, 4),
                    "repaired": False,
                }
            )
            continue
        r0 = float(params[2])
        repaired = bool(abs(d_rel - r0) < abs(d_raw - r0))
        if not repaired:
            all_repaired = False
        details.append(
            {
                "atoms": [i, j],
                "d_raw_A": round(d_raw, 4),
                "d_rel_A": round(d_rel, 4),
                "r0_A": round(r0, 4),
                "delta_A": round(delta, 4),
                "repaired": repaired,
            }
        )

    return {
        "max_bond_stretch_A": float(max_delta),
        "inv2_bond_lt008": inv2_bond_lt008,
        "inv2_bond_repaired": bool(all_repaired),
        "stretched_bonds": details,
    }


def _compute_complete_pairlist_delta_e_inter_kcal(
    mol_raw: Chem.Mol,
    mol_rel: Chem.Mol,
    soak_st: gemmi.Structure,
    *,
    shell_radius_a: float = 7.0,
    water_clash_cutoff_a: float = 2.2,
    diel_model: int = SOAK_V2_DIEL_MODEL,
    diel_const: float = SOAK_V2_DIEL_CONST,
    nonbonded_thresh_a: float = SOAK_V2_COMPLETE_PAIRLIST_THRESH_A,
    h_relax_max_its: int = 200,
    his51_state: str = "hid",
) -> dict[str, float]:
    """Evaluate H-relaxed `delta_E_inter = E_inter(rel) - E_inter(raw)` on an identical pairlist.

    Builds the frozen pH 4.8 pocket shell ONCE around `mol_raw` and evaluates both `mol_raw`
    and `mol_rel` with `nonBondedThresh=100.0 A` under screened MMFF94s (`dielModel=2, D=4.0`),
    eliminating `10.0 A` pairlist-boundary discontinuity artifacts. Ligand hydrogens are
    relaxed inside the frozen shell + frozen ligand heavy atoms before decomposing
    `E_inter = E_combo - E_shell - E_lig_intra` in `kcal/mol`.

    Args:
        mol_raw: Pre-soak ligand molecule with a 3D conformer in Angstroms.
        mol_rel: Post-soak ligand molecule with a 3D conformer in Angstroms.
        soak_st: Receptor + symmetry-wall + water structure in Angstroms.
        shell_radius_a: Shell residue inclusion radius around `mol_raw` in Angstroms (`7.0`).
        water_clash_cutoff_a: Water pruning cutoff around `mol_raw` in Angstroms (`2.2`).
        diel_model: RDKit MMFF dielectric model (`2` = distance-dependent).
        diel_const: RDKit MMFF dielectric constant (`4.0`).
        nonbonded_thresh_a: Complete-pairlist nonbonded cutoff in Angstroms (`100.0`).
        h_relax_max_its: Maximum BFGS iterations for ligand H relaxation (`200`).

    Returns:
        Dictionary of energies (`kcal/mol`): `e_inter_raw_kcal`, `e_inter_rel_kcal`,
        `delta_e_inter_kcal`, `e_intra_raw_kcal`, `e_intra_rel_kcal`, `delta_e_intra_kcal`,
        `intra_strain_relief_kcal`, and `nonbonded_thresh_A`.

    Raises:
        RuntimeError: If MMFF94s parameterization or force-field construction fails.
    """
    shell_mol, _ = _build_soak_shell_mol(
        mol_raw,
        soak_st,
        shell_radius_a=shell_radius_a,
        water_clash_cutoff_a=water_clash_cutoff_a,
        his51_state=his51_state,
    )
    n_rec = shell_mol.GetNumAtoms()

    def _make_props(mol_obj: Chem.Mol) -> Any:
        Chem.GetSymmSSSR(mol_obj)
        props = AllChem.MMFFGetMoleculeProperties(mol_obj, mmffVariant="MMFF94s")
        if props is None:
            msg = "MMFF94s parameterization failed during complete-pairlist dE_inter evaluation"
            raise RuntimeError(msg)
        props.SetMMFFDielectricModel(int(diel_model))
        props.SetMMFFDielectricConstant(float(diel_const))
        return props

    e_shell = 0.0
    if n_rec > 0:
        p_shell = _make_props(shell_mol)
        ff_shell = AllChem.MMFFGetMoleculeForceField(
            shell_mol,
            p_shell,
            nonBondedThresh=float(nonbonded_thresh_a),
            ignoreInterfragInteractions=False,
        )
        if ff_shell is None:
            msg = "MMFF94s shell force-field construction failed during dE_inter evaluation"
            raise RuntimeError(msg)
        e_shell = float(ff_shell.CalcEnergy())

    def _eval_pose(mol_pose: Chem.Mol) -> tuple[float, float]:
        lig_ph48 = _protonate_lig_in_place_ph48(Chem.RemoveAllHs(Chem.Mol(mol_pose)))
        lig_h = Chem.AddHs(lig_ph48, addCoords=True)
        if n_rec == 0:
            p_lig = _make_props(lig_h)
            ff_lig = AllChem.MMFFGetMoleculeForceField(
                lig_h,
                p_lig,
                nonBondedThresh=float(nonbonded_thresh_a),
                ignoreInterfragInteractions=False,
            )
            if ff_lig is None:
                msg = "MMFF94s ligand force-field construction failed during dE_inter evaluation"
                raise RuntimeError(msg)
            for a in lig_h.GetAtoms():
                if a.GetAtomicNum() > 1:
                    ff_lig.AddFixedPoint(a.GetIdx())
            ff_lig.Minimize(maxIts=h_relax_max_its)
            return 0.0, float(ff_lig.CalcEnergy())

        combo = Chem.CombineMols(shell_mol, lig_h)
        p_combo = _make_props(combo)
        ff_combo = AllChem.MMFFGetMoleculeForceField(
            combo,
            p_combo,
            nonBondedThresh=float(nonbonded_thresh_a),
            ignoreInterfragInteractions=False,
        )
        if ff_combo is None:
            msg = "MMFF94s supermolecule force-field construction failed during dE_inter evaluation"
            raise RuntimeError(msg)
        for i in range(n_rec):
            ff_combo.AddFixedPoint(i)
        for i in range(n_rec, combo.GetNumAtoms()):
            if combo.GetAtomWithIdx(i).GetAtomicNum() > 1:
                ff_combo.AddFixedPoint(i)
        ff_combo.Minimize(maxIts=h_relax_max_its)
        e_combo = float(ff_combo.CalcEnergy())

        c_combo = combo.GetConformer()
        c_lig = lig_h.GetConformer()
        for idx in range(lig_h.GetNumAtoms()):
            c_lig.SetAtomPosition(idx, c_combo.GetAtomPosition(n_rec + idx))

        p_lig = _make_props(lig_h)
        ff_lig = AllChem.MMFFGetMoleculeForceField(
            lig_h,
            p_lig,
            nonBondedThresh=float(nonbonded_thresh_a),
            ignoreInterfragInteractions=False,
        )
        if ff_lig is None:
            msg = "MMFF94s ligand force-field construction failed during dE_inter evaluation"
            raise RuntimeError(msg)
        e_lig = float(ff_lig.CalcEnergy())
        return float(e_combo - e_shell - e_lig), e_lig

    e_inter_raw, e_intra_raw = _eval_pose(mol_raw)
    e_inter_rel, e_intra_rel = _eval_pose(mol_rel)
    return {
        "e_inter_raw_kcal": e_inter_raw,
        "e_inter_rel_kcal": e_inter_rel,
        "delta_e_inter_kcal": e_inter_rel - e_inter_raw,
        "e_intra_raw_kcal": e_intra_raw,
        "e_intra_rel_kcal": e_intra_rel,
        "delta_e_intra_kcal": e_intra_rel - e_intra_raw,
        "intra_strain_relief_kcal": max(0.0, e_intra_raw - e_intra_rel),
        "nonbonded_thresh_A": float(nonbonded_thresh_a),
    }


def relax_ligand_in_soak_structure_mmff94s(
    mol_raw: Chem.Mol,
    soak_st: gemmi.Structure,
    *,
    shell_radius_a: float = 7.0,
    water_clash_cutoff_a: float = 2.2,
    tether_wall_a: float = SOAK_TETHER_WALL_A,
    tether_k_kcal: float = SOAK_TETHER_K,
    max_its: int = 150,
    diel_model: int = 1,
    diel_const: float = 1.0,
    his51_state: str = "hid",
) -> tuple[Chem.Mol, float, float, dict[str, Any]]:
    """Relax a ligand with all-MMFF94s inside a frozen pH 4.8 A/B/D..I/W pocket shell.

    Extracts residues within `shell_radius_a` (default `7.0 A`, pruning `Chain W` waters
    closer than `water_clash_cutoff_a = 2.2 A`), applies per-residue pH 4.8 protonation to the
    shell and in-place pH 4.8 protonation to the ligand, freezes all shell atoms via
    `AddFixedPoint` (asserting `0.00e+00 A` receptor drift), and runs RDKit C++ BFGS
    (`maxIts=150`, `nonBondedThresh=10.0 A`, `ignoreInterfragInteractions=False`) with
    flat-bottom heavy-atom positional constraints (`k = 80.0 kcal/(mol*A^2)`, two-pass caller
    schedule `tether_wall_a = 0.20 A -> 0.45 A`). Only relaxed heavy-atom coordinates are
    copied back onto `mol_raw` so official SMILES formal charges and atom order are preserved.

    Default production uses RDKit vacuum electrostatics (`diel_model=1, diel_const=1.0`).
    Opt-in `--soak-v2` passes `diel_model=2, diel_const=4.0` (setting BOTH
    `SetMMFFDielectricModel(2)` and `SetMMFFDielectricConstant(4.0)`).

    Args:
        mol_raw: Input heavy-atom RDKit ligand molecule in Angstroms.
        soak_st: Frozen soak environment (`A/B` protein + `D..I` sym-wall + optional `W` waters).
        shell_radius_a: Residue inclusion cutoff around `mol_raw` heavy atoms in Angstroms.
        water_clash_cutoff_a: Minimum heavy-atom distance in Angstroms to retain a `Chain W` water.
        tether_wall_a: Flat-bottom restraint radius in Angstroms (`0.20` Pass 1 / `0.45` Pass 2).
        tether_k_kcal: Harmonic tether force constant outside the wall in `kcal/(mol*A^2)`.
        max_its: Maximum RDKit MMFF94s BFGS minimization iterations (`150`).
        diel_model: RDKit MMFF dielectric model (`1` = constant vacuum default, `2` = distance).
        diel_const: RDKit MMFF dielectric constant (`1.0` default, `4.0` under `--soak-v2`).

    Returns:
        Tuple `(mol_rel, energy_raw, energy_rel, meta)` where `energy_raw` and `energy_rel` are
        supermolecule MMFF94s energies in `kcal/mol` (`energy_raw` unrestrained, `energy_rel`
        post-minimization with flat-bottom restraints attached).

    Raises:
        RuntimeError: If MMFF94s parameterization or force-field construction fails.
    """
    shell_mol, shell_meta = _build_soak_shell_mol(
        mol_raw,
        soak_st,
        shell_radius_a=shell_radius_a,
        water_clash_cutoff_a=water_clash_cutoff_a,
        his51_state=his51_state,
    )
    lig_ph48 = _protonate_lig_in_place_ph48(Chem.RemoveAllHs(Chem.Mol(mol_raw)))
    lig_h = Chem.AddHs(lig_ph48, addCoords=True)
    combo = Chem.CombineMols(shell_mol, lig_h)
    Chem.GetSymmSSSR(combo)

    props = AllChem.MMFFGetMoleculeProperties(combo, mmffVariant="MMFF94s")
    if props is None:
        msg = "MMFF94s parameterization failed on soak shell + ligand"
        raise RuntimeError(msg)
    if diel_model != 1 or diel_const != 1.0:
        props.SetMMFFDielectricModel(int(diel_model))
        props.SetMMFFDielectricConstant(float(diel_const))
    ff = AllChem.MMFFGetMoleculeForceField(
        combo, props, nonBondedThresh=10.0, ignoreInterfragInteractions=False
    )
    if ff is None:
        msg = "MMFF94s force-field construction failed"
        raise RuntimeError(msg)

    n_rec = shell_mol.GetNumAtoms()
    for i in range(n_rec):
        ff.AddFixedPoint(i)

    energy_raw = float(ff.CalcEnergy())
    for i in range(n_rec, combo.GetNumAtoms()):
        if combo.GetAtomWithIdx(i).GetAtomicNum() > 1:
            ff.MMFFAddPositionConstraint(i, tether_wall_a, tether_k_kcal)
    ff.Minimize(maxIts=max_its)
    energy_rel = float(ff.CalcEnergy())

    c_out = combo.GetConformer()
    s_conf = shell_mol.GetConformer()
    max_rec_drift = max(
        (c_out.GetAtomPosition(i).Distance(s_conf.GetAtomPosition(i)) for i in range(n_rec)),
        default=0.0,
    )
    assert max_rec_drift == 0.0, f"Frozen soak shell drifted by {max_rec_drift:.3e} A!"

    # Transfer ONLY relaxed heavy-atom 3D coordinates back onto mol_raw so serialized PDBs
    # preserve exact mol_raw atom order and official TEST-BLINDED.csv formal charges (PR1-01 fix).
    mol_rel = Chem.RemoveAllHs(Chem.Mol(mol_raw))
    c_rel = mol_rel.GetConformer()
    n_heavy_lig = mol_rel.GetNumAtoms()
    for i in range(n_heavy_lig):
        c_rel.SetAtomPosition(i, c_out.GetAtomPosition(n_rec + i))

    meta: dict[str, Any] = {
        "n_shell_residues": shell_meta["n_shell_residues"],
        "n_waters_kept": shell_meta["n_waters_kept"],
        "chains_in_shell": shell_meta["chains_in_shell"],
        "max_receptor_drift_A": float(max_rec_drift),
    }
    if diel_model != 1 or diel_const != 1.0:
        meta["diel_model"] = int(diel_model)
        meta["diel_const"] = float(diel_const)
    if "his51_state" in shell_meta:
        meta["his51_state"] = shell_meta["his51_state"]
    return mol_rel, energy_raw, energy_rel, meta


def transactional_soak_relief(
    mol_raw: Chem.Mol,
    rec_st: gemmi.Structure,
    rec_lines: list[str],
    soak_st: gemmi.Structure,
    expected_smiles: str,
    ref_3d_mol: Chem.Mol,
    *,
    tether_wall_a: float = SOAK_TETHER_WALL_A,
    max_heavy_rmsd_a: float = MAX_SOAK_HEAVY_RMSD_A,
    allow_bond_repair: bool = False,
    soak_v2: bool = False,
    his51_state: str = "hid",
) -> tuple[bool, Chem.Mol, str, dict[str, Any]]:
    """Run tethered all-MMFF94s soak relief guarded by transactional rollback and PB-27.

    Callers invoke this in a two-pass schedule: Pass 1 (`tether_wall_a=0.20 A`,
    `max_heavy_rmsd_a=0.25 A`, `k=80.0 kcal/(mol*A^2)`) escalating to Pass 2
    (`tether_wall_a=0.45 A`, `max_heavy_rmsd_a=0.45 A`, `allow_bond_repair=True`), followed
    downstream by the `MAX_UNRELIEVED_STRAIN_KCAL = 50.0 kcal/mol` ceiling.

    Default production (`soak_v2=False`) uses vacuum `MMFF94s` (`dielModel=1, dielConst=1.0`)
    and enforces 6 rollback predicates:
    1. `inv1_pb`: Reloaded `flavor=4` PDB passes 27/27 PoseBusters (redock) + format + stereo.
    2. `inv2_bond`: `max_bond_stretch < 0.08 A`, bypassed (`True`) when `allow_bond_repair=True`.
    3. `inv3_vdw`: `vdw_rel >= min(0.78, vdw_raw)` and `sym_vdw_rel >= min(0.75, sym_vdw_raw)`.
    4. `inv4_energy`: Total supermolecule energy non-increasing (`energy_rel <= energy_raw + 1e-6`).
    5. `inv5_sb`: Any ligand nitrogen (`AtomicNum==7`) to `B:ASP129`/`A:ASP83` `OD1/OD2` must
       not cross the `<= 3.50 A -> > 3.70 A` deadband.
    6. `inv_rmsd`: Heavy-atom RMSD vs `mol_raw` `<= max_heavy_rmsd_a`.

    Opt-in `--soak-v2` (`soak_v2=True`) upgrades to:
    - Screened `MMFF94s` (`dielModel=2, dielConst=4.0`).
    - Truthful `inv2_bond_lt008` split + `inv2_bond_repaired` checking that every bond changing
      by `>= 0.08 A` strictly moves closer to its MMFF94s ideal length `r0`.
    - `inv4_inter_degradation`: H-relaxed `delta_E_inter` on the identical complete shell
      pairlist (`nonBondedThresh=100.0 A`, `dielModel=2, D=4.0`) requiring `delta_E_inter <= +2.0`
      (`<= +3.0 kcal/mol` when repairing `> 50.0 kcal/mol` intramolecular strain).
    - Expanded 7-residue `inv5` H-bond guard across `B:ASP129, A:ASP83, B:SER135, B:GLY151,
      B:HIS51, B:TYR161, B:TYR130` (`<= 3.50 -> > 3.70 A` residue-level polar loss) plus
      severe salt-bridge lengthening (`<= 3.30 -> > 3.60 A` on `B:ASP129`/`A:ASP83`).

    Args:
        mol_raw: Pre-soak heavy-atom ligand molecule in Angstroms.
        rec_st: Canonical `A/B` receptor structure in Angstroms.
        rec_lines: Canonical `1,476`-heavy-atom receptor PDB lines.
        soak_st: Frozen soak shell structure (`A/B` + `D..I` sym-wall + optional `W` waters).
        expected_smiles: Official blinded ligand SMILES for reload and stereo verification.
        ref_3d_mol: Reference 3D RDKit molecule for PoseBusters identity verification.
        tether_wall_a: Flat-bottom heavy-atom tether radius in Angstroms.
        max_heavy_rmsd_a: Maximum allowed heavy-atom RMSD vs `mol_raw` in Angstroms.
        allow_bond_repair: Permit `>= 0.08 A` bond changes (unconditional bypass in production;
            strictly verified against MMFF94s `r0` when `soak_v2=True`).
        soak_v2: Enable opt-in Stage-08 v2 soak hardening (default `False` for byte-exact replay).

    Returns:
        Tuple `(accepted, out_mol, pdb_text, telemetry)` where `out_mol` reverts to `mol_raw`
        and `pdb_text` is `""` on rollback.
    """
    rec_xyz, rec_rvdw = _extract_heavy_xyz_rvdw_from_st(rec_st, chains={"A", "B"})
    sym_xyz, sym_rvdw = _extract_heavy_xyz_rvdw_from_st(soak_st, chains=SYMWALL_CHAINS)
    lig_rvdw = get_heavy_rvdw(mol_raw)
    raw_xyz = get_heavy_coords(mol_raw)
    vdw_raw = compute_min_vdw_ratio(raw_xyz, lig_rvdw, rec_xyz, rec_rvdw)
    sym_vdw_raw = compute_min_vdw_ratio(raw_xyz, lig_rvdw, sym_xyz, sym_rvdw)
    sb_raw = _salt_bridge_distances_st(rec_st, mol_raw)

    diel_model = SOAK_V2_DIEL_MODEL if soak_v2 else 1
    diel_const = SOAK_V2_DIEL_CONST if soak_v2 else 1.0

    try:
        mol_rel, energy_raw, energy_rel, soak_meta = relax_ligand_in_soak_structure_mmff94s(
            mol_raw,
            soak_st,
            tether_wall_a=tether_wall_a,
            diel_model=diel_model,
            diel_const=diel_const,
            his51_state=his51_state,
        )
    except Exception as exc:
        return (
            False,
            mol_raw,
            "",
            {"accepted": False, "error": f"{type(exc).__name__}: {exc}"},
        )

    pdb_text = serialize_canonical_flavor4_pdb(rec_lines, mol_rel)
    ver = reload_and_verify_pdb_text(pdb_text, expected_smiles, ref_3d_mol)

    rel_xyz = get_heavy_coords(mol_rel)
    heavy_rmsd = float(np.sqrt(np.mean(np.sum((rel_xyz - raw_xyz) ** 2, axis=1))))
    cand_stretch = compute_max_bond_stretch(mol_raw, mol_rel)
    vdw_rel = compute_min_vdw_ratio(rel_xyz, lig_rvdw, rec_xyz, rec_rvdw)
    sym_vdw_rel = compute_min_vdw_ratio(rel_xyz, lig_rvdw, sym_xyz, sym_rvdw)

    inv1_pb = bool(ver["ok"])
    inv3_vdw = (vdw_rel >= min(0.78, vdw_raw)) and (sym_vdw_rel >= min(0.75, sym_vdw_raw))
    inv4_energy = energy_rel <= energy_raw + 1e-6
    inv_rmsd = heavy_rmsd <= max_heavy_rmsd_a

    if not soak_v2:
        sb_rel = _salt_bridge_distances_st(rec_st, mol_rel)
        sb_broken = any(sb_raw[k] <= 3.50 and sb_rel[k] > 3.70 for k in ("B:ASP129", "A:ASP83"))
        inv2_bond = True if allow_bond_repair else (cand_stretch < MAX_BOND_STRETCH_A)
        inv5_sb = not sb_broken
        accepted = inv1_pb and inv2_bond and inv3_vdw and inv4_energy and inv5_sb and inv_rmsd
        tel = {
            "accepted": bool(accepted),
            "rolled_back": bool(not accepted),
            "inv1_pb27_and_stereo_pass": inv1_pb,
            "pb_fails": ver["pb_fails"],
            "inv2_bond_lt008": inv2_bond,
            "max_bond_stretch_A": round(cand_stretch if accepted else 0.0, 5),
            "inv3_vdw_ok": inv3_vdw,
            "min_vdw_raw": round(vdw_raw, 4),
            "min_vdw_rel": round(vdw_rel, 4),
            "inv4_energy_nonincreasing": inv4_energy,
            "energy_delta": round((energy_rel - energy_raw) if accepted else 0.0, 4),
            "inv5_salt_bridge_intact": inv5_sb,
            "heavy_rmsd_vs_raw_A": round(heavy_rmsd, 4),
            "soak_field": soak_meta,
        }
        return accepted, (mol_rel if accepted else mol_raw), (pdb_text if accepted else ""), tel

    # Opt-in --soak-v2 hardened transactional rollback gates
    bond_chk = _check_bond_stretch_and_repair(mol_raw, mol_rel, max_stretch_a=MAX_BOND_STRETCH_A)
    inv2_bond_lt008 = bool(bond_chk["inv2_bond_lt008"])
    inv2_bond_repaired = bool(bond_chk["inv2_bond_repaired"])
    inv2_bond_ok = bool(inv2_bond_lt008 or (allow_bond_repair and inv2_bond_repaired))

    try:
        inter_metrics = _compute_complete_pairlist_delta_e_inter_kcal(
            mol_raw,
            mol_rel,
            soak_st,
            diel_model=SOAK_V2_DIEL_MODEL,
            diel_const=SOAK_V2_DIEL_CONST,
            nonbonded_thresh_a=SOAK_V2_COMPLETE_PAIRLIST_THRESH_A,
            his51_state=his51_state,
        )
    except Exception as exc:
        return (
            False,
            mol_raw,
            "",
            {
                "accepted": False,
                "rolled_back": True,
                "soak_v2": True,
                "error": f"complete_pairlist_delta_e_inter: {type(exc).__name__}: {exc}",
            },
        )
    delta_e_inter = float(inter_metrics["delta_e_inter_kcal"])
    intra_relief = float(inter_metrics["intra_strain_relief_kcal"])
    inter_gate_kcal = (
        SOAK_V2_MAX_DELTA_E_INTER_REPAIR_KCAL
        if intra_relief > SOAK_V2_HIGH_INTRA_REPAIR_THRESHOLD_KCAL
        else SOAK_V2_MAX_DELTA_E_INTER_KCAL
    )
    inv4_inter_ok = bool(delta_e_inter <= inter_gate_kcal)

    hbond_chk = _check_active_site_hbonds_v2(rec_st, mol_raw, mol_rel)
    inv5_hbonds_ok = bool(hbond_chk["inv5_hbonds_ok"])

    accepted = (
        inv1_pb
        and inv2_bond_ok
        and inv3_vdw
        and inv4_energy
        and inv4_inter_ok
        and inv5_hbonds_ok
        and inv_rmsd
    )
    tel_v2: dict[str, Any] = {
        "accepted": bool(accepted),
        "rolled_back": bool(not accepted),
        "soak_v2": True,
        "inv1_pb27_and_stereo_pass": inv1_pb,
        "pb_fails": ver["pb_fails"],
        "inv2_bond_lt008": inv2_bond_lt008,
        "inv2_bond_repaired": inv2_bond_repaired,
        "inv2_bond_ok": inv2_bond_ok,
        "max_bond_stretch_A": round(cand_stretch if accepted else 0.0, 5),
        "candidate_max_bond_stretch_A": round(cand_stretch, 5),
        "bond_repair_details": bond_chk["stretched_bonds"],
        "inv3_vdw_ok": inv3_vdw,
        "min_vdw_raw": round(vdw_raw, 4),
        "min_vdw_rel": round(vdw_rel, 4),
        "inv4_energy_nonincreasing": inv4_energy,
        "energy_delta": round((energy_rel - energy_raw) if accepted else 0.0, 4),
        "inv4_inter_degradation_ok": inv4_inter_ok,
        "delta_e_inter_kcal": round(delta_e_inter, 4),
        "delta_e_inter_gate_kcal": inter_gate_kcal,
        "intra_strain_relief_kcal": round(intra_relief, 4),
        "complete_pairlist_thresh_A": SOAK_V2_COMPLETE_PAIRLIST_THRESH_A,
        "inv5_salt_bridge_intact": inv5_hbonds_ok,
        "inv5_active_site_hbonds_ok": inv5_hbonds_ok,
        "polar_contact_lost_residues": hbond_chk["polar_contact_lost_residues"],
        "salt_bridge_lengthened_residues": hbond_chk["salt_bridge_lengthened_residues"],
        "active_site_polar_raw_A": {k: round(v, 4) for k, v in hbond_chk["polar_raw_A"].items()},
        "active_site_polar_rel_A": {k: round(v, 4) for k, v in hbond_chk["polar_rel_A"].items()},
        "heavy_rmsd_vs_raw_A": round(heavy_rmsd, 4),
        "soak_field": soak_meta,
    }
    return accepted, (mol_rel if accepted else mol_raw), (pdb_text if accepted else ""), tel_v2


# ---------------------------------------------------------------------------
# Offline Raw-CIF, Confidence JSON, Cedar & A5 Merge Discovery / Ingestion
# ---------------------------------------------------------------------------


def _infer_engine_from_path(rel_path: str) -> str:
    p = Path(rel_path)
    fname = p.name.lower()
    # Unambiguous filename signatures take precedence over parent directory substrings (R2-07 fix)
    if fname.endswith("_model.cif"):
        return "openfold3"
    if "_sample_" in fname:
        return "protenix"
    # Fall back to innermost matching directory part
    for part in reversed(p.parts[:-1]):
        pl = part.lower()
        has_prot = "protenix" in pl
        has_of3 = "of3" in pl or "openfold" in pl
        if has_prot and not has_of3:
            return "protenix"
        if has_of3 and not has_prot:
            return "openfold3"
    return "protenix"


def _match_target_id_from_path(rel_path: str, valid_targets: set[str]) -> str | None:
    parts = [p for p in Path(rel_path).parts if p]
    stem = Path(rel_path).stem
    for tid in sorted(valid_targets, key=len, reverse=True):
        if (
            tid in parts
            or f"{tid}_195aa" in parts
            or stem.startswith(f"{tid}_195aa")
            or stem.startswith(f"{tid}_")
            or stem == tid
        ):
            return tid
    # Regex fallback for blind_challenge_XXX
    m = re.search(r"(blind_challenge_\d{3})", rel_path)
    if m and m.group(1) in valid_targets:
        return m.group(1)
    return None


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _parse_confidence_dict(raw: dict[str, Any], engine: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(raw, dict):
        return out
    fv = _finite_float(raw.get("iptm"))
    if fv is not None:
        out["iptm"] = fv
    if engine == "protenix":
        if (fv := _finite_float(raw.get("ranking_score"))) is not None:
            out["ranking_score"] = fv
        if (fv := _finite_float(raw.get("plddt"))) is not None:
            out["plddt"] = fv
        # Extract NS3 (chain B, idx 1) <-> ligand (chain C, idx 2) protein-ligand ipTM
        cpm = raw.get("chain_pair_iptm")
        if (
            isinstance(cpm, list)
            and len(cpm) >= 3
            and isinstance(cpm[1], list)
            and len(cpm[1]) >= 3
            and (fv := _finite_float(cpm[1][2])) is not None
        ):
            out["lig_iptm"] = fv
        ci = raw.get("chain_iptm")
        if isinstance(ci, list) and len(ci) >= 3 and (fv := _finite_float(ci[2])) is not None:
            out["chain_iptm_lig"] = fv
            out.setdefault("lig_iptm", fv)
        cpg = raw.get("chain_pair_gpde")
        if (
            isinstance(cpg, list)
            and len(cpg) >= 3
            and isinstance(cpg[1], list)
            and len(cpg[1]) >= 3
            and (fv := _finite_float(cpg[1][2])) is not None
        ):
            out["lig_gpde"] = fv
    else:
        if (fv := _finite_float(raw.get("sample_ranking_score"))) is not None:
            out["ranking_score"] = fv
        if (fv := _finite_float(raw.get("avg_plddt"))) is not None:
            out["plddt"] = fv
        cp = raw.get("chain_pair_iptm")
        if isinstance(cp, dict):
            for key in ("(B, C)", "(C, B)"):
                if (fv := _finite_float(cp.get(key))) is not None:
                    out["lig_iptm"] = fv
                    break
        bp = raw.get("bespoke_iptm")
        if isinstance(bp, dict):
            for key in ("(B, C)", "(C, B)"):
                if (fv := _finite_float(bp.get(key))) is not None:
                    out["bespoke_lig_iptm"] = fv
                    out.setdefault("lig_iptm", fv)
                    break
    return out


def _calibrated_lig_confidence(conf: dict[str, float], engine: str, n_heavy: int) -> float:
    """Engine- and size-calibrated protein-ligand confidence in [0, 1].

    Calibrated from Chunk-0 (940 CIFs) and Batch-0 (20 CIFs) `chain_pair_iptm(B, C)`:
    - Leads (>16 HA): Protenix [0.84, 0.99], OpenFold3 [0.82, 0.98]
      (healthy in-pocket leads score ~0.65-1.00 on both engines; compact-Tyr161
      off-site rejects at 0.54-0.78 map cleanly to 0.00).
    - Fragments (<=16 HA): Protenix [0.88, 0.98], OpenFold3 [0.58, 0.89]
      (compensates for OpenFold3's -0.16 raw baseline offset on small fragments).
    NEVER falls back to GY-009-banned global (A,B)-dominated `iptm` (R2-06 fix).
    """
    if engine not in ("protenix", "openfold3"):
        return 0.50
    val = _finite_float(conf.get("lig_iptm"))
    if val is None:
        return 0.50
    is_lead = int(n_heavy) > 16
    if engine == "protenix":
        lo, hi = (0.84, 0.99) if is_lead else (0.88, 0.98)
    else:
        lo, hi = (0.82, 0.98) if is_lead else (0.58, 0.89)
    return float(min(1.0, max(0.0, (val - lo) / (hi - lo))))


def _extract_tyr161_oh_7h2o(cofold_rec_st: gemmi.Structure | None) -> np.ndarray | None:
    """Return 3D coordinates of NS3:TYR161 OH in the canonical 7H2O frame."""
    if cofold_rec_st is None or len(cofold_rec_st) == 0:
        return None
    ch_b = cofold_rec_st[0].find_chain("B")
    if ch_b is None:
        return None
    for res in ch_b:
        if res.seqid.num == 161:
            oh = res.find_atom("OH", "*")
            if oh is not None:
                return np.array([oh.pos.x, oh.pos.y, oh.pos.z], dtype=np.float64)
    return None


def compute_tyr161_concordance_weight(
    d_oh_3d_a: float,
    lig_rmsd_a: float,
    *,
    deadzone_a: float = 0.40,
    sigma_a: float = 0.35,
    lig_gate_a: float = 1.00,
    lig_slope_a: float = 0.25,
) -> float:
    """Conditional 3D pairwise Tyr161-OH concordance weight (DEF-005-2 + Chunk-1 refinement).

    - Computes direct 3D Euclidean OH separation (no 1D scalar aliasing):
      w_tyr = exp(-0.5 * (max(0, d_OH_3d - 0.40) / 0.35)^2)
      (1.000 at <=0.40 A, 0.037 at 1.30 A, 0.0009 at 1.71 A).
    - Smoothly gates attenuation on ligand separation (sigmoid around 1.0 A) so agreeing
      ligands (<0.5 A RMSD) retain full cross-engine consensus while opposite-basin shifted
      ligands (>1.2 A RMSD) are decoupled by >95%.
    """
    excess = max(0.0, float(d_oh_3d_a) - deadzone_a)
    w_tyr = math.exp(-0.5 * (excess / sigma_a) ** 2)
    z = max(-40.0, min(40.0, (float(lig_rmsd_a) - lig_gate_a) / lig_slope_a))
    s_lig = 1.0 / (1.0 + math.exp(-z))
    return float(1.0 - (1.0 - w_tyr) * s_lig)


def _companion_conf_candidates(cif_rel_path: str, engine: str) -> list[str]:
    p = Path(cif_rel_path)
    cands: list[str] = []
    if engine == "protenix":
        # e.g. 9RM6_A1JHN_195aa_sample_0.cif -> 9RM6_A1JHN_195aa_summary_confidence_sample_0.json
        m = re.match(r"(.+?)_(sample_\d+)$", p.stem)
        if m:
            cands.append(str(p.parent / f"{m.group(1)}_summary_confidence_{m.group(2)}.json"))
    else:
        # e.g. ..._sample_1_model.cif -> ..._sample_1_confidences_aggregated.json
        if p.stem.endswith("_model"):
            base = p.stem[: -len("_model")]
            cands.append(str(p.parent / f"{base}_confidences_aggregated.json"))
    return cands


def discover_cofold_inputs(
    input_paths: list[Path],
    valid_targets: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Index ALL raw co-fold CIFs from extracted dirs and/or `raw_cofold_outputs*.tar.gz`.

    NEVER ingests `exported_pdbs/`, `relax_stage/`, `all_pose_pdbs/`, or `template` paths.
    """
    by_target: dict[str, list[dict[str, Any]]] = {t: [] for t in valid_targets}
    seen_keys: set[tuple[str, str, str]] = set()
    ignored_dirs = {"exported_pdbs", "relax_stage", "all_pose_pdbs", "template", "templates"}

    for src in sorted(input_paths, key=lambda p: str(p.resolve())):
        if not src.exists():
            continue
        if src.is_dir():
            for cif_p in sorted(src.rglob("*.cif")):
                rel_p = cif_p.relative_to(src)
                if any(part.lower() in ignored_dirs for part in rel_p.parts):
                    continue
                rel = str(rel_p)
                tid = _match_target_id_from_path(rel, valid_targets)
                if tid is None:
                    continue
                engine = _infer_engine_from_path(rel)
                # Build unique pose tag preserving seed + sample directory info
                tag_parts = [p for p in cif_p.relative_to(src).parts if p != "predictions"]
                pose_tag = "__".join(tag_parts[-3:]).replace(".cif", "")
                key = (tid, engine, pose_tag)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                conf_meta: dict[str, float] = {}
                for cand in _companion_conf_candidates(rel, engine):
                    cp = src / cand
                    if cp.exists():
                        with contextlib.suppress(Exception):
                            conf_meta = _parse_confidence_dict(
                                json.loads(cp.read_text(encoding="utf-8")), engine
                            )
                        break

                by_target[tid].append(
                    {
                        "source_kind": "file",
                        "path": str(cif_p),
                        "engine": engine,
                        "pose_tag": pose_tag,
                        "conf": conf_meta,
                    }
                )
        elif src.is_file() and (
            src.name.endswith(".tar.gz") or src.name.endswith(".tgz") or src.name.endswith(".tar")
        ):
            # Single sequential pass in archive order avoids O(N^2) gzip backward seeks
            cif_blobs: dict[str, bytes] = {}
            json_blobs: dict[str, bytes] = {}
            with tarfile.open(src, "r:*") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    norm_name = m.name.lstrip("./")
                    if any(part.lower() in ignored_dirs for part in Path(norm_name).parts):
                        continue
                    if norm_name.endswith(".cif") or (
                        norm_name.endswith(".json")
                        and (
                            "summary_confidence" in norm_name
                            or "confidences_aggregated" in norm_name
                        )
                    ):
                        fh = tf.extractfile(m)
                        if fh is None:
                            continue
                        if norm_name.endswith(".cif"):
                            cif_blobs[norm_name] = fh.read()
                        else:
                            json_blobs[norm_name] = fh.read()

            for norm_name in sorted(cif_blobs):
                tid = _match_target_id_from_path(norm_name, valid_targets)
                if tid is None:
                    continue
                engine = _infer_engine_from_path(norm_name)
                tag_parts = [p for p in Path(norm_name).parts if p != "predictions"]
                pose_tag = "__".join(tag_parts[-3:]).replace(".cif", "")
                key = (tid, engine, pose_tag)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                conf_meta = {}
                for cand in _companion_conf_candidates(norm_name, engine):
                    jb = json_blobs.get(cand.lstrip("./"))
                    if jb is not None:
                        with contextlib.suppress(Exception):
                            conf_meta = _parse_confidence_dict(
                                json.loads(jb.decode("utf-8")), engine
                            )
                        break

                by_target[tid].append(
                    {
                        "source_kind": "bytes",
                        "archive": str(src),
                        "member": norm_name,
                        "cif_bytes": cif_blobs[norm_name],
                        "engine": engine,
                        "pose_tag": pose_tag,
                        "conf": conf_meta,
                    }
                )
    for tid in by_target:
        by_target[tid].sort(key=lambda item: (item["engine"], item["pose_tag"]))
    return by_target


def load_a5_manifest(manifest_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load optional A5 merge manifest JSON cleanly (fail-fast if explicit SDFs missing)."""
    if manifest_path is None:
        return {}
    if not manifest_path.exists():
        msg = f"Explicit A5 manifest path does not exist: {manifest_path}"
        raise FileNotFoundError(msg)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    out: dict[str, dict[str, Any]] = {}

    entries: list[dict[str, Any]] = []
    if isinstance(raw, list):
        entries = [e for e in raw if isinstance(e, dict)]
    elif isinstance(raw, dict):
        for list_key in ("targets", "merges", "results", "entries", "poses"):
            if isinstance(raw.get(list_key), list):
                entries = [e for e in raw[list_key] if isinstance(e, dict)]
                break
        if not entries:
            for k, v in raw.items():
                if isinstance(v, dict) and (k.startswith("blind_challenge_") or "_" in k):
                    item = dict(v)
                    item.setdefault("target_id", k)
                    entries.append(item)

    for item in entries:
        tid = str(
            item.get("target_id") or item.get("molecule_name") or item.get("entry_id") or ""
        ).strip()
        if not tid:
            continue
        # Respect explicit pass/hygiene flags if present (R2-08/R4-07 fix)
        for ok_key in (
            "ok",
            "passed",
            "merge_ok",
            "pb27_pass",
            "valid",
            "all_hygiene_pass",
            "s1_ok",
        ):
            if ok_key in item and item[ok_key] is False:
                tid = ""
                break
        if not tid:
            continue
        sdf_raw = (
            item.get("sdf_path")
            or item.get("merge_sdf")
            or item.get("pose_sdf")
            or item.get("output_sdf")
            or item.get("path")
        )
        if not sdf_raw:
            continue
        sdf_p = Path(str(sdf_raw))
        if not sdf_p.is_absolute():
            if (REPO_ROOT / sdf_p).exists():
                sdf_p = REPO_ROOT / sdf_p
            elif (base_dir / sdf_p).exists():
                sdf_p = base_dir / sdf_p
        if sdf_p.exists():
            out[tid] = {"sdf_path": str(sdf_p), "meta": item}
        else:
            msg = f"A5 manifest entry {tid!r} passed hygiene flags but SDF is missing: {sdf_p}"
            raise FileNotFoundError(msg)
    return out


def extract_cedar_receptor_and_ligand(
    pdb_text: str,
    expected_smiles: str,
) -> tuple[gemmi.Structure, Chem.Mol, np.ndarray]:
    """Parse canonicalized cedar receptor structure and SMILES-ordered heavy ligand."""
    st = gemmi.read_pdb_string(pdb_text)
    st.setup_entities()
    lig_lines = [
        ln
        for ln in pdb_text.splitlines()
        if ln.startswith(("HETATM", "CONECT"))
        or (ln.startswith("ATOM  ") and len(ln) >= 20 and ln[17:20].strip().upper() == "LIG")
    ]
    raw_mol = Chem.MolFromPDBBlock(
        "\n".join([*lig_lines, "END"]) + "\n", removeHs=True, sanitize=False
    )
    if raw_mol is None:
        msg = "Failed to parse LIG block from cedar PDB"
        raise ValueError(msg)
    tmpl = Chem.RemoveAllHs(Chem.MolFromSmiles(expected_smiles))
    if tmpl is None:
        msg = f"Invalid expected SMILES: {expected_smiles}"
        raise ValueError(msg)
    lig_bo = Chem.RemoveAllHs(AllChem.AssignBondOrdersFromTemplate(tmpl, raw_mol))
    Chem.SanitizeMol(lig_bo)
    lig_ord = reorder_mol_to_canonical_smiles(lig_bo, expected_smiles)
    # Normalize any legacy cedar formal charges (e.g. stray N1+) onto exact expected_smiles template
    # while preserving exact heavy-atom coordinates (0.000000 A drift).
    if lig_ord.GetNumAtoms() == tmpl.GetNumAtoms():
        out_lig = Chem.Mol(tmpl)
        in_c = lig_ord.GetConformer()
        out_c = Chem.Conformer(out_lig.GetNumAtoms())
        for i in range(out_lig.GetNumAtoms()):
            out_c.SetAtomPosition(i, in_c.GetAtomPosition(i))
        out_lig.AddConformer(out_c, assignId=True)
        lig_ord = out_lig
    coords = get_heavy_coords(lig_ord)
    return st, lig_ord, coords


def map_sdf_pose_onto_smiles(sdf_path: Path, expected_smiles: str) -> Chem.Mol | None:
    """Load an SDF pose and map heavy atoms onto canonical expected_smiles with 0 stereo flips."""
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
    if not suppl or suppl[0] is None:
        return None
    cand_noh = Chem.RemoveAllHs(Chem.Mol(suppl[0]))
    ref_noh = Chem.RemoveAllHs(Chem.MolFromSmiles(expected_smiles))
    if ref_noh is None or cand_noh.GetNumConformers() == 0:
        return None
    if cand_noh.GetNumAtoms() != ref_noh.GetNumAtoms():
        return None

    matches: tuple[tuple[int, ...], ...] = ()
    with contextlib.suppress(Exception):
        cand_bo = AllChem.AssignBondOrdersFromTemplate(ref_noh, cand_noh)
        Chem.SanitizeMol(cand_bo)
        matches = cand_bo.GetSubstructMatches(ref_noh, uniquify=False)
    if not matches:
        with contextlib.suppress(Exception):
            matches = _neutralize_protonation_heavy(cand_noh).GetSubstructMatches(
                _neutralize_protonation_heavy(ref_noh), uniquify=False
            )
    if not matches:
        return None

    src_conf = cand_noh.GetConformer()
    for match in matches:
        mapped = Chem.Mol(ref_noh)
        mapped.RemoveAllConformers()
        conf = Chem.Conformer(mapped.GetNumAtoms())
        conf.SetId(0)
        for ref_idx, cand_idx in enumerate(match):
            p = src_conf.GetAtomPosition(int(cand_idx))
            conf.SetAtomPosition(ref_idx, Point3D(float(p.x), float(p.y), float(p.z)))
        mapped.AddConformer(conf, assignId=True)
        try:
            Chem.SanitizeMol(mapped)
        except Exception:
            continue
        chk = check_strict_3d_stereo_and_volume(mapped, expected_smiles)
        if chk["stereo_ok"]:
            return mapped
    return None


# ---------------------------------------------------------------------------
# Exact Heavy-Atom Symmetry-Aware RMSD Matrix & CORE Score Consensus
# ---------------------------------------------------------------------------


def get_heavy_automorphisms(canonical_smiles: str, max_autos: int = 512) -> np.ndarray:
    """Enumerate heavy-atom graph automorphisms for exact symmetry-aware RMSD."""
    ref = Chem.RemoveAllHs(Chem.MolFromSmiles(canonical_smiles))
    if ref is None:
        msg = f"Invalid SMILES: {canonical_smiles}"
        raise ValueError(msg)
    matches = ref.GetSubstructMatches(ref, uniquify=False, useChirality=False, maxMatches=max_autos)
    if not matches:
        return np.arange(ref.GetNumAtoms(), dtype=np.int64)[None, :]
    return np.asarray(matches, dtype=np.int64)


def symmetry_aware_rmsd(coords_a: np.ndarray, coords_b: np.ndarray, autos: np.ndarray) -> float:
    """Exact minimum heavy-atom RMSD across all graph automorphisms in `autos`."""
    b_perms = coords_b[autos]  # (K, N, 3)
    diff = b_perms - coords_a[None, :, :]
    msd = np.mean(np.sum(diff * diff, axis=-1), axis=-1)
    return float(np.sqrt(np.min(msd)))


def compute_symmetry_rmsd_matrix(coords_list: list[np.ndarray], autos: np.ndarray) -> np.ndarray:
    """Compute exact (M, M) symmetry-aware heavy-atom RMSD matrix in the canonical 7H2O frame."""
    m = len(coords_list)
    mat = np.zeros((m, m), dtype=np.float64)
    if m <= 1:
        return mat
    permed = [c[autos] for c in coords_list]  # each (K, N, 3)
    for i in range(m):
        ci = coords_list[i][None, :, :]
        for j in range(i + 1, m):
            diff = permed[j] - ci
            rmsd = float(np.sqrt(np.min(np.mean(np.sum(diff * diff, axis=-1), axis=-1))))
            mat[i, j] = rmsd
            mat[j, i] = rmsd
    return mat


def _score_pose_s1_and_symwall(
    mol_7h2o: Chem.Mol,
    coords_7h2o: np.ndarray,
    anchors: dict[str, np.ndarray],
    symwall_pts: np.ndarray,
) -> dict[str, Any]:
    """Evaluate S1 confinement, 6-span sym-wall clearance, and S1-IFP in 7H2O frame."""
    ifp = m2.compute_s1_ifp(mol_7h2o, coords_7h2o, anchors)
    d_d129 = float(ifp["d_D129_OD_A"])
    d_s135 = float(ifp["d_S135_A"])
    in_s1 = bool((d_d129 <= S1_MAX_D129_A) or (d_s135 <= S1_MAX_S135_A))

    if len(symwall_pts) > 0:
        d_sym = float(
            np.min(np.linalg.norm(coords_7h2o[:, None, :] - symwall_pts[None, :, :], axis=-1))
        )
    else:
        d_sym = 999.0
    symwall_ok = bool(d_sym >= MIN_SYMWALL_CLEARANCE_A)

    return {
        "d_D129_A": round(d_d129, 3),
        "d_S135_A": round(d_s135, 3),
        "in_s1": in_s1,
        "symwall_min_dist_A": round(d_sym, 3),
        "symwall_ok": symwall_ok,
        "s1_ifp_score": round(float(ifp["s1_ifp_score"]), 4),
        "s1_ifp_count": int(ifp["s1_ifp_count"]),
    }


def _candidate_seed_key(cand: dict[str, Any]) -> tuple[str, str]:
    """Return deterministic ``(engine, seed_id)`` key collapsing same-seed OF3 twin samples."""
    engine = str(cand.get("engine", ""))
    tag = str(cand.get("pose_tag", ""))
    m = re.search(r"seed_(\d+)", tag)
    return (engine, f"seed_{m.group(1)}") if m else (engine, tag)


def _passes_chow_fallback_floor(
    cand: dict[str, Any],
    rank_idx: int,
    *,
    min_distinct_seeds_125a: int = CORE_V22_HARDENED_CHOW_MIN_DISTINCT_SEEDS,
    min_core_excl_085: float = CORE_V22_HARDENED_CHOW_MIN_CORE_EXCL,
) -> bool:
    """Opt-in Report #4 Chow self-excluded floor strictly for fallback ranks (``rank_idx > 0``).

    Never abstains at ``rank_idx == 0`` (protecting S1-prior-rescued low-support crystal hits such
    as ``blind_challenge_341``), while blocking lone outliers (``blind_challenge_372``) and
    single-seed OpenFold3 twin pairs at ``rank_idx > 0`` by requiring ``>= 2`` distinct-seed
    neighbors within ``1.25 A`` AND ``core_excl(sigma=0.85 A) >= 0.25``.
    """
    if rank_idx <= 0:
        return True
    n_seeds = int(cand.get("n_excl_distinct_seeds_125A", 0))
    core_excl_085 = float(cand.get("core_excl_085", 0.0))
    return n_seeds >= min_distinct_seeds_125a and core_excl_085 >= min_core_excl_085


def score_and_rank_candidates_core(
    candidates: list[dict[str, Any]],
    autos: np.ndarray,
    a5_coords: np.ndarray | None = None,
    *,
    core_v22_hardened: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank candidates via heavy-atom symmetry-aware CORE Score (sigma=1.5 A) + multi-signal."""
    if not candidates:
        return [], {}

    # Tiered validity filtering: strict (stereo + S1 + symwall) -> (stereo + S1) -> stereo -> all
    # Require >=1 co-fold survivor in strict_pool when co-fold poses exist (prevents A5 hijack).
    has_cofold_input = any(c.get("engine") in ("protenix", "openfold3") for c in candidates)
    strict_pool = [c for c in candidates if c["stereo_ok"] and c["in_s1"] and c["symwall_ok"]]
    strict_has_cofold = (not has_cofold_input) or any(
        c.get("engine") in ("protenix", "openfold3") for c in strict_pool
    )
    if strict_pool and strict_has_cofold:
        pool = strict_pool
        pool_tier = "strict_stereo_s1_symwall"
    else:
        s1_pool = [c for c in candidates if c["stereo_ok"] and c["in_s1"]]
        if s1_pool:
            pool = s1_pool
            pool_tier = "relaxed_symwall"
        else:
            st_pool = [c for c in candidates if c["stereo_ok"]]
            if st_pool:
                pool = st_pool
                pool_tier = "stereo_only"
            else:
                pool = list(candidates)
                pool_tier = "unfiltered_fallback"

    coords_list = [c["coords_7h2o"] for c in pool]
    rmsd_mat = compute_symmetry_rmsd_matrix(coords_list, autos)
    inv_2s2 = 1.0 / (2.0 * CORE_SIGMA_A * CORE_SIGMA_A)
    kernel_mat = np.exp(-inv_2s2 * (rmsd_mat**2))

    # Conditional 3D pairwise Tyr161-OH concordance attenuation (DEF-005-2 + Chunk-1 refinement)
    n_pool = len(pool)
    tyr_ohs = [c.get("tyr161_oh_7h2o") for c in pool]
    tyr_weight_mat = np.ones((n_pool, n_pool), dtype=np.float64)
    for i in range(n_pool):
        ti = tyr_ohs[i]
        if ti is None:
            continue
        for j in range(i + 1, n_pool):
            tj = tyr_ohs[j]
            if tj is None:
                continue
            d_oh = float(np.linalg.norm(ti - tj))
            w_eff = compute_tyr161_concordance_weight(d_oh, float(rmsd_mat[i, j]))
            tyr_weight_mat[i, j] = w_eff
            tyr_weight_mat[j, i] = w_eff
    eff_kernel_mat = kernel_mat * tyr_weight_mat

    cofold_idxs = [i for i, c in enumerate(pool) if c["engine"] in ("protenix", "openfold3")]
    prot_idxs = [i for i, c in enumerate(pool) if c["engine"] == "protenix"]
    of3_idxs = [i for i, c in enumerate(pool) if c["engine"] == "openfold3"]

    # MSCS within-pool standardization bounded to [0, 1] with strict cap w <= 0.25
    mscs_vals = np.array([float(c.get("mscs_pharm_mean", 0.0)) for c in pool], dtype=np.float64)
    mscs_std = float(np.std(mscs_vals)) if len(mscs_vals) > 1 else 0.0
    if len(mscs_vals) > 1 and mscs_std > 1e-8:
        mscs_denom = (
            max(mscs_std, CORE_V22_HARDENED_MSCS_STD_FLOOR) if core_v22_hardened else mscs_std
        )
        mscs_z = np.clip((mscs_vals - float(np.mean(mscs_vals))) / mscs_denom, -2.0, 2.0)
        mscs_norm = 0.5 + 0.25 * mscs_z  # maps [-2, 2] -> [0, 1]
    else:
        mscs_norm = np.full(len(pool), 0.5, dtype=np.float64)

    # Per-candidate calibrated protein-ligand confidence (chain_pair_iptm(B, C))
    n_heavy = int(coords_list[0].shape[0]) if coords_list else 20
    cal_confs = np.array(
        [
            _calibrated_lig_confidence(c.get("conf", {}), str(c.get("engine", "")), n_heavy)
            for c in pool
        ],
        dtype=np.float64,
    )
    # Bounded confidence weights in [0.5, 1.0] for CORE neighbor averaging
    conf_weights = 0.5 + 0.5 * cal_confs

    # Total ingested counts per engine (pre-filter) for budget-normalized CORE (R2-01 + DEF-005-4)
    n_prot_total = sum(1 for c in candidates if c.get("engine") == "protenix")
    n_of3_total = sum(1 for c in candidates if c.get("engine") == "openfold3")
    ref_n_eng = max(1, min(10, max(n_prot_total, n_of3_total)))
    budget_p = float(max(n_prot_total, ref_n_eng))
    budget_o = float(max(n_of3_total, ref_n_eng))

    for i, c in enumerate(pool):
        # Budget-normalized CORE: preserves 1:1 balance across engines (DEF-005-4)
        # while down-weighting sparse/lone survivors by N_valid / budget_eng (R2-01 fix).
        if core_v22_hardened and cofold_idxs:
            if prot_idxs:
                w_p = conf_weights[prot_idxs]
                m_prot_k = float(
                    np.sum(w_p * eff_kernel_mat[i, prot_idxs]) / max(1e-8, float(np.sum(w_p)))
                )
                wp_eff = float(np.sum(w_p)) / budget_p
                surv_p = float(len(prot_idxs)) / budget_p
            else:
                m_prot_k = 0.0
                wp_eff = 0.0
                surv_p = 0.0
            if of3_idxs:
                w_o = conf_weights[of3_idxs]
                m_of3_k = float(
                    np.sum(w_o * eff_kernel_mat[i, of3_idxs]) / max(1e-8, float(np.sum(w_o)))
                )
                wo_eff = float(np.sum(w_o)) / budget_o
                surv_o = float(len(of3_idxs)) / budget_o
            else:
                m_of3_k = 0.0
                wo_eff = 0.0
                surv_o = 0.0
            core_score = (wp_eff * m_prot_k + wo_eff * m_of3_k) / max(1e-8, wp_eff + wo_eff)
            eps_c = CORE_V22_HARDENED_CROSS_EPS
            cross_eng = float(
                math.sqrt((surv_p * m_prot_k + eps_c) * (surv_o * m_of3_k + eps_c)) - eps_c
            )
        elif prot_idxs and of3_idxs:
            w_p = conf_weights[prot_idxs]
            w_o = conf_weights[of3_idxs]
            m_prot_k = float(
                np.sum(w_p * eff_kernel_mat[i, prot_idxs]) / max(1e-8, float(np.sum(w_p)))
            )
            m_of3_k = float(
                np.sum(w_o * eff_kernel_mat[i, of3_idxs]) / max(1e-8, float(np.sum(w_o)))
            )
            wp_eff = float(np.sum(w_p)) / budget_p
            wo_eff = float(np.sum(w_o)) / budget_o
            surv_p = float(len(prot_idxs)) / budget_p
            surv_o = float(len(of3_idxs)) / budget_o
            core_score = (wp_eff * m_prot_k + wo_eff * m_of3_k) / max(1e-8, wp_eff + wo_eff)
            cross_eng = float(math.sqrt(max(0.0, (surv_p * m_prot_k) * (surv_o * m_of3_k))))
        elif cofold_idxs:
            w_sub = conf_weights[cofold_idxs]
            core_score = float(
                np.sum(w_sub * eff_kernel_mat[i, cofold_idxs]) / max(1e-8, float(np.sum(w_sub)))
            )
            cross_eng = core_score
        else:
            core_score = float(
                np.sum(conf_weights * eff_kernel_mat[i]) / max(1e-8, float(np.sum(conf_weights)))
            )
            cross_eng = core_score

        # A5 crystallographic 2-fragment merge agreement bonus (no trivial self-overlap bonus)
        if a5_coords is not None and c["engine"] != "a5_merge":
            d_a5 = symmetry_aware_rmsd(c["coords_7h2o"], a5_coords, autos)
            a5_agree = float(math.exp(-inv_2s2 * d_a5 * d_a5))
        elif c["engine"] == "a5_merge":
            d_a5 = 0.0
            a5_agree = core_score
        else:
            d_a5 = None
            a5_agree = 0.0

        sucos = float(c.get("sucos", 0.0))
        ifp_norm = min(1.0, max(0.0, float(c.get("s1_ifp_score", 0.0)) / 5.0))
        cal_conf = float(cal_confs[i])
        lig_iptm_raw = _finite_float(c.get("conf", {}).get("lig_iptm"))
        chiral_pen = 0.08 if bool(c.get("chiral_rebuilt", False)) else 0.0

        # Per-candidate <=1.5 A agreement normalized by TOTAL ingested engine poses (RC-O08 fix)
        c["frac_prot_agree_15A"] = round(
            float(
                sum(1 for j in prot_idxs if rmsd_mat[i, j] <= LOCKED_OVERRIDE_AGREE_RMSD_A)
                / max(n_prot_total, 1)
            )
            if prot_idxs
            else 0.0,
            3,
        )
        c["frac_of3_agree_15A"] = round(
            float(
                sum(1 for j in of3_idxs if rmsd_mat[i, j] <= LOCKED_OVERRIDE_AGREE_RMSD_A)
                / max(n_of3_total, 1)
            )
            if of3_idxs
            else 0.0,
            3,
        )
        if core_v22_hardened:
            cofold_other = [j for j in cofold_idxs if j != i]
            own_seed = _candidate_seed_key(c)
            n_excl_125 = sum(
                1 for j in cofold_other if rmsd_mat[i, j] <= CORE_V22_HARDENED_CHOW_NEIGHBOR_RMSD_A
            )
            dist_seeds_125 = {
                _candidate_seed_key(pool[j])
                for j in cofold_other
                if rmsd_mat[i, j] <= CORE_V22_HARDENED_CHOW_NEIGHBOR_RMSD_A
                and _candidate_seed_key(pool[j]) != own_seed
            }
            if cofold_other:
                w_other = conf_weights[cofold_other]
                w_sum = max(1e-8, float(np.sum(w_other)))
                inv_2s2_085 = 1.0 / (2.0 * CORE_V22_HARDENED_CHOW_SIGMA_A**2)
                k085 = np.exp(-inv_2s2_085 * (rmsd_mat[i, cofold_other] ** 2))
                core_excl_085 = float(np.sum(w_other * k085) / w_sum)
                core_excl_150 = float(np.sum(w_other * eff_kernel_mat[i, cofold_other]) / w_sum)
            else:
                core_excl_085 = 0.0
                core_excl_150 = 0.0
            c["n_excl_125A"] = int(n_excl_125)
            c["n_excl_distinct_seeds_125A"] = len(dist_seeds_125)
            c["core_excl_085"] = round(core_excl_085, 4)
            c["core_excl_150"] = round(core_excl_150, 4)

        # No pre-assembly vdw clash penalty: Pillar-1 Hybrid (a)->(b) handles local clash relief
        # via <=0.20 A tethered soak or clean in-quadrant medoid fallback without discarding
        # CORE-winning poses (e.g. 9RM4 Protenix 0.94 A).
        consensus = (
            1.00 * core_score
            + 0.40 * cross_eng
            + 0.30 * a5_agree
            + 0.20 * sucos
            + MSCS_WEIGHT * float(mscs_norm[i])
            + 0.15 * ifp_norm
            + 0.25 * cal_conf
            - chiral_pen
        )

        c["core_score"] = round(core_score, 4)
        c["cross_engine_score"] = round(cross_eng, 4)
        c["a5_agree_score"] = round(a5_agree, 4)
        c["d_a5_A"] = round(d_a5, 3) if d_a5 is not None else None
        c["lig_iptm"] = round(float(lig_iptm_raw), 4) if lig_iptm_raw is not None else None
        c["cal_conf"] = round(cal_conf, 4)
        c["consensus_score"] = round(float(consensus), 5)

    # Sort descending by consensus_score (deterministic tie-break by core_score, pose_tag)
    ranked_order = sorted(
        range(len(pool)),
        key=lambda i: (pool[i]["consensus_score"], pool[i]["core_score"], pool[i]["pose_tag"]),
        reverse=True,
    )
    ranked = [pool[i] for i in ranked_order]
    top_i = ranked_order[0]

    # Compute ensemble diagnostics (Protenix vs OF3 medoid distance, per-engine <=1.5 A agreement,
    # and co-fold Tyr161/Asp129 state votes)
    def _engine_medoid_idx(idxs: list[int]) -> int | None:
        if not idxs:
            return None
        return max(
            idxs,
            key=lambda idx: (float(np.mean(kernel_mat[idx, idxs])), pool[idx]["pose_tag"]),
        )

    m_prot = _engine_medoid_idx(prot_idxs)
    m_of3 = _engine_medoid_idx(of3_idxs)
    d_med_prot_of3 = (
        float(rmsd_mat[m_prot, m_of3]) if (m_prot is not None and m_of3 is not None) else None
    )

    frac_prot_15 = (
        float(
            sum(1 for j in prot_idxs if rmsd_mat[top_i, j] <= LOCKED_OVERRIDE_AGREE_RMSD_A)
            / max(n_prot_total, 1)
        )
        if prot_idxs
        else 0.0
    )
    frac_of3_15 = (
        float(
            sum(1 for j in of3_idxs if rmsd_mat[top_i, j] <= LOCKED_OVERRIDE_AGREE_RMSD_A)
            / max(n_of3_total, 1)
        )
        if of3_idxs
        else 0.0
    )

    cofold_pool = [pool[i] for i in cofold_idxs]
    exp_frac = (
        float(np.mean([c["e5"]["tyr161_state"] == "expanded" for c in cofold_pool]))
        if cofold_pool
        else 0.0
    )
    gminus_frac = (
        float(np.mean([c["e5"]["asp129_rotamer"] == "g-" for c in cofold_pool]))
        if cofold_pool
        else 0.0
    )
    # Diagnose compact-Tyr161-blocked OpenFold3 across ALL ingested OF3 poses (not only strict_pool)
    # and strictly on leads (>16 HA) using calibrated confidence (R2-02 fix; avoids GY-009 frag FP)
    all_of3_cands = [c for c in candidates if c.get("engine") == "openfold3"]
    of3_compact_blocked = False
    if n_heavy > 16 and all_of3_cands:
        of3_comp_frac = float(
            np.mean([c.get("e5", {}).get("tyr161_state") == "compact" for c in all_of3_cands])
        )
        of3_cal_vals = [
            _calibrated_lig_confidence(c.get("conf", {}), "openfold3", n_heavy)
            for c in all_of3_cands
        ]
        of3_med_cal = float(np.median(of3_cal_vals))
        of3_compact_blocked = bool(
            of3_comp_frac >= 0.70
            and (of3_med_cal < 0.15 or len(of3_idxs) == 0)
            and (d_med_prot_of3 is None or d_med_prot_of3 > 1.5)
        )

    # Intra-Protenix uncertainty diagnostics (DEF-005-4)
    prot_intra_disp = None
    prot_top_share = None
    if len(prot_idxs) >= 2:
        sub_r = rmsd_mat[np.ix_(prot_idxs, prot_idxs)]
        tri = sub_r[np.triu_indices(len(prot_idxs), 1)]
        prot_intra_disp = round(float(np.median(tri)), 3)
        prot_top_share = round(float(np.max(np.mean(sub_r <= 1.5, axis=1))), 3)

    diag = {
        "pool_tier": pool_tier,
        "n_total_candidates": len(candidates),
        "n_valid_pool": len(pool),
        "n_protenix_valid": len(prot_idxs),
        "n_of3_valid": len(of3_idxs),
        "d_medoid_prot_of3_A": round(d_med_prot_of3, 3) if d_med_prot_of3 is not None else None,
        "frac_prot_agree_15A": round(frac_prot_15, 3),
        "frac_of3_agree_15A": round(frac_of3_15, 3),
        "cofold_tyr161_expanded_frac": round(exp_frac, 3),
        "cofold_asp129_gminus_frac": round(gminus_frac, 3),
        "of3_compact_blocked": bool(of3_compact_blocked),
        "prot_intra_disp_A": prot_intra_disp,
        "prot_top_share_15A": prot_top_share,
    }
    if core_v22_hardened:
        diag["core_v22_hardened"] = True
    return ranked, diag


# ---------------------------------------------------------------------------
# Pillar-1 Hybrid (a) -> (b) -> (c) Receptor Assembly Engine
# ---------------------------------------------------------------------------


def _predict_cofold_quadrant(diag: dict[str, Any], cand: dict[str, Any] | None = None) -> str:
    """Co-fold-predicted receptor quadrant (`Asp129 g-` ONLY if >=70% co-fold votes agree).

    On near-50/50 Tyr161 splits (`0.45 <= exp_frac <= 0.55`), breaks the tie using the winning
    candidate's own `e5['tyr161_state']` instead of unconditionally forcing `expanded` (PR1-03).
    """
    exp_frac = float(diag.get("cofold_tyr161_expanded_frac", 0.0))
    cand_tyr = str((cand or {}).get("e5", {}).get("tyr161_state", "")).strip().lower()
    if 0.45 <= exp_frac <= 0.55 and cand_tyr in ("compact", "expanded"):
        tyr = cand_tyr
    else:
        tyr = "expanded" if exp_frac >= 0.50 else "compact"
    gminus_frac = float(diag.get("cofold_asp129_gminus_frac", 0.0))
    asp = "g-" if gminus_frac >= ASP129_GMINUS_MIN_VOTE else "t"
    return f"{tyr}_{asp}"


def _eval_strain_gate(
    mol_reloaded: Chem.Mol | None,
    *,
    soak_v2: bool = False,
) -> tuple[bool, bool]:
    """Evaluate raw Policy (a) and post-soak unrelieved strain gates.

    Args:
        mol_reloaded: Reloaded heavy-atom ligand molecule (or `None`).
        soak_v2: When `False` (default production), applies H-relaxed vacuum MMFF94s thresholds
            (`<= 25.0` / `<= 50.0 kcal/mol`). When `True`, applies Calib-A covalent-stripped
            screened MMFF94s (`dielModel=2, D=4.0`) gates (`policy_a_strain_ok` /
            `unrelieved_strain_ok`).

    Returns:
        Tuple `(policy_a_strain_ok, unrelieved_strain_ok)`.
    """
    if mol_reloaded is None:
        return True, True
    if not soak_v2:
        strain = _compute_hrel_mmff_strain_kcal(mol_reloaded)
        if strain is None:
            return True, True
        return (
            bool(strain <= MAX_COFOLD_RAW_STRAIN_KCAL),
            bool(strain <= MAX_UNRELIEVED_STRAIN_KCAL),
        )
    metrics = _compute_covalent_stripped_strain_metrics(mol_reloaded)
    if metrics is None:
        return True, True
    return bool(metrics["policy_a_strain_ok"]), bool(metrics["unrelieved_strain_ok"])


def assemble_cofold_candidate_hybrid_ab(
    cand: dict[str, Any],
    diag: dict[str, Any],
    expected_smiles: str,
    ref_3d_mol: Chem.Mol,
    *,
    forbidden_pdbs: set[str] | None = None,
    soak_v2: bool = False,
    his51_state: str = "hid",
) -> dict[str, Any] | None:
    """Apply Pillar-1 Hybrid (a) -> (b1) -> (b2) receptor policy to a winning candidate pose."""
    forb = set(forbidden_pdbs or set()) | set(BANNED_RECEPTORS)
    rec154_cache: dict[str, tuple[gemmi.Structure, list[str]]] = _WORKER_CTX["rec154_cache"]
    soak_cache: dict[str, gemmi.Structure] = _WORKER_CTX["soak_cache"]
    symwall_st: gemmi.Structure = _WORKER_CTX["symwall_st"]
    water_7h2o_st: gemmi.Structure | None = _WORKER_CTX.get("water_7h2o_st")

    # -----------------------------------------------------------------------
    # Policy (a): Primary — Winning Pose's Own Canonicalized Co-Fold Receptor
    # -----------------------------------------------------------------------
    cofold_fold_ok = False
    if cand["engine"] in ("protenix", "openfold3") and cand.get("cofold_rec_st") is not None:
        e5 = cand["e5"]
        n_heavy = int(cand["cofold_rec_n_heavy"])
        rmsd_27 = float(e5["raw_27ca_pocket_rmsd_A"])
        d_83_51 = float(e5["d_A_ASP83_B_HIS51_CA_A"])
        prot_bonds_ok, _ = check_protein_bond_integrity(cand["cofold_rec_st"])
        if prot_bonds_ok and cand.get("cofold_rec_lines"):
            # Re-verify after PDB %8.3f rounding so borderline float64 <= 1.650 A peptide
            # bonds (e.g. blind_challenge_328 A:THR60-TRP61 1.650021 A) cannot slip past
            # Policy (a)/(b1) and fail the reloaded-PDB final zip gate.
            rec_pdb_st = gemmi.read_pdb_string("\n".join(cand["cofold_rec_lines"]) + "\nEND\n")
            prot_bonds_ok, _ = check_protein_bond_integrity(rec_pdb_st)
        cofold_fold_ok = (
            n_heavy == 1476
            and rmsd_27 <= MAX_27CA_POCKET_RMSD_A
            and d_83_51 <= MAX_ASP83_HIS51_CA_A
            and bool(e5["ns2b_asp83_closed"])
            and bool(prot_bonds_ok)
        )
        if cofold_fold_ok:
            rec_st = cand["cofold_rec_st"]
            rec_lines = cand["cofold_rec_lines"]
            mol_7h2o = cand["mol_7h2o"]
            pdb_text = serialize_canonical_flavor4_pdb(rec_lines, mol_7h2o)
            ver = reload_and_verify_pdb_text(pdb_text, expected_smiles, ref_3d_mol)
            sym_ok_a = False
            strain_a_ok, strain_a_unrelieved_ok = _eval_strain_gate(
                ver.get("mol_reloaded"), soak_v2=soak_v2
            )
            if ver["ok"]:
                st_a = gemmi.read_pdb_string(pdb_text)
                sym_ok_a, _, _ = check_p4322_symmetry_clearance(
                    st_a, min_clearance=P4322_GATE_MIN_CLEARANCE_A
                )
                if sym_ok_a and strain_a_ok:
                    return {
                        "receptor_policy": "hybrid_a_raw_cofold",
                        "receptor_id": f"COFOLD_{cand['engine'].upper()}",
                        "pdb_text": pdb_text,
                        "verify": ver,
                        "soak_tel": None,
                        "predicted_quadrant": _predict_cofold_quadrant(diag, cand),
                    }

            # ---------------------------------------------------------------
            # Policy (b1): Two-pass 0.20/0.25 A -> 0.45/0.45 A Tethered Soak
            # Relief on Co-Fold Receptor (also triggered on high raw strain or
            # intramolecular / clash PB-27 failures such as blind_challenge_111)
            # ---------------------------------------------------------------
            high_strain_raw = not strain_a_ok
            cofold_soak_st = build_cofold_soak_structure(rec_st, symwall_st, water_7h2o_st)
            ok_b1, _, pdb_b1, tel_b1 = transactional_soak_relief(
                mol_7h2o,
                rec_st,
                rec_lines,
                cofold_soak_st,
                expected_smiles,
                ref_3d_mol,
                tether_wall_a=SOAK_TETHER_WALL_A,
                max_heavy_rmsd_a=MAX_SOAK_HEAVY_RMSD_A,
                allow_bond_repair=high_strain_raw,
                soak_v2=soak_v2,
                his51_state=his51_state,
            )
            if not ok_b1:
                pb_fail_set = {
                    tok.strip()
                    for tok in re.split(r"[;,]", str(ver.get("pb_fails", "")))
                    if tok.strip()
                }
                intramol_or_clash_only = bool(pb_fail_set) and pb_fail_set.issubset(
                    {
                        "non-aromatic_ring_non-flatness",
                        "aromatic_ring_flatness",
                        "bond_lengths",
                        "bond_angles",
                        "double_bond_flatness",
                        "internal_steric_clash",
                        "internal_energy",
                        "minimum_distance_to_protein",
                        "volume_overlap_with_protein",
                    }
                )
                if intramol_or_clash_only or high_strain_raw:
                    ok_b1, _, pdb_b1, tel_b1 = transactional_soak_relief(
                        mol_7h2o,
                        rec_st,
                        rec_lines,
                        cofold_soak_st,
                        expected_smiles,
                        ref_3d_mol,
                        tether_wall_a=0.45,
                        max_heavy_rmsd_a=0.45,
                        allow_bond_repair=True,
                        soak_v2=soak_v2,
                        his51_state=his51_state,
                    )
            if ok_b1:
                ver_b1 = reload_and_verify_pdb_text(pdb_b1, expected_smiles, ref_3d_mol)
                if ver_b1["ok"]:
                    st_b1 = gemmi.read_pdb_string(pdb_b1)
                    sym_ok_b1, _, _ = check_p4322_symmetry_clearance(
                        st_b1, min_clearance=P4322_GATE_MIN_CLEARANCE_A
                    )
                    _, strain_b1_unrelieved_ok = _eval_strain_gate(
                        ver_b1.get("mol_reloaded"), soak_v2=soak_v2
                    )
                    if sym_ok_b1 and strain_b1_unrelieved_ok:
                        return {
                            "receptor_policy": "hybrid_b1_cofold_soak",
                            "receptor_id": f"COFOLD_{cand['engine'].upper()}_SOAK",
                            "pdb_text": pdb_b1,
                            "verify": ver_b1,
                            "soak_tel": tel_b1,
                            "predicted_quadrant": _predict_cofold_quadrant(diag, cand),
                        }
            # If raw Policy (a) passed PB-27 + P4322 symmetry and strain is bounded,
            # keep Policy (a) to preserve native receptor while logging the attempted soak_tel.
            if ver["ok"] and sym_ok_a and strain_a_unrelieved_ok:
                return {
                    "receptor_policy": "hybrid_a_raw_cofold",
                    "receptor_id": f"COFOLD_{cand['engine'].upper()}",
                    "pdb_text": pdb_text,
                    "verify": ver,
                    "soak_tel": tel_b1,
                    "predicted_quadrant": _predict_cofold_quadrant(diag, cand),
                }

    # -----------------------------------------------------------------------
    # Policy (b2): Co-Fold-Guided True In-Quadrant Crystal Medoid Grafting
    # -----------------------------------------------------------------------
    pred_quad = _predict_cofold_quadrant(diag, cand)
    medoids = [pid for pid in QUADRANT_MEDOID_ORDER[pred_quad] if pid not in forb]
    assert not (set(medoids) & BANNED_RECEPTORS), f"Banned receptor leaked into {medoids}"

    pred_st = cand.get("pred_st_raw")
    pred_mol_in_frame = cand.get("mol_in_frame")

    for pid in medoids:
        if pid not in rec154_cache:
            continue
        med_st, med_lines = rec154_cache[pid]
        if pred_st is not None and pred_mol_in_frame is not None:
            r_mat, t_vec, _, _ = compute_bs4_transform_to_receptor(
                pred_st, pred_mol_in_frame, med_st, construct="195aa", bs_radius_a=4.0
            )
            graft_mol = apply_rigid_transform_to_mol(pred_mol_in_frame, r_mat, t_vec)
        else:
            # A5 / 7H2O-frame pose already aligned to 7H2O (receptors_154 are pre-aligned to 7H2O)
            graft_mol = Chem.Mol(cand["mol_7h2o"])

        pdb_raw = serialize_canonical_flavor4_pdb(med_lines, graft_mol)
        ver_raw = reload_and_verify_pdb_text(
            pdb_raw, expected_smiles, ref_3d_mol, rec_pdb_path=REC154_DIR / f"{pid}.pdb"
        )
        strain_b2_ok, strain_b2_unrelieved_ok = _eval_strain_gate(
            ver_raw.get("mol_reloaded"), soak_v2=soak_v2
        )
        high_strain_b2 = not strain_b2_ok
        if ver_raw["ok"]:
            sym_ok_b2, _, _ = check_p4322_symmetry_clearance(
                gemmi.read_pdb_string(pdb_raw), min_clearance=P4322_GATE_MIN_CLEARANCE_A
            )
            if sym_ok_b2 and not high_strain_b2:
                return {
                    "receptor_policy": "hybrid_b2_quadrant_medoid",
                    "receptor_id": pid,
                    "pdb_text": pdb_raw,
                    "verify": ver_raw,
                    "soak_tel": None,
                    "predicted_quadrant": pred_quad,
                }

        # Try two-pass 0.20/0.25 A -> 0.45/0.45 A tethered soak on this clean medoid
        tel_s: dict[str, Any] | None = None
        if pid in soak_cache:
            ok_s, _, pdb_s, tel_s = transactional_soak_relief(
                graft_mol,
                med_st,
                med_lines,
                soak_cache[pid],
                expected_smiles,
                ref_3d_mol,
                tether_wall_a=SOAK_TETHER_WALL_A,
                max_heavy_rmsd_a=MAX_SOAK_HEAVY_RMSD_A,
                allow_bond_repair=high_strain_b2,
                soak_v2=soak_v2,
                his51_state=his51_state,
            )
            if not ok_s:
                pb_fail_set_b2 = {
                    tok.strip()
                    for tok in re.split(r"[;,]", str(ver_raw.get("pb_fails", "")))
                    if tok.strip()
                }
                intramol_or_clash_b2 = bool(pb_fail_set_b2) and pb_fail_set_b2.issubset(
                    {
                        "non-aromatic_ring_non-flatness",
                        "aromatic_ring_flatness",
                        "bond_lengths",
                        "bond_angles",
                        "double_bond_flatness",
                        "internal_steric_clash",
                        "internal_energy",
                        "minimum_distance_to_protein",
                        "volume_overlap_with_protein",
                    }
                )
                if intramol_or_clash_b2 or high_strain_b2:
                    ok_s, _, pdb_s, tel_s = transactional_soak_relief(
                        graft_mol,
                        med_st,
                        med_lines,
                        soak_cache[pid],
                        expected_smiles,
                        ref_3d_mol,
                        tether_wall_a=0.45,
                        max_heavy_rmsd_a=0.45,
                        allow_bond_repair=True,
                        soak_v2=soak_v2,
                        his51_state=his51_state,
                    )
            if ok_s:
                ver_s = reload_and_verify_pdb_text(
                    pdb_s, expected_smiles, ref_3d_mol, rec_pdb_path=REC154_DIR / f"{pid}.pdb"
                )
                if ver_s["ok"]:
                    sym_ok_s, _, _ = check_p4322_symmetry_clearance(
                        gemmi.read_pdb_string(pdb_s), min_clearance=P4322_GATE_MIN_CLEARANCE_A
                    )
                    _, strain_s_unrelieved_ok = _eval_strain_gate(
                        ver_s.get("mol_reloaded"), soak_v2=soak_v2
                    )
                    if sym_ok_s and strain_s_unrelieved_ok:
                        return {
                            "receptor_policy": "hybrid_b2_quadrant_medoid_soak",
                            "receptor_id": pid,
                            "pdb_text": pdb_s,
                            "verify": ver_s,
                            "soak_tel": tel_s,
                            "predicted_quadrant": pred_quad,
                        }
        if ver_raw["ok"] and strain_b2_unrelieved_ok:
            sym_ok_b2_fb, _, _ = check_p4322_symmetry_clearance(
                gemmi.read_pdb_string(pdb_raw), min_clearance=P4322_GATE_MIN_CLEARANCE_A
            )
            if sym_ok_b2_fb:
                return {
                    "receptor_policy": "hybrid_b2_quadrant_medoid",
                    "receptor_id": pid,
                    "pdb_text": pdb_raw,
                    "verify": ver_raw,
                    "soak_tel": tel_s,
                    "predicted_quadrant": pred_quad,
                }

    return None


def _extract_ab_ca_coords(st: gemmi.Structure) -> np.ndarray:
    pts: list[list[float]] = []
    for ch in st[0]:
        if ch.name not in ("A", "B"):
            continue
        for res in ch:
            if "CA" in res:
                p = res["CA"][0].pos
                pts.append([p.x, p.y, p.z])
    return np.asarray(pts, dtype=np.float64)


def _resolve_cedar_receptor_pdb_id(cedar_st: gemmi.Structure) -> str:
    """Resolve exact crystal receptor PDB ID inside a Track-1 PDB via Kabsch CA RMSD (RC-O09)."""
    ref_cas: dict[str, np.ndarray] = _WORKER_CTX.get("track1_ref_cas", {})
    if not ref_cas:
        return "UNKNOWN"
    ca = _extract_ab_ca_coords(cedar_st)
    best_pid = "UNKNOWN"
    best_rmsd = 1e9
    for pid, r_ca in ref_cas.items():
        if len(ca) != len(r_ca) or len(ca) == 0:
            continue
        pc = ca - ca.mean(axis=0)
        qc = r_ca - r_ca.mean(axis=0)
        u, _, vt = np.linalg.svd(pc.T @ qc)
        d = float(np.sign(np.linalg.det(vt.T @ u.T)))
        r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        rmsd = float(np.sqrt(np.mean(np.sum((pc @ r.T - qc) ** 2, axis=1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_pid = pid
    return best_pid if best_rmsd < 0.05 else "UNKNOWN"


def assemble_cedar_verbatim_policy_c(
    cedar_pdb_text: str,
    expected_smiles: str,
    ref_3d_mol: Chem.Mol,
    *,
    allow_banned_receptor_graft: bool = False,
) -> dict[str, Any]:
    """Policy (c): Verbatim Track-1 pose + receptor (fix missing TERs + flavor=4, 0.000 A drift).

    When `allow_banned_receptor_graft=True` (unlocked fallbacks only; 0/122 locked targets use
    banned receptors) and `resolved_pid in BANNED_RECEPTORS` (e.g. 7I9O), BS4-grafts the Track-1
    ligand onto a clean non-banned medoid (`7I9N -> 7IA8 -> 7H1T`) with PB-27 + 2.35 A symwall
    verification so 0/400 submission targets ever ship a permanently banned receptor (OR6-03).
    """
    cedar_st, cedar_lig, _ = extract_cedar_receptor_and_ligand(cedar_pdb_text, expected_smiles)
    resolved_pid = _resolve_cedar_receptor_pdb_id(cedar_st)
    if allow_banned_receptor_graft and resolved_pid in BANNED_RECEPTORS:
        rec154_cache: dict[str, tuple[gemmi.Structure, list[str]]] = _WORKER_CTX.get(
            "rec154_cache", {}
        )
        for clean_pid in ("7I9N", "7IA8", "7H1T"):
            if clean_pid not in rec154_cache:
                continue
            med_st, med_lines = rec154_cache[clean_pid]
            r_mat, t_vec, _, _ = compute_bs4_transform_to_receptor(
                cedar_st, cedar_lig, med_st, construct="195aa", bs_radius_a=4.0
            )
            graft_lig = apply_rigid_transform_to_mol(cedar_lig, r_mat, t_vec)
            pdb_g = serialize_canonical_flavor4_pdb(med_lines, graft_lig)
            ver_g = reload_and_verify_pdb_text(
                pdb_g, expected_smiles, ref_3d_mol, rec_pdb_path=REC154_DIR / f"{clean_pid}.pdb"
            )
            if ver_g["ok"]:
                sym_ok_g, _, _ = check_p4322_symmetry_clearance(
                    gemmi.read_pdb_string(pdb_g), min_clearance=P4322_GATE_MIN_CLEARANCE_A
                )
                if sym_ok_g:
                    return {
                        "receptor_policy": "hybrid_c_track1_clean_medoid_graft",
                        "receptor_id": clean_pid,
                        "track1_receptor_pdb": resolved_pid,
                        "pdb_text": pdb_g,
                        "verify": ver_g,
                        "soak_tel": None,
                        "predicted_quadrant": "expanded_t",
                    }
    rec_lines, n_heavy = clean_receptor_pdb_lines_1476(cedar_st)
    assert n_heavy == 1476, f"Expected 1476 Track-1 receptor heavy atoms, got {n_heavy}"
    pdb_text = serialize_canonical_flavor4_pdb(rec_lines, cedar_lig)
    ver = reload_and_verify_pdb_text(pdb_text, expected_smiles, ref_3d_mol)
    return {
        "receptor_policy": "hybrid_c_track1_verbatim",
        "receptor_id": f"TRACK1_{resolved_pid}" if resolved_pid != "UNKNOWN" else "TRACK1_VERBATIM",
        "track1_receptor_pdb": resolved_pid,
        "pdb_text": pdb_text,
        "verify": ver,
        "soak_tel": None,
        "predicted_quadrant": "track1_verbatim",
    }


# ---------------------------------------------------------------------------
# Parallel Worker Setup & Per-Target Selector + Assembler
# ---------------------------------------------------------------------------


def _init_worker(payload: dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    RDLogger.DisableLog("rdApp.*")

    _WORKER_CTX.clear()
    _WORKER_CTX.update(payload)

    st_7h2o = gemmi.read_structure(str(REF_7H2O_PDB))
    st_7h2o.setup_entities()
    _WORKER_CTX["st_7h2o"] = st_7h2o
    _WORKER_CTX["symwall_st"] = gemmi.read_structure(str(SYMWALL_6SPAN_PDB))
    w_7h2o = SOAK_DIR / "7H2O.pdb"
    if not w_7h2o.exists():
        msg = f"Required pH 4.8 soak water reference missing: {w_7h2o}"
        raise FileNotFoundError(msg)
    _WORKER_CTX["water_7h2o_st"] = gemmi.read_structure(str(w_7h2o))

    # Pre-cache clean non-banned crystal medoids & soak structures (fail-fast, RC-O13)
    clean_medoids = sorted(
        {pid for plist in QUADRANT_MEDOID_ORDER.values() for pid in plist} - BANNED_RECEPTORS
    )
    rec154_cache: dict[str, tuple[gemmi.Structure, list[str]]] = {}
    soak_cache: dict[str, gemmi.Structure] = {}
    for pid in clean_medoids:
        rp = REC154_DIR / f"{pid}.pdb"
        if not rp.exists():
            msg = f"Required clean medoid receptor missing: {rp}"
            raise FileNotFoundError(msg)
        st = gemmi.read_structure(str(rp))
        st.setup_entities()
        rec_lines, n_h = clean_receptor_pdb_lines_1476(st)
        assert n_h == 1476
        rec154_cache[pid] = (st, rec_lines)
        sp = SOAK_DIR / f"{pid}.pdb"
        if not sp.exists():
            msg = f"Required pH 4.8 soak medoid missing: {sp}"
            raise FileNotFoundError(msg)
        soak_cache[pid] = gemmi.read_structure(str(sp))
    _WORKER_CTX["rec154_cache"] = rec154_cache
    _WORKER_CTX["soak_cache"] = soak_cache

    # Pre-cache known Track-1 receptor CA coords for exact Policy C provenance resolution (RC-O09)
    track1_ref_cas: dict[str, np.ndarray] = {}
    for pid in TRACK1_KNOWN_RECEPTORS:
        rp = REC154_DIR / f"{pid}.pdb"
        if rp.exists():
            track1_ref_cas[pid] = _extract_ab_ca_coords(gemmi.read_structure(str(rp)))
    _WORKER_CTX["track1_ref_cas"] = track1_ref_cas
    _WORKER_CTX["acc_patt"] = Chem.MolFromSmarts(s5.ACCEPTOR_SMARTS)
    _WORKER_CTX["hyd_patt"] = Chem.MolFromSmarts(s5.HYDROPHOBE_SMARTS)


def _load_structure_from_cofold_spec(spec: dict[str, Any]) -> gemmi.Structure:
    if spec["source_kind"] == "file":
        return gemmi.read_structure(str(spec["path"]))
    doc = gemmi.cif.read_string(spec["cif_bytes"].decode("utf-8"))
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.setup_entities()
    return st


def _process_target_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Run offline ingestion, stereo rebuild, CORE consensus & Hybrid (a)->(b)->(c) on 1 target."""
    tid = str(task["target_id"])
    smiles = str(task["smiles"])
    unlocked = bool(task.get("unlocked", True))
    locked_policy = str(task.get("locked_policy", "verbatim_track1"))
    cofold_specs: list[dict[str, Any]] = task.get("cofold_specs", [])
    track1_pdb_text: str | None = task.get("track1_pdb_text")
    a5_info: dict[str, Any] | None = task.get("a5_info")
    best_tmpl_sdf: str | None = task.get("best_tmpl_sdf")
    forbidden_pdbs: set[str] = set(task.get("forbidden_pdbs", []))
    score_gt_info: dict[str, str] | None = task.get("score_gt_info")
    borderline_t1_only = bool(task.get("borderline_t1_only", False))
    soak_v2 = bool(task.get("soak_v2", False))
    core_v22_hardened = bool(task.get("core_v22_hardened", False))
    his51_state = str(task.get("his51_state", "hid"))

    st_7h2o: gemmi.Structure = _WORKER_CTX["st_7h2o"]
    anchors: dict[str, np.ndarray] = _WORKER_CTX["anchors"]
    symwall_pts: np.ndarray = _WORKER_CTX["symwall_pts"]
    o_pts_all: np.ndarray = _WORKER_CTX["mscs_o_pts"]
    o_pdbs_all: list[str] = _WORKER_CTX["mscs_o_pdbs"]
    c_pts_all: np.ndarray = _WORKER_CTX["mscs_c_pts"]
    c_pdbs_all: list[str] = _WORKER_CTX["mscs_c_pdbs"]
    acc_patt = _WORKER_CTX["acc_patt"]
    hyd_patt = _WORKER_CTX["hyd_patt"]

    # LOO-mask MSCS hotspots if forbidden_pdbs are supplied
    if forbidden_pdbs:
        o_mask = np.array([p not in forbidden_pdbs for p in o_pdbs_all], dtype=bool)
        c_mask = np.array([p not in forbidden_pdbs for p in c_pdbs_all], dtype=bool)
        o_pts = o_pts_all[o_mask]
        c_pts = c_pts_all[c_mask]
    else:
        o_pts = o_pts_all
        c_pts = c_pts_all

    ref_3d_mol = make_ref_3d_mol(smiles)
    autos = get_heavy_automorphisms(smiles)

    # Optional A5 2-fragment merge pose in 7H2O frame
    a5_mol: Chem.Mol | None = None
    a5_coords: np.ndarray | None = None
    if a5_info is not None:
        a5_mol = map_sdf_pose_onto_smiles(Path(a5_info["sdf_path"]), smiles)
        if a5_mol is not None:
            a5_coords = get_heavy_coords(a5_mol)

    # Optional template SDF for SuCOS/shape (excluding forbidden PDBs)
    tmpl_mol: Chem.Mol | None = None
    if best_tmpl_sdf and Path(best_tmpl_sdf).exists():
        suppl_t = Chem.SDMolSupplier(best_tmpl_sdf, removeHs=True, sanitize=True)
        if suppl_t and suppl_t[0] is not None:
            tmpl_mol = suppl_t[0]

    # Fast path: locked target under verbatim_track1 OR unlocked target with 0 co-fold CIFs
    if track1_pdb_text is not None and (
        ((not unlocked) and locked_policy == "verbatim_track1") or (len(cofold_specs) == 0)
    ):
        asm = assemble_cedar_verbatim_policy_c(
            track1_pdb_text,
            smiles,
            ref_3d_mol,
            allow_banned_receptor_graft=unlocked,
        )
        a5_rmsd_vs_track1: float | None = None
        if a5_coords is not None:
            t1_st_tmp, t1_lig_tmp, _ = extract_cedar_receptor_and_ligand(track1_pdb_text, smiles)
            r_c, t_c, _, _ = compute_bs4_transform_to_receptor(
                t1_st_tmp, t1_lig_tmp, st_7h2o, construct="195aa"
            )
            t1_7h2o = get_heavy_coords(apply_rigid_transform_to_mol(t1_lig_tmp, r_c, t_c))
            a5_rmsd_vs_track1 = round(symmetry_aware_rmsd(t1_7h2o, a5_coords, autos), 3)

        mode = "locked_verbatim_track1" if not unlocked else "unlocked_no_cofold_track1_fallback"
        return {
            "target_id": tid,
            "unlocked": unlocked,
            "mode": mode,
            "selected_engine": "track1_physics",
            "selected_pose_tag": "track1_verbatim",
            "receptor_policy": asm["receptor_policy"],
            "receptor_id": asm["receptor_id"],
            "predicted_quadrant": asm["predicted_quadrant"],
            "n_cofold_cifs": 0,
            "a5_loaded": a5_mol is not None,
            "a5_rmsd_vs_track1_A": a5_rmsd_vs_track1,
            "chiral_rebuilt_winner": False,
            "n_poses_chiral_rebuilt": 0,
            "verify": {k: v for k, v in asm["verify"].items() if k != "mol_reloaded"},
            "pdb_text": asm["pdb_text"],
            "diag": {},
        }

    # -----------------------------------------------------------------------
    # Ingest ALL raw co-fold CIFs, rebuild 3D stereo IN-FRAME, align to 7H2O
    # -----------------------------------------------------------------------
    candidates: list[dict[str, Any]] = []
    ingest_errors: list[str] = []
    n_rebuilt_total = 0

    for spec in cofold_specs:
        engine = str(spec["engine"])
        pose_tag = str(spec["pose_tag"])
        try:
            pred_st = _load_structure_from_cofold_spec(spec)
            raw_mol, _ = extract_cofold_ligand_mol(pred_st, smiles)
            e5 = compute_e5_fold_closure_metrics(pred_st, REF_7H2O_PDB, construct="195aa")

            # In-frame 3D CIP/E-Z + |V|>=0.35 A^3 verification & rebuild BEFORE clustering
            poly_xyz, poly_rvdw = extract_structure_polymer_heavy_atoms(pred_st)
            mol_clean, was_rebuilt, stereo_chk = check_and_rebuild_3d_stereo_in_frame(
                raw_mol,
                smiles,
                guide_rec_xyz=poly_xyz,
                guide_rec_rvdw=poly_rvdw,
                min_tetrahedral_vol_a3=MIN_TETRAHEDRAL_VOL_A3,
                num_confs=20,
            )
            if was_rebuilt:
                n_rebuilt_total += 1

            # Exact <4.0 A contact-CA Kabsch into canonical 7H2O frame
            r_mat, t_vec, ca_rmsd, n_ca = compute_bs4_transform_to_receptor(
                pred_st, mol_clean, st_7h2o, construct="195aa", bs_radius_a=4.0
            )
            mol_7h2o = apply_rigid_transform_to_mol(mol_clean, r_mat, t_vec)
            coords_7h2o = get_heavy_coords(mol_7h2o)

            # Canonicalize raw co-fold receptor into 7H2O frame (1,476 heavy atoms, 0 OXT)
            cofold_rec_st, cofold_rec_lines, n_rec_heavy = canonicalize_cofold_receptor_to_7h2o(
                pred_st, r_mat, t_vec, construct="195aa"
            )
            rec_xyz, rec_rvdw = _extract_heavy_xyz_rvdw_from_st(cofold_rec_st, chains={"A", "B"})
            min_vdw_raw_rec = compute_min_vdw_ratio(
                coords_7h2o, get_heavy_rvdw(mol_7h2o), rec_xyz, rec_rvdw
            )

            # S1 confinement, 6-span sym-wall, S1-IFP, 131-DMSO MSCS, SuCOS
            # Use identical template SuCOS ref across co-fold and a5_merge (no A5 double-count)
            s1_meta = _score_pose_s1_and_symwall(mol_7h2o, coords_7h2o, anchors, symwall_pts)
            pharm_sum, pharm_mean, _, _ = s5.score_pose_mscs(
                mol_7h2o, coords_7h2o, o_pts, c_pts, acc_patt, hyd_patt
            )
            sucos = (
                compute_sucos_charge_invariant(mol_7h2o, tmpl_mol, smiles)
                if tmpl_mol is not None
                else 0.0
            )

            candidates.append(
                {
                    "engine": engine,
                    "pose_tag": pose_tag,
                    "pred_st_raw": pred_st,
                    "mol_in_frame": mol_clean,
                    "mol_7h2o": mol_7h2o,
                    "coords_7h2o": coords_7h2o,
                    "cofold_rec_st": cofold_rec_st,
                    "cofold_rec_lines": cofold_rec_lines,
                    "cofold_rec_n_heavy": n_rec_heavy,
                    "tyr161_oh_7h2o": _extract_tyr161_oh_7h2o(cofold_rec_st),
                    "e5": e5,
                    "bs4_ca_rmsd_A": round(ca_rmsd, 4),
                    "bs4_n_ca": n_ca,
                    "chiral_rebuilt": bool(was_rebuilt),
                    "stereo_ok": bool(stereo_chk["stereo_ok"]),
                    "n_bad_cip": int(stereo_chk["n_bad_cip"]),
                    "ez_ok": bool(stereo_chk["ez_ok"]),
                    "min_vdw_raw_rec": round(float(min_vdw_raw_rec), 4),
                    "mscs_pharm_sum": round(float(pharm_sum), 4),
                    "mscs_pharm_mean": round(float(pharm_mean), 4),
                    "sucos": round(float(sucos), 4),
                    "conf": spec.get("conf", {}),
                    **s1_meta,
                }
            )
        except Exception as exc:
            ingest_errors.append(f"{engine}/{pose_tag}: {type(exc).__name__}: {exc}")

    # Also include A5 crystallographic 2-fragment merge as a candidate if valid S1 & stereo-clean
    if a5_mol is not None and a5_coords is not None:
        a5_s1 = _score_pose_s1_and_symwall(a5_mol, a5_coords, anchors, symwall_pts)
        a5_ps, a5_pm, _, _ = s5.score_pose_mscs(a5_mol, a5_coords, o_pts, c_pts, acc_patt, hyd_patt)
        a5_sucos = (
            compute_sucos_charge_invariant(a5_mol, tmpl_mol, smiles)
            if tmpl_mol is not None
            else 0.0
        )
        a5_tyr_oh: np.ndarray | None = None
        a5_med_pdb = str((a5_info or {}).get("meta", {}).get("medoid_rec", "")).strip().upper()
        if a5_med_pdb and a5_med_pdb not in BANNED_RECEPTORS:
            med_p = REC154_DIR / f"{a5_med_pdb}.pdb"
            if med_p.exists():
                with contextlib.suppress(Exception):
                    a5_tyr_oh = _extract_tyr161_oh_7h2o(gemmi.read_structure(str(med_p)))
        candidates.append(
            {
                "engine": "a5_merge",
                "pose_tag": "a5_2frag_merge",
                "pred_st_raw": None,
                "mol_in_frame": None,
                "mol_7h2o": a5_mol,
                "coords_7h2o": a5_coords,
                "cofold_rec_st": None,
                "cofold_rec_lines": None,
                "cofold_rec_n_heavy": 0,
                "tyr161_oh_7h2o": a5_tyr_oh,
                "e5": {},
                "bs4_ca_rmsd_A": 0.0,
                "bs4_n_ca": 0,
                "chiral_rebuilt": False,
                "stereo_ok": True,
                "n_bad_cip": 0,
                "ez_ok": True,
                "min_vdw_raw_rec": 0.85,
                "mscs_pharm_sum": round(float(a5_ps), 4),
                "mscs_pharm_mean": round(float(a5_pm), 4),
                "sucos": round(float(a5_sucos), 4),
                "conf": {},
                **a5_s1,
            }
        )

    ranked, diag = score_and_rank_candidates_core(
        candidates, autos, a5_coords=a5_coords, core_v22_hardened=core_v22_hardened
    )

    # Check locked consensus_override guard & borderline-T1 guard when track1_pdb_text is available
    track1_7h2o_coords: np.ndarray | None = None
    if track1_pdb_text is not None:
        t1_st_tmp, t1_lig_tmp, _ = extract_cedar_receptor_and_ligand(track1_pdb_text, smiles)
        r_c, t_c, _, _ = compute_bs4_transform_to_receptor(
            t1_st_tmp, t1_lig_tmp, st_7h2o, construct="195aa"
        )
        track1_7h2o_coords = get_heavy_coords(apply_rigid_transform_to_mol(t1_lig_tmp, r_c, t_c))

    # Per-candidate guards enforced pre-assembly AND across every rank fallback (R2-03)
    locked_override_active = (
        (not unlocked) and locked_policy == "consensus_override" and track1_pdb_text is not None
    )
    borderline_guard_active = (
        borderline_t1_only and track1_pdb_text is not None and track1_7h2o_coords is not None
    )

    def _passes_locked_override_cand(cand: dict[str, Any]) -> bool:
        if track1_7h2o_coords is None:
            return False
        d_c = symmetry_aware_rmsd(cand["coords_7h2o"], track1_7h2o_coords, autos)
        return bool(
            cand.get("in_s1")
            and cand.get("symwall_ok")
            and cand.get("stereo_ok")
            and float(cand.get("frac_prot_agree_15A", 0.0)) >= LOCKED_OVERRIDE_MIN_ENGINE_FRAC
            and float(cand.get("frac_of3_agree_15A", 0.0)) >= LOCKED_OVERRIDE_MIN_ENGINE_FRAC
            and d_c > LOCKED_OVERRIDE_MIN_DEPART_A
        )

    def _passes_borderline_t1_cand(cand: dict[str, Any]) -> bool:
        if track1_7h2o_coords is None:
            return True
        d_c = symmetry_aware_rmsd(cand["coords_7h2o"], track1_7h2o_coords, autos)
        if d_c <= 2.0:
            return True
        d_po = diag.get("d_medoid_prot_of3_A")
        s1_contained = bool(cand.get("in_s1")) and (
            d_c <= 2.5 or float(cand.get("s1_ifp_score", 0.0)) >= 0.50
        )
        dual_agree = (
            d_po is not None
            and float(d_po) <= 2.0
            and float(cand.get("frac_prot_agree_15A", 0.0)) >= 0.30
            and float(cand.get("frac_of3_agree_15A", 0.0)) >= 0.30
        )
        ptx_expanded_override = (
            cand.get("engine") == "protenix"
            and bool(diag.get("of3_compact_blocked"))
            and cand.get("e5", {}).get("tyr161_state") == "expanded"
            and float(cand.get("frac_prot_agree_15A", 0.0)) >= 0.70
            and float(cand.get("lig_iptm") or 0.0) >= 0.90
        )
        return bool(s1_contained and (dual_agree or ptx_expanded_override))

    if locked_override_active:
        if ranked and track1_7h2o_coords is not None:
            diag["top_rmsd_vs_track1_A"] = round(
                symmetry_aware_rmsd(ranked[0]["coords_7h2o"], track1_7h2o_coords, autos), 3
            )
        if not any(_passes_locked_override_cand(c) for c in ranked):
            asm = assemble_cedar_verbatim_policy_c(
                track1_pdb_text,
                smiles,
                ref_3d_mol,
                allow_banned_receptor_graft=unlocked,
            )
            return {
                "target_id": tid,
                "unlocked": unlocked,
                "mode": "locked_consensus_kept_track1",
                "selected_engine": "track1_physics",
                "selected_pose_tag": "track1_verbatim",
                "receptor_policy": asm["receptor_policy"],
                "receptor_id": asm["receptor_id"],
                "predicted_quadrant": asm["predicted_quadrant"],
                "n_cofold_cifs": len(cofold_specs),
                "a5_loaded": a5_mol is not None,
                "chiral_rebuilt_winner": False,
                "n_poses_chiral_rebuilt": n_rebuilt_total,
                "verify": {k: v for k, v in asm["verify"].items() if k != "mol_reloaded"},
                "pdb_text": asm["pdb_text"],
                "diag": diag,
                "ingest_errors": ingest_errors,
            }

    # GY-001 S1-core containment + single-engine expanded-Tyr161 Protenix override (DEF-005-1):
    # Guard borderline-T1 / high-cov unlocked leads against out-of-S1 ejections without vetoing
    # genuine expanded-Tyr161 Protenix rescues when OpenFold3 is compact-Tyr161 blocked.
    if borderline_guard_active and ranked and not _passes_borderline_t1_cand(ranked[0]):
        asm = assemble_cedar_verbatim_policy_c(
            track1_pdb_text,
            smiles,
            ref_3d_mol,
            allow_banned_receptor_graft=unlocked,
        )
        if asm["verify"]["ok"]:
            return {
                "target_id": tid,
                "unlocked": unlocked,
                "mode": "borderline_t1_split_kept_track1",
                "selected_engine": "track1_physics",
                "selected_pose_tag": "track1_verbatim",
                "receptor_policy": asm["receptor_policy"],
                "receptor_id": asm["receptor_id"],
                "predicted_quadrant": asm["predicted_quadrant"],
                "n_cofold_cifs": len(cofold_specs),
                "a5_loaded": a5_mol is not None,
                "chiral_rebuilt_winner": False,
                "n_poses_chiral_rebuilt": n_rebuilt_total,
                "verify": {k: v for k, v in asm["verify"].items() if k != "mol_reloaded"},
                "pdb_text": asm["pdb_text"],
                "diag": diag,
                "ingest_errors": ingest_errors,
            }

    # Try assembling ranked candidates in descending CORE consensus order via Hybrid (a)->(b)
    winner_cand: dict[str, Any] | None = None
    winner_asm: dict[str, Any] | None = None
    winner_rank = -1
    top0_core = float(ranked[0]["core_score"]) if ranked else 0.0
    for r_idx, cand in enumerate(ranked):
        if locked_override_active and not _passes_locked_override_cand(cand):
            continue
        if borderline_guard_active and not _passes_borderline_t1_cand(cand):
            continue
        # Fallback outlier guard: opt-in Chow self-excluded floor (sigma=0.85 A, >=2 distinct
        # seeds <=1.25 A, strictly r_idx > 0) vs legacy PR1-02 guard for byte-exact replay.
        if core_v22_hardened:
            if (
                r_idx > 0
                and track1_pdb_text is not None
                and not _passes_chow_fallback_floor(cand, r_idx)
            ):
                continue
        elif (
            r_idx > 0
            and track1_pdb_text is not None
            and top0_core >= 0.50
            and float(cand["core_score"]) < 0.50 * top0_core
            and max(
                float(cand.get("frac_prot_agree_15A", 0.0)),
                float(cand.get("frac_of3_agree_15A", 0.0)),
            )
            < 0.20
        ):
            continue
        asm = assemble_cofold_candidate_hybrid_ab(
            cand,
            diag,
            smiles,
            ref_3d_mol,
            forbidden_pdbs=forbidden_pdbs,
            soak_v2=soak_v2,
            his51_state=his51_state,
        )
        if asm is not None and asm["verify"]["ok"]:
            winner_cand = cand
            winner_asm = asm
            winner_rank = r_idx
            break

    # Final safety net: if every co-fold candidate failed PB-27 and Track-1 is available, keep it
    if winner_asm is None or winner_cand is None:
        if track1_pdb_text is not None:
            asm = assemble_cedar_verbatim_policy_c(
                track1_pdb_text,
                smiles,
                ref_3d_mol,
                allow_banned_receptor_graft=unlocked,
            )
            return {
                "target_id": tid,
                "unlocked": unlocked,
                "mode": "cofold_pb_fail_track1_fallback",
                "selected_engine": "track1_physics",
                "selected_pose_tag": "track1_verbatim",
                "receptor_policy": asm["receptor_policy"],
                "receptor_id": asm["receptor_id"],
                "predicted_quadrant": asm["predicted_quadrant"],
                "n_cofold_cifs": len(cofold_specs),
                "a5_loaded": a5_mol is not None,
                "chiral_rebuilt_winner": False,
                "n_poses_chiral_rebuilt": n_rebuilt_total,
                "verify": {k: v for k, v in asm["verify"].items() if k != "mol_reloaded"},
                "pdb_text": asm["pdb_text"],
                "diag": diag,
                "ingest_errors": ingest_errors,
            }
        msg = f"Target {tid}: 0 candidates passed PB-27 + stereo (errors={ingest_errors})"
        raise RuntimeError(msg)

    # Optional ground-truth OST-2.12.0-exact Scorer v2 evaluation (Batch-0 validation)
    gt_scores: dict[str, Any] | None = None
    if score_gt_info is not None:
        raw_cif = (
            REPO_ROOT
            / "data"
            / "raw"
            / "openbind1_inputs"
            / "files"
            / f"pdb_0000{score_gt_info['pdb_id'].lower()}.cif.gz"
        )
        ref_st = _load_structure(raw_cif)
        ref_mol, _ = extract_ligand_mol_from_structure(ref_st, score_gt_info["comp_id"], smiles)
        pred_final_st = gemmi.read_pdb_string(winner_asm["pdb_text"])
        pred_final_st.setup_entities()
        mol_final = winner_asm["verify"]["mol_reloaded"]
        bisy, pli = compute_bisy_rmsd_and_lddt_pli(
            ref_st, ref_mol, pred_final_st, mol_final, bs_radius=4.0, add_mdl_contacts=True
        )
        lp = compute_lddt_lp(
            ref_st,
            pred_final_st,
            ref_mol=ref_mol,
            bs_radius=4.0,
            symmetric_swaps=True,
            penalize_missing=True,
            pocket_mode="p2p",
        )
        gt_scores = {
            "bisy_rmsd": round(float(bisy), 4),
            "lddt_pli": round(float(pli), 4),
            "lddt_lp": round(float(lp), 4),
            "composite_hit": bool(bisy < 1.5 and pli > 0.8 and winner_asm["verify"]["ok"]),
        }

    # Summarize all ranked candidates (lightweight telemetry, no Mol/Structure objects)
    cand_table = [
        {
            "rank": idx,
            "engine": c["engine"],
            "pose_tag": c["pose_tag"],
            "consensus_score": c["consensus_score"],
            "core_score": c["core_score"],
            "cross_engine_score": c["cross_engine_score"],
            "lig_iptm": c.get("lig_iptm"),
            "cal_conf": c.get("cal_conf"),
            "a5_agree_score": c["a5_agree_score"],
            "sucos": c["sucos"],
            "mscs_pharm_mean": c["mscs_pharm_mean"],
            "s1_ifp_score": c["s1_ifp_score"],
            "min_vdw_raw_rec": c["min_vdw_raw_rec"],
            "chiral_rebuilt": c["chiral_rebuilt"],
            "stereo_ok": c["stereo_ok"],
            "in_s1": c["in_s1"],
            "symwall_min_dist_A": c["symwall_min_dist_A"],
            "tyr161_state": c["e5"].get("tyr161_state") if c["e5"] else None,
            "asp129_rotamer": c["e5"].get("asp129_rotamer") if c["e5"] else None,
            "raw_27ca_pocket_rmsd_A": c["e5"].get("raw_27ca_pocket_rmsd_A") if c["e5"] else None,
            **(
                {
                    "n_excl_125A": c.get("n_excl_125A"),
                    "n_excl_distinct_seeds_125A": c.get("n_excl_distinct_seeds_125A"),
                    "core_excl_085": c.get("core_excl_085"),
                    "core_excl_150": c.get("core_excl_150"),
                }
                if core_v22_hardened
                else {}
            ),
        }
        for idx, c in enumerate(ranked)
    ]

    mode_str = "locked_consensus_overridden" if not unlocked else "unlocked_stage3_cofold"
    return {
        "target_id": tid,
        "unlocked": unlocked,
        "mode": mode_str,
        "selected_engine": winner_cand["engine"],
        "selected_pose_tag": winner_cand["pose_tag"],
        "selected_rank": winner_rank,
        "consensus_score": winner_cand["consensus_score"],
        "core_score": winner_cand["core_score"],
        "cross_engine_score": winner_cand["cross_engine_score"],
        "selected_lig_iptm": winner_cand.get("lig_iptm"),
        "selected_cal_conf": winner_cand.get("cal_conf"),
        "winner_frac_prot_agree_15A": winner_cand.get("frac_prot_agree_15A"),
        "winner_frac_of3_agree_15A": winner_cand.get("frac_of3_agree_15A"),
        "receptor_policy": winner_asm["receptor_policy"],
        "receptor_id": winner_asm["receptor_id"],
        "predicted_quadrant": winner_asm["predicted_quadrant"],
        "soak_tel": winner_asm["soak_tel"],
        "n_cofold_cifs": len(cofold_specs),
        "a5_loaded": a5_mol is not None,
        "chiral_rebuilt_winner": bool(winner_cand["chiral_rebuilt"]),
        "n_poses_chiral_rebuilt": n_rebuilt_total,
        "verify": {k: v for k, v in winner_asm["verify"].items() if k != "mol_reloaded"},
        "gt_scores": gt_scores,
        "diag": diag,
        "candidates": cand_table,
        "ingest_errors": ingest_errors,
        "pdb_text": winner_asm["pdb_text"],
    }


# ---------------------------------------------------------------------------
# Exhaustive Byte-Level Zip Verifier (400/400 Release Gate)
# ---------------------------------------------------------------------------


def _audit_single_zip_entry(args: tuple[str, str, str, str, bool]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    RDLogger.DisableLog("rdApp.*")
    tid, pdb_text, track1_txt, smi, is_locked = args
    ref_3d = make_ref_3d_mol(smi)
    ver = reload_and_verify_pdb_text(pdb_text, smi, ref_3d)

    t1_st, t1_lig, _ = extract_cedar_receptor_and_ligand(track1_txt, smi)
    pred_st = gemmi.read_pdb_string(pdb_text)
    pred_st.setup_entities()
    bisy_vs_track1 = (
        float(
            compute_bisy_rmsd_and_lddt_pli(
                t1_st, t1_lig, pred_st, ver["mol_reloaded"], bs_radius=4.0
            )[0]
        )
        if ver["mol_reloaded"] is not None
        else 999.0
    )
    return {
        "target_id": tid,
        "is_locked": is_locked,
        "ok": bool(ver["ok"]),
        "fmt_ok": bool(ver["fmt_ok"]),
        "pb_pass": bool(ver["pb_pass"]),
        "pb_fails": ver["pb_fails"],
        "stereo_ok": bool(ver["stereo_ok"]),
        "n_bad_cip": int(ver["n_bad_cip"]),
        "ez_ok": bool(ver["ez_ok"]),
        "n_header_leaks": int(ver["n_header_leaks"]),
        "n_ter": int(ver["n_ter"]),
        "n_ter_before_c": int(ver["n_ter_before_c"]),
        "n_rec_heavy": int(ver["n_rec_heavy"]),
        "n_rec_h": int(ver["n_rec_h"]),
        "bisy_rmsd_vs_track1_A": round(bisy_vs_track1, 4),
    }


def verify_final_zip_bytes(
    zip_path: Path,
    smi_map: dict[str, str],
    track1_txts: dict[str, str],
    locked_set: set[str],
    locked_policy: str,
    max_workers: int,
) -> dict[str, Any]:
    """Exhaustive 400/400 byte-level verification on the final compressed release zip."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        names = [info.filename for info in infos]
        expected_names = [f"blind_challenge_{i:03d}.pdb" for i in range(1, 401)]
        bad_dt = [info.filename for info in infos if info.date_time != ZIP_FIXED_DT]
        has_subdirs = any("/" in n for n in names)
        exact_names = sorted(names) == expected_names
        audit_args = [
            (
                tid,
                zf.read(f"{tid}.pdb").decode("utf-8"),
                track1_txts[tid],
                smi_map[tid],
                tid in locked_set,
            )
            for tid in sorted(smi_map.keys())
        ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_audit_single_zip_entry, audit_args))

    n_ok = sum(1 for r in rows if r["ok"])
    n_pb = sum(1 for r in rows if r["pb_pass"])
    n_stereo = sum(1 for r in rows if r["stereo_ok"])
    n_bad_cip = sum(r["n_bad_cip"] for r in rows)
    n_ez_fail = sum(1 for r in rows if not r["ez_ok"])
    n_fmt = sum(1 for r in rows if r["fmt_ok"])
    n_hdr_leaks = sum(r["n_header_leaks"] for r in rows)
    n_1476 = sum(1 for r in rows if r["n_rec_heavy"] == 1476 and r["n_rec_h"] == 0)
    n_2ter = sum(1 for r in rows if r["n_ter"] == 2 and r["n_ter_before_c"] == 2)

    locked_drifts = [r["bisy_rmsd_vs_track1_A"] for r in rows if r["is_locked"]]
    max_locked_drift = max(locked_drifts) if locked_drifts else 0.0
    locked_drift_ok = (locked_policy != "verbatim_track1") or (max_locked_drift <= 0.001)

    # Run canonical gates.py full post-serialization gate across all 400 PDBs (RC-O03/RC-O17)
    gates_ok, gates_errs = validate_submission_zip(
        zip_path,
        expected_ids=set(smi_map.keys()),
        expected_ligand_smiles=smi_map,
        run_full_gate=True,
        run_posebusters=False,
    )

    all_pass = (
        exact_names
        and not has_subdirs
        and len(bad_dt) == 0
        and n_ok == 400
        and n_pb == 400
        and n_stereo == 400
        and n_bad_cip == 0
        and n_ez_fail == 0
        and n_fmt == 400
        and n_hdr_leaks == 0
        and n_1476 == 400
        and n_2ter == 400
        and locked_drift_ok
        and gates_ok
    )
    return {
        "all_pass": bool(all_pass),
        "n_entries": len(names),
        "exact_400_flat_names": bool(exact_names and not has_subdirs),
        "n_bad_timestamps": len(bad_dt),
        "n_all_ok": n_ok,
        "n_pb27_pass": n_pb,
        "n_stereo_pass": n_stereo,
        "total_bad_cip_or_undetermined": n_bad_cip,
        "n_ez_fail": n_ez_fail,
        "n_fmt_ok": n_fmt,
        "total_header_leaks": n_hdr_leaks,
        "n_rec_1476_heavy_0h": n_1476,
        "n_exact_2_ter_before_c": n_2ter,
        "n_locked_checked": len(locked_drifts),
        "locked_max_bisy_vs_track1_A": round(float(max_locked_drift), 4),
        "locked_drift_gate_pass": bool(locked_drift_ok),
        "gates_full_pass": bool(gates_ok),
        "gates_n_errors": len(gates_errs),
        "gates_sample_errors": gates_errs[:15],
        "failed_entries": [r for r in rows if not r["ok"]][:10],
    }


# ---------------------------------------------------------------------------
# Shared Context Loader & Execution Entrypoints
# ---------------------------------------------------------------------------


def _build_shared_worker_payload() -> dict[str, Any]:
    symwall_st = gemmi.read_structure(str(SYMWALL_6SPAN_PDB))
    symwall_pts = np.asarray(
        [
            [a.pos.x, a.pos.y, a.pos.z]
            for ch in symwall_st[0]
            for res in ch
            for a in res.first_conformer()
            if not a.is_hydrogen()
        ],
        dtype=np.float64,
    )
    anchors = m2.parse_s1_ifp_anchors(REF_7H2O_PDB)
    mscs_data = json.loads(MSCS_JSON.read_text(encoding="utf-8"))
    o_pts = np.asarray([a["xyz"] for a in mscs_data["acceptors"]], dtype=np.float64)
    o_pdbs = [str(a["pdb_id"]).upper() for a in mscs_data["acceptors"]]
    c_pts = np.asarray([h["xyz"] for h in mscs_data["hydrophobes"]], dtype=np.float64)
    c_pdbs = [str(h["pdb_id"]).upper() for h in mscs_data["hydrophobes"]]
    return {
        "symwall_pts": symwall_pts,
        "anchors": anchors,
        "mscs_o_pts": o_pts,
        "mscs_o_pdbs": o_pdbs,
        "mscs_c_pts": c_pts,
        "mscs_c_pdbs": c_pdbs,
    }


def run_validate_batch0(
    *,
    raw_dir: Path = BATCH0_RAW_DIR,
    out_json: Path = BATCH0_VAL_JSON,
    workers: int = 5,
    soak_v2: bool = False,
    core_v22_hardened: bool = False,
    his51_state: str = "hid",
) -> dict[str, Any]:
    """Validate Stage-08 selector + Hybrid (a)->(b) across all 5 P4322 Batch-0 targets (20 CIFs)."""
    t0 = time.perf_counter()
    target_ids = {t["target_id"] for t in BATCH0_P4322_TARGETS}
    cofold_by_tid = discover_cofold_inputs([raw_dir], target_ids)
    total_cifs = sum(len(v) for v in cofold_by_tid.values())
    assert total_cifs == 20, f"Expected 20 raw Batch-0 CIFs in {raw_dir}, found {total_cifs}"

    if not ALIGNED_LIG_DIR.is_dir() or not any(ALIGNED_LIG_DIR.glob("*.sdf")):
        msg = (
            f"Missing aligned S1 holo ligands directory required for CORE v2.2 SuCOS: "
            f"{ALIGNED_LIG_DIR}"
        )
        raise FileNotFoundError(msg)

    payload = _build_shared_worker_payload()
    tasks: list[dict[str, Any]] = []
    for t in BATCH0_P4322_TARGETS:
        tid = t["target_id"]
        pid = t["pdb_id"]
        tasks.append(
            {
                "target_id": tid,
                "smiles": t["smiles_neutral"],
                "unlocked": True,
                "locked_policy": "verbatim_track1",
                "cofold_specs": cofold_by_tid[tid],
                "track1_pdb_text": None,
                "a5_info": None,
                "best_tmpl_sdf": None,
                "forbidden_pdbs": [pid],
                "score_gt_info": {"pdb_id": pid, "comp_id": t["comp_id"]},
                "borderline_t1_only": False,
                "soak_v2": bool(soak_v2),
                "core_v22_hardened": bool(core_v22_hardened),
                "his51_state": his51_state,
            }
        )

    n_workers = min(max(1, workers), len(tasks))
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_worker, initargs=(payload,)
    ) as ex:
        results = list(ex.map(_process_target_worker, tasks))

    # Load legacy grafting baseline from gate_b0b_report.json for direct comparison
    legacy_by_tid: dict[str, dict[str, Any]] = {}
    if BATCH0_LEGACY_REPORT.exists():
        leg = json.loads(BATCH0_LEGACY_REPORT.read_text(encoding="utf-8"))
        for row in leg.get("exported_targets", []):
            legacy_by_tid[row["target_id"]] = {
                "selected_receptor_pdb": row["selected_receptor_pdb"],
                "bisy_rmsd": row["bisy_rmsd"],
                "lddt_pli": row["lddt_pli"],
                "lddt_lp": row["lddt_lp"],
                "pb27_pass": row["pb27_pass"],
            }

    bisy_list = [r["gt_scores"]["bisy_rmsd"] for r in results]
    pli_list = [r["gt_scores"]["lddt_pli"] for r in results]
    lp_list = [r["gt_scores"]["lddt_lp"] for r in results]
    n_pb27 = sum(1 for r in results if r["verify"]["pb_pass"])
    n_ok = sum(1 for r in results if r["verify"]["ok"])
    n_hits = sum(1 for r in results if r["gt_scores"]["composite_hit"])
    n_bad_cip = sum(r["verify"]["n_bad_cip"] for r in results)
    n_ez_fail = sum(1 for r in results if not r["verify"]["ez_ok"])
    used_banned = [r["receptor_id"] for r in results if r["receptor_id"] in BANNED_RECEPTORS]

    mean_lp = float(np.mean(lp_list))
    mean_pli = float(np.mean(pli_list))
    mean_bisy = float(np.mean(bisy_list))
    legacy_mean_lp = (
        float(np.mean([v["lddt_lp"] for v in legacy_by_tid.values()]))
        if len(legacy_by_tid) == 5
        else 0.95404
    )
    legacy_mean_pli = (
        float(np.mean([v["lddt_pli"] for v in legacy_by_tid.values()]))
        if len(legacy_by_tid) == 5
        else 0.77652
    )
    legacy_mean_bisy = (
        float(np.mean([v["bisy_rmsd"] for v in legacy_by_tid.values()]))
        if len(legacy_by_tid) == 5
        else 1.91826
    )

    per_target_out: list[dict[str, Any]] = []
    for r in results:
        tid = r["target_id"]
        rec_out = {k: v for k, v in r.items() if k != "pdb_text"}
        if tid in legacy_by_tid:
            rec_out["legacy_graft_baseline"] = legacy_by_tid[tid]
            rec_out["delta_lddt_lp_vs_legacy"] = round(
                r["gt_scores"]["lddt_lp"] - legacy_by_tid[tid]["lddt_lp"], 4
            )
            rec_out["delta_lddt_pli_vs_legacy"] = round(
                r["gt_scores"]["lddt_pli"] - legacy_by_tid[tid]["lddt_pli"], 4
            )
            rec_out["delta_bisy_vs_legacy"] = round(
                r["gt_scores"]["bisy_rmsd"] - legacy_by_tid[tid]["bisy_rmsd"], 4
            )
        per_target_out.append(rec_out)

    gates = {
        "n_targets": len(results),
        "n_raw_cifs_ingested": total_cifs,
        "all_pb27_5_of_5": (n_pb27 == 5),
        "all_format_and_stereo_5_of_5": (n_ok == 5),
        "zero_chiral_or_ez_inversions": (n_bad_cip == 0 and n_ez_fail == 0),
        "zero_banned_receptors": (len(used_banned) == 0),
        "mean_lddt_lp_ge_0980": (mean_lp >= 0.980),
        "all_gates_pass": (
            n_pb27 == 5
            and n_ok == 5
            and n_bad_cip == 0
            and n_ez_fail == 0
            and len(used_banned) == 0
            and mean_lp >= 0.980
        ),
    }

    try:
        raw_dir_label = str(raw_dir.relative_to(REPO_ROOT))
    except ValueError:
        raw_dir_label = str(raw_dir)
    report = {
        "protocol": (
            "Stage-3 Offline Multi-Engine CORE Selector + Hybrid (a)->(b)->(c) Receptor Policy"
        ),
        "validation_set": "Phase B Batch-0 (5 P4322 Unseen Holos, 20 Raw Protenix+OF3 CIFs)",
        "raw_cofold_dir": raw_dir_label,
        "banned_receptors": sorted(BANNED_RECEPTORS),
        "core_sigma_A": CORE_SIGMA_A,
        "mscs_weight": MSCS_WEIGHT,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": {
            "n_targets": 5,
            "n_composite_hits": n_hits,
            "n_pb27_pass": n_pb27,
            "n_bad_cip": n_bad_cip,
            "n_ez_fail": n_ez_fail,
            "mean_bisy_rmsd_A": round(mean_bisy, 4),
            "mean_lddt_pli": round(mean_pli, 4),
            "mean_lddt_lp": round(mean_lp, 6),
            "legacy_graft_mean_bisy_rmsd_A": round(legacy_mean_bisy, 4),
            "legacy_graft_mean_lddt_pli": round(legacy_mean_pli, 4),
            "legacy_graft_mean_lddt_lp": round(legacy_mean_lp, 6),
            "delta_mean_lddt_lp_vs_legacy": round(mean_lp - legacy_mean_lp, 6),
            "delta_mean_lddt_pli_vs_legacy": round(mean_pli - legacy_mean_pli, 6),
            "delta_mean_bisy_rmsd_vs_legacy": round(mean_bisy - legacy_mean_bisy, 4),
            "receptor_policy_counts": dict(Counter(r["receptor_policy"] for r in results)),
            "selected_engine_counts": dict(Counter(r["selected_engine"] for r in results)),
        },
        "gates": gates,
        "per_target": per_target_out,
    }

    if soak_v2:
        report["soak_v2"] = True
    if core_v22_hardened:
        report["core_v22_hardened"] = True
    if his51_state.strip().lower() != "hid":
        report["his51_state"] = his51_state.strip().lower()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"[Stage-3 Batch-0] Completed in {report['elapsed_s']:.2f}s -> {out_json}")
    for r in per_target_out:
        gt = r["gt_scores"]
        print(
            f"  {r['target_id']}: {r['selected_engine']:9s} policy={r['receptor_policy']:22s} "
            f"rec={r['receptor_id']:18s} PB27={r['verify']['pb_pass']} "
            f"BiSy={gt['bisy_rmsd']:.3f} PLI={gt['lddt_pli']:.4f} "
            f"LP={gt['lddt_lp']:.4f} (dLP={r.get('delta_lddt_lp_vs_legacy', 0.0):+.4f})"
        )
    print(
        f"  MEAN: BiSy={mean_bisy:.4f} A (legacy {legacy_mean_bisy:.4f}), "
        f"PLI={mean_pli:.4f} (legacy {legacy_mean_pli:.4f}), "
        f"LDDT-LP={mean_lp:.6f} (legacy {legacy_mean_lp:.6f}, "
        f"delta={mean_lp - legacy_mean_lp:+.6f})"
    )

    assert gates["all_gates_pass"], f"Batch-0 validation gates FAILED: {gates}"
    print("[Stage-3 Batch-0] ALL GATES PASS (5/5 PB-27, 0 stereo defects, LDDT-LP >= 0.980)")
    return report


def run_blind400_assembly(
    *,
    out_zip: Path,
    cofold_inputs: list[Path],
    track1_zip: Path,
    a5_manifest: Path | None,
    starting_map_csv: Path,
    blinded_csv: Path,
    locked_policy: str,
    workers: int,
    telemetry_json: Path | None = None,
    soak_v2: bool = False,
    core_v22_hardened: bool = False,
    his51_state: str = "hid",
) -> dict[str, Any]:
    """Assemble full Blind-400 zip offline and run exhaustive 400/400 byte-level audit."""
    t0 = time.perf_counter()
    blind_df = pd.read_csv(blinded_csv)
    smi_map: dict[str, str] = dict(
        zip(blind_df["Molecule_Name"].astype(str), blind_df["SMILES"].astype(str), strict=True)
    )
    assert len(smi_map) == 400, f"Expected 400 blinded ligands, got {len(smi_map)}"
    valid_targets = set(smi_map.keys())

    start_df = pd.read_csv(starting_map_csv).set_index("molecule_name")
    locked_set = {
        str(tid)
        for tid, row in start_df.iterrows()
        if str(row["unlocked_for_stage2"]).strip().lower() not in ("true", "1")
    }
    assert len(locked_set) == 122, f"Expected 122 locked targets, got {len(locked_set)}"

    cofold_by_tid = (
        discover_cofold_inputs(cofold_inputs, valid_targets)
        if cofold_inputs
        else {t: [] for t in valid_targets}
    )
    a5_by_tid = load_a5_manifest(a5_manifest)

    track1_txts: dict[str, str] = {}
    with zipfile.ZipFile(track1_zip, "r") as zf:
        for tid in sorted(valid_targets):
            track1_txts[tid] = zf.read(f"{tid}.pdb").decode("utf-8")

    n_with_cofold = sum(1 for v in cofold_by_tid.values() if len(v) > 0)
    total_cifs = sum(len(v) for v in cofold_by_tid.values())
    print(
        f"[Stage-4 Assembly] locked_policy={locked_policy} workers={workers} "
        f"cofold_targets={n_with_cofold}/400 ({total_cifs} CIFs) a5_loaded={len(a5_by_tid)}"
    )

    if not ALIGNED_LIG_DIR.is_dir() or not any(ALIGNED_LIG_DIR.glob("*.sdf")):
        msg = (
            f"Missing aligned S1 holo ligands directory required for CORE v2.2 SuCOS: "
            f"{ALIGNED_LIG_DIR}"
        )
        raise FileNotFoundError(msg)

    payload = _build_shared_worker_payload()
    tasks: list[dict[str, Any]] = []
    for tid in sorted(valid_targets):
        row = start_df.loc[tid]
        unlocked = tid not in locked_set
        unlock_reasons = str(row.get("unlock_reasons", "")).strip()
        mcs_cov = float(row.get("mcs_s1_cov", 0.0))
        unlock_tokens = {tok.strip() for tok in unlock_reasons.split(";") if tok.strip()}
        borderline_t1_only = (
            unlocked
            and ("borderline_t1_cov_lt_0.80" in unlock_tokens)
            and (0.75 <= mcs_cov < 0.80)
            and not (
                {"steric_clash_vdw_lt_0.80", "mmff_strain_gt_15", "low_template_rscc_lt_0.78"}
                & unlock_tokens
            )
        )
        best_eid = str(row.get("best_template_entry_id", "")).strip()
        tmpl_sdf = ALIGNED_LIG_DIR / f"{best_eid}.sdf" if best_eid else None
        tasks.append(
            {
                "target_id": tid,
                "smiles": smi_map[tid],
                "unlocked": unlocked,
                "locked_policy": locked_policy,
                "cofold_specs": cofold_by_tid[tid],
                "track1_pdb_text": track1_txts[tid],
                "a5_info": a5_by_tid.get(tid),
                "best_tmpl_sdf": str(tmpl_sdf) if (tmpl_sdf and tmpl_sdf.exists()) else None,
                "forbidden_pdbs": [],
                "score_gt_info": None,
                "borderline_t1_only": borderline_t1_only,
                "soak_v2": bool(soak_v2),
                "core_v22_hardened": bool(core_v22_hardened),
                "his51_state": his51_state,
            }
        )

    # Dispatch co-folded targets first for balanced parallel scheduling
    tasks.sort(key=lambda t: (-len(t["cofold_specs"]), t["target_id"]))

    results_by_tid: dict[str, dict[str, Any]] = {}
    t_run = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(payload,)
    ) as ex:
        futs = [ex.submit(_process_target_worker, task) for task in tasks]
        for done_cnt, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            res = fut.result()
            results_by_tid[res["target_id"]] = res
            if done_cnt % 100 == 0 or done_cnt == 400:
                print(
                    f"[Stage-4 Assembly] Completed {done_cnt}/400 targets "
                    f"({time.perf_counter() - t_run:.1f}s)"
                )

    # Assert zero banned receptors across ALL 400 targets (no fallback exemption, OR6-03)
    banned_hits = []
    for tid, r in results_by_tid.items():
        rid = str(r["receptor_id"])
        cpid = rid.removeprefix("TRACK1_")
        if rid in BANNED_RECEPTORS or cpid in BANNED_RECEPTORS:
            banned_hits.append((tid, rid))
    assert not banned_hits, f"Banned receptors selected: {banned_hits[:10]}"

    # Write deterministic flat zip archive
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tid in sorted(results_by_tid.keys()):
            zi = zipfile.ZipInfo(filename=f"{tid}.pdb", date_time=ZIP_FIXED_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, results_by_tid[tid]["pdb_text"].encode("utf-8"))

    # Exhaustive 400/400 byte-level verification directly on final zip bytes
    t_ver = time.perf_counter()
    final_audit = verify_final_zip_bytes(
        out_zip,
        smi_map,
        track1_txts,
        locked_set,
        locked_policy,
        max_workers=workers,
    )
    zip_sha = sha256_file(out_zip)
    print(
        f"[Stage-4 Audit] Verified {out_zip.name} in {time.perf_counter() - t_ver:.1f}s: "
        f"all_pass={final_audit['all_pass']} PB27={final_audit['n_pb27_pass']}/400 "
        f"stereo={final_audit['n_stereo_pass']}/400 "
        f"locked_max_drift={final_audit['locked_max_bisy_vs_track1_A']} A sha256={zip_sha[:12]}"
    )
    if not final_audit["all_pass"]:
        print(json.dumps(final_audit, indent=2))
        msg = f"Final zip verification FAILED on {out_zip}"
        raise RuntimeError(msg)

    ordered = [results_by_tid[tid] for tid in sorted(results_by_tid.keys())]
    telemetry = {
        "protocol": "Stage-3 Offline Multi-Engine CORE Selector + Hybrid (a)->(b)->(c) Assembler",
        "output_zip": str(out_zip),
        "sha256": zip_sha,
        "locked_policy": locked_policy,
        "banned_receptors": sorted(BANNED_RECEPTORS),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": {
            "n_targets": 400,
            "n_locked": len(locked_set),
            "n_unlocked": 400 - len(locked_set),
            "n_targets_with_cofold_cifs": n_with_cofold,
            "n_total_cofold_cifs": total_cifs,
            "n_a5_merges_loaded": len(a5_by_tid),
            "mode_counts": dict(Counter(r["mode"] for r in ordered)),
            "receptor_policy_counts": dict(Counter(r["receptor_policy"] for r in ordered)),
            "receptor_id_counts": dict(Counter(r["receptor_id"] for r in ordered).most_common(20)),
            "selected_engine_counts": dict(Counter(r["selected_engine"] for r in ordered)),
        },
        "final_zip_audit": final_audit,
        "per_target": [
            {k: v for k, v in r.items() if k not in ("pdb_text", "candidates")} for r in ordered
        ],
    }
    if soak_v2:
        telemetry["soak_v2"] = True
    if core_v22_hardened:
        telemetry["core_v22_hardened"] = True
    if his51_state.strip().lower() != "hid":
        telemetry["his51_state"] = his51_state.strip().lower()
    if telemetry_json is not None:
        telemetry_json.parent.mkdir(parents=True, exist_ok=True)
        telemetry_json.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
        print(f"[Stage-3 Assembly] Telemetry written to {telemetry_json}")
    return telemetry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Stage-08 Offline Multi-Engine CORE Consensus Selector, Hybrid (a)->(b)->(c) "
            "Receptor Assembler & CalVer Release Packager"
        )
    )
    ap.add_argument(
        "--validate-batch0",
        action="store_true",
        help="Validate selector + Hybrid (a)->(b) on all 5 real P4322 Batch-0 targets (20 CIFs).",
    )
    ap.add_argument(
        "--batch0-raw-dir",
        type=Path,
        default=BATCH0_RAW_DIR,
        help="Raw Batch-0 co-fold outputs directory.",
    )
    ap.add_argument(
        "--batch0-out-json",
        type=Path,
        default=BATCH0_VAL_JSON,
        help="Output JSON path for Batch-0 validation report.",
    )
    ap.add_argument(
        "--dry-run-blind400",
        action="store_true",
        help="Run Blind-400 dry-run assembly & 400/400 byte audit into a non-official scratch zip.",
    )
    ap.add_argument(
        "--dry-run-out-zip",
        type=Path,
        default=Path("/tmp/stage4_dry_run_blind400.zip"),
        help="Non-official scratch zip path for --dry-run-blind400.",
    )
    ap.add_argument(
        "--assemble-zip",
        type=Path,
        default=None,
        help="Assemble release zip at this path (e.g. results/releases/base_assembly.zip).",
    )
    ap.add_argument(
        "--cofold-inputs",
        type=Path,
        nargs="*",
        default=[],
        help="Extracted raw co-fold directories and/or raw_cofold_outputs*.tar.gz archives.",
    )
    ap.add_argument(
        "--track1-zip",
        type=Path,
        default=DEFAULT_TRACK1_ZIP,
        help="Frozen Track-1 physics trunk zip for locked / fallback targets.",
    )
    ap.add_argument(
        "--a5-manifest",
        type=Path,
        default=None,
        help=(
            "Optional A5 2-fragment merge manifest JSON (auto-uses "
            "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json if present)."
        ),
    )
    ap.add_argument(
        "--no-a5",
        action="store_true",
        help="Disable auto-loading of the default A5 manifest.",
    )
    ap.add_argument(
        "--locked-policy",
        type=str,
        choices=("verbatim_track1", "consensus_override"),
        default="verbatim_track1",
        help="Locked-122 policy: verbatim_track1 (default) or consensus_override.",
    )
    ap.add_argument(
        "--starting-map-csv",
        type=Path,
        default=DEFAULT_STARTING_MAP_CSV,
        help="Blind-400 starting structure map CSV.",
    )
    ap.add_argument(
        "--blinded-csv",
        type=Path,
        default=DEFAULT_BLINDED_CSV,
        help="Official Blind-400 SMILES CSV.",
    )
    ap.add_argument(
        "--telemetry-json",
        type=Path,
        default=None,
        help="Optional output path for assembly telemetry JSON.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Parallel CPU workers (default: 12).",
    )
    ap.add_argument(
        "--soak-v2",
        action="store_true",
        default=False,
        help=(
            "Opt-in Stage-08 v2 soak hardening: Calib-A covalent-stripped MMFF94s "
            "(dielModel=2, D=4.0) strain gate, screened (2, 4.0) soak, truthful inv2 "
            "bond-repair check, complete-pairlist (100 A) dE_inter gate, and 7-residue "
            "active-site H-bond guard (default: off for byte-exact replay)."
        ),
    )
    ap.add_argument(
        "--core-v22-hardened",
        action="store_true",
        default=False,
        help=(
            "Opt-in Report #4 CORE v2.2 hardening: corrected Chow self-excluded fallback floor "
            "strictly for r_idx > 0 (>=2 distinct seeds <=1.25 A, core_excl(sigma=0.85 A)>=0.25), "
            "smooth eps_cross (eps=0.10) eliminating the 10-vs-0/10-vs-1 cliff, and mscs_norm std "
            "floor >= 0.50 (default: off for byte-exact replay)."
        ),
    )
    ap.add_argument(
        "--his51-state",
        type=str,
        choices=VALID_HIS51_STATES,
        default="hid",
        help=(
            "Protonation state of 0-H catalytic B:HIS51 in co-fold Policy (b1) soak shells: "
            "'hid' (default neutral replay state) or opt-in 'hip' (+1 doubly protonated)."
        ),
    )
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")

    if not (args.validate_batch0 or args.dry_run_blind400 or args.assemble_zip is not None):
        msg = "Specify at least one: --validate-batch0, --dry-run-blind400, or --assemble-zip"
        raise SystemExit(msg)

    a5_manifest: Path | None = args.a5_manifest
    if a5_manifest is None and (not args.no_a5) and DEFAULT_A5_MANIFEST.exists():
        a5_manifest = DEFAULT_A5_MANIFEST

    if args.validate_batch0:
        run_validate_batch0(
            raw_dir=args.batch0_raw_dir,
            out_json=args.batch0_out_json,
            workers=args.workers,
            soak_v2=args.soak_v2,
            core_v22_hardened=args.core_v22_hardened,
            his51_state=args.his51_state,
        )

    if args.dry_run_blind400:
        # Guard against ever clobbering an official release zip in dry-run mode
        resolved_dry = args.dry_run_out_zip.resolve()
        for protected_dir in (
            (REPO_ROOT / "results" / "releases").resolve(),
            (REPO_ROOT / "results" / "releases").resolve(),
        ):
            if protected_dir in resolved_dry.parents:
                msg = (
                    f"Refusing to write --dry-run-blind400 inside protected release dir: "
                    f"{resolved_dry}"
                )
                raise ValueError(msg)
        run_blind400_assembly(
            out_zip=args.dry_run_out_zip,
            cofold_inputs=list(args.cofold_inputs),
            track1_zip=args.track1_zip,
            a5_manifest=a5_manifest,
            starting_map_csv=args.starting_map_csv,
            blinded_csv=args.blinded_csv,
            locked_policy=args.locked_policy,
            workers=args.workers,
            telemetry_json=args.telemetry_json,
            soak_v2=args.soak_v2,
            core_v22_hardened=args.core_v22_hardened,
            his51_state=args.his51_state,
        )

    if args.assemble_zip is not None:
        run_blind400_assembly(
            out_zip=args.assemble_zip,
            cofold_inputs=list(args.cofold_inputs),
            track1_zip=args.track1_zip,
            a5_manifest=a5_manifest,
            starting_map_csv=args.starting_map_csv,
            blinded_csv=args.blinded_csv,
            locked_policy=args.locked_policy,
            workers=args.workers,
            telemetry_json=args.telemetry_json,
            soak_v2=args.soak_v2,
            core_v22_hardened=args.core_v22_hardened,
            his51_state=args.his51_state,
        )


if __name__ == "__main__":
    main()
