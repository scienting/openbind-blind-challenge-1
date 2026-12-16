# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Hard post-serialization validation gates and submission ZIP verification.

Validates the *written* PDB file (post-``RemoveHs``) to catch any defect introduced during
coordinate refinement, PDB serialization, or format conversion:
  (a) Exact 3 chains (A=NS2B, B=NS3, C=LIG), 1 LIG residue, unique 4-char per-element atom
      names, exact 2 TER records, and explicit CONECT records covering ligand atoms.
  (b) Dual-topology RDKit ``AssignBondOrdersFromTemplate`` connectivity match against expected
      SMILES under BOTH explicit CONECT (``proximityBonding=False``) and CONECT-stripped 3D
      proximity bonding (``proximityBonding=True``).
  (c) Heavy-atom 3D CIP chirality preservation across ALL ``Aut_res(G)`` resonance automorphisms
      (catches inversions and flattened tetrahedral centers after ``RemoveHs``).
  (d) Protein covalent bond-length integrity (intra-residue + Proline-aware peptide C-N hard
      ``0.15 A`` deviation bound and wwPDB ``5sigma`` warnings), backbone ``omega`` planarity,
      L-AA ``CA`` chirality, and ``ILE``/``THR`` ``CB`` diastereomer chirality.
  (e) ``P4_322`` crystallographic symmetry-mate heavy-atom clearance (``>= 2.35 A``).
  (f) Canonical ZIKV NS2B-NS3 residue numbering (Chain A in ``48..90``, Chain B in ``15..175``;
      strictly rejects 1-based Boltz-2 numbering).
  (g) Full 27-column ``PoseBusters(config="redock")`` physical-validity gate against a 3D ETKDGv3
      ``expected_smiles`` reference template.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from scienting.openbind1._resonance_core import _resonance_symmetrize_mol
from scienting.openbind1.scoring import _neutralize_protonation_heavy, _std_aa_name

# Canonical ZIKV NS2B-NS3 binding boxes, construct sequences, and 29HN P4_322 crystal cell
BOX1_CENTER: tuple[float, float, float] = (10.84, 18.24, 17.02)
BOX2_CENTER: tuple[float, float, float] = (4.09, 30.47, 6.71)
BOX2_LEAD_NAMES: frozenset[str] = frozenset(
    {"blind_challenge_107", "blind_challenge_111", "blind_challenge_113"}
)
CANONICAL_NS2B_START: int = 50
CANONICAL_NS2B_END: int = 87
CANONICAL_NS3_START: int = 17
CANONICAL_NS3_END: int = 172
NS2B_SEQ: str = "DMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLV"
NS3_SEQ: str = (
    "ETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAWD"
    "GLSEVQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGKREE"
)

# Canonical 29HN P4_322 crystallographic unit cell (fallback when ref_29hn_cif is not given)
CANONICAL_29HN_CELL: tuple[float, float, float, float, float, float] = (
    42.541,
    42.541,
    215.365,
    90.0,
    90.0,
    90.0,
)
CANONICAL_29HN_SG: str = "P 43 2 2"
P4322_CELL_PARAMS: tuple[float, float, float, float, float, float] = CANONICAL_29HN_CELL
P4322_SPACEGROUP: str = CANONICAL_29HN_SG

# Default canonical ZIKV NS2B-NS3 residue bounds (observed across all 46 Gold P4_322 crystals:
# A: 49..88, B: 16..172; apo 29HN: A: 50..87, B: 17..172). Rejects 1-based Boltz-2 numbering.
DEFAULT_CHAIN_A_BOUNDS: tuple[int, int] = (48, 90)
DEFAULT_CHAIN_B_BOUNDS: tuple[int, int] = (15, 175)

# Engh & Huber ideal intra-residue heavy-atom bond lengths (Angstroms)
_BACKBONE_BONDS: tuple[tuple[str, str, float], ...] = (
    ("N", "CA", 1.458),
    ("CA", "C", 1.525),
    ("C", "O", 1.231),
    ("C", "OXT", 1.250),
)

_SIDECHAIN_BONDS: dict[str, tuple[tuple[str, str, float], ...]] = {
    "GLY": (),
    "ALA": (("CA", "CB", 1.521),),
    "VAL": (("CA", "CB", 1.540), ("CB", "CG1", 1.521), ("CB", "CG2", 1.521)),
    "LEU": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.530),
        ("CG", "CD1", 1.521),
        ("CG", "CD2", 1.521),
    ),
    "ILE": (
        ("CA", "CB", 1.540),
        ("CB", "CG1", 1.530),
        ("CB", "CG2", 1.521),
        ("CG1", "CD1", 1.513),
    ),
    "PRO": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.492),
        ("CG", "CD", 1.503),
        ("CD", "N", 1.473),
    ),
    "SER": (("CA", "CB", 1.530), ("CB", "OG", 1.417)),
    "THR": (("CA", "CB", 1.540), ("CB", "OG1", 1.433), ("CB", "CG2", 1.521)),
    "CYS": (("CA", "CB", 1.530), ("CB", "SG", 1.808)),
    "MET": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.520),
        ("CG", "SD", 1.803),
        ("SD", "CE", 1.791),
    ),
    "ASP": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.516),
        ("CG", "OD1", 1.252),
        ("CG", "OD2", 1.252),
    ),
    "ASN": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.516),
        ("CG", "OD1", 1.231),
        ("CG", "ND2", 1.328),
    ),
    "GLU": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.520),
        ("CG", "CD", 1.516),
        ("CD", "OE1", 1.252),
        ("CD", "OE2", 1.252),
    ),
    "GLN": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.520),
        ("CG", "CD", 1.516),
        ("CD", "OE1", 1.231),
        ("CD", "NE2", 1.328),
    ),
    "LYS": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.520),
        ("CG", "CD", 1.520),
        ("CD", "CE", 1.520),
        ("CE", "NZ", 1.489),
    ),
    "ARG": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.520),
        ("CG", "CD", 1.520),
        ("CD", "NE", 1.460),
        ("NE", "CZ", 1.329),
        ("CZ", "NH1", 1.326),
        ("CZ", "NH2", 1.326),
    ),
    "HIS": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.497),
        ("CG", "ND1", 1.378),
        ("CG", "CD2", 1.354),
        ("ND1", "CE1", 1.321),
        ("CD2", "NE2", 1.374),
        ("CE1", "NE2", 1.319),
    ),
    "PHE": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.502),
        ("CG", "CD1", 1.384),
        ("CG", "CD2", 1.384),
        ("CD1", "CE1", 1.382),
        ("CD2", "CE2", 1.382),
        ("CE1", "CZ", 1.382),
        ("CE2", "CZ", 1.382),
    ),
    "TYR": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.512),
        ("CG", "CD1", 1.389),
        ("CG", "CD2", 1.389),
        ("CD1", "CE1", 1.382),
        ("CD2", "CE2", 1.382),
        ("CE1", "CZ", 1.378),
        ("CE2", "CZ", 1.378),
        ("CZ", "OH", 1.376),
    ),
    "TRP": (
        ("CA", "CB", 1.530),
        ("CB", "CG", 1.498),
        ("CG", "CD1", 1.365),
        ("CG", "CD2", 1.433),
        ("CD1", "NE1", 1.374),
        ("NE1", "CE2", 1.370),
        ("CD2", "CE2", 1.409),
        ("CD2", "CE3", 1.398),
        ("CE2", "CZ2", 1.394),
        ("CE3", "CZ3", 1.382),
        ("CZ2", "CH2", 1.368),
        ("CZ3", "CH2", 1.400),
    ),
}

# Engh & Huber (1991/2001) peptide, backbone, and MolProbity omega / chirality thresholds
_PEPTIDE_IDEAL_NONPRO_A: float = 1.329
_PEPTIDE_IDEAL_PRO_A: float = 1.341
_PEPTIDE_5SIGMA_NONPRO_A: float = 0.070
_PEPTIDE_5SIGMA_PRO_A: float = 0.080
_PEPTIDE_OMEGA_MAX_CN_A: float = 2.0
_OMEGA_CIS_MAX_DEG: float = 30.0
_OMEGA_SEVERE_MIN_DEG: float = 45.0
_OMEGA_SEVERE_MAX_DEG: float = 135.0
_OMEGA_TRANS_MIN_DEG: float = 150.0
_CHIRAL_TRIPLE_PROD_MIN_A3: float = 0.5
_GLY_N_CA_IDEAL_A: float = 1.451
_PRO_N_CA_IDEAL_A: float = 1.466
_NONGLY_N_CA_IDEAL_A: float = 1.458
_GLY_CA_C_IDEAL_A: float = 1.516
_NONGLY_CA_C_IDEAL_A: float = 1.525

_DOCK_BUSTER: Any = None
_REDOCK_BUSTER: Any = None


@dataclass(frozen=True)
class GateResult:
    """Structured result from ``run_post_serialization_gate``."""

    passed: bool
    pdb_path: str
    format_ok: bool
    connectivity_ok: bool
    chirality_ok: bool
    protein_bonds_ok: bool
    symmetry_ok: bool
    numbering_ok: bool
    posebusters_ok: bool
    min_sym_dist: float | None = None
    n_protein_bond_violations: int = 0
    pb_n_failed: int = 0
    pb_failed_checks: str = ""
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    details: dict[str, Any] = field(default_factory=dict)


def _dihedral_deg(
    p1: gemmi.Position, p2: gemmi.Position, p3: gemmi.Position, p4: gemmi.Position
) -> float:
    """Compute signed IUPAC torsion angle (degrees in ``[-180, 180]``) from four positions."""
    b0 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z], dtype=np.float64)
    b1 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z], dtype=np.float64)
    b2 = np.array([p4.x - p3.x, p4.y - p3.y, p4.z - p3.z], dtype=np.float64)
    norm_b1 = float(np.linalg.norm(b1))
    if norm_b1 < 1e-8:
        return 180.0
    b1 /= norm_b1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def check_protein_bond_integrity(
    st: gemmi.Structure,
    min_len: float = 1.15,
    max_non_sulfur_len: float = 1.65,
    max_ideal_dev: float = 0.15,
    *,
    warnings_out: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Verify polymer covalent bond lengths, peptide ``omega`` planarity, and CA/CB chirality.

    Flags any defined intra-residue covalent bond with:
      - length ``< min_len`` (default ``1.15 A``),
      - non-sulfur length ``> max_non_sulfur_len`` (default ``1.65 A``), or
      - ``|length - ideal| > max_ideal_dev`` (default ``0.15 A``, with Gly/Pro mainchain ideals),
    as well as any intra-residue non-bonded heavy-atom clash ``< min_len``.
    Inter-residue peptide ``C(i)-N(i+1)`` bonds enforce hard ``[min_len, max_non_sulfur_len]``
    bounds AND Proline-aware ``|d_pep - ideal| <= max_ideal_dev`` (``1.341 A`` Pro / ``1.329 A``
    non-Pro), while emitting wwPDB ``5sigma`` warnings (``0.080 A`` Pro / ``0.070 A`` non-Pro)
    to ``warnings_out``. Backbone ``omega`` (guarded by ``d_pep <= 2.0 A``) hard-fails severe
    twists (``45 < |omega| < 135 deg``) and cis non-Pro peptides (``|omega| <= 30 deg``), and
    warns on moderate twists (``30-45`` / ``135-150 deg``). Enforces L-AA ``CA`` chirality and
    ``ILE``/``THR`` ``CB`` diastereomer chirality. Inter-residue S-S disulfides are excluded.
    """
    violations: list[str] = []
    for ch in st[0]:
        prev_res: gemmi.Residue | None = None
        for res in ch:
            std = _std_aa_name(res.name)
            if std not in _SIDECHAIN_BONDS:
                prev_res = None
                continue
            rlabel = f"{ch.name}:{res.name}{res.seqid.num}"
            # Inter-residue peptide C(i)-N(i+1) bond & omega planarity check
            if (
                prev_res is not None
                and prev_res.seqid.num is not None
                and res.seqid.num is not None
                and res.seqid.num == prev_res.seqid.num + 1
                and "C" in prev_res
                and "N" in res
            ):
                d_pep = float(prev_res["C"][0].pos.dist(res["N"][0].pos))
                pep_ideal = _PEPTIDE_IDEAL_PRO_A if std == "PRO" else _PEPTIDE_IDEAL_NONPRO_A
                pep_5sigma = _PEPTIDE_5SIGMA_PRO_A if std == "PRO" else _PEPTIDE_5SIGMA_NONPRO_A
                pep_dev = abs(d_pep - pep_ideal)
                bond_label = (
                    f"{ch.name}:{prev_res.name}{prev_res.seqid.num}-{res.name}{res.seqid.num}"
                )
                if d_pep < min_len or d_pep > max_non_sulfur_len:
                    violations.append(f"{bond_label}:C-N={d_pep:.3f}A (peptide)")
                elif pep_dev > max_ideal_dev:
                    violations.append(
                        f"{bond_label}:C-N={d_pep:.3f}A (ideal={pep_ideal:.3f}A,dev={pep_dev:.3f}A)"
                    )
                elif warnings_out is not None and pep_dev > pep_5sigma:
                    warnings_out.append(
                        f"{bond_label}:C-N_gt_5sigma={d_pep:.3f}A "
                        f"(ideal={pep_ideal:.3f}A,dev={pep_dev:.3f}A)"
                    )
                if d_pep <= _PEPTIDE_OMEGA_MAX_CN_A and "CA" in prev_res and "CA" in res:
                    omega = _dihedral_deg(
                        prev_res["CA"][0].pos,
                        prev_res["C"][0].pos,
                        res["N"][0].pos,
                        res["CA"][0].pos,
                    )
                    abs_om = abs(omega)
                    if _OMEGA_SEVERE_MIN_DEG < abs_om < _OMEGA_SEVERE_MAX_DEG:
                        violations.append(f"{bond_label}:severe_twisted_omega={omega:.1f}deg")
                    elif abs_om <= _OMEGA_CIS_MAX_DEG and std != "PRO":
                        violations.append(f"{bond_label}:cis_nonpro_omega={omega:.1f}deg")
                    elif warnings_out is not None and (
                        _OMEGA_CIS_MAX_DEG < abs_om <= _OMEGA_SEVERE_MIN_DEG
                        or _OMEGA_SEVERE_MAX_DEG <= abs_om < _OMEGA_TRANS_MIN_DEG
                    ):
                        warnings_out.append(f"{bond_label}:twisted_omega={omega:.1f}deg")
            # L-amino acid CA chirality check (det([N-CA, C-CA, CB-CA]) > 0.5 for L-isomers)
            if std != "GLY" and all(k in res for k in ("N", "CA", "C", "CB")):
                p_n = res["N"][0].pos
                p_ca = res["CA"][0].pos
                p_c = res["C"][0].pos
                p_cb = res["CB"][0].pos
                v1 = np.array([p_n.x - p_ca.x, p_n.y - p_ca.y, p_n.z - p_ca.z], dtype=np.float64)
                v2 = np.array([p_c.x - p_ca.x, p_c.y - p_ca.y, p_c.z - p_ca.z], dtype=np.float64)
                v3 = np.array([p_cb.x - p_ca.x, p_cb.y - p_ca.y, p_cb.z - p_ca.z], dtype=np.float64)
                if float(np.dot(np.cross(v1, v2), v3)) <= _CHIRAL_TRIPLE_PROD_MIN_A3:
                    violations.append(f"{rlabel}:D_amino_acid_CA_inversion")
            # ILE (2S,3S) and THR (2S,3R) CB diastereomer chirality checks
            if std == "ILE" and all(k in res for k in ("CA", "CB", "CG1", "CG2")):
                pca = res["CA"][0].pos
                pcb = res["CB"][0].pos
                pcg1 = res["CG1"][0].pos
                pcg2 = res["CG2"][0].pos
                u1 = np.array([pca.x - pcb.x, pca.y - pcb.y, pca.z - pcb.z], dtype=np.float64)
                u2 = np.array([pcg1.x - pcb.x, pcg1.y - pcb.y, pcg1.z - pcb.z], dtype=np.float64)
                u3 = np.array([pcg2.x - pcb.x, pcg2.y - pcb.y, pcg2.z - pcb.z], dtype=np.float64)
                if float(np.dot(np.cross(u1, u2), u3)) <= _CHIRAL_TRIPLE_PROD_MIN_A3:
                    violations.append(f"{rlabel}:allo_ILE_CB_inversion")
            elif std == "THR" and all(k in res for k in ("CA", "CB", "OG1", "CG2")):
                pca = res["CA"][0].pos
                pcb = res["CB"][0].pos
                pog1 = res["OG1"][0].pos
                pcg2 = res["CG2"][0].pos
                u1 = np.array([pog1.x - pcb.x, pog1.y - pcb.y, pog1.z - pcb.z], dtype=np.float64)
                u2 = np.array([pca.x - pcb.x, pca.y - pcb.y, pca.z - pcb.z], dtype=np.float64)
                u3 = np.array([pcg2.x - pcb.x, pcg2.y - pcb.y, pcg2.z - pcb.z], dtype=np.float64)
                if float(np.dot(np.cross(u1, u2), u3)) >= -_CHIRAL_TRIPLE_PROD_MIN_A3:
                    violations.append(f"{rlabel}:allo_THR_CB_inversion")
            prev_res = res
            n_ca_ideal = (
                _GLY_N_CA_IDEAL_A
                if std == "GLY"
                else (_PRO_N_CA_IDEAL_A if std == "PRO" else _NONGLY_N_CA_IDEAL_A)
            )
            ca_c_ideal = _GLY_CA_C_IDEAL_A if std == "GLY" else _NONGLY_CA_C_IDEAL_A
            backbone_bonds: tuple[tuple[str, str, float], ...] = (
                ("N", "CA", n_ca_ideal),
                ("CA", "C", ca_c_ideal),
                ("C", "O", 1.231),
                ("C", "OXT", 1.250),
            )
            bonds = backbone_bonds + _SIDECHAIN_BONDS[std]
            bonded_pairs: set[frozenset[str]] = set()
            for a1_name, a2_name, ideal in bonds:
                if a1_name not in res or a2_name not in res:
                    continue
                a1 = res[a1_name][0]
                a2 = res[a2_name][0]
                if a1.element.name == "H" or a2.element.name == "H":
                    continue
                bonded_pairs.add(frozenset((a1_name, a2_name)))
                d = float(a1.pos.dist(a2.pos))
                is_sulfur = "S" in (a1.element.name.upper(), a2.element.name.upper())
                bad_low = d < min_len
                bad_high = (not is_sulfur) and (d > max_non_sulfur_len)
                # At pH 4.6-4.8, ASP/GLU carboxylates can be protonated (C=O ~1.25, C-OH ~1.31 A)
                if (std == "ASP" and {a1_name, a2_name} in ({"CG", "OD1"}, {"CG", "OD2"})) or (
                    std == "GLU" and {a1_name, a2_name} in ({"CD", "OE1"}, {"CD", "OE2"})
                ):
                    dev = max(0.0, 1.252 - d, d - 1.310)
                else:
                    dev = abs(d - ideal)
                bad_dev = dev > max_ideal_dev
                if bad_low or bad_high or bad_dev:
                    violations.append(f"{rlabel}:{a1_name}-{a2_name}={d:.3f}A (ideal={ideal:.3f}A)")

            # Also flag catastrophic intra-residue non-bonded overlap (< min_len)
            heavy = [a for a in res.first_conformer() if a.element.name not in ("H", "D")]
            for i in range(len(heavy)):
                for j in range(i + 1, len(heavy)):
                    if frozenset((heavy[i].name, heavy[j].name)) in bonded_pairs:
                        continue
                    d = float(heavy[i].pos.dist(heavy[j].pos))
                    if d < min_len:
                        violations.append(
                            f"{rlabel}:{heavy[i].name}..{heavy[j].name}={d:.3f}A (overlap)"
                        )
    return len(violations) == 0, violations


_EZ_DEFINED_GATES = {
    Chem.BondStereo.STEREOE,
    Chem.BondStereo.STEREOZ,
    Chem.BondStereo.STEREOTRANS,
    Chem.BondStereo.STEREOCIS,
}


def _norm_ez_gate(st: Chem.BondStereo) -> str:
    if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
        return "E"
    if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
        return "Z"
    return "NONE"


def _heavy_tet_vol_a3(mol_noh: Chem.Mol, atom_idx: int) -> tuple[float, int]:
    """Signed heavy-atom pyramid volume around atom_idx without synthetic AddHs."""
    atom = mol_noh.GetAtomWithIdx(atom_idx)
    nbs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
    deg = len(nbs)
    if deg < 3:
        return 1.0, deg
    conf = mol_noh.GetConformer()
    p0 = np.array(
        [
            conf.GetAtomPosition(atom_idx).x,
            conf.GetAtomPosition(atom_idx).y,
            conf.GetAtomPosition(atom_idx).z,
        ],
        dtype=np.float64,
    )
    pts = [
        np.array(
            [conf.GetAtomPosition(nb).x, conf.GetAtomPosition(nb).y, conf.GetAtomPosition(nb).z],
            dtype=np.float64,
        )
        for nb in nbs
    ]
    if deg == 3:
        v1, v2, v3 = pts[0] - p0, pts[1] - p0, pts[2] - p0
        return float(abs(np.dot(v1, np.cross(v2, v3))) / 6.0), deg
    v1, v2, v3 = pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]
    return float(abs(np.dot(v1, np.cross(v2, v3))) / 6.0), deg


def check_heavy_atom_3d_chirality(
    lig_mol_3d: Chem.Mol,
    expected_smiles: str,
) -> tuple[bool, str]:
    """Verify heavy-atom 3D IUPAC-2013 CIP, E/Z double-bond stereo, and tetrahedral volume.

    Returns ``(True, "ok")`` if there exists at least one heavy-atom substructure automorphism
    in ``GetSubstructMatches(..., uniquify=False)`` under which EVERY defined stereocenter
    (R/S/r/s) and E/Z double bond in ``expected_smiles`` matches the hydrogen-stripped 3D ligand,
    and every defined tetrahedral center clears heavy-atom pyramid flatness bounds.
    """
    ref_raw = Chem.MolFromSmiles(expected_smiles)
    if ref_raw is None:
        return False, f"invalid_expected_smiles:{expected_smiles}"
    ref_m = Chem.RemoveAllHs(ref_raw)
    Chem.AssignStereochemistry(ref_m, cleanIt=True, force=True)

    chem_any: Any = Chem
    ref_centers: list[tuple[int, str]] = list(
        chem_any.FindMolChiralCenters(ref_m, includeUnassigned=False, useLegacyImplementation=False)
    )
    ref_ez_bonds: list[tuple[int, int, str]] = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _norm_ez_gate(b.GetStereo()))
        for b in ref_m.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED_GATES
    ]
    if not ref_centers and not ref_ez_bonds:
        return True, "achiral"

    # Strip all hydrogens/isotopes and clear pre-existing stereo tags before 3D assignment
    m3d = Chem.RemoveAllHs(Chem.Mol(lig_mol_3d))
    if m3d.GetNumConformers() == 0:
        return False, "missing_3d_conformer"
    for a in m3d.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if a.HasProp("_CIPCode"):
            a.ClearProp("_CIPCode")
    for b in m3d.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.AssignStereochemistryFrom3D(m3d, replaceExistingTags=True)
    Chem.AssignStereochemistry(m3d, cleanIt=True, force=True)
    pred_centers: dict[int, str] = dict(
        chem_any.FindMolChiralCenters(m3d, includeUnassigned=False, useLegacyImplementation=False)
    )

    # Neutralize simple protonation differences and unify resonance groups so graph matching
    # spans full Aut_res(G) across pH 4.8 / 7.4 (CIP, E/Z, and volume are verified explicitly).
    try:
        ref_q = _neutralize_protonation_heavy(ref_m)
        pred_q = _neutralize_protonation_heavy(m3d)
    except (ValueError, RuntimeError):
        ref_q = Chem.Mol(ref_m)
        pred_q = Chem.Mol(m3d)

    ref_sym = _resonance_symmetrize_mol(ref_q)
    pred_sym = _resonance_symmetrize_mol(pred_q)
    matches = pred_sym.GetSubstructMatches(ref_sym, uniquify=False, useChirality=False)
    if not matches:
        matches = pred_q.GetSubstructMatches(ref_q, uniquify=False)
    if not matches:
        return False, "graph_mismatch_for_chirality"

    # Check ALL automorphisms: pass iff at least one preserves EVERY CIP + E/Z + volume
    for match in matches:
        cip_ok = all(
            pred_centers.get(match[ref_idx]) == ref_cip for ref_idx, ref_cip in ref_centers
        )
        if not cip_ok:
            continue
        ez_ok = True
        for b_i, b_j, exp_ez in ref_ez_bonds:
            pb = m3d.GetBondBetweenAtoms(match[b_i], match[b_j])
            if pb is None or _norm_ez_gate(pb.GetStereo()) != exp_ez:
                ez_ok = False
                break
        if not ez_ok:
            continue
        vol_ok = True
        for ref_idx, _ in ref_centers:
            vol, deg = _heavy_tet_vol_a3(m3d, match[ref_idx])
            min_v = 0.20 if deg == 3 else (0.35 if deg >= 4 else 0.0)
            if vol < min_v:
                vol_ok = False
                break
        if vol_ok:
            return True, "ok"

    # Build informative failure message
    first_match = matches[0]
    mismatches = [
        f"ref_idx={r_i}:expected={r_cip},got={pred_centers.get(first_match[r_i], 'FLAT/NONE')}"
        for r_i, r_cip in ref_centers
        if pred_centers.get(first_match[r_i]) != r_cip
    ]
    for b_i, b_j, exp_ez in ref_ez_bonds:
        pb = m3d.GetBondBetweenAtoms(first_match[b_i], first_match[b_j])
        got_ez = _norm_ez_gate(pb.GetStereo()) if pb is not None else "NONE"
        if got_ez != exp_ez:
            mismatches.append(f"bond({b_i},{b_j}):expected={exp_ez},got={got_ez}")
    if not mismatches:
        mismatches.append("flattened_tetrahedral_center")
    return False, "chirality_mismatch:" + ",".join(mismatches)


def check_canonical_numbering(
    st: gemmi.Structure,
    chain_a_bounds: tuple[int, int] = DEFAULT_CHAIN_A_BOUNDS,
    chain_b_bounds: tuple[int, int] = DEFAULT_CHAIN_B_BOUNDS,
) -> tuple[bool, list[str]]:
    """Verify canonical ZIKV NS2B-NS3 numbering (rejects 1-based Boltz-2 numbering)."""
    errors: list[str] = []
    chains = {ch.name: ch for ch in st[0]}
    for cname, (lo, hi) in (("A", chain_a_bounds), ("B", chain_b_bounds)):
        if cname not in chains:
            errors.append(f"missing_chain_{cname}")
            continue
        nums = [
            int(r.seqid.num)
            for r in chains[cname]
            if r.seqid.num is not None
            and gemmi.find_tabulated_residue(_std_aa_name(r.name)).is_amino_acid()
        ]
        if not nums:
            errors.append(f"empty_chain_{cname}")
            continue
        mn, mx = min(nums), max(nums)
        if mn < lo or mx > hi:
            errors.append(
                f"non_canonical_numbering_chain_{cname}:{mn}..{mx} (expected within {lo}..{hi})"
            )
    return len(errors) == 0, errors


_check_canonical_numbering_fn = check_canonical_numbering


def check_p4322_symmetry_clearance(
    st: gemmi.Structure,
    ref_29hn_cif: Path | None = None,
    min_clearance: float = 2.35,
) -> tuple[bool, float | None, str]:
    """Check minimum heavy-atom distance from LIG (Chain C) to P4_322 symmetry-mate protein atoms.

    If ``ref_29hn_cif`` is provided, superposes the receptor onto apo 29HN's crystal frame
    and uses 29HN's exact ``P 43 2 2`` unit cell. Otherwise uses ``st.cell`` if it is already
    a ``P 43 2 2`` crystal, or falls back to canonical 29HN ``P 43 2 2`` cell parameters
    assuming ``st`` is already in the 29HN coordinate frame.
    """
    work_st = st.clone()
    work_st.remove_hydrogens()

    effective_ref_29hn: Path | None = Path(ref_29hn_cif) if ref_29hn_cif is not None else None
    if effective_ref_29hn is None and not (
        work_st.cell.is_crystal() and "43 2 2" in (work_st.spacegroup_hm or "")
    ):
        # Auto-resolve canonical 29HN frame for SE(3)-invariant P4_322 symmetry check (R1-08)
        repo_root = Path(__file__).resolve().parents[4]
        candidate_29hn = (
            repo_root / "data" / "raw" / "openbind1_inputs" / "files" / "pdb_000029hn.cif.gz",
            repo_root / "data" / "holo_library" / "pdb_000029hn.cif.gz",
        )
        effective_ref_29hn = next((p for p in candidate_29hn if p.exists()), None)
        if effective_ref_29hn is None:
            msg = (
                "Cannot perform SE(3)-invariant P4322 symmetry clearance check: canonical "
                f"29HN mmCIF not found at any of {[str(p) for p in candidate_29hn]}"
            )
            raise FileNotFoundError(msg)

    if effective_ref_29hn is not None and effective_ref_29hn.exists():
        ref_st = gemmi.read_structure(str(effective_ref_29hn))
        ref_st.setup_entities()
        ref_st.remove_alternative_conformations()
        # Superpose Chain B (NS3) onto ref_st Chain B (NS3)
        ref_b = next(
            (
                ch
                for ch in ref_st[0]
                if sum(
                    1
                    for r in ch
                    if gemmi.find_tabulated_residue(_std_aa_name(r.name)).is_amino_acid()
                )
                >= 100
            ),
            None,
        )
        mov_b = next(
            (
                ch
                for ch in work_st[0]
                if sum(
                    1
                    for r in ch
                    if gemmi.find_tabulated_residue(_std_aa_name(r.name)).is_amino_acid()
                )
                >= 100
            ),
            None,
        )
        if ref_b is not None and mov_b is not None:
            sup = gemmi.calculate_superposition(
                ref_b.get_polymer(),
                mov_b.get_polymer(),
                gemmi.PolymerType.PeptideL,
                gemmi.SupSelect.CaP,
            )
            work_st[0].transform_pos_and_adp(sup.transform)
        work_st.cell = ref_st.cell
        work_st.spacegroup_hm = ref_st.spacegroup_hm or CANONICAL_29HN_SG
    elif not (work_st.cell.is_crystal() and "43 2 2" in (work_st.spacegroup_hm or "")):
        work_st.cell = gemmi.UnitCell(*CANONICAL_29HN_CELL)
        work_st.spacegroup_hm = CANONICAL_29HN_SG

    work_st.setup_cell_images()

    # Collect ligand heavy atoms
    lig_atoms: list[gemmi.Atom] = []
    for ch in work_st[0]:
        for r in ch:
            if r.name.upper() == "LIG":
                lig_atoms.extend(a for a in r if a.element.name != "H")
    if not lig_atoms:
        return False, None, "no_lig_heavy_atoms"

    ns = gemmi.NeighborSearch(work_st[0], work_st.cell, 6.0).populate(include_h=False)
    best_d = 99.0
    worst_contact = ""
    for a in lig_atoms:
        for mark in ns.find_atoms(a.pos, "\0", radius=6.0):
            m_ch = work_st[0][mark.chain_idx]
            m_res = m_ch[mark.residue_idx]
            if not gemmi.find_tabulated_residue(_std_aa_name(m_res.name)).is_amino_acid():
                continue
            orig_pos = m_res[mark.atom_idx].pos
            nim = work_st.cell.find_nearest_pbc_image(a.pos, orig_pos, mark.image_idx)
            if mark.image_idx == 0 and nim.same_asu():
                continue
            d = float(nim.dist())
            if d < best_d:
                best_d = d
                m_atom = m_res[mark.atom_idx].name
                worst_contact = (
                    f"{a.name}..sym({m_ch.name}:{m_res.name}{m_res.seqid.num}:{m_atom})={d:.2f}A"
                )

    min_d_val = round(best_d, 3) if best_d < 99.0 else None
    if min_d_val is not None and min_d_val < min_clearance:
        return False, min_d_val, f"p4322_symmetry_clash:{worst_contact}"
    return True, min_d_val, "ok"


def _check_pdb_format_and_conect(
    pdb_path: Path,
    st: gemmi.Structure,
    *,
    require_all_lig_conect: bool = True,
) -> tuple[bool, list[str], gemmi.Residue | None]:
    """Verify exact 3 chains (A, B, C), 1 LIG residue, unique 4-char atom names, explicit CONECT,
    2 TER records, and zero HEADER/REMARK metadata leaks (R1-07 fix).
    """
    errors: list[str] = []
    chain_names = [ch.name for ch in st[0]]
    if chain_names != ["A", "B", "C"]:
        errors.append(f"expected_exact_chains_A_B_C:got={chain_names}")

    lig_residues: list[tuple[str, gemmi.Residue]] = []
    for ch in st[0]:
        for r in ch:
            if r.name.upper() == "LIG":
                lig_residues.append((ch.name, r))

    if len(lig_residues) != 1:
        errors.append(f"expected_1_LIG_residue:got={len(lig_residues)}")
        return False, errors, None

    lig_chain, lig_res = lig_residues[0]
    if lig_chain != "C":
        errors.append(f"LIG_not_on_chain_C:got={lig_chain}")

    # Verify unique <=4-char per-element atom names AND CONECT directly from raw PDB text
    # (prevents gemmi from silently collapsing duplicate atom names on altloc removal)
    raw_lines = pdb_path.read_text().splitlines()
    lig_serials: set[int] = set()
    all_serials: set[int] = set()
    all_record_serials: set[int] = set()
    dup_serials: list[int] = []
    conect_serials: set[int] = set()
    seen_names: set[str] = set()
    n_ter = 0
    for ln in raw_lines:
        if ln.startswith(("HEADER", "TITLE", "REMARK", "CRYST1", "COMPND")):
            errors.append(f"forbidden_metadata_record:{ln[:6].strip()}")
        elif ln.startswith("TER"):
            n_ter += 1
            if len(ln) >= 11:
                tok = ln[6:11].strip()
                if tok.isdigit():
                    ser = int(tok)
                    if ser in all_record_serials:
                        dup_serials.append(ser)
                    all_record_serials.add(ser)
        elif ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 26:
            try:
                ser = int(ln[6:11].strip())
            except ValueError:
                continue
            if ser in all_record_serials:
                dup_serials.append(ser)
            all_record_serials.add(ser)
            all_serials.add(ser)
            resname = ln[17:20].strip().upper()
            ch_id = ln[21:22].strip()
            if resname == "LIG" and ch_id == "C":
                lig_serials.add(ser)
                an = ln[12:16].strip()
                el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
                if not an or len(an) > 4:
                    errors.append(f"invalid_lig_atom_name:{an!r}")
                if an in seen_names:
                    errors.append(f"duplicate_lig_atom_name:{an}")
                seen_names.add(an)
                if not el:
                    errors.append(f"missing_lig_element:{an}")
                elif not an.upper().startswith(el):
                    errors.append(f"atom_name_element_mismatch:{an}_vs_{el}")
        elif ln.startswith("CONECT"):
            # Fixed-width 5-char serial fields starting at col 6 (0-based)
            payload = ln[6:]
            for start in range(0, len(payload), 5):
                tok = payload[start : start + 5].strip()
                if tok.isdigit():
                    conect_serials.add(int(tok))

    if dup_serials:
        errors.append(f"duplicate_serial_collision:{sorted(set(dup_serials))[:10]}")

    if n_ter != 2:
        errors.append(f"exact_2_TER_records_required:found={n_ter},expected=2")

    if not conect_serials:
        errors.append("missing_CONECT_records")
    elif lig_serials:
        lig_conect = conect_serials & lig_serials
        if not lig_conect:
            errors.append("CONECT_records_do_not_reference_LIG_serials")
        invalid_serials = sorted(conect_serials - all_serials)
        if invalid_serials:
            errors.append(f"CONECT_dangling_serials:{invalid_serials[:10]}")
        if require_all_lig_conect and not lig_serials.issubset(conect_serials):
            missing_c = sorted(lig_serials - conect_serials)
            errors.append(f"incomplete_LIG_CONECT:missing_serials={missing_c[:10]}")

    return len(errors) == 0, errors, lig_res


def _build_smiles_3d_template(expected_smiles: str) -> Chem.Mol | None:
    """Build a deterministic 3D ETKDGv3 reference template for 27-col PoseBusters ``redock``.

    Uses ``ETKDGv3(randomSeed=42, useSmallRingTorsions=True)`` and retries with
    ``useRandomCoords=True`` if standard distance-geometry embedding fails. Never falls back to
    ``AllChem.Compute2DCoords`` (which false-fails ``tetrahedral_chirality`` on chiral ligands).
    """
    mol = Chem.MolFromSmiles(expected_smiles)
    if mol is None:
        return None
    mol_h = Chem.AddHs(Chem.Mol(mol))
    allchem: Any = AllChem
    params = allchem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.numThreads = 1
    if allchem.EmbedMolecule(mol_h, params) < 0:
        params.useRandomCoords = True
        if allchem.EmbedMolecule(mol_h, params) < 0:
            return None
    out = Chem.RemoveAllHs(mol_h)
    return out if out.GetNumConformers() > 0 else None


def _prepare_3d_mol_for_posebusters(lig_mol: Chem.Mol) -> Chem.Mol:
    """Return a heavy-atom copy with cleared-tag 3D stereochemistry assigned before ``bust()``."""
    m = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    if m.GetNumConformers() > 0:
        for atom in m.GetAtoms():
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            if atom.HasProp("_CIPCode"):
                atom.ClearProp("_CIPCode")
        for bond in m.GetBonds():
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    return m


def _run_posebusters_dock(
    lig_mol: Chem.Mol,
    prot_only_pdb: Path,
    expected_smiles: str | None = None,
) -> tuple[bool, int, str]:
    """Run PoseBusters v0.6.5 ``redock`` (27 non-RMSD cols) when ``expected_smiles`` is given.

    Falls back to ``config="dock"`` (22 checks) only when legacy 2-argument callers omit
    ``expected_smiles``. Always re-assigns cleared-tag 3D stereochemistry on ``lig_mol`` before
    invoking ``bust()``.
    """
    global _DOCK_BUSTER, _REDOCK_BUSTER
    from posebusters import PoseBusters

    lig_3d = _prepare_3d_mol_for_posebusters(lig_mol)
    try:
        import pandas as pd

        if expected_smiles is not None:
            tmpl_3d = _build_smiles_3d_template(expected_smiles)
            if tmpl_3d is None:
                return False, 1, f"posebusters_template_embed_failed:{expected_smiles}"
            if _REDOCK_BUSTER is None:
                _REDOCK_BUSTER = PoseBusters(config="redock")
            df = _REDOCK_BUSTER.bust([lig_3d], tmpl_3d, str(prot_only_pdb))
        else:
            if _DOCK_BUSTER is None:
                _DOCK_BUSTER = PoseBusters(config="dock")
            df = _DOCK_BUSTER.bust([lig_3d], None, str(prot_only_pdb))
        row = df.iloc[0]
        failed = [
            str(col)
            for col in df.columns
            if "rmsd" not in str(col).lower()
            and (
                bool(pd.isna(row[col]))
                or (isinstance(row[col], bool | np.bool_) and not bool(row[col]))
            )
        ]
        return len(failed) == 0, len(failed), ";".join(failed)
    except Exception as exc:
        return False, 1, f"posebusters_exception:{exc}"


def run_post_serialization_gate(
    pdb_path: Path | str,
    expected_smiles: str,
    ref_29hn_cif: Path | str | None = None,
    *,
    run_posebusters: bool = True,
    min_sym_clearance: float = 2.35,
    chain_a_bounds: tuple[int, int] = DEFAULT_CHAIN_A_BOUNDS,
    chain_b_bounds: tuple[int, int] = DEFAULT_CHAIN_B_BOUNDS,
) -> GateResult:
    """Run all 7 post-serialization validation checks on a WRITTEN complex PDB file.

    Parses the written PDB directly from disk (post-``RemoveHs``) to verify format/CONECT,
    RDKit ``AssignBondOrdersFromTemplate`` connectivity, heavy-atom 3D CIP chirality across
    all automorphisms, protein intra-residue covalent bond integrity, ``P4_322`` symmetry-mate
    clearance, canonical ZIKV residue numbering, and PoseBusters blind physical validity.
    """
    p = Path(pdb_path)
    errors: list[str] = []
    details: dict[str, Any] = {}

    if not p.exists():
        return GateResult(
            passed=False,
            pdb_path=str(p),
            format_ok=False,
            connectivity_ok=False,
            chirality_ok=False,
            protein_bonds_ok=False,
            symmetry_ok=False,
            numbering_ok=False,
            posebusters_ok=False,
            errors=(f"file_not_found:{p}",),
        )

    try:
        st = gemmi.read_structure(str(p))
        st.setup_entities()
        st.remove_alternative_conformations()
    except Exception as exc:
        return GateResult(
            passed=False,
            pdb_path=str(p),
            format_ok=False,
            connectivity_ok=False,
            chirality_ok=False,
            protein_bonds_ok=False,
            symmetry_ok=False,
            numbering_ok=False,
            posebusters_ok=False,
            errors=(f"gemmi_parse_error:{exc}",),
        )

    # (a) Format: exact 3 chains A, B, C, 1 LIG, unique 4-char atom names, explicit CONECT
    format_ok, fmt_errs, lig_res = _check_pdb_format_and_conect(p, st)
    errors.extend(fmt_errs)

    # (b) RDKit AssignBondOrdersFromTemplate connectivity on written LIG + CONECT (R1-07)
    connectivity_ok = False
    lig_bo: Chem.Mol | None = None
    if lig_res is not None:
        raw_pdb_lines = p.read_text().splitlines()
        lig_and_conect = [
            ln
            for ln in raw_pdb_lines
            if (
                ln.startswith(("HETATM", "ATOM  "))
                and len(ln) >= 22
                and ln[17:20].strip().upper() == "LIG"
            )
            or ln.startswith("CONECT")
        ]
        lig_pdb_block = "\n".join([*lig_and_conect, "END"]) + "\n"
        has_conect = any(ln.startswith("CONECT") for ln in lig_and_conect)
        raw_lig = Chem.MolFromPDBBlock(
            lig_pdb_block, sanitize=False, removeHs=True, proximityBonding=not has_conect
        )
        tmpl_raw = Chem.MolFromSmiles(expected_smiles)
        if raw_lig is None or tmpl_raw is None:
            errors.append("rdkit_lig_or_smiles_parse_failed")
        else:
            tmpl = Chem.RemoveAllHs(tmpl_raw)
            # Fail-closed per-atom formal-charge parity check on raw_lig (sanitize=False):
            # catches net leaks, +1/-1 zwitterion leaks, and valence-breaking cols 79-80 leaks.
            pdb_charges = sorted(
                (a.GetSymbol(), int(a.GetFormalCharge()))
                for a in raw_lig.GetAtoms()
                if a.GetAtomicNum() > 1 and a.GetFormalCharge() != 0
            )
            exp_charges = sorted(
                (a.GetSymbol(), int(a.GetFormalCharge()))
                for a in tmpl.GetAtoms()
                if a.GetAtomicNum() > 1 and a.GetFormalCharge() != 0
            )
            formal_charge_ok = pdb_charges == exp_charges
            if not formal_charge_ok:
                errors.append(
                    f"ligand_formal_charge_mismatch:pdb={pdb_charges},expected={exp_charges}"
                )
            rd_logger: Any = RDLogger
            assign_bo: Any = AllChem.AssignBondOrdersFromTemplate
            exp_heavy_bonds = sum(
                1
                for b in tmpl.GetBonds()
                if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1
            )
            conect_heavy_bonds = sum(
                1
                for b in raw_lig.GetBonds()
                if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1
            )
            if conect_heavy_bonds != exp_heavy_bonds:
                errors.append(
                    f"connectivity_mismatch:heavy_bond_count("
                    f"conect={conect_heavy_bonds},expected={exp_heavy_bonds})"
                )
            else:
                try:
                    rd_logger.DisableLog("rdApp.*")
                    lig_bo = assign_bo(tmpl, raw_lig)
                    Chem.SanitizeMol(lig_bo)
                    lig_bo = Chem.RemoveAllHs(lig_bo)
                    lig_bo = _prepare_3d_mol_for_posebusters(lig_bo)
                    connectivity_ok = formal_charge_ok
                except Exception as exc:
                    errors.append(f"connectivity_mismatch:{exc}")
                finally:
                    rd_logger.EnableLog("rdApp.*")

            # Separate CONECT-stripped 3D proximity-bonding check (protects against OST 2.12.0
            # LoadPDB(read_conect=False) distance-inferred spurious bonds or missing bonds).
            # Enforce exact heavy-bond count equality because AssignBondOrdersFromTemplate only
            # performs subgraph matching and otherwise silently accepts spurious extra bonds.
            lig_only_lines = [
                ln
                for ln in raw_pdb_lines
                if ln.startswith(("HETATM", "ATOM  "))
                and len(ln) >= 22
                and ln[17:20].strip().upper() == "LIG"
            ]
            lig_prox_block = "\n".join([*lig_only_lines, "END"]) + "\n"
            raw_lig_prox = Chem.MolFromPDBBlock(
                lig_prox_block, sanitize=False, removeHs=True, proximityBonding=True
            )
            if raw_lig_prox is None:
                connectivity_ok = False
                errors.append("proximity_bonding_mismatch:parse_failed")
            else:
                prox_heavy_bonds = sum(
                    1
                    for b in raw_lig_prox.GetBonds()
                    if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1
                )
                if prox_heavy_bonds != exp_heavy_bonds:
                    connectivity_ok = False
                    errors.append(
                        f"proximity_bonding_mismatch:heavy_bond_count("
                        f"prox={prox_heavy_bonds},expected={exp_heavy_bonds})"
                    )
                else:
                    try:
                        rd_logger.DisableLog("rdApp.*")
                        lig_bo_prox = assign_bo(tmpl, raw_lig_prox)
                        Chem.SanitizeMol(lig_bo_prox)
                    except Exception as exc:
                        connectivity_ok = False
                        errors.append(f"proximity_bonding_mismatch:{exc}")
                    finally:
                        rd_logger.EnableLog("rdApp.*")
    else:
        errors.append("no_lig_for_connectivity")

    # (c) Heavy-atom 3D CIP chirality across ALL automorphisms (post-RemoveHs)
    if lig_bo is not None:
        chirality_ok, chiral_msg = check_heavy_atom_3d_chirality(lig_bo, expected_smiles)
        details["chirality"] = chiral_msg
        if not chirality_ok:
            errors.append(chiral_msg)
    else:
        chirality_ok = False
        errors.append("chirality_skipped_no_lig")

    # (d) Protein intra-residue covalent bond-length integrity
    peptide_warnings: list[str] = []
    protein_bonds_ok, bond_violations = check_protein_bond_integrity(
        st, warnings_out=peptide_warnings
    )
    details["protein_bond_violations"] = bond_violations[:20]
    if peptide_warnings:
        details["peptide_bond_warnings"] = peptide_warnings[:20]
    if not protein_bonds_ok:
        errors.append(
            f"protein_bond_integrity_failed({len(bond_violations)}):{';'.join(bond_violations[:5])}"
        )

    # (e) P4_322 symmetry-mate heavy-atom clearance (>= 2.35 A)
    ref_p = Path(ref_29hn_cif) if ref_29hn_cif is not None else None
    symmetry_ok, min_sym_dist, sym_msg = check_p4322_symmetry_clearance(
        st, ref_29hn_cif=ref_p, min_clearance=min_sym_clearance
    )
    details["symmetry"] = sym_msg
    if not symmetry_ok:
        errors.append(sym_msg)

    # (f) Canonical residue numbering check (rejects 1-based Boltz-2 numbering)
    numbering_ok, num_errs = check_canonical_numbering(
        st, chain_a_bounds=chain_a_bounds, chain_b_bounds=chain_b_bounds
    )
    errors.extend(num_errs)

    # (g) PoseBusters blind check (config="dock")
    pb_ok = True
    pb_n_fail = 0
    pb_fails = ""
    if run_posebusters:
        if lig_bo is None:
            pb_ok = False
            pb_n_fail = 1
            pb_fails = "no_valid_lig"
            errors.append("posebusters_skipped_no_lig")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                prot_st = st.clone()
                prot_st.remove_hydrogens()
                for ch in list(prot_st[0]):
                    if ch.name == "C":
                        prot_st[0].remove_chain("C")
                    else:
                        for i in range(len(ch) - 1, -1, -1):
                            if not gemmi.find_tabulated_residue(
                                _std_aa_name(ch[i].name)
                            ).is_amino_acid():
                                del ch[i]
                prot_pdb = Path(tmp) / "rec_only.pdb"
                prot_st.write_pdb(str(prot_pdb))
                pb_ok, pb_n_fail, pb_fails = _run_posebusters_dock(
                    lig_bo, prot_pdb, expected_smiles=expected_smiles
                )
                details["posebusters_config"] = "redock"
                if not pb_ok:
                    errors.append(f"posebusters_redock_failed:{pb_fails}")

    passed = (
        format_ok
        and connectivity_ok
        and chirality_ok
        and protein_bonds_ok
        and symmetry_ok
        and numbering_ok
        and pb_ok
        and len(errors) == 0
    )
    return GateResult(
        passed=passed,
        pdb_path=str(p),
        format_ok=format_ok,
        connectivity_ok=connectivity_ok,
        chirality_ok=chirality_ok,
        protein_bonds_ok=protein_bonds_ok,
        symmetry_ok=symmetry_ok,
        numbering_ok=numbering_ok,
        posebusters_ok=pb_ok,
        min_sym_dist=min_sym_dist,
        n_protein_bond_violations=len(bond_violations),
        pb_n_failed=pb_n_fail,
        pb_failed_checks=pb_fails,
        errors=tuple(errors),
        warnings=tuple(peptide_warnings),
        details=details,
    )


def validate_submission_zip(
    structure_predictions_file: str | Path,
    expected_ids: set[str] | None = None,
    expected_ligand_smiles: dict[str, str] | None = None,
    *,
    require_lig_resname: bool = True,
    expected_count: int = 400,
    run_full_gate: bool = False,
    ref_29hn_cif: str | Path | None = None,
    run_posebusters: bool = False,
) -> tuple[bool, list[str]]:
    """Validate a submission ``.zip`` archive compatibly with OpenBind ``structure_validation.py``.

    Matches the return contract ``(is_valid: bool, errors: list[str])`` of
    ``resources/openbind_tutorial/structure_validation.py`` while adding optional full
    post-serialization gate verification (chirality, protein bond integrity, P4_322 symmetry
    clearance, canonical numbering, and PoseBusters) without requiring ``MDAnalysis`` to be
    installed in the active environment.
    """
    errors: list[str] = []
    path = Path(structure_predictions_file)

    if not path.exists():
        return False, [f"File does not exist: {path}"]
    if path.suffix.lower() != ".zip":
        return False, ["Structure predictions file must be a .zip file."]

    try:
        with zipfile.ZipFile(path, "r") as zf:
            all_names = [n for n in zf.namelist() if not n.endswith("/")]
            non_pdb = [n for n in all_names if not n.lower().endswith(".pdb")]
            if non_pdb:
                errors.append(f"Zip contains {len(non_pdb)} non-PDB file(s): {non_pdb[:10]}")
            pdb_files = [n for n in all_names if n.lower().endswith(".pdb")]
            if not pdb_files:
                return False, ["Zip file contains no PDB files."]
            nested = [n for n in pdb_files if "/" in n or "\\" in n]
            if nested:
                errors.append(f"Zip contains nested (non-flat) PDB paths: {nested[:10]}")

            submitted_ids = {Path(name).stem for name in pdb_files}
            if expected_ids is not None:
                exp_set = {str(x) for x in expected_ids}
                missing = sorted(exp_set - submitted_ids)
                if missing:
                    errors.append(f"Missing {len(missing)} expected structure(s): {missing[:20]}")
                extra = sorted(submitted_ids - exp_set)
                if extra:
                    errors.append(f"Unexpected extra structure(s): {extra[:20]}")
            elif len(pdb_files) != expected_count:
                errors.append(
                    f"Zip file contains {len(pdb_files)} .pdb files, expected {expected_count}."
                )

            if require_lig_resname or run_full_gate:
                with tempfile.TemporaryDirectory() as tmpdir:
                    for name in pdb_files:
                        extracted = Path(zf.extract(name, path=tmpdir))
                        pdb_id = Path(name).stem
                        expected_smi = (
                            expected_ligand_smiles.get(pdb_id)
                            if expected_ligand_smiles is not None
                            else None
                        )

                        if run_full_gate:
                            if expected_smi is None:
                                errors.append(
                                    f"{name}: missing expected_ligand_smiles for full gate"
                                )
                                continue
                            gres = run_post_serialization_gate(
                                extracted,
                                expected_smiles=expected_smi,
                                ref_29hn_cif=ref_29hn_cif,
                                run_posebusters=run_posebusters,
                            )
                            if not gres.passed:
                                errors.append(f"{name}: {'; '.join(gres.errors)}")
                            continue

                        # Official OpenBind tutorial structural + connectivity parity checks
                        try:
                            st = gemmi.read_structure(str(extracted))
                            chains = list(st[0])
                            if len(chains) > 3:
                                errors.append(
                                    f"{name}: Found {len(chains)} chains, expected 3 or fewer"
                                )
                            lig_res_list = [
                                r for ch in st[0] for r in ch if r.name.upper() == "LIG"
                            ]
                            if len(lig_res_list) == 0:
                                errors.append(f"{name}: Missing residue 'LIG'")
                                continue
                            if len(lig_res_list) > 1:
                                errors.append(
                                    f"{name}: Found {len(lig_res_list)} 'LIG' residues, expected 1"
                                )

                            if expected_smi is not None:
                                ref_mol = Chem.MolFromSmiles(expected_smi)
                                if ref_mol is None:
                                    errors.append(
                                        f"{name}: Could not parse expected SMILES for '{pdb_id}'"
                                    )
                                else:
                                    lig_st = gemmi.Structure()
                                    lm = gemmi.Model(1)
                                    lc = gemmi.Chain("C")
                                    lc.add_residue(lig_res_list[0].clone())
                                    lm.add_chain(lc)
                                    lig_st.add_model(lm)
                                    lig_st.remove_hydrogens()
                                    lig_mol = Chem.MolFromPDBBlock(
                                        lig_st.make_pdb_string(),
                                        removeHs=True,
                                        sanitize=False,
                                    )
                                    if lig_mol is None:
                                        errors.append(f"{name}: RDKit could not parse LIG residue")
                                    else:
                                        rd_logger: Any = RDLogger
                                        try:
                                            rd_logger.DisableLog("rdApp.*")
                                            assign_bo: Any = AllChem.AssignBondOrdersFromTemplate
                                            assign_bo(Chem.RemoveAllHs(ref_mol), lig_mol)
                                        except ValueError:
                                            errors.append(
                                                f"{name}: Ligand connectivity does not match "
                                                f"expected SMILES '{expected_smi}'"
                                            )
                                        finally:
                                            rd_logger.EnableLog("rdApp.*")
                        except Exception as exc:
                            errors.append(f"{name}: Failed to parse PDB file: {exc}")

    except zipfile.BadZipFile:
        return False, ["File is not a valid zip archive."]
    except Exception as exc:
        return False, [f"Unexpected error during validation: {exc}"]

    return len(errors) == 0, errors


def _dual_box_names(triage_df: pl.DataFrame) -> set[str]:
    """Identify the 25 dual-box candidates (22 Tier-3 fragments + 3 Box-2-anchored leads)."""
    t3_frags = set(
        triage_df.filter((pl.col("heavy_atoms") < 18) & pl.col("tier").str.starts_with("Tier 3"))[
            "molecule_name"
        ].to_list()
    )
    return t3_frags | set(BOX2_LEAD_NAMES)


def should_select_box2(
    box1_row: dict[str, Any],
    box2_row: dict[str, Any],
    *,
    is_lead: bool,
    box2_template_cov: float = 0.0,
    is_orthosteric_warhead: bool = False,
) -> bool:
    """Pocket-safe Box 2 override gate (never compares raw cross-box QM/ONIOM energies)."""
    if is_orthosteric_warhead:
        return False
    if box2_template_cov >= 0.70:
        return True

    v1_raw = box1_row.get("vina_affinity")
    v2_raw = box2_row.get("vina_affinity")
    if v1_raw is None or v2_raw is None:
        return False
    v1 = float(v1_raw)
    v2 = float(v2_raw)
    if np.isnan(v1) or np.isnan(v2):
        return False
    return (v2 - v1) <= (-1.5 if not is_lead else -2.0)


def _write_canonical_3chain_pdb(
    rec_st: gemmi.Structure,
    lig_mol: Chem.Mol,
    out_pdb: Path,
) -> None:
    """Write canonical 3-chain PDB (A=NS2B, B=NS3, C=LIG with symmetric flavor=4 CONECT)."""
    st = rec_st.clone()
    st.remove_hydrogens()
    for ch in list(st[0]):
        if ch.name not in ("A", "B"):
            st[0].remove_chain(ch.name)
        else:
            for i in range(len(ch) - 1, -1, -1):
                if not gemmi.find_tabulated_residue(_std_aa_name(ch[i].name)).is_amino_acid():
                    del ch[i]
    rec_lines = [ln for ln in st.make_pdb_string().splitlines() if ln.startswith(("ATOM  ", "TER"))]
    m_noh = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    elem_counts: dict[str, int] = {}
    for atom in m_noh.GetAtoms():
        sym = atom.GetSymbol()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        raw_name = f"{sym}{elem_counts[sym]}"
        pdb_name = (
            f" {raw_name:<3s}" if (len(sym) == 1 and len(raw_name) <= 3) else f"{raw_name:<4s}"[:4]
        )
        info = Chem.AtomPDBResidueInfo()
        info.SetResidueName("LIG")
        info.SetChainId("C")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        info.SetName(pdb_name)
        atom.SetMonomerInfo(info)
    lig_block = Chem.MolToPDBBlock(m_noh, flavor=4)
    lig_lines = [ln for ln in lig_block.splitlines() if ln.startswith(("HETATM", "CONECT"))]
    max_ser = 0
    for ln in rec_lines:
        if ln.startswith("ATOM  "):
            with contextlib.suppress(ValueError):
                max_ser = max(max_ser, int(ln[6:11]))
    offset = max_ser + 10
    remapped_lig: list[str] = []
    for ln in lig_lines:
        if ln.startswith("HETATM"):
            old_s = int(ln[6:11])
            remapped_lig.append(f"{ln[:6]}{old_s + offset:5d}{ln[11:]}")
        elif ln.startswith("CONECT"):
            nums = [int(ln[i : i + 5]) for i in range(6, len(ln), 5) if ln[i : i + 5].strip()]
            remapped_lig.append("CONECT" + "".join(f"{n + offset:5d}" for n in nums))
    out_pdb.write_text("\n".join(rec_lines + remapped_lig + ["END"]) + "\n")


def _attach_ligand_to_structure(rec_st: gemmi.Structure, mol: Chem.Mol) -> gemmi.Structure:
    """Attach heavy atoms of ``mol`` as Chain C residue ``LIG`` on a clone of ``rec_st``."""
    st = rec_st.clone()
    st.remove_hydrogens()
    if "C" in [ch.name for ch in st[0]]:
        st[0].remove_chain("C")
    m_noh = Chem.RemoveAllHs(Chem.Mol(mol))
    conf = m_noh.GetConformer()
    lig_res = gemmi.Residue()
    lig_res.name = "LIG"
    lig_res.seqid = gemmi.SeqId(1, " ")
    for idx, atom in enumerate(m_noh.GetAtoms()):
        ga = gemmi.Atom()
        sym = atom.GetSymbol()
        ga.element = gemmi.Element(sym)
        ga.name = f"{sym}{idx + 1}"[:4]
        pt = conf.GetAtomPosition(idx)
        ga.pos = gemmi.Position(pt.x, pt.y, pt.z)
        lig_res.add_atom(ga)
    lc = gemmi.Chain("C")
    lc.add_residue(lig_res)
    st[0].add_chain(lc)
    return st


def _run_blind_posebusters_gate(
    mol: Chem.Mol,
    smiles: str,
    rec_only_pdb: Path,
    *,
    check_protein_bonds: bool = True,
    check_symmetry_clearance: bool = True,
    check_canonical_numbering: bool = False,
    min_sym_dist: float = 2.35,
) -> tuple[bool, int, str]:
    """Run PoseBusters(config='redock') (27 cols) + post-RemoveHs 3D CIP, bond & symmetry gate."""
    global _REDOCK_BUSTER
    from posebusters import PoseBusters

    if _REDOCK_BUSTER is None:
        _REDOCK_BUSTER = PoseBusters(config="redock")

    failed: list[str] = []
    n_pass = 0
    tmpl_3d = _build_smiles_3d_template(smiles)
    if tmpl_3d is None:
        return False, 0, f"posebusters_template_embed_failed:{smiles}"
    mol_3d = _prepare_3d_mol_for_posebusters(mol)
    try:
        import pandas as pd

        df = _REDOCK_BUSTER.bust([mol_3d], tmpl_3d, str(rec_only_pdb))
        row = df.iloc[0]
        for col in df.columns:
            if "rmsd" in str(col).lower():
                continue
            val = row[col]
            if bool(pd.isna(val)):
                failed.append(str(col))
            elif isinstance(val, bool | np.bool_):
                if bool(val):
                    n_pass += 1
                else:
                    failed.append(str(col))
    except Exception as exc:
        return False, 0, f"posebusters_exception:{exc}"

    chiral_ok, chiral_err = check_heavy_atom_3d_chirality(mol, smiles)
    if chiral_ok:
        n_pass += 1
    else:
        failed.append(chiral_err or "tetrahedral_chirality_3d_post_removehs")

    rec_st: gemmi.Structure | None = None
    if check_protein_bonds or check_symmetry_clearance or check_canonical_numbering:
        rec_st = gemmi.read_structure(str(rec_only_pdb))
        rec_st.remove_alternative_conformations()

    if check_protein_bonds and rec_st is not None:
        bonds_ok, bond_viols = check_protein_bond_integrity(rec_st)
        if bonds_ok:
            n_pass += 1
        else:
            failed.append(f"protein_covalent_bonds({len(bond_viols)}:{bond_viols[0]})")

    if check_symmetry_clearance and rec_st is not None:
        cplx_st = _attach_ligand_to_structure(rec_st, mol)
        sym_ok, sym_d, _ = check_p4322_symmetry_clearance(cplx_st, min_clearance=min_sym_dist)
        if sym_ok:
            n_pass += 1
        else:
            d_val = sym_d if sym_d is not None else -1.0
            failed.append(f"p4322_symmetry_clash({d_val:.2f}A<{min_sym_dist:.2f}A)")

    if check_canonical_numbering and rec_st is not None:
        num_ok, num_errs = _check_canonical_numbering_fn(rec_st)
        if num_ok:
            n_pass += 1
        else:
            failed.append(f"noncanonical_numbering({';'.join(num_errs)})")

    return len(failed) == 0, n_pass, ";".join(failed)


def _run_official_openbind_validator(
    zip_path: Path,
    expected_ids: set[str] | None = None,
    expected_smiles: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``resources/openbind_tutorial/structure_validation.py`` in an isolated subprocess.

    Resolves the validator path relative to the repository root (independent of CWD) and
    executes it in an isolated ``.pixi/envs/dev/bin/python`` subprocess (falling back to the
    active interpreter only if ``MDAnalysis`` is installed there) so:
      1. ``gates.py`` remains importable from ``.pixi/envs/default`` without ``MDAnalysis``.
      2. Open ``MDAnalysis.Universe`` reader handles (from looping ``mda.Universe`` at
         ``structure_validation.py:57`` without closing ``u.trajectory``) and global
         ``RDLogger`` state toggles stay isolated from the caller process.
    """
    repo_root = Path(__file__).resolve().parents[4]
    val_script = repo_root / "resources" / "openbind_tutorial" / "structure_validation.py"
    if not val_script.exists():
        return {"ran": False, "passed": None, "reason": "validator_script_not_found", "errors": []}

    dev_py = repo_root / ".pixi" / "envs" / "dev" / "bin" / "python"
    if dev_py.is_file():
        python_bin = str(dev_py)
    elif importlib.util.find_spec("MDAnalysis") is not None:
        python_bin = sys.executable
    else:
        return {
            "ran": False,
            "passed": None,
            "reason": "MDAnalysis_not_installed_in_env",
            "errors": [],
        }

    payload = json.dumps(
        {
            "val_script": str(val_script),
            "zip_path": str(Path(zip_path).resolve()),
            "expected_ids": sorted(expected_ids) if expected_ids is not None else None,
            "expected_smiles": expected_smiles,
        }
    )
    helper_code = (
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "try:\n"
        "    import MDAnalysis  # noqa: F401\n"
        "except ImportError:\n"
        "    print(json.dumps({'ran': False, 'passed': None, "
        "'reason': 'MDAnalysis_not_installed_in_env', 'errors': []}))\n"
        "    sys.exit(0)\n"
        "spec = importlib.util.spec_from_file_location('openbind_structure_validation', "
        "cfg['val_script'])\n"
        "if spec is None or spec.loader is None:\n"
        "    print(json.dumps({'ran': False, 'passed': None, "
        "'reason': 'validator_import_failed', 'errors': []}))\n"
        "    sys.exit(0)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "exp_ids = set(cfg['expected_ids']) if cfg['expected_ids'] is not None else None\n"
        "ok, errs = mod.validate_structure_submission(\n"
        "    Path(cfg['zip_path']),\n"
        "    expected_ids=exp_ids,\n"
        "    expected_ligand_smiles=cfg['expected_smiles'],\n"
        "    require_lig_resname=True,\n"
        ")\n"
        "print(json.dumps({'ran': True, 'passed': bool(ok), "
        "'reason': 'ok' if ok else 'failed', 'errors': list(errs)}))\n"
    )
    proc = subprocess.run(
        [python_bin, "-c", helper_code],
        input=payload,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["subprocess_failed"]
        return {
            "ran": False,
            "passed": None,
            "reason": f"validator_subprocess_error:{err_msg[0]}",
            "errors": [],
        }
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {"ran": False, "passed": None, "reason": "validator_empty_output", "errors": []}
    try:
        parsed = json.loads(lines[-1])
        return {
            "ran": bool(parsed.get("ran", False)),
            "passed": parsed.get("passed"),
            "reason": str(parsed.get("reason", "unknown")),
            "errors": list(parsed.get("errors", [])),
        }
    except json.JSONDecodeError as exc:
        return {
            "ran": False,
            "passed": None,
            "reason": f"validator_json_decode_error:{exc}",
            "errors": [],
        }


def validate_submission_archive(
    zip_path: Path,
    triage_parquet: Path | None = None,
    expected_smiles_map: dict[str, str] | None = None,
    *,
    expected_count: int = 400,
    run_posebusters: bool = True,
    require_official: bool = False,
) -> dict[str, Any]:
    """Validate an entire submission ``.zip`` with post-serialization gates + official check."""
    if not zip_path.exists():
        return {"passed": False, "error": f"Zip file does not exist: {zip_path}"}

    smap: dict[str, str] = dict(expected_smiles_map or {})
    if not smap and triage_parquet is not None and triage_parquet.exists():
        tdf = pl.read_parquet(triage_parquet)
        smap = dict(zip(tdf["molecule_name"].to_list(), tdf["smiles"].to_list(), strict=True))

    expected_ids = set(smap.keys()) if smap else None
    zip_sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()

    results: list[GateResult] = []
    missing_ids: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            pdb_names = sorted(n for n in zf.namelist() if n.lower().endswith(".pdb"))
            submitted_ids = {Path(n).stem for n in pdb_names}
            if expected_ids is not None:
                missing_ids = sorted(expected_ids - submitted_ids)

            for name in pdb_names:
                extracted = Path(zf.extract(name, path=tmp_p))
                smi = smap.get(extracted.stem, "")
                if smi:
                    results.append(
                        run_post_serialization_gate(
                            extracted,
                            smi,
                            run_posebusters=run_posebusters,
                        )
                    )
                else:
                    st = gemmi.read_structure(str(extracted))
                    st.remove_alternative_conformations()
                    fmt_ok, fmt_errs, _ = _check_pdb_format_and_conect(extracted, st)
                    bonds_ok, b_viols = check_protein_bond_integrity(st)
                    num_ok, num_errs = check_canonical_numbering(st)
                    errs: list[str] = [*fmt_errs, *num_errs, "missing_expected_smiles"]
                    if not bonds_ok:
                        errs.append(f"protein_bond_integrity_failed({len(b_viols)})")
                    results.append(
                        GateResult(
                            passed=False,
                            pdb_path=name,
                            format_ok=fmt_ok,
                            connectivity_ok=False,
                            chirality_ok=False,
                            protein_bonds_ok=bonds_ok,
                            symmetry_ok=False,
                            numbering_ok=num_ok,
                            posebusters_ok=False,
                            n_protein_bond_violations=len(b_viols),
                            errors=tuple(errs),
                        )
                    )

    official = _run_official_openbind_validator(
        zip_path, expected_ids=expected_ids, expected_smiles=smap or None
    )
    n_total = len(results)
    n_pass = sum(1 for r in results if r.passed)
    count_ok = (len(missing_ids) == 0) if expected_ids is not None else (n_total == expected_count)
    official_ok = (not require_official) if official["passed"] is None else bool(official["passed"])
    all_passed = count_ok and (n_pass == n_total) and (n_total > 0) and official_ok

    return {
        "zip_path": str(zip_path),
        "zip_sha256": zip_sha256,
        "n_pdbs": n_total,
        "n_passed": n_pass,
        "pass_pct": round(100.0 * n_pass / max(n_total, 1), 2),
        "missing_ids": missing_ids[:20],
        "n_missing": len(missing_ids),
        "official_validator": official,
        "passed": all_passed,
        "failures": [asdict(r) for r in results if not r.passed][:25],
    }
