# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Falsifiable Gate-0, Gate-2, and Gate-3 tests for Stage-08 `--soak-v2` and workflow fixes.

Covers:
  - Gate 0: Release immutability on `results/releases/submission.telemetry.json` (and live ZIP if
    present): SHA-256, policy counts (177 a, 56 b1, 26 b2 raw, 17 b2 soak, 124 c), 0/400 apo 29HN,
    0 banned receptors, and `max_soak_rmsd <= 0.45 A`.
  - Gate 2a: Zero positional-restraint energy leak in `_compute_covalent_stripped_strain_metrics`
    on real aligned S1 crystal ligands (`7H1Y_NNK.sdf`, `7H20_A1AJV.sdf`, `7H1T_W3S.sdf`,
    `7H1J_JOV.sdf`) verified to `<= 1e-6 kcal/mol` against a fresh unconstrained force field.
  - Gate 2b: Screened MMFF94s (`dielModel=2, dielConst=4.0`) vs vacuum `(1, 1.0)` and partial
    `(2, 1.0)` on a collinear `C[NH3+]...B:ASP129(COO-)` salt bridge via
    `relax_ligand_in_soak_structure_mmff94s`.
  - Gate 2c: Calib-A (`5.0 + 0.20*N_HA` and `sp/HA <= 2.00`) native FRR vs torsion-strain FAR on
    real `11-15 HA` fragments from `data/holo_library/aligned_s1_ligands/`.
  - Gate 2d: Hardened `transactional_soak_relief(..., soak_v2=True)` — truthful `inv2_bond_lt008`
    vs `inv2_bond_repaired`, complete-pairlist (`100.0 A`) `delta_E_inter`, 7-residue active-site
    H-bond contact loss (`B:SER135`, `B:TYR161`, `B:ASP129`), and `--soak-v2` CLI opt-in default.
  - Gate 3: Snakemake & Stage-0 script regression guards (`02_structure_analysis.smk` 15 Parquet
    outputs, `10_audits.smk` `--submission-zip`, and `scripts/run_stage0_gate.py` zero
    self-comparison + `--candidate-zip` pairwise vs baseline presence modes).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from rdkit.Geometry import Point3D

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import select_and_assemble as s3  # noqa: E402
from scienting.openbind1.stage0_audit import (  # noqa: E402
    extract_locked_target_ids_from_telemetry,
    sha256_file,
)

EXPECTED_SUBMISSION_SHA256 = "730f804fb3f55df0946fe764bf98e893deb75f4ede63c3f4e6174609ac5e5b72"
BANNED_RECEPTORS = frozenset({"7IAD", "7H22", "7I9Q", "7I9O"})
ALIGNED_S1_DIR = REPO_ROOT / "data/holo_library/aligned_s1_ligands"
REC_7H1T = REPO_ROOT / "data/holo_library/receptors_154/7H1T.pdb"
SOAK_7H1T = REPO_ROOT / "data/holo_library/receptors_soak_ph48/7H1T.pdb"
TELEMETRY_JSON = REPO_ROOT / "results/releases/submission.telemetry.json"
SUBMISSION_ZIP = REPO_ROOT / "results/releases/submission.zip"

EXPECTED_15_PARQUETS = (
    "zikv_entries_catalog.parquet",
    "experimental_methods_audit.parquet",
    "ligand_density_quality.parquet",
    "conserved_water_network.parquet",
    "solvent_cosolvent_inventory.parquet",
    "blinded_ligand_triage.parquet",
    "alignment_transforms.parquet",
    "pocket_plasticity.parquet",
    "residue_rmsf.parquet",
    "ligand_interactions.parquet",
    "blind400_physicochemical.parquet",
    "crystal_ligands_physicochemical.parquet",
    "ns3_lattice_and_open_shift.parquet",
    "p4322_holo_ligands.parquet",
    "p4322_residue_contacts.parquet",
)


def _load_sdf_heavy(path: Path) -> Chem.Mol:
    assert path.is_file(), f"Missing fixture SDF: {path}"
    mol = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)[0]
    assert mol is not None, f"RDKit failed to load SDF: {path}"
    return mol


def _make_single_atom_placed_mol(
    smiles: str, anchor_xyz: np.ndarray, offset: np.ndarray
) -> Chem.Mol:
    """Embed a tiny polar molecule and place its first N/O heavy atom at `anchor_xyz + offset`."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.numThreads = 1
    assert AllChem.EmbedMolecule(mol, params) >= 0
    mol_noh = Chem.RemoveAllHs(mol)
    polar_idx = next(a.GetIdx() for a in mol_noh.GetAtoms() if a.GetAtomicNum() in (7, 8))
    conf = mol_noh.GetConformer()
    cur = np.array(
        [
            conf.GetAtomPosition(polar_idx).x,
            conf.GetAtomPosition(polar_idx).y,
            conf.GetAtomPosition(polar_idx).z,
        ],
        dtype=np.float64,
    )
    delta = (anchor_xyz + offset) - cur
    for i in range(mol_noh.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(
            i,
            Point3D(float(p.x + delta[0]), float(p.y + delta[1]), float(p.z + delta[2])),
        )
    return mol_noh


def _translate_mol(mol: Chem.Mol, shift: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(
            i,
            Point3D(float(p.x + shift[0]), float(p.y + shift[1]), float(p.z + shift[2])),
        )
    return out


# ---------------------------------------------------------------------------
# Gate 0 — Release Immutability
# ---------------------------------------------------------------------------


def test_gate0_release_immutability_and_telemetry_invariants() -> None:
    """Gate 0: Verify canonical submission telemetry SHA-256, exact policy counts, and bounds."""
    assert TELEMETRY_JSON.is_file(), f"Missing canonical telemetry: {TELEMETRY_JSON}"
    tel = json.loads(TELEMETRY_JSON.read_text(encoding="utf-8"))
    assert tel["sha256"] == EXPECTED_SUBMISSION_SHA256

    if SUBMISSION_ZIP.is_file():
        digest = hashlib.sha256(SUBMISSION_ZIP.read_bytes()).hexdigest()
        assert digest == EXPECTED_SUBMISSION_SHA256

    per_target = tel["per_target"]
    assert len(per_target) == 400

    policy_counts = Counter(row["receptor_policy"] for row in per_target)
    assert policy_counts == {
        "hybrid_a_raw_cofold": 177,
        "hybrid_b1_cofold_soak": 56,
        "hybrid_b2_quadrant_medoid": 26,
        "hybrid_b2_quadrant_medoid_soak": 17,
        "hybrid_c_track1_verbatim": 124,
    }

    apo_29hn = [row["target_id"] for row in per_target if "29HN" in str(row["receptor_id"]).upper()]
    assert apo_29hn == [], f"Apo 29HN leaked into submission: {apo_29hn}"

    banned_hits = [
        (row["target_id"], row["receptor_id"])
        for row in per_target
        if str(row["receptor_id"]).removeprefix("TRACK1_") in BANNED_RECEPTORS
    ]
    assert banned_hits == [], f"Banned receptors leaked into submission: {banned_hits}"

    accepted_soak_rmsds = [
        float(row["soak_tel"]["heavy_rmsd_vs_raw_A"])
        for row in per_target
        if isinstance(row.get("soak_tel"), dict) and row["soak_tel"].get("accepted") is True
    ]
    assert len(accepted_soak_rmsds) == 73
    assert max(accepted_soak_rmsds) <= 0.45


# ---------------------------------------------------------------------------
# Gate 2a — Zero Positional-Restraint Energy Leak
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sdf_name", "min_buggy_leak_kcal"),
    [
        ("7H1Y_NNK.sdf", 10.0),
        ("7H20_A1AJV.sdf", 1.0),
        ("7H1T_W3S.sdf", 0.0),
        ("7H1J_JOV.sdf", 0.0),
    ],
)
def test_gate2a_zero_restraint_energy_leak(sdf_name: str, min_buggy_leak_kcal: float) -> None:
    """Gate 2a: `_compute_covalent_stripped_strain_metrics` must have <= 1e-6 restraint leak."""
    mol = _load_sdf_heavy(ALIGNED_S1_DIR / sdf_name)
    metrics = s3._compute_covalent_stripped_strain_metrics(mol)
    assert metrics is not None

    # Independent reference reproduction of Steps A, B (fresh unconstrained eval), and C
    m_h = Chem.AddHs(Chem.RemoveAllHs(Chem.Mol(mol)), addCoords=True)
    p_sp = AllChem.MMFFGetMoleculeProperties(m_h, mmffVariant="MMFF94s")
    assert p_sp is not None
    p_sp.SetMMFFDielectricModel(2)
    p_sp.SetMMFFDielectricConstant(4.0)
    ff_sp = AllChem.MMFFGetMoleculeForceField(m_h, p_sp)
    for a in m_h.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff_sp.AddFixedPoint(a.GetIdx())
    ff_sp.Minimize(maxIts=300)

    m_micro = Chem.Mol(m_h)
    p_micro = AllChem.MMFFGetMoleculeProperties(m_micro, mmffVariant="MMFF94s")
    assert p_micro is not None
    p_micro.SetMMFFDielectricModel(2)
    p_micro.SetMMFFDielectricConstant(4.0)
    ff_micro = AllChem.MMFFGetMoleculeForceField(m_micro, p_micro)
    for a in m_micro.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff_micro.MMFFAddPositionConstraint(a.GetIdx(), 0.08, 200.0)
    ff_micro.Minimize(maxIts=300)
    e_micro_leaked = float(ff_micro.CalcEnergy())

    p_eval = AllChem.MMFFGetMoleculeProperties(m_micro, mmffVariant="MMFF94s")
    assert p_eval is not None
    p_eval.SetMMFFDielectricModel(2)
    p_eval.SetMMFFDielectricConstant(4.0)
    e_micro_clean = float(AllChem.MMFFGetMoleculeForceField(m_micro, p_eval).CalcEnergy())

    if min_buggy_leak_kcal > 0.0:
        assert (e_micro_leaked - e_micro_clean) >= min_buggy_leak_kcal

    m_free = Chem.Mol(m_micro)
    p_free = AllChem.MMFFGetMoleculeProperties(m_free, mmffVariant="MMFF94s")
    assert p_free is not None
    p_free.SetMMFFDielectricModel(2)
    p_free.SetMMFFDielectricConstant(4.0)
    ff_free = AllChem.MMFFGetMoleculeForceField(m_free, p_free)
    ff_free.Minimize(maxIts=500)
    e_free = float(ff_free.CalcEnergy())

    ref_micro_conf = max(0.0, e_micro_clean - e_free)
    assert abs(float(metrics["e_micro_kcal"]) - e_micro_clean) <= 1e-6
    assert abs(float(metrics["micro_conf_strain_kcal"]) - ref_micro_conf) <= 1e-6

    n_ha = float(mol.GetNumHeavyAtoms())
    expected_gate = 5.0 + 0.20 * n_ha
    assert abs(float(metrics["micro_conf_gate_kcal"]) - expected_gate) <= 1e-12
    assert float(metrics["sp_per_ha_gate_kcal"]) == pytest.approx(2.00)
    assert metrics["unrelieved_strain_ok"] == (ref_micro_conf <= 2.0 * expected_gate)


def test_gate2a_boron_ligand_returns_none_cleanly() -> None:
    """Gate 2a edge case: MMFF94s-unparameterizable boron ligand returns None cleanly."""
    boron_path = ALIGNED_S1_DIR / "5LC0_6T8.sdf"
    if not boron_path.is_file():
        pytest.skip("Boron fixture 5LC0_6T8.sdf not present")
    mol = _load_sdf_heavy(boron_path)
    assert s3._compute_covalent_stripped_strain_metrics(mol) is None


# ---------------------------------------------------------------------------
# Gate 2b — Screened `dielModel=2, dielConst=4.0` vs Vacuum `(1, 1.0)`
# ---------------------------------------------------------------------------


def test_gate2b_diel_model2_and_const4_vs_vacuum_salt_bridge() -> None:
    """Gate 2b: Verify `relax_ligand_in_soak_structure_mmff94s` applies BOTH dielModel=2 & D=4.0."""
    st_full = gemmi.read_structure(str(SOAK_7H1T))
    asp_res = next(r for r in st_full[0]["B"] if r.seqid.num == 129).clone()
    st_asp = gemmi.Structure()
    model = gemmi.Model(1)
    ch = gemmi.Chain("B")
    ch.add_residue(asp_res)
    model.add_chain(ch)
    st_asp.add_model(model)

    cg = np.array([asp_res["CG"][0].pos.x, asp_res["CG"][0].pos.y, asp_res["CG"][0].pos.z])
    od1 = np.array([asp_res["OD1"][0].pos.x, asp_res["OD1"][0].pos.y, asp_res["OD1"][0].pos.z])
    axis = (od1 - cg) / np.linalg.norm(od1 - cg)
    n_pos = od1 + 3.00 * axis
    c_pos = n_pos + 1.49 * axis

    mol_cn = Chem.MolFromSmiles("CN")
    assert mol_cn is not None
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, Point3D(*c_pos.tolist()))
    conf.SetAtomPosition(1, Point3D(*n_pos.tolist()))
    mol_cn.AddConformer(conf)

    # Default vacuum (1, 1.0): over-contracted salt bridge <= 2.55 A
    rel_vac, _, _, meta_vac = s3.relax_ligand_in_soak_structure_mmff94s(
        mol_cn, st_asp, tether_wall_a=1.0, max_its=300
    )
    d_vac = float(np.linalg.norm(s3.get_heavy_coords(rel_vac)[1] - od1))
    assert d_vac <= 2.55, f"Expected vacuum contraction <= 2.55 A, got {d_vac:.4f} A"
    assert "diel_model" not in meta_vac

    # Partial trap (dielModel=2 with default dielConst=1.0): STILL over-contracted <= 2.55 A
    rel_d2_c1, _, _, _ = s3.relax_ligand_in_soak_structure_mmff94s(
        mol_cn, st_asp, tether_wall_a=1.0, max_its=300, diel_model=2, diel_const=1.0
    )
    d_d2_c1 = float(np.linalg.norm(s3.get_heavy_coords(rel_d2_c1)[1] - od1))
    assert d_d2_c1 <= 2.55, f"Expected (2, 1.0) contraction <= 2.55 A, got {d_d2_c1:.4f} A"

    # Full screened --soak-v2 (dielModel=2, dielConst=4.0): equilibrium in [2.70, 2.95] A
    rel_v2, _, _, meta_v2 = s3.relax_ligand_in_soak_structure_mmff94s(
        mol_cn, st_asp, tether_wall_a=1.0, max_its=300, diel_model=2, diel_const=4.0
    )
    d_v2 = float(np.linalg.norm(s3.get_heavy_coords(rel_v2)[1] - od1))
    assert 2.70 <= d_v2 <= 2.95, f"Expected (2, 4.0) equilibrium in [2.70, 2.95] A, got {d_v2:.4f}"
    assert meta_v2["diel_model"] == 2
    assert meta_v2["diel_const"] == 4.0
    assert d_v2 - d_vac >= 0.25


# ---------------------------------------------------------------------------
# Gate 2c — Calib-A Torsion FAR vs Native FRR on Real 11-15 HA Fragments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sdf_name", "dihedral_atoms", "twist_deg"),
    [
        ("7H1J_JOV.sdf", (3, 7, 8, 10), 75.0),
        ("7H2N_A1AJ9.sdf", (10, 2, 13, 3), 45.0),
        ("7H2Q_A1AKB.sdf", (4, 5, 6, 8), 60.0),
        ("7IB1_A1CDT.sdf", (2, 1, 8, 6), 90.0),
    ],
)
def test_gate2c_calib_a_catches_fragment_torsion_missed_by_fixed_25(
    sdf_name: str,
    dihedral_atoms: tuple[int, int, int, int],
    twist_deg: float,
) -> None:
    """Gate 2c: Real 11-15 HA native poses pass Calib-A; +12-18 kcal/mol twists fail Calib-A."""
    mol_nat = _load_sdf_heavy(ALIGNED_S1_DIR / sdf_name)
    assert 11 <= mol_nat.GetNumHeavyAtoms() <= 15

    nat_m = s3._compute_covalent_stripped_strain_metrics(mol_nat)
    assert nat_m is not None
    assert nat_m["policy_a_strain_ok"] is True, f"Native {sdf_name} falsely rejected: {nat_m}"

    mol_tw = Chem.Mol(mol_nat)
    i, j, k, l_idx = dihedral_atoms
    orig_deg = rdMolTransforms.GetDihedralDeg(mol_tw.GetConformer(), i, j, k, l_idx)
    rdMolTransforms.SetDihedralDeg(mol_tw.GetConformer(), i, j, k, l_idx, orig_deg + twist_deg)

    sp_d1_tw = s3._compute_hrel_mmff_strain_kcal(mol_tw)
    assert sp_d1_tw is not None
    assert sp_d1_tw <= 25.0, f"Expected fixed 25.0 gate to miss twist (sp_d1={sp_d1_tw:.2f})"

    tw_m = s3._compute_covalent_stripped_strain_metrics(mol_tw)
    assert tw_m is not None
    assert 12.0 <= float(tw_m["micro_conf_strain_kcal"]) <= 18.0
    assert tw_m["policy_a_strain_ok"] is False


# ---------------------------------------------------------------------------
# Gate 2d — Hardened `transactional_soak_relief(..., soak_v2=True)` & CLI
# ---------------------------------------------------------------------------


def test_gate2d_cli_soak_v2_defaults_false_and_opts_in() -> None:
    """Gate 2d (CLI): `--soak-v2` must default to False for byte-exact replay."""
    assert s3.parse_args([]).soak_v2 is False
    assert s3.parse_args(["--soak-v2"]).soak_v2 is True


def test_gate2d_truthful_inv2_bond_split_and_complete_pairlist_delta_e_inter() -> None:
    """Gate 2d: Truthful inv2_bond_lt008/repaired split & complete-pairlist nb=100 dE_inter."""
    st_rec = gemmi.read_structure(str(REC_7H1T))
    st_soak = gemmi.read_structure(str(SOAK_7H1T))
    rec_lines, n_heavy = s3.clean_receptor_pdb_lines_1476(st_rec)
    assert n_heavy == 1476

    mol_nat = _load_sdf_heavy(ALIGNED_S1_DIR / "7H1T_W3S.sdf")
    smi = Chem.MolToSmiles(mol_nat, isomericSmiles=True, canonical=True)
    ref_3d = s3.make_ref_3d_mol(smi)

    # 1. Stretch a terminal heavy-heavy bond by +0.25 A so soak repairs it back toward MMFF94s r0
    term_bond = next(
        b
        for b in mol_nat.GetBonds()
        if (b.GetBeginAtom().GetDegree() == 1 or b.GetEndAtom().GetDegree() == 1)
    )
    a_fixed = (
        term_bond.GetBeginAtomIdx()
        if term_bond.GetEndAtom().GetDegree() == 1
        else term_bond.GetEndAtomIdx()
    )
    a_move = (
        term_bond.GetEndAtomIdx()
        if term_bond.GetEndAtom().GetDegree() == 1
        else term_bond.GetBeginAtomIdx()
    )

    mol_stretched = Chem.Mol(mol_nat)
    conf = mol_stretched.GetConformer()
    p_fix = np.array(conf.GetAtomPosition(a_fixed), dtype=np.float64)
    p_mov = np.array(conf.GetAtomPosition(a_move), dtype=np.float64)
    vec = p_mov - p_fix
    unit = vec / np.linalg.norm(vec)
    p_bad = p_fix + (np.linalg.norm(vec) + 0.25) * unit
    conf.SetAtomPosition(a_move, Point3D(*p_bad.tolist()))

    # Direct unit test of _check_bond_stretch_and_repair: repair vs worsening
    chk_repaired = s3._check_bond_stretch_and_repair(mol_stretched, mol_nat)
    assert chk_repaired["inv2_bond_lt008"] is False
    assert chk_repaired["inv2_bond_repaired"] is True

    chk_worsened = s3._check_bond_stretch_and_repair(mol_nat, mol_stretched)
    assert chk_worsened["inv2_bond_lt008"] is False
    assert chk_worsened["inv2_bond_repaired"] is False

    # Full transactional_soak_relief(soak_v2=True, allow_bond_repair=True): truthful inv2 split
    ok_rep, _, _, tel_rep = s3.transactional_soak_relief(
        mol_stretched,
        st_rec,
        rec_lines,
        st_soak,
        smi,
        ref_3d,
        tether_wall_a=0.45,
        max_heavy_rmsd_a=0.45,
        allow_bond_repair=True,
        soak_v2=True,
    )
    assert tel_rep["soak_v2"] is True
    assert tel_rep["candidate_max_bond_stretch_A"] >= 0.08
    assert tel_rep["inv2_bond_lt008"] is False, "inv2_bond_lt008 must be False when stretch >= 0.08"
    assert tel_rep["inv2_bond_repaired"] is True
    assert tel_rep["inv2_bond_ok"] is True
    assert tel_rep["complete_pairlist_thresh_A"] == 100.0
    assert tel_rep["soak_field"]["diel_model"] == 2
    assert tel_rep["soak_field"]["diel_const"] == 4.0
    assert ok_rep is True

    # Default soak_v2=False preserves exact production telemetry schema (no soak_v2 keys)
    _, _, _, tel_prod = s3.transactional_soak_relief(
        mol_stretched,
        st_rec,
        rec_lines,
        st_soak,
        smi,
        ref_3d,
        tether_wall_a=0.45,
        max_heavy_rmsd_a=0.45,
        allow_bond_repair=True,
        soak_v2=False,
    )
    assert "soak_v2" not in tel_prod
    assert "diel_model" not in tel_prod["soak_field"]

    # With allow_bond_repair=False, the >= 0.08 A repair must be rejected
    ok_norep, _, _, tel_norep = s3.transactional_soak_relief(
        mol_stretched,
        st_rec,
        rec_lines,
        st_soak,
        smi,
        ref_3d,
        tether_wall_a=0.45,
        max_heavy_rmsd_a=0.45,
        allow_bond_repair=False,
        soak_v2=True,
    )
    assert ok_norep is False
    assert tel_norep["inv2_bond_lt008"] is False
    assert tel_norep["inv2_bond_ok"] is False

    # 2. Complete-pairlist (100 A) zero-motion identity & zero 10.0 A cutoff-jump continuity
    zero_inter = s3._compute_complete_pairlist_delta_e_inter_kcal(mol_nat, mol_nat, st_soak)
    assert zero_inter["nonbonded_thresh_A"] == 100.0
    assert abs(zero_inter["delta_e_inter_kcal"]) <= 1e-6

    # Single-residue ASP129 + methylammonium shifted smoothly across 10.0 A (9.95 -> 10.05 A)
    asp_res = next(r for r in st_soak[0]["B"] if r.seqid.num == 129).clone()
    st_asp = gemmi.Structure()
    mod = gemmi.Model(1)
    ch = gemmi.Chain("B")
    ch.add_residue(asp_res)
    mod.add_chain(ch)
    st_asp.add_model(mod)
    od1 = np.array([asp_res["OD1"][0].pos.x, asp_res["OD1"][0].pos.y, asp_res["OD1"][0].pos.z])
    cg = np.array([asp_res["CG"][0].pos.x, asp_res["CG"][0].pos.y, asp_res["CG"][0].pos.z])
    axis = (od1 - cg) / np.linalg.norm(od1 - cg)
    mol_995 = _make_single_atom_placed_mol("CN", od1, 9.95 * axis)
    mol_1005 = _translate_mol(mol_995, 0.10 * axis)
    smooth_inter = s3._compute_complete_pairlist_delta_e_inter_kcal(
        mol_995, mol_1005, st_asp, shell_radius_a=15.0
    )
    assert abs(smooth_inter["delta_e_inter_kcal"]) < 0.5


def test_gate2d_active_site_7residue_hbond_and_salt_bridge_guard() -> None:
    """Gate 2d: Expanded 7-residue inv5 catches B:SER135, B:TYR161, and B:ASP129 lengthening."""
    st_rec = gemmi.read_structure(str(REC_7H1T))

    # 1. B:SER135:OG polar contact loss (3.00 -> 3.90 A) — missed by legacy Asp129/Asp83-only guard
    ser135 = next(r for r in st_rec[0]["B"] if r.seqid.num == 135)
    og = np.array([ser135["OG"][0].pos.x, ser135["OG"][0].pos.y, ser135["OG"][0].pos.z])
    cb = np.array([ser135["CB"][0].pos.x, ser135["CB"][0].pos.y, ser135["CB"][0].pos.z])
    ser_dir = (og - cb) / np.linalg.norm(og - cb)
    m_ser_raw = _make_single_atom_placed_mol("CO", og, 3.00 * ser_dir)
    m_ser_rel = _translate_mol(m_ser_raw, 0.90 * ser_dir)
    chk_ser = s3._check_active_site_hbonds_v2(st_rec, m_ser_raw, m_ser_rel)
    assert chk_ser["inv5_hbonds_ok"] is False
    assert "B:SER135" in chk_ser["polar_contact_lost_residues"]

    # 2. B:TYR161:OH polar contact loss (3.00 -> 3.90 A)
    tyr161 = next(r for r in st_rec[0]["B"] if r.seqid.num == 161)
    oh = np.array([tyr161["OH"][0].pos.x, tyr161["OH"][0].pos.y, tyr161["OH"][0].pos.z])
    cz = np.array([tyr161["CZ"][0].pos.x, tyr161["CZ"][0].pos.y, tyr161["CZ"][0].pos.z])
    tyr_dir = (oh - cz) / np.linalg.norm(oh - cz)
    m_tyr_raw = _make_single_atom_placed_mol("CO", oh, 3.00 * tyr_dir)
    m_tyr_rel = _translate_mol(m_tyr_raw, 0.90 * tyr_dir)
    chk_tyr = s3._check_active_site_hbonds_v2(st_rec, m_tyr_raw, m_tyr_rel)
    assert chk_tyr["inv5_hbonds_ok"] is False
    assert "B:TYR161" in chk_tyr["polar_contact_lost_residues"]

    # 3. B:ASP129 severe salt-bridge lengthening (3.05 -> 3.65 A): inside legacy 3.70 A ceiling,
    #    caught by soak_v2's <= 3.30 -> > 3.60 A salt-bridge guard!
    asp129 = next(r for r in st_rec[0]["B"] if r.seqid.num == 129)
    od1 = np.array([asp129["OD1"][0].pos.x, asp129["OD1"][0].pos.y, asp129["OD1"][0].pos.z])
    cg = np.array([asp129["CG"][0].pos.x, asp129["CG"][0].pos.y, asp129["CG"][0].pos.z])
    asp_dir = (od1 - cg) / np.linalg.norm(od1 - cg)
    m_asp_raw = _make_single_atom_placed_mol("CN", od1, 3.05 * asp_dir)
    m_asp_rel = _translate_mol(m_asp_raw, 0.60 * asp_dir)
    sb_raw = s3._salt_bridge_distances_st(st_rec, m_asp_raw)
    sb_rel = s3._salt_bridge_distances_st(st_rec, m_asp_rel)
    assert sb_raw["B:ASP129"] <= 3.30
    assert 3.60 < sb_rel["B:ASP129"] <= 3.70
    chk_asp = s3._check_active_site_hbonds_v2(st_rec, m_asp_raw, m_asp_rel)
    assert chk_asp["sb_broken"] is False  # legacy 3.50/3.70 deadband misses it
    assert "B:ASP129" in chk_asp["salt_bridge_lengthened_residues"]
    assert chk_asp["inv5_hbonds_ok"] is False


# ---------------------------------------------------------------------------
# Gate 3 — Workflow & Script Regression Guards
# ---------------------------------------------------------------------------


def test_gate3_snakemake_rules_and_stage0_gate_script(tmp_path: Path) -> None:
    """Gate 3: Verify 15 Parquet declarations, --submission-zip, and no baseline self-compare."""
    smk_02 = (REPO_ROOT / "workflow/rules/02_structure_analysis.smk").read_text(encoding="utf-8")
    m_analyze = re.search(
        r"rule analyze_raw_structures:(.*?)rule export_molstar_ensembles:", smk_02, re.S
    )
    assert m_analyze is not None
    analyze_block = m_analyze.group(1)
    declared_parquets = set(re.findall(r"data/processed/([A-Za-z0-9_]+\.parquet)", analyze_block))
    assert declared_parquets == set(EXPECTED_15_PARQUETS)
    assert len(declared_parquets) == 15

    smk_10 = (REPO_ROOT / "workflow/rules/10_audits.smk").read_text(encoding="utf-8")
    m_prior = re.search(r"rule run_pocket_prior_audit:(.*)\Z", smk_10, re.S)
    assert m_prior is not None
    prior_block = m_prior.group(1)
    assert 'submission_zip=config["anchors"]["submission_zip"]' in prior_block
    assert "--submission-zip {input.submission_zip}" in prior_block

    stage0_src = (REPO_ROOT / "scripts/run_stage0_gate.py").read_text(encoding="utf-8")
    assert "verify_locked124_immutability(baseline_zip, baseline_zip" not in stage0_src

    # Runtime verification of run_stage0_gate.py locked_check_mode (presence vs pairwise_sha256)
    locked_ids = sorted(extract_locked_target_ids_from_telemetry(TELEMETRY_JSON))
    assert len(locked_ids) == 124

    pdb_stub = "ATOM      1  CA  ALA A  50       0.000   0.000   0.000\nEND\n"
    base_zip = tmp_path / "base.zip"
    with zipfile.ZipFile(base_zip, "w") as zf:
        for tid in locked_ids:
            zf.writestr(f"{tid}.pdb", pdb_stub)

    dummy_csv = tmp_path / "cat.csv"
    dummy_csv.write_text("pdb_id\n7H2O\n", encoding="utf-8")
    dummy_pdb = tmp_path / "wall.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")
    unseen_dir = tmp_path / "unseen17"
    unseen_dir.mkdir()
    (unseen_dir / "marker").write_text("ok", encoding="utf-8")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_id": "GATE3-TEST",
                "gate_id": "GATE-001",
                "paths": {
                    "baseline_submission_zip": str(base_zip),
                    "baseline_submission_sha256": sha256_file(base_zip),
                    "s8_backup_zip": str(base_zip),
                    "raw_cofold_tar": str(base_zip),
                    "holo_catalog_csv": str(dummy_csv),
                    "symmetry_wall_pdb": str(dummy_pdb),
                    "submission_telemetry_json": str(TELEMETRY_JSON),
                    "unseen17_dir": str(unseen_dir),
                    "out_verdict_json": str(tmp_path / "verdict_default.json"),
                },
            }
        ),
        encoding="utf-8",
    )

    # Mode 1: no --candidate-zip -> baseline_member_presence_only, 0 mismatches
    out_presence = tmp_path / "verdict_presence.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_stage0_gate.py"),
            "--config",
            str(cfg_path),
            "--out",
            str(out_presence),
            "--verify-locked-sha256",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    v_pres = json.loads(out_presence.read_text(encoding="utf-8"))
    assert v_pres["locked_check_mode"] == "baseline_member_presence_only"
    assert v_pres["locked124_sha256_mismatch_count"] == 0

    # Mode 1b: missing 1 member + 1 zero-byte member -> 2 mismatches in presence mode
    bad_base_zip = tmp_path / "bad_base.zip"
    with zipfile.ZipFile(bad_base_zip, "w") as zf:
        for idx, tid in enumerate(locked_ids):
            if idx == 0:
                continue  # missing
            zf.writestr(f"{tid}.pdb", "" if idx == 1 else pdb_stub)
    bad_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bad_cfg["paths"]["baseline_submission_zip"] = str(bad_base_zip)
    bad_cfg["paths"]["baseline_submission_sha256"] = sha256_file(bad_base_zip)
    bad_cfg_path = tmp_path / "cfg_bad_base.yaml"
    bad_cfg_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
    out_bad_pres = tmp_path / "verdict_bad_presence.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_stage0_gate.py"),
            "--config",
            str(bad_cfg_path),
            "--out",
            str(out_bad_pres),
            "--verify-locked-sha256",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    v_bad_pres = json.loads(out_bad_pres.read_text(encoding="utf-8"))
    assert v_bad_pres["locked_check_mode"] == "baseline_member_presence_only"
    assert v_bad_pres["locked124_sha256_mismatch_count"] == 2

    # Mode 2: explicit --candidate-zip with 1 mutated locked target -> pairwise_sha256, 1 mismatch
    cand_zip = tmp_path / "cand.zip"
    with zipfile.ZipFile(cand_zip, "w") as zf:
        for idx, tid in enumerate(locked_ids):
            body = (
                "ATOM      1  CA  ALA A  50       9.999   0.000   0.000\nEND\n"
                if idx == 0
                else "ATOM      1  CA  ALA A  50       0.000   0.000   0.000\nEND\n"
            )
            zf.writestr(f"{tid}.pdb", body)

    out_pair = tmp_path / "verdict_pair.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_stage0_gate.py"),
            "--config",
            str(cfg_path),
            "--candidate-zip",
            str(cand_zip),
            "--out",
            str(out_pair),
            "--verify-locked-sha256",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    v_pair = json.loads(out_pair.read_text(encoding="utf-8"))
    assert v_pair["locked_check_mode"] == "pairwise_sha256"
    assert v_pair["locked124_sha256_mismatch_count"] == 1

    # Mode 3: passing --candidate-zip == baseline_zip MUST fail fast (no silent self-compare)
    self_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_stage0_gate.py"),
            "--config",
            str(cfg_path),
            "--candidate-zip",
            str(base_zip),
            "--out",
            str(tmp_path / "verdict_self.json"),
            "--verify-locked-sha256",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert self_proc.returncode != 0
    assert "Stage0AuditError" in self_proc.stderr
