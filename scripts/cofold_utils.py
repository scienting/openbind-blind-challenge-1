# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Legacy Colab Batch-0 (B0-B) + Add-Ons E5 & E6 Plumbing Gate & Soak Stress Tests (Engine E3).

Note:
    This module is a legacy Batch-0 / Colab helper. Its inline soak solver
    `relax_ligand_in_soak_field_mmff94s` (Engine `E3`: RDKit vacuum `dielModel=1`, `max_its=100`,
    no ligand pH 4.8 protonation, global `has_in_hs` shell flag, no `inv_rmsd`) is skipped by
    `workflow/rules/07_cofolding.smk` (`--skip-inline-relax`) and **unused in Stage-08 production**
    (`0/400` coordinates in `submission.zip`; Stage-08 assembly in `scripts/select_and_assemble.py`
    uses Engine `E2`). Likewise, the historical Batch-0 5-state panel
    `CANONICAL_5_STATE_PDBS = ('7H2O', '7IAD', '7IA8', '7H26', '7I9O')` includes `7IAD` and `7I9O`,
    which are **explicitly banned downstream** in Stage-06/Stage-08 production (`0/400` used).

Implements PLAN v3.1 Phase B Step 8 (post-backport, receptor-aware `receptors_soak_ph48/`
tethered MMFF94s relaxation with `Chains A, B, D..I, W` frozen field):
  1. Dual-Engine 5-Target P4322 Plumbing Gate (`9RM4_A1JHM`, `9RM6_A1JHN`, `9RM7_A1JHL` [(S)],
     `9QS2_A1I9X`, `9QSP_A1JAB`):
       - Runs Protenix 2.0.0 (`LAYERNORM_TYPE=torch`, `protenix pred`, `--sample 1`,
         `--use_seeds_in_json true`, `--use_template false`, `--use_tfg_guidance false`) AND
         OpenFold3 0.5.1 (`run_openfold predict`, JSON-only queries, `colabfold_{main,paired}.a3m`
         symlinks, top-level `output_writer_settings` in `runner.yml`, `--use_msa_server false`,
         `--use_templates false`, `--num_model_seeds`, `--num_diffusion_samples`, fail-fast on
         0 outputs).
       - Ingests, extracts (non-polymer heavy-atom matching; never hardcodes `"LIG"`),
         in-frame chiral-rebuilds (against `pred_st`'s own polymer heavy atoms, `numConfs=20`),
         `<4.0 A` heavy-contact CA grafts onto historical Batch-0 5-state panel
         `('7H2O', '7IAD', '7IA8', '7H26', '7I9O')` (`7IAD`/`7I9O` banned downstream in Stage-08)
         with 154-pool steric fallback, relaxes, and scores ALL generated poses per target (all
         Protenix seeds + all OpenFold3 samples).
       - Legacy Engine `E3` tethered MMFF94s relaxation inside `receptors_soak_ph48/`
         (`Chains A, B, D..I, W` frozen receptor/sym-wall/water field, `0.00e+00 A` Track-A
         drift, `dielModel=1`, `max_its=100`, unused in Stage-08 production) guarded by the
         5-invariant transactional rollback gate (logging exact `0.0` bond stretch on rollback):
           (1) 27/27 PoseBusters v0.6.5 (`redock`) pass on reloaded `flavor=4` PDB bytes
           (2) `max_covalent_bond_stretch < 0.08 A`
           (3) `min_vdw_ratio(relaxed) >= min(0.78, min_vdw_ratio(raw))`
           (4) `energy(relaxed) <= energy(raw)` in frozen soak field
           (5) 0 `B:ASP129` or `A:ASP83` salt-bridge breaks (`d_raw <= 3.50 -> d_rel <= 3.70 A`)
       - Exports Track-A `flavor=4` PDBs (2 TERs before Chain C, 0 HEADER/REMARK lines) scored
         with OST-2.12.0-exact Scorer v2 (`BiSyRMSD`, `lDDT-PLI` with `add_mdl_contacts=True`,
         `LDDT-LP` P2P) + PB-27.
  2. Add-On E5:
       - `195-aa` pocket fold-closure across ALL ingested Protenix + OpenFold3 poses (`27-CA`
         RMSD vs `7H2O`, `NS2B A:ASP83-B:HIS51` closure, `Tyr161`/`Asp129` rotamers; WT leads
         separated from `C143S+R107K` fragments).
       - State-dict tensor audit of `of3-ob-2025-06-30-174k.pt` verifying 0 `pocket` tensors.
  3. Add-On E6:
       - Receptor-aware `receptors_soak_ph48/` (`Chains A, B, D..I, W`) symmetry-wall stress
         test on `7I9M_A1B86` (`2.83 A` to `F:THR68.OG1`) and `7I9K_A1B88` (`3.80 A` to
         `F:THR68.CG2`), verifying `0.00e+00 A` receptor drift, sym-wall inclusion in MMFF94s
         shell, and 5-invariant transactional gate pass.
  4. Enforces all `ASSERT Gate B0-B` invariants.

Usage:
  # Local offline dry-run (all 20 poses across 5 targets + E5 + E6 receptor-aware soak):
  .pixi/envs/default/bin/python scripts/cofold_utils.py --dry-run

  # Full Colab GPU Batch-0 run:
  python scripts/cofold_utils.py --work-dir /content/ob1_phase_b \\
      --of3-ckpt /content/weights/of3-ob-2025-06-30-174k.pt --run-engines
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prepare_msa_and_ost import (  # noqa: E402
    BATCH0_P4322_TARGETS,
    ensure_of3_msa_symlinks,
    write_of3_runner_yaml,
)
from scienting.openbind1.scoring import (  # noqa: E402
    compute_bisy_rmsd_and_lddt_pli,
    compute_lddt_lp,
    extract_ligand_mol_from_structure,
)
from scienting.openbind1.triage import _load_structure  # noqa: E402

HOLO_DIR = ROOT / "data" / "holo_library"
BENCH_DIR = ROOT / "data" / "benchmark_142"
REC154_DIR = HOLO_DIR / "receptors_154"
SOAK_DIR = HOLO_DIR / "receptors_soak_ph48"
RANK154_CSV = HOLO_DIR / "p4322_154_lddt_lp_rank.csv"

# Phase A Add-On E1 recommended 5-state panel alongside Policy (f) 154-pool
CANONICAL_5_STATE_PDBS = ("7H2O", "7IAD", "7IA8", "7H26", "7I9O")
SYMWALL_CHAINS = frozenset({"D", "E", "F", "G", "H", "I"})
WATER_CHAIN = "W"

# Standard amino acids + solvent/ions ignored when locating co-folded small-molecule ligands
STANDARD_RESIDUES = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "HID",
        "HIE",
        "HIP",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "ASH",
        "GLH",
        "CYX",
        "ACE",
        "NME",
        "MSE",
        "HOH",
        "WAT",
        "DOD",
        "SO4",
        "DMS",
        "DMSO",
        "NA",
        "CL",
        "K",
        "MG",
        "ZN",
        "CA",
    }
)

# 27 canonical orthosteric pocket residues (NS2B A + NS3 B) for deterministic 27-CA RMSD
POCKET_27_RESIDUES: list[tuple[str, int]] = [
    ("A", 81),
    ("A", 82),
    ("A", 83),
    ("A", 84),
    ("A", 85),
    ("B", 51),
    ("B", 52),
    ("B", 53),
    ("B", 75),
    ("B", 128),
    ("B", 129),
    ("B", 130),
    ("B", 131),
    ("B", 132),
    ("B", 133),
    ("B", 134),
    ("B", 135),
    ("B", 136),
    ("B", 150),
    ("B", 151),
    ("B", 152),
    ("B", 153),
    ("B", 154),
    ("B", 155),
    ("B", 160),
    ("B", 161),
    ("B", 162),
]

ELEM_RVDW: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}

# Add-On E6 receptor-aware soak symmetry-wall stress-test targets (exact disk distances)
E6_SYMWALL_TARGETS: list[dict[str, str]] = [
    {
        "target_id": "7I9M_A1B86",
        "pdb_id": "7I9M",
        "comp_id": "A1B86",
        "expected_symwall_dist_A": "2.83",
        "symwall_contact_atom": "F:THR68.OG1",
    },
    {
        "target_id": "7I9K_A1B88",
        "pdb_id": "7I9K",
        "comp_id": "A1B88",
        "expected_symwall_dist_A": "3.80",
        "symwall_contact_atom": "F:THR68.CG2",
    },
]


def kabsch_superpose(p_mob: np.ndarray, q_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute rigid-body Kabsch transform (R, t, rmsd) mapping p_mob -> q_ref."""
    c_p = p_mob.mean(axis=0)
    c_q = q_ref.mean(axis=0)
    cov = (p_mob - c_p).T @ (q_ref - c_q)
    u_mat, _, vt_mat = np.linalg.svd(cov)
    det = float(np.linalg.det(vt_mat.T @ u_mat.T))
    r_mat = vt_mat.T @ np.diag([1.0, 1.0, 1.0 if det >= 0.0 else -1.0]) @ u_mat.T
    t_vec = c_q - c_p @ r_mat.T
    aligned = p_mob @ r_mat.T + t_vec
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - q_ref) ** 2, axis=1))))
    return r_mat, t_vec, rmsd


def get_heavy_coords(mol: Chem.Mol, conf_id: int = -1) -> np.ndarray:
    conf = mol.GetConformer(conf_id)
    pts = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            pos = conf.GetAtomPosition(atom.GetIdx())
            pts.append([pos.x, pos.y, pos.z])
    return np.asarray(pts, dtype=np.float64)


def get_heavy_rvdw(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(
        [
            ELEM_RVDW.get(a.GetSymbol().upper(), 1.70)
            for a in mol.GetAtoms()
            if a.GetAtomicNum() > 1
        ],
        dtype=np.float64,
    )


def extract_receptor_heavy_atoms(
    pdb_path: Path, chains: set[str] | frozenset[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    st = gemmi.read_structure(str(pdb_path))
    pts, rvdw = [], []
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


def extract_structure_polymer_heavy_atoms(
    st: gemmi.Structure,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract polymer heavy-atom coordinates & vdW radii in `st`'s own coordinate frame."""
    pts, rvdw = [], []
    for ch in st[0]:
        poly = ch.get_polymer()
        if len(poly) < 10:
            continue
        for res in poly:
            for a in res.first_conformer():
                el = a.element.name.upper()
                if el in ("H", "D"):
                    continue
                pts.append([a.pos.x, a.pos.y, a.pos.z])
                rvdw.append(ELEM_RVDW.get(el, 1.70))
    return np.asarray(pts, dtype=np.float64), np.asarray(rvdw, dtype=np.float64)


def extract_cofold_ligand_mol(
    pred_st: gemmi.Structure,
    canonical_smiles: str,
) -> tuple[Chem.Mol, str]:
    """Extract non-polymer ligand from Protenix/OF3 CIF by heavy-atom count (never hardcodes LIG).

    Protenix 2.0.0 names SMILES ligands e.g. `l01` while OpenFold3 0.5.1 uses `LIG0`.
    Selects the non-polymer residue whose heavy-atom count best matches `canonical_smiles`.
    """
    ref_mol = Chem.MolFromSmiles(canonical_smiles)
    if ref_mol is None:
        msg = f"Invalid canonical SMILES: {canonical_smiles}"
        raise ValueError(msg)
    target_n_heavy = ref_mol.GetNumHeavyAtoms()

    candidates: list[tuple[int, int, str]] = []
    seen_names: set[str] = set()
    for ch in pred_st[0]:
        for res in ch:
            rname = res.name.strip()
            if rname.upper() in STANDARD_RESIDUES:
                continue
            n_heavy = sum(
                1 for a in res.first_conformer() if a.element.name.upper() not in ("H", "D")
            )
            if n_heavy == 0:
                continue
            if rname not in seen_names:
                seen_names.add(rname)
                candidates.append((abs(n_heavy - target_n_heavy), -n_heavy, rname))

    if not candidates:
        msg = (
            f"No non-polymer ligand residue found in predicted structure "
            f"(target HA={target_n_heavy})"
        )
        raise ValueError(msg)

    candidates.sort()
    last_exc: Exception | None = None
    for _, _, comp_name in candidates:
        try:
            mol, _ = extract_ligand_mol_from_structure(pred_st, comp_name, canonical_smiles)
            if mol is not None and mol.GetNumHeavyAtoms() == target_n_heavy:
                return mol, comp_name
        except Exception as exc:
            last_exc = exc
            continue

    msg = (
        f"Failed to extract ligand matching SMILES "
        f"(candidates={[c[2] for c in candidates]}): {last_exc}"
    )
    raise ValueError(msg)


def compute_min_vdw_ratio(
    lig_xyz: np.ndarray, lig_rvdw: np.ndarray, rec_xyz: np.ndarray, rec_rvdw: np.ndarray
) -> float:
    if len(rec_xyz) == 0 or len(lig_xyz) == 0:
        return 999.0
    dmat = np.linalg.norm(lig_xyz[:, None, :] - rec_xyz[None, :, :], axis=-1)
    rsum = lig_rvdw[:, None] + rec_rvdw[None, :]
    return float(np.min(dmat / rsum))


def map_predicted_chain_residues_0based(
    pred_st: gemmi.Structure, construct: str = "195aa"
) -> dict[tuple[str, int], gemmi.Residue]:
    """Map predicted protein chains onto canonical 7H2O numbering via exact 0-based offsets.

    - 195aa: Chain A 0..38 -> A:50..88; Chain B 0..155 -> B:16..171.
    - 214aa: Chain A 6..44 -> A:50..88 (skip SMGKSV); Chain B 6..161 -> B:16..171 (skip MKEVKK).
    """
    polys = [ch for ch in pred_st[0] if len(ch.get_polymer()) >= 25]
    polys.sort(key=lambda c: len(c.get_polymer()))
    if len(polys) < 2:
        msg = f"Expected >= 2 polymer chains in predicted structure, found {len(polys)}"
        raise ValueError(msg)
    ch_a, ch_b = polys[0], polys[-1]
    res_a = list(ch_a.get_polymer())
    res_b = list(ch_b.get_polymer())

    if construct == "195aa":
        off_a, off_b = 0, 0
    elif construct == "214aa":
        off_a, off_b = 6, 6
    else:
        msg = f"Unsupported construct: {construct}"
        raise ValueError(msg)

    out: dict[tuple[str, int], gemmi.Residue] = {}
    for i in range(39):
        if off_a + i < len(res_a):
            out[("A", 50 + i)] = res_a[off_a + i]
    for j in range(156):
        if off_b + j < len(res_b):
            out[("B", 16 + j)] = res_b[off_b + j]
    return out


def graft_ligand_onto_receptor_bs4(
    pred_st: gemmi.Structure,
    pred_mol: Chem.Mol,
    target_rec_pdb: Path,
    construct: str = "195aa",
    bs_radius_a: float = 4.0,
) -> tuple[Chem.Mol, float, int]:
    """Graft predicted ligand into target Track-A receptor frame via <4.0 A contact-CA Kabsch."""
    pred_res_map = map_predicted_chain_residues_0based(pred_st, construct=construct)
    lig_xyz = get_heavy_coords(pred_mol)

    rec_st = gemmi.read_structure(str(target_rec_pdb))
    rec_ca_map: dict[tuple[str, int], np.ndarray] = {}
    for ch_id in ("A", "B"):
        for res in rec_st[0][ch_id]:
            ca = res.find_atom("CA", "*")
            if ca is not None:
                rec_ca_map[(ch_id, res.seqid.num)] = np.array([ca.pos.x, ca.pos.y, ca.pos.z])

    p_ca: list[np.ndarray] = []
    q_ca: list[np.ndarray] = []
    for key, res in pred_res_map.items():
        if key not in rec_ca_map:
            continue
        r_pts = np.array(
            [[a.pos.x, a.pos.y, a.pos.z] for a in res.first_conformer() if a.element.name != "H"],
            dtype=np.float64,
        )
        if len(r_pts) == 0:
            continue
        dmin = float(np.min(np.linalg.norm(r_pts[:, None, :] - lig_xyz[None, :, :], axis=-1)))
        if dmin <= bs_radius_a:
            ca = res.find_atom("CA", "*")
            if ca is not None:
                p_ca.append(np.array([ca.pos.x, ca.pos.y, ca.pos.z]))
                q_ca.append(rec_ca_map[key])

    # Fallback to 27-CA pocket if ligand is far from contact threshold
    if len(p_ca) < 4:
        p_ca, q_ca = [], []
        for key in POCKET_27_RESIDUES:
            if key in pred_res_map and key in rec_ca_map:
                ca = pred_res_map[key].find_atom("CA", "*")
                if ca is not None:
                    p_ca.append(np.array([ca.pos.x, ca.pos.y, ca.pos.z]))
                    q_ca.append(rec_ca_map[key])

    r_mat, t_vec, ca_rmsd = kabsch_superpose(np.asarray(p_ca), np.asarray(q_ca))
    grafted = Chem.Mol(pred_mol)
    conf = grafted.GetConformer()
    for i in range(grafted.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        xyz = np.array([pos.x, pos.y, pos.z], dtype=np.float64) @ r_mat.T + t_vec
        conf.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    return grafted, ca_rmsd, len(p_ca)


def select_receptor_with_154pool_fallback(
    pred_st: gemmi.Structure,
    pred_mol: Chem.Mol,
    construct: str = "195aa",
    rec154_dir: Path = REC154_DIR,
    rank154_csv: Path = RANK154_CSV,
    forbidden_pdbs: set[str] | None = None,
    canonical_vdw_cutoff: float = 0.75,
    fallback_vdw_cutoff: float = 0.78,
) -> tuple[str, Chem.Mol, float, bool]:
    """Select best Policy (f) 5-state receptor, with 278-unlocked 154-pool steric fallback."""
    forb = forbidden_pdbs or set()
    lig_rvdw = get_heavy_rvdw(pred_mol)

    best_5_pdb = "7H2O"
    best_5_mol = pred_mol
    best_5_vdw = -1.0
    for pid in CANONICAL_5_STATE_PDBS:
        if pid in forb:
            continue
        rpath = rec154_dir / f"{pid}.pdb"
        if not rpath.exists():
            continue
        gmol, _, _ = graft_ligand_onto_receptor_bs4(pred_st, pred_mol, rpath, construct=construct)
        rxyz, rvdw = extract_receptor_heavy_atoms(rpath)
        v = compute_min_vdw_ratio(get_heavy_coords(gmol), lig_rvdw, rxyz, rvdw)
        if v > best_5_vdw:
            best_5_vdw = v
            best_5_pdb = pid
            best_5_mol = gmol

    if best_5_vdw >= canonical_vdw_cutoff:
        return best_5_pdb, best_5_mol, best_5_vdw, False

    # 278-unlocked 154-pool steric fallback (sorted by LOO LDDT-LP descending; rescues 9RM4)
    rank_df = pd.read_csv(rank154_csv)
    pdb_col = "pdb_id" if "pdb_id" in rank_df.columns else rank_df.columns[0]
    lddt_col = next((c for c in rank_df.columns if "lddt" in c.lower()), rank_df.columns[1])
    rank_df = rank_df.sort_values(lddt_col, ascending=False)

    best_fb_pdb = best_5_pdb
    best_fb_mol = best_5_mol
    best_fb_vdw = best_5_vdw
    for pid in rank_df[pdb_col].astype(str):
        pid_u = pid.upper()
        if pid_u in forb:
            continue
        rpath = rec154_dir / f"{pid_u}.pdb"
        if not rpath.exists():
            continue
        gmol, _, _ = graft_ligand_onto_receptor_bs4(pred_st, pred_mol, rpath, construct=construct)
        rxyz, rvdw = extract_receptor_heavy_atoms(rpath)
        v = compute_min_vdw_ratio(get_heavy_coords(gmol), lig_rvdw, rxyz, rvdw)
        if v >= fallback_vdw_cutoff:
            return pid_u, gmol, v, True
        if v > best_fb_vdw:
            best_fb_vdw = v
            best_fb_pdb = pid_u
            best_fb_mol = gmol

    return best_fb_pdb, best_fb_mol, best_fb_vdw, True


def check_and_rebuild_3d_chirality(
    mol_3d: Chem.Mol,
    canonical_smiles: str,
    min_tetrahedral_vol_a3: float = 0.35,
    guide_rec_xyz: np.ndarray | None = None,
    guide_rec_rvdw: np.ndarray | None = None,
    num_confs: int = 20,
) -> tuple[Chem.Mol, bool, int]:
    """Verify 3D CIP chirality & tetrahedral volume; rebuild IN-FRAME if inverted.

    IMPORTANT: Pass `guide_rec_xyz` and `guide_rec_rvdw` in the SAME coordinate frame as
    `mol_3d` (i.e. `extract_structure_polymer_heavy_atoms(pred_st)` before grafting, or
    `extract_receptor_heavy_atoms(sel_rec)` after grafting) so conformers are sterically
    scored against the actual pocket walls.

    Returns (clean_heavy_mol, was_rebuilt, n_remaining_inversions).
    """
    ref_mol = Chem.MolFromSmiles(canonical_smiles)
    if ref_mol is None:
        msg = f"Invalid canonical SMILES: {canonical_smiles}"
        raise ValueError(msg)
    Chem.AssignStereochemistry(ref_mol, cleanIt=True, force=True)
    exp_cip = dict(Chem.FindMolChiralCenters(ref_mol, includeUnassigned=False))

    # Map heavy-atom indices via subgraph match onto canonical template
    mol_h_free = Chem.RemoveAllHs(Chem.Mol(mol_3d))
    match = mol_h_free.GetSubstructMatch(ref_mol)
    if len(match) == ref_mol.GetNumHeavyAtoms():
        mol_ord = Chem.RenumberAtoms(mol_h_free, list(match))
    else:
        mol_ord = mol_h_free

    def _find_bad_centers(m: Chem.Mol, conf_id: int = -1) -> list[int]:
        if not exp_cip:
            return []
        m_sub = Chem.Mol(m)
        if conf_id >= 0:
            c_keep = Chem.Conformer(m_sub.GetConformer(conf_id))
            m_sub.RemoveAllConformers()
            m_sub.AddConformer(c_keep, assignId=True)
        m_chk = Chem.AddHs(m_sub, addCoords=True)
        Chem.AssignStereochemistryFrom3D(m_chk, replaceExistingTags=True)
        obs = dict(Chem.FindMolChiralCenters(m_chk, includeUnassigned=True))
        conf = m_chk.GetConformer()
        bad: list[int] = []
        for idx, want in exp_cip.items():
            if obs.get(idx) != want:
                bad.append(idx)
                continue
            atom = m_chk.GetAtomWithIdx(idx)
            nbs = [nb.GetIdx() for nb in atom.GetNeighbors()]
            if len(nbs) == 4:
                p0 = np.array(conf.GetAtomPosition(nbs[0]))
                vecs = [np.array(conf.GetAtomPosition(n)) - p0 for n in nbs[1:]]
                vol = abs(float(np.linalg.det(np.vstack(vecs)))) / 6.0
                if vol < min_tetrahedral_vol_a3:
                    bad.append(idx)
        return bad

    bad_initial = _find_bad_centers(mol_ord)
    if not bad_initial:
        return mol_ord, False, 0

    # Rebuild inverted stereocenter(s) by unpinning bad chiral center(s) + exocyclic neighbors
    unpin: set[int] = set()
    for ba in bad_initial:
        unpin.add(ba)
        for nb in ref_mol.GetAtomWithIdx(ba).GetNeighbors():
            if not nb.IsInRing():
                unpin.add(nb.GetIdx())

    conf_old = mol_ord.GetConformer()
    coord_map: dict[int, Point3D] = {}
    for i in range(ref_mol.GetNumHeavyAtoms()):
        if i not in unpin:
            p = conf_old.GetAtomPosition(i)
            coord_map[i] = Point3D(p.x, p.y, p.z)

    mol_rebuilt = Chem.AddHs(Chem.Mol(ref_mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    params.useSmallRingTorsions = True
    params.ignoreSmoothingFailures = True
    if len(coord_map) >= 3:
        params.SetCoordMap(coord_map)
    cids = list(AllChem.EmbedMultipleConfs(mol_rebuilt, numConfs=num_confs, params=params))
    if not cids:
        params_fb = AllChem.ETKDGv3()
        params_fb.randomSeed = 2026
        cids = list(AllChem.EmbedMultipleConfs(mol_rebuilt, numConfs=num_confs, params=params_fb))

    # Kabsch-align pinned core onto original pose in-frame & pick best clash-free valid conformer
    idxs = sorted(coord_map.keys())
    q_ref = (
        np.array([[coord_map[i].x, coord_map[i].y, coord_map[i].z] for i in idxs])
        if len(idxs) >= 3
        else None
    )
    lig_rvdw = get_heavy_rvdw(ref_mol)
    best_cid = cids[0]
    best_score = -1e9
    for cid in cids:
        c_new = mol_rebuilt.GetConformer(cid)
        if q_ref is not None:
            p_mob = np.array(
                [
                    [
                        c_new.GetAtomPosition(i).x,
                        c_new.GetAtomPosition(i).y,
                        c_new.GetAtomPosition(i).z,
                    ]
                    for i in idxs
                ]
            )
            r_mat, t_vec, rmsd = kabsch_superpose(p_mob, q_ref)
            for i in range(mol_rebuilt.GetNumAtoms()):
                pos = c_new.GetAtomPosition(i)
                xyz = np.array([pos.x, pos.y, pos.z]) @ r_mat.T + t_vec
                c_new.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
        else:
            rmsd = 0.0

        # Penalize any conformer that still fails CIP or tetrahedral volume
        n_bad_c = len(_find_bad_centers(Chem.RemoveAllHs(mol_rebuilt), conf_id=cid))
        sc = -rmsd - 100.0 * n_bad_c
        if guide_rec_xyz is not None and guide_rec_rvdw is not None and len(guide_rec_xyz) > 0:
            h_xyz = get_heavy_coords(mol_rebuilt, conf_id=cid)
            vdw_c = compute_min_vdw_ratio(h_xyz, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
            sc += 2.0 * min(vdw_c, 0.90)
        if sc > best_score:
            best_score = sc
            best_cid = cid

    chosen_conf = Chem.Conformer(mol_rebuilt.GetConformer(best_cid))
    mol_rebuilt.RemoveAllConformers()
    mol_rebuilt.AddConformer(chosen_conf, assignId=True)
    if len(idxs) >= 3:
        props = AllChem.MMFFGetMoleculeProperties(mol_rebuilt, mmffVariant="MMFF94s")
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_rebuilt, props)
            if ff is not None:
                for i in idxs:
                    ff.MMFFAddPositionConstraint(i, 0.20, 50.0)
                ff.Minimize(maxIts=200)

    clean = Chem.RemoveAllHs(mol_rebuilt)
    bad_after = _find_bad_centers(clean)
    return clean, True, len(bad_after)


def write_track_a_flavor4_pdb(rec_pdb: Path, lig_mol: Chem.Mol, out_pdb: Path) -> None:
    """Export immutable Track-A receptor (A, B + 2 TERs) + Chain C LIG (flavor=4, 0 REMARKs)."""
    rec_lines = [
        ln
        for ln in rec_pdb.read_text().splitlines()
        if ln.startswith(("ATOM  ", "TER")) and not ln.startswith("END")
    ]
    mol_no_h = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    for idx, atom in enumerate(mol_no_h.GetAtoms(), start=1):
        info = Chem.AtomPDBResidueInfo()
        el = atom.GetSymbol()
        aname = f" {el}{idx}"[:4] if len(el) == 1 else f"{el}{idx}"[:4]
        info.SetName(aname.ljust(4))
        info.SetResidueName("LIG")
        info.SetChainId("C")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
    max_ser = max(
        (
            int(ln[6:11])
            for ln in rec_lines
            if ln.startswith(("ATOM  ", "TER")) and ln[6:11].strip().isdigit()
        ),
        default=0,
    )
    lig_block = Chem.MolToPDBBlock(mol_no_h, flavor=4)
    lig_lines: list[str] = []
    for ln in lig_block.splitlines():
        if ln.startswith(("HETATM", "ATOM  ")):
            ser = int(ln[6:11]) + max_ser
            lig_lines.append(f"{ln[:6]}{ser:5d}{ln[11:]}")
        elif ln.startswith("CONECT"):
            toks = [
                int(ln[i : i + 5]) + max_ser
                for i in range(6, len(ln), 5)
                if ln[i : i + 5].strip().isdigit()
            ]
            lig_lines.append("CONECT" + "".join(f"{t:5d}" for t in toks))
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(rec_lines + lig_lines + ["END"]) + "\n")


def run_posebusters_27_redock(
    complex_pdb: Path,
    rec_pdb: Path,
    ref_smiles: str | None = None,
) -> tuple[bool, int, list[str]]:
    """Run PoseBusters v0.6.5 (redock) on reloaded flavor=4 PDB bytes (27 non-RMSD checks)."""
    from posebusters import PoseBusters

    lig_lines = [
        ln
        for ln in complex_pdb.read_text().splitlines()
        if ln.startswith(("HETATM", "CONECT")) or (ln.startswith("ATOM  ") and ln[21:22] == "C")
    ]
    lig_mol = Chem.MolFromPDBBlock("\n".join(lig_lines) + "\nEND\n", sanitize=True, removeHs=False)
    if lig_mol is None:
        return False, 0, ["rdkit_reload_failed"]

    with tempfile.NamedTemporaryFile(suffix=".sdf", delete=False) as tf_pred:
        pred_sdf = Path(tf_pred.name)
    ref_sdf: Path | None = None
    try:
        w = Chem.SDWriter(str(pred_sdf))
        w.write(lig_mol)
        w.close()

        if ref_smiles:
            rmol = Chem.MolFromSmiles(ref_smiles)
            if rmol is not None:
                rmol_h = Chem.AddHs(rmol)
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                AllChem.EmbedMolecule(rmol_h, params)
                with tempfile.NamedTemporaryFile(suffix=".sdf", delete=False) as tf_ref:
                    ref_sdf = Path(tf_ref.name)
                wr = Chem.SDWriter(str(ref_sdf))
                wr.write(Chem.RemoveAllHs(rmol_h))
                wr.close()

        buster = PoseBusters(config="redock")
        df = buster.bust([str(pred_sdf)], str(ref_sdf or pred_sdf), str(rec_pdb))
        row = df.iloc[0]
        non_rmsd_cols = [str(col) for col in df.columns if "rmsd" not in str(col).lower()]
        failed = [col for col in non_rmsd_cols if not bool(row[col])]
        n_pass = len(non_rmsd_cols) - len(failed)
        return len(failed) == 0, n_pass, failed
    finally:
        if pred_sdf.exists():
            pred_sdf.unlink()
        if ref_sdf is not None and ref_sdf.exists():
            ref_sdf.unlink()


def compute_max_bond_stretch(mol_raw: Chem.Mol, mol_rel: Chem.Mol) -> float:
    """Compute max absolute covalent heavy-atom bond-length change |d_rel - d_raw| in A."""
    c0 = mol_raw.GetConformer()
    c1 = mol_rel.GetConformer()
    max_delta = 0.0
    for bond in mol_raw.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (
            mol_raw.GetAtomWithIdx(i).GetAtomicNum() <= 1
            or mol_raw.GetAtomWithIdx(j).GetAtomicNum() <= 1
        ):
            continue
        p0i, p0j = np.array(c0.GetAtomPosition(i)), np.array(c0.GetAtomPosition(j))
        p1i, p1j = np.array(c1.GetAtomPosition(i)), np.array(c1.GetAtomPosition(j))
        d0 = float(np.linalg.norm(p0i - p0j))
        d1 = float(np.linalg.norm(p1i - p1j))
        max_delta = max(max_delta, abs(d1 - d0))
    return max_delta


def _salt_bridge_distances(rec_pdb: Path, mol: Chem.Mol) -> dict[str, float]:
    """Compute min ligand N -> B:ASP129.OD1/OD2 and A:ASP83.OD1/OD2 distances."""
    st = gemmi.read_structure(str(rec_pdb))
    conf = mol.GetConformer()
    n_pts = np.array(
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
    for label, ch_id, resnum in (("B:ASP129", "B", "129"), ("A:ASP83", "A", "83")):
        if len(n_pts) == 0:
            out[label] = 999.0
            continue
        res = st[0][ch_id][resnum][0]
        od_pts = np.array(
            [
                [a.pos.x, a.pos.y, a.pos.z]
                for a in res.first_conformer()
                if a.name in ("OD1", "OD2")
            ],
            dtype=np.float64,
        )
        out[label] = float(np.min(np.linalg.norm(n_pts[:, None, :] - od_pts[None, :, :], axis=-1)))
    return out


def compute_min_symwall_distance(soak_pdb: Path, mol: Chem.Mol) -> tuple[float, str]:
    """Return (min_dist_A, 'Chain:ResNameResNum.Atom') from ligand heavy atoms to Chains D..I."""
    st = gemmi.read_structure(str(soak_pdb))
    lig_xyz = get_heavy_coords(mol)
    best_d = 999.0
    best_lbl = "none"
    for ch in st[0]:
        if ch.name not in SYMWALL_CHAINS:
            continue
        for res in ch:
            for a in res.first_conformer():
                if a.element.name.upper() in ("H", "D"):
                    continue
                pt = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                d = float(np.min(np.linalg.norm(lig_xyz - pt[None, :], axis=-1)))
                if d < best_d:
                    best_d = d
                    best_lbl = f"{ch.name}:{res.name}{res.seqid.num}.{a.name}"
    return best_d, best_lbl


def relax_ligand_in_soak_field_mmff94s(
    mol_raw: Chem.Mol,
    soak_pdb: Path,
    shell_radius_a: float = 7.0,
    water_clash_cutoff_a: float = 2.2,
    tether_wall_a: float = 0.20,
    tether_k_kcal: float = 80.0,
    max_its: int = 100,
) -> tuple[Chem.Mol, float, float, dict[str, Any]]:
    """Legacy Batch-0 / Colab Engine `E3` tethered MMFF94s inside `receptors_soak_ph48/`.

    Builds a frozen local pocket shell (`<= shell_radius_a`) directly from `soak_pdb`
    retaining receptor (`A, B`), `P4322` symmetry wall (`D..I`), and non-displaced
    crystallographic soak waters (`W`, `d >= water_clash_cutoff_a`), fixing shell atoms via
    `AddFixedPoint` (`0.00e+00 A` drift, `dielModel=1`, `max_its=100`, no ligand pH 4.8
    protonation). Skipped by `07_cofolding.smk` (`--skip-inline-relax`) and unused in Stage-08
    production (`select_and_assemble.py` uses Engine `E2`).
    """
    if not soak_pdb.exists():
        msg = f"Required soak receptor PDB missing: {soak_pdb}"
        raise FileNotFoundError(msg)

    lig_xyz = get_heavy_coords(mol_raw)
    st = gemmi.read_structure(str(soak_pdb))
    sub = gemmi.Structure()
    model = gemmi.Model(1)
    chains_in_shell: set[str] = set()
    n_waters_kept = 0
    n_waters_displaced = 0
    n_res_shell = 0

    for ch in st[0]:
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
            if ch.name == WATER_CHAIN or res.name == "HOH":
                if dmin < water_clash_cutoff_a:
                    n_waters_displaced += 1
                    continue
                n_waters_kept += 1
            new_ch.add_residue(res.clone())
            n_res_shell += 1
        if len(new_ch) > 0:
            chains_in_shell.add(ch.name)
            model.add_chain(new_ch)
    sub.add_model(model)

    pdb_block = sub.make_pdb_string()
    raw_shell = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=False)
    if raw_shell is None:
        raw_shell = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    if raw_shell is None:
        msg = f"RDKit failed to parse soak pocket shell from {soak_pdb}"
        raise RuntimeError(msg)
    has_in_hs = any(a.GetAtomicNum() == 1 for a in raw_shell.GetAtoms())
    rw = Chem.RWMol(raw_shell)
    by_res_s: dict[tuple[str, int, str], dict[str, int]] = {}
    for a in rw.GetAtoms():
        inf = a.GetPDBResidueInfo()
        if inf is None:
            continue
        k_r = (
            inf.GetChainId().strip(),
            inf.GetResidueNumber(),
            inf.GetResidueName().strip().upper(),
        )
        by_res_s.setdefault(k_r, {})[inf.GetName().strip().upper()] = a.GetIdx()
    for (_ch_s, _rn_s, rname_s), amap_s in by_res_s.items():
        if rname_s == "ASP" and "OD1" in amap_s and "OD2" in amap_s:
            od1, od2 = rw.GetAtomWithIdx(amap_s["OD1"]), rw.GetAtomWithIdx(amap_s["OD2"])
            if sum(1 for a in (od1, od2) for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1) == 0:
                od2.SetFormalCharge(-1)
                od2.SetNoImplicit(True)
        elif rname_s == "GLU" and "OE1" in amap_s and "OE2" in amap_s:
            oe1, oe2 = rw.GetAtomWithIdx(amap_s["OE1"]), rw.GetAtomWithIdx(amap_s["OE2"])
            if sum(1 for a in (oe1, oe2) for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1) == 0:
                oe2.SetFormalCharge(-1)
                oe2.SetNoImplicit(True)
        elif rname_s == "HIS" and {"ND1", "CE1", "NE2"}.issubset(amap_s):
            nd1, ce1, ne2 = (
                rw.GetAtomWithIdx(amap_s["ND1"]),
                rw.GetAtomWithIdx(amap_s["CE1"]),
                rw.GetAtomWithIdx(amap_s["NE2"]),
            )
            b_nd = rw.GetBondBetweenAtoms(nd1.GetIdx(), ce1.GetIdx())
            b_ne = rw.GetBondBetweenAtoms(ne2.GetIdx(), ce1.GetIdx())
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
        if "OXT" in amap_s:
            oxt = rw.GetAtomWithIdx(amap_s["OXT"])
            if not any(nb.GetAtomicNum() == 1 for nb in oxt.GetNeighbors()):
                oxt.SetFormalCharge(-1)
                oxt.SetNoImplicit(True)
    if has_in_hs:
        for a in rw.GetAtoms():
            inf = a.GetPDBResidueInfo()
            if inf is not None and inf.GetName().strip().upper() not in ("N", "C"):
                a.SetNoImplicit(True)
    shell_mol = rw.GetMol()
    Chem.SanitizeMol(shell_mol)
    if has_in_hs:
        cut_idxs = [
            a.GetIdx()
            for a in shell_mol.GetAtoms()
            if a.GetPDBResidueInfo() is not None
            and a.GetPDBResidueInfo().GetName().strip().upper() in ("N", "C")
        ]
        shell_h = (
            Chem.AddHs(shell_mol, addCoords=True, onlyOnAtoms=cut_idxs) if cut_idxs else shell_mol
        )
    else:
        shell_h = Chem.AddHs(shell_mol, addCoords=True)

    lig_h = Chem.AddHs(Chem.Mol(mol_raw), addCoords=True)
    combo = Chem.CombineMols(shell_h, lig_h)
    props = AllChem.MMFFGetMoleculeProperties(combo, mmffVariant="MMFF94s")
    if props is None:
        msg = f"MMFF94s parameterization failed on soak shell + ligand ({soak_pdb.name})"
        raise RuntimeError(msg)
    ff = AllChem.MMFFGetMoleculeForceField(
        combo, props, nonBondedThresh=10.0, ignoreInterfragInteractions=False
    )
    if ff is None:
        msg = f"MMFF94s force-field construction failed ({soak_pdb.name})"
        raise RuntimeError(msg)

    n_rec = shell_h.GetNumAtoms()
    for i in range(n_rec):
        ff.AddFixedPoint(i)

    energy_raw = float(ff.CalcEnergy())
    for i in range(n_rec, combo.GetNumAtoms()):
        if combo.GetAtomWithIdx(i).GetAtomicNum() > 1:
            ff.MMFFAddPositionConstraint(i, tether_wall_a, tether_k_kcal)
    ff.Minimize(maxIts=max_its)
    energy_rel = float(ff.CalcEnergy())

    # Verify exact 0.00e+00 A drift on all frozen soak-shell atoms
    c_out = combo.GetConformer()
    s_conf = shell_h.GetConformer()
    max_rec_drift = max(
        (c_out.GetAtomPosition(i).Distance(s_conf.GetAtomPosition(i)) for i in range(n_rec)),
        default=0.0,
    )
    assert max_rec_drift == 0.0, f"Frozen soak shell drifted by {max_rec_drift:.3e} A!"

    out_lig = Chem.Mol(lig_h)
    c_lig = out_lig.GetConformer()
    for i in range(out_lig.GetNumAtoms()):
        c_lig.SetAtomPosition(i, c_out.GetAtomPosition(n_rec + i))
    mol_rel = Chem.RemoveAllHs(out_lig)

    soak_meta = {
        "soak_pdb": str(soak_pdb),
        "shell_radius_A": shell_radius_a,
        "n_shell_residues": n_res_shell,
        "n_shell_atoms": n_rec,
        "chains_in_shell": sorted(chains_in_shell),
        "symwall_chains_in_shell": sorted(chains_in_shell & SYMWALL_CHAINS),
        "n_waters_kept": n_waters_kept,
        "n_waters_displaced": n_waters_displaced,
        "max_receptor_drift_A": float(max_rec_drift),
    }
    return mol_rel, energy_raw, energy_rel, soak_meta


def transactional_relax_with_5_invariants(
    mol_raw: Chem.Mol,
    rec_track_a_pdb: Path,
    soak_pdb: Path,
    out_dir: Path,
    tag: str,
    ref_smiles: str | None = None,
) -> tuple[Chem.Mol, dict[str, Any]]:
    """Run legacy Batch-0 / Colab Engine `E3` soak MMFF94s + 5-invariant rollback (no `inv_rmsd`).

    Guarantees `0.00e+00 A` Track-A drift and logs exact `0.0` `max_bond_stretch_A` whenever
    transactional rollback restores `mol_raw`. Unused in Stage-08 production.
    """
    rec_xyz, rec_rvdw = extract_receptor_heavy_atoms(rec_track_a_pdb)
    sym_xyz, sym_rvdw = extract_receptor_heavy_atoms(soak_pdb, chains=SYMWALL_CHAINS)
    lig_rvdw = get_heavy_rvdw(mol_raw)
    vdw_raw = compute_min_vdw_ratio(get_heavy_coords(mol_raw), lig_rvdw, rec_xyz, rec_rvdw)
    sym_vdw_raw = compute_min_vdw_ratio(get_heavy_coords(mol_raw), lig_rvdw, sym_xyz, sym_rvdw)
    sb_raw = _salt_bridge_distances(rec_track_a_pdb, mol_raw)

    mol_rel, energy_raw, energy_rel, soak_meta = relax_ligand_in_soak_field_mmff94s(
        mol_raw, soak_pdb=soak_pdb
    )

    # Evaluate all 5 transactional invariants on reloaded flavor=4 PDB bytes
    rel_pdb = out_dir / f"{tag}_relaxed_candidate.pdb"
    write_track_a_flavor4_pdb(rec_track_a_pdb, mol_rel, rel_pdb)
    pb_ok, pb_n, pb_failed = run_posebusters_27_redock(
        rel_pdb, rec_track_a_pdb, ref_smiles=ref_smiles
    )
    cand_stretch = compute_max_bond_stretch(mol_raw, mol_rel)
    vdw_rel = compute_min_vdw_ratio(get_heavy_coords(mol_rel), lig_rvdw, rec_xyz, rec_rvdw)
    sym_vdw_rel = compute_min_vdw_ratio(get_heavy_coords(mol_rel), lig_rvdw, sym_xyz, sym_rvdw)
    sb_rel = _salt_bridge_distances(rec_track_a_pdb, mol_rel)

    sb_broken = any(sb_raw[k] <= 3.50 and sb_rel[k] > 3.70 for k in ("B:ASP129", "A:ASP83"))
    inv1_pb = pb_ok
    inv2_bond = cand_stretch < 0.08
    inv3_vdw = (vdw_rel >= min(0.78, vdw_raw)) and (sym_vdw_rel >= min(0.75, sym_vdw_raw))
    inv4_energy = energy_rel <= energy_raw + 1e-6
    inv5_sb = not sb_broken

    accepted = inv1_pb and inv2_bond and inv3_vdw and inv4_energy and inv5_sb
    chosen = mol_rel if accepted else mol_raw
    # Exact 0.0 effective stretch on transactional rollback (fixes B0-B telemetry bug)
    effective_stretch = cand_stretch if accepted else 0.0
    effective_vdw = vdw_rel if accepted else vdw_raw
    effective_energy = energy_rel if accepted else energy_raw

    telemetry = {
        "engine": "soak_ph48_tethered_mmff94s",
        "accepted": accepted,
        "rolled_back": not accepted,
        "inv1_pb27_pass": inv1_pb,
        "pb27_n_pass": pb_n,
        "pb27_failed": pb_failed,
        "inv2_bond_lt008": inv2_bond,
        "max_bond_stretch_A": round(effective_stretch, 5),
        "candidate_max_bond_stretch_A": round(cand_stretch, 5),
        "inv3_vdw_ok": inv3_vdw,
        "min_vdw_raw": round(vdw_raw, 4),
        "min_vdw_rel": round(vdw_rel, 4),
        "min_vdw_effective": round(effective_vdw, 4),
        "symwall_min_vdw_raw": round(sym_vdw_raw, 4),
        "symwall_min_vdw_rel": round(sym_vdw_rel, 4),
        "inv4_energy_nonincreasing": inv4_energy,
        "energy_raw": round(energy_raw, 4),
        "energy_rel": round(energy_rel, 4),
        "energy_delta": round(effective_energy - energy_raw, 4),
        "inv5_salt_bridge_intact": inv5_sb,
        "salt_bridge_raw": {k: round(v, 3) for k, v in sb_raw.items()},
        "salt_bridge_rel": {k: round(v, 3) for k, v in sb_rel.items()},
        "soak_field": soak_meta,
    }
    return chosen, telemetry


def compute_e5_fold_closure_metrics(
    pred_st: gemmi.Structure,
    ref_7h2o_pdb: Path,
    construct: str = "195aa",
) -> dict[str, Any]:
    """Add-On E5: Compute raw 27-CA pocket RMSD, NS2B A:ASP83-B:HIS51 closure & Tyr161/Asp129."""
    ref_st = gemmi.read_structure(str(ref_7h2o_pdb))
    pred_map = map_predicted_chain_residues_0based(pred_st, construct=construct)

    p27, q27 = [], []
    for ch_id, resnum in POCKET_27_RESIDUES:
        if (ch_id, resnum) not in pred_map:
            continue
        p_ca = pred_map[(ch_id, resnum)].find_atom("CA", "*")
        q_ca = ref_st[0][ch_id][str(resnum)][0].find_atom("CA", "*")
        if p_ca is not None and q_ca is not None:
            p27.append([p_ca.pos.x, p_ca.pos.y, p_ca.pos.z])
            q27.append([q_ca.pos.x, q_ca.pos.y, q_ca.pos.z])
    r_mat, t_vec, rmsd_27 = kabsch_superpose(np.asarray(p27), np.asarray(q27))

    def _dist_pair(
        st_map: dict[tuple[str, int], gemmi.Residue],
        k1: tuple[str, int],
        a1: str,
        k2: tuple[str, int],
        a2: str,
    ) -> float:
        p1 = st_map[k1].find_atom(a1, "*").pos
        p2 = st_map[k2].find_atom(a2, "*").pos
        return float(p1.dist(p2))

    d_asp83_his51 = _dist_pair(pred_map, ("A", 83), "CA", ("B", 51), "CA")
    ref_d_asp83_his51 = float(
        ref_st[0]["A"]["83"][0]
        .find_atom("CA", "*")
        .pos.dist(ref_st[0]["B"]["51"][0].find_atom("CA", "*").pos)
    )
    ns2b_closed = abs(d_asp83_his51 - ref_d_asp83_his51) <= 1.50

    p_y161_oh = pred_map[("B", 161)].find_atom("OH", "*")
    q_y161_oh = ref_st[0]["B"]["161"][0].find_atom("OH", "*")
    y161_oh_shift = float(
        np.linalg.norm(
            (np.array([p_y161_oh.pos.x, p_y161_oh.pos.y, p_y161_oh.pos.z]) @ r_mat.T + t_vec)
            - np.array([q_y161_oh.pos.x, q_y161_oh.pos.y, q_y161_oh.pos.z])
        )
    )
    tyr161_state = "compact" if y161_oh_shift < 1.0 else "expanded"

    d129 = pred_map[("B", 129)]
    pts4 = [
        np.array(
            [
                d129.find_atom(an, "*").pos.x,
                d129.find_atom(an, "*").pos.y,
                d129.find_atom(an, "*").pos.z,
            ]
        )
        for an in ("N", "CA", "CB", "CG")
    ]
    b0 = -(pts4[1] - pts4[0])
    b1 = pts4[2] - pts4[1]
    b2 = pts4[3] - pts4[2]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    chi1_deg = float(math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))
    asp129_rotamer = (
        "g-" if -120.0 <= chi1_deg <= 0.0 else ("g+" if 0.0 < chi1_deg <= 120.0 else "t")
    )

    return {
        "raw_27ca_pocket_rmsd_A": round(rmsd_27, 4),
        "d_A_ASP83_B_HIS51_CA_A": round(d_asp83_his51, 3),
        "ref_7h2o_d_ASP83_HIS51_CA_A": round(ref_d_asp83_his51, 3),
        "ns2b_asp83_closed": ns2b_closed,
        "tyr161_oh_shift_A": round(y161_oh_shift, 4),
        "tyr161_state": tyr161_state,
        "asp129_chi1_deg": round(chi1_deg, 2),
        "asp129_rotamer": asp129_rotamer,
    }


def inspect_of3_checkpoint_pocket_tensors(ckpt_path: Path | None) -> dict[str, Any]:
    """Add-On E5: Inspect of3-ob-2025-06-30-174k state-dict for pocket_sampling tensors."""
    if ckpt_path is None or not ckpt_path.exists():
        return {
            "checked": False,
            "ckpt_path": str(ckpt_path) if ckpt_path else None,
            "note": "OF3 checkpoint absent locally (pass --of3-ckpt on Colab GPU)",
            "n_total_tensors": 0,
            "pocket_tensor_keys": [],
        }
    import torch  # type: ignore[import-not-found]

    obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = obj.get("state_dict", obj.get("model", obj)) if isinstance(obj, dict) else {}
    keys = [str(k) for k in state] if isinstance(state, dict) else []
    pocket_keys = [
        k for k in keys if any(tok in k.lower() for tok in ("pocket", "constraint", "contact"))
    ]
    return {
        "checked": True,
        "ckpt_path": str(ckpt_path),
        "n_total_tensors": len(keys),
        "n_pocket_tensors": len(pocket_keys),
        "pocket_tensor_keys": pocket_keys[:25],
    }


def run_addon_e6_symwall_stress_test(
    out_dir: Path,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    """Add-On E6: Receptor-aware `receptors_soak_ph48/` (`Chains A,B,D..I,W`) sym-wall stress.

    Verifies `7I9M_A1B86` (`2.83 A` to `F:THR68.OG1`) and `7I9K_A1B88` (`3.80 A` to
    `F:THR68.CG2`) directly inside their frozen `receptors_soak_ph48/` receptor + symmetry-wall
    + water fields with `0.00e+00 A` Track-A drift and 5-invariant transactional gate.
    """
    soak_dir = repo_root / "data" / "holo_library" / "receptors_soak_ph48"
    rec154_dir = repo_root / "data" / "holo_library" / "receptors_154"
    aligned_dir = repo_root / "data" / "holo_library" / "aligned_s1_ligands"

    e6_dir = out_dir / "e6_symwall_stress"
    e6_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for item in E6_SYMWALL_TARGETS:
        tid = item["target_id"]
        pid = item["pdb_id"]
        rec_a = rec154_dir / f"{pid}.pdb"
        soak_pdb = soak_dir / f"{pid}.pdb"
        lig_mol = Chem.MolFromMolFile(str(aligned_dir / f"{tid}.sdf"), removeHs=True)
        if lig_mol is None:
            msg = f"Missing aligned SDF for E6 target {tid}"
            raise FileNotFoundError(msg)

        d_sym_raw, lbl_sym_raw = compute_min_symwall_distance(soak_pdb, lig_mol)
        chosen_mol, relax_tel = transactional_relax_with_5_invariants(
            lig_mol,
            rec_track_a_pdb=rec_a,
            soak_pdb=soak_pdb,
            out_dir=e6_dir,
            tag=f"e6_{tid}",
        )
        d_sym_rel, lbl_sym_rel = compute_min_symwall_distance(soak_pdb, chosen_mol)
        soak_field = relax_tel["soak_field"]
        soak_ok = (
            len(soak_field["symwall_chains_in_shell"]) >= 1
            and soak_field["max_receptor_drift_A"] == 0.0
            and relax_tel["inv1_pb27_pass"]
            and relax_tel["inv2_bond_lt008"]
            and relax_tel["inv3_vdw_ok"]
            and relax_tel["inv4_energy_nonincreasing"]
            and relax_tel["inv5_salt_bridge_intact"]
        )
        results.append(
            {
                "target_id": tid,
                "expected_symwall_dist_A": float(item["expected_symwall_dist_A"]),
                "observed_symwall_dist_raw_A": round(d_sym_raw, 4),
                "observed_symwall_atom_raw": lbl_sym_raw,
                "observed_symwall_dist_rel_A": round(d_sym_rel, 4),
                "observed_symwall_atom_rel": lbl_sym_rel,
                "soak_symwall_pass": bool(soak_ok),
                "transactional_relax": relax_tel,
            }
        )

    n_pass = sum(1 for r in results if r["soak_symwall_pass"])
    return {
        "n_targets": len(results),
        "n_soak_symwall_pass": n_pass,
        "e6_symwall_soak_2_of_2_pass": (n_pass == 2),
        "targets": results,
    }


def _dump_of3_error_logs(out_dir: Path) -> str:
    snippets: list[str] = []
    for err_log in sorted(out_dir.rglob("*err*.log")):
        txt = err_log.read_text(errors="replace")[-1200:]
        snippets.append(f"--- {err_log.name} ---\n{txt}")
    return "\n".join(snippets)


def _invoke_colab_engine_subprocess(
    engine: str,
    input_file: Path,
    out_dir: Path,
    *,
    of3_ckpt: Path | None = None,
    of3_runner_yaml: Path | None = None,
    of3_num_model_seeds: int = 1,
    of3_num_samples: int = 2,
    extra_args: list[str] | None = None,
) -> list[Path]:
    """Run Protenix 2.0.0 or OpenFold3 0.5.1 CLI with fail-fast on 0 outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)

    if engine == "protenix":
        # Avoid Ninja C++ CUDA JIT compilation crash in protenix/model/triangular/layers.py
        env["LAYERNORM_TYPE"] = "torch"
        cmd = [
            "protenix",
            "pred",
            "--input",
            str(input_file),
            "--out_dir",
            str(out_dir),
            "--model_name",
            "protenix_base_20250630_v1.0.0",
            "--use_template",
            "false",
            "--use_tfg_guidance",
            "false",
            "--sample",
            "1",
            "--use_seeds_in_json",
            "true",
        ]
    elif engine == "openfold3":
        if input_file.suffix != ".json":
            msg = f"OpenFold3 0.5.1 requires a .json query file, got: {input_file}"
            raise ValueError(msg)
        cmd = [
            "run_openfold",
            "predict",
            "--query_json",
            str(input_file),
            "--output_dir",
            str(out_dir),
            "--use_msa_server",
            "false",
            "--use_templates",
            "false",
            "--num_diffusion_samples",
            str(of3_num_samples),
            "--num_model_seeds",
            str(of3_num_model_seeds),
        ]
        if of3_runner_yaml is not None:
            cmd.extend(["--runner_yaml", str(of3_runner_yaml)])
        if of3_ckpt is not None:
            cmd.extend(["--inference_ckpt_path", str(of3_ckpt)])
    else:
        msg = f"Unknown engine: {engine}"
        raise ValueError(msg)

    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    outputs = sorted(
        p
        for p in list(out_dir.rglob("*.cif")) + list(out_dir.rglob("*.pdb"))
        if "template" not in p.parts
    )
    if proc.returncode != 0 or not outputs:
        err_logs = _dump_of3_error_logs(out_dir) if engine == "openfold3" else ""
        msg = (
            f"{engine} failed or produced 0 outputs on {input_file.name} "
            f"(rc={proc.returncode}, n_outputs={len(outputs)}).\n"
            f"STDERR tail:\n{proc.stderr[-1000:]}\n"
            f"STDOUT tail:\n{proc.stdout[-800:]}\n"
            f"{err_logs}"
        )
        raise RuntimeError(msg)
    return outputs


def _make_dryrun_predicted_pose(
    target: dict[str, Any],
    repo_root: Path,
    *,
    invert_9rm7_chiral: bool = False,
    seed_offset: int = 0,
) -> tuple[gemmi.Structure, Chem.Mol]:
    """Build deterministic dry-run predicted (structure, ligand) in a shifted arbitrary frame."""
    rec_pdb = repo_root / "data" / "holo_library" / "receptors_154" / "7H2O.pdb"
    st = gemmi.read_structure(str(rec_pdb))
    aligned_sdf = (
        repo_root / "data" / "holo_library" / "aligned_s1_ligands" / f"{target['target_id']}.sdf"
    )
    mol = Chem.MolFromMolFile(str(aligned_sdf), removeHs=True)
    if mol is None:
        msg = f"Missing aligned SDF {aligned_sdf}"
        raise FileNotFoundError(msg)

    # Deliberately test IN-FRAME chiral inversion rebuild on 9RM7: embed (R) enantiomer
    if invert_9rm7_chiral and target["pdb_id"] == "9RM7":
        r_smi = target["smiles_neutral"].replace("[C@H]", "[C@@H]")
        r_mol = Chem.AddHs(Chem.MolFromSmiles(r_smi))
        ref_heavy = Chem.MolFromSmiles(target["smiles_neutral"])
        match = mol.GetSubstructMatch(ref_heavy)
        conf_src = mol.GetConformer()
        cmap = {
            i: conf_src.GetAtomPosition(match[i])
            for i in range(ref_heavy.GetNumHeavyAtoms())
            if i != 4
        }
        p = AllChem.ETKDGv3()
        p.randomSeed = 77 + seed_offset
        p.SetCoordMap(cmap)
        if AllChem.EmbedMolecule(r_mol, p) >= 0:
            idxs = sorted(cmap.keys())
            c_r = r_mol.GetConformer()
            p_m = np.array(
                [
                    [c_r.GetAtomPosition(i).x, c_r.GetAtomPosition(i).y, c_r.GetAtomPosition(i).z]
                    for i in idxs
                ]
            )
            q_r = np.array([[cmap[i].x, cmap[i].y, cmap[i].z] for i in idxs])
            rm, tv, _ = kabsch_superpose(p_m, q_r)
            for i in range(r_mol.GetNumAtoms()):
                pos = c_r.GetAtomPosition(i)
                xyz = np.array([pos.x, pos.y, pos.z]) @ rm.T + tv
                c_r.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
            mol = Chem.RemoveAllHs(r_mol)

    # Apply a deterministic rigid-body frame shift (+35 A) to prove chiral rebuild works IN-FRAME
    shift = np.array([35.0 + 0.5 * seed_offset, -18.0, 22.0], dtype=np.float64)
    for ch in st[0]:
        for res in ch:
            for atom in res:
                atom.pos = gemmi.Position(
                    atom.pos.x + shift[0], atom.pos.y + shift[1], atom.pos.z + shift[2]
                )
    conf_m = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        pos = conf_m.GetAtomPosition(i)
        conf_m.SetAtomPosition(i, Point3D(pos.x + shift[0], pos.y + shift[1], pos.z + shift[2]))
    return st, mol


def _raw_cofold_telemetry(
    pred_st: gemmi.Structure, pred_mol: Chem.Mol, construct: str = "195aa"
) -> tuple[float, float]:
    """Return (d_cat_A, min_tail_to_s1_A) for Gate B0-B raw co-fold hygiene assertions."""
    pred_map = map_predicted_chain_residues_0based(pred_st, construct=construct)
    lig_xyz = get_heavy_coords(pred_mol)
    cat_pts = []
    for k in (("B", 51), ("B", 75), ("B", 129), ("B", 135)):
        if k in pred_map:
            ca = pred_map[k].find_atom("CA", "*")
            if ca is not None:
                cat_pts.append([ca.pos.x, ca.pos.y, ca.pos.z])
    cat_center = np.mean(cat_pts, axis=0)
    d_cat = float(np.min(np.linalg.norm(lig_xyz - cat_center[None, :], axis=-1)))

    if construct == "195aa":
        return d_cat, 99.0

    polys = sorted(
        [ch for ch in pred_st[0] if len(ch.get_polymer()) >= 25], key=lambda c: len(c.get_polymer())
    )
    tail_pts = []
    for res in (
        list(polys[0].get_polymer())[:6]
        + list(polys[-1].get_polymer())[:6]
        + list(polys[-1].get_polymer())[162:]
    ):
        for a in res.first_conformer():
            if a.element.name != "H":
                tail_pts.append([a.pos.x, a.pos.y, a.pos.z])
    s1_pts = []
    for k in (("B", 129), ("B", 135), ("B", 161)):
        if k in pred_map:
            for a in pred_map[k].first_conformer():
                if a.element.name != "H":
                    s1_pts.append([a.pos.x, a.pos.y, a.pos.z])
    if not tail_pts or not s1_pts:
        return d_cat, 99.0
    min_tail = float(
        np.min(
            np.linalg.norm(
                np.asarray(tail_pts)[:, None, :] - np.asarray(s1_pts)[None, :, :], axis=-1
            )
        )
    )
    return d_cat, min_tail


def select_best_pose_consensus(
    pose_entries: list[tuple[dict[str, Any], Chem.Mol]],
) -> tuple[dict[str, Any], Chem.Mol]:
    """Leak-free consensus + steric/energy pose selector (NEVER uses ground-truth RMSD)."""
    valid = [
        (rec, mol)
        for rec, mol in pose_entries
        if rec["pb27_pass"] and rec["n_chiral_inversions_final"] == 0
    ]
    pool = valid if valid else pose_entries
    centroids = np.array([get_heavy_coords(mol).mean(axis=0) for _, mol in pool], dtype=np.float64)
    dmat = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)

    best_idx = 0
    best_key: tuple[float, float, float, float] = (-1e9, -1e9, -1e9, -1e9)
    for i, (rec, _) in enumerate(pool):
        n_neighbors_2a = float(np.sum(dmat[i] <= 2.0))
        mean_d = float(np.mean(dmat[i]))
        vdw_eff = float(rec.get("min_vdw_effective", rec.get("min_vdw_post_graft", 0.0)))
        d_e = float(rec.get("relax_energy_delta", 0.0))
        key = (n_neighbors_2a, -mean_d, min(vdw_eff, 1.0), -d_e)
        if key > best_key:
            best_key = key
            best_idx = i
    return pool[best_idx]


def process_single_cofold_pose(
    *,
    target_id: str,
    pdb_id: str | None,
    comp_id: str | None,
    construct_group: str,
    smiles: str,
    engine: str,
    pose_tag: str,
    pred_st: gemmi.Structure,
    pred_mol: Chem.Mol,
    work_dir: Path,
    repo_root: Path,
    forbidden_pdbs: set[str] | None = None,
    score_against_gt: bool = False,
) -> tuple[dict[str, Any], Chem.Mol, dict[str, Any], tuple[float, float], int]:
    """Full per-pose pipeline: telemetry -> E5 -> in-frame chiral rebuild -> graft -> soak relax."""
    rec154_dir = repo_root / "data" / "holo_library" / "receptors_154"
    soak_dir = repo_root / "data" / "holo_library" / "receptors_soak_ph48"
    rank154_csv = repo_root / "data" / "holo_library" / "p4322_154_lddt_lp_rank.csv"
    rec_7h2o = rec154_dir / "7H2O.pdb"

    d_cat, min_tail = _raw_cofold_telemetry(pred_st, pred_mol, construct="195aa")
    e5_metrics = compute_e5_fold_closure_metrics(pred_st, rec_7h2o, construct="195aa")
    e5_metrics["target_id"] = target_id
    e5_metrics["engine"] = engine
    e5_metrics["pose_tag"] = pose_tag
    e5_metrics["construct_group"] = construct_group

    # In-frame chiral rebuild against pred_st's OWN polymer heavy atoms (never 7H2O frame!)
    pred_poly_xyz, pred_poly_rvdw = extract_structure_polymer_heavy_atoms(pred_st)
    mol_chiral_ok, was_rebuilt, n_inv = check_and_rebuild_3d_chirality(
        pred_mol,
        smiles,
        guide_rec_xyz=pred_poly_xyz,
        guide_rec_rvdw=pred_poly_rvdw,
        num_confs=20,
    )

    # Graft onto Policy (f) 5-state panel + 154-pool steric fallback
    sel_pdb, grafted_mol, min_vdw, used_fallback = select_receptor_with_154pool_fallback(
        pred_st,
        mol_chiral_ok,
        construct="195aa",
        rec154_dir=rec154_dir,
        rank154_csv=rank154_csv,
        forbidden_pdbs=forbidden_pdbs,
    )
    sel_rec_path = rec154_dir / f"{sel_pdb}.pdb"
    soak_path = soak_dir / f"{sel_pdb}.pdb"

    # Receptor-aware soak relaxation (Chains A, B, D..I, W frozen MMFF94s + 5-inv rollback)
    final_mol, relax_tel = transactional_relax_with_5_invariants(
        grafted_mol,
        rec_track_a_pdb=sel_rec_path,
        soak_pdb=soak_path,
        out_dir=work_dir / "relax_stage" / target_id,
        tag=pose_tag,
        ref_smiles=smiles,
    )

    pose_pdb = work_dir / "all_pose_pdbs" / target_id / f"{pose_tag}.pdb"
    write_track_a_flavor4_pdb(sel_rec_path, final_mol, pose_pdb)
    pb_ok, pb_n, pb_failed = run_posebusters_27_redock(pose_pdb, sel_rec_path, ref_smiles=smiles)

    bisy, pli, lp = float("nan"), float("nan"), float("nan")
    n_exc = 0
    if score_against_gt and pdb_id and comp_id:
        try:
            raw_cif = (
                repo_root
                / "data"
                / "raw"
                / "openbind1_inputs"
                / "files"
                / f"pdb_0000{pdb_id.lower()}.cif.gz"
            )
            ref_st = _load_structure(raw_cif)
            ref_mol, _ = extract_ligand_mol_from_structure(ref_st, comp_id, smiles)
            pred_rec_st = _load_structure(sel_rec_path)
            bisy, pli = compute_bisy_rmsd_and_lddt_pli(
                ref_st, ref_mol, pred_rec_st, final_mol, bs_radius=4.0, add_mdl_contacts=True
            )
            lp = compute_lddt_lp(
                ref_st,
                pred_rec_st,
                ref_mol=ref_mol,
                bs_radius=4.0,
                symmetric_swaps=True,
                penalize_missing=True,
                pocket_mode="p2p",
            )
        except Exception:
            n_exc = 1

    rec_out: dict[str, Any] = {
        "target_id": target_id,
        "engine": engine,
        "pose_tag": pose_tag,
        "construct_group": construct_group,
        "selected_receptor_pdb": sel_pdb,
        "used_154pool_fallback": used_fallback,
        "min_vdw_post_graft": round(min_vdw, 4),
        "min_vdw_effective": relax_tel["min_vdw_effective"],
        "chiral_rebuilt": was_rebuilt,
        "n_chiral_inversions_final": n_inv,
        "pb27_pass": pb_ok,
        "pb27_n_pass": pb_n,
        "pb27_failed": pb_failed,
        "max_bond_stretch_A": relax_tel["max_bond_stretch_A"],
        "candidate_max_bond_stretch_A": relax_tel["candidate_max_bond_stretch_A"],
        "relax_engine": relax_tel["engine"],
        "relax_accepted": relax_tel["accepted"],
        "relax_rolled_back": relax_tel["rolled_back"],
        "relax_energy_delta": relax_tel["energy_delta"],
        "max_receptor_drift_A": relax_tel["soak_field"]["max_receptor_drift_A"],
        "pose_pdb": str(pose_pdb),
    }
    if score_against_gt:
        rec_out["bisy_rmsd"] = round(float(bisy), 4)
        rec_out["lddt_pli"] = round(float(pli), 4)
        rec_out["lddt_lp"] = round(float(lp), 4)

    return rec_out, final_mol, e5_metrics, (d_cat, min_tail), n_exc


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab B0-B (Dual-Engine 5-Target Gate) + E5 + E6")
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("OB1_PHASE_B_DIR", "/tmp/ob1_phase_b_b0b")),
    )
    ap.add_argument("--repo-root", type=Path, default=ROOT)
    ap.add_argument("--of3-ckpt", type=Path, default=None)
    ap.add_argument(
        "--of3-num-model-seeds",
        type=int,
        default=1,
        help="OpenFold3 --num_model_seeds (1 for Batch-0 -> 2 poses/target; 5 for Stage-2 -> 10).",
    )
    ap.add_argument(
        "--of3-num-samples",
        type=int,
        default=2,
        help="OpenFold3 --num_diffusion_samples per seed (default 2).",
    )
    ap.add_argument(
        "--of3-precision",
        type=str,
        choices=("bf16-mixed", "32-true"),
        default="32-true",
        help="OpenFold3 trainer precision in runner.yml.",
    )
    ap.add_argument(
        "--run-engines", action="store_true", help="Invoke live Protenix 2.0.0 & OpenFold3 0.5.1."
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline local plumbing verification across all poses, in-frame chiral rebuild, & E6.",
    )
    ap.add_argument(
        "--dry-run-poses-per-engine",
        type=int,
        default=2,
        help="Mock poses/engine/target in --dry-run (default 2 -> 20 total across 5 targets).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rec154_dir = args.repo_root / "data" / "holo_library" / "receptors_154"

    # Ensure OpenFold3 symlinks exist in any work-dir MSA caches and emit anti-bloat runner.yml
    for cache_name in ("msa_cache_195aa", "msa_cache_214aa"):
        cdir = args.work_dir / cache_name
        if cdir.exists():
            ensure_of3_msa_symlinks(cdir)
    of3_seeds = [101 + 101 * k for k in range(args.of3_num_model_seeds)]
    runner_yaml = write_of3_runner_yaml(
        args.work_dir / "openfold3_inputs" / "runner.yml",
        seeds=of3_seeds,
        precision=args.of3_precision,
    )

    n_protenix_outputs = 0
    n_of3_outputs = 0
    raw_cofold_telemetry: list[tuple[float, float]] = []
    e5_195_rows: list[dict[str, Any]] = []
    all_ingested_poses: list[dict[str, Any]] = []
    exported_rows: list[dict[str, Any]] = []
    n_scorer_v2_exceptions = 0

    for target in BATCH0_P4322_TARGETS:
        tid = target["target_id"]
        pid = target["pdb_id"]
        cid = target["comp_id"]
        smi = target["smiles_neutral"]

        raw_pose_inputs: list[tuple[str, str, gemmi.Structure, Chem.Mol]] = []
        if args.run_engines and not args.dry_run:
            p_in = args.work_dir / "protenix_inputs" / f"{tid}_195aa.json"
            o_in = args.work_dir / "openfold3_inputs" / f"{tid}_195aa.json"
            p_outs = _invoke_colab_engine_subprocess(
                "protenix", p_in, args.work_dir / "protenix_out" / tid
            )
            o_outs = _invoke_colab_engine_subprocess(
                "openfold3",
                o_in,
                args.work_dir / "of3_out" / tid,
                of3_ckpt=args.of3_ckpt,
                of3_runner_yaml=runner_yaml,
                of3_num_model_seeds=args.of3_num_model_seeds,
                of3_num_samples=args.of3_num_samples,
            )
            n_protenix_outputs += len(p_outs)
            n_of3_outputs += len(o_outs)
            for idx, p_path in enumerate(p_outs):
                st = gemmi.read_structure(str(p_path))
                mol, _ = extract_cofold_ligand_mol(st, smi)
                raw_pose_inputs.append(("protenix", f"protenix_{idx:02d}_{p_path.stem}", st, mol))
            for idx, o_path in enumerate(o_outs):
                st = gemmi.read_structure(str(o_path))
                mol, _ = extract_cofold_ligand_mol(st, smi)
                raw_pose_inputs.append(("openfold3", f"of3_{idx:02d}_{o_path.stem}", st, mol))
        else:
            n_pe = args.dry_run_poses_per_engine
            n_protenix_outputs += n_pe
            n_of3_outputs += n_pe
            for idx in range(n_pe):
                st_p, mol_p = _make_dryrun_predicted_pose(
                    target,
                    args.repo_root,
                    invert_9rm7_chiral=(pid == "9RM7" and idx == 0),
                    seed_offset=idx,
                )
                raw_pose_inputs.append(("protenix", f"protenix_s{idx:02d}", st_p, mol_p))
            for idx in range(n_pe):
                st_o, mol_o = _make_dryrun_predicted_pose(
                    target,
                    args.repo_root,
                    invert_9rm7_chiral=(pid == "9RM7" and idx == 0),
                    seed_offset=100 + idx,
                )
                raw_pose_inputs.append(("openfold3", f"of3_s{idx:02d}", st_o, mol_o))

        # Ingest, chiral-rebuild, graft, soak-relax, and score EVERY pose (Protenix + OpenFold3)
        target_pose_entries: list[tuple[dict[str, Any], Chem.Mol]] = []
        for engine, pose_tag, pred_st, pred_mol in raw_pose_inputs:
            rec_out, final_mol, e5_m, tel_pair, n_exc = process_single_cofold_pose(
                target_id=tid,
                pdb_id=pid,
                comp_id=cid,
                construct_group=target["construct_group"],
                smiles=smi,
                engine=engine,
                pose_tag=pose_tag,
                pred_st=pred_st,
                pred_mol=pred_mol,
                work_dir=args.work_dir,
                repo_root=args.repo_root,
                forbidden_pdbs={pid},
                score_against_gt=True,
            )
            n_scorer_v2_exceptions += n_exc
            raw_cofold_telemetry.append(tel_pair)
            e5_195_rows.append(e5_m)
            all_ingested_poses.append(rec_out)
            target_pose_entries.append((rec_out, final_mol))

        # Leak-free consensus selection across all ingested Protenix + OF3 poses
        best_rec, best_mol = select_best_pose_consensus(target_pose_entries)
        sel_rec_path = rec154_dir / f"{best_rec['selected_receptor_pdb']}.pdb"
        export_pdb = args.work_dir / "exported_pdbs" / f"{tid}.pdb"
        write_track_a_flavor4_pdb(sel_rec_path, best_mol, export_pdb)
        best_summary = dict(best_rec)
        best_summary["n_poses_ingested"] = len(target_pose_entries)
        best_summary["export_pdb"] = str(export_pdb)
        exported_rows.append(best_summary)

    # Add-On E5: OF3 checkpoint pocket_sampling tensor audit
    of3_tensor_audit = inspect_of3_checkpoint_pocket_tensors(args.of3_ckpt)

    # Add-On E6: Receptor-aware soak symmetry-wall stress test (7I9M 2.83 A & 7I9K 3.80 A)
    e6_report = run_addon_e6_symwall_stress_test(args.work_dir, repo_root=args.repo_root)

    max_raw_27ca_rmsd = max(r["raw_27ca_pocket_rmsd_A"] for r in e5_195_rows)
    all_ns2b_closed = all(r["ns2b_asp83_closed"] for r in e5_195_rows)
    all_pb27_5 = all(r["pb27_pass"] for r in exported_rows)
    n_chiral_inv = sum(r["n_chiral_inversions_final"] for r in all_ingested_poses)
    max_bond_stretch = max(r["max_bond_stretch_A"] for r in all_ingested_poses)
    max_rec_drift = max(r["max_receptor_drift_A"] for r in all_ingested_poses)
    e6_2_of_2 = bool(e6_report["e6_symwall_soak_2_of_2_pass"])

    elapsed_s = round(time.perf_counter() - t0, 2)
    gate_b0b = {
        "n_protenix_outputs": n_protenix_outputs,
        "n_of3_outputs": n_of3_outputs,
        "n_total_poses_ingested": len(all_ingested_poses),
        "all_poses_ingested": len(all_ingested_poses) == (n_protenix_outputs + n_of3_outputs),
        "max_d_cat_A": round(max(d for d, _ in raw_cofold_telemetry), 4),
        "min_tail_to_s1_A": round(min(t for _, t in raw_cofold_telemetry), 4),
        "max_raw_27ca_pocket_rmsd_195_A": round(max_raw_27ca_rmsd, 4),
        "all_ns2b_asp83_closed_195": all_ns2b_closed,
        "n_exported_pdbs": len(exported_rows),
        "all_pb27_pass_5_of_5": all_pb27_5,
        "n_chiral_inversions": n_chiral_inv,
        "e6_symwall_soak_2_of_2_pass": e6_2_of_2,
        "max_bond_stretch_A": round(max_bond_stretch, 5),
        "max_receptor_drift_A": float(max_rec_drift),
        "n_scorer_v2_exceptions": n_scorer_v2_exceptions,
    }

    payload = {
        "protocol": "PLAN v3.1 Colab B0-B + Add-Ons E5 & E6 (Receptor-Aware Soak MMFF94s)",
        "dry_run": bool(args.dry_run),
        "elapsed_s": elapsed_s,
        "of3_runner_yaml": str(runner_yaml),
        "gate_b0b_checks": gate_b0b,
        "exported_targets": exported_rows,
        "all_ingested_poses": all_ingested_poses,
        "e5_fold_closure_195aa": {
            "wt_p4322_leads": [r for r in e5_195_rows if r["construct_group"] == "WT_P4322_lead"],
            "c143s_r107k_p4322_frags": [
                r for r in e5_195_rows if r["construct_group"] == "C143S_R107K_P4322_frag"
            ],
            "of3_checkpoint_tensor_audit": of3_tensor_audit,
        },
        "e6_symwall_stress_test": e6_report,
    }
    out_json = args.work_dir / "gate_b0b_report.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[Colab B0-B] Completed in {elapsed_s:.2f}s -> {out_json}")
    for row in exported_rows:
        print(
            f"  {row['target_id']} [{row['engine']}/{row['pose_tag']}] "
            f"(ingested={row['n_poses_ingested']}): rec={row['selected_receptor_pdb']} "
            f"(fb={row['used_154pool_fallback']}) chiral_rebuilt={row['chiral_rebuilt']} "
            f"PB27={row['pb27_pass']} BiSy={row['bisy_rmsd']:.3f} "
            f"PLI={row['lddt_pli']:.4f} LP={row['lddt_lp']:.4f}"
        )

    # Enforce ASSERT Gate B0-B invariants
    assert n_protenix_outputs >= 10 and n_of3_outputs >= 10
    assert len(all_ingested_poses) == n_protenix_outputs + n_of3_outputs
    assert all(d_cat <= 11.83 and min_tail >= 6.0 for d_cat, min_tail in raw_cofold_telemetry)
    assert max_raw_27ca_rmsd <= 1.20 and all_ns2b_closed is True
    assert len(exported_rows) == 5 and all_pb27_5 and n_chiral_inv == 0
    assert e6_2_of_2 is True
    assert max_bond_stretch < 0.08 and max_rec_drift == 0.0 and n_scorer_v2_exceptions == 0
    print("[ASSERT Gate B0-B] PASS (100% invariants verified across all ingested poses)")


if __name__ == "__main__":
    main()
