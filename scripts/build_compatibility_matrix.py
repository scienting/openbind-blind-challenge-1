#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""
Stage 1 Experiment M2: Pairwise Cheminformatics & 3D Compatibility Matrix.

Strictly Stage-1 scope: starting-structure mapping, 3D steric/strain/IFP
compatibility calibration, pose-cliff detection on ZIKV-Bench-142 (Crystal-LOO
and True Murcko/Series-LOO), 2-fragment XChem merge flagging (Bucket A5), and
the exact per-ligand Stage-1 starting-structure assignment map for Blind-400.

Outputs (all under data/triage/):
- bench142_compatibility.csv
- blind400_starting_structure_map.csv
- compatibility_matrix_summary.json
- compatibility_pair_telemetry.csv.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scienting.openbind1.scoring import (  # noqa: E402
    _align_residue_pairs,
    compute_bisy_rmsd_and_lddt_pli,
)

# Canonical Stage-1 paths
CATALOG_JSON = REPO_ROOT / "data/holo_library/s1_holo_catalog.json"
MMCIF_CATALOG_CSV = REPO_ROOT / "data/holo_library/mmcif_categorized/CATALOG.csv"
RECEPTOR_7H2O = REPO_ROOT / "data/holo_library/receptors/7H2O.pdb"
RECEPTORS_5STATE_DIR = REPO_ROOT / "data/holo_library/receptors"
RECEPTORS_154_DIR = REPO_ROOT / "data/holo_library/receptors_154"
RANK_154_CSV = REPO_ROOT / "data/holo_library/p4322_154_lddt_lp_rank.csv"
SYMWALL_TRIMMED80_PDB = REPO_ROOT / "data/holo_library/p4322_symmetry_wall_trimmed80.pdb"
SYMWALL_FALLBACK_PDB = REPO_ROOT / "data/holo_library/p4322_symmetry_wall.pdb"
RSCC_PARQUET = REPO_ROOT / "data/processed/ligand_density_quality.parquet"

BENCH_TARGETS_CSV = REPO_ROOT / "data/benchmark_142/targets.csv"
SPLITS_V2_JSON = REPO_ROOT / "data/benchmark_142/benchmark_splits.json"
SPLITS_FALLBACK_JSON = REPO_ROOT / "data/benchmark_142/splits.json"
BLIND_TRIAGE_JSON = REPO_ROOT / "data/triage/blind400_triage.json"

OUT_DIR = REPO_ROOT / "data/triage"
OUT_BENCH_CSV = OUT_DIR / "bench142_compatibility.csv"
OUT_BLIND_CSV = OUT_DIR / "blind400_starting_structure_map.csv"
OUT_SUMMARY_JSON = OUT_DIR / "compatibility_matrix_summary.json"
OUT_PAIR_GZ = OUT_DIR / "compatibility_pair_telemetry.csv.gz"

FIVE_STATE_PDBS = ("7H2O", "7IA8", "7ZLC", "7H26", "7I9O")
COMPACT_F2B_PDBS = ("7H2O", "7H26", "7IA8")
TIER_ORDER = (
    "T1_high_cov_lead",
    "T2_mid_cov_lead",
    "T3_novel_lead",
    "F1_crystal_analog_frag",
    "F2a_frag_analog",
    "F2b_ambiguous_frag",
)

# S1-overlap gate thresholds (7H2O canonical bs4 frame)
S1_D129_MAX_A = 7.5
S1_Y161_MAX_A = 6.0
BS_RADIUS_A = 4.0
POCKET_CROP_RADIUS_A = 14.5

# Standard Bondi/RDKit VdW radii for PoseBusters-aligned min_vdw_ratio
PTABLE = Chem.GetPeriodicTable()
ELEM_RVDW: dict[str, float] = {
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
    "SE": 1.90,
    "SI": 2.10,
}

# Worker global state (populated once per process)
_G: dict[str, Any] = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def kabsch_superpose(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute rigid-body (R, t) minimizing ||(P @ R.T + t) - Q||_F."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    H = (P - cP).T @ (Q - cQ)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = cQ - R @ cP
    diff = (P @ R.T + t) - Q
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return R, t, rmsd


def get_mol_heavy_coords(mol: Chem.Mol, conf_id: int = -1) -> np.ndarray:
    conf = mol.GetConformer(conf_id)
    return np.asarray(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        ],
        dtype=np.float64,
    )


def get_mol_rvdw(mol_heavy: Chem.Mol) -> np.ndarray:
    out = np.empty(mol_heavy.GetNumAtoms(), dtype=np.float64)
    for i, a in enumerate(mol_heavy.GetAtoms()):
        sym = a.GetSymbol().upper()
        out[i] = ELEM_RVDW.get(sym, float(PTABLE.GetRvdw(a.GetAtomicNum())))
    return out


def extract_receptor_heavy_atoms(
    pdb_path: Path,
    crop_center: np.ndarray | None = None,
    crop_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, 3) heavy-atom coords and (N,) VdW radii from a standardized receptor PDB."""
    coords: list[list[float]] = []
    rvdw: list[float] = []
    with pdb_path.open("r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            elem = line[76:78].strip().upper()
            if not elem:
                elem = "".join(c for c in atom_name if c.isalpha())[:1].upper()
            if elem in ("H", "D"):
                continue
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            coords.append(xyz)
            rvdw.append(ELEM_RVDW.get(elem, 1.70))
    arr_xyz = np.asarray(coords, dtype=np.float64)
    arr_r = np.asarray(rvdw, dtype=np.float64)
    if crop_center is not None and crop_radius is not None and len(arr_xyz) > 0:
        d = np.linalg.norm(arr_xyz - crop_center[None, :], axis=1)
        mask = d <= crop_radius
        return arr_xyz[mask], arr_r[mask]
    return arr_xyz, arr_r


def parse_s1_ifp_anchors(pdb_path: Path) -> dict[str, np.ndarray]:
    """Extract exact S1-IFP receptor anchor coordinates in the canonical 7H2O frame."""
    d129_od: list[list[float]] = []
    y161_ring: list[list[float]] = []
    y161_all: list[list[float]] = []
    s135_all: list[list[float]] = []
    s135_og: list[list[float]] = []
    g151_153_all: list[list[float]] = []
    g151_153_polar: list[list[float]] = []
    d83_od: list[list[float]] = []
    d83_all: list[list[float]] = []

    with pdb_path.open("r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            chain = line[21].strip()
            resn = line[17:20].strip()
            resi = int(line[22:26].strip())
            atom = line[12:16].strip()
            elem = line[76:78].strip().upper()
            if elem in ("H", "D") or atom.startswith("H"):
                continue
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if chain == "B":
                if resn == "ASP" and resi == 129 and atom in ("OD1", "OD2"):
                    d129_od.append(xyz)
                elif resn == "TYR" and resi == 161:
                    y161_all.append(xyz)
                    if atom in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"):
                        y161_ring.append(xyz)
                elif resn == "SER" and resi == 135:
                    s135_all.append(xyz)
                    if atom == "OG":
                        s135_og.append(xyz)
                elif resn == "GLY" and resi in (151, 153):
                    g151_153_all.append(xyz)
                    if atom in ("N", "O"):
                        g151_153_polar.append(xyz)
            elif chain == "A" and resn == "ASP" and resi == 83:
                d83_all.append(xyz)
                if atom in ("OD1", "OD2"):
                    d83_od.append(xyz)

    assert len(d129_od) == 2, f"Expected 2 Asp129 OD atoms, got {len(d129_od)}"
    assert len(y161_ring) == 6, f"Expected 6 Tyr161 ring atoms, got {len(y161_ring)}"
    assert len(s135_og) == 1, f"Expected 1 Ser135 OG atom, got {len(s135_og)}"
    assert len(g151_153_polar) == 4, f"Expected 4 Gly151/153 N/O atoms, got {len(g151_153_polar)}"
    assert len(d83_od) == 2, f"Expected 2 Asp83 OD atoms, got {len(d83_od)}"

    y161_ring_arr = np.asarray(y161_ring, dtype=np.float64)
    y161_cent = y161_ring_arr.mean(axis=0)
    _, _, vt = np.linalg.svd(y161_ring_arr - y161_cent)
    y161_norm = vt[-1]
    y161_norm = y161_norm / max(float(np.linalg.norm(y161_norm)), 1e-8)

    pocket_center = np.mean(
        np.vstack([d129_od, y161_ring, s135_og, g151_153_polar, d83_od]),
        axis=0,
    )

    return {
        "d129_od": np.asarray(d129_od, dtype=np.float64),
        "y161_ring": y161_ring_arr,
        "y161_cent": y161_cent,
        "y161_norm": y161_norm,
        "y161_all": np.asarray(y161_all, dtype=np.float64),
        "s135_all": np.asarray(s135_all, dtype=np.float64),
        "s135_og": np.asarray(s135_og, dtype=np.float64),
        "g151_153_all": np.asarray(g151_153_all, dtype=np.float64),
        "g151_153_polar": np.asarray(g151_153_polar, dtype=np.float64),
        "d83_od": np.asarray(d83_od, dtype=np.float64),
        "d83_all": np.asarray(d83_all, dtype=np.float64),
        "pocket_center": pocket_center,
    }


def min_dist(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 999.0
    diff = a[:, None, :] - b[None, :, :]
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


def compute_bs4_superposition_to_7h2o(
    donor_st: gemmi.Structure,
    lig_coords_in_donor_frame: np.ndarray,
    ref_7h2o_st: gemmi.Structure,
    bs_radius: float = BS_RADIUS_A,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """
    Exact OpenStructure SCRMSDScorer(bs_radius=4.0) heavy-atom-contact CA superposition.

    Selects every aligned polymer residue in `donor_st` that has ANY heavy atom within
    `<= bs_radius` (4.0 A) of `lig_coords_in_donor_frame`, then computes the rigid-body
    Kabsch transform (R, t) mapping those donor CA atoms onto the sequence-aligned CA
    atoms of canonical 7H2O.
    """
    pairs = _align_residue_pairs(ref_7h2o_st, donor_st)
    ref_ca: list[list[float]] = []
    src_ca: list[list[float]] = []
    all_ref_ca: list[list[float]] = []
    all_src_ca: list[list[float]] = []

    for rr, dr in pairs:
        if "CA" not in rr or "CA" not in dr:
            continue
        r_ca_p = rr["CA"][0].pos
        d_ca_p = dr["CA"][0].pos
        all_ref_ca.append([r_ca_p.x, r_ca_p.y, r_ca_p.z])
        all_src_ca.append([d_ca_p.x, d_ca_p.y, d_ca_p.z])

        d_pts = np.asarray(
            [
                [a.pos.x, a.pos.y, a.pos.z]
                for a in dr.first_conformer()
                if a.element.name not in ("H", "D")
            ],
            dtype=np.float64,
        )
        if len(d_pts) == 0:
            continue
        dmat = np.linalg.norm(d_pts[:, None, :] - lig_coords_in_donor_frame[None, :, :], axis=2)
        if float(np.min(dmat)) <= bs_radius:
            ref_ca.append([r_ca_p.x, r_ca_p.y, r_ca_p.z])
            src_ca.append([d_ca_p.x, d_ca_p.y, d_ca_p.z])

    if len(ref_ca) >= 4:
        R, t, rmsd = kabsch_superpose(
            np.asarray(src_ca, dtype=np.float64),
            np.asarray(ref_ca, dtype=np.float64),
        )
        return R, t, len(ref_ca), rmsd

    R, t, rmsd = kabsch_superpose(
        np.asarray(all_src_ca, dtype=np.float64),
        np.asarray(all_ref_ca, dtype=np.float64),
    )
    return R, t, len(ref_ca), rmsd


def _build_core_aligned_donor_from_cif(
    cif_path: Path,
    ns2b_chain: str | None,
    ns3_chain: str,
    ref_7h2o_st: gemmi.Structure,
) -> gemmi.Structure:
    """
    Build a 2-chain (A=NS2B, B=NS3) gemmi.Structure from a raw mmCIF, transformed
    into the exact 7H2O core-CA frame matching `build_holo_library.py`.
    """
    from build_holo_library import (
        compute_unit_to_7h2o_transform,
        find_protease_units,
        get_ca_pos,
        select_best_altloc_atoms,
    )

    ref_poly_A = [r for r in ref_7h2o_st[0]["A"] if r.entity_type == gemmi.EntityType.Polymer]
    ref_poly_B = [r for r in ref_7h2o_st[0]["B"] if r.entity_type == gemmi.EntityType.Polymer]
    seq_A = gemmi.one_letter_code([r.name for r in ref_poly_A])
    seq_B = gemmi.one_letter_code([r.name for r in ref_poly_B])
    ref_A_ca = {
        i: np.array([p.x, p.y, p.z], dtype=np.float64)
        for i, r in enumerate(ref_poly_A)
        if (p := get_ca_pos(r)) is not None
    }
    ref_B_ca = {
        i: np.array([p.x, p.y, p.z], dtype=np.float64)
        for i, r in enumerate(ref_poly_B)
        if (p := get_ca_pos(r)) is not None
    }

    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    units = find_protease_units(st, seq_A, seq_B)
    chosen = None
    for u in units:
        if u["chB"] == ns3_chain and (ns2b_chain is None or u["chA"] == ns2b_chain):
            chosen = u
            break
    if chosen is None and units:
        chosen = units[0]
    if chosen is None:
        raise ValueError(f"Could not find protease unit ({ns2b_chain}, {ns3_chain}) in {cif_path}")

    R, t, _, _ = compute_unit_to_7h2o_transform(chosen, ref_A_ca, ref_B_ca)

    out_st = gemmi.Structure()
    out_st.name = cif_path.stem
    m = gemmi.Model("1")
    for ch_label, res_map in (("A", chosen["mA"]), ("B", chosen["mB"])):
        ch = gemmi.Chain(ch_label)
        for idx in sorted(res_map.keys()):
            src_r = res_map[idx]
            nr = gemmi.Residue()
            nr.name = src_r.name
            nr.seqid = gemmi.SeqId(str(idx + 1))
            nr.entity_type = gemmi.EntityType.Polymer
            for a in select_best_altloc_atoms(src_r, heavy_only=True):
                na = gemmi.Atom()
                na.name = a.name
                na.element = a.element
                na.occ = 1.0
                na.b_iso = a.b_iso
                xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) @ R.T + t
                na.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                nr.add_atom(na)
            ch.add_residue(nr)
        m.add_chain(ch)
    out_st.add_model(m)
    out_st.add_entity_types()
    return out_st


def load_all_templates_bs4(
    receptors_154_dir: Path | None,
    ref_7h2o_st: gemmi.Structure,
    pocket_center: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Load all 187 clean S1 templates, attach RSCC from ligand_density_quality.parquet,
    and transform every template ligand into the exact OpenStructure <4.0 A heavy-atom-contact
    CA frame of 7H2O.
    """
    with CATALOG_JSON.open("r") as f:
        cat = json.load(f)

    rscc_df = pd.read_parquet(RSCC_PARQUET)
    rscc_map: dict[tuple[str, str], float] = {}
    for _, r in rscc_df.iterrows():
        val = r["rscc"]
        if pd.notna(val):
            k = (str(r["pdb_id"]).upper(), str(r["comp_id"]).upper())
            if k not in rscc_map or float(val) > rscc_map[k]:
                rscc_map[k] = float(val)

    mmcif_df = pd.read_csv(MMCIF_CATALOG_CSV)
    cif_map: dict[str, Path] = {
        str(r["pdb_id"]).upper(): REPO_ROOT / str(r["raw_path"]) for _, r in mmcif_df.iterrows()
    }

    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    templates: list[dict[str, Any]] = []

    for e in cat["entries"]:
        entry_id = e["entry_id"]
        pdb_id = e["pdb_id"].upper()
        comp_id = e["comp_id"].upper()
        sdf_path = REPO_ROOT / e["sdf_path"]
        mol = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)[0]
        if mol is None or mol.GetNumConformers() == 0:
            raise ValueError(f"Failed to load template SDF: {sdf_path}")
        mol = Chem.RemoveAllHs(mol)
        coords_core = get_mol_heavy_coords(mol)

        # Obtain co-framed donor structure in core-CA frame
        donor_pdb = receptors_154_dir / f"{pdb_id}.pdb" if receptors_154_dir is not None else None
        donor_st: gemmi.Structure | None = None
        if donor_pdb is not None and donor_pdb.exists():
            cand_st = gemmi.read_structure(str(donor_pdb))
            d_xyz, _ = extract_receptor_heavy_atoms(donor_pdb, pocket_center, POCKET_CROP_RADIUS_A)
            if min_dist(coords_core, d_xyz) <= 4.5:
                donor_st = cand_st
        if donor_st is None:
            cif_path = cif_map[pdb_id]
            donor_st = _build_core_aligned_donor_from_cif(
                cif_path, e.get("ns2b_chain"), e["ns3_chain"], ref_7h2o_st
            )

        # Exact OpenStructure <4.0 A heavy-atom-contact CA superposition into 7H2O frame
        R_bs4, t_bs4, n_bs4_res, bs4_ca_rmsd = compute_bs4_superposition_to_7h2o(
            donor_st, coords_core, ref_7h2o_st, bs_radius=BS_RADIUS_A
        )
        coords_bs4 = coords_core @ R_bs4.T + t_bs4
        lig_shift_rmsd = float(np.sqrt(np.mean(np.sum((coords_bs4 - coords_core) ** 2, axis=1))))

        # Store cropped donor heavy atoms in the bs4 7H2O frame (for exact donor_min_vdw_ratio)
        donor_pts: list[list[float]] = []
        donor_rvdw: list[float] = []
        for ch in donor_st[0]:
            for r in ch:
                for a in r.first_conformer():
                    el = a.element.name.upper()
                    if el in ("H", "D"):
                        continue
                    xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) @ R_bs4.T + t_bs4
                    if float(np.linalg.norm(xyz - pocket_center)) <= POCKET_CROP_RADIUS_A:
                        donor_pts.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
                        donor_rvdw.append(ELEM_RVDW.get(el, 1.70))

        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(
                i,
                Point3D(float(coords_bs4[i, 0]), float(coords_bs4[i, 1]), float(coords_bs4[i, 2])),
            )

        ik14 = Chem.MolToInchiKey(mol)[:14]
        murcko = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        fp = morgan_gen.GetFingerprint(mol)
        rscc = rscc_map.get((pdb_id, comp_id), 0.75)

        templates.append(
            {
                "entry_id": entry_id,
                "pdb_id": pdb_id,
                "comp_id": comp_id,
                "space_group": e["space_group"],
                "is_p4322": e["space_group"] == "P 43 2 2",
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "rscc": float(rscc),
                "ik14": ik14,
                "murcko": murcko,
                "mol_bytes": mol.ToBinary(),
                "coords_bs4": coords_bs4,
                "bs4_n_contact_res": n_bs4_res,
                "bs4_ca_rmsd_A": round(float(bs4_ca_rmsd), 4),
                "bs4_lig_shift_rmsd_A": round(float(lig_shift_rmsd), 4),
                "donor_xyz_bs4": np.asarray(donor_pts, dtype=np.float64),
                "donor_rvdw": np.asarray(donor_rvdw, dtype=np.float64),
                "fp_onbits": list(fp.GetOnBits()),
            }
        )

    assert len(templates) == 187, f"Expected 187 clean S1 templates, got {len(templates)}"
    return templates


_EZ_E = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
_EZ_Z = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)


def get_expected_stereo(mol: Chem.Mol) -> tuple[dict[int, str], dict[tuple[int, int], str]]:
    """Extract defined tetrahedral CIP centers and E/Z double-bond stereochemistry."""
    m = Chem.RemoveAllHs(Chem.Mol(mol))
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    cip = {
        idx: label
        for idx, label in Chem.FindMolChiralCenters(
            m, includeUnassigned=False, useLegacyImplementation=False
        )
        if label in ("R", "S", "r", "s")
    }
    ez: dict[tuple[int, int], str] = {}
    for b in m.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            st = b.GetStereo()
            if st in _EZ_E or st in _EZ_Z:
                a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                key = (min(a1, a2), max(a1, a2))
                ez[key] = "E" if st in _EZ_E else "Z"
    return cip, ez


def check_3d_stereo(
    mol_3d: Chem.Mol,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    conf_id: int = -1,
) -> tuple[bool, list[int]]:
    """Verify 3D CIP chirality (non-legacy) and E/Z parity; return (valid, inverted_atoms)."""
    m = Chem.Mol(mol_3d)
    if conf_id >= 0:
        c = Chem.Conformer(mol_3d.GetConformer(conf_id))
        m.RemoveAllConformers()
        m.AddConformer(c, assignId=True)
    m = Chem.RemoveAllHs(m)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    found_cip = dict(
        Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
    )
    bad_atoms: list[int] = [idx for idx, exp in expected_cip.items() if found_cip.get(idx) != exp]

    ez_ok = True
    if expected_ez:
        for b in m.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                key = (min(a1, a2), max(a1, a2))
                if key in expected_ez:
                    st = b.GetStereo()
                    got = "E" if st in _EZ_E else ("Z" if st in _EZ_Z else "NONE")
                    if got != expected_ez[key]:
                        ez_ok = False
    return (len(bad_atoms) == 0 and ez_ok), bad_atoms


def compute_unconstrained_mmff_min(mol_q: Chem.Mol) -> tuple[float, Chem.Mol | None]:
    """Compute unconstrained local MMFF94s minimum energy and best conformer (10 ETKDGv3 seeds)."""
    mol_h = Chem.AddHs(Chem.Mol(mol_q))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=10, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=10, params=params))
    if not cids:
        return 0.0, None

    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    best_e = float("inf")
    best_cid = cids[0]
    if props is not None:
        for cid in cids:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
            if ff is None:
                continue
            ff.Minimize(maxIts=300)
            e = float(ff.CalcEnergy())
            if e < best_e:
                best_e = e
                best_cid = cid
    else:
        for cid in cids:
            ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if ff is None:
                continue
            ff.Minimize(maxIts=300)
            e = float(ff.CalcEnergy())
            if e < best_e:
                best_e = e
                best_cid = cid

    if not math.isfinite(best_e):
        best_e = 0.0

    # Keep all embedded unconstrained conformers (lowest-energy first) for fast fallback
    ordered_cids = [best_cid] + [cid for cid in cids if cid != best_cid]
    out_mol = Chem.Mol(mol_h)
    out_mol.RemoveAllConformers()
    for cid in ordered_cids:
        out_mol.AddConformer(Chem.Conformer(mol_h.GetConformer(cid)), assignId=True)
    return best_e, out_mol


def compute_min_vdw_ratio(
    lig_xyz: np.ndarray,
    lig_rvdw: np.ndarray,
    rec_xyz: np.ndarray,
    rec_rvdw: np.ndarray,
) -> float:
    if len(lig_xyz) == 0 or len(rec_xyz) == 0:
        return 9.99
    diff = lig_xyz[:, None, :] - rec_xyz[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    rsum = lig_rvdw[:, None] + rec_rvdw[None, :]
    return float(np.min(dmat / rsum))


def _align_conf_to_coordmap(
    mol_h: Chem.Mol,
    coord_map: dict[int, np.ndarray],
    conf_id: int = -1,
) -> None:
    """Rigid-body Kabsch align one conformer of mol_h onto coord_map."""
    q_idxs = sorted(coord_map.keys())
    if len(q_idxs) < 3:
        return
    conf = mol_h.GetConformer(conf_id)
    P = np.asarray(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in q_idxs
        ],
        dtype=np.float64,
    )
    Q = np.asarray([coord_map[i] for i in q_idxs], dtype=np.float64)
    R, t, _ = kabsch_superpose(P, Q)
    for i in range(mol_h.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz = np.array([p.x, p.y, p.z], dtype=np.float64) @ R.T + t
        conf.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))


def _tethered_mmff_relax_and_strain(
    mol_h: Chem.Mol,
    coord_map: dict[int, np.ndarray],
    e_unconstrained: float,
    snap_core: bool = False,
) -> float:
    """Apply tethered MMFF94s minimization keeping coord_map pinned, then compute strain."""
    conf = mol_h.GetConformer()
    if snap_core:
        for q_idx, xyz in coord_map.items():
            conf.SetAtomPosition(q_idx, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))

    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if props is not None:
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
        if ff is not None:
            for q_idx in coord_map:
                ff.MMFFAddPositionConstraint(q_idx, maxDispl=0.15, forceConstant=50.0)
            ff.Minimize(maxIts=200)
        ff_free = AllChem.MMFFGetMoleculeForceField(mol_h, props)
        e_pose = float(ff_free.CalcEnergy()) if ff_free is not None else e_unconstrained
    else:
        ff = AllChem.UFFGetMoleculeForceField(mol_h)
        if ff is not None:
            for q_idx in coord_map:
                ff.UFFAddPositionConstraint(q_idx, maxDispl=0.15, forceConstant=50.0)
            ff.Minimize(maxIts=200)
        ff_free = AllChem.UFFGetMoleculeForceField(mol_h)
        e_pose = float(ff_free.CalcEnergy()) if ff_free is not None else e_unconstrained

    return max(0.0, float(e_pose - e_unconstrained))


def place_ligand_constrained(
    mol_q: Chem.Mol,
    lig_rvdw: np.ndarray,
    coord_map: dict[int, np.ndarray],
    e_unconstrained: float,
    unconstrained_mol_h: Chem.Mol | None,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    guide_rec_xyz: np.ndarray,
    guide_rec_rvdw: np.ndarray,
    symwall_xyz: np.ndarray,
) -> tuple[Chem.Mol, np.ndarray, float, str, bool, bool]:
    """
    Place query ligand onto coord_map via multi-conformer constrained ETKDGv3 + Kabsch
    + steric rotamer selection + tethered MMFF94s, with opposite-hand chiral unpinning (RT-7).
    """
    n_heavy = mol_q.GetNumHeavyAtoms()
    n_confs = 1 if len(coord_map) >= n_heavy else 3

    def _run_attempt(cmap: dict[int, np.ndarray]) -> tuple[Chem.Mol, float, str, bool, list[int]]:
        rd_cmap = {
            q_idx: Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            for q_idx, xyz in cmap.items()
        }
        mol_h = Chem.AddHs(Chem.Mol(mol_q))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useSmallRingTorsions = True
        params.ignoreSmoothingFailures = True
        params.maxIterations = 15
        params.numThreads = 1
        params.SetCoordMap(rd_cmap)
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
        mode = "coordmap"

        if cids:
            # Pick best non-clashing stereo-valid conformer across unmapped-tail rotamers
            best_cid = cids[0]
            best_rank: tuple[int, float, float] | None = None
            for cid in cids:
                _align_conf_to_coordmap(mol_h, cmap, conf_id=cid)
                st_ok, _ = check_3d_stereo(mol_h, expected_cip, expected_ez, conf_id=cid)
                xyz_c = get_mol_heavy_coords(mol_h, conf_id=cid)
                vdw_c = compute_min_vdw_ratio(xyz_c, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
                sym_c = min_dist(xyz_c, symwall_xyz)
                rank = (1 if st_ok else 0, min(vdw_c, 0.90), min(sym_c, 3.0))
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_cid = cid

            chosen_conf = Chem.Conformer(mol_h.GetConformer(best_cid))
            mol_single = Chem.Mol(mol_h)
            mol_single.RemoveAllConformers()
            mol_single.AddConformer(chosen_conf, assignId=True)
            strain = _tethered_mmff_relax_and_strain(
                mol_single, cmap, e_unconstrained, snap_core=False
            )
            st_ok_final, bad_atoms = check_3d_stereo(mol_single, expected_cip, expected_ez)
            return mol_single, strain, mode, st_ok_final, bad_atoms

        # Fast multi-conformer fallback: Kabsch-align all 10 unconstrained conformers onto cmap,
        # pick best (stereo, low MCS-RMSD, non-clashing), then tethered MMFF94s relax
        q_idxs = sorted(cmap.keys())
        Q_ref = np.asarray([cmap[i] for i in q_idxs], dtype=np.float64)
        if unconstrained_mol_h is not None and unconstrained_mol_h.GetNumConformers() > 0:
            cand_mol = Chem.Mol(unconstrained_mol_h)
            best_cid = 0
            best_fb_rank: tuple[int, float, float] | None = None
            for conf in cand_mol.GetConformers():
                cid = conf.GetId()
                _align_conf_to_coordmap(cand_mol, cmap, conf_id=cid)
                P_cur = np.asarray(
                    [
                        [
                            conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z,
                        ]
                        for i in q_idxs
                    ],
                    dtype=np.float64,
                )
                mcs_rmsd = float(np.sqrt(np.mean(np.sum((P_cur - Q_ref) ** 2, axis=1))))
                xyz_c = get_mol_heavy_coords(cand_mol, conf_id=cid)
                vdw_c = compute_min_vdw_ratio(xyz_c, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
                fb_rank = (
                    1 if mcs_rmsd < 1.5 else 0,
                    min(vdw_c, 0.90) - 0.25 * mcs_rmsd,
                    -mcs_rmsd,
                )
                if best_fb_rank is None or fb_rank > best_fb_rank:
                    best_fb_rank = fb_rank
                    best_cid = cid
            chosen_conf = Chem.Conformer(cand_mol.GetConformer(best_cid))
            mol_single = Chem.Mol(cand_mol)
            mol_single.RemoveAllConformers()
            mol_single.AddConformer(chosen_conf, assignId=True)
        else:
            mol_single = Chem.AddHs(Chem.Mol(mol_q))
            _p_fb = AllChem.ETKDGv3()
            _p_fb.randomSeed = 42
            _p_fb.numThreads = 1
            AllChem.EmbedMolecule(mol_single, _p_fb)
            _align_conf_to_coordmap(mol_single, cmap)
        strain = _tethered_mmff_relax_and_strain(mol_single, cmap, e_unconstrained, snap_core=True)
        st_ok_final, bad_atoms = check_3d_stereo(mol_single, expected_cip, expected_ez)
        return mol_single, strain, "tethered_fallback", st_ok_final, bad_atoms

    mol_h, strain, mode, stereo_ok, bad_atoms = _run_attempt(coord_map)
    chiral_unpinned = False

    # Opposite-hand chiral unpinning: unpin inverted chiral center(s) & exocyclic neighbors
    if not stereo_ok and bad_atoms and len(coord_map) > 4:
        unpin_set: set[int] = set()
        for ba in bad_atoms:
            unpin_set.add(ba)
            atom = mol_q.GetAtomWithIdx(ba)
            for nb in atom.GetNeighbors():
                if not nb.IsInRing():
                    unpin_set.add(nb.GetIdx())
        reduced_map = {k: v for k, v in coord_map.items() if k not in unpin_set}
        if len(reduced_map) >= 3:
            mol_h2, strain2, mode2, stereo_ok2, _ = _run_attempt(reduced_map)
            if stereo_ok2 or (not stereo_ok and strain2 < strain):
                mol_h, strain, mode = mol_h2, strain2, f"{mode2}_unpin"
                stereo_ok = stereo_ok2
                chiral_unpinned = True

    mol_heavy = Chem.RemoveAllHs(mol_h)
    coords = get_mol_heavy_coords(mol_heavy)
    return mol_heavy, coords, float(strain), mode, chiral_unpinned, stereo_ok


def compute_s1_ifp(
    mol_heavy: Chem.Mol,
    coords: np.ndarray,
    anchors: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute S1-IFP contacts against Asp129, Tyr161 ring, Ser135, Gly151/153, and Asp83."""
    polar_idx = [i for i, a in enumerate(mol_heavy.GetAtoms()) if a.GetAtomicNum() in (7, 8, 16)]
    polar_xyz = coords[polar_idx] if polar_idx else np.empty((0, 3), dtype=np.float64)

    # 1. Asp129 OD1/OD2
    d_d129_od = min_dist(coords, anchors["d129_od"])
    d_d129_polar = min_dist(polar_xyz, anchors["d129_od"])
    ifp_d129 = bool(d_d129_polar <= 3.8 or d_d129_od <= 3.6)

    # 2. Tyr161 ring stack / contact
    d_y161_ha = min_dist(coords, anchors["y161_all"])
    d_y161_ring = 999.0
    best_angle = 90.0
    ri = mol_heavy.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        if not all(mol_heavy.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            continue
        r_pts = coords[list(ring)]
        r_cent = r_pts.mean(axis=0)
        d_c = float(np.linalg.norm(r_cent - anchors["y161_cent"]))
        if d_c < d_y161_ring:
            d_y161_ring = d_c
            _, _, vt = np.linalg.svd(r_pts - r_cent)
            r_norm = vt[-1]
            r_norm = r_norm / max(float(np.linalg.norm(r_norm)), 1e-8)
            cos_th = min(1.0, abs(float(np.dot(r_norm, anchors["y161_norm"]))))
            best_angle = float(math.degrees(math.acos(cos_th)))
    ifp_y161 = bool((d_y161_ring <= 5.2) or (d_y161_ha <= 4.0))

    # 3. Ser135
    d_s135 = min_dist(coords, anchors["s135_all"])
    d_s135_og = min_dist(coords, anchors["s135_og"])
    ifp_s135 = bool(d_s135 <= 4.0)

    # 4. Gly151 / Gly153 backbone N/O
    d_g151_153 = min_dist(coords, anchors["g151_153_all"])
    d_g151_153_polar = min_dist(polar_xyz, anchors["g151_153_polar"])
    ifp_g151_153 = bool(d_g151_153_polar <= 3.8 or d_g151_153 <= 3.6)

    # 5. NS2B Asp83
    d_d83 = min_dist(coords, anchors["d83_all"])
    d_d83_polar = min_dist(polar_xyz, anchors["d83_od"])
    ifp_d83 = bool(d_d83_polar <= 4.2 or d_d83 <= 3.8)

    ifp_count = int(ifp_d129) + int(ifp_y161) + int(ifp_s135) + int(ifp_g151_153) + int(ifp_d83)

    def _smooth(d: float, opt: float, cut: float) -> float:
        if d <= opt:
            return 1.0
        if d >= cut:
            return 0.0
        return float((cut - d) / (cut - opt))

    s_d129 = max(_smooth(d_d129_polar, 3.0, 5.5), 0.7 * _smooth(d_d129_od, 3.5, 6.0))
    s_y161 = max(_smooth(d_y161_ring, 3.9, 6.0), 0.7 * _smooth(d_y161_ha, 3.4, 5.0))
    s_s135 = _smooth(d_s135, 3.4, 5.0)
    s_g151 = max(_smooth(d_g151_153_polar, 3.1, 4.8), 0.6 * _smooth(d_g151_153, 3.4, 5.0))
    s_d83 = max(_smooth(d_d83_polar, 3.2, 5.2), 0.6 * _smooth(d_d83, 3.5, 5.2))
    ifp_score = float(s_d129 + s_y161 + s_s135 + s_g151 + s_d83)

    return {
        "d_D129_OD_A": round(d_d129_od, 3),
        "d_D129_polar_A": round(d_d129_polar, 3),
        "ifp_D129": ifp_d129,
        "d_Y161_ring_A": round(d_y161_ring, 3),
        "d_Y161_ha_A": round(d_y161_ha, 3),
        "y161_stack_angle_deg": round(best_angle, 1),
        "ifp_Y161": ifp_y161,
        "d_S135_A": round(d_s135, 3),
        "d_S135_OG_A": round(d_s135_og, 3),
        "ifp_S135": ifp_s135,
        "d_G151_G153_A": round(d_g151_153, 3),
        "d_G151_G153_polar_A": round(d_g151_153_polar, 3),
        "ifp_G151_153": ifp_g151_153,
        "d_D83_A": round(d_d83, 3),
        "d_D83_polar_A": round(d_d83_polar, 3),
        "ifp_D83": ifp_d83,
        "s1_ifp_count": ifp_count,
        "s1_ifp_score": round(ifp_score, 4),
    }


def select_quadrant_matched_receptor(
    lig_xyz: np.ndarray,
    lig_rvdw: np.ndarray,
    donor_quadrant: str,
    forbidden_pdbs: set[str],
    rec_pool: list[dict[str, Any]],
) -> tuple[str, str, float, float, bool]:
    """
    Bucket A #1 quadrant-conditioned 154-receptor selection:
    1. Matched quadrant descending LOO-LDDT-LP: first min_vdw >= 0.85, then >= 0.82, then >= 0.80.
    2. Full allowed 154-pool descending LOO-LDDT-LP: first >= 0.85, then >= 0.82, then >= 0.80.
    3. Fallback: receptor maximizing min_vdw_ratio (tie-break LOO-LDDT-LP).
    """
    evals: list[tuple[dict[str, Any], float]] = []
    for rec in rec_pool:
        if rec["pdb_id"] in forbidden_pdbs:
            continue
        ratio = compute_min_vdw_ratio(lig_xyz, lig_rvdw, rec["xyz"], rec["rvdw"])
        evals.append((rec, ratio))

    if not evals:
        return "7H2O", "unknown", 0.0, 0.9854, False

    for matched_only in (True, False):
        for thresh in (0.85, 0.82, 0.80):
            for rec, ratio in evals:
                if matched_only and rec["quadrant"] != donor_quadrant:
                    continue
                if ratio >= thresh:
                    return (
                        rec["pdb_id"],
                        rec["quadrant"],
                        float(ratio),
                        float(rec["loo_lddt_lp"]),
                        bool(rec["quadrant"] == donor_quadrant),
                    )

    best_rec, best_ratio = max(evals, key=lambda x: (x[1], x[0]["loo_lddt_lp"]))
    return (
        best_rec["pdb_id"],
        best_rec["quadrant"],
        float(best_ratio),
        float(best_rec["loo_lddt_lp"]),
        bool(best_rec["quadrant"] == donor_quadrant),
    )


def enumerate_isomorphic_s1_maps(
    mol_q: Chem.Mol,
    tmpl_mol: Chem.Mol,
    tmpl_coords: np.ndarray,
    smarts: str,
    anchors: dict[str, np.ndarray],
    max_maps: int = 12,
) -> list[dict[int, int]]:
    """Enumerate all unique S1-passing isomorphic MCS atom mappings (q_idx -> t_idx)."""
    if not smarts:
        return []
    mcs_q = Chem.MolFromSmarts(smarts)
    if mcs_q is None:
        return []
    q_matches = mol_q.GetSubstructMatches(mcs_q, uniquify=True, maxMatches=16)
    t_matches = tmpl_mol.GetSubstructMatches(mcs_q, uniquify=False, maxMatches=64)
    if not q_matches or not t_matches:
        return []

    seen: set[tuple[tuple[int, int], ...]] = set()
    valid_maps: list[tuple[float, dict[int, int]]] = []

    for tm in t_matches:
        t_pts = tmpl_coords[list(tm)]
        d129 = min_dist(t_pts, anchors["d129_od"])
        dy161 = min_dist(t_pts, anchors["y161_all"])
        if not (d129 <= S1_D129_MAX_A or dy161 <= S1_Y161_MAX_A):
            continue
        s1_closeness = min(d129, dy161)
        for qm in q_matches:
            pairs = tuple(sorted(zip(qm, tm, strict=True)))
            if pairs in seen:
                continue
            seen.add(pairs)
            valid_maps.append((s1_closeness, dict(pairs)))

    valid_maps.sort(key=lambda x: (x[0], tuple(sorted(x[1].items()))))
    return [m for _, m in valid_maps[:max_maps]]


def detect_2frag_merge(
    mol_q: Chem.Mol,
    n_heavy: int,
    primary_entry_id: str,
    primary_pdb_id: str,
    primary_atom_map: dict[int, int],
    primary_coords_bs4: np.ndarray,
    primary_fp: Any,
    all_mcs_records: list[dict[str, Any]],
    tmpl_by_entry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Bucket A5: Multi-fragment 2-hit merge detection for ligands with 0.50 <= mcs_s1_cov < 0.85.
    Checks whether unmapped heavy atoms match a second non-redundant crystal in aligned_s1_ligands/
    with compatible 3D subpocket geometry (combined_2hit_cov >= single_cov + 0.15).
    """
    mapped_1 = set(primary_atom_map.keys())
    single_cov = len(mapped_1) / n_heavy if n_heavy > 0 else 0.0
    default = {
        "is_2frag_merge_candidate": False,
        "second_parent_pdb": "none",
        "second_parent_entry_id": "none",
        "combined_2hit_cov": round(single_cov, 4),
        "merge_newly_covered_atoms": 0,
        "merge_overlap_atoms": 0,
        "merge_3d_bridge_dist_A": 999.0,
    }
    if not (0.50 <= single_cov < 0.85) or len(mapped_1) == 0:
        return default

    p1_xyz_by_q = {q: primary_coords_bs4[t] for q, t in primary_atom_map.items()}
    p1_cent = np.mean(list(p1_xyz_by_q.values()), axis=0)
    p1_all_xyz = np.asarray(list(p1_xyz_by_q.values()), dtype=np.float64)

    best_cand: dict[str, Any] | None = None
    best_key: tuple[float, float, float] | None = None

    for rec in all_mcs_records:
        e2 = rec["entry_id"]
        if e2 == primary_entry_id or rec["pdb_id"] == primary_pdb_id:
            continue
        if rec["mcs_atoms"] < 4 or not rec["smarts"]:
            continue
        t2 = tmpl_by_entry[e2]
        t12_tan = float(DataStructs.TanimotoSimilarity(primary_fp, t2["fp"]))
        if t12_tan >= 0.80:
            continue

        mcs_q2 = Chem.MolFromSmarts(rec["smarts"])
        if mcs_q2 is None:
            continue
        q_matches = mol_q.GetSubstructMatches(mcs_q2, uniquify=True, maxMatches=12)
        t_matches = t2["mol"].GetSubstructMatches(mcs_q2, uniquify=False, maxMatches=32)
        if not q_matches or not t_matches:
            continue

        for qm in q_matches:
            mapped_2 = set(qm)
            newly_covered = mapped_2 - mapped_1
            if len(newly_covered) < 3:
                continue
            combined_cov = len(mapped_1 | mapped_2) / n_heavy
            if combined_cov < single_cov + 0.15:
                continue
            overlap = mapped_1 & mapped_2

            for tm in t_matches:
                map2 = dict(zip(qm, tm, strict=True))
                new_xyz = np.asarray(
                    [t2["coords_bs4"][map2[q]] for q in newly_covered],
                    dtype=np.float64,
                )
                new_cent = new_xyz.mean(axis=0)
                if float(np.linalg.norm(new_cent - p1_cent)) < 2.0:
                    continue

                if overlap:
                    ov_dists = [
                        float(np.linalg.norm(p1_xyz_by_q[q] - t2["coords_bs4"][map2[q]]))
                        for q in overlap
                    ]
                    bridge_d = float(np.mean(ov_dists))
                    if max(ov_dists) > 3.0:
                        continue
                else:
                    d_new_to_p1 = min_dist(new_xyz, p1_all_xyz)
                    if not (1.2 <= d_new_to_p1 <= 5.5):
                        continue
                    bridge_d = d_new_to_p1

                key = (round(combined_cov, 4), float(t2["rscc"]), -bridge_d)
                if best_key is None or key > best_key:
                    best_key = key
                    best_cand = {
                        "is_2frag_merge_candidate": True,
                        "second_parent_pdb": t2["pdb_id"],
                        "second_parent_entry_id": e2,
                        "combined_2hit_cov": round(float(combined_cov), 4),
                        "merge_newly_covered_atoms": len(newly_covered),
                        "merge_overlap_atoms": len(overlap),
                        "merge_3d_bridge_dist_A": round(float(bridge_d), 3),
                    }

    return best_cand if best_cand is not None else default


def assign_tier_6(
    n_heavy: int,
    mcs_s1_cov: float,
    tan_s1: float,
    tmpl_cov: float,
    d_d129_a: float,
) -> str:
    """Exact 6-tier Stage-1 partition including bidirectional F2a vs F2b split."""
    if n_heavy > 16:
        if mcs_s1_cov >= 0.75 and tan_s1 >= 0.45:
            return "T1_high_cov_lead"
        if mcs_s1_cov >= 0.50 or tan_s1 >= 0.35:
            return "T2_mid_cov_lead"
        return "T3_novel_lead"
    if mcs_s1_cov >= 0.75 and tan_s1 >= 0.45:
        return "F1_crystal_analog_frag"
    if mcs_s1_cov >= 0.80 and tmpl_cov >= 0.70 and d_d129_a <= 6.0:
        return "F2a_frag_analog"
    return "F2b_ambiguous_frag"


def compute_compat_and_cliff_scores(
    mcs_cov: float,
    tan: float,
    rscc: float,
    mmff_strain: float,
    best_vdw: float,
    sym_wall_dist: float,
    s1_ifp_score: float,
    d_d129: float,
    stereo_valid: bool,
) -> tuple[float, float]:
    """
    Zero-fit physical compatibility score (higher = better pose) and pose-cliff risk score
    (higher = higher probability of BiSyRMSD >= 1.5 A).
    """
    strain_pen = min(mmff_strain, 40.0) / 10.0
    clash_pen = max(0.0, 0.85 - best_vdw) * 12.0
    sym_pen = max(0.0, 2.4 - sym_wall_dist) * 3.0
    rim_pen = max(0.0, d_d129 - 6.0) * 0.45
    stereo_pen = 0.0 if stereo_valid else 3.0
    ifp_bonus = 0.35 * s1_ifp_score

    compat_score = (
        3.0 * mcs_cov
        + 1.0 * tan
        + 0.3 * rscc
        + ifp_bonus
        - strain_pen
        - clash_pen
        - sym_pen
        - rim_pen
        - stereo_pen
    )
    cliff_risk_3d = (
        strain_pen + clash_pen + sym_pen + rim_pen + stereo_pen + max(0.0, 2.5 - s1_ifp_score) * 0.7
    )
    return round(float(compat_score), 4), round(float(cliff_risk_3d), 4)


def _init_worker(payload: dict[str, Any]) -> None:
    global _G
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    templates = []
    tmpl_by_entry = {}
    for t in payload["templates"]:
        mol = Chem.Mol(t["mol_bytes"])
        fp = morgan_gen.GetFingerprint(mol)
        item = {
            **t,
            "mol": mol,
            "fp": fp,
        }
        templates.append(item)
        tmpl_by_entry[t["entry_id"]] = item

    ref_7h2o_st = gemmi.read_structure(str(RECEPTOR_7H2O))
    rec_7h2o = next(r for r in payload["rec_5state"] if r["pdb_id"] == "7H2O")
    _G = {
        "templates": templates,
        "tmpl_by_entry": tmpl_by_entry,
        "anchors": payload["anchors"],
        "symwall_xyz": payload["symwall_xyz"],
        "rec_5state": payload["rec_5state"],
        "rec_7h2o": rec_7h2o,
        "rec_154": payload["rec_154"],
        "quadrant_by_pdb": payload["quadrant_by_pdb"],
        "loo_lddt_by_pdb": payload["loo_lddt_by_pdb"],
        "morgan_gen": morgan_gen,
        "ref_7h2o_st": ref_7h2o_st,
    }


def process_single_query(job: dict[str, Any]) -> dict[str, Any]:
    """Run full M2 pairwise compatibility matrix for one query ligand (Bench-142 or Blind-400)."""
    dataset = job["dataset"]
    query_id = job["query_id"]
    smiles = job["smiles"]
    forbidden_entries = set(job["forbidden_entries"])
    forbidden_pdbs = set(job["forbidden_pdbs"])
    is_bench = dataset.startswith("bench142")

    mol_q = Chem.MolFromSmiles(smiles)
    if mol_q is None:
        raise ValueError(f"Invalid SMILES for {query_id}: {smiles}")
    mol_q = Chem.RemoveAllHs(mol_q)
    n_heavy = int(mol_q.GetNumHeavyAtoms())
    lig_rvdw = get_mol_rvdw(mol_q)
    expected_cip, expected_ez = get_expected_stereo(mol_q)
    fp_q = _G["morgan_gen"].GetFingerprint(mol_q)
    murcko_q = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_q, includeChirality=False)
    anchors = _G["anchors"]

    native_st: gemmi.Structure | None = None
    native_mol: Chem.Mol | None = None
    if is_bench:
        native_st = gemmi.read_structure(str(REPO_ROOT / job["native_complex_pdb"]))
        native_mol = Chem.SDMolSupplier(str(REPO_ROOT / job["native_ligand_sdf"]), removeHs=True)[0]
        assert native_mol is not None, f"Missing native SDF for {query_id}"

    # 1. Unconstrained local MMFF94s minimum energy once per query ligand
    e_unconstrained, unconstrained_mol_h = compute_unconstrained_mmff_min(mol_q)

    # 2. Screen all allowed clean S1 templates (3D S1-overlap gate + RSCC equal-MCS tie-breaker)
    s1_passing: list[dict[str, Any]] = []
    all_allowed_mcs: list[dict[str, Any]] = []
    n_allowed = 0
    for tmpl in _G["templates"]:
        if tmpl["entry_id"] in forbidden_entries or tmpl["pdb_id"] in forbidden_pdbs:
            continue
        n_allowed += 1
        tan = float(DataStructs.TanimotoSimilarity(fp_q, tmpl["fp"]))
        mcs = rdFMCS.FindMCS(
            [mol_q, tmpl["mol"]],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=2,
        )
        mcs_atoms = int(mcs.numAtoms)
        mcs_cov = float(mcs_atoms / n_heavy) if n_heavy > 0 else 0.0
        tmpl_cov = float(mcs_atoms / tmpl["heavy_atoms"]) if tmpl["heavy_atoms"] > 0 else 0.0
        smarts = mcs.smartsString

        passes_s1 = False
        best_d129 = 999.0
        best_dy161 = 999.0
        if mcs_atoms > 0 and smarts:
            q_s = Chem.MolFromSmarts(smarts)
            if q_s is not None:
                for tm in tmpl["mol"].GetSubstructMatches(q_s, uniquify=True, maxMatches=16):
                    pts = tmpl["coords_bs4"][list(tm)]
                    d129 = min_dist(pts, anchors["d129_od"])
                    dy161 = min_dist(pts, anchors["y161_all"])
                    ok = (d129 <= S1_D129_MAX_A) or (dy161 <= S1_Y161_MAX_A)
                    if ok and (not passes_s1 or min(d129, dy161) < min(best_d129, best_dy161)):
                        passes_s1 = True
                        best_d129 = d129
                        best_dy161 = dy161

        rec = {
            "entry_id": tmpl["entry_id"],
            "pdb_id": tmpl["pdb_id"],
            "comp_id": tmpl["comp_id"],
            "space_group": tmpl["space_group"],
            "is_p4322": tmpl["is_p4322"],
            "rscc": tmpl["rscc"],
            "mcs_atoms": mcs_atoms,
            "mcs_cov": mcs_cov,
            "tmpl_cov": tmpl_cov,
            "tanimoto": tan,
            "smarts": smarts,
            "passes_s1": passes_s1,
            "mcs_d_d129_A": best_d129,
            "mcs_d_y161_A": best_dy161,
        }
        all_allowed_mcs.append(rec)
        if passes_s1:
            s1_passing.append(rec)

    def _tmpl_rank_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -r["mcs_atoms"],
            -round(r["tanimoto"], 1),
            -round(r["rscc"], 4),
            -r["tanimoto"],
            0 if r["is_p4322"] else 1,
            min(r["mcs_d_d129_A"], r["mcs_d_y161_A"]),
            r["entry_id"],
        )

    s1_passing.sort(key=_tmpl_rank_key)
    top5 = s1_passing[:5]
    best_tan_s1 = max((r["tanimoto"] for r in s1_passing), default=0.0)

    if top5:
        t0 = top5[0]
        tier_v2 = assign_tier_6(
            n_heavy, t0["mcs_cov"], best_tan_s1, t0["tmpl_cov"], t0["mcs_d_d129_A"]
        )
    else:
        tier_v2 = "T3_novel_lead" if n_heavy > 16 else "F2b_ambiguous_frag"

    # 3. Evaluate ALL top-5 templates x ALL isomorphic S1 mappings in 3D
    pair_rows: list[dict[str, Any]] = []
    ref_7h2o_st = _G["ref_7h2o_st"]
    symwall_xyz = _G["symwall_xyz"]
    rec_5state = _G["rec_5state"]
    rec_7h2o = _G["rec_7h2o"]
    rec_154 = _G["rec_154"]
    quadrant_by_pdb = _G["quadrant_by_pdb"]

    for t_rank, trec in enumerate(top5, start=1):
        tmpl = _G["tmpl_by_entry"][trec["entry_id"]]
        iso_maps = enumerate_isomorphic_s1_maps(
            mol_q, tmpl["mol"], tmpl["coords_bs4"], trec["smarts"], anchors, max_maps=8
        )
        if not iso_maps:
            continue
        donor_quad = quadrant_by_pdb.get(tmpl["pdb_id"], quadrant_by_pdb.get("7H2O", "compact_t"))
        guide_xyz = tmpl["donor_xyz_bs4"] if tmpl["is_p4322"] else rec_7h2o["xyz"]
        guide_rvdw = tmpl["donor_rvdw"] if tmpl["is_p4322"] else rec_7h2o["rvdw"]

        for m_idx, atom_map in enumerate(iso_maps):
            coord_map = {q_i: tmpl["coords_bs4"][t_i] for q_i, t_i in atom_map.items()}
            mol_3d, coords_3d, mmff_strain, embed_mode, chiral_unpinned, stereo_valid = (
                place_ligand_constrained(
                    mol_q,
                    lig_rvdw,
                    coord_map,
                    e_unconstrained,
                    unconstrained_mol_h,
                    expected_cip,
                    expected_ez,
                    guide_xyz,
                    guide_rvdw,
                    symwall_xyz,
                )
            )

            donor_vdw = (
                compute_min_vdw_ratio(
                    coords_3d, lig_rvdw, tmpl["donor_xyz_bs4"], tmpl["donor_rvdw"]
                )
                if tmpl["is_p4322"]
                else float("nan")
            )

            best_5_pdb = "7H2O"
            best_5_vdw = -1.0
            for r5 in rec_5state:
                if r5["pdb_id"] in forbidden_pdbs:
                    continue
                v = compute_min_vdw_ratio(coords_3d, lig_rvdw, r5["xyz"], r5["rvdw"])
                if v > best_5_vdw:
                    best_5_vdw = v
                    best_5_pdb = r5["pdb_id"]

            q154_pdb, q154_quad, q154_vdw, q154_lddt, q154_matched = (
                select_quadrant_matched_receptor(
                    coords_3d, lig_rvdw, donor_quad, forbidden_pdbs, rec_154
                )
            )

            sym_dist = min_dist(coords_3d, symwall_xyz)
            sym_clash = bool(sym_dist < 2.2)
            ifp = compute_s1_ifp(mol_3d, coords_3d, anchors)

            eff_vdw = q154_vdw
            if tmpl["is_p4322"] and math.isfinite(donor_vdw) and donor_vdw > eff_vdw:
                eff_vdw = donor_vdw

            compat_score, cliff_risk_3d = compute_compat_and_cliff_scores(
                trec["mcs_cov"],
                trec["tanimoto"],
                trec["rscc"],
                mmff_strain,
                eff_vdw,
                sym_dist,
                ifp["s1_ifp_score"],
                ifp["d_D129_OD_A"],
                stereo_valid,
            )

            bisy_rmsd = float("nan")
            lddt_pli = float("nan")
            if is_bench and native_st is not None and native_mol is not None:
                bisy_rmsd, lddt_pli = compute_bisy_rmsd_and_lddt_pli(
                    native_st, native_mol, ref_7h2o_st, mol_3d, bs_radius=BS_RADIUS_A
                )

            pair_rows.append(
                {
                    "dataset": dataset,
                    "query_id": query_id,
                    "template_rank": t_rank,
                    "template_entry_id": trec["entry_id"],
                    "template_pdb_id": trec["pdb_id"],
                    "template_comp_id": trec["comp_id"],
                    "template_space_group": trec["space_group"],
                    "template_rscc": round(float(trec["rscc"]), 4),
                    "mapping_idx": m_idx,
                    "n_isomorphic_maps": len(iso_maps),
                    "mcs_atoms": trec["mcs_atoms"],
                    "mcs_cov": round(float(trec["mcs_cov"]), 4),
                    "tmpl_cov": round(float(trec["tmpl_cov"]), 4),
                    "tanimoto": round(float(trec["tanimoto"]), 4),
                    "bs4_n_contact_res": tmpl["bs4_n_contact_res"],
                    "bs4_ca_rmsd_A": tmpl["bs4_ca_rmsd_A"],
                    "bs4_lig_shift_rmsd_A": tmpl["bs4_lig_shift_rmsd_A"],
                    "embed_mode": embed_mode,
                    "chiral_unpinned": chiral_unpinned,
                    "stereo_valid": stereo_valid,
                    "mmff_strain_kcal": round(mmff_strain, 3),
                    "donor_is_p4322": tmpl["is_p4322"],
                    "donor_min_vdw_ratio": (
                        round(donor_vdw, 4) if math.isfinite(donor_vdw) else None
                    ),
                    "best_5state_receptor": best_5_pdb,
                    "best_5state_min_vdw_ratio": round(best_5_vdw, 4),
                    "best_q154_receptor": q154_pdb,
                    "best_q154_quadrant": q154_quad,
                    "best_q154_min_vdw_ratio": round(q154_vdw, 4),
                    "best_q154_loo_lddt_lp": round(q154_lddt, 5),
                    "q154_matched_quadrant": q154_matched,
                    "sym_wall_min_dist_A": round(sym_dist, 3),
                    "sym_wall_clash": sym_clash,
                    **ifp,
                    "compat_score": compat_score,
                    "cliff_risk_3d": cliff_risk_3d,
                    "bisy_rmsd_A": round(bisy_rmsd, 4) if math.isfinite(bisy_rmsd) else None,
                    "lddt_pli": round(lddt_pli, 4) if math.isfinite(lddt_pli) else None,
                    "_atom_map": atom_map,
                }
            )

    # 4. Select top-1 2D baseline and best 3D-compatible pair + 2-frag merge check
    if pair_rows:
        top1_2d = pair_rows[0]
        best_3d = max(
            pair_rows, key=lambda r: (r["compat_score"], r["mcs_atoms"], r["template_rscc"])
        )
        best_3d_tmpl = _G["tmpl_by_entry"][best_3d["template_entry_id"]]
        merge_info = detect_2frag_merge(
            mol_q,
            n_heavy,
            best_3d["template_entry_id"],
            best_3d["template_pdb_id"],
            best_3d["_atom_map"],
            best_3d_tmpl["coords_bs4"],
            best_3d_tmpl["fp"],
            all_allowed_mcs,
            _G["tmpl_by_entry"],
        )
    else:
        top1_2d = None
        best_3d = None
        merge_info = {
            "is_2frag_merge_candidate": False,
            "second_parent_pdb": "none",
            "second_parent_entry_id": "none",
            "combined_2hit_cov": 0.0,
            "merge_newly_covered_atoms": 0,
            "merge_overlap_atoms": 0,
            "merge_3d_bridge_dist_A": 999.0,
        }

    for pr in pair_rows:
        pr.pop("_atom_map", None)

    # 5. Stage-1 Starting-Structure Assignment Logic
    if best_3d is not None:
        eff_vdw = best_3d["best_q154_min_vdw_ratio"]
        donor_vdw = best_3d["donor_min_vdw_ratio"]
        donor_is_p4322 = bool(best_3d["donor_is_p4322"])
        donor_pdb = best_3d["template_pdb_id"]
        donor_quad = quadrant_by_pdb.get(donor_pdb, quadrant_by_pdb.get("7H2O", "compact_t"))
        donor_lddt = _G["loo_lddt_by_pdb"].get(donor_pdb, 0.0)

        flag_clash = bool(eff_vdw < 0.80)
        flag_strain_gt15 = bool(best_3d["mmff_strain_kcal"] > 15.0)
        flag_clash_or_strain = bool(flag_clash or flag_strain_gt15)
        flag_non_s1_rim = bool(best_3d["d_D129_OD_A"] > 7.5)
        flag_sym_wall_clash = bool(best_3d["sym_wall_clash"])
        flag_stereo_fail = not bool(best_3d["stereo_valid"])
        flag_low_ifp = bool(best_3d["s1_ifp_count"] == 0)
        flag_low_rscc = bool(best_3d["template_rscc"] < 0.78)
        flag_non_p4322_donor = not donor_is_p4322
        flag_substruct_illusion = bool(
            n_heavy <= 16
            and best_3d["mcs_cov"] >= 0.80
            and best_3d["tanimoto"] < 0.35
            and best_3d["tmpl_cov"] < 0.70
        )
        f2a_bidir_ok = (
            best_3d["tmpl_cov"] >= 0.70
            and best_3d["mcs_cov"] >= 0.80
            and best_3d["d_D129_OD_A"] <= 6.0
        )

        unlock_reasons: list[str] = []
        if tier_v2 in ("T2_mid_cov_lead", "T3_novel_lead", "F2b_ambiguous_frag"):
            unlock_reasons.append(f"tier_{tier_v2}")
        if tier_v2 == "T1_high_cov_lead" and best_3d["mcs_cov"] < 0.80:
            unlock_reasons.append("borderline_t1_cov_lt_0.80")
        if tier_v2 == "F2a_frag_analog" and not f2a_bidir_ok:
            unlock_reasons.append("f2a_selected_template_fails_bidir_gate")
        if flag_substruct_illusion:
            unlock_reasons.append("substructure_illusion_tmpl_cov_lt_0.70")
        if flag_clash:
            unlock_reasons.append("steric_clash_vdw_lt_0.80")
        if flag_strain_gt15:
            unlock_reasons.append("mmff_strain_gt_15")
        if flag_non_s1_rim:
            unlock_reasons.append("non_s1_rim_dD129_gt_7.5")
        if flag_sym_wall_clash:
            unlock_reasons.append("sym_wall_clash_lt_2.2")
        if flag_stereo_fail:
            unlock_reasons.append("stereo_check_fail")
        if flag_low_ifp:
            unlock_reasons.append("zero_s1_ifp")
        if flag_non_p4322_donor:
            unlock_reasons.append("non_p4322_donor")
        if flag_low_rscc:
            unlock_reasons.append("low_template_rscc_lt_0.78")

        can_lock_single_donor = len(unlock_reasons) == 0
        if not can_lock_single_donor and merge_info["is_2frag_merge_candidate"]:
            unlock_reasons.append("2frag_merge_candidate")

        if can_lock_single_donor:
            assigned_strategy = "single_p4322_donor"
            if donor_vdw is not None and donor_vdw >= 0.82 and donor_pdb not in forbidden_pdbs:
                assigned_primary = donor_pdb
                assigned_quad = donor_quad
                assigned_lddt = donor_lddt
            else:
                assigned_primary = best_3d["best_q154_receptor"]
                assigned_quad = best_3d["best_q154_quadrant"]
                assigned_lddt = best_3d["best_q154_loo_lddt_lp"]
            assigned_pool = assigned_primary
            unlocked_for_stage2 = False
        else:
            assigned_strategy = "ensemble_5state"
            assigned_primary = best_3d["best_q154_receptor"]
            assigned_quad = best_3d["best_q154_quadrant"]
            assigned_lddt = best_3d["best_q154_loo_lddt_lp"]
            pool_list = (
                list(COMPACT_F2B_PDBS) if tier_v2 == "F2b_ambiguous_frag" else list(FIVE_STATE_PDBS)
            )
            if assigned_primary not in pool_list:
                pool_list.insert(0, assigned_primary)
            assigned_pool = ";".join(pool_list)
            unlocked_for_stage2 = True
    else:
        donor_quad = quadrant_by_pdb.get("7H2O", "compact_t")
        flag_clash = True
        flag_strain_gt15 = False
        flag_clash_or_strain = True
        flag_non_s1_rim = True
        flag_sym_wall_clash = False
        flag_stereo_fail = False
        flag_low_ifp = True
        flag_low_rscc = True
        flag_non_p4322_donor = True
        flag_substruct_illusion = False
        unlock_reasons = ["no_s1_template_available"]
        assigned_strategy = "ensemble_5state"
        assigned_primary = "7H2O"
        assigned_quad = donor_quad
        assigned_lddt = _G["loo_lddt_by_pdb"].get("7H2O", 0.9854)
        assigned_pool = ";".join(FIVE_STATE_PDBS)
        unlocked_for_stage2 = True

    top5_str = ";".join(r["entry_id"] for r in top5)

    if is_bench:
        oracle_rmsd = (
            min(r["bisy_rmsd_A"] for r in pair_rows if r["bisy_rmsd_A"] is not None)
            if pair_rows
            else 20.0
        )
        summary_row = {
            "split": job["split_name"],
            "target_id": query_id,
            "pdb_id": job["pdb_id"],
            "comp_id": job["comp_id"],
            "stratum": job["stratum"],
            "n_heavy": n_heavy,
            "is_chiral": len(expected_cip) > 0,
            "rscc": job["rscc"],
            "temporal_split": job["temporal_split"],
            "blind400_weight": job["blind400_weight"],
            "n_forbidden_templates": len(forbidden_entries),
            "n_allowed_templates": n_allowed,
            "tier_v2": tier_v2,
            "top1_2d_template": top1_2d["template_entry_id"] if top1_2d else "",
            "top1_2d_mcs_atoms": top1_2d["mcs_atoms"] if top1_2d else 0,
            "top1_2d_mcs_cov": top1_2d["mcs_cov"] if top1_2d else 0.0,
            "top1_2d_tmpl_cov": top1_2d["tmpl_cov"] if top1_2d else 0.0,
            "top1_2d_tan": top1_2d["tanimoto"] if top1_2d else 0.0,
            "top1_2d_rscc": top1_2d["template_rscc"] if top1_2d else 0.0,
            "top1_2d_mmff_strain": top1_2d["mmff_strain_kcal"] if top1_2d else 99.0,
            "top1_2d_min_vdw_ratio": top1_2d["best_q154_min_vdw_ratio"] if top1_2d else 0.0,
            "top1_2d_sym_wall_dist": top1_2d["sym_wall_min_dist_A"] if top1_2d else 0.0,
            "top1_2d_d_D129_A": top1_2d["d_D129_OD_A"] if top1_2d else 99.0,
            "top1_2d_s1_ifp_count": top1_2d["s1_ifp_count"] if top1_2d else 0,
            "top1_2d_s1_ifp_score": top1_2d["s1_ifp_score"] if top1_2d else 0.0,
            "top1_2d_stereo_valid": top1_2d["stereo_valid"] if top1_2d else False,
            "top1_2d_cliff_risk_3d": top1_2d["cliff_risk_3d"] if top1_2d else 20.0,
            "top1_2d_bisy_rmsd_A": top1_2d["bisy_rmsd_A"] if top1_2d else 20.0,
            "top1_2d_lddt_pli": top1_2d["lddt_pli"] if top1_2d else 0.0,
            "top1_2d_is_pose_cliff": bool((top1_2d["bisy_rmsd_A"] if top1_2d else 20.0) >= 1.5),
            "best_3d_template": best_3d["template_entry_id"] if best_3d else "",
            "best_3d_template_rank": best_3d["template_rank"] if best_3d else 0,
            "best_3d_mapping_idx": best_3d["mapping_idx"] if best_3d else -1,
            "best_3d_n_pairs_evaluated": len(pair_rows),
            "best_3d_mcs_atoms": best_3d["mcs_atoms"] if best_3d else 0,
            "best_3d_mcs_cov": best_3d["mcs_cov"] if best_3d else 0.0,
            "best_3d_tmpl_cov": best_3d["tmpl_cov"] if best_3d else 0.0,
            "best_3d_tan": best_3d["tanimoto"] if best_3d else 0.0,
            "best_3d_rscc": best_3d["template_rscc"] if best_3d else 0.0,
            "best_3d_mmff_strain": best_3d["mmff_strain_kcal"] if best_3d else 99.0,
            "best_3d_donor_min_vdw_ratio": best_3d["donor_min_vdw_ratio"] if best_3d else None,
            "best_3d_5state_min_vdw_ratio": (
                best_3d["best_5state_min_vdw_ratio"] if best_3d else 0.0
            ),
            "best_3d_q154_receptor": best_3d["best_q154_receptor"] if best_3d else "7H2O",
            "best_3d_q154_quadrant": best_3d["best_q154_quadrant"] if best_3d else donor_quad,
            "best_3d_q154_min_vdw_ratio": best_3d["best_q154_min_vdw_ratio"] if best_3d else 0.0,
            "best_3d_q154_loo_lddt_lp": best_3d["best_q154_loo_lddt_lp"] if best_3d else 0.9854,
            "best_3d_sym_wall_dist": best_3d["sym_wall_min_dist_A"] if best_3d else 0.0,
            "best_3d_d_D129_A": best_3d["d_D129_OD_A"] if best_3d else 99.0,
            "best_3d_s1_ifp_count": best_3d["s1_ifp_count"] if best_3d else 0,
            "best_3d_s1_ifp_score": best_3d["s1_ifp_score"] if best_3d else 0.0,
            "best_3d_stereo_valid": best_3d["stereo_valid"] if best_3d else False,
            "best_3d_chiral_unpinned": best_3d["chiral_unpinned"] if best_3d else False,
            "best_3d_compat_score": best_3d["compat_score"] if best_3d else -20.0,
            "best_3d_cliff_risk_3d": best_3d["cliff_risk_3d"] if best_3d else 20.0,
            "best_3d_bisy_rmsd_A": best_3d["bisy_rmsd_A"] if best_3d else 20.0,
            "best_3d_lddt_pli": best_3d["lddt_pli"] if best_3d else 0.0,
            "best_3d_is_pose_cliff": bool((best_3d["bisy_rmsd_A"] if best_3d else 20.0) >= 1.5),
            "oracle_top5_bisy_rmsd_A": round(float(oracle_rmsd), 4),
            "flag_clash": flag_clash,
            "flag_strain_gt15": flag_strain_gt15,
            "flag_clash_or_strain": flag_clash_or_strain,
            "flag_non_s1_rim": flag_non_s1_rim,
            "flag_sym_wall_clash": flag_sym_wall_clash,
            "flag_stereo_fail": flag_stereo_fail,
            "flag_low_ifp": flag_low_ifp,
            "assigned_strategy": assigned_strategy,
            "assigned_primary_receptor": assigned_primary,
            **merge_info,
        }
    else:
        donor_vdw_val = (
            best_3d["donor_min_vdw_ratio"]
            if (best_3d is not None and best_3d["donor_min_vdw_ratio"] is not None)
            else -1.0
        )
        summary_row = {
            "molecule_name": query_id,
            "smiles": smiles,
            "n_heavy": n_heavy,
            "is_chiral": len(expected_cip) > 0,
            "murcko_scaffold": murcko_q,
            "tier_v2": tier_v2,
            "mcs_s1_atoms": best_3d["mcs_atoms"] if best_3d else 0,
            "mcs_s1_cov": best_3d["mcs_cov"] if best_3d else 0.0,
            "tmpl_cov": best_3d["tmpl_cov"] if best_3d else 0.0,
            "tan_s1": round(float(best_tan_s1), 4),
            "best_template_tan": best_3d["tanimoto"] if best_3d else 0.0,
            "n_pairs_evaluated": len(pair_rows),
            "best_template_entry_id": best_3d["template_entry_id"] if best_3d else "7H2O_UWD",
            "best_template_pdb": best_3d["template_pdb_id"] if best_3d else "7H2O",
            "best_template_comp_id": best_3d["template_comp_id"] if best_3d else "UWD",
            "best_template_space_group": (
                best_3d["template_space_group"] if best_3d else "P 43 2 2"
            ),
            "best_template_rscc": best_3d["template_rscc"] if best_3d else 0.0,
            "best_template_rank": best_3d["template_rank"] if best_3d else 0,
            "best_mapping_idx": best_3d["mapping_idx"] if best_3d else 0,
            "top5_templates": top5_str if top5_str else "7H2O_UWD",
            "donor_quadrant": donor_quad,
            "assigned_strategy": assigned_strategy,
            "assigned_primary_receptor": assigned_primary,
            "assigned_primary_quadrant": assigned_quad,
            "assigned_primary_loo_lddt_lp": round(float(assigned_lddt), 5),
            "assigned_receptor_pool": assigned_pool,
            "mmff_strain_kcal": best_3d["mmff_strain_kcal"] if best_3d else 0.0,
            "donor_min_vdw_ratio": donor_vdw_val,
            "best_5state_receptor": best_3d["best_5state_receptor"] if best_3d else "7H2O",
            "best_5state_min_vdw_ratio": best_3d["best_5state_min_vdw_ratio"] if best_3d else 0.0,
            "best_q154_receptor": best_3d["best_q154_receptor"] if best_3d else "7H2O",
            "best_q154_min_vdw_ratio": best_3d["best_q154_min_vdw_ratio"] if best_3d else 0.0,
            "sym_wall_min_dist_A": best_3d["sym_wall_min_dist_A"] if best_3d else 9.99,
            "d_D129_A": best_3d["d_D129_OD_A"] if best_3d else 99.0,
            "d_Y161_ring_A": best_3d["d_Y161_ring_A"] if best_3d else 99.0,
            "d_S135_A": best_3d["d_S135_A"] if best_3d else 99.0,
            "d_G151_G153_A": best_3d["d_G151_G153_A"] if best_3d else 99.0,
            "d_D83_A": best_3d["d_D83_A"] if best_3d else 99.0,
            "s1_ifp_count": best_3d["s1_ifp_count"] if best_3d else 0,
            "s1_ifp_score": best_3d["s1_ifp_score"] if best_3d else 0.0,
            "stereo_valid": best_3d["stereo_valid"] if best_3d else False,
            "chiral_unpinned": best_3d["chiral_unpinned"] if best_3d else False,
            "compat_score": best_3d["compat_score"] if best_3d else -20.0,
            "cliff_risk_3d": best_3d["cliff_risk_3d"] if best_3d else 20.0,
            "flag_clash": flag_clash,
            "flag_strain_gt15": flag_strain_gt15,
            "flag_clash_or_strain": flag_clash_or_strain,
            "flag_non_s1_rim": flag_non_s1_rim,
            "flag_sym_wall_clash": flag_sym_wall_clash,
            "flag_low_rscc": flag_low_rscc,
            "flag_non_p4322_donor": flag_non_p4322_donor,
            "flag_substructure_illusion": flag_substruct_illusion,
            "unlocked_for_stage2": unlocked_for_stage2,
            "unlock_reasons": ";".join(unlock_reasons) if unlock_reasons else "none",
            **merge_info,
        }

    return {"summary_row": summary_row, "pair_rows": pair_rows}


# ---------------------------------------------------------------------------
# Pure-NumPy Statistical & Pose-Cliff Evaluation Utilities
# ---------------------------------------------------------------------------


def roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC via Mann-Whitney U rank statistic."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def pr_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (step-function PR-AUC)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y) + 1)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n = len(y)
    aucs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if np.sum(yb == 1) == 0 or np.sum(yb == 0) == 0:
            continue
        aucs.append(roc_auc_exact(yb, s[idx]))
    if not aucs:
        return float("nan"), float("nan")
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def oof_logreg_scores(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    l2: float = 1.0,
) -> np.ndarray:
    """Deterministic 5-fold stratified out-of-fold L2-regularized logistic regression (IRLS)."""
    y_arr = np.asarray(y, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(y_arr)
    oof = np.zeros(n, dtype=np.float64)

    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for i, idx in enumerate(pos_idx):
        folds[i % n_folds].append(int(idx))
    for i, idx in enumerate(neg_idx):
        folds[i % n_folds].append(int(idx))

    for f_i in range(n_folds):
        val_idx = np.asarray(folds[f_i], dtype=np.int64)
        tr_idx = np.asarray(
            [j for k in range(n_folds) if k != f_i for j in folds[k]],
            dtype=np.int64,
        )
        if len(val_idx) == 0 or len(tr_idx) == 0:
            continue
        X_tr = X_arr[tr_idx]
        y_tr = y_arr[tr_idx]
        X_va = X_arr[val_idx]

        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd[sd < 1e-8] = 1.0
        Z_tr = np.hstack([np.ones((len(X_tr), 1)), (X_tr - mu) / sd])
        Z_va = np.hstack([np.ones((len(X_va), 1)), (X_va - mu) / sd])

        w = np.zeros(Z_tr.shape[1], dtype=np.float64)
        reg = np.eye(Z_tr.shape[1], dtype=np.float64) * l2
        reg[0, 0] = 1e-4
        for _ in range(25):
            logits = np.clip(Z_tr @ w, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            W = np.clip(p * (1.0 - p), 1e-6, 0.25)
            grad = Z_tr.T @ (p - y_tr) + reg @ w
            H = (Z_tr.T * W) @ Z_tr + reg
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            w -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        oof[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(Z_va @ w, -20.0, 20.0)))
    return oof


def binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fn = int(np.sum((y == 1) & (p == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
    }


def summarize_bench_split(df: pd.DataFrame, split_name: str) -> dict[str, Any]:
    """Compute comprehensive pose-cliff ROC/PR-AUC, hit rates, and stratum breakdowns."""
    sub = df[df["split"] == split_name].copy()
    n = len(sub)
    y_cliff_2d = sub["top1_2d_is_pose_cliff"].astype(int).to_numpy()
    y_cliff_3d = sub["best_3d_is_pose_cliff"].astype(int).to_numpy()

    def _eval_score(y: np.ndarray, score: np.ndarray) -> dict[str, Any]:
        auc = roc_auc_exact(y, score)
        ap = pr_auc_exact(y, score)
        ci_lo, ci_hi = bootstrap_auc_ci(y, score, n_boot=1000, seed=42)
        return {
            "roc_auc": round(auc, 4) if math.isfinite(auc) else None,
            "roc_auc_ci95": [ci_lo, ci_hi] if math.isfinite(ci_lo) else None,
            "pr_auc": round(ap, 4) if math.isfinite(ap) else None,
        }

    mcs_2d = sub["top1_2d_mcs_cov"].to_numpy(dtype=float)
    tan_2d = sub["top1_2d_tan"].to_numpy(dtype=float)
    feat_2d_top1 = {
        "2D_mcs_only": -mcs_2d,
        "2D_mcs_and_tan": -(mcs_2d + 0.5 * tan_2d),
        "3D_mmff_strain_only": sub["top1_2d_mmff_strain"].to_numpy(dtype=float),
        "3D_min_vdw_only": -sub["top1_2d_min_vdw_ratio"].to_numpy(dtype=float),
        "3D_s1_ifp_only": -sub["top1_2d_s1_ifp_score"].to_numpy(dtype=float),
        "3D_physics_composite": sub["top1_2d_cliff_risk_3d"].to_numpy(dtype=float),
    }
    X_2d = sub[["top1_2d_mcs_cov", "top1_2d_tan", "top1_2d_tmpl_cov"]].to_numpy(dtype=float)
    X_3d = sub[
        [
            "top1_2d_mmff_strain",
            "top1_2d_min_vdw_ratio",
            "top1_2d_s1_ifp_score",
            "top1_2d_d_D129_A",
            "top1_2d_sym_wall_dist",
        ]
    ].to_numpy(dtype=float)
    feat_2d_top1["2D_oof_logreg"] = oof_logreg_scores(X_2d, y_cliff_2d)
    feat_2d_top1["3D_oof_logreg"] = oof_logreg_scores(X_3d, y_cliff_2d)
    feat_2d_top1["combined_2D_plus_3D_oof_logreg"] = oof_logreg_scores(
        np.hstack([X_2d, X_3d]), y_cliff_2d
    )
    cliff_roc_on_top1_2d = {k: _eval_score(y_cliff_2d, v) for k, v in feat_2d_top1.items()}

    mcs_b3 = sub["best_3d_mcs_cov"].to_numpy(dtype=float)
    tan_b3 = sub["best_3d_tan"].to_numpy(dtype=float)
    X_2d_b3 = sub[["best_3d_mcs_cov", "best_3d_tan", "best_3d_tmpl_cov"]].to_numpy(dtype=float)
    X_3d_b3 = sub[
        [
            "best_3d_mmff_strain",
            "best_3d_q154_min_vdw_ratio",
            "best_3d_s1_ifp_score",
            "best_3d_d_D129_A",
            "best_3d_sym_wall_dist",
        ]
    ].to_numpy(dtype=float)
    feat_best_3d = {
        "2D_mcs_only": -mcs_b3,
        "2D_mcs_and_tan": -(mcs_b3 + 0.5 * tan_b3),
        "3D_mmff_strain_only": sub["best_3d_mmff_strain"].to_numpy(dtype=float),
        "3D_min_vdw_only": -sub["best_3d_q154_min_vdw_ratio"].to_numpy(dtype=float),
        "3D_s1_ifp_only": -sub["best_3d_s1_ifp_score"].to_numpy(dtype=float),
        "3D_physics_composite": sub["best_3d_cliff_risk_3d"].to_numpy(dtype=float),
        "combined_2D_plus_3D_oof_logreg": oof_logreg_scores(
            np.hstack([X_2d_b3, X_3d_b3]), y_cliff_3d
        ),
    }
    cliff_roc_on_best_3d = {k: _eval_score(y_cliff_3d, v) for k, v in feat_best_3d.items()}

    op_flag_3d = (
        (
            sub["flag_clash"]
            | sub["flag_strain_gt15"]
            | sub["flag_non_s1_rim"]
            | sub["flag_sym_wall_clash"]
            | sub["flag_stereo_fail"]
            | sub["flag_low_ifp"]
        )
        .astype(int)
        .to_numpy()
    )
    op_flag_ensemble = (sub["assigned_strategy"] == "ensemble_5state").astype(int).to_numpy()

    hi = sub[sub["top1_2d_mcs_cov"] >= 0.75]
    hi_summary: dict[str, Any] = {
        "n_high_mcs": len(hi),
        "n_cliffs_top1_2d": int(hi["top1_2d_is_pose_cliff"].sum()),
        "n_cliffs_best_3d": int(hi["best_3d_is_pose_cliff"].sum()),
    }
    if len(hi) >= 5 and 0 < int(hi["top1_2d_is_pose_cliff"].sum()) < len(hi):
        y_hi = hi["top1_2d_is_pose_cliff"].astype(int).to_numpy()
        hi_summary["roc_2D_mcs_only"] = _eval_score(
            y_hi, -hi["top1_2d_mcs_cov"].to_numpy(dtype=float)
        )
        hi_summary["roc_3D_physics_composite"] = _eval_score(
            y_hi, hi["top1_2d_cliff_risk_3d"].to_numpy(dtype=float)
        )
        hi_summary["roc_3D_mmff_strain_only"] = _eval_score(
            y_hi, hi["top1_2d_mmff_strain"].to_numpy(dtype=float)
        )
        hi_summary["roc_3D_min_vdw_only"] = _eval_score(
            y_hi, -hi["top1_2d_min_vdw_ratio"].to_numpy(dtype=float)
        )
        hi_summary["roc_3D_s1_ifp_only"] = _eval_score(
            y_hi, -hi["top1_2d_s1_ifp_score"].to_numpy(dtype=float)
        )
        hi_flag = (
            (
                hi["flag_clash"]
                | hi["flag_strain_gt15"]
                | hi["flag_non_s1_rim"]
                | hi["flag_sym_wall_clash"]
                | hi["flag_low_ifp"]
            )
            .astype(int)
            .to_numpy()
        )
        hi_summary["operational_3d_flag_prf"] = binary_prf(
            hi["best_3d_is_pose_cliff"].astype(int).to_numpy(), hi_flag
        )

    strata_out: dict[str, Any] = {}
    for st_name in ("fragment", "lead"):
        ss = sub[sub["stratum"] == st_name]
        if len(ss) == 0:
            continue
        ys = ss["best_3d_is_pose_cliff"].astype(int).to_numpy()
        has_both = 0 < ys.sum() < len(ys)
        strata_out[st_name] = {
            "n": len(ss),
            "top1_2d_hit_lt15": int((ss["top1_2d_bisy_rmsd_A"] < 1.5).sum()),
            "top1_2d_hit_rate": round(float((ss["top1_2d_bisy_rmsd_A"] < 1.5).mean()), 4),
            "best_3d_hit_lt15": int((ss["best_3d_bisy_rmsd_A"] < 1.5).sum()),
            "best_3d_hit_rate": round(float((ss["best_3d_bisy_rmsd_A"] < 1.5).mean()), 4),
            "oracle_top5_hit_lt15": int((ss["oracle_top5_bisy_rmsd_A"] < 1.5).sum()),
            "oracle_top5_hit_rate": round(float((ss["oracle_top5_bisy_rmsd_A"] < 1.5).mean()), 4),
            "top1_2d_mean_rmsd": round(float(ss["top1_2d_bisy_rmsd_A"].mean()), 4),
            "best_3d_mean_rmsd": round(float(ss["best_3d_bisy_rmsd_A"].mean()), 4),
            "n_pose_cliffs_best_3d": int(ys.sum()),
            "cliff_roc_2D_mcs": (
                round(roc_auc_exact(ys, -ss["best_3d_mcs_cov"].to_numpy(dtype=float)), 4)
                if has_both
                else None
            ),
            "cliff_roc_3D_composite": (
                round(roc_auc_exact(ys, ss["best_3d_cliff_risk_3d"].to_numpy(dtype=float)), 4)
                if has_both
                else None
            ),
            "n_2frag_merge_candidates": int(ss["is_2frag_merge_candidate"].sum()),
        }

    tier_out: dict[str, Any] = {}
    for t_name in TIER_ORDER:
        ts = sub[sub["tier_v2"] == t_name]
        tier_out[t_name] = {
            "n": len(ts),
            "top1_2d_hit_lt15": int((ts["top1_2d_bisy_rmsd_A"] < 1.5).sum()),
            "best_3d_hit_lt15": int((ts["best_3d_bisy_rmsd_A"] < 1.5).sum()),
            "oracle_top5_hit_lt15": int((ts["oracle_top5_bisy_rmsd_A"] < 1.5).sum()),
            "best_3d_mean_rmsd": (
                round(float(ts["best_3d_bisy_rmsd_A"].mean()), 4) if len(ts) else None
            ),
            "assigned_single_donor": int((ts["assigned_strategy"] == "single_p4322_donor").sum()),
            "assigned_5state_ensemble": int((ts["assigned_strategy"] == "ensemble_5state").sum()),
            "n_2frag_merge_candidates": int(ts["is_2frag_merge_candidate"].sum()),
        }

    return {
        "n_targets": n,
        "top1_2d_hit_lt15": int((sub["top1_2d_bisy_rmsd_A"] < 1.5).sum()),
        "top1_2d_hit_rate": round(float((sub["top1_2d_bisy_rmsd_A"] < 1.5).mean()), 4),
        "best_3d_hit_lt15": int((sub["best_3d_bisy_rmsd_A"] < 1.5).sum()),
        "best_3d_hit_rate": round(float((sub["best_3d_bisy_rmsd_A"] < 1.5).mean()), 4),
        "oracle_top5_hit_lt15": int((sub["oracle_top5_bisy_rmsd_A"] < 1.5).sum()),
        "oracle_top5_hit_rate": round(float((sub["oracle_top5_bisy_rmsd_A"] < 1.5).mean()), 4),
        "top1_2d_mean_rmsd": round(float(sub["top1_2d_bisy_rmsd_A"].mean()), 4),
        "top1_2d_median_rmsd": round(float(sub["top1_2d_bisy_rmsd_A"].median()), 4),
        "best_3d_mean_rmsd": round(float(sub["best_3d_bisy_rmsd_A"].mean()), 4),
        "best_3d_median_rmsd": round(float(sub["best_3d_bisy_rmsd_A"].median()), 4),
        "oracle_top5_mean_rmsd": round(float(sub["oracle_top5_bisy_rmsd_A"].mean()), 4),
        "best_3d_mean_lddt_pli": round(float(sub["best_3d_lddt_pli"].mean()), 4),
        "n_pose_cliffs_top1_2d": int(y_cliff_2d.sum()),
        "n_pose_cliffs_best_3d": int(y_cliff_3d.sum()),
        "pose_cliff_roc_on_top1_2d": cliff_roc_on_top1_2d,
        "pose_cliff_roc_on_best_3d": cliff_roc_on_best_3d,
        "operational_3d_gate_prf": binary_prf(y_cliff_3d, op_flag_3d),
        "full_stage1_unlock_prf": binary_prf(y_cliff_3d, op_flag_ensemble),
        "high_mcs_pose_cliff_subset": hi_summary,
        "stratum_breakdown": strata_out,
        "tier_breakdown": tier_out,
        "n_2frag_merge_candidates": int(sub["is_2frag_merge_candidate"].sum()),
    }


def build_loo_masks(
    targets_df: pd.DataFrame,
    templates: list[dict[str, Any]],
    splits_path: Path,
) -> tuple[dict[str, dict[str, set[str]]], dict[str, Any]]:
    """
    Load Crystal-LOO and True Murcko/Series-LOO forbidden masks from benchmark_splits.json
    and independently verify ZERO leakage (self pdb, ik14, Murcko scaffold, Morgan-2 Tan).
    """
    with splits_path.open("r") as f:
        sp = json.load(f)

    crystal_raw = (
        sp.get("crystal_loo_forbidden_s1")
        or sp.get("crystal_loo_forbidden")
        or sp.get("scaffold_loo_forbidden")
        or {}
    )
    series_raw = (
        sp.get("series_loo_forbidden_s1")
        or sp.get("true_murcko_series_loo_forbidden")
        or sp.get("series_loo_forbidden")
        or {}
    )

    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tmpl_fps = {
        t["entry_id"]: morgan_gen.GetFingerprint(Chem.Mol(t["mol_bytes"])) for t in templates
    }

    masks: dict[str, dict[str, set[str]]] = {"crystal_loo": {}, "series_loo": {}}
    leak_audit: dict[str, Any] = {
        "splits_file": str(splits_path.relative_to(REPO_ROOT)),
        "used_splits_v2_keys": bool(
            "crystal_loo_forbidden_s1" in sp and "series_loo_forbidden_s1" in sp
        ),
        "crystal_loo_leaks": 0,
        "series_loo_leaks": 0,
        "crystal_loo_mean_masked": 0.0,
        "series_loo_mean_masked": 0.0,
    }

    c_counts: list[int] = []
    s_counts: list[int] = []

    for _, row in targets_df.iterrows():
        tid = str(row["target_id"])
        pdb_id = str(row["pdb_id"]).upper()
        ik14 = str(row["ik14"])
        mol_t = Chem.MolFromSmiles(str(row["smiles"]))
        assert mol_t is not None
        fp_t = morgan_gen.GetFingerprint(mol_t)
        murcko_t = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_t, includeChirality=False)

        c_forb = set(crystal_raw.get(tid, []))
        s_forb = set(series_raw.get(tid, []))

        for tmpl in templates:
            eid = tmpl["entry_id"]
            tan = float(DataStructs.TanimotoSimilarity(fp_t, tmpl_fps[eid]))
            same_pdb = tmpl["pdb_id"] == pdb_id
            same_ik14 = tmpl["ik14"] == ik14
            same_murcko = bool(murcko_t) and tmpl["murcko"] == murcko_t

            must_mask_crystal = same_pdb or same_ik14 or (tan >= 0.85)
            must_mask_series = same_pdb or same_ik14 or same_murcko or (tan >= 0.50)

            if must_mask_crystal and eid not in c_forb:
                if crystal_raw:
                    leak_audit["crystal_loo_leaks"] += 1
                c_forb.add(eid)
            if must_mask_series and eid not in s_forb:
                if series_raw:
                    leak_audit["series_loo_leaks"] += 1
                s_forb.add(eid)

        masks["crystal_loo"][tid] = c_forb
        masks["series_loo"][tid] = s_forb
        c_counts.append(len(c_forb))
        s_counts.append(len(s_forb))

    leak_audit["crystal_loo_mean_masked"] = round(float(np.mean(c_counts)), 4)
    leak_audit["series_loo_mean_masked"] = round(float(np.mean(s_counts)), 4)
    return masks, leak_audit


def load_receptor_pools(
    receptors_154_dir: Path | None,
    rank_csv: Path | None,
    pocket_center: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], dict[str, float]]:
    """Load 5-state receptors and all 154 standardized P4322 receptors with quadrant & LOO-LDDT."""
    quadrant_by_pdb: dict[str, str] = {}
    loo_lddt_by_pdb: dict[str, float] = {}
    rec_154: list[dict[str, Any]] = []

    if (
        receptors_154_dir is not None
        and receptors_154_dir.exists()
        and rank_csv is not None
        and rank_csv.exists()
    ):
        rdf = pd.read_csv(rank_csv)
        pdb_col = "pdb_id"
        quad_col = (
            "quadrant"
            if "quadrant" in rdf.columns
            else next((c for c in rdf.columns if "quad" in c.lower()), None)
        )
        lddt_col = (
            "loo_lddt_lp"
            if "loo_lddt_lp" in rdf.columns
            else next((c for c in rdf.columns if "lddt" in c.lower()), None)
        )
        assert quad_col is not None and lddt_col is not None, (
            f"Unexpected rank CSV columns: {list(rdf.columns)}"
        )

        rdf = rdf.sort_values(by=lddt_col, ascending=False)
        for _, r in rdf.iterrows():
            pdb = str(r[pdb_col]).upper()
            p_path = receptors_154_dir / f"{pdb}.pdb"
            if not p_path.exists():
                continue
            xyz, rvdw = extract_receptor_heavy_atoms(p_path, pocket_center, POCKET_CROP_RADIUS_A)
            quad = str(r[quad_col])
            lddt = float(r[lddt_col])
            quadrant_by_pdb[pdb] = quad
            loo_lddt_by_pdb[pdb] = lddt
            rec_154.append(
                {
                    "pdb_id": pdb,
                    "quadrant": quad,
                    "loo_lddt_lp": lddt,
                    "xyz": xyz,
                    "rvdw": rvdw,
                }
            )
    else:
        fallback_meta = {
            "7H2O": ("compact_t", 0.974065),
            "7IA8": ("expanded_t", 0.945076),
            "7ZLC": ("compact_t", 0.954567),
            "7H26": ("compact_g-", 0.959972),
            "7I9O": ("expanded_g-", 0.933556),
        }
        for pdb, (quad, lddt) in fallback_meta.items():
            p_path = RECEPTORS_5STATE_DIR / f"{pdb}.pdb"
            xyz, rvdw = extract_receptor_heavy_atoms(p_path, pocket_center, POCKET_CROP_RADIUS_A)
            quadrant_by_pdb[pdb] = quad
            loo_lddt_by_pdb[pdb] = lddt
            rec_154.append(
                {
                    "pdb_id": pdb,
                    "quadrant": quad,
                    "loo_lddt_lp": lddt,
                    "xyz": xyz,
                    "rvdw": rvdw,
                }
            )

    rec_5state: list[dict[str, Any]] = []
    for pdb in FIVE_STATE_PDBS:
        p_path = RECEPTORS_5STATE_DIR / f"{pdb}.pdb"
        xyz, rvdw = extract_receptor_heavy_atoms(p_path, pocket_center, POCKET_CROP_RADIUS_A)
        rec_5state.append(
            {
                "pdb_id": pdb,
                "quadrant": quadrant_by_pdb.get(pdb, "compact_t"),
                "loo_lddt_lp": loo_lddt_by_pdb.get(pdb, 0.9854),
                "xyz": xyz,
                "rvdw": rvdw,
            }
        )

    return rec_5state, rec_154, quadrant_by_pdb, loo_lddt_by_pdb


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 1 Experiment M2: Pairwise Cheminformatics & 3D Compatibility Matrix"
    )
    ap.add_argument(
        "--smoke-test",
        action="store_true",
        help="Quick smoke test on 10 bench + 20 blind ligands (does not overwrite outputs)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 4, 24),
        help="Worker processes (default: up to 24)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.smoke_test:
        for req_path in (RECEPTORS_154_DIR, RANK_154_CSV, SYMWALL_TRIMMED80_PDB, SPLITS_V2_JSON):
            if not req_path.exists():
                raise FileNotFoundError(
                    f"Missing required Stage-1 upstream artifact for full M2 run: {req_path}. "
                    "Wait for prep-hygiene ([m3-ready]) and receptor-mapper "
                    "(benchmark_splits.json)."
                )

    use_receptors_154 = RECEPTORS_154_DIR if RECEPTORS_154_DIR.exists() else None
    use_rank_csv = RANK_154_CSV if RANK_154_CSV.exists() else None
    use_symwall = SYMWALL_TRIMMED80_PDB if SYMWALL_TRIMMED80_PDB.exists() else SYMWALL_FALLBACK_PDB
    use_splits = SPLITS_V2_JSON if SPLITS_V2_JSON.exists() else SPLITS_FALLBACK_JSON

    mode_str = "SMOKE TEST" if args.smoke_test else "PRODUCTION"
    print(f"[M2] Starting Stage-1 Compatibility Matrix ({mode_str}) on {args.workers} workers...")
    print(f"[M2] Receptors 154: {use_receptors_154}, Rank CSV: {use_rank_csv}")
    print(f"[M2] Symmetry Wall: {use_symwall}, Splits: {use_splits}")

    ref_7h2o_st = gemmi.read_structure(str(RECEPTOR_7H2O))
    anchors = parse_s1_ifp_anchors(RECEPTOR_7H2O)
    symwall_xyz, _ = extract_receptor_heavy_atoms(use_symwall)
    print(f"[M2] Loaded symmetry wall: {len(symwall_xyz)} heavy atoms from {use_symwall.name}")
    if not args.smoke_test:
        assert len(symwall_xyz) == 80, (
            f"Expected exact 80 atoms in trimmed symmetry wall, got {len(symwall_xyz)}"
        )

    rec_5state, rec_154, quadrant_by_pdb, loo_lddt_by_pdb = load_receptor_pools(
        use_receptors_154, use_rank_csv, anchors["pocket_center"]
    )
    print(f"[M2] Loaded receptor pool: {len(rec_154)} P4322 receptors, 5-state={len(rec_5state)}")
    if not args.smoke_test:
        assert len(rec_154) == 154, f"Expected 154 standardized P4322 receptors, got {len(rec_154)}"

    print("[M2] Loading & bs4 (<4.0 A heavy-atom-contact CA) superposing all 187 S1 templates...")
    templates = load_all_templates_bs4(use_receptors_154, ref_7h2o_st, anchors["pocket_center"])
    bs4_shifts = [t["bs4_lig_shift_rmsd_A"] for t in templates]
    print(
        "[M2] Superposed 187/187 templates in exact <4.0 A contact-CA frame "
        f"(median lig shift vs core-CA: {np.median(bs4_shifts):.4f} A, "
        f"max: {np.max(bs4_shifts):.4f} A)"
    )

    targets_df = pd.read_csv(BENCH_TARGETS_CSV)
    assert len(targets_df) == 142, f"Expected 142 ZIKV-Bench targets, got {len(targets_df)}"
    loo_masks, leak_audit = build_loo_masks(targets_df, templates, use_splits)
    print(
        f"[M2] Verified LOO masks (v2={leak_audit['used_splits_v2_keys']}): "
        f"Crystal-LOO mean={leak_audit['crystal_loo_mean_masked']}, "
        f"Series-LOO mean={leak_audit['series_loo_mean_masked']}, "
        f"leaks=(crystal:{leak_audit['crystal_loo_leaks']}, "
        f"series:{leak_audit['series_loo_leaks']})"
    )
    if not args.smoke_test:
        assert leak_audit["used_splits_v2_keys"], "Expected benchmark_splits.json keys!"
        assert leak_audit["crystal_loo_leaks"] == 0, "Crystal-LOO leakage detected!"
        assert leak_audit["series_loo_leaks"] == 0, "Series-LOO leakage detected!"

    with BLIND_TRIAGE_JSON.open("r") as f:
        blind_json = json.load(f)
    blind_ligands = blind_json["ligands"]
    assert len(blind_ligands) == 400, f"Expected 400 blind ligands, got {len(blind_ligands)}"

    entry_to_pdb = {t["entry_id"]: t["pdb_id"] for t in templates}
    jobs: list[dict[str, Any]] = []

    bench_subset = targets_df.iloc[:10] if args.smoke_test else targets_df
    for split_name in ("crystal_loo", "series_loo"):
        for _, row in bench_subset.iterrows():
            tid = str(row["target_id"])
            forb_e = loo_masks[split_name][tid]
            forb_pdbs = {str(row["pdb_id"]).upper()} | {
                entry_to_pdb[e] for e in forb_e if e in entry_to_pdb
            }
            jobs.append(
                {
                    "dataset": f"bench142_{split_name}",
                    "split_name": split_name,
                    "query_id": tid,
                    "pdb_id": str(row["pdb_id"]).upper(),
                    "comp_id": str(row["comp_id"]).upper(),
                    "stratum": str(row["stratum"]),
                    "rscc": float(row["rscc"]) if pd.notna(row["rscc"]) else 0.75,
                    "temporal_split": str(row["temporal_split"]),
                    "blind400_weight": float(row["blind400_weight"]),
                    "smiles": str(row["smiles"]),
                    "native_complex_pdb": str(row["native_complex_pdb"]),
                    "native_ligand_sdf": str(row["native_ligand_sdf"]),
                    "forbidden_entries": sorted(forb_e),
                    "forbidden_pdbs": sorted(forb_pdbs),
                }
            )

    blind_subset = blind_ligands[:20] if args.smoke_test else blind_ligands
    for lig in blind_subset:
        jobs.append(
            {
                "dataset": "blind400",
                "split_name": "blind400",
                "query_id": str(lig["molecule_name"]),
                "smiles": str(lig["smiles"]),
                "forbidden_entries": [],
                "forbidden_pdbs": [],
            }
        )

    payload = {
        "templates": templates,
        "anchors": anchors,
        "symwall_xyz": symwall_xyz,
        "rec_5state": rec_5state,
        "rec_154": rec_154,
        "quadrant_by_pdb": quadrant_by_pdb,
        "loo_lddt_by_pdb": loo_lddt_by_pdb,
    }

    print(f"[M2] Dispatching {len(jobs)} total query jobs across {args.workers} workers...")
    bench_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    all_pair_rows: list[dict[str, Any]] = []

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(payload,)) as pool:
        for idx, res in enumerate(
            pool.imap_unordered(process_single_query, jobs, chunksize=4), start=1
        ):
            srow = res["summary_row"]
            if "split" in srow:
                bench_rows.append(srow)
            else:
                blind_rows.append(srow)
            all_pair_rows.extend(res["pair_rows"])
            if idx % 100 == 0 or idx == len(jobs):
                print(
                    f"[M2] Completed {idx}/{len(jobs)} queries "
                    f"({len(all_pair_rows)} pair rows, {time.time() - t0:.1f}s)"
                )

    bench_rows.sort(key=lambda r: (r["split"], r["target_id"]))
    blind_rows.sort(key=lambda r: r["molecule_name"])
    all_pair_rows.sort(
        key=lambda r: (r["dataset"], r["query_id"], r["template_rank"], r["mapping_idx"])
    )

    bench_df = pd.DataFrame(bench_rows)
    blind_df = pd.DataFrame(blind_rows)
    pair_df = pd.DataFrame(all_pair_rows)

    if args.smoke_test:
        print("\n[SMOKE TEST SUMMARY]")
        for sp in ("crystal_loo", "series_loo"):
            s = summarize_bench_split(bench_df, sp)
            r2d = s["pose_cliff_roc_on_top1_2d"]["2D_mcs_only"]["roc_auc"]
            r3d = s["pose_cliff_roc_on_top1_2d"]["3D_physics_composite"]["roc_auc"]
            print(
                f"  {sp}: top1_2d={s['top1_2d_hit_lt15']}/{s['n_targets']} "
                f"best_3d={s['best_3d_hit_lt15']}/{s['n_targets']} "
                f"oracle={s['oracle_top5_hit_lt15']}/{s['n_targets']} "
                f"ROC_2D={r2d} ROC_3D={r3d}"
            )
        print("  Blind sample tiers:", Counter(blind_df["tier_v2"]))
        print("  Blind sample strategies:", Counter(blind_df["assigned_strategy"]))
        print("  Blind sample 2-frag merges:", int(blind_df["is_2frag_merge_candidate"].sum()))
        print(f"  Total pair rows: {len(pair_df)}, elapsed: {time.time() - t0:.1f}s")
        return

    assert len(bench_df) == 284, f"Expected 284 bench rows (142 x 2), got {len(bench_df)}"
    assert len(blind_df) == 400, f"Expected 400 blind rows, got {len(blind_df)}"
    null_cols = [
        "molecule_name",
        "tier_v2",
        "best_template_entry_id",
        "assigned_strategy",
        "assigned_primary_receptor",
        "assigned_primary_quadrant",
        "assigned_receptor_pool",
    ]
    for col in null_cols:
        n_null = int(blind_df[col].isna().sum()) + int(
            (blind_df[col].astype(str).str.strip() == "").sum()
        )
        assert n_null == 0, f"Found {n_null} nulls/blanks in blind400 column {col}!"

    bench_df.to_csv(OUT_BENCH_CSV, index=False)
    blind_df.to_csv(OUT_BLIND_CSV, index=False)
    with gzip.open(OUT_PAIR_GZ, "wt", newline="") as gz:
        pair_df.to_csv(gz, index=False)

    # Hard post-serialization invariants on reloaded Blind-400 CSV (default pandas parsing)
    reloaded_blind = pd.read_csv(OUT_BLIND_CSV)
    total_nans = int(reloaded_blind.isna().sum().sum())
    assert total_nans == 0, f"Found {total_nans} pandas NaNs in reloaded {OUT_BLIND_CSV}!"
    assert bool(
        (
            reloaded_blind["unlocked_for_stage2"] == (reloaded_blind["unlock_reasons"] != "none")
        ).all()
    ), "Invariant violated: unlocked_for_stage2 != (unlock_reasons != 'none')!"
    assert bool(
        (
            reloaded_blind["unlocked_for_stage2"]
            == (reloaded_blind["assigned_strategy"] == "ensemble_5state")
        ).all()
    ), "Invariant violated: unlocked_for_stage2 != (assigned_strategy == 'ensemble_5state')!"
    locked_b = reloaded_blind[~reloaded_blind["unlocked_for_stage2"]]
    assert int(locked_b["flag_substructure_illusion"].sum()) == 0, (
        "Substructure-illusion fragment locked to single donor!"
    )
    locked_f2a = locked_b[locked_b["tier_v2"] == "F2a_frag_analog"]
    assert int((locked_f2a["tmpl_cov"] < 0.70).sum()) == 0, (
        "Locked F2a fragment violates tmpl_cov >= 0.70!"
    )

    blind_tier_table: dict[str, Any] = {}
    for t_name in TIER_ORDER:
        ts = blind_df[blind_df["tier_v2"] == t_name]
        n_t = len(ts)
        blind_tier_table[t_name] = {
            "n": n_t,
            "assigned_single_p4322_donor": int(
                (ts["assigned_strategy"] == "single_p4322_donor").sum()
            ),
            "assigned_5state_ensemble": int((ts["assigned_strategy"] == "ensemble_5state").sum()),
            "flagged_clash_or_strain": int(ts["flag_clash_or_strain"].sum()),
            "flagged_clash_only": int(ts["flag_clash"].sum()),
            "flagged_strain_gt15": int(ts["flag_strain_gt15"].sum()),
            "flagged_non_s1_rim": int(ts["flag_non_s1_rim"].sum()),
            "flagged_sym_wall_clash": int(ts["flag_sym_wall_clash"].sum()),
            "flagged_low_rscc": int(ts["flag_low_rscc"].sum()),
            "is_2frag_merge_candidate": int(ts["is_2frag_merge_candidate"].sum()),
            "mean_mcs_s1_cov": round(float(ts["mcs_s1_cov"].mean()), 4) if n_t else 0.0,
            "mean_mmff_strain": round(float(ts["mmff_strain_kcal"].mean()), 3) if n_t else 0.0,
            "mean_q154_min_vdw": (
                round(float(ts["best_q154_min_vdw_ratio"].mean()), 4) if n_t else 0.0
            ),
            "mean_s1_ifp_count": round(float(ts["s1_ifp_count"].mean()), 3) if n_t else 0.0,
        }

    merge_df = blind_df[blind_df["is_2frag_merge_candidate"]].sort_values(
        by="combined_2hit_cov", ascending=False
    )
    top_merges = [
        {
            "molecule_name": str(r["molecule_name"]),
            "tier_v2": str(r["tier_v2"]),
            "primary_template": str(r["best_template_entry_id"]),
            "single_cov": float(r["mcs_s1_cov"]),
            "second_parent_pdb": str(r["second_parent_pdb"]),
            "second_parent_entry_id": str(r["second_parent_entry_id"]),
            "combined_2hit_cov": float(r["combined_2hit_cov"]),
            "newly_covered_atoms": int(r["merge_newly_covered_atoms"]),
            "bridge_dist_A": float(r["merge_3d_bridge_dist_A"]),
        }
        for _, r in merge_df.head(25).iterrows()
    ]

    top_rec_counts = dict(Counter(blind_df["assigned_primary_receptor"]).most_common(25))
    summary = {
        "experiment": "M2_pairwise_compatibility_matrix",
        "scope": "Stage 1 ONLY (Starting Structure Mapping & 3D Compatibility)",
        "alignment_frame": "7H2O_openstructure_bs4_heavy_atom_contact_ca",
        "bs_radius_A": BS_RADIUS_A,
        "n_templates": len(templates),
        "n_receptors_pool": len(rec_154),
        "n_symwall_atoms": len(symwall_xyz),
        "bs4_template_shift_summary": {
            "median_lig_shift_rmsd_A": round(float(np.median(bs4_shifts)), 4),
            "p95_lig_shift_rmsd_A": round(float(np.percentile(bs4_shifts, 95)), 4),
            "max_lig_shift_rmsd_A": round(float(np.max(bs4_shifts)), 4),
            "median_n_contact_res": int(np.median([t["bs4_n_contact_res"] for t in templates])),
        },
        "loo_leakage_audit": leak_audit,
        "pair_telemetry_counts": {
            "total_rows": len(pair_df),
            "by_dataset": dict(Counter(pair_df["dataset"])),
            "mean_pairs_per_query_blind400": round(float(blind_df["n_pairs_evaluated"].mean()), 2),
        },
        "bench142_crystal_loo": summarize_bench_split(bench_df, "crystal_loo"),
        "bench142_series_loo": summarize_bench_split(bench_df, "series_loo"),
        "blind400": {
            "n_total": len(blind_df),
            "assigned_single_p4322_donor": int(
                (blind_df["assigned_strategy"] == "single_p4322_donor").sum()
            ),
            "assigned_5state_ensemble": int(
                (blind_df["assigned_strategy"] == "ensemble_5state").sum()
            ),
            "total_flagged_clash_or_strain": int(blind_df["flag_clash_or_strain"].sum()),
            "total_flagged_non_s1_rim": int(blind_df["flag_non_s1_rim"].sum()),
            "total_flagged_sym_wall_clash": int(blind_df["flag_sym_wall_clash"].sum()),
            "total_stereo_valid": int(blind_df["stereo_valid"].sum()),
            "total_chiral_unpinned": int(blind_df["chiral_unpinned"].sum()),
            "total_2frag_merge_candidates": int(blind_df["is_2frag_merge_candidate"].sum()),
            "tier_table": blind_tier_table,
            "assigned_primary_receptor_counts": top_rec_counts,
            "assigned_quadrant_counts": dict(Counter(blind_df["assigned_primary_quadrant"])),
            "top_2frag_merge_candidates": top_merges,
        },
        "inputs_sha256": {
            "s1_holo_catalog.json": sha256_file(CATALOG_JSON),
            "p4322_154_lddt_lp_rank.csv": sha256_file(use_rank_csv) if use_rank_csv else "",
            "p4322_symmetry_wall_trimmed80.pdb": sha256_file(use_symwall),
            "benchmark_splits.json": sha256_file(use_splits),
            "blind400_triage.json": sha256_file(BLIND_TRIAGE_JSON),
            "ligand_density_quality.parquet": sha256_file(RSCC_PARQUET),
        },
        "outputs_sha256": {
            "bench142_compatibility.csv": sha256_file(OUT_BENCH_CSV),
            "blind400_starting_structure_map.csv": sha256_file(OUT_BLIND_CSV),
            "compatibility_pair_telemetry.csv.gz": sha256_file(OUT_PAIR_GZ),
        },
        "elapsed_seconds": round(float(time.time() - t0), 2),
    }

    with OUT_SUMMARY_JSON.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[M2] DONE in {time.time() - t0:.1f}s! Wrote all 4 outputs under {OUT_DIR}")


if __name__ == "__main__":
    main()
