#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""
Build the clean ZIKV NS2B-NS3 S1 holo library, 5-state receptor ensemble,
P4322 symmetry-mate exclusion wall, and conserved/displaceable water reference
from raw mmCIF files in the canonical 7H2O coordinate frame.

Outputs under data/holo_library/:
  - aligned_s1_ligands/<PDB_ID>_<COMP_ID>.sdf
  - receptors/{7H2O,7IA8,7ZLC,7H26,7H1T}.pdb
  - p4322_symmetry_wall.pdb
  - p4322_symmetry_wall.json
  - water_sites.json
  - s1_holo_catalog.csv
  - s1_holo_catalog.json
  - README_AUDIT.md
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
RAW_OPENBIND_DIR = ROOT / "data" / "raw" / "openbind1_inputs" / "files"
RAW_HOMOLOG_DIR = ROOT / "data" / "raw" / "flavivirus_homolog_holo" / "files"
CCD_DIRS = [
    ROOT / "data" / "raw" / "zikv_ccd" / "files" / "ccd",
    ROOT / "data" / "raw" / "flavivirus_homolog_holo" / "files" / "ccd",
]
WATER_PARQUET = ROOT / "data" / "processed" / "conserved_water_network.parquet"

OUT_DIR = ROOT / "data" / "holo_library"
LIG_DIR = OUT_DIR / "aligned_s1_ligands"
REC_DIR = OUT_DIR / "receptors"

# 1. Strict Exclusions
EXCLUDE_NON_PROTEASE_PDBS = {"8CXG", "8CXH", "8CXI"}

# Exact 27 non-S1-only CCD blacklist
BLACKLIST_CCDS_BY_CLASS = {
    "open_ala125": {"A1H2Z", "A1H3F", "A1I16", "JVJ", "I16", "JVM"},
    "box2": {"ELQ", "A1AJ8", "YO1", "A1AJ3", "A1AJ5"},
    "p43212_trp50_lys54": {"A1EHQ", "A1CDU", "A1CDS", "A1CDR", "A1CDQ", "A1CDP", "A1JFZ"},
    "back_of_s1": {"W2M", "T1J", "A1CDO", "A1CDN", "V8N"},
    "pure_s2_s3": {"US7", "00S", "3CF", "4J5"},
}
BLACKLIST_CCDS = set().union(*BLACKLIST_CCDS_BY_CLASS.values())
assert len(BLACKLIST_CCDS) == 27

SOLVENT_BUFFER_IONS = {
    "HOH",
    "WAT",
    "DMS",
    "SO4",
    "PO4",
    "EDO",
    "GOL",
    "PEG",
    "PGE",
    "MPD",
    "ACT",
    "ACY",
    "FMT",
    "IPA",
    "EOH",
    "MES",
    "TRS",
    "CIT",
    "EPE",
    "CL",
    "NA",
    "MG",
    "ZN",
    "CA",
    "K",
    "NI",
    "BR",
    "IOD",
    "UNX",
    "UNL",
}

# Banned PanDDA/artefact receptors must never be exported into data/holo_library/receptors/.
BANNED_RECEPTOR_PDBS: frozenset[str] = frozenset({"7IAD", "7H22", "7I9Q", "7I9O"})
RECEPTOR_PDBS = ["7H2O", "7IA8", "7ZLC", "7H26", "7H1T"]
PRIMARY_5_STATE_RECEPTORS = ["7H2O", "7IA8", "7ZLC", "7H26", "7H1T"]
assert not (set(RECEPTOR_PDBS) & BANNED_RECEPTOR_PDBS)
assert not (set(PRIMARY_5_STATE_RECEPTORS) & BANNED_RECEPTOR_PDBS)

STRUCTURAL_WATERS = ["W01", "W02", "W03", "W04", "W07"]
DISPLACEABLE_WATERS = ["W28", "W34", "W31", "W37", "W38"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def list_model_cifs(directory: Path) -> list[Path]:
    files = sorted(directory.glob("pdb_*.cif.gz"))
    return [
        f
        for f in files
        if not f.name.endswith(".sf.cif.gz") and not f.name.endswith(".validation.cif.gz")
    ]


def pdb_id_from_path(path: Path) -> str:
    return path.name.replace("pdb_0000", "").replace(".cif.gz", "").upper()


def select_best_altloc_atoms(res: gemmi.Residue, heavy_only: bool = True) -> list[gemmi.Atom]:
    """Return one atom per atom name, picking highest occupancy (tie-break: blank altloc, then 'A', then lowest B)."""
    by_name: dict[str, list[gemmi.Atom]] = {}
    for atom in res:
        if heavy_only and atom.is_hydrogen():
            continue
        by_name.setdefault(atom.name, []).append(atom)
    selected: list[gemmi.Atom] = []
    for _name, atoms in by_name.items():
        if len(atoms) == 1:
            selected.append(atoms[0])
        else:
            atoms_sorted = sorted(
                atoms,
                key=lambda a: (
                    -round(a.occ, 4),
                    0 if a.altloc in ("\x00", " ", "") else (1 if a.altloc == "A" else 2),
                    a.altloc,
                    a.b_iso,
                ),
            )
            selected.append(atoms_sorted[0])
    return selected


def get_ca_pos(res: gemmi.Residue) -> gemmi.Position | None:
    cas = [a for a in res if a.name == "CA"]
    if not cas:
        return None
    cas.sort(key=lambda a: (-round(a.occ, 4), 0 if a.altloc in ("\x00", " ", "") else 1, a.altloc))
    return cas[0].pos


def align_chain_to_ref(
    ref_seq: str, poly_res: list[gemmi.Residue]
) -> tuple[dict[int, gemmi.Residue], float]:
    """Align a target polymer residue list to ref_seq using BLOSUM62 and return {ref_idx: target_residue}, pct_identity."""
    tgt_seq = gemmi.one_letter_code([r.name for r in poly_res])
    scoring = gemmi.AlignmentScoring("b")
    al = gemmi.align_string_sequences(list(ref_seq), list(tgt_seq), [], scoring)
    mapping: dict[int, gemmi.Residue] = {}
    i_ref = 0
    i_tgt = 0
    for num_str, op in re.findall(r"(\d+)([MID])", al.cigar_str()):
        n = int(num_str)
        if op == "M":
            # Skip isolated 1-2 residue islands flanking gaps (alignment edge artifacts)
            for _ in range(n):
                if n >= 3:
                    mapping[i_ref] = poly_res[i_tgt]
                i_ref += 1
                i_tgt += 1
        elif op == "I":
            i_ref += n
        elif op == "D":
            i_tgt += n
    assert i_ref == len(ref_seq) and i_tgt == len(poly_res)
    ident = (
        sum(1 for k, r in mapping.items() if gemmi.one_letter_code([r.name]) == ref_seq[k])
        / len(ref_seq)
        * 100.0
    )
    return mapping, ident


def find_protease_units(st: gemmi.Structure, seq_A: str, seq_B: str) -> list[dict[str, Any]]:
    """
    Identify all NS2B-NS3 protease heterodimer units (both unlinked two-chain and linked single-chain).
    Canonical 7H2O reference indices:
      - NS2B 50-88 (len 39): Asp83 is index 33
      - NS3 16-171 (len 156): Asp129 is index 113, Ser135 is index 119, Tyr161 is index 145
    """
    model = st[0]
    ns3_list: list[
        tuple[str, dict[int, gemmi.Residue], dict[int, gemmi.Residue] | None, float]
    ] = []
    ns2b_list: list[tuple[str, dict[int, gemmi.Residue], float]] = []

    for ch in model:
        poly = [r for r in ch if r.entity_type == gemmi.EntityType.Polymer]
        if len(poly) < 15:
            continue
        mB, idB = align_chain_to_ref(seq_B, poly)
        if idB >= 40.0 and len(mB) >= 100:
            used_ids = {id(r) for r in mB.values()}
            rem = [r for r in poly if id(r) not in used_ids]
            linked_mA = None
            if len(rem) >= 15:
                mA_rem, idA_rem = align_chain_to_ref(seq_A, rem)
                if idA_rem >= 35.0 and len(mA_rem) >= 15:
                    linked_mA = mA_rem
            ns3_list.append((ch.name, mB, linked_mA, idB))
        else:
            mA, idA = align_chain_to_ref(seq_A, poly)
            if idA >= 35.0 and len(mA) >= 15:
                ns2b_list.append((ch.name, mA, idA))

    units: list[dict[str, Any]] = []
    for chB, mB, linked_mA, idB in ns3_list:
        if linked_mA is not None:
            chA, mA = chB, linked_mA
        else:
            best_ns2b = None
            best_d = 1e9
            ptsB = [p for r in mB.values() if (p := get_ca_pos(r)) is not None]
            cB = np.mean([[p.x, p.y, p.z] for p in ptsB], axis=0) if ptsB else None
            for chA_cand, mA_cand, _ in ns2b_list:
                ptsA = [p for r in mA_cand.values() if (p := get_ca_pos(r)) is not None]
                if not ptsA or cB is None:
                    continue
                cA = np.mean([[p.x, p.y, p.z] for p in ptsA], axis=0)
                d = float(np.linalg.norm(cA - cB))
                if d < best_d:
                    best_d = d
                    best_ns2b = (chA_cand, mA_cand)
            if best_ns2b is None:
                chA, mA = None, {}
            else:
                chA, mA = best_ns2b

        s135_ca = get_ca_pos(mB[119]) if 119 in mB else None
        d83_ca = get_ca_pos(mA[33]) if 33 in mA else None
        d_closed = float(s135_ca.dist(d83_ca)) if (s135_ca and d83_ca) else None
        units.append(
            {
                "chA": chA,
                "chB": chB,
                "mA": mA,
                "mB": mB,
                "idB": idB,
                "d_closed": d_closed,
            }
        )
    return units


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


def compute_unit_to_7h2o_transform(
    unit: dict[str, Any],
    ref_A_ca: dict[int, np.ndarray],
    ref_B_ca: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Superpose unit onto canonical 7H2O using common core CAs (Chain A 50-88 + Chain B 16-171)."""
    pts_src = []
    pts_ref = []
    for idx, q_xyz in ref_A_ca.items():
        if idx in unit["mA"]:
            p = get_ca_pos(unit["mA"][idx])
            if p is not None:
                pts_src.append([p.x, p.y, p.z])
                pts_ref.append(q_xyz)
    for idx, q_xyz in ref_B_ca.items():
        if idx in unit["mB"]:
            p = get_ca_pos(unit["mB"][idx])
            if p is not None:
                pts_src.append([p.x, p.y, p.z])
                pts_ref.append(q_xyz)
    P = np.array(pts_src, dtype=np.float64)
    Q = np.array(pts_ref, dtype=np.float64)
    R, t, rmsd = kabsch_superpose(P, Q)
    # Trim extreme linker/chain-break misalignment outliers (>5.0 A) and refit cleanly
    dists = np.linalg.norm((P @ R.T + t) - Q, axis=1)
    inliers = dists <= 5.0
    if int(np.sum(inliers)) >= 100 and not np.all(inliers):
        P = P[inliers]
        Q = Q[inliers]
        R, t, rmsd = kabsch_superpose(P, Q)
    return R, t, rmsd, len(P)


def apply_nearest_image_to_pos(
    cell: gemmi.UnitCell, pos: gemmi.Position, img: gemmi.NearestImage
) -> gemmi.Position:
    """Apply the rigid crystallographic symmetry operation encoded in img to pos."""
    if img.sym_idx == 0 and img.pbc_shift == (0, 0, 0):
        return pos
    f = cell.fractionalize(pos)
    if img.sym_idx > 0:
        f = cell.images[img.sym_idx - 1].apply(f)
    f = gemmi.Fractional(
        f.x + img.pbc_shift[0],
        f.y + img.pbc_shift[1],
        f.z + img.pbc_shift[2],
    )
    return cell.orthogonalize(f)


def min_sym_dist(
    cell: gemmi.UnitCell,
    lig_atoms: list[gemmi.Atom],
    target_atoms: list[gemmi.Atom],
) -> tuple[float, gemmi.NearestImage | None]:
    """Compute symmetry-aware minimum heavy-atom distance between ligand and target atoms."""
    best_d = 1e9
    best_img = None
    for la in lig_atoms:
        for ta in target_atoms:
            img = cell.find_nearest_image(ta.pos, la.pos, gemmi.Asu.Any)
            d = img.dist()
            if d < best_d:
                best_d = d
                best_img = img
    return float(best_d), best_img


def find_ccd_file(comp_id: str) -> Path | None:
    for d in CCD_DIRS:
        p = d / f"{comp_id}.cif"
        if p.exists():
            return p
    return None


def parse_ccd_graph(
    ccd_path: Path,
) -> tuple[dict[str, tuple[str, int]], list[tuple[str, str, str, bool]]]:
    """Parse heavy atoms (symbol, formal_charge) and bonds (a1, a2, order, aromatic) from a CCD mmCIF."""
    doc = gemmi.cif.read_file(str(ccd_path))
    block = doc.sole_block()

    atoms: dict[str, tuple[str, int]] = {}
    atom_ids = list(block.find_values("_chem_comp_atom.atom_id"))
    symbols = list(block.find_values("_chem_comp_atom.type_symbol"))
    charges = list(block.find_values("_chem_comp_atom.charge"))
    for i, aid in enumerate(atom_ids):
        aid_clean = gemmi.cif.as_string(aid).strip()
        sym = gemmi.cif.as_string(symbols[i]).strip().upper()
        if sym in ("H", "D"):
            continue
        # Normalize element capitalization (e.g. CL -> Cl, BR -> Br)
        sym_norm = sym[0] + sym[1:].lower() if len(sym) > 1 else sym
        chg = 0
        if i < len(charges):
            c_str = gemmi.cif.as_string(charges[i]).strip()
            if c_str not in ("?", ".", ""):
                try:
                    chg = round(float(c_str))
                except ValueError:
                    chg = 0
        atoms[aid_clean] = (sym_norm, chg)

    bonds: list[tuple[str, str, str, bool]] = []
    b1 = list(block.find_values("_chem_comp_bond.atom_id_1"))
    b2 = list(block.find_values("_chem_comp_bond.atom_id_2"))
    bo = list(block.find_values("_chem_comp_bond.value_order"))
    ba = list(block.find_values("_chem_comp_bond.pdbx_aromatic_flag"))
    for i in range(len(b1)):
        a1 = gemmi.cif.as_string(b1[i]).strip()
        a2 = gemmi.cif.as_string(b2[i]).strip()
        if a1 not in atoms or a2 not in atoms:
            continue
        order = gemmi.cif.as_string(bo[i]).strip().upper() if i < len(bo) else "SING"
        arom = (gemmi.cif.as_string(ba[i]).strip().upper() == "Y") if i < len(ba) else False
        bonds.append((a1, a2, order, arom))

    return atoms, bonds


def build_rdkit_mol_from_ccd(
    comp_id: str,
    lig_atoms: list[gemmi.Atom],
    aligned_coords: dict[str, np.ndarray],
) -> tuple[Chem.Mol | None, str, str]:
    """
    Construct a 3D RDKit Mol with CCD bond orders and aligned crystal coordinates.
    Returns (mol, canonical_smiles, status_msg).
    """
    ccd_path = find_ccd_file(comp_id)
    if ccd_path is None:
        return None, "", f"missing_ccd:{comp_id}"

    ccd_atoms, ccd_bonds = parse_ccd_graph(ccd_path)
    [a.name.strip() for a in lig_atoms if a.name.strip() in aligned_coords]

    rw = Chem.RWMol()
    name_to_idx: dict[str, int] = {}
    for a in lig_atoms:
        aname = a.name.strip()
        if aname not in aligned_coords or aname in name_to_idx:
            continue
        if aname in ccd_atoms:
            sym, chg = ccd_atoms[aname]
        else:
            sym = a.element.name
            chg = a.charge
        atom = Chem.Atom(sym)
        atom.SetFormalCharge(chg)
        atom.SetProp("_Name", aname)
        idx = rw.AddAtom(atom)
        name_to_idx[aname] = idx

    bond_map = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
        "DELO": Chem.BondType.AROMATIC,
    }
    for a1, a2, order, arom in ccd_bonds:
        if a1 in name_to_idx and a2 in name_to_idx:
            i1, i2 = name_to_idx[a1], name_to_idx[a2]
            if rw.GetBondBetweenAtoms(i1, i2) is None:
                bt = bond_map.get(order, Chem.BondType.SINGLE)
                rw.AddBond(i1, i2, bt)
                if arom:
                    rw.GetBondBetweenAtoms(i1, i2).SetIsAromatic(True)

    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for aname, idx in name_to_idx.items():
        x, y, z = aligned_coords[aname]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)

    # Attempt strict RDKit sanitization
    status = "ok"
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc1:
        # Fallback for cleaved covalent/boron/kekulization edge cases
        try:
            mol_copy = Chem.RWMol(mol)
            # Clear aromatic flags on bonds/atoms and re-sanitize
            for b in mol_copy.GetBonds():
                if b.GetBondType() == Chem.BondType.AROMATIC:
                    b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
            for at in mol_copy.GetAtoms():
                at.SetIsAromatic(False)
            # Adjust boron formal charge if 4-coordinate neutral B
            for at in mol_copy.GetAtoms():
                if at.GetAtomicNum() == 5 and at.GetDegree() == 4 and at.GetFormalCharge() == 0:
                    at.SetFormalCharge(-1)
            mol2 = mol_copy.GetMol()
            Chem.SanitizeMol(mol2)
            mol = mol2
            status = f"ok_sanitized_fallback:{type(exc1).__name__}"
        except Exception as exc2:
            return None, "", f"sanitize_failed:{exc1} | {exc2}"

    with contextlib.suppress(Exception):
        Chem.AssignStereochemistryFrom3D(mol)

    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    # Round-trip check
    check = Chem.MolFromSmiles(smiles)
    if check is None:
        return None, "", f"smiles_roundtrip_failed:{smiles}"

    return mol, smiles, status


def write_clean_receptor_pdb(
    pdb_id: str,
    st: gemmi.Structure,
    unit: dict[str, Any],
    R: np.ndarray,
    t: np.ndarray,
    ref_st: gemmi.Structure,
    out_path: Path,
) -> dict[str, Any]:
    """
    Write aligned receptor in canonical 7H2O frame with:
      - Exact 195 residues: Chain A (50-88, 39 res) + Chain B (16-171, 156 res)
      - Single highest-occupancy altloc
      - 0 hydrogens
      - Mandatory TER records between chains
    Missing terminal residues (e.g. B:16, B:171 in 7ZLC; B:169-171 in 7H26) are grafted from 7H2O.
    """
    ref_A_map = {
        r.seqid.num: r for r in ref_st[0]["A"] if r.entity_type == gemmi.EntityType.Polymer
    }
    ref_B_map = {
        r.seqid.num: r for r in ref_st[0]["B"] if r.entity_type == gemmi.EntityType.Polymer
    }

    out_st = gemmi.Structure()
    out_st.name = pdb_id
    out_model = gemmi.Model("1")

    grafted: list[str] = []
    n_atoms = 0

    for chain_label, seq_range, unit_map, ref_map, offset in [
        ("A", range(50, 89), unit["mA"], ref_A_map, 50),
        ("B", range(16, 172), unit["mB"], ref_B_map, 16),
    ]:
        out_ch = gemmi.Chain(chain_label)
        for resnum in seq_range:
            idx = resnum - offset
            if idx in unit_map:
                src_res = unit_map[idx]
                use_transform = True
            else:
                src_res = ref_map[resnum]
                use_transform = False
                grafted.append(f"{chain_label}:{src_res.name}{resnum}")

            new_res = gemmi.Residue()
            new_res.name = src_res.name
            new_res.seqid = gemmi.SeqId(resnum, " ")
            new_res.entity_type = gemmi.EntityType.Polymer

            atoms = select_best_altloc_atoms(src_res, heavy_only=True)
            present_names = {a.name.strip() for a in atoms}
            for a in atoms:
                na = gemmi.Atom()
                na.name = a.name
                na.element = a.element
                na.occ = 1.0
                na.b_iso = a.b_iso
                na.altloc = "\x00"
                if use_transform:
                    xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) @ R.T + t
                    na.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                else:
                    na.pos = a.pos
                new_res.add_atom(na)
                n_atoms += 1
            # Graft any missing heavy sidechain atoms from canonical 7H2O reference (in 7H2O frame)
            if use_transform and resnum in ref_map:
                ref_res = ref_map[resnum]
                if ref_res.name == src_res.name:
                    for ra in select_best_altloc_atoms(ref_res, heavy_only=True):
                        if ra.name.strip() not in present_names:
                            na = gemmi.Atom()
                            na.name = ra.name
                            na.element = ra.element
                            na.occ = 1.0
                            na.b_iso = ra.b_iso
                            na.altloc = "\x00"
                            na.pos = ra.pos
                            new_res.add_atom(na)
                            n_atoms += 1
                            grafted.append(
                                f"{chain_label}:{src_res.name}{resnum}.{ra.name.strip()}"
                            )
            out_ch.add_residue(new_res)
        out_model.add_chain(out_ch)

    out_st.add_model(out_model)
    out_st.add_entity_types()
    # Write PDB with explicit TER records between chains
    pdb_text = out_st.make_pdb_string()
    # Verify TER records and 0 hydrogens
    lines = pdb_text.splitlines()
    ter_count = sum(1 for ln in lines if ln.startswith("TER"))
    assert ter_count >= 2, f"{pdb_id}: expected >=2 TER records, got {ter_count}"
    out_path.write_text(pdb_text)

    # Verify residue count by re-reading
    chk = gemmi.read_structure(str(out_path))
    n_res_a = len(chk[0]["A"])
    n_res_b = len(chk[0]["B"])
    n_h = sum(1 for ch in chk[0] for r in ch for a in r if a.is_hydrogen())
    assert n_res_a == 39 and n_res_b == 156 and (n_res_a + n_res_b) == 195
    assert n_h == 0

    return {
        "pdb_id": pdb_id,
        "path": str(out_path.relative_to(ROOT)),
        "n_residues_chain_A": n_res_a,
        "n_residues_chain_B": n_res_b,
        "n_residues_total": n_res_a + n_res_b,
        "n_heavy_atoms": n_atoms,
        "n_hydrogens": n_h,
        "n_ter_records": ter_count,
        "grafted_terminal_residues": grafted,
        "sha256": sha256_file(out_path),
    }


def build_p4322_symmetry_wall(
    ref_st: gemmi.Structure,
    p4322_lig_coords: np.ndarray,
    cutoff: float = 8.0,
) -> dict[str, Any]:
    """
    Using gemmi symmetry operations on 7H2O, extract all symmetry-mate protein heavy atoms
    within `cutoff` A of the orthosteric S1-S2 envelope (union of aligned P4322 S1 ligands).
    """
    cell = ref_st.cell
    sg = ref_st.find_spacegroup()
    ops = list(sg.operations())

    # Collect 7H2O protein heavy atoms (single highest-occupancy altloc, 0 H)
    prot_atoms: list[tuple[str, str, int, str, gemmi.Element, float, gemmi.Fractional]] = []
    for ch_name in ("A", "B"):
        for r in ref_st[0][ch_name]:
            if r.entity_type != gemmi.EntityType.Polymer:
                continue
            for a in select_best_altloc_atoms(r, heavy_only=True):
                prot_atoms.append(
                    (
                        ch_name,
                        r.name,
                        r.seqid.num,
                        a.name,
                        a.element,
                        a.b_iso,
                        cell.fractionalize(a.pos),
                    )
                )

    env_min = p4322_lig_coords.min(axis=0) - cutoff - 2.0
    env_max = p4322_lig_coords.max(axis=0) + cutoff + 2.0

    # Iterate over all non-identity symmetry mates in [-1, 0, 1]^3
    mate_hits: list[dict[str, Any]] = []
    chain_letters = "CDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    out_st = gemmi.Structure()
    out_st.name = "7H2O_P4322_SYMWALL"
    out_model = gemmi.Model("1")
    chain_idx = 0

    total_atoms = 0
    residue_summary: list[dict[str, Any]] = []

    for op_idx, op in enumerate(ops):
        op_triplet = op.triplet()
        is_ident_op = op_idx == 0
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                for sz in (-1, 0, 1):
                    if is_ident_op and sx == 0 and sy == 0 and sz == 0:
                        continue
                    # Transform all protein atoms for this symmetry mate
                    coords = np.empty((len(prot_atoms), 3), dtype=np.float64)
                    for i, (_, _, _, _, _, _, frac) in enumerate(prot_atoms):
                        ft = op.apply_to_xyz([frac.x, frac.y, frac.z])
                        pos = cell.orthogonalize(
                            gemmi.Fractional(ft[0] + sx, ft[1] + sy, ft[2] + sz)
                        )
                        coords[i] = (pos.x, pos.y, pos.z)

                    # Fast bounding-box prefilter
                    in_box = np.all((coords >= env_min) & (coords <= env_max), axis=1)
                    cand_indices = np.where(in_box)[0]
                    if len(cand_indices) == 0:
                        continue

                    # Exact distance to ligand union envelope
                    cand_coords = coords[cand_indices]
                    # Compute min distance from each cand atom to p4322_lig_coords
                    diff = cand_coords[:, None, :] - p4322_lig_coords[None, :, :]
                    dists = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
                    keep_mask = dists <= cutoff
                    if not np.any(keep_mask):
                        continue

                    kept_indices = cand_indices[keep_mask]
                    kept_dists = dists[keep_mask]

                    # Group kept atoms by original chain & residue
                    by_orig_chain: dict[str, dict[int, list[tuple[int, float]]]] = {}
                    for idx_a, d_a in zip(kept_indices, kept_dists, strict=False):
                        orig_ch, rname, rnum, aname, elem, biso, _ = prot_atoms[idx_a]
                        by_orig_chain.setdefault(orig_ch, {}).setdefault(rnum, []).append(
                            (int(idx_a), float(d_a))
                        )

                    for orig_ch in sorted(by_orig_chain.keys()):
                        out_ch_id = chain_letters[chain_idx % len(chain_letters)]
                        chain_idx += 1
                        out_ch = gemmi.Chain(out_ch_id)
                        mate_res_list = []
                        for rnum in sorted(by_orig_chain[orig_ch].keys()):
                            atom_entries = by_orig_chain[orig_ch][rnum]
                            rname = prot_atoms[atom_entries[0][0]][1]
                            new_res = gemmi.Residue()
                            new_res.name = rname
                            new_res.seqid = gemmi.SeqId(rnum, " ")
                            new_res.entity_type = gemmi.EntityType.Polymer
                            min_d_res = 1e9
                            for idx_a, d_a in atom_entries:
                                _, _, _, aname, elem, biso, _ = prot_atoms[idx_a]
                                x, y, z = coords[idx_a]
                                na = gemmi.Atom()
                                na.name = aname
                                na.element = elem
                                na.occ = 1.0
                                na.b_iso = biso
                                na.pos = gemmi.Position(float(x), float(y), float(z))
                                new_res.add_atom(na)
                                total_atoms += 1
                                if d_a < min_d_res:
                                    min_d_res = d_a
                            out_ch.add_residue(new_res)
                            res_info = {
                                "wall_chain_id": out_ch_id,
                                "source_chain": orig_ch,
                                "res_name": rname,
                                "res_seq": rnum,
                                "sym_op": op_triplet,
                                "cell_shift": [sx, sy, sz],
                                "n_atoms_within_cutoff": len(atom_entries),
                                "min_dist_to_p4322_envelope_A": round(min_d_res, 3),
                            }
                            mate_res_list.append(res_info)
                            residue_summary.append(res_info)
                        out_model.add_chain(out_ch)
                        mate_hits.append(
                            {
                                "wall_chain_id": out_ch_id,
                                "source_chain": orig_ch,
                                "sym_op": op_triplet,
                                "cell_shift": [sx, sy, sz],
                                "n_residues": len(mate_res_list),
                                "n_atoms": sum(r["n_atoms_within_cutoff"] for r in mate_res_list),
                            }
                        )

    out_st.add_model(out_model)
    out_st.add_entity_types()
    wall_pdb_path = OUT_DIR / "p4322_symmetry_wall.pdb"
    wall_pdb_path.write_text(out_st.make_pdb_string())

    wall_json = {
        "reference_pdb": "7H2O",
        "space_group": ref_st.spacegroup_hm,
        "unit_cell": [
            round(cell.a, 4),
            round(cell.b, 4),
            round(cell.c, 4),
            round(cell.alpha, 2),
            round(cell.beta, 2),
            round(cell.gamma, 2),
        ],
        "cutoff_angstrom": cutoff,
        "n_p4322_ligand_envelope_atoms": len(p4322_lig_coords),
        "n_symmetry_mates": len(mate_hits),
        "n_residues": len(residue_summary),
        "n_heavy_atoms": total_atoms,
        "pdb_path": str(wall_pdb_path.relative_to(ROOT)),
        "pdb_sha256": sha256_file(wall_pdb_path),
        "symmetry_mates": mate_hits,
        "residues": residue_summary,
    }
    wall_json_path = OUT_DIR / "p4322_symmetry_wall.json"
    wall_json_path.write_text(json.dumps(wall_json, indent=2) + "\n")
    return wall_json


def build_water_sites_json(
    ref_st: gemmi.Structure,
    ref_A_ca: dict[int, np.ndarray],
    ref_B_ca: dict[int, np.ndarray],
    seq_A: str,
    seq_B: str,
) -> dict[str, Any]:
    """
    Transform conserved structural exclusion waters (W01, W02, W03, W04, W07) and
    displaceable pharmacophore waters (W28, W34, W31, W37, W38) into the canonical 7H2O frame
    via 29HN -> 7H2O common-core CA superposition, and cross-check against 7H2O crystallographic HOH.
    """
    st_29hn = gemmi.read_structure(str(RAW_OPENBIND_DIR / "pdb_000029hn.cif.gz"))
    units_29hn = find_protease_units(st_29hn, seq_A, seq_B)
    R_29, t_29, rmsd_29, n_ca_29 = compute_unit_to_7h2o_transform(units_29hn[0], ref_A_ca, ref_B_ca)

    hoh_7h2o = np.array(
        [
            [a.pos.x, a.pos.y, a.pos.z]
            for ch in ref_st[0]
            for r in ch
            if r.name == "HOH"
            for a in r
            if a.element.name == "O"
        ],
        dtype=np.float64,
    )

    df = pd.read_parquet(WATER_PARQUET)
    df_by_id = df.set_index("water_cluster_id")

    def format_water(wid: str, category: str) -> dict[str, Any]:
        row = df_by_id.loc[wid]
        xyz_29 = np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
        xyz_7h2o = xyz_29 @ R_29.T + t_29
        d_7h2o = float(np.min(np.linalg.norm(hoh_7h2o - xyz_7h2o, axis=1)))
        return {
            "water_id": wid,
            "category": category,
            "x": round(float(xyz_7h2o[0]), 4),
            "y": round(float(xyz_7h2o[1]), 4),
            "z": round(float(xyz_7h2o[2]), 4),
            "nearest_7h2o_hoh_dist_A": round(d_7h2o, 3),
            "conservation_pct": round(float(row["conservation_pct"]), 2),
            "displacement_pct": round(float(row["displacement_pct"]), 2),
            "bridging_pct": round(float(row["bridging_pct"]), 2),
            "mean_b_factor": round(float(row["mean_b_factor"]), 2),
            "hbond_partners": str(row["hbond_partners"]),
            "functional_role": str(row["functional_role"]),
        }

    structural = [format_water(w, "structural_exclusion") for w in STRUCTURAL_WATERS]
    displaceable = [format_water(w, "displaceable_pharmacophore") for w in DISPLACEABLE_WATERS]

    payload = {
        "reference_frame": "7H2O",
        "source_transform": {
            "from_pdb": "29HN",
            "to_pdb": "7H2O",
            "n_common_core_ca": n_ca_29,
            "superpose_ca_rmsd_A": round(rmsd_29, 4),
        },
        "structural_exclusion_waters": structural,
        "displaceable_pharmacophore_waters": displaceable,
        "all_sites": {w["water_id"]: w for w in (structural + displaceable)},
    }
    out_path = OUT_DIR / "water_sites.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        description=(
            "Build the clean ZIKV NS2B-NS3 S1 holo library, 5-state receptor ensemble, "
            "P4322 symmetry wall, and conserved water sites under data/holo_library/."
        )
    ).parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LIG_DIR.mkdir(parents=True, exist_ok=True)
    REC_DIR.mkdir(parents=True, exist_ok=True)

    # Clean stale SDFs in aligned_s1_ligands so rebuild is exact
    for old_sdf in LIG_DIR.glob("*.sdf"):
        old_sdf.unlink()

    # Load canonical 7H2O reference
    ref_path = RAW_OPENBIND_DIR / "pdb_00007h2o.cif.gz"
    ref_st = gemmi.read_structure(str(ref_path))
    ref_A_res = [r for r in ref_st[0]["A"] if r.entity_type == gemmi.EntityType.Polymer]
    ref_B_res = [r for r in ref_st[0]["B"] if r.entity_type == gemmi.EntityType.Polymer]
    assert len(ref_A_res) == 39 and ref_A_res[0].seqid.num == 50 and ref_A_res[-1].seqid.num == 88
    assert len(ref_B_res) == 156 and ref_B_res[0].seqid.num == 16 and ref_B_res[-1].seqid.num == 171

    seq_A = gemmi.one_letter_code([r.name for r in ref_A_res])
    seq_B = gemmi.one_letter_code([r.name for r in ref_B_res])
    ref_A_ca = {
        i: np.array([p.x, p.y, p.z], dtype=np.float64)
        for i, r in enumerate(ref_A_res)
        if (p := get_ca_pos(r)) is not None
    }
    ref_B_ca = {
        i: np.array([p.x, p.y, p.z], dtype=np.float64)
        for i, r in enumerate(ref_B_res)
        if (p := get_ca_pos(r)) is not None
    }

    # Process all 237 raw openbind1_inputs mmCIFs
    openbind_files = list_model_cifs(RAW_OPENBIND_DIR)
    exclusion_counts = Counter()
    exclusion_details: list[dict[str, Any]] = []
    catalog_rows: list[dict[str, Any]] = []
    p4322_lig_pts_list: list[np.ndarray] = []
    stripped_secondary_copies: list[dict[str, Any]] = []
    receptor_audits: dict[str, dict[str, Any]] = {}

    for cif_path in openbind_files:
        pdb_id = pdb_id_from_path(cif_path)
        if pdb_id in EXCLUDE_NON_PROTEASE_PDBS:
            exclusion_counts["non_protease_cryoem"] += 1
            exclusion_details.append({"pdb_id": pdb_id, "reason": "non_protease_cryoem"})
            continue

        st = gemmi.read_structure(str(cif_path))
        sg_hm = st.spacegroup_hm.strip() or "UNKNOWN"
        units = find_protease_units(st, seq_A, seq_B)
        closed_units = [u for u in units if u["d_closed"] is not None and u["d_closed"] <= 16.0]

        if not closed_units:
            exclusion_counts["open_or_missing_ns2b"] += 1
            exclusion_details.append(
                {
                    "pdb_id": pdb_id,
                    "space_group": sg_hm,
                    "reason": "open_or_missing_ns2b",
                    "d_closed_values": [
                        round(u["d_closed"], 3) if u["d_closed"] is not None else None
                        for u in units
                    ],
                }
            )
            continue

        # Extract receptor if in RECEPTOR_PDBS (using primary closed unit 0)
        if pdb_id in RECEPTOR_PDBS:
            R_rec, t_rec, rmsd_rec, nca_rec = compute_unit_to_7h2o_transform(
                closed_units[0], ref_A_ca, ref_B_ca
            )
            rec_info = write_clean_receptor_pdb(
                pdb_id, st, closed_units[0], R_rec, t_rec, ref_st, REC_DIR / f"{pdb_id}.pdb"
            )
            rec_info["superpose_ca_rmsd_A"] = round(rmsd_rec, 4)
            rec_info["n_common_core_ca"] = nca_rec
            rec_info["d_s135_d83_A"] = round(float(closed_units[0]["d_closed"]), 3)
            rec_info["space_group"] = sg_hm
            rec_info["is_primary_5_state"] = pdb_id in PRIMARY_5_STATE_RECEPTORS
            receptor_audits[pdb_id] = rec_info

        # Gather non-solvent ligands
        all_ligs = [
            (ch.name, r)
            for ch in st[0]
            for r in ch
            if r.entity_type == gemmi.EntityType.NonPolymer and r.name not in SOLVENT_BUFFER_IONS
        ]
        if not all_ligs:
            exclusion_counts["apo_no_ligand"] += 1
            exclusion_details.append(
                {"pdb_id": pdb_id, "space_group": sg_hm, "reason": "apo_no_ligand"}
            )
            continue

        non_bl_ligs = [(cn, r) for cn, r in all_ligs if r.name not in BLACKLIST_CCDS]
        bl_dropped = [r.name for _, r in all_ligs if r.name in BLACKLIST_CCDS]
        if not non_bl_ligs:
            exclusion_counts["blacklisted_non_s1_ccd"] += 1
            exclusion_details.append(
                {
                    "pdb_id": pdb_id,
                    "space_group": sg_hm,
                    "reason": "blacklisted_non_s1_ccd",
                    "blacklisted_ccds": sorted(set(bl_dropped)),
                }
            )
            continue

        # Evaluate symmetry-aware S1 orthosteric distance for every ligand copy against every closed unit
        candidates_by_ccd: dict[str, list[dict[str, Any]]] = {}
        for cn, lig_res in non_bl_ligs:
            lig_atoms = select_best_altloc_atoms(lig_res, heavy_only=True)
            if not lig_atoms:
                continue
            best_unit_eval = None
            for ui, u in enumerate(closed_units):
                r_d129 = u["mB"].get(113)
                r_y161 = u["mB"].get(145)
                r_s135 = u["mB"].get(119)
                d129_od = (
                    [a for a in select_best_altloc_atoms(r_d129, True) if a.name in ("OD1", "OD2")]
                    if r_d129
                    else []
                )
                y161_ha = select_best_altloc_atoms(r_y161, True) if r_y161 else []
                s135_ha = select_best_altloc_atoms(r_s135, True) if r_s135 else []

                sd_d129, img_d129 = min_sym_dist(st.cell, lig_atoms, d129_od)
                sd_y161, img_y161 = min_sym_dist(st.cell, lig_atoms, y161_ha)
                sd_s135, img_s135 = min_sym_dist(st.cell, lig_atoms, s135_ha)

                passes = (sd_d129 <= 7.0) or (sd_y161 <= 5.5 and sd_s135 <= 7.5)
                # Pick anchor symmetry image from the closest S1 contact
                if sd_d129 <= sd_y161 and img_d129 is not None:
                    best_img = img_d129
                elif img_y161 is not None:
                    best_img = img_y161
                else:
                    best_img = img_s135

                mean_occ = float(np.mean([a.occ for a in lig_atoms]))
                mean_bfac = float(np.mean([a.b_iso for a in lig_atoms]))
                # Score prioritizes deep S1 orthosteric occupancy (close to Y161 + S135 + D129, primary ASU)
                cleft_score = sd_y161 + sd_s135 + 0.5 * sd_d129
                ev = {
                    "comp_id": lig_res.name,
                    "chain_id": cn,
                    "res_seq": int(lig_res.seqid.num),
                    "unit_idx": ui,
                    "unit": u,
                    "lig_res": lig_res,
                    "lig_atoms": lig_atoms,
                    "sd_d129_od": sd_d129,
                    "sd_y161": sd_y161,
                    "sd_s135": sd_s135,
                    "passes": passes,
                    "best_img": best_img,
                    "sym_idx": int(best_img.sym_idx) if best_img is not None else 0,
                    "pbc_shift": list(best_img.pbc_shift) if best_img is not None else [0, 0, 0],
                    "mean_occ": mean_occ,
                    "mean_bfac": mean_bfac,
                    "cleft_score": cleft_score,
                }
                if best_unit_eval is None or (ev["passes"], -ev["cleft_score"]) > (
                    best_unit_eval["passes"],
                    -best_unit_eval["cleft_score"],
                ):
                    best_unit_eval = ev

            assert best_unit_eval is not None
            if best_unit_eval["passes"]:
                candidates_by_ccd.setdefault(lig_res.name, []).append(best_unit_eval)
            else:
                stripped_secondary_copies.append(
                    {
                        "pdb_id": pdb_id,
                        "comp_id": lig_res.name,
                        "chain_id": cn,
                        "res_seq": int(lig_res.seqid.num),
                        "reason": "failed_s1_distance_filter",
                        "sd_d129_od": round(best_unit_eval["sd_d129_od"], 3),
                        "sd_y161": round(best_unit_eval["sd_y161"], 3),
                        "sd_s135": round(best_unit_eval["sd_s135"], 3),
                    }
                )

        if not candidates_by_ccd:
            exclusion_counts["failed_s1_distance_filter"] += 1
            exclusion_details.append(
                {
                    "pdb_id": pdb_id,
                    "space_group": sg_hm,
                    "reason": "failed_s1_distance_filter",
                    "ccds": sorted({r.name for _, r in non_bl_ligs}),
                }
            )
            continue

        # For each passing CCD in this PDB, select the canonical S1 orthosteric copy
        for comp_id in sorted(candidates_by_ccd.keys()):
            cands = candidates_by_ccd[comp_id]
            cands.sort(
                key=lambda e: (
                    0 if e["sym_idx"] == 0 else 1,
                    round(e["cleft_score"], 3),
                    -round(e["mean_occ"], 3),
                    e["mean_bfac"],
                )
            )
            best = cands[0]
            for extra in cands[1:]:
                stripped_secondary_copies.append(
                    {
                        "pdb_id": pdb_id,
                        "comp_id": comp_id,
                        "chain_id": extra["chain_id"],
                        "res_seq": extra["res_seq"],
                        "reason": "secondary_copy_deduplicated",
                        "sd_d129_od": round(extra["sd_d129_od"], 3),
                        "sd_y161": round(extra["sd_y161"], 3),
                        "sd_s135": round(extra["sd_s135"], 3),
                        "sym_idx": extra["sym_idx"],
                    }
                )

            unit = best["unit"]
            R, t, rmsd, n_ca = compute_unit_to_7h2o_transform(unit, ref_A_ca, ref_B_ca)

            # Transform ligand atoms: first symmetry image into primary unit, then (R, t) into 7H2O frame
            aligned_coords: dict[str, np.ndarray] = {}
            pts_arr = []
            for a in best["lig_atoms"]:
                pos_sym = apply_nearest_image_to_pos(st.cell, a.pos, best["best_img"])
                xyz = np.array([pos_sym.x, pos_sym.y, pos_sym.z], dtype=np.float64) @ R.T + t
                aligned_coords[a.name.strip()] = xyz
                pts_arr.append(xyz)

            mol, smiles, rdkit_status = build_rdkit_mol_from_ccd(
                comp_id, best["lig_atoms"], aligned_coords
            )
            assert mol is not None, f"RDKit failed for {pdb_id}_{comp_id}: {rdkit_status}"

            mol.SetProp("_Name", f"{pdb_id}_{comp_id}")
            mol.SetProp("PDB_ID", pdb_id)
            mol.SetProp("COMP_ID", comp_id)
            mol.SetProp("SPACE_GROUP", sg_hm)
            mol.SetProp("CANONICAL_SMILES", smiles)
            mol.SetProp("CHAIN_ID", best["chain_id"])
            mol.SetProp("RES_SEQ", str(best["res_seq"]))
            mol.SetProp("SYM_IDX", str(best["sym_idx"]))
            mol.SetProp("SD_D129_OD", f"{best['sd_d129_od']:.3f}")
            mol.SetProp("SD_Y161", f"{best['sd_y161']:.3f}")
            mol.SetProp("SD_S135", f"{best['sd_s135']:.3f}")
            mol.SetProp("D_S135_D83_CA", f"{unit['d_closed']:.3f}")
            mol.SetProp("SUPERPOSE_CA_RMSD", f"{rmsd:.4f}")
            mol.SetProp("HEAVY_ATOMS", str(mol.GetNumHeavyAtoms()))

            sdf_path = LIG_DIR / f"{pdb_id}_{comp_id}.sdf"
            writer = Chem.SDWriter(str(sdf_path))
            writer.write(mol)
            writer.close()

            # Verify written SDF re-reads and sanitizes cleanly in RDKit
            suppl = Chem.SDMolSupplier(str(sdf_path), sanitize=True, removeHs=False)
            chk_mol = suppl[0] if len(suppl) > 0 else None
            rdkit_ok = chk_mol is not None

            if sg_hm == "P 43 2 2":
                p4322_lig_pts_list.append(np.array(pts_arr, dtype=np.float64))

            catalog_rows.append(
                {
                    "entry_id": f"{pdb_id}_{comp_id}",
                    "pdb_id": pdb_id,
                    "comp_id": comp_id,
                    "source_dataset": "openbind1_inputs",
                    "space_group": sg_hm,
                    "ns2b_chain": unit["chA"],
                    "ns3_chain": unit["chB"],
                    "lig_chain": best["chain_id"],
                    "lig_res_seq": best["res_seq"],
                    "sym_idx": best["sym_idx"],
                    "d_s135_d83_ca_A": round(float(unit["d_closed"]), 3),
                    "superpose_ca_rmsd_A": round(rmsd, 4),
                    "n_common_core_ca": n_ca,
                    "sd_d129_od_A": round(best["sd_d129_od"], 3),
                    "sd_y161_A": round(best["sd_y161"], 3),
                    "sd_s135_A": round(best["sd_s135"], 3),
                    "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                    "mean_occ": round(best["mean_occ"], 3),
                    "mean_bfac": round(best["mean_bfac"], 2),
                    "canonical_smiles": smiles,
                    "rdkit_sanitizable": rdkit_ok,
                    "rdkit_status": rdkit_status,
                    "sdf_path": str(sdf_path.relative_to(ROOT)),
                    "sdf_sha256": sha256_file(sdf_path),
                }
            )

    # Tag flavivirus_homolog_holo structures for reference audit
    homolog_ref: list[dict[str, Any]] = []
    for cif_path in list_model_cifs(RAW_HOMOLOG_DIR):
        pdb_id = pdb_id_from_path(cif_path)
        st = gemmi.read_structure(str(cif_path))
        sg_hm = st.spacegroup_hm.strip() or "UNKNOWN"
        units = find_protease_units(st, seq_A, seq_B)
        hets = sorted(
            {
                r.name
                for ch in st[0]
                for r in ch
                if r.entity_type == gemmi.EntityType.NonPolymer
                and r.name not in SOLVENT_BUFFER_IONS
            }
        )
        bl_hits = [c for c in hets if c in BLACKLIST_CCDS]
        homolog_ref.append(
            {
                "pdb_id": pdb_id,
                "source_dataset": "flavivirus_homolog_holo",
                "space_group": sg_hm,
                "non_solvent_ccds": hets,
                "blacklisted_ccds": bl_hits,
                "d_closed_values": [
                    round(u["d_closed"], 3) if u["d_closed"] is not None else None for u in units
                ],
                "note": "Non-ZIKV flavivirus homolog (reference-tagged only; excluded from clean ZIKV S1 holo library)",
            }
        )

    # 4. Build P4322 Crystal Symmetry-Mate Exclusion Wall
    p4322_union_pts = np.vstack(p4322_lig_pts_list)
    wall_json = build_p4322_symmetry_wall(ref_st, p4322_union_pts, cutoff=8.0)

    # 5. Build Conserved & Displaceable Water Reference
    water_json = build_water_sites_json(ref_st, ref_A_ca, ref_B_ca, seq_A, seq_B)

    # 6. Write Audit Outputs (CSV, JSON, README_AUDIT.md)
    csv_path = OUT_DIR / "s1_holo_catalog.csv"
    fieldnames = list(catalog_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(catalog_rows)

    sg_breakdown = dict(Counter(r["space_group"] for r in catalog_rows).most_common())
    unique_pdbs = sorted({r["pdb_id"] for r in catalog_rows})
    unique_ccds = sorted({r["comp_id"] for r in catalog_rows})
    unique_smiles = sorted({r["canonical_smiles"] for r in catalog_rows})
    n_rdkit_ok = sum(1 for r in catalog_rows if r["rdkit_sanitizable"])
    smiles_sanity_rate = n_rdkit_ok / len(catalog_rows) * 100.0 if catalog_rows else 0.0

    catalog_json_payload = {
        "summary": {
            "raw_openbind1_mmcif_count": len(openbind_files),
            "raw_homolog_mmcif_count": len(homolog_ref),
            "exclusion_counts": dict(exclusion_counts),
            "clean_zikv_s1_holo_entries": len(catalog_rows),
            "clean_zikv_s1_holo_unique_pdbs": len(unique_pdbs),
            "clean_zikv_s1_holo_unique_ccds": len(unique_ccds),
            "clean_zikv_s1_holo_unique_smiles": len(unique_smiles),
            "space_group_breakdown_entries": sg_breakdown,
            "space_group_breakdown_pdbs": dict(
                Counter(
                    {r["pdb_id"]: r["space_group"] for r in catalog_rows}.values()
                ).most_common()
            ),
            "rdkit_sanitizable_count": n_rdkit_ok,
            "smiles_sanity_rate_pct": round(smiles_sanity_rate, 2),
            "stripped_secondary_or_non_s1_copies": len(stripped_secondary_copies),
            "p4322_symmetry_wall_residues": wall_json["n_residues"],
            "p4322_symmetry_wall_heavy_atoms": wall_json["n_heavy_atoms"],
            "n_receptors_extracted": len(receptor_audits),
            "n_water_sites": len(water_json["all_sites"]),
        },
        "receptors": receptor_audits,
        "p4322_symmetry_wall": {
            "pdb_path": wall_json["pdb_path"],
            "pdb_sha256": wall_json["pdb_sha256"],
            "n_symmetry_mates": wall_json["n_symmetry_mates"],
            "n_residues": wall_json["n_residues"],
            "n_heavy_atoms": wall_json["n_heavy_atoms"],
        },
        "water_sites_summary": {
            "path": "data/holo_library/water_sites.json",
            "sha256": sha256_file(OUT_DIR / "water_sites.json"),
            "structural_exclusion": STRUCTURAL_WATERS,
            "displaceable_pharmacophore": DISPLACEABLE_WATERS,
        },
        "exclusions": exclusion_details,
        "stripped_secondary_copies": stripped_secondary_copies,
        "homolog_reference": homolog_ref,
        "entries": catalog_rows,
    }
    json_path = OUT_DIR / "s1_holo_catalog.json"
    json_path.write_text(json.dumps(catalog_json_payload, indent=2) + "\n")

    # Compute key file checksums for README_AUDIT.md
    key_files = [
        csv_path,
        json_path,
        OUT_DIR / "p4322_symmetry_wall.pdb",
        OUT_DIR / "p4322_symmetry_wall.json",
        OUT_DIR / "water_sites.json",
        *[REC_DIR / f"{p}.pdb" for p in RECEPTOR_PDBS],
    ]

    # Build README_AUDIT.md
    sg_pdb_counts = catalog_json_payload["summary"]["space_group_breakdown_pdbs"]
    md_lines = [
        "# Clean ZIKV NS2B-NS3 S1 Holo Library & Receptor Ensemble — Audit Report",
        "",
        "Generated from raw mmCIFs (`data/raw/openbind1_inputs/files/` + reference-tagged `data/raw/flavivirus_homolog_holo/files/`) via `scripts/build_holo_library.py` in the canonical **`7H2O`** coordinate frame.",
        "",
        "## 1. Exact Counts & Exclusion Funnel",
        "",
        "| Stage / Category | Count |",
        "|---|---:|",
        f"| Raw `openbind1_inputs` mmCIFs scanned | **{len(openbind_files)}** |",
        f"| Excluded: Non-protease Fab/Envelope cryo-EM (`8CXG`, `8CXH`, `8CXI`) | {exclusion_counts['non_protease_cryoem']} |",
        f"| Excluded: Open-NS2B (`d(Ser135_CA, Asp83_CA) > 16.0 A`) or missing NS2B hairpin | {exclusion_counts['open_or_missing_ns2b']} |",
        f"| Excluded: Apo closed structures (no non-solvent ligand) | {exclusion_counts['apo_no_ligand']} |",
        f"| Excluded: All ligands in 27-CCD non-S1 blacklist | {exclusion_counts['blacklisted_non_s1_ccd']} |",
        f"| Excluded: Failed symmetry-aware S1 orthosteric distance filter | {exclusion_counts['failed_s1_distance_filter']} |",
        f"| **Clean Closed ZIKV S1 Holo Unique PDBs** | **{len(unique_pdbs)}** |",
        f"| **Clean Closed ZIKV S1 Holo Aligned Ligand SDFs (`<PDB>_<COMP>.sdf`)** | **{len(catalog_rows)}** |",
        f"| Unique CCDs in Clean S1 Holo Library | {len(unique_ccds)} |",
        f"| Unique Canonical SMILES in Clean S1 Holo Library | {len(unique_smiles)} |",
        f"| RDKit-Sanitizable SDF & SMILES Sanity Rate | **{n_rdkit_ok}/{len(catalog_rows)} ({smiles_sanity_rate:.2f}%)** |",
        f"| Secondary / Non-S1 Copies Stripped (dual-site & multi-ASU deduplication) | {len(stripped_secondary_copies)} |",
        f"| Reference-Tagged Non-ZIKV Flavivirus Homologs (`flavivirus_homolog_holo`) | {len(homolog_ref)} |",
        "",
        "## 2. Space-Group Breakdown (Clean Closed ZIKV S1 Holo)",
        "",
        "| Space Group | Unique PDBs | Aligned Ligand SDFs |",
        "|---|---:|---:|",
    ]
    for sg, n_ent in sg_breakdown.items():
        md_lines.append(f"| `{sg}` | {sg_pdb_counts.get(sg, 0)} | {n_ent} |")

    md_lines += [
        "",
        "## 3. 5-State Holo Receptor Ensemble",
        "",
        "All receptors are aligned to canonical `7H2O` (Chain A `50-88` + Chain B `16-171`), single highest-occupancy altloc, `0` hydrogens, mandatory `TER` records between chains, exact `195` residues.",
        "",
        "| PDB | Role | Space Group | `d(S135,D83)` (A) | CA RMSD to 7H2O (A) | Residues (A+B) | Heavy Atoms | H | TER | Grafted Termini |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in RECEPTOR_PDBS:
        r = receptor_audits[p]
        role = "5-state ensemble" if r["is_primary_5_state"] else "reference"
        graft_str = (
            ", ".join(r["grafted_terminal_residues"]) if r["grafted_terminal_residues"] else "none"
        )
        md_lines.append(
            f"| `{p}` | {role} | `{r['space_group']}` | {r['d_s135_d83_A']:.3f} | {r['superpose_ca_rmsd_A']:.4f} | "
            f"{r['n_residues_total']} ({r['n_residues_chain_A']}+{r['n_residues_chain_B']}) | {r['n_heavy_atoms']} | "
            f"{r['n_hydrogens']} | {r['n_ter_records']} | {graft_str} |"
        )

    md_lines += [
        "",
        "## 4. `P 43 2 2` Crystal Symmetry-Mate Exclusion Wall (`7H2O`, <= 8.0 A of `P4322` S1 Ligand Union)",
        "",
        f"- `P 43 2 2` S1 ligand union envelope atoms: **{wall_json['n_p4322_ligand_envelope_atoms']}**",
        f"- Symmetry-mate chain segments within 8.0 A: **{wall_json['n_symmetry_mates']}**",
        f"- Symmetry-mate residues within 8.0 A: **{wall_json['n_residues']}**",
        f"- Symmetry-mate heavy atoms within 8.0 A: **{wall_json['n_heavy_atoms']}**",
        "",
        "| Wall Chain | Source Chain | Sym Op | Cell Shift | Residues | Heavy Atoms |",
        "|---|---|---|---|---:|---:|",
    ]
    for m in wall_json["symmetry_mates"]:
        md_lines.append(
            f"| `{m['wall_chain_id']}` | `{m['source_chain']}` | `{m['sym_op']}` | `{m['cell_shift']}` | {m['n_residues']} | {m['n_atoms']} |"
        )

    md_lines += [
        "",
        "## 5. Conserved & Displaceable Water Reference (`7H2O` Frame)",
        "",
        f"Transformed from `29HN` -> `7H2O` (`{water_json['source_transform']['n_common_core_ca']}` common core CAs, RMSD `{water_json['source_transform']['superpose_ca_rmsd_A']:.4f} A`).",
        "",
        "| Water ID | Category | x (A) | y (A) | z (A) | Nearest 7H2O HOH (A) | Conservation % | Displacement % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for w in (
        water_json["structural_exclusion_waters"] + water_json["displaceable_pharmacophore_waters"]
    ):
        md_lines.append(
            f"| `{w['water_id']}` | `{w['category']}` | {w['x']:.3f} | {w['y']:.3f} | {w['z']:.3f} | "
            f"{w['nearest_7h2o_hoh_dist_A']:.3f} | {w['conservation_pct']:.1f}% | {w['displacement_pct']:.1f}% |"
        )

    md_lines += [
        "",
        "## 6. Dual-Site PDB Verification (`7H1L`, `7H22`, `7H2A`, `7H2K`, `7H2P`, `7H2C`, `7H2R`)",
        "",
        "| PDB | Kept S1 Copy (`chain:resseq comp`) | `sd_d129_od` (A) | `sd_y161` (A) | `sd_s135` (A) | Stripped Copies |",
        "|---|---|---:|---:|---:|---|",
    ]
    by_pdb = {r["pdb_id"]: r for r in catalog_rows}
    for dpdb in ["7H1L", "7H22", "7H2A", "7H2K", "7H2P", "7H2C", "7H2R"]:
        kept = by_pdb[dpdb]
        stripped = [s for s in stripped_secondary_copies if s["pdb_id"] == dpdb]
        s_str = "; ".join(
            f"{s['chain_id']}:{s['res_seq']} {s['comp_id']} ({s['reason']})" for s in stripped
        )
        md_lines.append(
            f"| `{dpdb}` | `{kept['lig_chain']}:{kept['lig_res_seq']} {kept['comp_id']}` | "
            f"{kept['sd_d129_od_A']:.2f} | {kept['sd_y161_A']:.2f} | {kept['sd_s135_A']:.2f} | {s_str} |"
        )

    md_lines += [
        "",
        "## 7. SHA-256 Checksums",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ]
    for kf in key_files:
        md_lines.append(f"| `{kf.relative_to(ROOT)}` | `{sha256_file(kf)}` |")

    readme_path = OUT_DIR / "README_AUDIT.md"
    readme_path.write_text("\n".join(md_lines) + "\n")

    print("SUCCESS: Built clean S1 holo library & receptor ensemble.")
    print(json.dumps(catalog_json_payload["summary"], indent=2))


if __name__ == "__main__":
    main()
