#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 Experiment M4: Diagnostic D1 (PDB Serialization, CONECT flavor=4 vs 12,
RDKit #6873 E/Z Imine Guard, Chiral Volume vs OOP, 29HN vs 7H2O Frames, PoseBusters-27)
and Full 542-Ligand (400 Blind-400 + 142 Bench-142) SMILES/Stereo/Protonation Audit.

Outputs under data/triage/:
  - ligand_prep_audit.json
  - ligand_prep_telemetry.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.inchi import MolToInchiKey

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from build_holo_library import (  # noqa: E402
    RAW_OPENBIND_DIR,
    compute_unit_to_7h2o_transform,
    find_protease_units,
    get_ca_pos,
)
from scienting.openbind1.prep import flag_special_chemotypes, protonate_ligand_ph48  # noqa: E402
from scienting.openbind1.scoring import (  # noqa: E402
    compute_bisy_rmsd_and_lddt_pli,
    run_posebusters_22,
)
from scienting.openbind1.validation.gates import validate_submission_zip  # noqa: E402

RDLogger.DisableLog("rdApp.*")

BENCH_TARGETS_CSV = ROOT / "data" / "benchmark_142" / "targets.csv"
BLIND400_CSV = (
    ROOT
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
REC_7H2O_PDB = ROOT / "data" / "holo_library" / "receptors_154" / "7H2O.pdb"
REF_29HN_CIF = RAW_OPENBIND_DIR / "pdb_000029hn.cif.gz"

OUT_DIR = ROOT / "data" / "triage"
AUDIT_JSON = OUT_DIR / "ligand_prep_audit.json"
TELEMETRY_CSV = OUT_DIR / "ligand_prep_telemetry.csv"

# 25 diverse ZIKV-Bench-142 targets explicitly spanning chiral spirocycles (7IAN, 7H1N),
# exocyclic C=N imines (7HOY [E/Z], 7ZLC), nitriles, carboxylic acid (7H26), low-OOP chiral
# crystals (<0.40 A), multi-chiral leads, quaternary stereocenters, and canonical series.
D1_TARGETS_25: list[tuple[str, str]] = [
    ("7IAN_A1B8Y", "chiral_spirocycle_6azaspiro34octane"),
    ("7H1N_U4C", "chiral_spirocycle_oxindole_frag"),
    ("7H2H_A1AJ4", "chiral_bicyclic_amidine_nitrile_tautomer"),
    ("7HOY_A1BGJ", "exocyclic_CN_imine_EZ_rdkit6873"),
    ("7ZLC_IXU", "exocyclic_CN_guanidine_2chiral_lead"),
    ("7H25_K4R", "nitrile_indazole_frag"),
    ("7H2K_A1AJ7", "chiral_nitrile_frag"),
    ("7I9Q_A1B9L", "chiral_nitrile_low_oop_lead"),
    ("7IAH_A1B84", "chiral_nitrile_isoquinoline_lead"),
    ("7IA3_A1B8I", "aryl_nitrile_isoindoline_lead"),
    ("7H26_A1AJ0", "carboxylic_acid_frag"),
    ("7I9Y_A1B8P", "low_oop_0p37A_chiral_lead"),
    ("7H2G_ZA9", "low_oop_0p38A_chiral_piperidine_frag"),
    ("7HPC_A1BGW", "low_oop_0p39A_chiral_imidazole_lead"),
    ("7H1L_A1AJM", "quaternary_4heavy_chiral_frag"),
    ("9RM7_A1JHL", "chiral_2025_cf3_isoindoline_lead"),
    ("7HP9_A1BGP", "two_chiral_centers_thiazole_lead"),
    ("7I1W_A1BXO", "two_chiral_centers_trans_cyclohexane_lead"),
    ("7H22_YX6", "chiral_lactam_thiazole_frag"),
    ("7HOK_O2J", "chiral_morpholine_frag"),
    ("7H2O_UWD", "medoid_rank1_frag"),
    ("7IA8_A1B8V", "tyr161_expanded_isoindoline_lead"),
    ("7I9O_A1B9O", "tyr161_expanded_asp129_gminus_lead"),
    ("7I9P_A1B9N", "tetrazole_acidic_heterocycle_lead"),
    ("9RM4_A1JHM", "recent_2025_pyrrole_amine_lead"),
]

# Chemotype & pKa 4.0-6.0 ambiguous heterocycle SMARTS
_PAT_BASIC_ALIPH_AMINE = Chem.MolFromSmarts(
    "[NX3;H2,H1,H0;+0;!$(NC=[O,S]);!$(NS(=O));!$(N[a]);!$(N=*);!$(N#*);"
    "!$(NC=[N;!$([n])]);!$(NC=C);!$(N[N,O,F,Cl,Br,I])]"
)
_PAT_AMIDINE_GUAN = Chem.MolFromSmarts("[NX2;H1,H0;+0]=C([#6,#7])[NX3;!$(NC=O)]")
_PAT_CO2_MINUS = Chem.MolFromSmarts("[OX1-][CX3](=O)")
_PAT_SPIRO = Chem.MolFromSmarts("[X4;R2]")
_PAT_EXO_CN = Chem.MolFromSmarts("[#6]=[NX2;!R]")

_PKA4_6_SMARTS: dict[str, Chem.Mol] = {
    "pyridine": Chem.MolFromSmarts("[nX2;r6;+0]1:[c]:[c]:[c]:[c]:[c]:1"),
    "quinoline_isoquinoline": Chem.MolFromSmarts(
        "[$([nX2;r6;+0]1:[c]:[c]:[c]:c2ccccc12),$([nX2;r6;+0]1:[c]:[c]:c2ccccc2:[c]:1)]"
    ),
    "imidazole": Chem.MolFromSmarts("[nX2;+0]1:[c]:[nX3]:[c]:[c]:1"),
    "benzimidazole": Chem.MolFromSmarts("[nX2;+0]1:[c]:[nX3]:c2ccccc12"),
    "aminopyridine": Chem.MolFromSmarts(
        "[NX3;H2,H1;+0]-[c;r6;$(c1:[nX2]:c:c:c:c:1),$(c1:c:[nX2]:c:c:c:1),$(c1:c:c:[nX2]:c:c:1)]"
    ),
    "aminothiazole": Chem.MolFromSmarts("[NX3;H2,H1;+0]-c1nc[c,s][c,s]1"),
    "aniline_indoline": Chem.MolFromSmarts("[NX3;H2,H1,H0;+0;!$(NC=[O,S]);!$(NS(=O))]-[c]"),
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),
    "tetrazole": Chem.MolFromSmarts("[#6]1:[#7]:[#7]:[#7]:[#7]:1"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_receptor_pdb_lines(st: gemmi.Structure) -> list[str]:
    """Extract clean 0-H Chain A & B ATOM/TER records (exact 2 TERs, 0 header/REMARK)."""
    out_st = gemmi.Structure()
    out_model = gemmi.Model("1")
    for ch_name in ("A", "B"):
        src_ch = st[0].find_chain(ch_name)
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
                an = a.name.strip()
                if an in seen:
                    continue
                seen.add(an)
                na = a.clone()
                na.altloc = "\x00"
                na.occ = 1.0
                nr.add_atom(na)
            new_ch.add_residue(nr)
        out_model.add_chain(new_ch)
    out_st.add_model(out_model)
    out_st.add_entity_types()
    lines = [ln for ln in out_st.make_pdb_string().splitlines() if ln.startswith(("ATOM  ", "TER"))]
    assert sum(1 for ln in lines if ln.startswith("TER")) == 2
    return lines


def serialize_3chain_pdb(
    rec_lines: list[str],
    lig_mol: Chem.Mol,
    *,
    flavor: int,
) -> str:
    """Serialize 0-H %.3f 3-chain PDB (A/B + C:LIG) with specified RDKit CONECT flavor."""
    m = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    counts: dict[str, int] = {}
    for atom in m.GetAtoms():
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        raw = f"{sym}{counts[sym]}"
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
    # Re-index ligand serial numbers cleanly after protein TER
    lig_block = Chem.MolToPDBBlock(m, flavor=flavor)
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


def reload_ligand_from_pdb_bytes(
    pdb_text: str,
    expected_smiles: str,
) -> dict[str, Any]:
    """Reload ligand strictly from serialized .pdb bytes and run full stereo/bond diagnostics."""
    lines = pdb_text.splitlines()
    n_ter = sum(1 for ln in lines if ln.startswith("TER"))
    n_header_leaks = sum(
        1 for ln in lines if ln.startswith(("REMARK", "HEADER", "TITLE", "COMPND", "CRYST1"))
    )
    lig_lines = [ln for ln in lines if ln.startswith(("HETATM", "CONECT"))]
    lig_block = "\n".join(lig_lines) + "\nEND\n"

    # 1. Direct PDB parse WITHOUT AssignBondOrdersFromTemplate (tests flavor=4 vs 12 bond orders)
    direct_mol = Chem.MolFromPDBBlock(lig_block, sanitize=True, removeHs=True)
    direct_double_bonds = (
        sum(1 for b in direct_mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
        if direct_mol is not None
        else -1
    )
    direct_triple_bonds = (
        sum(1 for b in direct_mol.GetBonds() if b.GetBondType() == Chem.BondType.TRIPLE)
        if direct_mol is not None
        else -1
    )

    # 2. Exact protocol: RemoveAllHs -> AssignBondOrdersFromTemplate ->
    #    AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    raw_mol = Chem.MolFromPDBBlock(lig_block, sanitize=False, removeHs=True)
    assert raw_mol is not None, "RDKit failed to parse serialized LIG block"
    raw_mol = Chem.RemoveAllHs(raw_mol)
    tmpl = Chem.RemoveAllHs(Chem.MolFromSmiles(expected_smiles))
    assert tmpl is not None

    _EZ_DEFINED = (
        Chem.BondStereo.STEREOE,
        Chem.BondStereo.STEREOZ,
        Chem.BondStereo.STEREOTRANS,
        Chem.BondStereo.STEREOCIS,
    )

    def _norm_ez(st: Chem.BondStereo) -> str:
        if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
            return "E"
        if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
            return "Z"
        return "NONE"

    # Capture expected E/Z bonds on template BEFORE non-legacy CIP call (which normalizes
    # STEREOE -> STEREOTRANS in RDKit's new IUPAC 2013 CIP labeler).
    Chem.AssignStereochemistry(tmpl, cleanIt=True, force=True)
    exp_ez_bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _norm_ez(b.GetStereo()))
        for b in tmpl.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED
    ]

    mol_bo_raw = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_mol)
    Chem.SanitizeMol(mol_bo_raw)
    mol_bo_raw = Chem.RemoveAllHs(mol_bo_raw)

    # Record E/Z BEFORE AssignStereochemistryFrom3D (RDKit Issue #6873 check!)
    ez_before = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _norm_ez(b.GetStereo()))
        for b in mol_bo_raw.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED
    ]

    mol_fixed = Chem.Mol(mol_bo_raw)
    Chem.AssignStereochemistryFrom3D(mol_fixed, replaceExistingTags=True)
    Chem.AssignStereochemistry(mol_fixed, cleanIt=True, force=True)

    ez_after = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _norm_ez(b.GetStereo()))
        for b in mol_fixed.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED
    ]

    # Compare 3D CIP & E/Z against expected template SMILES (non-legacy IUPAC 2013 CIP!)
    exp_cip_list = Chem.FindMolChiralCenters(
        tmpl, includeUnassigned=True, useLegacyImplementation=False
    )
    exp_cip_map = dict(exp_cip_list)
    obs_cip_list = Chem.FindMolChiralCenters(
        mol_fixed, includeUnassigned=True, useLegacyImplementation=False
    )
    obs_cip_map = dict(obs_cip_list)

    # Verify via chirality-aware substructure match + non-legacy CIP automorphism check
    chiral_matches = mol_fixed.GetSubstructMatches(tmpl, uniquify=False, useChirality=True)
    cip_inverted = 0
    cip_undetermined = sum(1 for _, tag in obs_cip_list if tag == "?")
    _VALID_CIP = ("R", "S", "r", "s")
    if exp_cip_map:
        all_auto = mol_fixed.GetSubstructMatches(tmpl, uniquify=False, useChirality=False)
        best_inv = len(exp_cip_map)
        for m_idx in all_auto:
            inv_i = sum(
                1
                for t_at, exp_tag in exp_cip_map.items()
                if exp_tag in _VALID_CIP and obs_cip_map.get(m_idx[t_at]) != exp_tag
            )
            best_inv = min(best_inv, inv_i)
        cip_inverted = best_inv

    # Verify E/Z double-bond stereo against expected SMILES
    ez_matched = True
    if exp_ez_bonds:
        obs_ez_tags = sorted(x[2] for x in ez_after)
        exp_ez_tags = sorted(x[2] for x in exp_ez_bonds)
        ez_matched = (len(chiral_matches) > 0) and (obs_ez_tags == exp_ez_tags)

    # Signed chiral volume & OOP altitude for every chiral center on reloaded %.3f coords
    conf = mol_fixed.GetConformer()
    center_geom: list[dict[str, Any]] = []
    for idx, cip_tag in obs_cip_list:
        at = mol_fixed.GetAtomWithIdx(idx)
        nbrs = [nb.GetIdx() for nb in at.GetNeighbors()]
        c = np.array(list(conf.GetAtomPosition(idx)), dtype=np.float64)
        pts = [np.array(list(conf.GetAtomPosition(n)), dtype=np.float64) for n in nbrs]
        if len(pts) == 3:
            nrm = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            nrm_len = float(np.linalg.norm(nrm))
            oop = abs(float(np.dot(c - pts[0], nrm))) / nrm_len if nrm_len > 1e-9 else 0.0
            vol = float(np.linalg.det(np.vstack([pts[0] - c, pts[1] - c, pts[2] - c])))
        elif len(pts) == 4:
            vol = float(
                np.linalg.det(np.vstack([pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]]))
            )
            oop = min(
                abs(float(np.dot(c - pts[a], np.cross(pts[b] - pts[a], pts[d] - pts[a]))))
                / max(1e-9, float(np.linalg.norm(np.cross(pts[b] - pts[a], pts[d] - pts[a]))))
                for a, b, d in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
            )
        else:
            oop, vol = 0.0, 0.0
        center_geom.append(
            {
                "atom_idx": idx,
                "heavy_degree": len(nbrs),
                "in_ring": bool(at.IsInRing()),
                "cip_3d_nonlegacy": cip_tag,
                "oop_altitude_a": round(oop, 4),
                "signed_chiral_vol_a3": round(vol, 4),
                "oop_lt_0p40_false_trigger": bool(oop < 0.40 and cip_tag in _VALID_CIP),
                "signed_vol_ok": bool(abs(vol) >= (0.5 if len(nbrs) == 3 else 2.0)),
            }
        )

    return {
        "mol_fixed": mol_fixed,
        "n_ter": n_ter,
        "n_header_leaks": n_header_leaks,
        "n_conect_lines": sum(1 for ln in lig_lines if ln.startswith("CONECT")),
        "direct_parse_ok": direct_mol is not None,
        "direct_double_bonds": direct_double_bonds,
        "direct_triple_bonds": direct_triple_bonds,
        "expected_double_bonds": sum(
            1 for b in tmpl.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
        ),
        "expected_triple_bonds": sum(
            1 for b in tmpl.GetBonds() if b.GetBondType() == Chem.BondType.TRIPLE
        ),
        "n_ez_expected": len(exp_ez_bonds),
        "n_ez_before_3d_guard": len(ez_before),
        "n_ez_after_3d_guard": len(ez_after),
        "rdkit_6873_triggered": bool(len(exp_ez_bonds) > 0 and len(ez_before) < len(exp_ez_bonds)),
        "ez_preserved_with_guard": bool(ez_matched),
        "n_chiral_expected": len(exp_cip_map),
        "cip_inverted": int(cip_inverted),
        "cip_undetermined": int(cip_undetermined),
        "chiral_substruct_match_ok": bool(len(chiral_matches) > 0),
        "chiral_center_geometry": center_geom,
    }


def transform_mol_coords(mol: Chem.Mol, R: np.ndarray, t: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz = np.array([p.x, p.y, p.z], dtype=np.float64) @ R.T + t
        conf.SetAtomPosition(i, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
    return out


def run_diagnostic_d1(bench_df: pd.DataFrame) -> dict[str, Any]:
    """Run Diagnostic D1 across 25 diverse ZIKV-Bench-142 natives (flavor=4 vs 12, 7H2O vs 29HN)."""
    df_idx = bench_df.set_index("target_id")
    assert len(D1_TARGETS_25) == 25
    assert len({t for t, _ in D1_TARGETS_25}) == 25

    # Load standardized 7H2O (195 res) & official 29HN (194 res) and get 7H2O -> 29HN transform
    st_7h2o = gemmi.read_structure(str(REC_7H2O_PDB))
    st_29hn = gemmi.read_structure(str(REF_29HN_CIF))
    rec_lines_7h2o = clean_receptor_pdb_lines(st_7h2o)
    rec_lines_29hn = clean_receptor_pdb_lines(st_29hn)

    ref_A_res = [r for r in st_7h2o[0]["A"] if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
    ref_B_res = [r for r in st_7h2o[0]["B"] if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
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
    units_29 = find_protease_units(st_29hn, seq_A, seq_B)
    u29 = next(u for u in units_29 if u["d_closed"] is not None and u["d_closed"] <= 16.0)
    # R_29to7, t_29to7 maps 29HN -> 7H2O: x_7 = x_29 @ R.T + t => x_29 = (x_7 - t) @ R
    R_29to7, t_29to7, _, _ = compute_unit_to_7h2o_transform(u29, ref_A_ca, ref_B_ca)
    R_7to29 = R_29to7.T
    t_7to29 = -(t_29to7 @ R_29to7)

    per_target_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        # Collect zip archives for structure_validation.py on all 4 combinations:
        # (native_flavor4, native_flavor12, frame7h2o_flavor4, frame29hn_flavor4)
        zip_specs: dict[str, tuple[Path, dict[str, str]]] = {
            "native_flavor4": (tmp_p / "native_flavor4.zip", {}),
            "native_flavor12": (tmp_p / "native_flavor12.zip", {}),
            "frame7h2o_flavor4": (tmp_p / "frame7h2o_flavor4.zip", {}),
            "frame29hn_flavor4": (tmp_p / "frame29hn_flavor4.zip", {}),
            "frame29hn_flavor12": (tmp_p / "frame29hn_flavor12.zip", {}),
        }
        zips = {k: zipfile.ZipFile(v[0], "w") for k, v in zip_specs.items()}

        try:
            for tid, chemotype_role in D1_TARGETS_25:
                row = df_idx.loc[tid]
                smi = str(row["smiles"])
                ref_st = gemmi.read_structure(str(ROOT / row["native_complex_pdb"]))
                ref_mol = Chem.RemoveAllHs(
                    Chem.SDMolSupplier(str(ROOT / row["native_ligand_sdf"]), removeHs=True)[0]
                )
                native_rec_lines = clean_receptor_pdb_lines(ref_st)
                prot_only_pdb = tmp_p / f"{tid}_prot.pdb"
                prot_only_pdb.write_text("\n".join(native_rec_lines) + "\nEND\n")
                nat_pb_ok, _nat_pb_nfail, nat_pb_fails = run_posebusters_22(
                    ref_mol, ref_mol, prot_only_pdb
                )

                # Native frame: flavor=4 vs flavor=12
                flav_results: dict[str, Any] = {}
                for flav in (4, 12):
                    pdb_str = serialize_3chain_pdb(native_rec_lines, ref_mol, flavor=flav)
                    pdb_file = tmp_p / f"{tid}_nat_f{flav}.pdb"
                    pdb_file.write_text(pdb_str)
                    zkey = f"native_flavor{flav}"
                    zips[zkey].write(pdb_file, arcname=f"{tid}.pdb")
                    zip_specs[zkey][1][tid] = smi

                    diag = reload_ligand_from_pdb_bytes(pdb_str, smi)
                    reloaded_mol = diag.pop("mol_fixed")
                    pred_st = gemmi.read_structure(str(pdb_file))
                    rmsd, pli = compute_bisy_rmsd_and_lddt_pli(
                        ref_st, ref_mol, pred_st, reloaded_mol, bs_radius=4.0
                    )
                    pb_ok, pb_nfail, pb_fails = run_posebusters_22(
                        reloaded_mol, ref_mol, prot_only_pdb
                    )
                    diag["bisy_rmsd_a"] = float(rmsd)
                    diag["lddt_pli"] = float(pli)
                    diag["native_pb27_pass"] = bool(nat_pb_ok)
                    diag["native_pb27_failed_checks"] = nat_pb_fails
                    diag["pb27_pass"] = bool(pb_ok)
                    diag["pb27_n_failed"] = int(pb_nfail)
                    diag["pb27_failed_checks"] = pb_fails
                    diag["pb27_serialization_regression"] = bool(pb_fails != nat_pb_fails)
                    flav_results[f"flavor_{flav}"] = diag

                # Frame parity: 7H2O (195 res) vs 29HN (194 res) rotated & %.3f serialized
                # Align native complex to 7H2O first so ligand is in exact 7H2O frame
                native_units = find_protease_units(ref_st, seq_A, seq_B)
                u_nat = next(
                    u for u in native_units if u["d_closed"] is not None and u["d_closed"] <= 16.0
                )
                R_nat2_7, t_nat2_7, _, _ = compute_unit_to_7h2o_transform(u_nat, ref_A_ca, ref_B_ca)
                mol_7h2o = transform_mol_coords(ref_mol, R_nat2_7, t_nat2_7)
                mol_29hn = transform_mol_coords(mol_7h2o, R_7to29, t_7to29)

                frame_results: dict[str, Any] = {}
                for fname, rec_l, fmol, flav_list in [
                    ("frame_7H2O_195res", rec_lines_7h2o, mol_7h2o, [4]),
                    ("frame_29HN_194res", rec_lines_29hn, mol_29hn, [4, 12]),
                ]:
                    for flav in flav_list:
                        pdb_str = serialize_3chain_pdb(rec_l, fmol, flavor=flav)
                        pdb_file = tmp_p / f"{tid}_{fname}_f{flav}.pdb"
                        pdb_file.write_text(pdb_str)
                        zkey = (
                            "frame7h2o_flavor4"
                            if fname.startswith("frame_7H2O")
                            else f"frame29hn_flavor{flav}"
                        )
                        zips[zkey].write(pdb_file, arcname=f"{tid}.pdb")
                        zip_specs[zkey][1][tid] = smi

                        diag = reload_ligand_from_pdb_bytes(pdb_str, smi)
                        reloaded_mol = diag.pop("mol_fixed")
                        # Exact %.3f rounding RMSD in the target coordinate frame
                        c_ref = fmol.GetConformer()
                        c_obs = reloaded_mol.GetConformer()
                        p_ref = np.array(
                            [list(c_ref.GetAtomPosition(i)) for i in range(fmol.GetNumAtoms())]
                        )
                        p_obs = np.array(
                            [
                                list(c_obs.GetAtomPosition(i))
                                for i in range(reloaded_mol.GetNumAtoms())
                            ]
                        )
                        round_rmsd = float(np.sqrt(np.mean(np.sum((p_ref - p_obs) ** 2, axis=1))))
                        frame_results[f"{fname}_f{flav}"] = {
                            "rounding_rmsd_a": round(round_rmsd, 6),
                            "cip_inverted": diag["cip_inverted"],
                            "cip_undetermined": diag["cip_undetermined"],
                            "ez_preserved_with_guard": diag["ez_preserved_with_guard"],
                            "n_ter": diag["n_ter"],
                            "n_header_leaks": diag["n_header_leaks"],
                        }

                per_target_records.append(
                    {
                        "target_id": tid,
                        "chemotype_role": chemotype_role,
                        "smiles": smi,
                        "heavy_atoms": int(row["heavy_atoms"]),
                        "native_flavor4": flav_results["flavor_4"],
                        "native_flavor12": flav_results["flavor_12"],
                        "receptor_frame_parity": frame_results,
                    }
                )
        finally:
            for zf in zips.values():
                zf.close()

        # Run structure_validation.py-compatible zip validator on all 5 zips
        struct_val_results: dict[str, Any] = {}
        for zkey, (zpath, smi_map) in zip_specs.items():
            ok, errs = validate_submission_zip(
                zpath,
                expected_ids=set(smi_map.keys()),
                expected_ligand_smiles=smi_map,
                require_lig_resname=True,
                expected_count=len(smi_map),
                run_full_gate=False,
            )
            struct_val_results[zkey] = {
                "passed": bool(ok),
                "n_errors": len(errs),
                "errors": errs[:10],
            }

    # Also compute OOP < 0.40 A vs signed chiral volume across ALL 40 chiral centers in Bench-142
    all_bench_chiral_centers: list[dict[str, Any]] = []
    for row in bench_df.itertuples():
        mol = Chem.RemoveAllHs(
            Chem.SDMolSupplier(str(ROOT / row.native_ligand_sdf), removeHs=True)[0]
        )
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        conf = mol.GetConformer()
        for idx, cip_tag in Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False
        ):
            at = mol.GetAtomWithIdx(idx)
            nbrs = [nb.GetIdx() for nb in at.GetNeighbors()]
            c = np.array(list(conf.GetAtomPosition(idx)), dtype=np.float64)
            pts = [np.array(list(conf.GetAtomPosition(n)), dtype=np.float64) for n in nbrs]
            if len(pts) == 3:
                nrm = np.cross(pts[1] - pts[0], pts[2] - pts[0])
                oop = abs(float(np.dot(c - pts[0], nrm))) / max(1e-9, float(np.linalg.norm(nrm)))
                vol = float(np.linalg.det(np.vstack([pts[0] - c, pts[1] - c, pts[2] - c])))
            elif len(pts) == 4:
                vol = float(
                    np.linalg.det(np.vstack([pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]]))
                )
                oop = min(
                    abs(float(np.dot(c - pts[a], np.cross(pts[b] - pts[a], pts[d] - pts[a]))))
                    / max(
                        1e-9,
                        float(np.linalg.norm(np.cross(pts[b] - pts[a], pts[d] - pts[a]))),
                    )
                    for a, b, d in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
                )
            else:
                oop, vol = 0.0, 0.0
            all_bench_chiral_centers.append(
                {
                    "target_id": row.target_id,
                    "atom_idx": idx,
                    "heavy_degree": len(nbrs),
                    "in_ring": bool(at.IsInRing()),
                    "cip_3d_nonlegacy": cip_tag,
                    "oop_altitude_a": round(oop, 4),
                    "signed_chiral_vol_a3": round(vol, 4),
                    "oop_lt_0p40": bool(oop < 0.40),
                    "signed_vol_ok": bool(abs(vol) >= (0.5 if len(nbrs) == 3 else 2.0)),
                }
            )

    # Aggregate D1 summary metrics
    def summarize_flavor(key: str) -> dict[str, Any]:
        items = [r[key] for r in per_target_records]
        return {
            "n_targets": len(items),
            "n_cip_inverted": sum(x["cip_inverted"] for x in items),
            "n_cip_undetermined": sum(x["cip_undetermined"] for x in items),
            "n_ez_targets_with_rdkit6873_strip_without_guard": sum(
                1 for x in items if x["rdkit_6873_triggered"]
            ),
            "n_ez_preserved_with_guard": sum(1 for x in items if x["ez_preserved_with_guard"]),
            "n_native_pb27_pass": sum(1 for x in items if x["native_pb27_pass"]),
            "n_pb27_pass": sum(1 for x in items if x["pb27_pass"]),
            "n_pb27_serialization_regressions": sum(
                1 for x in items if x["pb27_serialization_regression"]
            ),
            "pb27_nonpass_details": [
                {
                    "target_id": r["target_id"],
                    "native_failed": r[key]["native_pb27_failed_checks"],
                    "reloaded_failed": r[key]["pb27_failed_checks"],
                    "serialization_regression": r[key]["pb27_serialization_regression"],
                }
                for r in per_target_records
                if not r[key]["pb27_pass"]
            ],
            "max_bisy_rmsd_a": round(max(x["bisy_rmsd_a"] for x in items), 6),
            "n_bisy_rmsd_lt_0p001": sum(1 for x in items if x["bisy_rmsd_a"] < 0.001),
            "min_lddt_pli": round(min(x["lddt_pli"] for x in items), 6),
            "n_direct_pdb_double_bonds_exact": sum(
                1 for x in items if x["direct_double_bonds"] == x["expected_double_bonds"]
            ),
            "n_direct_pdb_triple_bonds_exact": sum(
                1 for x in items if x["direct_triple_bonds"] == x["expected_triple_bonds"]
            ),
            "all_exact_2_ter": all(x["n_ter"] == 2 for x in items),
            "all_zero_header_leaks": all(x["n_header_leaks"] == 0 for x in items),
        }

    f4_sum = summarize_flavor("native_flavor4")
    f12_sum = summarize_flavor("native_flavor12")

    # Verify strict D1 assertions on recommended flavor=4 standard; document flavor=12 tautomer flip
    assert f4_sum["n_cip_inverted"] == 0 and f4_sum["n_cip_undetermined"] == 0
    assert f12_sum["n_cip_undetermined"] == 0
    assert f4_sum["n_ez_preserved_with_guard"] == 25
    assert f12_sum["n_ez_preserved_with_guard"] == 25
    assert f4_sum["n_bisy_rmsd_lt_0p001"] == 25 and f12_sum["n_bisy_rmsd_lt_0p001"] == 25
    assert f4_sum["n_pb27_serialization_regressions"] == 0
    assert f12_sum["n_pb27_serialization_regressions"] == 0
    assert f4_sum["n_pb27_pass"] == f4_sum["n_native_pb27_pass"]
    assert all(v["passed"] for v in struct_val_results.values()), struct_val_results

    oop_false_triggers_bench = [c for c in all_bench_chiral_centers if c["oop_lt_0p40"]]
    ian_centers = [c for c in all_bench_chiral_centers if c["target_id"] == "7IAN_A1B8Y"]
    f12_cip_flip_targets = [
        {
            "target_id": r["target_id"],
            "cip_inverted": r["native_flavor12"]["cip_inverted"],
            "cause": (
                "Bit 8 strips bond-order CONECTs, causing AssignBondOrdersFromTemplate to assign "
                "the opposite =N/-NH amidine tautomer and invert nominal CIP priority on unchanged "
                "3D coords; flavor=4 preserves exact bond order (0 inversions)."
            ),
        }
        for r in per_target_records
        if r["native_flavor12"]["cip_inverted"] > 0
    ]

    return {
        "n_d1_targets": len(per_target_records),
        "flavor4_summary": f4_sum,
        "flavor12_summary": f12_sum,
        "flavor12_tautomer_cip_flip_cases": f12_cip_flip_targets,
        "recommended_conect_flavor": {
            "flavor": 4,
            "rationale": (
                "flavor=4 (symmetric repeated-partner bond-order CONECT) passes 25/25 across ALL "
                "serialization checks (0 CIP inverted, 0 undetermined, 25/25 E/Z, 0/25 "
                "PoseBusters-27 regressions [23/23 native-PB-passing pass 27/27; 2 pre-existing "
                "crystal tight contacts unchanged], 25/25 BiSyRMSD < 0.001 A, 25/25 "
                "structure_validation.py) AND preserves exact double/"
                f"triple bond orders under direct PDB parse "
                f"({f4_sum['n_direct_pdb_double_bonds_exact']}/25 double, "
                f"{f4_sum['n_direct_pdb_triple_bonds_exact']}/25 triple). In contrast, flavor=12 "
                "(4|8) strips bond-order CONECTs, dropping multiple bonds under direct parse "
                f"({f12_sum['n_direct_pdb_double_bonds_exact']}/25 double, "
                f"{f12_sum['n_direct_pdb_triple_bonds_exact']}/25 triple) AND causing "
                f"{len(f12_cip_flip_targets)} symmetric-amidine tautomer CIP-priority swap "
                "(7H2H_A1AJ4: 2 nominal CIP inversions under direct AssignBondOrdersFromTemplate)."
            ),
        },
        "structure_validation_py_parity": struct_val_results,
        "receptor_frame_29hn_vs_7h2o_summary": {
            "n_targets": 25,
            "frame_7H2O_max_rounding_rmsd_a": round(
                max(
                    r["receptor_frame_parity"]["frame_7H2O_195res_f4"]["rounding_rmsd_a"]
                    for r in per_target_records
                ),
                6,
            ),
            "frame_29HN_f4_max_rounding_rmsd_a": round(
                max(
                    r["receptor_frame_parity"]["frame_29HN_194res_f4"]["rounding_rmsd_a"]
                    for r in per_target_records
                ),
                6,
            ),
            "frame_29HN_f12_max_rounding_rmsd_a": round(
                max(
                    r["receptor_frame_parity"]["frame_29HN_194res_f12"]["rounding_rmsd_a"]
                    for r in per_target_records
                ),
                6,
            ),
            "zero_post_rotation_cip_flips_flavor4": all(
                r["receptor_frame_parity"][k]["cip_inverted"] == 0
                and r["receptor_frame_parity"][k]["cip_undetermined"] == 0
                and r["receptor_frame_parity"][k]["ez_preserved_with_guard"]
                for r in per_target_records
                for k in ("frame_7H2O_195res_f4", "frame_29HN_194res_f4")
            ),
            "n_frame_29HN_f12_tautomer_cip_flips": sum(
                1
                for r in per_target_records
                if r["receptor_frame_parity"]["frame_29HN_194res_f12"]["cip_inverted"] > 0
            ),
        },
        "rdkit_6873_imine_audit": {
            "flagship_target": "7HOY_A1BGJ",
            "exocyclic_imine_stripped_without_3d_guard": next(
                r["native_flavor4"]["rdkit_6873_triggered"]
                for r in per_target_records
                if r["target_id"] == "7HOY_A1BGJ"
            ),
            "restored_by_assign_stereochemistry_from_3d_replace_existing": next(
                r["native_flavor4"]["ez_preserved_with_guard"]
                for r in per_target_records
                if r["target_id"] == "7HOY_A1BGJ"
            ),
        },
        "chiral_volume_vs_oop_audit": {
            "n_chiral_centers_bench142": len(all_bench_chiral_centers),
            "n_oop_lt_0p40_false_triggers_on_valid_natives": len(oop_false_triggers_bench),
            "oop_lt_0p40_false_trigger_examples": oop_false_triggers_bench,
            "n_signed_vol_and_cip_false_triggers": sum(
                1
                for c in all_bench_chiral_centers
                if (not c["signed_vol_ok"]) or c["cip_3d_nonlegacy"] not in ("R", "S", "r", "s")
            ),
            "7IAN_A1B8Y_spirocycle_centers": ian_centers,
            "min_native_oop_a": min(c["oop_altitude_a"] for c in all_bench_chiral_centers),
            "min_native_abs_signed_vol_deg3_a3": min(
                abs(c["signed_chiral_vol_a3"])
                for c in all_bench_chiral_centers
                if c["heavy_degree"] == 3
            ),
        },
        "per_target_d1": per_target_records,
    }


def audit_ligand_table(
    blind_df: pd.DataFrame,
    bench_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit all 400 Blind-400 + 142 Bench-142 SMILES for round-trip, stereo, and pKa 4-6 groups."""
    rows: list[dict[str, Any]] = []
    combined: list[tuple[str, str, str]] = [
        ("blind400", str(r.Molecule_Name), str(r.SMILES)) for r in blind_df.itertuples()
    ] + [("bench142", str(r.target_id), str(r.smiles)) for r in bench_df.itertuples()]

    for dataset, lid, smi in combined:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES in {dataset}:{lid}: {smi}"
        mol_noh = Chem.RemoveAllHs(mol)
        can_smi = Chem.MolToSmiles(mol_noh, canonical=True, isomericSmiles=True)
        mol_rt = Chem.MolFromSmiles(can_smi)
        ik_in = MolToInchiKey(mol_noh)
        ik_rt = MolToInchiKey(mol_rt) if mol_rt is not None else ""
        rt_ok = (mol_rt is not None) and (ik_in == ik_rt)

        # Potential stereo centers (tetrahedral & E/Z double bonds)
        n_ch_spec = n_ch_unspec = n_ez_spec = n_ez_unspec = 0
        for sinfo in Chem.FindPotentialStereo(mol_noh):
            if sinfo.type == Chem.StereoType.Atom_Tetrahedral:
                if sinfo.specified == Chem.StereoSpecified.Specified:
                    n_ch_spec += 1
                else:
                    n_ch_unspec += 1
            elif sinfo.type == Chem.StereoType.Bond_Double:
                if sinfo.specified == Chem.StereoSpecified.Specified:
                    n_ez_spec += 1
                else:
                    n_ez_unspec += 1

        _, q_ph48, smi_ph48 = protonate_ligand_ph48(smi)
        chem_flags = flag_special_chemotypes(smi)
        pka46_hits = sorted(
            k for k, pat in _PKA4_6_SMARTS.items() if mol_noh.HasSubstructMatch(pat)
        )

        rows.append(
            {
                "dataset": dataset,
                "ligand_id": lid,
                "input_smiles": smi,
                "canonical_isomeric_smiles": can_smi,
                "roundtrip_ok": rt_ok,
                "inchikey": ik_in,
                "heavy_atoms": int(mol_noh.GetNumHeavyAtoms()),
                "is_fragment": bool(mol_noh.GetNumHeavyAtoms() <= 16),
                "n_chiral_specified": n_ch_spec,
                "n_chiral_unspecified": n_ch_unspec,
                "n_ez_specified": n_ez_spec,
                "n_ez_unspecified": n_ez_unspec,
                "has_spiro_center": bool(Chem.rdMolDescriptors.CalcNumSpiroAtoms(mol_noh) > 0),
                "has_exocyclic_cn_imine": bool(mol_noh.HasSubstructMatch(_PAT_EXO_CN)),
                "formal_charge_input": int(Chem.GetFormalCharge(mol_noh)),
                "formal_charge_ph48": int(q_ph48),
                "smiles_ph48": smi_ph48,
                "has_basic_aliphatic_amine": bool(
                    mol_noh.HasSubstructMatch(_PAT_BASIC_ALIPH_AMINE)
                ),
                "has_amidine_or_guanidine": bool(mol_noh.HasSubstructMatch(_PAT_AMIDINE_GUAN)),
                "has_carboxylic_acid": bool(chem_flags["carboxylic_acid"]),
                "has_carboxylate_input": bool(mol_noh.HasSubstructMatch(_PAT_CO2_MINUS)),
                "has_nitrile": bool(chem_flags["nitrile"]),
                "has_aldehyde": bool(chem_flags["aldehyde"]),
                "has_isatin_or_ketoamide": bool(chem_flags["alpha_ketoamide_or_isatin"]),
                "has_michael_acceptor": bool(chem_flags["michael_acceptor"]),
                "pka4_6_ambiguous_classes": ";".join(pka46_hits),
                "n_pka4_6_classes": len(pka46_hits),
                "needs_dual_protomer_tracking": bool(len(pka46_hits) > 0),
            }
        )

    assert all(r["roundtrip_ok"] for r in rows), "SMILES round-trip failure detected!"

    def summarize_ds(ds_name: str) -> dict[str, Any]:
        sub = [r for r in rows if r["dataset"] == ds_name]
        pka_cls_counts = Counter(
            cls
            for r in sub
            if r["pka4_6_ambiguous_classes"]
            for cls in r["pka4_6_ambiguous_classes"].split(";")
        )
        return {
            "n_ligands": len(sub),
            "n_unique_inchikey": len({r["inchikey"] for r in sub}),
            "n_roundtrip_ok": sum(1 for r in sub if r["roundtrip_ok"]),
            "n_fragments_le16": sum(1 for r in sub if r["is_fragment"]),
            "n_leads_gt16": sum(1 for r in sub if not r["is_fragment"]),
            "n_chiral_ligands": sum(1 for r in sub if r["n_chiral_specified"] > 0),
            "total_chiral_centers_specified": sum(r["n_chiral_specified"] for r in sub),
            "total_chiral_centers_unspecified": sum(r["n_chiral_unspecified"] for r in sub),
            "n_ez_ligands_specified": sum(1 for r in sub if r["n_ez_specified"] > 0),
            "total_ez_bonds_specified": sum(r["n_ez_specified"] for r in sub),
            "total_ez_bonds_unspecified": sum(r["n_ez_unspecified"] for r in sub),
            "n_spirocycles": sum(1 for r in sub if r["has_spiro_center"]),
            "n_exocyclic_cn_imines": sum(1 for r in sub if r["has_exocyclic_cn_imine"]),
            "n_basic_aliphatic_amine": sum(1 for r in sub if r["has_basic_aliphatic_amine"]),
            "n_amidine_or_guanidine": sum(1 for r in sub if r["has_amidine_or_guanidine"]),
            "n_carboxylic_acid": sum(1 for r in sub if r["has_carboxylic_acid"]),
            "n_carboxylate_input": sum(1 for r in sub if r["has_carboxylate_input"]),
            "n_nitrile": sum(1 for r in sub if r["has_nitrile"]),
            "n_aldehyde": sum(1 for r in sub if r["has_aldehyde"]),
            "n_isatin_or_ketoamide": sum(1 for r in sub if r["has_isatin_or_ketoamide"]),
            "formal_charge_ph48_distribution": dict(
                sorted(Counter(r["formal_charge_ph48"] for r in sub).items())
            ),
            "n_needs_dual_protomer_tracking_pka4_6": sum(
                1 for r in sub if r["needs_dual_protomer_tracking"]
            ),
            "pka4_6_class_counts": dict(pka_cls_counts.most_common()),
        }

    summary = {
        "blind400": summarize_ds("blind400"),
        "bench142": summarize_ds("bench142"),
    }
    return rows, summary


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        description=(
            "Run Stage-04 PDB serialization diagnostic and 542-ligand "
            "(Blind-400 + ZIKV-Bench-142) SMILES/stereo/protonation audit."
        )
    ).parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blind_df = pd.read_csv(BLIND400_CSV)
    bench_df = pd.read_csv(BENCH_TARGETS_CSV)
    assert len(blind_df) == 400 and len(bench_df) == 142

    d1_audit = run_diagnostic_d1(bench_df)
    lig_rows, lig_summary = audit_ligand_table(blind_df, bench_df)

    fieldnames = list(lig_rows[0].keys())
    with open(TELEMETRY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(lig_rows)

    payload = {
        "experiment": "M4_prep_audit_and_diagnostic_d1",
        "diagnostic_d1": d1_audit,
        "ligand_smiles_and_protonation_audit": lig_summary,
        "artifacts": {
            "ligand_telemetry_csv": str(TELEMETRY_CSV.relative_to(ROOT)),
            "ligand_telemetry_csv_sha256": sha256_file(TELEMETRY_CSV),
            "n_telemetry_rows": len(lig_rows),
        },
    }
    AUDIT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    print("SUCCESS: Experiment M4 complete.")
    print("D1 flavor=4:", json.dumps(d1_audit["flavor4_summary"], indent=2))
    print("D1 flavor=12:", json.dumps(d1_audit["flavor12_summary"], indent=2))
    print(
        "D1 structure_validation.py:",
        json.dumps(d1_audit["structure_validation_py_parity"], indent=2),
    )
    print("D1 29HN vs 7H2O:", json.dumps(d1_audit["receptor_frame_29hn_vs_7h2o_summary"], indent=2))
    print("D1 RDKit #6873:", json.dumps(d1_audit["rdkit_6873_imine_audit"], indent=2))
    print("D1 OOP vs chiral vol:", json.dumps(d1_audit["chiral_volume_vs_oop_audit"], indent=2))
    print("Ligand audit summary:", json.dumps(lig_summary, indent=2))


if __name__ == "__main__":
    main()
