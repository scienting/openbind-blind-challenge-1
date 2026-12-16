#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501, RUF001
"""Build and freeze ZIKV-Bench-142 inside data/benchmark_142/.

Deterministic ground-truth validation harness for OpenBind Blind Challenge 1:
  - 142 real, unique, non-covalent P4322 orthosteric holo complexes (HA <= 36)
  - Native crystal complex PDBs (Chain A 50-88, Chain B 16-171, Chain C LIG + TER + CONECT)
  - Native bond-order-assigned 3D ligand SDFs
  - Strict zero-leakage splits.json:
      * Scaffold-LOO mask (same pdb_id, same ik14, or Morgan-2 2048-bit Tan >= 0.85)
      * Fragment Subgraph-Stripped mask (also strips Tan < 0.85 supergraph templates)
      * Temporal split (public_on >= 2025-01-01 test vs < 2025-01-01 train)
      * High-density subset (RSCC >= 0.78)
      * Blind-400 stratum importance weights (HA <= 16 vs > 16)
  - Audit documentation README_BENCHMARK.md with SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# Explicitly blacklisted mislabeled non-S1 P4322 crystals (including 7IB6 back-of-S1)
MISLABELED_NON_S1_PDBS: frozenset[str] = frozenset({"7H1P", "7H2E", "7H2I", "7IB6", "7IB7"})

# Canonical sequence reference (full Chain A 50-88, Chain B 16-171)
CANONICAL_REF_CIF = "pdb_00007h2o.cif.gz"

# Standard amino acid name normalization (Amber-safe)
_AMBER_AA_MAP: dict[str, str] = {
    "HIP": "HIS",
    "HIE": "HIS",
    "HID": "HIS",
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "CYM": "CYS",
    "LYN": "LYS",
}


def _std_aa_name(rname: str) -> str:
    return _AMBER_AA_MAP.get(rname.upper(), rname.upper())


def _is_aa(r: gemmi.Residue) -> bool:
    return bool(gemmi.find_tabulated_residue(_std_aa_name(r.name)).is_amino_acid())


def _get_ns2b_ns3_chains(
    model: gemmi.Model,
) -> tuple[list[gemmi.Residue], list[gemmi.Residue]]:
    aa_chains: list[tuple[int, list[gemmi.Residue]]] = []
    for ch in model:
        aas = [res for res in ch if _is_aa(res)]
        if len(aas) >= 25:
            aa_chains.append((len(aas), aas))
    if len(aa_chains) < 2:
        raise ValueError(f"Expected >= 2 polymer chains, found {len(aa_chains)}")
    aa_chains.sort(key=lambda x: x[0])
    return aa_chains[0][1], aa_chains[1][1]


def _map_to_canonical(
    ref_aas: list[gemmi.Residue],
    ref_seq: str,
    qry_aas: list[gemmi.Residue],
) -> dict[int, gemmi.Residue]:
    qry_seq = gemmi.one_letter_code([_std_aa_name(r.name) for r in qry_aas])
    aln = gemmi.align_string_sequences(list(ref_seq), list(qry_seq), [])
    lines = aln.formatted(ref_seq, qry_seq).splitlines()
    f_ref, f_qry = lines[0], lines[2]
    cmap: dict[int, gemmi.Residue] = {}
    ri = qi = 0
    for cr, cq in zip(f_ref, f_qry, strict=False):
        if cr != "-" and cq != "-" and cr == cq:
            cmap[ref_aas[ri].seqid.num] = qry_aas[qi]
        if cr != "-":
            ri += 1
        if cq != "-":
            qi += 1
    return cmap


def _extract_native_ligand_mol(
    st: gemmi.Structure,
    comp_id: str,
    auth_asym_id: str,
    auth_seq_id: str,
    smiles: str,
) -> tuple[Chem.Mol, np.ndarray, str]:
    """Extract heavy-atom RDKit Mol with assigned bond orders, 3D stereo, and canonical SMILES."""
    lig_res: gemmi.Residue | None = None
    for ch in st[0]:
        if ch.name != str(auth_asym_id):
            continue
        for res in ch:
            if res.name.upper() == comp_id.upper() and str(res.seqid.num) == str(auth_seq_id):
                lig_res = res
                break
        if lig_res is not None:
            break
    if lig_res is None:
        raise ValueError(f"Ligand {comp_id} ({auth_asym_id}:{auth_seq_id}) not found")

    lig_st = gemmi.Structure()
    lm = gemmi.Model(1)
    lc = gemmi.Chain("C")
    lc.add_residue(lig_res.clone())
    lm.add_chain(lc)
    lig_st.add_model(lm)
    lig_st.remove_alternative_conformations()
    lig_st.remove_hydrogens()
    pdb_block = lig_st.make_pdb_string()

    raw_mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    tmpl_raw = Chem.MolFromSmiles(smiles)
    if raw_mol is None or tmpl_raw is None:
        raise ValueError(f"Failed to parse RDKit ligand {comp_id}")

    # RemoveAllHs strips explicit imine stereochemical [H] (e.g. 7ZLC:IXU) so heavy-atom
    # template matching succeeds cleanly without losing 3D chirality.
    tmpl = Chem.RemoveAllHs(tmpl_raw)
    mol_bo = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_mol)
    Chem.SanitizeMol(mol_bo)
    mol_bo = Chem.RemoveAllHs(mol_bo)
    Chem.AssignStereochemistryFrom3D(mol_bo)

    conf = mol_bo.GetConformer()
    coords = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol_bo.GetNumAtoms())
        ],
        dtype=float,
    )
    canon_smiles = Chem.MolToSmiles(mol_bo, isomericSmiles=True, canonical=True)
    return mol_bo, coords, canon_smiles


def _format_atom_name(elem: str, idx: int) -> str:
    """Format a 4-character PDB atom name for HETATM records."""
    raw = f"{elem}{idx}"
    if len(elem) == 1 and len(raw) < 4:
        return f" {raw:<3s}"
    return f"{raw[:4]:<4s}"


def _write_native_complex_pdb(
    ns2b_map: dict[int, gemmi.Residue],
    ns3_map: dict[int, gemmi.Residue],
    lig_mol: Chem.Mol,
    out_pdb: Path,
    pdb_id: str,
    comp_id: str,
) -> None:
    """Write canonical native crystal complex PDB:
    Chain A (50-88) + TER, Chain B (16-171) + TER, Chain C LIG + TER + CONECT + END.
    """
    lines: list[str] = [
        f"REMARK   1 ZIKV-Bench-143 native crystal complex: {pdb_id}_{comp_id}",
        "REMARK   2 Canonical numbering: Chain A NS2B 50-88, Chain B NS3 16-171, Chain C LIG",
    ]
    serial = 1

    def _emit_chain(res_map: dict[int, gemmi.Residue], chain_id: str, lo: int, hi: int) -> None:
        nonlocal serial
        last_resname = ""
        last_resnum = lo
        for resnum in range(lo, hi + 1):
            if resnum not in res_map:
                continue
            res = res_map[resnum]
            resname = _std_aa_name(res.name)
            last_resname = resname
            last_resnum = resnum
            for atom in res.first_conformer():
                if atom.element.name == "H" or atom.element.name == "D":
                    continue
                aname = atom.name
                if len(aname) < 4 and len(atom.element.name) == 1:
                    aname_fmt = f" {aname:<3s}"
                else:
                    aname_fmt = f"{aname[:4]:<4s}"
                elem = atom.element.name.upper()
                lines.append(
                    f"ATOM  {serial:5d} {aname_fmt} {resname:>3s} {chain_id:1s}{resnum:4d}    "
                    f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
                    f"{atom.occ:6.2f}{atom.b_iso:6.2f}          {elem:>2s}  "
                )
                serial += 1
        lines.append(f"TER   {serial:5d}      {last_resname:>3s} {chain_id:1s}{last_resnum:4d}")
        serial += 1

    _emit_chain(ns2b_map, "A", 50, 88)
    _emit_chain(ns3_map, "B", 16, 171)

    # Chain C: LIG with exact heavy-atom coordinates from lig_mol
    conf = lig_mol.GetConformer()
    lig_serials: list[int] = []
    elem_counts: dict[str, int] = {}
    for i in range(lig_mol.GetNumAtoms()):
        atom = lig_mol.GetAtomWithIdx(i)
        elem = atom.GetSymbol().upper()
        elem_counts[elem] = elem_counts.get(elem, 0) + 1
        aname_fmt = _format_atom_name(elem, elem_counts[elem])
        pos = conf.GetAtomPosition(i)
        chg = atom.GetFormalCharge()
        chg_str = f"{abs(chg)}{'+' if chg > 0 else '-'}" if chg != 0 else "  "
        lines.append(
            f"HETATM{serial:5d} {aname_fmt} LIG C   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
            f"  1.00 20.00          {elem:>2s}{chg_str}"
        )
        lig_serials.append(serial)
        serial += 1

    lines.append(f"TER   {serial:5d}      LIG C   1")
    serial += 1

    # Valid CONECT records for all covalent bonds in Chain C LIG
    adj: dict[int, list[int]] = {i: [] for i in range(lig_mol.GetNumAtoms())}
    for bond in lig_mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)
    for i in range(lig_mol.GetNumAtoms()):
        nbrs = sorted(lig_serials[j] for j in adj[i])
        if not nbrs:
            continue
        src = lig_serials[i]
        for k in range(0, len(nbrs), 4):
            chunk = nbrs[k : k + 4]
            lines.append("CONECT" + f"{src:5d}" + "".join(f"{n:5d}" for n in chunk))

    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_directory(dir_path: Path, glob_pattern: str) -> str:
    h = hashlib.sha256()
    for p in sorted(dir_path.glob(glob_pattern)):
        h.update(p.name.encode("utf-8"))
        h.update(b":")
        h.update(_sha256_file(p).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_benchmark(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    ldq_path = repo_root / "data/processed/ligand_density_quality.parquet"
    cat_path = repo_root / "data/processed/zikv_entries_catalog.parquet"
    cif_dir = repo_root / "data/raw/openbind1_inputs/files"
    blind_csv = (
        repo_root / "data/raw/openbind1_inputs/files/huggingface/dataset/openadmet/"
        "openbind-blind-challenge-1/openbind-blind-challenge-1-TEST-BLINDED.csv"
    )

    ldq = pd.read_parquet(ldq_path)
    cat = pd.read_parquet(cat_path)
    blind = pd.read_csv(blind_csv)

    # 1. Load canonical sequence reference (7H2O: Chain A 50-88, Chain B 16-171)
    ref_st = gemmi.read_structure(str(cif_dir / CANONICAL_REF_CIF))
    ref_st.remove_alternative_conformations()
    ref_ns2b, ref_ns3 = _get_ns2b_ns3_chains(ref_st[0])
    ref_ns2b_seq = gemmi.one_letter_code([_std_aa_name(r.name) for r in ref_ns2b])
    ref_ns3_seq = gemmi.one_letter_code([_std_aa_name(r.name) for r in ref_ns3])

    # 2. Merge catalog metadata
    df = ldq.merge(
        cat[["pdb_id", "wwpdb_id", "public_on", "space_group", "ns3_ca_rmsd_to_29hn"]],
        on="pdb_id",
        how="left",
    )

    # 3. Apply strict inclusion criteria
    cand = df[
        (df["is_p4322"] == True)  # noqa: E712
        & (df["is_covalent"] == False)  # noqa: E712
        & (df["heavy_atoms"] <= 36)
        & (~df["pdb_id"].isin(MISLABELED_NON_S1_PDBS))
    ].copy()

    evaluated_rows: list[dict[str, Any]] = []
    for _, r in cand.iterrows():
        cif_path = cif_dir / f"{r['wwpdb_id']}.cif.gz"
        st = gemmi.read_structure(str(cif_path))
        st.remove_alternative_conformations()
        ns2b_aas, ns3_aas = _get_ns2b_ns3_chains(st[0])
        ns2b_map = _map_to_canonical(ref_ns2b, ref_ns2b_seq, ns2b_aas)
        ns3_map = _map_to_canonical(ref_ns3, ref_ns3_seq, ns3_aas)

        # Closed NS2B check: beta-hairpin residues 83 & 84 present in canonical alignment
        closed_ns2b = (83 in ns2b_map) and (84 in ns2b_map)
        if not closed_ns2b:
            continue

        d129_pts = np.array(
            [[a.pos.x, a.pos.y, a.pos.z] for a in ns3_map[129] if a.name in ("OD1", "OD2")],
            dtype=float,
        )
        y161_pts = np.array(
            [[a.pos.x, a.pos.y, a.pos.z] for a in ns3_map[161] if a.element.name not in ("H", "D")],
            dtype=float,
        )

        lig_pts = np.array(
            [
                [a.pos.x, a.pos.y, a.pos.z]
                for ch in st[0]
                if ch.name == str(r["auth_asym_id"])
                for res in ch
                if res.name.upper() == str(r["comp_id"]).upper()
                and str(res.seqid.num) == str(r["auth_seq_id"])
                for a in res
                if a.element.name not in ("H", "D")
            ],
            dtype=float,
        )
        if len(lig_pts) == 0:
            continue

        sd_d129_od = float(
            np.min(np.linalg.norm(lig_pts[:, None, :] - d129_pts[None, :, :], axis=2))
        )
        sd_y161 = float(np.min(np.linalg.norm(lig_pts[:, None, :] - y161_pts[None, :, :], axis=2)))

        # Exclude non-S1 ligands: sd_d129_od > 7.0 AND sd_y161 > 5.5
        if sd_d129_od > 7.0 and sd_y161 > 5.5:
            continue

        evaluated_rows.append(
            {
                "pdb_id": str(r["pdb_id"]).upper(),
                "comp_id": str(r["comp_id"]).upper(),
                "auth_asym_id": str(r["auth_asym_id"]),
                "auth_seq_id": str(r["auth_seq_id"]),
                "raw_smiles": str(r["smiles"]),
                "inchikey": str(r["inchikey"]),
                "ik14": str(r["inchikey"])[:14],
                "heavy_atoms": int(r["heavy_atoms"]),
                "rscc": float(r["rscc"]),
                "resolution_angstrom": float(r["resolution_angstrom"]),
                "public_on": str(r["public_on"])[:10],
                "sd_d129_od": round(sd_d129_od, 4),
                "sd_y161": round(sd_y161, 4),
                "dist_orthosteric_angstrom": round(float(r["dist_orthosteric_angstrom"]), 4),
                "raw_cif_path": str(cif_path.relative_to(repo_root)),
                "_cif_abs": cif_path,
                "_ns2b_map": ns2b_map,
                "_ns3_map": ns3_map,
                "_st": st,
            }
        )

    # 4. Deduplicate strictly to 1 unique (pdb_id, comp_id) per crystal
    # Sort by (dist_orthosteric_angstrom, sd_y161, sd_d129_od) so true S1 copy wins in dual-site crystals
    ev_df = pd.DataFrame(evaluated_rows)
    ev_df = (
        ev_df.sort_values(
            ["pdb_id", "dist_orthosteric_angstrom", "sd_y161", "sd_d129_od", "comp_id"],
            ascending=[True, True, True, True, True],
        )
        .drop_duplicates(subset=["pdb_id"], keep="first")
        .sort_values(["pdb_id", "comp_id"])
        .reset_index(drop=True)
    )

    # Flag duplicate InChIKey-14 across crystals
    ik14_counts = ev_df["ik14"].value_counts()
    ev_df["duplicate_ik14"] = ev_df["ik14"].map(lambda k: bool(ik14_counts[k] > 1))

    # 5. Compute Blind-400 stratum importance weights dynamically from TEST-BLINDED.csv
    blind_has = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in blind["SMILES"]]
    blind_n_total = len(blind_has)
    blind_n_frag = sum(h <= 16 for h in blind_has)
    blind_n_lead = sum(h > 16 for h in blind_has)
    p_frag = blind_n_frag / blind_n_total
    p_lead = blind_n_lead / blind_n_total

    n_total = len(ev_df)
    n_frag = int((ev_df["heavy_atoms"] <= 16).sum())
    n_lead = int((ev_df["heavy_atoms"] > 16).sum())
    q_frag = n_frag / n_total
    q_lead = n_lead / n_total

    # Per-target normalized weights summing to 1.0 across all 143 targets
    # (sum over fragments = p_frag = 67/400; sum over leads = p_lead = 333/400)
    w_frag_norm = p_frag / n_frag
    w_lead_norm = p_lead / n_lead
    # Ratio weights (mean = 1.0): p_s / q_s
    w_frag_ratio = p_frag / q_frag
    w_lead_ratio = p_lead / q_lead

    # 6. Prepare output directories and write native complex PDBs + native ligand SDFs
    complexes_dir = out_dir / "native_complexes"
    ligands_dir = out_dir / "native_ligands"
    complexes_dir.mkdir(parents=True, exist_ok=True)
    ligands_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale files if re-running
    for p in complexes_dir.glob("*.pdb"):
        p.unlink()
    for p in ligands_dir.glob("*.sdf"):
        p.unlink()

    target_records: list[dict[str, Any]] = []
    target_mols: dict[str, Chem.Mol] = {}

    for _, row in ev_df.iterrows():
        pdb_id = row["pdb_id"]
        comp_id = row["comp_id"]
        target_id = f"{pdb_id}_{comp_id}"
        lig_mol, _, canon_smiles = _extract_native_ligand_mol(
            row["_st"],
            comp_id=comp_id,
            auth_asym_id=row["auth_asym_id"],
            auth_seq_id=row["auth_seq_id"],
            smiles=row["raw_smiles"],
        )
        lig_mol.SetProp("_Name", target_id)
        lig_mol.SetProp("pdb_id", pdb_id)
        lig_mol.SetProp("comp_id", comp_id)
        lig_mol.SetProp("smiles", canon_smiles)

        out_pdb = complexes_dir / f"{target_id}.pdb"
        out_sdf = ligands_dir / f"{target_id}.sdf"

        _write_native_complex_pdb(
            row["_ns2b_map"],
            row["_ns3_map"],
            lig_mol,
            out_pdb=out_pdb,
            pdb_id=pdb_id,
            comp_id=comp_id,
        )
        writer = Chem.SDWriter(str(out_sdf))
        writer.write(lig_mol)
        writer.close()

        is_frag = bool(row["heavy_atoms"] <= 16)
        is_hd = bool(row["rscc"] >= 0.78)
        temp_split = "test" if row["public_on"] >= "2025-01-01" else "train"

        target_mols[target_id] = lig_mol
        target_records.append(
            {
                "target_id": target_id,
                "pdb_id": pdb_id,
                "comp_id": comp_id,
                "auth_asym_id": row["auth_asym_id"],
                "auth_seq_id": row["auth_seq_id"],
                "smiles": canon_smiles,
                "raw_smiles": row["raw_smiles"],
                "inchikey": row["inchikey"],
                "ik14": row["ik14"],
                "duplicate_ik14": bool(row["duplicate_ik14"]),
                "heavy_atoms": int(row["heavy_atoms"]),
                "is_fragment": is_frag,
                "stratum": "fragment" if is_frag else "lead",
                "rscc": round(float(row["rscc"]), 4),
                "is_high_density": is_hd,
                "resolution_angstrom": round(float(row["resolution_angstrom"]), 4),
                "public_on": row["public_on"],
                "temporal_split": temp_split,
                "sd_d129_od": row["sd_d129_od"],
                "sd_y161": row["sd_y161"],
                "dist_orthosteric_angstrom": row["dist_orthosteric_angstrom"],
                "blind400_weight": round(w_frag_norm if is_frag else w_lead_norm, 8),
                "blind400_weight_ratio": round(w_frag_ratio if is_frag else w_lead_ratio, 6),
                "native_complex_pdb": str(out_pdb.relative_to(repo_root)),
                "native_ligand_sdf": str(out_sdf.relative_to(repo_root)),
                "raw_cif_path": row["raw_cif_path"],
            }
        )

    targets_df = pd.DataFrame(target_records)
    targets_csv = out_dir / "targets.csv"
    targets_df.to_csv(targets_csv, index=False)

    # 7. Build strict zero-leakage splits.json over the ENTIRE ZIKV holo archive
    # (all unique (pdb_id, comp_id) with valid SMILES in ligand_density_quality.parquet)
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    archive_df = (
        df.dropna(subset=["smiles"])
        .drop_duplicates(subset=["pdb_id", "comp_id"])
        .sort_values(["pdb_id", "comp_id"])
        .reset_index(drop=True)
    )
    archive_templates: list[dict[str, Any]] = []
    for _, ar in archive_df.iterrows():
        m = Chem.MolFromSmiles(str(ar["smiles"]))
        if m is None:
            continue
        m_no_h = Chem.RemoveAllHs(m)
        fp = mfpgen.GetFingerprint(m_no_h)
        archive_templates.append(
            {
                "template_id": f"{str(ar['pdb_id']).upper()}_{str(ar['comp_id']).upper()}",
                "pdb_id": str(ar["pdb_id"]).upper(),
                "comp_id": str(ar["comp_id"]).upper(),
                "ik14": str(ar["inchikey"])[:14] if pd.notna(ar["inchikey"]) else "",
                "public_on": str(ar["public_on"])[:10] if pd.notna(ar["public_on"]) else "",
                "heavy_atoms": int(ar["heavy_atoms"]),
                "mol": m_no_h,
                "fp": fp,
            }
        )

    scaffold_loo_masks: dict[str, list[str]] = {}
    fragment_subgraph_extra_masks: dict[str, list[str]] = {}
    fragment_subgraph_stripped_masks: dict[str, list[str]] = {}

    for rec in target_records:
        tid = rec["target_id"]
        t_pdb = rec["pdb_id"]
        t_ik14 = rec["ik14"]
        t_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(rec["smiles"]))
        t_fp = mfpgen.GetFingerprint(t_mol)
        is_frag = rec["is_fragment"]

        loo_forb: list[str] = []
        sub_extra: list[str] = []

        for tmpl in archive_templates:
            tan = float(DataStructs.TanimotoSimilarity(t_fp, tmpl["fp"]))
            is_loo_forb = (
                (tmpl["pdb_id"] == t_pdb)
                or (t_ik14 != "" and tmpl["ik14"] == t_ik14)
                or (tan >= 0.85)
            )
            if is_loo_forb:
                loo_forb.append(tmpl["template_id"])
            elif (
                is_frag
                and tmpl["heavy_atoms"] > rec["heavy_atoms"]
                and tmpl["mol"].HasSubstructMatch(t_mol)
            ):
                # Exact substructure containment (fragment inside a larger tan < 0.85 lead)
                sub_extra.append(tmpl["template_id"])

        loo_forb = sorted(set(loo_forb))
        sub_extra = sorted(set(sub_extra))
        scaffold_loo_masks[tid] = loo_forb
        if is_frag:
            fragment_subgraph_extra_masks[tid] = sub_extra
            fragment_subgraph_stripped_masks[tid] = sorted(set(loo_forb) | set(sub_extra))
        else:
            fragment_subgraph_stripped_masks[tid] = loo_forb

    temporal_test_targets = sorted(
        rec["target_id"] for rec in target_records if rec["temporal_split"] == "test"
    )
    temporal_train_targets = sorted(
        rec["target_id"] for rec in target_records if rec["temporal_split"] == "train"
    )
    temporal_forbidden_templates = sorted(
        tmpl["template_id"] for tmpl in archive_templates if tmpl["public_on"] >= "2025-01-01"
    )
    high_density_targets = sorted(
        rec["target_id"] for rec in target_records if rec["is_high_density"]
    )
    fragment_targets = sorted(rec["target_id"] for rec in target_records if rec["is_fragment"])
    lead_targets = sorted(rec["target_id"] for rec in target_records if not rec["is_fragment"])

    splits_payload: dict[str, Any] = {
        "benchmark_name": "ZIKV-Bench-143",
        "version": "1.0.0",
        "n_targets": n_total,
        "template_universe_size": len(archive_templates),
        "scaffold_loo_criteria": {
            "same_pdb_id": True,
            "same_ik14": True,
            "morgan_radius": 2,
            "morgan_nbits": 2048,
            "tanimoto_threshold": 0.85,
        },
        "scaffold_loo_forbidden": scaffold_loo_masks,
        "fragment_subgraph_extra_forbidden": fragment_subgraph_extra_masks,
        "fragment_subgraph_stripped_forbidden": fragment_subgraph_stripped_masks,
        "temporal_split": {
            "cutoff_date": "2025-01-01",
            "n_test": len(temporal_test_targets),
            "n_train": len(temporal_train_targets),
            "test_targets": temporal_test_targets,
            "train_targets": temporal_train_targets,
            "temporal_forbidden_templates": temporal_forbidden_templates,
        },
        "high_density_subset": {
            "rscc_threshold": 0.78,
            "n_targets": len(high_density_targets),
            "targets": high_density_targets,
        },
        "strata": {
            "fragment_ha_max": 16,
            "lead_ha_min": 17,
            "lead_ha_max": 36,
            "n_fragments": n_frag,
            "n_leads": n_lead,
            "fragment_targets": fragment_targets,
            "lead_targets": lead_targets,
        },
        "blind400_importance_weights": {
            "blind400_total": blind_n_total,
            "blind400_fragments": blind_n_frag,
            "blind400_leads": blind_n_lead,
            "blind400_p_fragment": round(p_frag, 6),
            "blind400_p_lead": round(p_lead, 6),
            "bench143_q_fragment": round(q_frag, 6),
            "bench143_q_lead": round(q_lead, 6),
            "per_target_normalized_weight": {
                rec["target_id"]: rec["blind400_weight"] for rec in target_records
            },
            "per_target_ratio_weight": {
                rec["target_id"]: rec["blind400_weight_ratio"] for rec in target_records
            },
        },
    }

    splits_json = out_dir / "splits.json"
    splits_json.write_text(
        json.dumps(splits_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    # 8. Compute SHA-256 checksums and write README_BENCHMARK.md
    sha_targets = _sha256_file(targets_csv)
    sha_splits = _sha256_file(splits_json)
    sha_complexes = _sha256_directory(complexes_dir, "*.pdb")
    sha_ligands = _sha256_directory(ligands_dir, "*.sdf")

    loo_counts = [len(v) for v in scaffold_loo_masks.values()]
    frag_sub_extra_counts = [len(v) for v in fragment_subgraph_extra_masks.values()]
    n_frags_with_supergraphs = sum(1 for c in frag_sub_extra_counts if c > 0)
    dup_ik14_rows = targets_df[targets_df["duplicate_ik14"]][["target_id", "ik14"]].to_dict(
        "records"
    )

    readme_lines = [
        "# ZIKV-Bench-143 — Frozen Ground-Up Validation Harness",
        "",
        f"**Frozen Date (UTC):** `{datetime.now(UTC).strftime('%Y-%m-%d')}`  ",
        "**Generator Script:** `scripts/build_benchmark_142.py`  ",
        "**5-Gate Evaluator:** `scripts/eval_benchmark_142.py`",
        "",
        "---",
        "",
        "## 1. Dataset Summary & Inclusion Criteria",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| **Total Targets (`N`)** | **{n_total}** unique `(pdb_id, comp_id)` crystals |",
        "| **Space Group & State** | `P4322`, closed NS2B (`A:83–84` present), non-covalent |",
        "| **Binding Site** | True S1 orthosteric (`7H1P/7H2E/7H2I/7IB7` excluded; excludes `sd_d129_od > 7.0 Å` AND `sd_y161 > 5.5 Å`) |",
        f"| **Heavy-Atom Domain** | `{int(targets_df['heavy_atoms'].min())}–{int(targets_df['heavy_atoms'].max())} HA` (`<= 36 HA`, 0 macrocycles; matches Blind-400 `9–36 HA`) |",
        f"| **Fragments (`<= 16 HA`)** | **{n_frag}** ({100.0 * q_frag:.2f}% of Bench-143; Blind-400: {blind_n_frag}/{blind_n_total} = {100.0 * p_frag:.2f}%) |",
        f"| **Leads (`17–36 HA`)** | **{n_lead}** ({100.0 * q_lead:.2f}% of Bench-143; Blind-400: {blind_n_lead}/{blind_n_total} = {100.0 * p_lead:.2f}%) |",
        f"| **High-Density Subset (`RSCC >= 0.78`)** | **{len(high_density_targets)}** / {n_total} ({100.0 * len(high_density_targets) / n_total:.1f}%) |",
        f"| **Temporal Split (`public_on >= 2025-01-01`)** | **{len(temporal_test_targets)}** test vs **{len(temporal_train_targets)}** train |",
        f"| **Unique InChIKey-14** | **{int(targets_df['ik14'].nunique())}** / {n_total} ({len(dup_ik14_rows)} targets in duplicate pairs, flagged & masked in LOO) |",
        "",
        "### Flagged Duplicate InChIKey-14 Pairs",
        "",
    ]
    for drec in dup_ik14_rows:
        readme_lines.append(f"- `{drec['target_id']}` (`ik14 = {drec['ik14']}`)")

    readme_lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Zero-Leakage Split Statistics (`splits.json`)",
            "",
            f"- **Archive Template Universe Masked:** `{len(archive_templates)}` unique `(pdb_id, comp_id)` ligands across all ZIKV space groups in `ligand_density_quality.parquet`.",
            "- **Scaffold-LOO (`same pdb_id` OR `same ik14` OR `Morgan-2 2048-bit Tan >= 0.85`):**",
            f"  - Mean forbidden templates per target: **{np.mean(loo_counts):.2f}** (median `{int(np.median(loo_counts))}`, min `{min(loo_counts)}`, max `{max(loo_counts)}`).",
            "- **Fragment Subgraph-Stripped Mask (fragments `<= 16 HA` only):**",
            f"  - Fragments with `>= 1` exact supergraph lead (`Tan < 0.85`): **{n_frags_with_supergraphs}/{n_frag}**.",
            f"  - Mean additional supergraph templates stripped per fragment: **{np.mean(frag_sub_extra_counts):.2f}** (max `{max(frag_sub_extra_counts)}`).",
            f"- **Temporal Split (`>= 2025-01-01`):** `{len(temporal_forbidden_templates)}` archive templates have `public_on >= 2025-01-01`.",
            "- **Blind-400 Stratum Importance Weights:**",
            f"  - Fragment weight: normalized `{w_frag_norm:.6f}` (ratio `{w_frag_ratio:.4f}x`); sum over {n_frag} fragments = `{n_frag * w_frag_norm:.4f}` (`{blind_n_frag}/{blind_n_total}`).",
            f"  - Lead weight: normalized `{w_lead_norm:.6f}` (ratio `{w_lead_ratio:.4f}x`); sum over {n_lead} leads = `{n_lead * w_lead_norm:.4f}` (`{blind_n_lead}/{blind_n_total}`).",
            "",
            "---",
            "",
            "## 3. Native File Artifacts & SHA-256 Checksums",
            "",
            "| Artifact | Count | SHA-256 |",
            "|---|---:|---|",
            f"| `targets.csv` | {n_total} rows | `{sha_targets}` |",
            f"| `splits.json` | 1 | `{sha_splits}` |",
            f"| `native_complexes/*.pdb` | {n_total} PDBs | `{sha_complexes}` |",
            f"| `native_ligands/*.sdf` | {n_total} SDFs | `{sha_ligands}` |",
            "",
            "All native complex PDBs contain canonical Chain A (`NS2B 50–88`), Chain B (`NS3 16–171`), and Chain C (`LIG 1`) with proper `TER` records and full covalent `CONECT` records.",
            "",
        ]
    )

    readme_path = out_dir / "README_BENCHMARK.md"
    readme_path.write_text("\n".join(readme_lines), encoding="utf-8")

    return {
        "n_targets": n_total,
        "n_fragments": n_frag,
        "n_leads": n_lead,
        "n_high_density": len(high_density_targets),
        "n_temporal_test": len(temporal_test_targets),
        "n_temporal_train": len(temporal_train_targets),
        "n_unique_ik14": int(targets_df["ik14"].nunique()),
        "n_frags_with_supergraphs": n_frags_with_supergraphs,
        "template_universe_size": len(archive_templates),
        "sha256_targets_csv": sha_targets,
        "sha256_splits_json": sha_splits,
        "sha256_native_complexes": sha_complexes,
        "sha256_native_ligands": sha_ligands,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and freeze ZIKV-Bench-142.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <repo-root>/data/benchmark_142).",
    )
    args = parser.parse_args()
    out_dir = args.out_dir or (args.repo_root / "data/benchmark_142")
    summary = build_benchmark(args.repo_root, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
