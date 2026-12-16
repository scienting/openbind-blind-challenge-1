#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Build zero-leakage benchmark_splits.json and unseen17_manifest.csv for ZIKV-Bench-142.

Outputs (in data/benchmark_142/):
  1. benchmark_splits.json:
     - Crystal-LOO (`same_pdb_id OR same_ik14 OR Morgan2_2048_Tan >= 0.85`)
       with Blind-400 5-tier importance weights (`T1=55.5%, T2=23.75%, T3=4.0%,
       F1=4.0%, F2=12.75%`) plus legacy 2-stratum fragment/lead weights.
     - True Murcko/Series-LOO (`same_pdb_id OR same_ik14 OR same_BemisMurcko_scaffold
       OR Morgan2_2048_Tan >= 0.50`) across all 142 Bench-142 targets against all
       187 clean S1 templates (with internal zero-leakage assertions).
     - Fragment Subgraph-Stripped mask (`HA <= 16` exact substructure containment).
     - Temporal split (`public_on >= 2025-01-01`) and High-Density subset (`RSCC >= 0.78`).
  2. unseen17_manifest.csv:
     - All strictly post-`2025-06-30` clean S1 holos across all space groups,
       explicitly flagging space group, lead/fragment tier, `C143S`/`R107K`
       mutations verified directly from raw mmCIF coordinates & headers,
       `229`-residue non-cZiPro construct shift, and `G_1002347` ECBL-96
       (`7IAQ-7IB7`) membership.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# S1-overlap gate thresholds (7H2O canonical frame, matching build_triage.py)
S1_D129_MAX_A = 7.5
S1_Y161_MAX_A = 6.0

# Worker globals for fast multiprocessed 142 x 187 MCS + S1-overlap evaluation
_G_TEMPLATES: list[dict[str, Any]] = []
_G_D129_COORDS: np.ndarray | None = None
_G_Y161_COORDS: np.ndarray | None = None
_G_MORGAN_GEN: Any = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_7h2o_s1_coords(pdb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract NS3 (chain B) Asp129 OD1/OD2 and Tyr161 heavy atoms from canonical 7H2O.pdb."""
    d129_od: list[list[float]] = []
    y161_ha: list[list[float]] = []
    with pdb_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            if line[21].strip() != "B":
                continue
            resn = line[17:20].strip()
            resi = int(line[22:26].strip())
            atom = line[12:16].strip()
            elem = line[76:78].strip()
            if elem == "H" or atom.startswith("H"):
                continue
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if resn == "ASP" and resi == 129 and atom in ("OD1", "OD2"):
                d129_od.append(xyz)
            elif resn == "TYR" and resi == 161:
                y161_ha.append(xyz)
    assert len(d129_od) == 2, f"Expected 2 Asp129 OD atoms in 7H2O, got {len(d129_od)}"
    assert len(y161_ha) == 12, f"Expected 12 Tyr161 heavy atoms in 7H2O, got {len(y161_ha)}"
    return np.asarray(d129_od, dtype=np.float64), np.asarray(y161_ha, dtype=np.float64)


def min_pairwise_dist(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


def assign_tier_v2(n_heavy: int, mcs_s1_cov: float, tan_s1: float) -> str:
    """Exact Blind-400 v2 tier classification from build_triage.py."""
    if n_heavy > 16:
        if mcs_s1_cov >= 0.75 and tan_s1 >= 0.45:
            return "T1_high_cov_lead"
        if mcs_s1_cov >= 0.50 or tan_s1 >= 0.35:
            return "T2_mid_cov_lead"
        return "T3_novel_lead"
    if mcs_s1_cov >= 0.75 and tan_s1 >= 0.45:
        return "F1_crystal_analog_frag"
    return "F2_ambiguous_frag"


def _compute_mol_features(smiles: str, morgan_gen: Any) -> dict[str, Any]:
    from rdkit.Chem.MolStandardize import rdMolStandardize

    raw = Chem.MolFromSmiles(smiles)
    if raw is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    mol = Chem.RemoveAllHs(raw)
    murcko_raw = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    fp_raw = morgan_gen.GetFingerprint(mol)
    # Tautomer-canonicalize for Murcko & Morgan-2 Series-LOO masking (R5-04 fix)
    try:
        te = rdMolStandardize.TautomerEnumerator()
        mol_canon = Chem.RemoveAllHs(te.Canonicalize(mol))
    except Exception:
        mol_canon = mol
    ik14 = Chem.MolToInchiKey(mol_canon)[:14]
    murcko = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_canon, includeChirality=False)
    fp_canon = morgan_gen.GetFingerprint(mol_canon)
    return {
        "mol": mol,
        "ik14": ik14,
        "murcko": murcko,
        "murcko_raw": murcko_raw,
        "fp": fp_canon,
        "fp_raw": fp_raw,
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
    }


def load_s1_templates(
    repo_root: Path,
    catalog_json: Path,
    entries_cat: pd.DataFrame,
    ldq: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Load all 187 clean S1 templates with 3D coordinates, RDKit features, public_on, and RSCC."""
    cat_data = json.loads(catalog_json.read_text(encoding="utf-8"))
    entries = cat_data["entries"]
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    pub_map = {
        str(r["pdb_id"]).upper(): str(r["public_on"])[:10]
        for _, r in entries_cat.iterrows()
        if pd.notna(r["public_on"])
    }
    wwpdb_map = {
        str(r["pdb_id"]).upper(): str(r["wwpdb_id"])
        for _, r in entries_cat.iterrows()
        if pd.notna(r["wwpdb_id"])
    }
    res_map = {
        str(r["pdb_id"]).upper(): float(r["resolution_angstrom"])
        for _, r in entries_cat.iterrows()
        if pd.notna(r["resolution_angstrom"])
    }
    rscc_map: dict[tuple[str, str], float] = {}
    for _, r in ldq.iterrows():
        key = (str(r["pdb_id"]).upper(), str(r["comp_id"]).upper())
        if pd.notna(r["rscc"]):
            val = float(r["rscc"])
            if key not in rscc_map or val > rscc_map[key]:
                rscc_map[key] = val

    templates: list[dict[str, Any]] = []
    for e in entries:
        sdf_path = repo_root / e["sdf_path"]
        mol_sdf = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)[0]
        if mol_sdf is None or mol_sdf.GetNumConformers() == 0:
            raise ValueError(f"Invalid aligned SDF: {sdf_path}")
        mol = Chem.RemoveAllHs(mol_sdf)
        conf = mol.GetConformer()
        coords = np.asarray(
            [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(mol.GetNumAtoms())
            ],
            dtype=np.float64,
        )
        pdb_id = str(e["pdb_id"]).upper()
        comp_id = str(e["comp_id"]).upper()
        entry_id = str(e["entry_id"])
        feats = _compute_mol_features(str(e["canonical_smiles"]), morgan_gen)
        # Verify canonical SMILES and SDF agree on atom count
        n_sdf = mol.GetNumAtoms()
        n_smi = feats["mol"].GetNumAtoms()
        assert n_sdf == n_smi, f"Heavy-atom mismatch for {entry_id}: SDF={n_sdf} vs SMILES={n_smi}"
        templates.append(
            {
                "entry_id": entry_id,
                "pdb_id": pdb_id,
                "comp_id": comp_id,
                "wwpdb_id": wwpdb_map.get(pdb_id, f"pdb_0000{pdb_id.lower()}"),
                "space_group": str(e["space_group"]),
                "public_on": pub_map.get(pdb_id, ""),
                "resolution_angstrom": res_map.get(pdb_id, float("nan")),
                "rscc": rscc_map.get((pdb_id, comp_id), float("nan")),
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "canonical_smiles": str(e["canonical_smiles"]),
                "ik14": feats["ik14"],
                "murcko": feats["murcko"],
                "murcko_raw": MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False),
                "sdf_path": str(e["sdf_path"]),
                "mol": mol,
                "coords": coords,
                "fp": feats["fp"],
                "fp_raw": morgan_gen.GetFingerprint(mol),
            }
        )
    return templates


def _init_worker(repo_root_str: str, catalog_json_str: str, rec_pdb_str: str) -> None:
    global _G_TEMPLATES, _G_D129_COORDS, _G_Y161_COORDS, _G_MORGAN_GEN
    repo_root = Path(repo_root_str)
    _G_D129_COORDS, _G_Y161_COORDS = parse_7h2o_s1_coords(Path(rec_pdb_str))
    entries_cat = pd.read_parquet(repo_root / "data/processed/zikv_entries_catalog.parquet")
    ldq = pd.read_parquet(repo_root / "data/processed/ligand_density_quality.parquet")
    _G_TEMPLATES = load_s1_templates(repo_root, Path(catalog_json_str), entries_cat, ldq)
    _G_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _evaluate_query_against_s1(task: dict[str, Any]) -> dict[str, Any]:
    """Compute Crystal-LOO, Murcko/Series-LOO, Subgraph masks, and S1-overlap best templates."""
    qid = task["query_id"]
    q_pdb = task["pdb_id"].upper()
    q_ik14_csv = task["ik14"]
    q_smiles = task["smiles"]
    is_frag = bool(task["is_fragment"])
    allowed_date_max: str | None = task.get("allowed_date_max")

    feats = _compute_mol_features(q_smiles, _G_MORGAN_GEN)
    q_mol = feats["mol"]
    q_fp = feats["fp"]
    q_fp_raw = feats["fp_raw"]
    q_ik14 = feats["ik14"]
    q_murcko = feats["murcko"]
    q_murcko_raw = feats["murcko_raw"]
    q_ha = feats["heavy_atoms"]

    d129 = _G_D129_COORDS
    y161 = _G_Y161_COORDS
    assert d129 is not None and y161 is not None

    crystal_forb: list[str] = []
    series_forb: list[str] = []
    frag_sub_extra: list[str] = []

    reason_counts = {
        "same_pdb_id": 0,
        "same_ik14": 0,
        "same_murcko": 0,
        "tan_ge_085": 0,
        "tan_ge_050": 0,
        "murcko_only_beyond_tan050": 0,
    }

    best_crystal: dict[str, Any] | None = None
    best_series: dict[str, Any] | None = None
    best_date_filtered: dict[str, Any] | None = None

    for tmpl in _G_TEMPLATES:
        tid = tmpl["entry_id"]
        tan_canon = float(DataStructs.TanimotoSimilarity(q_fp, tmpl["fp"]))
        tan_raw = float(DataStructs.TanimotoSimilarity(q_fp_raw, tmpl["fp_raw"]))
        tan = max(tan_canon, tan_raw)
        same_pdb = tmpl["pdb_id"] == q_pdb
        same_ik14 = (tmpl["ik14"] == q_ik14) or (bool(q_ik14_csv) and tmpl["ik14"] == q_ik14_csv)
        # Note: all 4 empty-Murcko entries in S1-187 (5H6V_7HS, 5YOF_7HS, 7ZLC_IXU, 7ZVV_V7T)
        # are acyclic Lys/Arg guanidino-peptidomimetics; matching equal Murcko strings masks
        # the entire acyclic peptidomimetic series with zero leakage.
        same_murcko = (tmpl["murcko"] == q_murcko) or (
            bool(q_murcko_raw) and tmpl["murcko_raw"] == q_murcko_raw
        )
        tan_ge_085 = tan >= 0.85
        tan_ge_050 = tan >= 0.50

        if same_pdb:
            reason_counts["same_pdb_id"] += 1
        if same_ik14:
            reason_counts["same_ik14"] += 1
        if same_murcko:
            reason_counts["same_murcko"] += 1
        if tan_ge_085:
            reason_counts["tan_ge_085"] += 1
        if tan_ge_050:
            reason_counts["tan_ge_050"] += 1
        if same_murcko and not (same_pdb or same_ik14 or tan_ge_050):
            reason_counts["murcko_only_beyond_tan050"] += 1

        is_c_forb = same_pdb or same_ik14 or tan_ge_085
        is_s_forb = same_pdb or same_ik14 or same_murcko or tan_ge_050

        if is_c_forb:
            crystal_forb.append(tid)
        elif is_frag and tmpl["heavy_atoms"] > q_ha and tmpl["mol"].HasSubstructMatch(q_mol):
            frag_sub_extra.append(tid)

        if is_s_forb:
            series_forb.append(tid)

        # Evaluate S1-overlap MCS if allowed in any active split
        date_ok = (allowed_date_max is None) or (
            bool(tmpl["public_on"]) and tmpl["public_on"] <= allowed_date_max
        )
        need_mcs = (
            (not is_c_forb)
            or (not is_s_forb)
            or (allowed_date_max is not None and date_ok and not same_pdb)
        )
        if not need_mcs:
            continue

        mcs = rdFMCS.FindMCS(
            [q_mol, tmpl["mol"]],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=2,
        )
        mcs_atoms = int(mcs.numAtoms)
        mcs_cov = float(mcs_atoms / q_ha) if q_ha > 0 else 0.0
        passes_s1 = False
        if mcs_atoms > 0 and mcs.smartsString:
            q_smarts = Chem.MolFromSmarts(mcs.smartsString)
            if q_smarts is not None:
                for match in tmpl["mol"].GetSubstructMatches(q_smarts, uniquify=True):
                    pts = tmpl["coords"][list(match)]
                    if (
                        min_pairwise_dist(pts, d129) <= S1_D129_MAX_A
                        or min_pairwise_dist(pts, y161) <= S1_Y161_MAX_A
                    ):
                        passes_s1 = True
                        break
        if not passes_s1:
            continue

        rscc_val = float(tmpl["rscc"]) if np.isfinite(tmpl["rscc"]) else -1.0
        cand = {
            "entry_id": tid,
            "pdb_id": tmpl["pdb_id"],
            "comp_id": tmpl["comp_id"],
            "space_group": tmpl["space_group"],
            "mcs_atoms": mcs_atoms,
            "mcs_s1_cov": round(mcs_cov, 6),
            "tan_s1": round(tan, 6),
            "rscc": round(rscc_val, 4) if rscc_val >= 0 else None,
            "_sort_key": (mcs_cov, tan, rscc_val, tid),
        }
        if not is_c_forb and (
            best_crystal is None or cand["_sort_key"] > best_crystal["_sort_key"]
        ):
            best_crystal = cand
        if not is_s_forb and (best_series is None or cand["_sort_key"] > best_series["_sort_key"]):
            best_series = cand
        if (
            allowed_date_max is not None
            and date_ok
            and not same_pdb
            and not same_ik14
            and (best_date_filtered is None or cand["_sort_key"] > best_date_filtered["_sort_key"])
        ):
            best_date_filtered = cand

    def _strip_key(rec: dict[str, Any] | None) -> dict[str, Any]:
        if rec is None:
            return {
                "entry_id": None,
                "pdb_id": None,
                "comp_id": None,
                "space_group": None,
                "mcs_atoms": 0,
                "mcs_s1_cov": 0.0,
                "tan_s1": 0.0,
                "rscc": None,
                "tier_v2": assign_tier_v2(q_ha, 0.0, 0.0),
            }
        out = {k: v for k, v in rec.items() if k != "_sort_key"}
        out["tier_v2"] = assign_tier_v2(q_ha, out["mcs_s1_cov"], out["tan_s1"])
        return out

    crystal_forb_sorted = sorted(set(crystal_forb))
    series_forb_sorted = sorted(set(series_forb))
    frag_sub_extra_sorted = sorted(set(frag_sub_extra))

    return {
        "query_id": qid,
        "ik14": q_ik14,
        "murcko_scaffold": q_murcko,
        "heavy_atoms": q_ha,
        "crystal_loo_forbidden_s1": crystal_forb_sorted,
        "series_loo_forbidden_s1": series_forb_sorted,
        "fragment_subgraph_extra_forbidden_s1": frag_sub_extra_sorted,
        "fragment_subgraph_stripped_forbidden_s1": sorted(
            set(crystal_forb_sorted) | set(frag_sub_extra_sorted)
        )
        if is_frag
        else crystal_forb_sorted,
        "series_loo_reason_counts": reason_counts,
        "best_crystal_loo": _strip_key(best_crystal),
        "best_series_loo": _strip_key(best_series),
        "best_date_filtered": _strip_key(best_date_filtered) if allowed_date_max else None,
    }


def inspect_mmcif_construct(cif_path: Path) -> dict[str, Any]:
    """Read construct metadata & C143S/R107K mutations directly from raw mmCIF file."""
    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block()
    seqs = [
        s.replace("\n", "").replace(";", "").strip()
        for s in block.find_values("_entity_poly.pdbx_seq_one_letter_code_can")
    ]
    seq_lens = [len(s) for s in seqs]
    tot_len = int(sum(seq_lens))

    raw_muts = [
        x.strip().strip("'\"")
        for x in block.find_values("_entity.pdbx_mutation")
        if x.strip() not in ("?", ".", "None", "")
    ]
    mut_str = "; ".join(raw_muts) if raw_muts else ""

    groups = [
        g.strip().strip("'\"")
        for g in block.find_values("_pdbx_deposit_group.group_id")
        if g.strip() not in ("?", ".", "")
    ]
    group_str = ";".join(groups)

    titles = [t.strip().strip("'\"") for t in block.find_values("_struct.title")]
    title_str = " ".join(titles).strip()

    # Verify residue 143 and 107 directly in 3D coordinates (author seqid)
    st = gemmi.read_structure(str(cif_path))
    res143_names: set[str] = set()
    res107_names: set[str] = set()
    for ch in st[0]:
        for res in ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            if res.seqid.num in (143, 1143):
                res143_names.add(res.name.upper())
            if res.seqid.num in (107, 1107):
                res107_names.add(res.name.upper())

    has_c143s = ("SER" in res143_names) or ("C143S" in mut_str.upper())
    # Note: WT cZiPro (7H2O/29HN) already has LYS at NS3:107; R107K in _entity.pdbx_mutation
    # is annotated relative to the UniProt reference strain.
    has_r107k = "R107K" in mut_str.upper()
    return {
        "deposit_group_id": group_str,
        "total_entity_seq_len": tot_len,
        "entity_seq_lens": "+".join(str(x) for x in seq_lens),
        "pdbx_mutation": mut_str,
        "coord_res143": "/".join(sorted(res143_names)),
        "coord_res107": "/".join(sorted(res107_names)),
        "has_c143s_mutation": bool(has_c143s),
        "has_r107k_mutation": bool(has_r107k),
        "struct_title": title_str,
    }


def build_benchmark_splits(repo_root: Path, out_dir: Path, n_workers: int) -> dict[str, Any]:
    targets_csv = out_dir / "targets.csv"
    s1_catalog_json = repo_root / "data/holo_library/s1_holo_catalog.json"
    rec_7h2o = repo_root / "data/holo_library/receptors/7H2O.pdb"
    blind_triage_csv = repo_root / "data/triage/blind400_triage.csv"
    entries_cat = pd.read_parquet(repo_root / "data/processed/zikv_entries_catalog.parquet")
    ldq = pd.read_parquet(repo_root / "data/processed/ligand_density_quality.parquet")
    cif_dir = repo_root / "data/raw/openbind1_inputs/files"

    targets_df = pd.read_csv(targets_csv)
    blind_df = pd.read_csv(blind_triage_csv)
    s1_templates = load_s1_templates(repo_root, s1_catalog_json, entries_cat, ldq)

    assert len(targets_df) == 142, f"Expected 142 targets in targets.csv, got {len(targets_df)}"
    assert len(s1_templates) == 187, f"Expected 187 clean S1 templates, got {len(s1_templates)}"
    assert len(blind_df) == 400, f"Expected 400 blind ligands, got {len(blind_df)}"

    # 1. Multiprocessed evaluation of all 142 targets against all 187 clean S1 templates
    tasks = [
        {
            "query_id": str(r["target_id"]),
            "pdb_id": str(r["pdb_id"]).upper(),
            "ik14": str(r["ik14"]),
            "smiles": str(r["smiles"]),
            "is_fragment": bool(r["is_fragment"]),
            "allowed_date_max": None,
        }
        for _, r in targets_df.iterrows()
    ]

    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(repo_root), str(s1_catalog_json), str(rec_7h2o)),
    ) as pool:
        results = pool.map(_evaluate_query_against_s1, tasks)

    res_by_id = {r["query_id"]: r for r in results}

    # 2. Strict internal zero-leakage self-audit on BOTH Crystal-LOO and True Murcko/Series-LOO
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    s1_by_id = {t["entry_id"]: t for t in s1_templates}
    for _, row in targets_df.iterrows():
        tid = str(row["target_id"])
        t_pdb = str(row["pdb_id"]).upper()
        t_feats = _compute_mol_features(str(row["smiles"]), morgan_gen)
        t_ik14 = t_feats["ik14"]
        t_murcko = t_feats["murcko"]
        t_fp = t_feats["fp"]

        c_forb = set(res_by_id[tid]["crystal_loo_forbidden_s1"])
        s_forb = set(res_by_id[tid]["series_loo_forbidden_s1"])

        # Series-LOO must be a strict superset of Crystal-LOO
        assert c_forb.issubset(s_forb), f"Series-LOO not superset of Crystal-LOO for {tid}"

        for eid, tmpl in s1_by_id.items():
            tan = float(DataStructs.TanimotoSimilarity(t_fp, tmpl["fp"]))
            same_pdb = tmpl["pdb_id"] == t_pdb
            same_ik = (tmpl["ik14"] == t_ik14) or (tmpl["ik14"] == str(row["ik14"]))
            same_m = tmpl["murcko"] == t_murcko

            if eid not in c_forb:
                assert not same_pdb, f"Crystal-LOO same_pdb leak: {tid} -> {eid}"
                assert not same_ik, f"Crystal-LOO same_ik14 leak: {tid} -> {eid}"
                assert tan < 0.85, f"Crystal-LOO Tan>=0.85 leak: {tid} -> {eid} ({tan:.4f})"
            if eid not in s_forb:
                assert not same_pdb, f"Series-LOO same_pdb leak: {tid} -> {eid}"
                assert not same_ik, f"Series-LOO same_ik14 leak: {tid} -> {eid}"
                assert not same_m, f"Series-LOO same_murcko leak: {tid} -> {eid} ({t_murcko})"
                assert tan < 0.50, f"Series-LOO Tan>=0.50 leak: {tid} -> {eid} ({tan:.4f})"

    # 3. Compute exact Blind-400 5-tier weights (T1, T2, T3, F1, F2) + 2-stratum weights
    tier_order = [
        "T1_high_cov_lead",
        "T2_mid_cov_lead",
        "T3_novel_lead",
        "F1_crystal_analog_frag",
        "F2_ambiguous_frag",
    ]
    blind_tier_counts = Counter(blind_df["tier_v2"].tolist())
    blind_tier_fracs = {t: round(blind_tier_counts[t] / len(blind_df), 6) for t in tier_order}

    crystal_tiers = {tid: res_by_id[tid]["best_crystal_loo"]["tier_v2"] for tid in res_by_id}
    series_tiers = {tid: res_by_id[tid]["best_series_loo"]["tier_v2"] for tid in res_by_id}
    crystal_tier_counts = Counter(crystal_tiers.values())
    series_tier_counts = Counter(series_tiers.values())

    # Check every Blind-400 tier is represented under Crystal-LOO
    missing_c_tiers = [t for t in tier_order if crystal_tier_counts[t] == 0]
    assert not missing_c_tiers, f"Empty Crystal-LOO tier(s) in Bench-142: {missing_c_tiers}"

    n_total = len(targets_df)
    per_target_tier_norm_w: dict[str, float] = {}
    per_target_tier_ratio_w: dict[str, float] = {}
    for _, row in targets_df.iterrows():
        tid = str(row["target_id"])
        tier = crystal_tiers[tid]
        p_t = blind_tier_counts[tier] / len(blind_df)
        q_t = crystal_tier_counts[tier] / n_total
        per_target_tier_norm_w[tid] = round(p_t / crystal_tier_counts[tier], 8)
        per_target_tier_ratio_w[tid] = round(p_t / q_t, 6)

    # Verify tier weights sum to 1.0 within floating-point tolerance
    assert abs(sum(per_target_tier_norm_w.values()) - 1.0) < 1e-5
    for tier in tier_order:
        s_t = sum(per_target_tier_norm_w[tid] for tid, t in crystal_tiers.items() if t == tier)
        assert abs(s_t - (blind_tier_counts[tier] / len(blind_df))) < 1e-5

    # Legacy 2-stratum fragment/lead weights
    blind_n_frag = int((blind_df["n_heavy"] <= 16).sum())
    blind_n_lead = int((blind_df["n_heavy"] > 16).sum())
    n_frag = int(targets_df["is_fragment"].sum())
    n_lead = int((~targets_df["is_fragment"]).sum())
    p_frag = blind_n_frag / len(blind_df)
    p_lead = blind_n_lead / len(blind_df)
    q_frag = n_frag / n_total
    q_lead = n_lead / n_total

    # 4. Also compute full-archive masks (229 templates) for archive-universe compatibility
    df_arch = ldq.merge(entries_cat[["pdb_id", "public_on"]], on="pdb_id", how="left")
    arch_df = (
        df_arch.dropna(subset=["smiles"])
        .drop_duplicates(subset=["pdb_id", "comp_id"])
        .sort_values(["pdb_id", "comp_id"])
        .reset_index(drop=True)
    )
    arch_templates: list[dict[str, Any]] = []
    for _, ar in arch_df.iterrows():
        m = Chem.MolFromSmiles(str(ar["smiles"]))
        if m is None:
            continue
        m_no_h = Chem.RemoveAllHs(m)
        arch_templates.append(
            {
                "template_id": f"{str(ar['pdb_id']).upper()}_{str(ar['comp_id']).upper()}",
                "pdb_id": str(ar["pdb_id"]).upper(),
                "ik14": Chem.MolToInchiKey(m_no_h)[:14],
                "murcko": MurckoScaffold.MurckoScaffoldSmiles(mol=m_no_h, includeChirality=False),
                "public_on": str(ar["public_on"])[:10] if pd.notna(ar["public_on"]) else "",
                "fp": morgan_gen.GetFingerprint(m_no_h),
            }
        )

    crystal_loo_forbidden_archive: dict[str, list[str]] = {}
    series_loo_forbidden_archive: dict[str, list[str]] = {}
    for _, row in targets_df.iterrows():
        tid = str(row["target_id"])
        t_pdb = str(row["pdb_id"]).upper()
        t_feats = _compute_mol_features(str(row["smiles"]), morgan_gen)
        c_a: list[str] = []
        s_a: list[str] = []
        for at in arch_templates:
            tan = float(DataStructs.TanimotoSimilarity(t_feats["fp"], at["fp"]))
            same_pdb = at["pdb_id"] == t_pdb
            same_ik = (at["ik14"] == t_feats["ik14"]) or (at["ik14"] == str(row["ik14"]))
            same_m = at["murcko"] == t_feats["murcko"]
            if same_pdb or same_ik or tan >= 0.85:
                c_a.append(at["template_id"])
            if same_pdb or same_ik or same_m or tan >= 0.50:
                s_a.append(at["template_id"])
        crystal_loo_forbidden_archive[tid] = sorted(set(c_a))
        series_loo_forbidden_archive[tid] = sorted(set(s_a))

    # 5. Build Unseen-17 manifest (strictly post-2025-06-30 clean S1 holos across all space groups)
    bench_ids = set(targets_df["target_id"].tolist())
    unseen_templates = sorted(
        [t for t in s1_templates if t["public_on"] > "2025-06-30"],
        key=lambda x: (x["public_on"], x["pdb_id"], x["comp_id"]),
    )
    unseen_tasks = [
        {
            "query_id": t["entry_id"],
            "pdb_id": t["pdb_id"],
            "ik14": t["ik14"],
            "smiles": t["canonical_smiles"],
            "is_fragment": bool(t["heavy_atoms"] <= 16),
            "allowed_date_max": "2025-06-30",
        }
        for t in unseen_templates
    ]
    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(repo_root), str(s1_catalog_json), str(rec_7h2o)),
    ) as pool:
        unseen_evals = pool.map(_evaluate_query_against_s1, unseen_tasks)
    unseen_eval_map = {e["query_id"]: e for e in unseen_evals}

    unseen_n_frag = sum(1 for t in unseen_templates if t["heavy_atoms"] <= 16)
    unseen_n_lead = sum(1 for t in unseen_templates if t["heavy_atoms"] > 16)

    unseen_rows: list[dict[str, Any]] = []
    for t in unseen_templates:
        eid = t["entry_id"]
        pdb_id = t["pdb_id"]
        cif_path = cif_dir / f"{t['wwpdb_id']}.cif.gz"
        cinfo = inspect_mmcif_construct(cif_path)
        is_frag = bool(t["heavy_atoms"] <= 16)
        is_p4322 = t["space_group"].replace(" ", "") == "P4322"
        is_ecbl96_series = (cinfo["deposit_group_id"] == "G_1002347") or (
            "7IAQ" <= pdb_id <= "7IB7"
        )
        is_non_czipro_229_c143s = bool(
            (cinfo["total_entity_seq_len"] == 229) and cinfo["has_c143s_mutation"]
        )
        if not is_non_czipro_229_c143s:
            construct_label = "cZiPro_214res_WT_P4322"
        elif is_ecbl96_series:
            construct_label = "non_cZiPro_229res_C143S_ECBL96_P43212"
        elif not is_p4322:
            construct_label = "non_cZiPro_229res_C143S_R107K_ECBL_followup_P43212"
        else:
            construct_label = "non_cZiPro_229res_C143S_R107K_P4322"

        ev = unseen_eval_map[eid]["best_date_filtered"]
        assert ev is not None
        # Blind-400 stratum weight (83.25% lead / 16.75% frag normalized across Unseen-17)
        u_w_norm = (p_frag / unseen_n_frag) if is_frag else (p_lead / unseen_n_lead)
        unseen_rows.append(
            {
                "entry_id": eid,
                "pdb_id": pdb_id,
                "comp_id": t["comp_id"],
                "wwpdb_id": t["wwpdb_id"],
                "public_on": t["public_on"],
                "space_group": t["space_group"],
                "is_p4322": is_p4322,
                "resolution_angstrom": round(float(t["resolution_angstrom"]), 4)
                if np.isfinite(t["resolution_angstrom"])
                else None,
                "rscc": round(float(t["rscc"]), 4) if np.isfinite(t["rscc"]) else None,
                "heavy_atoms": t["heavy_atoms"],
                "stratum": "fragment" if is_frag else "lead",
                "tier_v2_pre_2025_06_30": ev["tier_v2"],
                "best_pre_cutoff_template": ev["entry_id"],
                "best_pre_cutoff_mcs_cov": ev["mcs_s1_cov"],
                "best_pre_cutoff_tan": ev["tan_s1"],
                "in_zikv_bench_142": eid in bench_ids,
                "deposit_group_id": cinfo["deposit_group_id"],
                "total_entity_seq_len": cinfo["total_entity_seq_len"],
                "entity_seq_lens": cinfo["entity_seq_lens"],
                "pdbx_mutation": cinfo["pdbx_mutation"],
                "coord_res143": cinfo["coord_res143"],
                "coord_res107": cinfo["coord_res107"],
                "has_c143s_mutation": cinfo["has_c143s_mutation"],
                "has_r107k_mutation": cinfo["has_r107k_mutation"],
                "is_ecbl96_7iaq_7ib7_series": is_ecbl96_series,
                "is_non_czipro_229res_c143s": is_non_czipro_229_c143s,
                "construct_label": construct_label,
                "blind400_stratum_weight": round(u_w_norm, 8),
                "ik14": t["ik14"],
                "murcko_scaffold": t["murcko"],
                "canonical_smiles": t["canonical_smiles"],
                "struct_title": cinfo["struct_title"],
            }
        )

    unseen_df = pd.DataFrame(unseen_rows)
    unseen_csv = out_dir / "unseen17_manifest.csv"
    unseen_df.to_csv(unseen_csv, index=False)

    # 6. Assemble benchmark_splits.json
    c_counts = [len(res_by_id[tid]["crystal_loo_forbidden_s1"]) for tid in sorted(res_by_id)]
    s_counts = [len(res_by_id[tid]["series_loo_forbidden_s1"]) for tid in sorted(res_by_id)]
    n_targets_with_murcko_sibs = sum(
        1 for tid in res_by_id if res_by_id[tid]["series_loo_reason_counts"]["same_murcko"] > 1
    )
    n_targets_murcko_only_extra = sum(
        1
        for tid in res_by_id
        if res_by_id[tid]["series_loo_reason_counts"]["murcko_only_beyond_tan050"] > 0
    )
    total_murcko_only_extra = sum(
        res_by_id[tid]["series_loo_reason_counts"]["murcko_only_beyond_tan050"] for tid in res_by_id
    )

    temporal_test_targets = sorted(
        targets_df.loc[targets_df["temporal_split"] == "test", "target_id"].tolist()
    )
    temporal_train_targets = sorted(
        targets_df.loc[targets_df["temporal_split"] == "train", "target_id"].tolist()
    )
    temporal_forbidden_s1 = sorted(
        t["entry_id"] for t in s1_templates if t["public_on"] >= "2025-01-01"
    )
    temporal_forbidden_archive = sorted(
        at["template_id"] for at in arch_templates if at["public_on"] >= "2025-01-01"
    )
    high_density_targets = sorted(
        targets_df.loc[targets_df["is_high_density"] == True, "target_id"].tolist()  # noqa: E712
    )
    fragment_targets = sorted(
        targets_df.loc[targets_df["is_fragment"] == True, "target_id"].tolist()  # noqa: E712
    )
    lead_targets = sorted(
        targets_df.loc[targets_df["is_fragment"] == False, "target_id"].tolist()  # noqa: E712
    )

    acyclic_s1_entries = sorted(t["entry_id"] for t in s1_templates if t["murcko"] == "")

    splits_v2: dict[str, Any] = {
        "benchmark_name": "ZIKV-Bench-142",
        "version": "2.0.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_targets": n_total,
        "s1_template_universe_size": len(s1_templates),
        "s1_template_ids": sorted(t["entry_id"] for t in s1_templates),
        "archive_template_universe_size": len(arch_templates),
        "zero_leakage_self_audit_passed": True,
        "acyclic_peptidomimetic_entries": acyclic_s1_entries,
        "crystal_loo_criteria": {
            "same_pdb_id": True,
            "same_ik14": True,
            "morgan_radius": 2,
            "morgan_nbits": 2048,
            "tanimoto_threshold": 0.85,
        },
        "crystal_loo_summary": {
            "mean_masked_s1": round(float(np.mean(c_counts)), 4),
            "median_masked_s1": float(np.median(c_counts)),
            "min_masked_s1": int(min(c_counts)),
            "max_masked_s1": int(max(c_counts)),
            "bench142_tier_counts": {t: int(crystal_tier_counts[t]) for t in tier_order},
        },
        "crystal_loo_forbidden_s1": {
            tid: res_by_id[tid]["crystal_loo_forbidden_s1"] for tid in sorted(res_by_id)
        },
        "crystal_loo_forbidden_archive": crystal_loo_forbidden_archive,
        "crystal_loo_best_s1_template": {
            tid: res_by_id[tid]["best_crystal_loo"] for tid in sorted(res_by_id)
        },
        "series_loo_criteria": {
            "same_pdb_id": True,
            "same_ik14": True,
            "same_bemis_murcko_scaffold": True,
            "murcko_include_chirality": False,
            "morgan_radius": 2,
            "morgan_nbits": 2048,
            "tanimoto_threshold": 0.50,
            "note": (
                "All 4 empty-Murcko clean S1 entries (5H6V_7HS, 5YOF_7HS, 7ZLC_IXU, 7ZVV_V7T) "
                "are acyclic Lys/Arg guanidino-peptidomimetics and are mutually masked."
            ),
        },
        "series_loo_summary": {
            "mean_masked_s1": round(float(np.mean(s_counts)), 4),
            "median_masked_s1": float(np.median(s_counts)),
            "min_masked_s1": int(min(s_counts)),
            "max_masked_s1": int(max(s_counts)),
            "n_targets_with_murcko_siblings_s1": n_targets_with_murcko_sibs,
            "n_targets_with_murcko_only_beyond_tan050": n_targets_murcko_only_extra,
            "total_murcko_only_masked_pairs_beyond_tan050": total_murcko_only_extra,
            "bench142_tier_counts": {t: int(series_tier_counts[t]) for t in tier_order},
        },
        "series_loo_forbidden_s1": {
            tid: res_by_id[tid]["series_loo_forbidden_s1"] for tid in sorted(res_by_id)
        },
        "series_loo_forbidden_archive": series_loo_forbidden_archive,
        "series_loo_reason_counts_s1": {
            tid: res_by_id[tid]["series_loo_reason_counts"] for tid in sorted(res_by_id)
        },
        "series_loo_best_s1_template": {
            tid: res_by_id[tid]["best_series_loo"] for tid in sorted(res_by_id)
        },
        "target_murcko_scaffolds": {
            tid: res_by_id[tid]["murcko_scaffold"] for tid in sorted(res_by_id)
        },
        "s1_template_murcko_scaffolds": {
            t["entry_id"]: t["murcko"] for t in sorted(s1_templates, key=lambda x: x["entry_id"])
        },
        "fragment_subgraph_extra_forbidden_s1": {
            tid: res_by_id[tid]["fragment_subgraph_extra_forbidden_s1"] for tid in fragment_targets
        },
        "fragment_subgraph_stripped_forbidden_s1": {
            tid: res_by_id[tid]["fragment_subgraph_stripped_forbidden_s1"]
            for tid in sorted(res_by_id)
        },
        "temporal_split": {
            "cutoff_date": "2025-01-01",
            "n_test": len(temporal_test_targets),
            "n_train": len(temporal_train_targets),
            "test_targets": temporal_test_targets,
            "train_targets": temporal_train_targets,
            "temporal_forbidden_s1_templates": temporal_forbidden_s1,
            "temporal_forbidden_archive_templates": temporal_forbidden_archive,
        },
        "unseen17_post_2025_06_30": {
            "cutoff_date_exclusive": "2025-06-30",
            "manifest_path": "data/benchmark_142/unseen17_manifest.csv",
            "manifest_sha256": sha256_file(unseen_csv),
            "n_total": len(unseen_df),
            "n_fragments": unseen_n_frag,
            "n_leads": unseen_n_lead,
            "frac_fragments": round(unseen_n_frag / len(unseen_df), 4),
            "n_p4322": int(unseen_df["is_p4322"].sum()),
            "n_non_p4322": int((~unseen_df["is_p4322"]).sum()),
            "n_ecbl96_7iaq_7ib7_series": int(unseen_df["is_ecbl96_7iaq_7ib7_series"].sum()),
            "n_non_czipro_229res_c143s": int(unseen_df["is_non_czipro_229res_c143s"].sum()),
            "n_true_czipro_214res_wt": int((~unseen_df["is_non_czipro_229res_c143s"]).sum()),
            "space_group_counts": unseen_df["space_group"].value_counts().to_dict(),
            "construct_counts": unseen_df["construct_label"].value_counts().to_dict(),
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
        "blind400_tier_importance_weights": {
            "tier_order": tier_order,
            "blind400_total": len(blind_df),
            "blind400_tier_counts": {t: int(blind_tier_counts[t]) for t in tier_order},
            "blind400_tier_fractions": blind_tier_fracs,
            "bench142_crystal_loo_tier_counts": {
                t: int(crystal_tier_counts[t]) for t in tier_order
            },
            "bench142_crystal_loo_tier_fractions": {
                t: round(crystal_tier_counts[t] / n_total, 6) for t in tier_order
            },
            "per_target_crystal_loo_tier": {
                tid: crystal_tiers[tid] for tid in sorted(crystal_tiers)
            },
            "per_target_normalized_weight": {
                tid: per_target_tier_norm_w[tid] for tid in sorted(per_target_tier_norm_w)
            },
            "per_target_ratio_weight": {
                tid: per_target_tier_ratio_w[tid] for tid in sorted(per_target_tier_ratio_w)
            },
        },
        "blind400_stratum_importance_weights": {
            "blind400_total": len(blind_df),
            "blind400_fragments": blind_n_frag,
            "blind400_leads": blind_n_lead,
            "blind400_p_fragment": round(p_frag, 6),
            "blind400_p_lead": round(p_lead, 6),
            "bench142_q_fragment": round(q_frag, 6),
            "bench142_q_lead": round(q_lead, 6),
            "per_target_normalized_weight": {
                str(r["target_id"]): round(
                    (p_frag / n_frag) if bool(r["is_fragment"]) else (p_lead / n_lead), 8
                )
                for _, r in targets_df.iterrows()
            },
            "per_target_ratio_weight": {
                str(r["target_id"]): round(
                    (p_frag / q_frag) if bool(r["is_fragment"]) else (p_lead / q_lead), 6
                )
                for _, r in targets_df.iterrows()
            },
        },
    }

    splits_v2_path = out_dir / "benchmark_splits.json"
    splits_v2_path.write_text(
        json.dumps(splits_v2, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    return {
        "splits_v2_json": str(splits_v2_path.relative_to(repo_root)),
        "splits_v2_sha256": sha256_file(splits_v2_path),
        "unseen17_manifest_csv": str(unseen_csv.relative_to(repo_root)),
        "unseen17_manifest_sha256": sha256_file(unseen_csv),
        "crystal_loo_summary": splits_v2["crystal_loo_summary"],
        "series_loo_summary": splits_v2["series_loo_summary"],
        "blind400_tier_fractions": blind_tier_fracs,
        "unseen17_summary": splits_v2["unseen17_post_2025_06_30"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build zero-leakage benchmark_splits.json and unseen17_manifest.csv."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max(1, (os.cpu_count() or 4) - 2)),
    )
    args = parser.parse_args()
    out_dir = args.out_dir or (args.repo_root / "data/benchmark_142")
    summary = build_benchmark_splits(args.repo_root, out_dir, n_workers=args.workers)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
