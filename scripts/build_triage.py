# ruff: noqa: E501
#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""
Build Clean S1 Blind-400 Triage (`data/triage/`).

Inputs:
- data/raw/openbind1_inputs/files/huggingface/dataset/openadmet/openbind-blind-challenge-1/openbind-blind-challenge-1-TEST-BLINDED.csv
- data/holo_library/s1_holo_catalog.json
- data/holo_library/aligned_s1_ligands/*.sdf
- data/holo_library/receptors/7H2O.pdb
- data/processed/blinded_ligand_triage.parquet (for diff audit only)

Outputs (all in data/triage/):
- blind400_triage.csv
- blind400_triage.json
- README_TRIAGE.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdFMCS, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
BLIND_CSV = (
    REPO_ROOT
    / "data/raw/openbind1_inputs/files/huggingface/dataset/openadmet/openbind-blind-challenge-1/openbind-blind-challenge-1-TEST-BLINDED.csv"
)
CATALOG_JSON = REPO_ROOT / "data/holo_library/s1_holo_catalog.json"
RECEPTOR_7H2O = REPO_ROOT / "data/holo_library/receptors/7H2O.pdb"
OLD_TRIAGE_PARQUET = REPO_ROOT / "data/processed/blinded_ligand_triage.parquet"
OUT_DIR = REPO_ROOT / "data/triage"

# S1-overlap gate thresholds (7H2O canonical frame)
S1_D129_MAX_A = 7.5
S1_Y161_MAX_A = 6.0

# Worker globals (populated once per forked/spawned worker)
_G_TEMPLATES: list[dict[str, Any]] = []
_G_D129_COORDS: np.ndarray | None = None
_G_Y161_COORDS: np.ndarray | None = None
_G_S135_COORDS: np.ndarray | None = None
_G_MORGAN_GEN: Any = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_7h2o_s1_coords(pdb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract NS3 (chain B) Asp129 OD1/OD2, Tyr161 heavy atoms, and Ser135 heavy atoms."""
    d129_od: list[list[float]] = []
    y161_ha: list[list[float]] = []
    s135_ha: list[list[float]] = []

    with pdb_path.open("r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            chain = line[21].strip()
            if chain != "B":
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
            elif resn == "SER" and resi == 135:
                s135_ha.append(xyz)

    assert len(d129_od) == 2, f"Expected 2 Asp129 OD atoms in 7H2O, got {len(d129_od)}"
    assert len(y161_ha) == 12, f"Expected 12 Tyr161 heavy atoms in 7H2O, got {len(y161_ha)}"
    assert len(s135_ha) == 6, f"Expected 6 Ser135 heavy atoms in 7H2O, got {len(s135_ha)}"
    return (
        np.asarray(d129_od, dtype=np.float64),
        np.asarray(y161_ha, dtype=np.float64),
        np.asarray(s135_ha, dtype=np.float64),
    )


def min_pairwise_dist(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return float(np.sqrt(np.min(d2)))


def load_templates(catalog_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with catalog_path.open("r") as f:
        cat = json.load(f)
    entries = cat["entries"]
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    templates: list[dict[str, Any]] = []
    for e in entries:
        sdf_path = REPO_ROOT / e["sdf_path"]
        mol = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)[0]
        if mol is None or mol.GetNumConformers() == 0:
            raise ValueError(f"Invalid template SDF: {sdf_path}")
        conf = mol.GetConformer()
        coords = np.asarray(
            [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(mol.GetNumAtoms())
            ],
            dtype=np.float64,
        )
        fp = morgan_gen.GetFingerprint(mol)
        templates.append(
            {
                "entry_id": e["entry_id"],
                "pdb_id": e["pdb_id"],
                "comp_id": e["comp_id"],
                "space_group": e["space_group"],
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "sd_d129_od_A": float(e["sd_d129_od_A"]),
                "sd_y161_A": float(e["sd_y161_A"]),
                "sd_s135_A": float(e["sd_s135_A"]),
                "sdf_path": e["sdf_path"],
                "mol": mol,
                "coords": coords,
                "fp": fp,
            }
        )
    return templates, cat


def _init_worker(catalog_path_str: str, receptor_path_str: str) -> None:
    global _G_TEMPLATES, _G_D129_COORDS, _G_Y161_COORDS, _G_S135_COORDS, _G_MORGAN_GEN
    _G_D129_COORDS, _G_Y161_COORDS, _G_S135_COORDS = parse_7h2o_s1_coords(Path(receptor_path_str))
    _G_TEMPLATES, _ = load_templates(Path(catalog_path_str))
    _G_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def assign_tier_v2(n_heavy: int, mcs_s1_cov: float, tan_s1: float) -> str:
    if n_heavy > 16:
        if mcs_s1_cov >= 0.75 and tan_s1 >= 0.45:
            return "T1_high_cov_lead"
        if mcs_s1_cov >= 0.50 or tan_s1 >= 0.35:
            return "T2_mid_cov_lead"
        return "T3_novel_lead"
    else:
        if mcs_s1_cov >= 0.75 and tan_s1 >= 0.45:
            return "F1_crystal_analog_frag"
        return "F2_ambiguous_frag"


def process_blind_ligand(row: tuple[int, str, str]) -> dict[str, Any]:
    idx, mol_name, smiles = row
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES for {mol_name}: {smiles}")

    n_heavy = int(mol.GetNumHeavyAtoms())
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    n_chiral = len(chiral_centers)
    murcko = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    mw = float(Descriptors.MolWt(mol))
    n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    formal_charge = int(Chem.GetFormalCharge(mol))
    fp_blind = _G_MORGAN_GEN.GetFingerprint(mol)

    d129_coords = _G_D129_COORDS
    y161_coords = _G_Y161_COORDS
    s135_coords = _G_S135_COORDS
    assert d129_coords is not None and y161_coords is not None and s135_coords is not None

    s1_passing: list[dict[str, Any]] = []
    s1_rejected: list[dict[str, Any]] = []
    all_tans: list[tuple[float, str]] = []

    for tmpl in _G_TEMPLATES:
        tan = float(DataStructs.TanimotoSimilarity(fp_blind, tmpl["fp"]))
        all_tans.append((tan, tmpl["entry_id"]))

        mcs = rdFMCS.FindMCS(
            [mol, tmpl["mol"]],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=2,
        )
        mcs_atoms = int(mcs.numAtoms)
        mcs_cov = float(mcs_atoms / n_heavy) if n_heavy > 0 else 0.0
        smarts = mcs.smartsString

        passes_s1 = False
        best_d_d129 = 999.0
        best_d_y161 = 999.0
        best_d_s135 = 999.0
        n_substruct_matches = 0
        n_substruct_passing = 0

        if mcs_atoms > 0 and smarts:
            query = Chem.MolFromSmarts(smarts)
            matches = (
                tmpl["mol"].GetSubstructMatches(query, uniquify=True) if query is not None else ()
            )
            n_substruct_matches = len(matches)
            best_key: tuple[int, float, float] | None = None
            for match in matches:
                pts = tmpl["coords"][list(match)]
                d_d129 = min_pairwise_dist(pts, d129_coords)
                d_y161 = min_pairwise_dist(pts, y161_coords)
                d_s135 = min_pairwise_dist(pts, s135_coords)
                ok = (d_d129 <= S1_D129_MAX_A) or (d_y161 <= S1_Y161_MAX_A)
                if ok:
                    n_substruct_passing += 1
                key = (0 if ok else 1, min(d_d129, d_y161), d_d129 + d_y161)
                if best_key is None or key < best_key:
                    best_key = key
                    passes_s1 = ok
                    best_d_d129 = d_d129
                    best_d_y161 = d_y161
                    best_d_s135 = d_s135

        rec = {
            "entry_id": tmpl["entry_id"],
            "pdb_id": tmpl["pdb_id"],
            "comp_id": tmpl["comp_id"],
            "space_group": tmpl["space_group"],
            "mcs_atoms": mcs_atoms,
            "mcs_cov": round(mcs_cov, 6),
            "tanimoto": round(tan, 6),
            "passes_s1": passes_s1,
            "mcs_d_d129_A": round(best_d_d129, 3),
            "mcs_d_y161_A": round(best_d_y161, 3),
            "mcs_d_s135_A": round(best_d_s135, 3),
            "n_substruct_matches": n_substruct_matches,
            "n_substruct_passing": n_substruct_passing,
            "mcs_timed_out": bool(mcs.canceled),
        }
        if passes_s1:
            s1_passing.append(rec)
        elif mcs_atoms > 0:
            s1_rejected.append(rec)

    def rank_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -r["mcs_atoms"],
            -r["tanimoto"],
            0 if r["space_group"] == "P 43 2 2" else 1,
            min(r["mcs_d_d129_A"], r["mcs_d_y161_A"]),
            r["entry_id"],
        )

    s1_passing.sort(key=rank_key)
    all_matches = sorted(s1_passing + s1_rejected, key=rank_key)
    s1_rejected.sort(key=rank_key)

    if s1_passing:
        best_s1 = s1_passing[0]
        mcs_s1_atoms = int(best_s1["mcs_atoms"])
        mcs_s1_cov = float(best_s1["mcs_cov"])
        best_tan_rec = max(
            s1_passing,
            key=lambda r: (
                r["tanimoto"],
                r["mcs_atoms"],
                r["space_group"] == "P 43 2 2",
                -min(r["mcs_d_d129_A"], r["mcs_d_y161_A"]),
            ),
        )
        tan_s1 = float(best_tan_rec["tanimoto"])
        best_tan_s1_template = best_tan_rec["entry_id"]
    else:
        best_s1 = None
        mcs_s1_atoms = 0
        mcs_s1_cov = 0.0
        tan_s1 = 0.0
        best_tan_s1_template = ""

    max_tan_all_187, best_tan_all_187_template = max(all_tans, key=lambda x: (x[0], x[1]))
    best_raw = all_matches[0] if all_matches else None

    top_raw_blocked = bool(best_raw is not None and not best_raw["passes_s1"])
    strict_hijack_blocked = bool(
        best_raw is not None and not best_raw["passes_s1"] and best_raw["mcs_cov"] > mcs_s1_cov
    )

    tier_v2 = assign_tier_v2(n_heavy, mcs_s1_cov, tan_s1)
    substructure_mcs_illusion = bool(n_heavy <= 16 and mcs_s1_cov >= 0.80 and tan_s1 < 0.35)

    return {
        "index": idx,
        "molecule_name": mol_name,
        "smiles": smiles,
        "canonical_smiles": canonical_smiles,
        "n_heavy": n_heavy,
        "mw": round(mw, 3),
        "n_rotatable_bonds": n_rot,
        "formal_charge": formal_charge,
        "chiral_centers": n_chiral,
        "is_chiral": n_chiral > 0,
        "murcko_scaffold": murcko,
        "tier_v2": tier_v2,
        "mcs_s1_atoms": mcs_s1_atoms,
        "mcs_s1_cov": round(mcs_s1_cov, 6),
        "tan_s1": round(tan_s1, 6),
        "tan_all_187": round(max_tan_all_187, 6),
        "best_s1_template": best_s1["entry_id"] if best_s1 else "",
        "best_s1_pdb": best_s1["pdb_id"] if best_s1 else "",
        "best_s1_ccd": best_s1["comp_id"] if best_s1 else "",
        "best_s1_space_group": best_s1["space_group"] if best_s1 else "",
        "best_s1_template_tan": best_s1["tanimoto"] if best_s1 else 0.0,
        "best_s1_mcs_d_d129_A": best_s1["mcs_d_d129_A"] if best_s1 else 999.0,
        "best_s1_mcs_d_y161_A": best_s1["mcs_d_y161_A"] if best_s1 else 999.0,
        "best_s1_mcs_d_s135_A": best_s1["mcs_d_s135_A"] if best_s1 else 999.0,
        "best_tan_s1_template": best_tan_s1_template,
        "best_tan_all_187_template": best_tan_all_187_template,
        "n_s1_passing_templates": len(s1_passing),
        "n_s1_rejected_templates": len(s1_rejected),
        "best_raw_template": best_raw["entry_id"] if best_raw else "",
        "best_raw_mcs_cov": best_raw["mcs_cov"] if best_raw else 0.0,
        "best_raw_tan": best_raw["tanimoto"] if best_raw else 0.0,
        "best_raw_passes_s1": best_raw["passes_s1"] if best_raw else False,
        "best_raw_d_d129_A": best_raw["mcs_d_d129_A"] if best_raw else 999.0,
        "best_raw_d_y161_A": best_raw["mcs_d_y161_A"] if best_raw else 999.0,
        "top_raw_blocked": top_raw_blocked,
        "strict_hijack_blocked": strict_hijack_blocked,
        "substructure_mcs_illusion": substructure_mcs_illusion,
        "n_mcs_timeouts": sum(1 for r in all_matches if r["mcs_timed_out"]),
        "top5_s1_templates": s1_passing[:5],
        "top3_rejected_templates": s1_rejected[:3],
    }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        description="Build clean S1 Blind-400 triage tables and summary under data/triage/."
    ).parse_args(argv)
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load blind-400 CSV
    blind_rows: list[tuple[int, str, str]] = []
    with BLIND_CSV.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            blind_rows.append((i, row["Molecule_Name"].strip(), row["SMILES"].strip()))
    assert len(blind_rows) == 400, f"Expected 400 blind ligands, got {len(blind_rows)}"

    # Load catalog metadata for provenance & audit
    with CATALOG_JSON.open("r") as f:
        catalog = json.load(f)
    clean_entries = catalog["entries"]
    assert len(clean_entries) == 187, f"Expected 187 clean S1 templates, got {len(clean_entries)}"
    clean_entry_set = {f"{e['pdb_id']}:{e['comp_id']}" for e in clean_entries}
    clean_pdb_set = {e["pdb_id"] for e in clean_entries}
    {e["pdb_id"] for e in clean_entries if e["space_group"] != "P 43 2 2"}

    n_workers = min(os.cpu_count() or 4, 24)
    print(
        f"Running Clean S1 Blind-400 triage ({len(blind_rows)} ligands x {len(clean_entries)} templates) on {n_workers} workers..."
    )

    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(CATALOG_JSON), str(RECEPTOR_7H2O)),
    ) as pool:
        results = pool.map(process_blind_ligand, blind_rows)

    results.sort(key=lambda r: r["index"])
    elapsed = time.time() - t0
    print(f"Completed in {elapsed:.2f}s.")

    # Load old triage for exact diff audit
    old_df = pd.read_parquet(OLD_TRIAGE_PARQUET)
    old_by_name = {row["molecule_name"]: row for row in old_df.to_dict(orient="records")}

    # Enrich results with old triage diff fields
    for r in results:
        o = old_by_name[r["molecule_name"]]
        old_anchor = str(o["best_public_anchor"])
        old_pdb = old_anchor.split(":")[0] if ":" in old_anchor else old_anchor
        new_anchor = f"{r['best_s1_pdb']}:{r['best_s1_ccd']}" if r["best_s1_pdb"] else ""
        r["old_tier"] = str(o["tier"])
        r["old_best_anchor"] = old_anchor
        r["old_mcs_cov"] = round(float(o["mcs_coverage"]), 6)
        r["old_max_tan"] = round(float(o["max_tanimoto"]), 6)
        r["old_anchor_in_clean_s1"] = old_anchor in clean_entry_set
        r["old_anchor_pdb_in_clean_s1"] = old_pdb in clean_pdb_set
        r["anchor_changed_vs_old"] = new_anchor != old_anchor

    # Write CSV (flat columns without nested lists)
    csv_cols = [
        "molecule_name",
        "smiles",
        "canonical_smiles",
        "n_heavy",
        "mw",
        "n_rotatable_bonds",
        "formal_charge",
        "chiral_centers",
        "is_chiral",
        "murcko_scaffold",
        "tier_v2",
        "mcs_s1_atoms",
        "mcs_s1_cov",
        "tan_s1",
        "tan_all_187",
        "best_s1_template",
        "best_s1_pdb",
        "best_s1_ccd",
        "best_s1_space_group",
        "best_s1_template_tan",
        "best_s1_mcs_d_d129_A",
        "best_s1_mcs_d_y161_A",
        "best_s1_mcs_d_s135_A",
        "best_tan_s1_template",
        "n_s1_passing_templates",
        "n_s1_rejected_templates",
        "best_raw_template",
        "best_raw_mcs_cov",
        "best_raw_tan",
        "best_raw_passes_s1",
        "best_raw_d_d129_A",
        "best_raw_d_y161_A",
        "top_raw_blocked",
        "strict_hijack_blocked",
        "substructure_mcs_illusion",
        "old_tier",
        "old_best_anchor",
        "old_mcs_cov",
        "old_max_tan",
        "old_anchor_in_clean_s1",
        "anchor_changed_vs_old",
    ]
    df_out = pd.DataFrame([{k: r[k] for k in csv_cols} for r in results])
    csv_path = OUT_DIR / "blind400_triage.csv"
    df_out.to_csv(csv_path, index=False)

    # Compute rich summary statistics
    tier_order = [
        "T1_high_cov_lead",
        "T2_mid_cov_lead",
        "T3_novel_lead",
        "F1_crystal_analog_frag",
        "F2_ambiguous_frag",
    ]
    tier_counts = {t: int((df_out["tier_v2"] == t).sum()) for t in tier_order}
    old_tier_counts = {k: int(v) for k, v in df_out["old_tier"].value_counts().items()}

    # Cross-tab old_tier x tier_v2
    crosstab: dict[str, dict[str, int]] = {}
    for ot in sorted(old_tier_counts.keys()):
        crosstab[ot] = {
            nt: int(((df_out["old_tier"] == ot) & (df_out["tier_v2"] == nt)).sum())
            for nt in tier_order
        }

    # Top template PDBs and entries
    top_templates = Counter(df_out["best_s1_template"]).most_common(20)
    top_pdbs = Counter(df_out["best_s1_pdb"]).most_common(20)
    sg_counts = Counter(df_out["best_s1_space_group"])

    # Blocked hijacks
    top_blocked_df = df_out[df_out["top_raw_blocked"]].copy()
    strict_hijack_df = df_out[df_out["strict_hijack_blocked"]].copy()
    illusion_df = df_out[df_out["substructure_mcs_illusion"]].copy()

    # Check if tan_s1 vs tan_all_187 ever differs
    tan_diff_df = df_out[(df_out["tan_all_187"] - df_out["tan_s1"]).abs() > 1e-6]

    # Check old anchors not in clean S1 catalog
    old_non_s1_df = df_out[~df_out["old_anchor_in_clean_s1"]]
    old_non_s1_counts = Counter(old_non_s1_df["old_best_anchor"]).most_common(25)

    # Non-P4322 S1 template wins
    non_p4322_df = df_out[df_out["best_s1_space_group"] != "P 43 2 2"]
    non_p4322_better_than_old = non_p4322_df[
        non_p4322_df["mcs_s1_cov"] > non_p4322_df["old_mcs_cov"] + 1e-4
    ]

    # Rejected template frequency across all 400 x 187 pairs
    total_pairs = len(results) * len(clean_entries)
    total_rejected_pairs = int(df_out["n_s1_rejected_templates"].sum())
    total_passing_pairs = int(df_out["n_s1_passing_templates"].sum())
    total_zero_mcs_pairs = total_pairs - total_rejected_pairs - total_passing_pairs
    total_timeouts = int(sum(r["n_mcs_timeouts"] for r in results))

    blocked_by_raw_tmpl = Counter(top_blocked_df["best_raw_template"]).most_common(15)

    summary = {
        "n_blind_ligands": len(results),
        "n_clean_s1_templates": len(clean_entries),
        "n_leads_gt16": int((df_out["n_heavy"] > 16).sum()),
        "n_frags_le16": int((df_out["n_heavy"] <= 16).sum()),
        "s1_overlap_gate": {
            "receptor": "data/holo_library/receptors/7H2O.pdb",
            "d_asp129_od_max_A": S1_D129_MAX_A,
            "d_tyr161_max_A": S1_Y161_MAX_A,
            "logic": "pass iff min_dist(matched_MCS_atoms, B:ASP129 OD1/OD2) <= 7.5 A OR min_dist(matched_MCS_atoms, B:TYR161 heavy) <= 6.0 A",
        },
        "mcs_params": {
            "ringMatchesRingOnly": True,
            "completeRingsOnly": True,
            "timeout_s": 2,
            "morgan_radius": 2,
            "morgan_nbits": 2048,
        },
        "tier_counts_v2": tier_counts,
        "old_tier_counts": old_tier_counts,
        "crosstab_old_vs_v2": crosstab,
        "pair_stats": {
            "total_pairs": total_pairs,
            "s1_passing_pairs": total_passing_pairs,
            "s1_rejected_pairs": total_rejected_pairs,
            "zero_mcs_pairs": total_zero_mcs_pairs,
            "mcs_timeouts": total_timeouts,
        },
        "hijack_and_illusion_stats": {
            "n_top_raw_template_blocked": len(top_blocked_df),
            "n_strict_hijack_blocked_mcs_drop": len(strict_hijack_df),
            "n_substructure_mcs_illusion_frags": len(illusion_df),
            "n_tan_s1_lt_tan_all_187": len(tan_diff_df),
            "blocked_by_raw_template": blocked_by_raw_tmpl,
        },
        "space_group_counts_best_s1": dict(sg_counts),
        "non_p4322_best_s1_count": len(non_p4322_df),
        "non_p4322_strictly_higher_mcs_vs_old": len(non_p4322_better_than_old),
        "diff_vs_old_parquet": {
            "n_anchor_changed": int(df_out["anchor_changed_vs_old"].sum()),
            "n_old_anchor_not_in_clean_s1": len(old_non_s1_df),
            "old_non_s1_anchor_counts": old_non_s1_counts,
            "mean_mcs_v2": round(float(df_out["mcs_s1_cov"].mean()), 4),
            "mean_mcs_old": round(float(df_out["old_mcs_cov"].mean()), 4),
            "mean_tan_v2": round(float(df_out["tan_s1"].mean()), 4),
            "mean_tan_old": round(float(df_out["old_max_tan"].mean()), 4),
        },
        "top20_best_s1_templates": top_templates,
        "top20_best_s1_pdbs": top_pdbs,
        "provenance": {
            "blind_csv": str(BLIND_CSV.relative_to(REPO_ROOT)),
            "blind_csv_sha256": sha256_file(BLIND_CSV),
            "catalog_json": str(CATALOG_JSON.relative_to(REPO_ROOT)),
            "catalog_json_sha256": sha256_file(CATALOG_JSON),
            "receptor_7h2o": str(RECEPTOR_7H2O.relative_to(REPO_ROOT)),
            "receptor_7h2o_sha256": sha256_file(RECEPTOR_7H2O),
            "old_triage_parquet": str(OLD_TRIAGE_PARQUET.relative_to(REPO_ROOT)),
            "old_triage_parquet_sha256": sha256_file(OLD_TRIAGE_PARQUET),
            "runtime_seconds": round(elapsed, 2),
        },
    }

    # Write JSON
    json_path = OUT_DIR / "blind400_triage.json"
    with json_path.open("w") as f:
        json.dump({"summary": summary, "ligands": results}, f, indent=2)

    # Build README_TRIAGE.md
    lines: list[str] = []
    lines.append("# Clean S1 Blind-400 Triage v2 (`data/triage/`)")
    lines.append("")
    lines.append(
        "Generated by `scripts/build_triage.py` from the 400 blinded OpenBind Challenge 1 ligands and the 187 clean S1-only ZIKV holo templates in `data/holo_library/` (aligned to canonical `7H2O`)."
    )
    lines.append("")
    lines.append("## 1. Method & S1-Overlap Gate")
    lines.append("")
    lines.append(
        "- **2D Similarity:** Ring-complete `rdFMCS` (`ringMatchesRingOnly=True`, `completeRingsOnly=True`, `timeout=2s`) and Morgan-2 (2048-bit) Tanimoto against all **187** clean S1 templates (`74,800` pairs total; `"
        + str(total_timeouts)
        + "` MCS timeouts)."
    )
    lines.append(
        "- **3D S1-Overlap Gate on Matched MCS Atoms (`7H2O` frame):** For every template match (`mcs_atoms > 0`), all substructure mappings of the MCS SMARTS onto the aligned template SDF are checked against `7H2O` NS3 `B:ASP129` (`OD1`/`OD2`) and `B:TYR161` (all 12 heavy atoms). A template match is **accepted** iff at least one mapping satisfies:"
    )
    lines.append(
        "  - `min_dist(matched_MCS_atoms, Asp129_OD1/OD2) <= 7.5 Å` **OR** `min_dist(matched_MCS_atoms, Tyr161) <= 6.0 Å`."
    )
    lines.append("  - Otherwise, the match is **rejected** as a non-S1 (S2/S3-tail) hijack.")
    lines.append(
        f"- **Pair-level gate outcomes:** `{total_passing_pairs:,}` S1-passing pairs, `{total_rejected_pairs:,}` S1-rejected non-S1 MCS pairs, `{total_zero_mcs_pairs:,}` zero-MCS pairs."
    )
    lines.append(
        f"- **Tanimoto consistency check:** `tan_s1` (max Tanimoto among S1-passing templates) differs from `tan_all_187` (max across all 187 clean S1 templates) on `{len(tan_diff_df)}` / 400 ligands."
    )
    lines.append("")
    lines.append("## 2. v2 Tier Counts (`n_heavy`, `mcs_s1_cov`, `tan_s1`)")
    lines.append("")
    lines.append(
        "| Tier | Gate Definition | Count | % of 400 | Mean `n_heavy` | Mean `mcs_s1_cov` | Mean `tan_s1` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    gate_defs = {
        "T1_high_cov_lead": "`n_heavy > 16` AND `mcs_s1_cov >= 0.75` AND `tan_s1 >= 0.45`",
        "T2_mid_cov_lead": "`n_heavy > 16` AND (`mcs_s1_cov >= 0.50` OR `tan_s1 >= 0.35`)",
        "T3_novel_lead": "`n_heavy > 16` AND `mcs_s1_cov < 0.50` AND `tan_s1 < 0.35`",
        "F1_crystal_analog_frag": "`n_heavy <= 16` AND `mcs_s1_cov >= 0.75` AND `tan_s1 >= 0.45`",
        "F2_ambiguous_frag": "`n_heavy <= 16` AND NOT `F1`",
    }
    for t in tier_order:
        sub = df_out[df_out["tier_v2"] == t]
        cnt = len(sub)
        pct = 100.0 * cnt / len(df_out)
        m_ha = sub["n_heavy"].mean() if cnt else 0.0
        m_mcs = sub["mcs_s1_cov"].mean() if cnt else 0.0
        m_tan = sub["tan_s1"].mean() if cnt else 0.0
        lines.append(
            f"| `{t}` | {gate_defs[t]} | **{cnt}** | {pct:.1f}% | {m_ha:.1f} | {m_mcs:.3f} | {m_tan:.3f} |"
        )
    lines.append(
        f"| **Total** | Leads (`>16` HA): **{summary['n_leads_gt16']}**, Fragments (`<=16` HA): **{summary['n_frags_le16']}** | **400** | **100.0%** | {df_out['n_heavy'].mean():.1f} | {df_out['mcs_s1_cov'].mean():.3f} | {df_out['tan_s1'].mean():.3f} |"
    )
    lines.append("")
    lines.append(
        f"- **Substructure-MCS illusion fragments** (`n_heavy <= 16`, `mcs_s1_cov >= 0.80`, `tan_s1 < 0.35`): **{len(illusion_df)}** ligands — all cleanly captured in `F2_ambiguous_frag` (0 leaked into `F1_crystal_analog_frag`)."
    )
    lines.append("")
    lines.append("## 3. S2/S3-Tail Hijacks Blocked by the 3D S1-Overlap Gate")
    lines.append("")
    lines.append(
        f"- **Top raw template blocked (`not best_raw_passes_s1`):** **{len(top_blocked_df)}** blind ligands."
    )
    lines.append(
        f"- **Strict MCS hijack blocked (`best_raw_mcs_cov > mcs_s1_cov`):** **{len(strict_hijack_df)}** blind ligands (where an S2/S3-tail match would have inflated `mcs_cov` over the true S1-bound match)."
    )
    lines.append("")
    if len(blocked_by_raw_tmpl) > 0:
        lines.append("### Top Blocking Templates (Raw Best Match Rejected Outside S1)")
        lines.append("")
        lines.append("| Blocked Raw Template | Ligands Blocked |")
        lines.append("|---|---:|")
        for tmpl_id, cnt in blocked_by_raw_tmpl:
            lines.append(f"| `{tmpl_id}` | {cnt} |")
        lines.append("")
    if len(strict_hijack_df) > 0:
        lines.append("### Strict S2/S3-Tail Hijacks Blocked (`best_raw_mcs_cov > mcs_s1_cov`)")
        lines.append("")
        lines.append(
            "| Molecule | `n_heavy` | Blocked Raw Template | Raw MCS | Raw `d(D129)` / `d(Y161)` | Clean S1 Template | Clean S1 MCS | `tan_s1` | `tier_v2` |"
        )
        lines.append("|---|---:|---|---:|---|---|---:|---:|---|")
        for _, r in (
            strict_hijack_df.sort_values(
                ["best_raw_mcs_cov", "molecule_name"], ascending=[False, True]
            )
            .head(25)
            .iterrows()
        ):
            lines.append(
                f"| `{r['molecule_name']}` | {r['n_heavy']} | `{r['best_raw_template']}` | {r['best_raw_mcs_cov']:.3f} | "
                f"{r['best_raw_d_d129_A']:.2f} / {r['best_raw_d_y161_A']:.2f} Å | `{r['best_s1_template']}` | "
                f"{r['mcs_s1_cov']:.3f} | {r['tan_s1']:.3f} | `{r['tier_v2']}` |"
            )
        if len(strict_hijack_df) > 25:
            lines.append(f"| *(+{len(strict_hijack_df) - 25} more in CSV/JSON)* | | | | | | | | |")
        lines.append("")

    lines.append("## 4. Top Clean S1 Templates & Space-Group Coverage")
    lines.append("")
    lines.append("### Best S1 Template Space-Group Breakdown")
    lines.append("")
    lines.append("| Space Group | Blind Ligands Assigned |")
    lines.append("|---|---:|")
    for sg, cnt in sg_counts.most_common():
        lines.append(f"| `{sg}` | {cnt} |")
    lines.append("")
    lines.append(
        f"- Non-`P 43 2 2` clean S1 crystals serve as the best S1 template for **{len(non_p4322_df)}** blind ligands (**{len(non_p4322_better_than_old)}** with strictly higher `mcs_s1_cov` than the old triage)."
    )
    lines.append("")
    lines.append("### Top 15 Best S1 Templates")
    lines.append("")
    lines.append("| Rank | Template (`PDB_CCD`) | Blind Ligands |")
    lines.append("|---:|---|---:|")
    for rank, (tid, cnt) in enumerate(top_templates[:15], 1):
        lines.append(f"| {rank} | `{tid}` | {cnt} |")
    lines.append("")

    lines.append("## 5. Exact Diff vs Old `data/processed/blinded_ligand_triage.parquet`")
    lines.append("")
    lines.append(
        f"- **Anchor changed:** `{summary['diff_vs_old_parquet']['n_anchor_changed']}` / 400 ligands."
    )
    lines.append(
        f"- **Old anchor NOT in the 187 clean S1 catalog (blacklisted/excluded non-S1 or removed):** `{summary['diff_vs_old_parquet']['n_old_anchor_not_in_clean_s1']}` / 400 ligands."
    )
    lines.append(
        f"- **Mean MCS coverage:** old `{summary['diff_vs_old_parquet']['mean_mcs_old']:.4f}` → v2 `{summary['diff_vs_old_parquet']['mean_mcs_v2']:.4f}`."
    )
    lines.append(
        f"- **Mean max Tanimoto:** old `{summary['diff_vs_old_parquet']['mean_tan_old']:.4f}` → v2 `{summary['diff_vs_old_parquet']['mean_tan_v2']:.4f}`."
    )
    lines.append("")
    lines.append("### Cross-Tabulation: Old Tier → v2 Tier")
    lines.append("")
    header = (
        "| Old Tier \\ v2 Tier | " + " | ".join(f"`{t}`" for t in tier_order) + " | Old Total |"
    )
    sep = "|---|" + "|".join("---:" for _ in tier_order) + "|---:|"
    lines.append(header)
    lines.append(sep)
    for ot in sorted(old_tier_counts.keys()):
        row_vals = [str(crosstab[ot][nt]) for nt in tier_order]
        lines.append(f"| `{ot}` | " + " | ".join(row_vals) + f" | **{old_tier_counts[ot]}** |")
    tot_vals = [f"**{tier_counts[nt]}**" for nt in tier_order]
    lines.append("| **v2 Total** | " + " | ".join(tot_vals) + " | **400** |")
    lines.append("")

    if old_non_s1_counts:
        lines.append("### Old Anchors Purged (Absent from 187 Clean S1 Catalog)")
        lines.append("")
        lines.append("| Old Anchor (`PDB:CCD`) | Ligands Previously Assigned |")
        lines.append("|---|---:|")
        for anc, cnt in old_non_s1_counts:
            lines.append(f"| `{anc}` | {cnt} |")
        lines.append("")

    lines.append("## 6. Provenance")
    lines.append("")
    lines.append(f"- `blind400_triage.csv` SHA256: `{sha256_file(csv_path)}`")
    lines.append(f"- `blind400_triage.json` SHA256: `{sha256_file(json_path)}`")
    lines.append(f"- Input Blind-400 CSV SHA256: `{summary['provenance']['blind_csv_sha256']}`")
    lines.append(
        f"- Input S1 Catalog JSON SHA256: `{summary['provenance']['catalog_json_sha256']}`"
    )
    lines.append(
        f"- Input 7H2O Receptor PDB SHA256: `{summary['provenance']['receptor_7h2o_sha256']}`"
    )
    lines.append("")

    readme_path = OUT_DIR / "README_TRIAGE.md"
    readme_path.write_text("\n".join(lines) + "\n")

    # Print concise summary to stdout
    print("\n=== CLEAN S1 BLIND-400 TRIAGE v2 SUMMARY ===")
    for t in tier_order:
        print(f"  {t:24s}: {tier_counts[t]:3d}")
    print(
        f"  Leads (>16 HA): {summary['n_leads_gt16']}, Frags (<=16 HA): {summary['n_frags_le16']}"
    )
    print(
        f"  Top raw blocked: {len(top_blocked_df)}, Strict MCS hijack blocked: {len(strict_hijack_df)}"
    )
    print(f"  Substructure-MCS illusion frags (HA<=16, mcs>=0.80, tan<0.35): {len(illusion_df)}")
    print(
        f"  Old anchors not in clean S1: {len(old_non_s1_df)}, Anchor changed: {summary['diff_vs_old_parquet']['n_anchor_changed']}"
    )
    print(
        f"  Non-P4322 best S1 templates: {len(non_p4322_df)} (strictly higher MCS vs old: {len(non_p4322_better_than_old)})"
    )
    print(f"  Outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
