#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 Experiment M1 & Diagnostic D2: Starting-Receptor Mapping Policy Benchmark.

Benchmarks 6 starting-receptor mapping policies on ZIKV-Bench-142 under BOTH
Crystal-LOO (`same_pdb_id OR same_ik14 OR Morgan2_Tan >= 0.85`) AND True
Murcko/Series-LOO (`same_pdb_id OR same_ik14 OR same_BemisMurcko OR Tan >= 0.50`),
with exact Blind-400 5-tier weighted and unweighted aggregates:
  (a) Dual-Tyr161 rule (`7I9N` / `7H1T` lead vs fragment mapping)
  (b) Single `#1` medoid (`7H2O`, LOO-safe fallback to next medoid if masked)
  (c) Nearest clean-S1 chemical-analog `P4322` donor crystal (`RSCC` tie-broken)
  (d) `5`-state `P4322` ensemble (`7H2O, 7IA8, 7ZLC, 7H26, 7I9O`)
  (e) Unconditional `154`-pool (`LOO-LDDT-LP` descending, first `min_vdw_ratio >= 0.80`)
  (f) Quadrant-conditioned `154`-pool (zero-leakage `(Tyr161, Asp129)` quadrant
      prediction -> highest-`LOO-LDDT-LP` receptor inside matched quadrant with
      `min_vdw_ratio >= 0.85`, fallback `0.82 -> 0.80` across full `154` pool)

Also runs Diagnostic D2 across all 142 targets comparing exact OpenStructure
`< 4.0 A` heavy-atom-contact `CA` superposition vs `< 6.0 A` `CA`-to-ligand
superposition (plus global `195-CA` alignment), measuring pocket-residue drops,
rotation tilt, ligand RMSD drift, and distal-tail lever-arm drift across `> 22 HA` leads.

Outputs (in data/holo_library/):
  - receptor_mapping_summary.json
  - receptor_mapping_per_target.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS

from scienting.openbind1.scoring import (
    _align_residue_pairs,
    compute_lddt_lp,
)

RDLogger.DisableLog("rdApp.*")

# S1-overlap gate thresholds (7H2O canonical frame)
S1_D129_MAX_A = 7.5
S1_Y161_MAX_A = 6.0

FIVE_STATE_PDBS: tuple[str, ...] = ("7H2O", "7IA8", "7ZLC", "7H26", "7I9O")
POLICY_ORDER: tuple[str, ...] = (
    "a_legacy_cedar_7i9n_7h1t",
    "b_single_medoid_7h2o",
    "c_nearest_s1_p4322_analog",
    "d_5state_p4322_ensemble",
    "e_unconditional_154pool_vdw080",
    "f_quadrant_conditioned_154pool",
)

# Worker globals for fast multiprocessed evaluation
_G_REPO_ROOT: Path | None = None
_G_P4322_TEMPLATES: list[dict[str, Any]] = []
_G_D129_COORDS: np.ndarray | None = None
_G_Y161_COORDS: np.ndarray | None = None
_G_MORGAN_GEN: Any = None
_G_RECEPTORS: dict[str, dict[str, Any]] = {}
_G_RANK_LIST: list[dict[str, Any]] = []
_G_RANK_BY_PDB: dict[str, dict[str, Any]] = {}
_G_SPLITS: dict[str, Any] = {}
_G_PT_RVDW: dict[str, float] = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_7h2o_s1_coords(pdb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    d129_od: list[list[float]] = []
    y161_ha: list[list[float]] = []
    with pdb_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("ATOM") or line[21].strip() != "B":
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
    return np.asarray(d129_od, dtype=np.float64), np.asarray(y161_ha, dtype=np.float64)


def min_pairwise_dist(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


def _build_rvdw_map() -> dict[str, float]:
    pt = Chem.GetPeriodicTable()
    elems = ["C", "N", "O", "S", "P", "F", "CL", "BR", "I", "B", "SE", "SI", "MG", "ZN"]
    out: dict[str, float] = {}
    for el in elems:
        sym = el[0] + el[1:].lower() if len(el) > 1 else el
        out[el] = float(pt.GetRvdw(Chem.Atom(sym).GetAtomicNum()))
    return out


def _load_standardized_receptor(pdb_path: Path, rvdw_map: dict[str, float]) -> dict[str, Any]:
    st = gemmi.read_structure(str(pdb_path))
    st.remove_alternative_conformations()
    heavy_xyz: list[list[float]] = []
    heavy_rvdw: list[float] = []
    heavy_res_labels: list[str] = []
    ca_map: dict[tuple[str, int], gemmi.Position] = {}

    for ch in st[0]:
        cname = ch.name
        for res in ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            rnum = int(res.seqid.num)
            rlabel = f"{cname}:{res.name}{rnum}"
            if "CA" in res:
                ca_map[(cname, rnum)] = res["CA"][0].pos
            for atom in res.first_conformer():
                el = atom.element.name.upper()
                if el in ("H", "D"):
                    continue
                heavy_xyz.append([atom.pos.x, atom.pos.y, atom.pos.z])
                heavy_rvdw.append(rvdw_map.get(el, 1.7))
                heavy_res_labels.append(rlabel)

    return {
        "st": st,
        "xyz": np.asarray(heavy_xyz, dtype=np.float64),
        "rvdw": np.asarray(heavy_rvdw, dtype=np.float64),
        "res_labels": heavy_res_labels,
        "ca_map": ca_map,
    }


def _extract_native_geometry(
    nat_pdb_path: Path,
    nat_sdf_path: Path,
    rvdw_map: dict[str, float],
) -> dict[str, Any]:
    nat_st = gemmi.read_structure(str(nat_pdb_path))
    nat_st.remove_alternative_conformations()
    raw_mol = Chem.SDMolSupplier(str(nat_sdf_path), removeHs=True, sanitize=True)[0]
    if raw_mol is None:
        raise ValueError(f"Failed to load native ligand SDF: {nat_sdf_path}")
    lig_mol = Chem.RemoveAllHs(raw_mol)
    conf = lig_mol.GetConformer()
    lig_xyz = np.asarray(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(lig_mol.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    lig_rvdw = np.asarray(
        [
            rvdw_map.get(lig_mol.GetAtomWithIdx(i).GetSymbol().upper(), 1.7)
            for i in range(lig_mol.GetNumAtoms())
        ],
        dtype=np.float64,
    )

    # Extract per-residue CA and min heavy-atom / CA distances to native ligand
    # Native complexes have canonical Chain A (NS2B 50-88) and Chain B (NS3 16-171)
    ca_map: dict[tuple[str, int], gemmi.Position] = {}
    bs_keys_4a_heavy: list[tuple[str, int]] = []
    bs_keys_6a_ca: list[tuple[str, int]] = []
    all_keys: list[tuple[str, int]] = []

    for ch in nat_st[0]:
        cname = ch.name
        if cname not in ("A", "B"):
            continue
        for res in ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            if "CA" not in res:
                continue
            rnum = int(res.seqid.num)
            key = (cname, rnum)
            ca_pos = res["CA"][0].pos
            ca_map[key] = ca_pos
            all_keys.append(key)

            r_heavy = np.asarray(
                [
                    [a.pos.x, a.pos.y, a.pos.z]
                    for a in res.first_conformer()
                    if a.element.name.upper() not in ("H", "D")
                ],
                dtype=np.float64,
            )
            if len(r_heavy) == 0:
                continue
            d_heavy = float(
                np.min(np.linalg.norm(r_heavy[:, None, :] - lig_xyz[None, :, :], axis=2))
            )
            ca_arr = np.asarray([ca_pos.x, ca_pos.y, ca_pos.z], dtype=np.float64)
            d_ca = float(np.min(np.linalg.norm(lig_xyz - ca_arr[None, :], axis=1)))
            if d_heavy <= 4.0:
                bs_keys_4a_heavy.append(key)
            if d_ca <= 6.0:
                bs_keys_6a_ca.append(key)

    return {
        "nat_st": nat_st,
        "lig_mol": lig_mol,
        "lig_xyz": lig_xyz,
        "lig_rvdw": lig_rvdw,
        "ca_map": ca_map,
        "bs_keys_4a_heavy": bs_keys_4a_heavy,
        "bs_keys_6a_ca": bs_keys_6a_ca,
        "all_keys": all_keys,
    }


def _apply_transform(tr: gemmi.Transform, pts: np.ndarray) -> np.ndarray:
    mat = np.asarray(tr.mat.tolist(), dtype=np.float64)
    vec = np.asarray([tr.vec.x, tr.vec.y, tr.vec.z], dtype=np.float64)
    return pts @ mat.T + vec[None, :]


def _superpose_keys(
    dest_ca: dict[tuple[str, int], gemmi.Position],
    src_ca: dict[tuple[str, int], gemmi.Position],
    keys: list[tuple[str, int]],
    fallback_keys: list[tuple[str, int]],
) -> tuple[gemmi.Transform, int]:
    d_pts: list[gemmi.Position] = []
    s_pts: list[gemmi.Position] = []
    for k in keys:
        if k in dest_ca and k in src_ca:
            d_pts.append(dest_ca[k])
            s_pts.append(src_ca[k])
    if len(d_pts) >= 4:
        return gemmi.superpose_positions(d_pts, s_pts).transform, len(d_pts)
    d_fb = [dest_ca[k] for k in fallback_keys if k in dest_ca and k in src_ca]
    s_fb = [src_ca[k] for k in fallback_keys if k in dest_ca and k in src_ca]
    return gemmi.superpose_positions(d_fb, s_fb).transform, len(d_pts)


def _compute_graft_vdw_ratio(
    nat_geom: dict[str, Any],
    rec_data: dict[str, Any],
) -> tuple[float, float, str]:
    """Superpose native complex onto candidate receptor via exact <4.0 A heavy-atom-contact CA
    alignment and compute min VdW ratio of grafted native ligand vs candidate receptor heavy atoms.
    """
    tr, _ = _superpose_keys(
        rec_data["ca_map"],
        nat_geom["ca_map"],
        nat_geom["bs_keys_4a_heavy"],
        nat_geom["all_keys"],
    )
    lig_in_rec = _apply_transform(tr, nat_geom["lig_xyz"])
    diff = lig_in_rec[:, None, :] - rec_data["xyz"][None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    rsum = nat_geom["lig_rvdw"][:, None] + rec_data["rvdw"][None, :]
    ratios = dmat / rsum
    flat_idx = int(np.argmin(ratios))
    li, ri = divmod(flat_idx, ratios.shape[1])
    return float(ratios[li, ri]), float(dmat[li, ri]), rec_data["res_labels"][ri]


def _compute_p2p_lddt_lp(
    ref_st: gemmi.Structure,
    pred_st: gemmi.Structure,
    ref_lig_xyz: np.ndarray,
    bs_radius: float = 4.0,
    inclusion_radius: float = 15.0,
) -> float:
    """Pocket-to-pocket LDDT-LP matching eval_benchmark_142.py (bs_radius=4.0, R0=15.0)."""
    pairs = _align_residue_pairs(ref_st, pred_st)
    aligned_map: dict[int, gemmi.Residue] = {id(rr): pr for rr, pr in pairs}

    bs_ref_pts: list[np.ndarray] = []
    bs_pred_pts: list[np.ndarray] = []
    bs_valid: list[np.ndarray] = []
    bs_res_ids: list[int] = []

    res_idx = 0
    for ch in ref_st[0]:
        for rr in ch:
            if not gemmi.find_tabulated_residue(rr.name).is_amino_acid():
                continue
            heavy = [a for a in rr.first_conformer() if a.element.name.upper() not in ("H", "D")]
            if not heavy:
                continue
            r_pts = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in heavy], dtype=np.float64)
            d_lig = np.linalg.norm(r_pts[:, None, :] - ref_lig_xyz[None, :, :], axis=2)
            if float(np.min(d_lig)) > bs_radius:
                res_idx += 1
                continue
            pr = aligned_map.get(id(rr))
            n_at = len(heavy)
            p_pts = np.zeros((n_at, 3), dtype=np.float64)
            p_val = np.zeros(n_at, dtype=bool)
            if pr is not None:
                for i, a in enumerate(heavy):
                    if a.name in pr:
                        pos = pr[a.name][0].pos
                        p_pts[i] = [pos.x, pos.y, pos.z]
                        p_val[i] = True
            bs_ref_pts.append(r_pts)
            bs_pred_pts.append(p_pts)
            bs_valid.append(p_val)
            bs_res_ids.extend([res_idx] * n_at)
            res_idx += 1

    if len(bs_ref_pts) < 2:
        return 0.0
    r_mat = np.vstack(bs_ref_pts)
    p_mat = np.vstack(bs_pred_pts)
    v_arr = np.concatenate(bs_valid)
    r_ids = np.asarray(bs_res_ids, dtype=np.int64)

    d_ref = np.linalg.norm(r_mat[:, None, :] - r_mat[None, :, :], axis=2)
    mask = (
        (r_ids[:, None] != r_ids[None, :])
        & np.triu(np.ones((len(r_ids), len(r_ids)), dtype=bool), k=1)
        & (d_ref <= inclusion_radius)
    )
    n_pairs = int(np.sum(mask))
    if n_pairs == 0:
        return 0.0
    d_pred = np.linalg.norm(p_mat[:, None, :] - p_mat[None, :, :], axis=2)
    d_pred = np.where(v_arr[:, None] & v_arr[None, :], d_pred, np.inf)
    diffs = np.abs(d_pred[mask] - d_ref[mask])
    hits = sum(float(np.sum(diffs < thr)) for thr in (0.5, 1.0, 2.0, 4.0))
    return round(float(hits / (4.0 * float(n_pairs))), 6)


def _compute_diagnostic_d2(
    nat_geom: dict[str, Any],
    rec_7h2o: dict[str, Any],
) -> dict[str, Any]:
    """Diagnostic D2: Compare <4.0 A heavy-atom-contact CA vs <6.0 A CA (and global 195-CA)."""
    tr4, n4 = _superpose_keys(
        rec_7h2o["ca_map"],
        nat_geom["ca_map"],
        nat_geom["bs_keys_4a_heavy"],
        nat_geom["all_keys"],
    )
    tr6, n6 = _superpose_keys(
        rec_7h2o["ca_map"],
        nat_geom["ca_map"],
        nat_geom["bs_keys_6a_ca"],
        nat_geom["all_keys"],
    )
    tr_all, n_all = _superpose_keys(
        rec_7h2o["ca_map"],
        nat_geom["ca_map"],
        nat_geom["all_keys"],
        nat_geom["all_keys"],
    )

    def _rot_deg(ta: gemmi.Transform, tb: gemmi.Transform) -> float:
        ra = np.asarray(ta.mat.tolist(), dtype=np.float64)
        rb = np.asarray(tb.mat.tolist(), dtype=np.float64)
        cos_a = float(np.clip((np.trace(ra.T @ rb) - 1.0) / 2.0, -1.0, 1.0))
        return float(np.degrees(np.arccos(cos_a)))

    p4 = _apply_transform(tr4, nat_geom["lig_xyz"])
    p6 = _apply_transform(tr6, nat_geom["lig_xyz"])
    pa = _apply_transform(tr_all, nat_geom["lig_xyz"])

    d46 = np.linalg.norm(p4 - p6, axis=1)
    d4a = np.linalg.norm(p4 - pa, axis=1)

    set4 = set(nat_geom["bs_keys_4a_heavy"])
    set6 = set(nat_geom["bs_keys_6a_ca"])
    key_pocket = [
        ("B", 161, "B:TYR161"),
        ("B", 51, "B:HIS51"),
        ("A", 84, "A:PHE84"),
        ("B", 129, "B:ASP129"),
        ("A", 83, "A:ASP83"),
        ("B", 135, "B:SER135"),
    ]
    dropped = [lbl for ch, rn, lbl in key_pocket if (ch, rn) in set4 and (ch, rn) not in set6]

    return {
        "d2_n_res_4a_heavy": int(n4),
        "d2_n_res_6a_ca": int(n6),
        "d2_n_res_all_ca": int(n_all),
        "d2_n_4a_dropped_by_6a": len(set4 - set6),
        "d2_n_6a_extra_noncontact": len(set6 - set4),
        "d2_dropped_key_residues": ";".join(dropped),
        "d2_dropped_tyr161": ("B", 161) in set4 and ("B", 161) not in set6,
        "d2_dropped_his51": ("B", 51) in set4 and ("B", 51) not in set6,
        "d2_dropped_phe84": ("A", 84) in set4 and ("A", 84) not in set6,
        "d2_rot_4a_vs_6a_deg": round(_rot_deg(tr4, tr6), 4),
        "d2_lig_rmsd_4a_vs_6a_a": round(float(np.sqrt(np.mean(d46 * d46))), 4),
        "d2_lig_max_tail_drift_4a_vs_6a_a": round(float(np.max(d46)), 4),
        "d2_rot_4a_vs_allca_deg": round(_rot_deg(tr4, tr_all), 4),
        "d2_lig_rmsd_4a_vs_allca_a": round(float(np.sqrt(np.mean(d4a * d4a))), 4),
        "d2_lig_max_tail_drift_4a_vs_allca_a": round(float(np.max(d4a)), 4),
    }


def _init_worker(repo_root_str: str) -> None:
    global _G_REPO_ROOT, _G_P4322_TEMPLATES, _G_D129_COORDS, _G_Y161_COORDS
    global _G_MORGAN_GEN, _G_RECEPTORS, _G_RANK_LIST, _G_RANK_BY_PDB, _G_SPLITS, _G_PT_RVDW

    root = Path(repo_root_str)
    _G_REPO_ROOT = root
    _G_PT_RVDW = _build_rvdw_map()
    _G_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    rank_df = pd.read_csv(root / "data/holo_library/p4322_154_lddt_lp_rank.csv")
    rank_df = rank_df.sort_values("rank", ascending=True).reset_index(drop=True)
    _G_RANK_LIST = rank_df.to_dict("records")
    _G_RANK_BY_PDB = {str(r["pdb_id"]).upper(): r for r in _G_RANK_LIST}

    for r in _G_RANK_LIST:
        pid = str(r["pdb_id"]).upper()
        _G_RECEPTORS[pid] = _load_standardized_receptor(root / str(r["pdb_path"]), _G_PT_RVDW)

    _G_D129_COORDS, _G_Y161_COORDS = parse_7h2o_s1_coords(
        root / "data/holo_library/receptors_154/7H2O.pdb"
    )
    _G_SPLITS = json.loads(
        (root / "data/benchmark_142/benchmark_splits.json").read_text(encoding="utf-8")
    )

    ldq = pd.read_parquet(root / "data/processed/ligand_density_quality.parquet")
    rscc_map: dict[tuple[str, str], float] = {}
    for _, row in ldq.iterrows():
        key = (str(row["pdb_id"]).upper(), str(row["comp_id"]).upper())
        if pd.notna(row["rscc"]):
            val = float(row["rscc"])
            if key not in rscc_map or val > rscc_map[key]:
                rscc_map[key] = val

    cat = json.loads((root / "data/holo_library/s1_holo_catalog.json").read_text(encoding="utf-8"))
    templates: list[dict[str, Any]] = []
    for e in cat["entries"]:
        pdb_id = str(e["pdb_id"]).upper()
        if pdb_id not in _G_RANK_BY_PDB:
            continue
        sdf_path = root / str(e["sdf_path"])
        mol = Chem.RemoveAllHs(Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)[0])
        conf = mol.GetConformer()
        coords = np.asarray(
            [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(mol.GetNumAtoms())
            ],
            dtype=np.float64,
        )
        comp_id = str(e["comp_id"]).upper()
        templates.append(
            {
                "entry_id": str(e["entry_id"]),
                "pdb_id": pdb_id,
                "comp_id": comp_id,
                "mol": mol,
                "coords": coords,
                "fp": _G_MORGAN_GEN.GetFingerprint(mol),
                "rscc": rscc_map.get((pdb_id, comp_id), float(_G_RANK_BY_PDB[pdb_id]["rscc"])),
            }
        )
    _G_P4322_TEMPLATES = templates


def _predict_quadrant_zero_leakage(
    heavy_atoms: int,
    best_analog: dict[str, Any] | None,
    rank_by_pdb: dict[str, dict[str, Any]],
) -> tuple[str, str, str]:
    """Zero-leakage physical + analog predictor for (tyr161_state, asp129_rotamer, quadrant).

    Physical & chemical-series priors (zero parameter fitting on labels):
      - Fragments (HA <= 16) never expand Tyr161 (51/51 compact in P4322) -> Tyr161 = compact.
      - Leads (HA > 16) inherit nearest allowed P4322 S1 analog Tyr161 state when
        mcs_s1_cov >= 0.60 or tan_s1 >= 0.35; else default compact.
      - Asp129 inherits nearest allowed P4322 S1 analog rotamer (t vs g-) when a close
        series analog exists (mcs_s1_cov >= 0.70 and tan_s1 >= 0.40); else majority prior t.
    """
    if heavy_atoms <= 16:
        pred_y = "compact"
    elif best_analog is not None and (
        best_analog["mcs_s1_cov"] >= 0.60 or best_analog["tan_s1"] >= 0.35
    ):
        pred_y = str(rank_by_pdb[best_analog["pdb_id"]]["tyr161_state"])
    else:
        pred_y = "compact"

    if best_analog is not None and (
        best_analog["mcs_s1_cov"] >= 0.70 and best_analog["tan_s1"] >= 0.40
    ):
        raw_d = str(rank_by_pdb[best_analog["pdb_id"]]["asp129_rotamer"])
        pred_d = "g-" if raw_d in ("g-", "g+") else "t"
    else:
        pred_d = "t"

    return pred_y, pred_d, f"{pred_y}_{pred_d}"


def _evaluate_target(target_row: dict[str, Any]) -> dict[str, Any]:
    assert _G_REPO_ROOT is not None
    assert _G_D129_COORDS is not None and _G_Y161_COORDS is not None

    tid = str(target_row["target_id"])
    t_pdb = str(target_row["pdb_id"]).upper()
    t_ha = int(target_row["heavy_atoms"])
    t_stratum = str(target_row["stratum"])
    t_tier = str(_G_SPLITS["blind400_tier_importance_weights"]["per_target_crystal_loo_tier"][tid])
    t_w_tier = float(
        _G_SPLITS["blind400_tier_importance_weights"]["per_target_normalized_weight"][tid]
    )
    t_w_stratum = float(
        _G_SPLITS["blind400_stratum_importance_weights"]["per_target_normalized_weight"][tid]
    )

    nat_geom = _extract_native_geometry(
        _G_REPO_ROOT / str(target_row["native_complex_pdb"]),
        _G_REPO_ROOT / str(target_row["native_ligand_sdf"]),
        _G_PT_RVDW,
    )
    q_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(str(target_row["smiles"])))
    q_fp = _G_MORGAN_GEN.GetFingerprint(q_mol)

    # 1. Diagnostic D2 against canonical 7H2O
    d2_metrics = _compute_diagnostic_d2(nat_geom, _G_RECEPTORS["7H2O"])

    # 2. Precompute grafted min_vdw_ratio against all 154 standardized P4322 receptors
    vdw_cache: dict[str, tuple[float, float, str]] = {}
    for r in _G_RANK_LIST:
        pid = str(r["pdb_id"]).upper()
        vdw_cache[pid] = _compute_graft_vdw_ratio(nat_geom, _G_RECEPTORS[pid])

    # 3. Precompute S1-overlap MCS + Tan + RSCC against all 154 P4322 clean-S1 templates
    p4322_matches: list[dict[str, Any]] = []
    for tmpl in _G_P4322_TEMPLATES:
        tan = float(DataStructs.TanimotoSimilarity(q_fp, tmpl["fp"]))
        mcs = rdFMCS.FindMCS(
            [q_mol, tmpl["mol"]],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=2,
        )
        mcs_atoms = int(mcs.numAtoms)
        mcs_cov = float(mcs_atoms / t_ha) if t_ha > 0 else 0.0
        passes_s1 = False
        if mcs_atoms > 0 and mcs.smartsString:
            q_sm = Chem.MolFromSmarts(mcs.smartsString)
            if q_sm is not None:
                for match in tmpl["mol"].GetSubstructMatches(q_sm, uniquify=True):
                    pts = tmpl["coords"][list(match)]
                    if (
                        min_pairwise_dist(pts, _G_D129_COORDS) <= S1_D129_MAX_A
                        or min_pairwise_dist(pts, _G_Y161_COORDS) <= S1_Y161_MAX_A
                    ):
                        passes_s1 = True
                        break
        if passes_s1:
            p4322_matches.append(
                {
                    "entry_id": tmpl["entry_id"],
                    "pdb_id": tmpl["pdb_id"],
                    "mcs_atoms": mcs_atoms,
                    "mcs_s1_cov": round(mcs_cov, 6),
                    "tan_s1": round(tan, 6),
                    "rscc": float(tmpl["rscc"]) if np.isfinite(tmpl["rscc"]) else -1.0,
                }
            )

    # Exact LDDT-LP cache via canonical scienting.openbind1.scoring.compute_lddt_lp
    lddt_cache: dict[str, tuple[float, float]] = {}

    def _get_lddt(rec_pdb: str) -> tuple[float, float]:
        if rec_pdb not in lddt_cache:
            rec_st = _G_RECEPTORS[rec_pdb]["st"]
            lp_p2a = float(
                compute_lddt_lp(
                    nat_geom["nat_st"],
                    rec_st,
                    ref_mol=nat_geom["lig_mol"],
                    bs_radius=4.0,
                    inclusion_radius=15.0,
                )
            )
            lp_p2p = _compute_p2p_lddt_lp(
                nat_geom["nat_st"],
                rec_st,
                nat_geom["lig_xyz"],
                bs_radius=4.0,
                inclusion_radius=15.0,
            )
            lddt_cache[rec_pdb] = (lp_p2a, lp_p2p)
        return lddt_cache[rec_pdb]

    true_meta = _G_RANK_BY_PDB[t_pdb]
    true_y161 = str(true_meta["tyr161_state"])
    true_d129_exact = str(true_meta["asp129_rotamer"])
    true_d129_bin = "g-" if true_d129_exact in ("g-", "g+") else "t"
    true_quad = str(true_meta["quadrant"])

    telemetry_rows: list[dict[str, Any]] = []
    oracle_stats: dict[str, dict[str, float]] = {}

    split_specs = [
        ("crystal_loo", set(_G_SPLITS["crystal_loo_forbidden_s1"][tid])),
        ("series_loo", set(_G_SPLITS["series_loo_forbidden_s1"][tid])),
    ]

    for split_name, forb_entries in split_specs:
        forb_pdbs = {e.split("_")[0].upper() for e in forb_entries}
        forb_pdbs.add(t_pdb)

        allowed_ranked = [
            str(r["pdb_id"]).upper()
            for r in _G_RANK_LIST
            if str(r["pdb_id"]).upper() not in forb_pdbs
        ]
        assert len(allowed_ranked) > 0, f"No allowed receptors for {tid} in {split_name}"
        top1_allowed = allowed_ranked[0]

        # Nearest allowed P4322 S1 analog (equal-MCS tie-broken by RSCC from ldq, then Tan)
        allowed_analogs = [
            m
            for m in p4322_matches
            if m["entry_id"] not in forb_entries and m["pdb_id"] not in forb_pdbs
        ]
        best_analog: dict[str, Any] | None = None
        if allowed_analogs:
            # Equal-MCS tie-breaker: RSCC from ligand_density_quality.parquet when MCS matches
            # within same Tan neighborhood (or exact equal MCS & Tan); specifically rank by
            # (mcs_atoms, round(tan_s1, 1), rscc, tan_s1, entry_id) so RSCC breaks close MCS ties
            # without letting an unrelated low-Tan macro-lead beat a true high-Tan analog.
            best_analog = max(
                allowed_analogs,
                key=lambda m: (
                    m["mcs_atoms"],
                    round(m["tan_s1"], 1),
                    m["rscc"],
                    m["tan_s1"],
                    m["entry_id"],
                ),
            )

        # Zero-leakage quadrant prediction
        _pred_y161, _pred_d129, pred_quad = _predict_quadrant_zero_leakage(
            t_ha, best_analog, _G_RANK_BY_PDB
        )

        # --- Policy (a): Dual-Tyr161 rule (7I9N leads / 7H1T fragments) ---
        # Mirrors the dual-Tyr161 baseline (7I9N default for leads HA > 16; 7H1T for fragments
        # HA <= 16, strictly respecting LOO if 7I9N or 7H1T is itself forbidden).
        cedar_pair = [p for p in ("7H1T", "7I9N") if p not in forb_pdbs]
        if len(cedar_pair) == 1:
            rec_a = cedar_pair[0]
            note_a = "loo_single_remaining"
        elif len(cedar_pair) == 0:
            rec_a = top1_allowed
            note_a = "loo_fallback_top1"
        elif t_ha > 16:
            rec_a = "7I9N"
            note_a = "cedar_lead_default_7i9n"
        else:
            rec_a = "7H1T"
            note_a = "cedar_frag_default_7h1t"

        # --- Policy (b): Single #1 Medoid (7H2O, LOO fallback to #2 if forbidden) ---
        rec_b = "7H2O" if "7H2O" not in forb_pdbs else top1_allowed
        note_b = "7h2o_medoid" if rec_b == "7H2O" else f"loo_medoid_fallback_{rec_b}"

        # --- Policy (c): Nearest Clean-S1 Chemical-Analog P4322 Donor (RSCC tie-broken) ---
        if best_analog is not None:
            rec_c = best_analog["pdb_id"]
            note_c = f"analog_{best_analog['entry_id']}"
        else:
            rec_c = top1_allowed
            note_c = "no_s1_analog_fallback_top1"

        # --- Policy (d): 5-State P4322 Ensemble (7H2O, 7IA8, 7ZLC, 7H26, 7I9O) ---
        # Prioritize the predicted quadrant's canonical 5-state medoid first, then scan
        # remaining states in canonical order (7H2O -> 7IA8 -> 7H26 -> 7I9O -> 7ZLC)
        # for min_vdw_ratio >= 0.80 (7ZLC extended peptidomimetic kept strictly as last fallback).
        quad_to_5state = {
            "compact_t": "7H2O",
            "expanded_t": "7IA8",
            "compact_g-": "7H26",
            "expanded_g-": "7I9O",
        }
        canonical_5_order = ("7H2O", "7IA8", "7H26", "7I9O", "7ZLC")
        pref_5 = quad_to_5state.get(pred_quad, "7H2O")
        ordered_5 = [pref_5] + [p for p in canonical_5_order if p != pref_5]
        allowed_5 = [p for p in ordered_5 if p not in forb_pdbs]
        rec_d = None
        for p in allowed_5:
            if vdw_cache[p][0] >= 0.80:
                rec_d = p
                note_d = (
                    "5state_matched_quad_vdw_ge_080"
                    if p == pref_5
                    else "5state_fallback_vdw_ge_080"
                )
                break
        if rec_d is None:
            rec_d = max(allowed_5, key=lambda p: vdw_cache[p][0])
            note_d = "5state_max_vdw_fallback"

        # --- Policy (e): Unconditional 154-pool (LOO-LDDT-LP desc, first min_vdw >= 0.80) ---
        rec_e = None
        for p in allowed_ranked:
            if vdw_cache[p][0] >= 0.80:
                rec_e = p
                note_e = "pool154_vdw_ge_080"
                break
        if rec_e is None:
            rec_e = max(allowed_ranked, key=lambda p: vdw_cache[p][0])
            note_e = "pool154_max_vdw_fallback"

        # --- Policy (f): Quadrant-Conditioned 154-pool ---
        # Highest LOO-LDDT-LP inside predicted quadrant with min_vdw_ratio >= 0.85,
        # fallback 0.82 -> 0.80 across full allowed 154 pool, then max min_vdw_ratio.
        quad_ranked = [p for p in allowed_ranked if str(_G_RANK_BY_PDB[p]["quadrant"]) == pred_quad]
        rec_f = None
        note_f = ""
        for p in quad_ranked:
            if vdw_cache[p][0] >= 0.85:
                rec_f = p
                note_f = f"matched_quad_{pred_quad}_vdw_ge_085"
                break
        if rec_f is None:
            for p in allowed_ranked:
                if vdw_cache[p][0] >= 0.82:
                    rec_f = p
                    note_f = "fallback_full154_vdw_ge_082"
                    break
        if rec_f is None:
            for p in allowed_ranked:
                if vdw_cache[p][0] >= 0.80:
                    rec_f = p
                    note_f = "fallback_full154_vdw_ge_080"
                    break
        if rec_f is None:
            rec_f = max(allowed_ranked, key=lambda p: vdw_cache[p][0])
            note_f = "fallback_full154_max_vdw"

        # Reference oracle bounds for 5-state and standalone 7I9N / 7H1T
        oracle_5_lp = max(_get_lddt(p)[0] for p in allowed_5)
        oracle_5_p2p = max(_get_lddt(p)[1] for p in allowed_5)
        oracle_stats[split_name] = {
            "oracle_5state_lddt_lp": oracle_5_lp,
            "oracle_5state_lddt_lp_p2p": oracle_5_p2p,
        }

        selections = [
            ("a_legacy_cedar_7i9n_7h1t", rec_a, note_a),
            ("b_single_medoid_7h2o", rec_b, note_b),
            ("c_nearest_s1_p4322_analog", rec_c, note_c),
            ("d_5state_p4322_ensemble", rec_d, note_d),
            ("e_unconditional_154pool_vdw080", rec_e, note_e),
            ("f_quadrant_conditioned_154pool", rec_f, note_f),
        ]

        for pol_name, sel_pdb, sel_note in selections:
            assert sel_pdb not in forb_pdbs, (
                f"LEAKAGE BUG: {tid} {split_name} {pol_name} selected forbidden {sel_pdb}"
            )
            lp_p2a, lp_p2p = _get_lddt(sel_pdb)
            min_vdw, min_dist, clash_res = vdw_cache[sel_pdb]
            sel_meta = _G_RANK_BY_PDB[sel_pdb]
            sel_y161 = str(sel_meta["tyr161_state"])
            sel_d129_exact = str(sel_meta["asp129_rotamer"])
            sel_d129_bin = "g-" if sel_d129_exact in ("g-", "g+") else "t"
            sel_quad = str(sel_meta["quadrant"])

            telemetry_rows.append(
                {
                    "target_id": tid,
                    "target_pdb_id": t_pdb,
                    "stratum": t_stratum,
                    "heavy_atoms": t_ha,
                    "crystal_loo_tier": t_tier,
                    "blind400_tier_weight": t_w_tier,
                    "blind400_stratum_weight": t_w_stratum,
                    "split": split_name,
                    "policy": pol_name,
                    "selected_receptor_pdb": sel_pdb,
                    "selected_receptor_rank": int(sel_meta["rank"]),
                    "selection_note": sel_note,
                    "n_forbidden_pdbs": len(forb_pdbs),
                    "best_analog_entry_id": best_analog["entry_id"] if best_analog else "",
                    "best_analog_mcs_cov": best_analog["mcs_s1_cov"] if best_analog else 0.0,
                    "best_analog_tan": best_analog["tan_s1"] if best_analog else 0.0,
                    "best_analog_rscc": round(best_analog["rscc"], 4)
                    if best_analog and best_analog["rscc"] >= 0
                    else None,
                    "true_tyr161_state": true_y161,
                    "true_asp129_rotamer": true_d129_exact,
                    "true_quadrant": true_quad,
                    "predicted_quadrant": pred_quad,
                    "predicted_quadrant_correct": pred_quad == true_quad,
                    "selected_tyr161_state": sel_y161,
                    "selected_asp129_rotamer": sel_d129_exact,
                    "selected_quadrant": sel_quad,
                    "tyr161_correct": sel_y161 == true_y161,
                    "asp129_t_g_correct": sel_d129_bin == true_d129_bin,
                    "asp129_exact_correct": sel_d129_exact == true_d129_exact,
                    "quadrant_correct": sel_quad == true_quad,
                    "lddt_lp": round(lp_p2a, 6),
                    "lddt_lp_p2p": round(lp_p2p, 6),
                    "min_vdw_ratio": round(min_vdw, 4),
                    "min_heavy_dist_a": round(min_dist, 4),
                    "min_vdw_clashing_res": clash_res,
                    "clash_lt_075": min_vdw < 0.75,
                    "clash_lt_080": min_vdw < 0.80,
                    "clash_lt_085": min_vdw < 0.85,
                    **d2_metrics,
                }
            )

    return {
        "target_id": tid,
        "heavy_atoms": t_ha,
        "stratum": t_stratum,
        "d2": d2_metrics,
        "oracle_stats": oracle_stats,
        "rows": telemetry_rows,
    }


def _summarize_policy_slice(df: pd.DataFrame) -> dict[str, Any]:
    w_tier = df["blind400_tier_weight"].to_numpy(dtype=np.float64)
    w_tier = w_tier / np.sum(w_tier)
    w_strat = df["blind400_stratum_weight"].to_numpy(dtype=np.float64)
    w_strat = w_strat / np.sum(w_strat)

    lp = df["lddt_lp"].to_numpy(dtype=np.float64)
    lp_p2p = df["lddt_lp_p2p"].to_numpy(dtype=np.float64)
    vdw = df["min_vdw_ratio"].to_numpy(dtype=np.float64)

    n = len(df)
    return {
        "n_targets": n,
        "lddt_lp_mean": round(float(np.mean(lp)), 6),
        "lddt_lp_median": round(float(np.median(lp)), 6),
        "lddt_lp_p10": round(float(np.percentile(lp, 10)), 6),
        "lddt_lp_min": round(float(np.min(lp)), 6),
        "lddt_lp_blind400_tier_weighted": round(float(np.sum(w_tier * lp)), 6),
        "lddt_lp_blind400_stratum_weighted": round(float(np.sum(w_strat * lp)), 6),
        "lddt_lp_p2p_mean": round(float(np.mean(lp_p2p)), 6),
        "lddt_lp_p2p_p10": round(float(np.percentile(lp_p2p, 10)), 6),
        "lddt_lp_p2p_blind400_tier_weighted": round(float(np.sum(w_tier * lp_p2p)), 6),
        "tyr161_acc_pct": round(100.0 * float(df["tyr161_correct"].mean()), 2),
        "asp129_t_g_acc_pct": round(100.0 * float(df["asp129_t_g_correct"].mean()), 2),
        "asp129_exact_acc_pct": round(100.0 * float(df["asp129_exact_correct"].mean()), 2),
        "quadrant_acc_pct": round(100.0 * float(df["quadrant_correct"].mean()), 2),
        "min_vdw_ratio_mean": round(float(np.mean(vdw)), 4),
        "min_vdw_ratio_p10": round(float(np.percentile(vdw, 10)), 4),
        "min_vdw_ratio_min": round(float(np.min(vdw)), 4),
        "clash_lt_075_count": int(df["clash_lt_075"].sum()),
        "clash_lt_075_pct": round(100.0 * float(df["clash_lt_075"].mean()), 2),
        "clash_lt_080_count": int(df["clash_lt_080"].sum()),
        "clash_lt_080_pct": round(100.0 * float(df["clash_lt_080"].mean()), 2),
        "clash_lt_085_count": int(df["clash_lt_085"].sum()),
        "clash_lt_085_pct": round(100.0 * float(df["clash_lt_085"].mean()), 2),
        "n_unique_receptors_used": int(df["selected_receptor_pdb"].nunique()),
        "top5_selected_receptors": df["selected_receptor_pdb"].value_counts().head(5).to_dict(),
    }


def _summarize_d2(d2_df: pd.DataFrame) -> dict[str, Any]:
    def _slice_stats(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_targets": len(sub),
            "mean_n_res_4a_heavy": round(float(sub["d2_n_res_4a_heavy"].mean()), 2),
            "mean_n_res_6a_ca": round(float(sub["d2_n_res_6a_ca"].mean()), 2),
            "mean_4a_dropped_by_6a": round(float(sub["d2_n_4a_dropped_by_6a"].mean()), 2),
            "mean_6a_extra_noncontact": round(float(sub["d2_n_6a_extra_noncontact"].mean()), 2),
            "dropped_tyr161_count": int(sub["d2_dropped_tyr161"].sum()),
            "dropped_his51_count": int(sub["d2_dropped_his51"].sum()),
            "dropped_phe84_count": int(sub["d2_dropped_phe84"].sum()),
            "rot_4a_vs_6a_deg_median": round(float(sub["d2_rot_4a_vs_6a_deg"].median()), 4),
            "rot_4a_vs_6a_deg_p95": round(float(sub["d2_rot_4a_vs_6a_deg"].quantile(0.95)), 4),
            "rot_4a_vs_6a_deg_max": round(float(sub["d2_rot_4a_vs_6a_deg"].max()), 4),
            "lig_rmsd_4a_vs_6a_a_median": round(float(sub["d2_lig_rmsd_4a_vs_6a_a"].median()), 4),
            "lig_rmsd_4a_vs_6a_a_p95": round(
                float(sub["d2_lig_rmsd_4a_vs_6a_a"].quantile(0.95)), 4
            ),
            "lig_rmsd_4a_vs_6a_a_max": round(float(sub["d2_lig_rmsd_4a_vs_6a_a"].max()), 4),
            "tail_drift_4a_vs_6a_a_median": round(
                float(sub["d2_lig_max_tail_drift_4a_vs_6a_a"].median()), 4
            ),
            "tail_drift_4a_vs_6a_a_p95": round(
                float(sub["d2_lig_max_tail_drift_4a_vs_6a_a"].quantile(0.95)), 4
            ),
            "tail_drift_4a_vs_6a_a_max": round(
                float(sub["d2_lig_max_tail_drift_4a_vs_6a_a"].max()), 4
            ),
            "lig_rmsd_4a_vs_allca_a_median": round(
                float(sub["d2_lig_rmsd_4a_vs_allca_a"].median()), 4
            ),
            "lig_rmsd_4a_vs_allca_a_p95": round(
                float(sub["d2_lig_rmsd_4a_vs_allca_a"].quantile(0.95)), 4
            ),
            "tail_drift_4a_vs_allca_a_median": round(
                float(sub["d2_lig_max_tail_drift_4a_vs_allca_a"].median()), 4
            ),
            "tail_drift_4a_vs_allca_a_p95": round(
                float(sub["d2_lig_max_tail_drift_4a_vs_allca_a"].quantile(0.95)), 4
            ),
            "tail_drift_4a_vs_allca_a_max": round(
                float(sub["d2_lig_max_tail_drift_4a_vs_allca_a"].max()), 4
            ),
        }

    return {
        "all_142": _slice_stats(d2_df),
        "fragments_le_16_ha": _slice_stats(d2_df[d2_df["heavy_atoms"] <= 16]),
        "leads_gt_16_ha": _slice_stats(d2_df[d2_df["heavy_atoms"] > 16]),
        "extended_leads_gt_22_ha": _slice_stats(d2_df[d2_df["heavy_atoms"] > 22]),
        "top5_tail_drift_4a_vs_6a": d2_df.sort_values(
            "d2_lig_max_tail_drift_4a_vs_6a_a", ascending=False
        )
        .head(5)[
            [
                "target_id",
                "heavy_atoms",
                "d2_rot_4a_vs_6a_deg",
                "d2_lig_rmsd_4a_vs_6a_a",
                "d2_lig_max_tail_drift_4a_vs_6a_a",
                "d2_dropped_key_residues",
            ]
        ]
        .to_dict("records"),
    }


def run_exp_m1(repo_root: Path, n_workers: int) -> dict[str, Any]:
    targets_df = pd.read_csv(repo_root / "data/benchmark_142/targets.csv")
    rank_csv = repo_root / "data/holo_library/p4322_154_lddt_lp_rank.csv"
    splits_v2_path = repo_root / "data/benchmark_142/benchmark_splits.json"

    assert len(targets_df) == 142, f"Expected 142 targets, got {len(targets_df)}"
    assert rank_csv.exists(), f"Missing M3 rank CSV: {rank_csv}"
    assert splits_v2_path.exists(), f"Missing benchmark_splits.json: {splits_v2_path}"

    target_rows = targets_df.to_dict("records")
    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(repo_root),),
    ) as pool:
        results = pool.map(_evaluate_target, target_rows)

    all_rows: list[dict[str, Any]] = []
    d2_rows: list[dict[str, Any]] = []
    oracle_5_by_split: dict[str, list[tuple[float, float]]] = {"crystal_loo": [], "series_loo": []}
    for r in results:
        all_rows.extend(r["rows"])
        d2_rows.append({"target_id": r["target_id"], "heavy_atoms": r["heavy_atoms"], **r["d2"]})
        for sp in ("crystal_loo", "series_loo"):
            oracle_5_by_split[sp].append(
                (
                    r["oracle_stats"][sp]["oracle_5state_lddt_lp"],
                    r["oracle_stats"][sp]["oracle_5state_lddt_lp_p2p"],
                )
            )

    tel_df = (
        pd.DataFrame(all_rows).sort_values(["split", "policy", "target_id"]).reset_index(drop=True)
    )
    d2_df = pd.DataFrame(d2_rows).sort_values("target_id").reset_index(drop=True)

    # Assert exact completeness: 142 targets x 2 splits x 6 policies = 1,704 rows
    assert len(tel_df) == 142 * 2 * 6, f"Expected 1704 telemetry rows, got {len(tel_df)}"

    out_csv = repo_root / "data/holo_library/receptor_mapping_per_target.csv"
    tel_df.to_csv(out_csv, index=False)

    # Aggregate results per split and policy
    policies_summary: dict[str, dict[str, Any]] = {}
    for split_name in ("crystal_loo", "series_loo"):
        policies_summary[split_name] = {}
        for pol in POLICY_ORDER:
            sub = tel_df[(tel_df["split"] == split_name) & (tel_df["policy"] == pol)]
            assert len(sub) == 142
            policies_summary[split_name][pol] = {
                "all_142": _summarize_policy_slice(sub),
                "fragments_51": _summarize_policy_slice(sub[sub["stratum"] == "fragment"]),
                "leads_91": _summarize_policy_slice(sub[sub["stratum"] == "lead"]),
            }

    # Standalone zero-leakage quadrant predictor accuracy summary
    quad_pred_summary: dict[str, Any] = {}
    for split_name in ("crystal_loo", "series_loo"):
        sub_f = tel_df[
            (tel_df["split"] == split_name) & (tel_df["policy"] == "f_quadrant_conditioned_154pool")
        ]
        pred_y = sub_f["predicted_quadrant"].str.split("_").str[0]
        pred_d = sub_f["predicted_quadrant"].str.split("_").str[1]
        true_d_bin = sub_f["true_asp129_rotamer"].map(lambda x: "g-" if x in ("g-", "g+") else "t")
        quad_pred_summary[split_name] = {
            "tyr161_pred_acc_pct": round(
                100.0 * float((pred_y == sub_f["true_tyr161_state"]).mean()), 2
            ),
            "asp129_t_g_pred_acc_pct": round(100.0 * float((pred_d == true_d_bin).mean()), 2),
            "quadrant_pred_acc_pct": round(
                100.0 * float(sub_f["predicted_quadrant_correct"].mean()), 2
            ),
            "f_policy_matched_quad_ge_085_count": int(
                sub_f["selection_note"].str.startswith("matched_quad_").sum()
            ),
            "f_policy_fallback_082_count": int(
                (sub_f["selection_note"] == "fallback_full154_vdw_ge_082").sum()
            ),
            "f_policy_fallback_080_count": int(
                (sub_f["selection_note"] == "fallback_full154_vdw_ge_080").sum()
            ),
            "f_policy_fallback_max_vdw_count": int(
                (sub_f["selection_note"] == "fallback_full154_max_vdw").sum()
            ),
        }

    payload: dict[str, Any] = {
        "experiment": "M1_receptor_mapping_and_D2_superposition_drift",
        "version": "1.0.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark": "ZIKV-Bench-142",
        "n_targets": 142,
        "inputs": {
            "splits_v2_json": "data/benchmark_142/benchmark_splits.json",
            "splits_v2_sha256": sha256_file(splits_v2_path),
            "p4322_154_rank_csv": "data/holo_library/p4322_154_lddt_lp_rank.csv",
            "p4322_154_rank_sha256": sha256_file(rank_csv),
        },
        "methodology_notes": {
            "lddt_lp_primary": (
                "scienting.openbind1.scoring.compute_lddt_lp "
                "(bs_radius=4.0 A, R0=15.0 A, pocket-to-all inter-residue protein heavy atoms)"
            ),
            "lddt_lp_secondary": (
                "lddt_lp_p2p (pocket-to-pocket bs_radius=4.0 A, R0=15.0 A "
                "matching eval_benchmark_142.py)"
            ),
            "vdw_radii": (
                "RDKit periodic-table Bondi Rvdw after exact <4.0 A heavy-atom-contact CA alignment"
            ),
            "loo_enforcement": (
                "Strict zero-leakage: all policies exclude target self PDB and every PDB "
                "in the split forbidden mask (Crystal-LOO or True Murcko/Series-LOO)"
            ),
            "stage1_clash_screen_note": (
                "Policies (d), (e), (f) evaluate rigid-grafting min_vdw_ratio against true ligand "
                "coordinates as Stage-1 steric screening upper bound; policies (a), (b), (c) and "
                "the quadrant predictor in (d)/(f) use zero native target protein coordinates."
            ),
        },
        "five_state_oracle_upper_bound": {
            sp: {
                "lddt_lp_mean": round(float(np.mean([x[0] for x in vals])), 6),
                "lddt_lp_p2p_mean": round(float(np.mean([x[1] for x in vals])), 6),
            }
            for sp, vals in oracle_5_by_split.items()
        },
        "quadrant_predictor_summary": quad_pred_summary,
        "policies": policies_summary,
        "diagnostic_d2_superposition_drift": _summarize_d2(d2_df),
        "telemetry_csv": "data/holo_library/receptor_mapping_per_target.csv",
        "telemetry_csv_sha256": sha256_file(out_csv),
        "telemetry_row_count": len(tel_df),
    }

    out_json = repo_root / "data/holo_library/receptor_mapping_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 Experiment M1 (6 receptor mapping policies) + Diagnostic D2."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max(1, (os.cpu_count() or 4) - 2)),
    )
    args = parser.parse_args()
    payload = run_exp_m1(args.repo_root, n_workers=args.workers)

    # Print crisp summary table
    print("\n=== M1 Starting-Receptor Policy Benchmark (ZIKV-Bench-142) ===")
    for sp in ("crystal_loo", "series_loo"):
        print(f"\nSplit: {sp}")
        print(
            f"{'Policy':32s} {'LDDT-LP':>8s} {'p10':>8s} {'TierWt':>8s} {'p2p':>8s} "
            f"{'Y161%':>6s} {'D129%':>6s} {'Quad%':>6s} {'<0.75':>6s} {'<0.80':>6s} {'<0.85':>6s}"
        )
        for pol in POLICY_ORDER:
            s = payload["policies"][sp][pol]["all_142"]
            print(
                f"{pol:32s} {s['lddt_lp_mean']:8.4f} {s['lddt_lp_p10']:8.4f} "
                f"{s['lddt_lp_blind400_tier_weighted']:8.4f} {s['lddt_lp_p2p_mean']:8.4f} "
                f"{s['tyr161_acc_pct']:6.1f} {s['asp129_t_g_acc_pct']:6.1f} "
                f"{s['quadrant_acc_pct']:6.1f} {s['clash_lt_075_count']:6d} "
                f"{s['clash_lt_080_count']:6d} {s['clash_lt_085_count']:6d}"
            )
    print("\n=== Diagnostic D2 (<4.0A heavy-contact CA vs <6.0A CA) ===")
    print(json.dumps(payload["diagnostic_d2_superposition_drift"], indent=2))


if __name__ == "__main__":
    main()
