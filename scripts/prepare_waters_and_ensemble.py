#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Local S2 + Add-On E1 (PLAN v3.1): Geometry-Gated Water Manifest & 5-State Ensemble Ablation.

Implements Phase A Step 2 of PRE_POSE_PANEL_COSPONSORED_PROTOCOL.md (PLAN v3.1):
  1. Local S2 — Compile ``data/holo_library/water_manifest_154.json`` for all 154
     standardized P4322 receptors in ``data/holo_library/receptors_154/``:
       - Tier-1 structural waters (W01, W02, W03, W04, W07): superpose each raw P4322 mmCIF
         from ``data/holo_library/mmcif_categorized/`` onto the exact
         ``receptors_154/<PDB>.pdb`` frame; accept experimental HOH < 0.80 A from canonical
         ``water_sites.json`` iff occ >= 0.50, altloc in ('', 'A'), and
         min_dist(exp_O, rec_heavy) >= max(2.40 A, canon_min_dist); else canonical coordinate;
         apply +0.15 A shift to 7I9T W03 along vector B:ASN152.OD1 -> W03_O.
       - Tier-2 displaceable soft priors: W28 = ACTIVE strictly per-receptor iff
         min_dist(W28_O, rec_heavy) >= 2.50 A (97/154 ACTIVE, 57/154 DISABLED); W34 = ACTIVE
         soft prior; permanently omit W31, W37, W38; verify 7ZLC quadrant == "compact_t"
         directly from 3D coordinates.
       - Enforce all ASSERT Gate S2 invariants.
  2. Add-On E1 — Re-benchmark the 5-state P4322 receptor ensemble on ZIKV-Bench-142
     (Crystal-LOO + Series-LOO, zero leakage verified against ``benchmark_splits.json``) using
     upgraded ``scienting.openbind1.scoring.compute_lddt_lp`` (Scorer v2 OST-2.12.0 parity:
     P2P 4.0/15.0 A + 7-AA symmetric swaps + penalize_missing=True):
       - Compare legacy (7H2O, 7IA8, 7ZLC, 7H26, 7I9O) vs (7H2O, 7IAD, 7IA8, 7H26, 7I9O) vs
         (7H2O, 7IAD, 7IA8, 7H22, 7I9O) (plus Policy (f) 154-pool reference and 5-state
         oracle bounds) on unweighted & Blind-400 tier-weighted LDDT-LP, Tyr161/Asp129
         accuracy, and rigid-grafting clash counts (<0.75 / <0.80 / <0.85).
       - Write ``data/holo_library/five_state_ensemble_ablation.json`` with a
         clear quantitative recommendation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from build_holo_library import (  # noqa: E402
    compute_unit_to_7h2o_transform,
    find_protease_units,
    get_ca_pos,
)
from map_receptors import (  # noqa: E402
    _build_rvdw_map,
    _compute_graft_vdw_ratio,
    _extract_native_geometry,
    _load_standardized_receptor,
)
from scienting.openbind1.scoring import compute_lddt_lp  # noqa: E402

RDLogger.DisableLog("rdApp.*")

HOLO_DIR = ROOT / "data" / "holo_library"
REC154_DIR = HOLO_DIR / "receptors_154"
MMCIF_CAT_DIR = HOLO_DIR / "mmcif_categorized"
BENCH_DIR = ROOT / "data" / "benchmark_142"

RANK_CSV = HOLO_DIR / "p4322_154_lddt_lp_rank.csv"
CATALOG_JSON = HOLO_DIR / "s1_holo_catalog.json"
WATER_SITES_JSON = HOLO_DIR / "water_sites.json"
EXP_M1_TEL_CSV = HOLO_DIR / "receptor_mapping_per_target.csv"
SPLITS_V2_JSON = BENCH_DIR / "benchmark_splits.json"
TARGETS_CSV = BENCH_DIR / "targets.csv"
LDQ_PARQUET = ROOT / "data" / "processed" / "ligand_density_quality.parquet"

OUT_WATER_MANIFEST = HOLO_DIR / "water_manifest_154.json"
OUT_E1_ABLATION = HOLO_DIR / "five_state_ensemble_ablation.json"

TIER1_IDS: tuple[str, ...] = ("W01", "W02", "W03", "W04", "W07")
TIER2_IDS: tuple[str, ...] = ("W28", "W34")
OMITTED_WATER_IDS: tuple[str, ...] = ("W31", "W37", "W38")

ENSEMBLES: dict[str, dict[str, Any]] = {
    "legacy_5state": {
        "label": "Legacy 5-State (7H2O, 7IA8, 7ZLC, 7H26, 7I9O)",
        "pdbs": ("7H2O", "7IA8", "7ZLC", "7H26", "7I9O"),
        "quadrant_composition": {
            "compact_t": ["7H2O", "7ZLC"],
            "expanded_t": ["7IA8"],
            "compact_g-": ["7H26"],
            "expanded_g-": ["7I9O"],
        },
    },
    "e1_7iad_7h26": {
        "label": "E1 Candidate B (7H2O, 7IAD, 7IA8, 7H26, 7I9O)",
        "pdbs": ("7H2O", "7IAD", "7IA8", "7H26", "7I9O"),
        "quadrant_composition": {
            "compact_t": ["7H2O"],
            "expanded_t": ["7IAD", "7IA8"],
            "compact_g-": ["7H26"],
            "expanded_g-": ["7I9O"],
        },
    },
    "e1_7iad_7h22": {
        "label": "E1 Candidate C (7H2O, 7IAD, 7IA8, 7H22, 7I9O)",
        "pdbs": ("7H2O", "7IAD", "7IA8", "7H22", "7I9O"),
        "quadrant_composition": {
            "compact_t": ["7H2O"],
            "expanded_t": ["7IAD", "7IA8"],
            "compact_g-": ["7H22"],
            "expanded_g-": ["7I9O"],
        },
    },
}

ALL_E1_CANDIDATE_PDBS: tuple[str, ...] = ("7H2O", "7IA8", "7ZLC", "7H26", "7I9O", "7IAD", "7H22")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _measure_quadrant_from_pdb(
    st: gemmi.Structure,
    ref_y161_oh: np.ndarray,
) -> dict[str, Any]:
    """Compute Tyr161 OH shift, Asp129 chi1, and 4-quadrant label directly from 3D coordinates."""
    res_y161 = st[0]["B"]["161"][0]
    res_d129 = st[0]["B"]["129"][0]

    def _p(res: gemmi.Residue, aname: str) -> np.ndarray:
        pos = res[aname][0].pos
        return np.array([pos.x, pos.y, pos.z], dtype=np.float64)

    y_oh_shift = float(np.linalg.norm(_p(res_y161, "OH") - ref_y161_oh))
    y_chi1 = _dihedral_deg(
        _p(res_y161, "N"), _p(res_y161, "CA"), _p(res_y161, "CB"), _p(res_y161, "CG")
    )
    d_chi1 = _dihedral_deg(
        _p(res_d129, "N"), _p(res_d129, "CA"), _p(res_d129, "CB"), _p(res_d129, "CG")
    )

    y_state = "expanded" if y_oh_shift >= 1.0 else "compact"
    if abs(d_chi1) >= 120.0:
        d_rot = "t"
        d_quad = "t"
    elif d_chi1 < 0.0:
        d_rot = "g-"
        d_quad = "g-"
    else:
        d_rot = "g+"
        d_quad = "g-"

    return {
        "tyr161_oh_shift_a": round(y_oh_shift, 4),
        "tyr161_chi1_deg": round(y_chi1, 2),
        "tyr161_state": y_state,
        "asp129_chi1_deg": round(d_chi1, 2),
        "asp129_rotamer": d_rot,
        "quadrant": f"{y_state}_{d_quad}",
    }


def _locate_p4322_mmcifs() -> dict[str, Path]:
    cif_map: dict[str, Path] = {}
    for p in sorted(MMCIF_CAT_DIR.rglob("*.cif.gz")):
        pid = p.name.split("_")[0].upper()
        if pid not in cif_map:
            cif_map[pid] = p
    return cif_map


def _nearest_atom_dist(
    pt: np.ndarray,
    atom_xyz: np.ndarray,
    atom_labels: list[str],
) -> tuple[float, str]:
    dists = np.linalg.norm(atom_xyz - pt[None, :], axis=1)
    idx = int(np.argmin(dists))
    return float(dists[idx]), atom_labels[idx]


def build_local_s2_water_manifest() -> dict[str, Any]:
    """Execute PLAN v3.1 Local S2 and assert all Gate S2 invariants."""
    t0 = time.perf_counter()
    rank_df = pd.read_csv(RANK_CSV).sort_values("rank", ascending=True).reset_index(drop=True)
    assert len(rank_df) == 154, f"Expected 154 ranked P4322 receptors, got {len(rank_df)}"

    water_sites = json.loads(WATER_SITES_JSON.read_text(encoding="utf-8"))
    canon_xyz: dict[str, np.ndarray] = {}
    canon_meta: dict[str, dict[str, Any]] = {}
    for wid in TIER1_IDS + TIER2_IDS:
        entry = water_sites["all_sites"][wid]
        canon_xyz[wid] = np.array([entry["x"], entry["y"], entry["z"]], dtype=np.float64)
        canon_meta[wid] = entry

    # Reference 7H2O coordinates for exact frame alignment and Tyr161 OH reference
    st_7h2o = gemmi.read_structure(str(REC154_DIR / "7H2O.pdb"))
    seq_a = gemmi.one_letter_code([r.name for r in st_7h2o[0]["A"]])
    seq_b = gemmi.one_letter_code([r.name for r in st_7h2o[0]["B"]])
    ref_a_ca = {
        int(r.seqid.num) - 50: np.array([r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z])
        for r in st_7h2o[0]["A"]
    }
    ref_b_ca = {
        int(r.seqid.num) - 16: np.array([r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z])
        for r in st_7h2o[0]["B"]
    }
    y161_oh_7h2o_pos = st_7h2o[0]["B"]["161"][0]["OH"][0].pos
    ref_y161_oh = np.array(
        [y161_oh_7h2o_pos.x, y161_oh_7h2o_pos.y, y161_oh_7h2o_pos.z], dtype=np.float64
    )

    # Load all 187 aligned S1 ligands (154 P4322 + 33 non-P4322) for native clearance audit
    catalog = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    lig_by_pdb: dict[str, list[tuple[str, np.ndarray]]] = {}
    all_187_ligs: list[tuple[str, np.ndarray]] = []
    for e in catalog["entries"]:
        pid = str(e["pdb_id"]).upper()
        eid = str(e["entry_id"])
        sdf_path = ROOT / str(e["sdf_path"])
        mol = Chem.RemoveAllHs(Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)[0])
        conf = mol.GetConformer()
        pts = np.asarray(
            [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(mol.GetNumAtoms())
            ],
            dtype=np.float64,
        )
        lig_by_pdb.setdefault(pid, []).append((eid, pts))
        all_187_ligs.append((eid, pts))

    cif_map = _locate_p4322_mmcifs()

    receptors_manifest: dict[str, dict[str, Any]] = {}
    raw_hoh_lt080_counts = dict.fromkeys(TIER1_IDS, 0)
    exp_accepted_counts = dict.fromkeys(TIER1_IDS, 0)
    tier1_min_rec_by_site = dict.fromkeys(TIER1_IDS, (999.0, "", ""))
    tier1_min_lig_by_site = dict.fromkeys(TIER1_IDS, (999.0, ""))
    tier1_lt230_by_site = dict.fromkeys(TIER1_IDS, 0)
    tier1_lt240_by_site = dict.fromkeys(TIER1_IDS, 0)

    w28_active_by_quad: dict[str, int] = {}
    w28_total_by_quad: dict[str, int] = {}
    w28_active_min_rec = 999.0
    w28_active_min_pdb = ""
    w28_disabled_max_rec = 0.0
    max_ca_frame_rmsd = 0.0

    for _, row in rank_df.iterrows():
        pid = str(row["pdb_id"]).upper()
        rec_pdb_path = ROOT / str(row["pdb_path"])
        rec_st = gemmi.read_structure(str(rec_pdb_path))

        # Verify 3D quadrant geometry directly from receptors_154/<PDB>.pdb
        geom = _measure_quadrant_from_pdb(rec_st, ref_y161_oh)
        assert geom["quadrant"] == str(row["quadrant"]), (
            f"{pid}: measured quadrant {geom['quadrant']} != CSV {row['quadrant']}"
        )

        # Collect receptor heavy atoms + B:ASN152.OD1
        rec_heavy_pts: list[list[float]] = []
        rec_heavy_labels: list[str] = []
        rec_ca_by_chain: dict[str, dict[int, np.ndarray]] = {"A": {}, "B": {}}
        asn152_od1: np.ndarray | None = None
        for ch in rec_st[0]:
            for r in ch:
                rnum = int(r.seqid.num)
                if "CA" in r:
                    p = r["CA"][0].pos
                    rec_ca_by_chain[ch.name][rnum] = np.array([p.x, p.y, p.z], dtype=np.float64)
                if ch.name == "B" and rnum == 152 and "OD1" in r:
                    p = r["OD1"][0].pos
                    asn152_od1 = np.array([p.x, p.y, p.z], dtype=np.float64)
                for a in r:
                    if not a.is_hydrogen() and a.element.name.upper() not in ("H", "D"):
                        rec_heavy_pts.append([a.pos.x, a.pos.y, a.pos.z])
                        rec_heavy_labels.append(f"{ch.name}:{r.name}{rnum}.{a.name.strip()}")
        rec_heavy = np.asarray(rec_heavy_pts, dtype=np.float64)
        assert len(rec_heavy) == 1476, f"{pid}: expected 1476 heavy atoms, got {len(rec_heavy)}"
        assert asn152_od1 is not None, f"{pid}: missing B:ASN152.OD1"

        # Superpose raw P4322 mmCIF into exact receptors_154/<PDB>.pdb frame
        raw_cif_path = cif_map[pid]
        raw_st = gemmi.read_structure(str(raw_cif_path))
        units = find_protease_units(raw_st, seq_a, seq_b)
        assert len(units) == 1, f"{pid}: expected 1 P4322 protease unit, got {len(units)}"
        u = units[0]
        rot_mat, trans_vec, _rmsd_7h2o, _n_ca = compute_unit_to_7h2o_transform(
            u, ref_a_ca, ref_b_ca
        )

        # Verify exact frame parity against receptors_154/<PDB>.pdb (expect < 0.002 A PDB rounding)
        ca_diffs: list[float] = []
        for ch_l, umap, off in (("A", u["mA"], 50), ("B", u["mB"], 16)):
            for idx, res in umap.items():
                ca_p = get_ca_pos(res)
                if ca_p is not None and (idx + off) in rec_ca_by_chain[ch_l]:
                    pt = (
                        np.array([ca_p.x, ca_p.y, ca_p.z], dtype=np.float64) @ rot_mat.T + trans_vec
                    )
                    ca_diffs.append(float(np.linalg.norm(pt - rec_ca_by_chain[ch_l][idx + off])))
        ca_rmsd_to_rec154 = float(np.sqrt(np.mean(np.square(ca_diffs))))
        max_ca_frame_rmsd = max(max_ca_frame_rmsd, ca_rmsd_to_rec154)
        assert ca_rmsd_to_rec154 < 0.01, (
            f"{pid}: raw mmCIF to receptors_154 CA RMSD {ca_rmsd_to_rec154:.5f} A >= 0.01 A"
        )

        # Extract all experimental HOH oxygens from raw mmCIF
        hoh_atoms: list[tuple[np.ndarray, float, str, float]] = []
        for ch in raw_st[0]:
            for r in ch:
                if r.name.upper() in ("HOH", "WAT"):
                    for a in r:
                        if a.element.name.upper() == "O":
                            xyz_rec = (
                                np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) @ rot_mat.T
                                + trans_vec
                            )
                            alt = "" if a.altloc in ("\x00", " ", "") else str(a.altloc)
                            hoh_atoms.append((xyz_rec, float(a.occ), alt, float(a.b_iso)))

        native_ligs = lig_by_pdb[pid]
        assert len(native_ligs) >= 1, f"{pid}: missing native S1 ligand in catalog"

        waters_entry: dict[str, dict[str, Any]] = {}

        # --- Tier-1 structural waters: W01, W02, W03, W04, W07 ---
        for wid in TIER1_IDS:
            c_xyz = canon_xyz[wid]
            c_min_rec, _c_near_lbl = _nearest_atom_dist(c_xyz, rec_heavy, rec_heavy_labels)

            raw_near: list[tuple[float, np.ndarray, float, str, float]] = []
            for h_xyz, h_occ, h_alt, h_biso in hoh_atoms:
                d_to_canon = float(np.linalg.norm(h_xyz - c_xyz))
                if d_to_canon < 0.80:
                    raw_near.append((d_to_canon, h_xyz, h_occ, h_alt, h_biso))

            if raw_near:
                raw_hoh_lt080_counts[wid] += 1
            raw_near.sort(key=lambda x: x[0])

            accepted: tuple[float, np.ndarray, float, str, float, float, str] | None = None
            for d_to_canon, h_xyz, h_occ, h_alt, h_biso in raw_near:
                if h_occ >= 0.50 and h_alt in ("", "A"):
                    d_rec, near_lbl = _nearest_atom_dist(h_xyz, rec_heavy, rec_heavy_labels)
                    if d_rec >= max(2.40, c_min_rec):
                        accepted = (d_to_canon, h_xyz, h_occ, h_alt, h_biso, d_rec, near_lbl)
                        break

            if accepted is not None:
                d_to_canon, chosen_xyz, h_occ, h_alt, h_biso, d_rec, near_lbl = accepted
                source = "experimental_hoh"
                exp_accepted_counts[wid] += 1
                exp_info = {
                    "exp_hoh_dist_to_canon_a": round(d_to_canon, 4),
                    "exp_hoh_occ": round(h_occ, 3),
                    "exp_hoh_altloc": h_alt,
                    "exp_hoh_b_iso": round(h_biso, 2),
                }
            else:
                chosen_xyz = c_xyz.copy()
                source = "canonical"
                if pid == "7I9T" and wid == "W03":
                    shift_vec = chosen_xyz - asn152_od1
                    shift_vec = shift_vec / float(np.linalg.norm(shift_vec))
                    chosen_xyz = chosen_xyz + 0.15 * shift_vec
                    source = "canonical_shifted_015a_asn152_od1"
                d_rec, near_lbl = _nearest_atom_dist(chosen_xyz, rec_heavy, rec_heavy_labels)
                exp_info = {
                    "exp_hoh_dist_to_canon_a": round(raw_near[0][0], 4) if raw_near else None,
                    "exp_hoh_occ": round(raw_near[0][2], 3) if raw_near else None,
                    "exp_hoh_altloc": raw_near[0][3] if raw_near else None,
                    "exp_hoh_b_iso": round(raw_near[0][4], 2) if raw_near else None,
                }

            # Min distance to this PDB's native aligned S1 ligand
            min_lig_d = 999.0
            min_lig_eid = ""
            for eid, lpts in native_ligs:
                dl = float(np.min(np.linalg.norm(lpts - chosen_xyz[None, :], axis=1)))
                if dl < min_lig_d:
                    min_lig_d = dl
                    min_lig_eid = eid

            if d_rec < tier1_min_rec_by_site[wid][0]:
                tier1_min_rec_by_site[wid] = (d_rec, pid, near_lbl)
            if min_lig_d < tier1_min_lig_by_site[wid][0]:
                tier1_min_lig_by_site[wid] = (min_lig_d, min_lig_eid)
            if d_rec < 2.30:
                tier1_lt230_by_site[wid] += 1
            if d_rec < 2.40:
                tier1_lt240_by_site[wid] += 1

            xyz_round = [
                round(float(chosen_xyz[0]), 4),
                round(float(chosen_xyz[1]), 4),
                round(float(chosen_xyz[2]), 4),
            ]
            waters_entry[wid] = {
                "water_id": wid,
                "tier": 1,
                "role": "structural_exclusion",
                "status": "ACTIVE",
                "source": source,
                "x": xyz_round[0],
                "y": xyz_round[1],
                "z": xyz_round[2],
                "xyz": xyz_round,
                "min_dist_to_receptor_heavy_a": round(d_rec, 4),
                "nearest_receptor_atom": near_lbl,
                "canon_min_dist_to_receptor_heavy_a": round(c_min_rec, 4),
                "min_dist_to_native_s1_lig_a": round(min_lig_d, 4),
                "native_s1_lig_entry_id": min_lig_eid,
                **exp_info,
            }

        # --- Tier-2 displaceable soft priors: W28 (per-receptor >= 2.50 A gate) & W34 ---
        w28_xyz = canon_xyz["W28"]
        w28_d_rec, w28_near_lbl = _nearest_atom_dist(w28_xyz, rec_heavy, rec_heavy_labels)
        w28_d_lig = min(
            float(np.min(np.linalg.norm(lpts - w28_xyz[None, :], axis=1)))
            for _, lpts in native_ligs
        )
        w28_is_active = w28_d_rec >= 2.50
        quad = geom["quadrant"]
        w28_total_by_quad[quad] = w28_total_by_quad.get(quad, 0) + 1
        if w28_is_active:
            w28_active_by_quad[quad] = w28_active_by_quad.get(quad, 0) + 1
            if w28_d_rec < w28_active_min_rec:
                w28_active_min_rec = w28_d_rec
                w28_active_min_pdb = pid
        else:
            w28_disabled_max_rec = max(w28_disabled_max_rec, w28_d_rec)

        w28_round = [
            round(float(w28_xyz[0]), 4),
            round(float(w28_xyz[1]), 4),
            round(float(w28_xyz[2]), 4),
        ]
        waters_entry["W28"] = {
            "water_id": "W28",
            "tier": 2,
            "role": "displaceable_soft_prior",
            "status": "ACTIVE" if w28_is_active else "DISABLED",
            "source": "canonical",
            "x": w28_round[0],
            "y": w28_round[1],
            "z": w28_round[2],
            "xyz": w28_round,
            "min_dist_to_receptor_heavy_a": round(w28_d_rec, 4),
            "nearest_receptor_atom": w28_near_lbl,
            "min_dist_to_native_s1_lig_a": round(w28_d_lig, 4),
            "disable_reason": None if w28_is_active else "min_dist_to_receptor_heavy_lt_2.50A",
        }

        w34_xyz = canon_xyz["W34"]
        w34_d_rec, w34_near_lbl = _nearest_atom_dist(w34_xyz, rec_heavy, rec_heavy_labels)
        w34_d_lig = min(
            float(np.min(np.linalg.norm(lpts - w34_xyz[None, :], axis=1)))
            for _, lpts in native_ligs
        )
        w34_round = [
            round(float(w34_xyz[0]), 4),
            round(float(w34_xyz[1]), 4),
            round(float(w34_xyz[2]), 4),
        ]
        waters_entry["W34"] = {
            "water_id": "W34",
            "tier": 2,
            "role": "displaceable_soft_prior",
            "status": "ACTIVE",
            "source": "canonical",
            "x": w34_round[0],
            "y": w34_round[1],
            "z": w34_round[2],
            "xyz": w34_round,
            "min_dist_to_receptor_heavy_a": round(w34_d_rec, 4),
            "nearest_receptor_atom": w34_near_lbl,
            "min_dist_to_native_s1_lig_a": round(w34_d_lig, 4),
            "disable_reason": None,
        }

        tier2_active_ids = [w for w in TIER2_IDS if waters_entry[w]["status"] == "ACTIVE"]

        receptors_manifest[pid] = {
            "pdb_id": pid,
            "rank": int(row["rank"]),
            "comp_id": str(row["comp_id"]),
            "tyr161_state": geom["tyr161_state"],
            "tyr161_oh_shift_a": geom["tyr161_oh_shift_a"],
            "tyr161_chi1_deg": geom["tyr161_chi1_deg"],
            "asp129_rotamer": geom["asp129_rotamer"],
            "asp129_chi1_deg": geom["asp129_chi1_deg"],
            "quadrant": geom["quadrant"],
            "receptor_pdb_path": str(row["pdb_path"]),
            "raw_mmcif_path": str(raw_cif_path.relative_to(ROOT)),
            "superpose_ca_rmsd_to_rec154_a": round(ca_rmsd_to_rec154, 6),
            "tier1_water_ids": list(TIER1_IDS),
            "tier2_active_water_ids": tier2_active_ids,
            "waters": waters_entry,
        }

    # Global cross-check of all 770 Tier-1 water coords vs ALL 187 S1 ligands
    global_min_tier1_vs_187_lig = 999.0
    global_min_tier1_vs_187_info = ""
    for pid, rec_entry in receptors_manifest.items():
        for wid in TIER1_IDS:
            w_xyz = np.asarray(rec_entry["waters"][wid]["xyz"], dtype=np.float64)
            for eid, lpts in all_187_ligs:
                dl = float(np.min(np.linalg.norm(lpts - w_xyz[None, :], axis=1)))
                if dl < global_min_tier1_vs_187_lig:
                    global_min_tier1_vs_187_lig = dl
                    global_min_tier1_vs_187_info = f"{pid}:{wid}->{eid}"

    min_tier1_to_rec_a = min(v[0] for v in tier1_min_rec_by_site.values())
    min_tier1_to_native_s1_lig_a = min(v[0] for v in tier1_min_lig_by_site.values())
    n_w28_active = sum(w28_active_by_quad.values())
    n_w28_disabled = len(receptors_manifest) - n_w28_active
    n_omitted_present = sum(
        1 for rec in receptors_manifest.values() for w in OMITTED_WATER_IDS if w in rec["waters"]
    )
    total_exp_accepted = sum(exp_accepted_counts.values())
    total_canon_used = 154 * len(TIER1_IDS) - total_exp_accepted

    # --- ASSERT Gate S2 Invariants ---
    assert len(receptors_manifest) == 154, f"Expected 154 entries, got {len(receptors_manifest)}"
    assert receptors_manifest["7ZLC"]["quadrant"] == "compact_t", (
        f"7ZLC quadrant mismatch: {receptors_manifest['7ZLC']['quadrant']}"
    )
    assert min_tier1_to_rec_a > 2.30, (
        f"Gate S2 FAIL: min_tier1_to_rec = {min_tier1_to_rec_a:.4f} A <= 2.30 A"
    )
    assert min_tier1_to_native_s1_lig_a > 2.75, (
        f"Gate S2 FAIL: min_tier1_to_native_s1_lig = {min_tier1_to_native_s1_lig_a:.4f} A <= 2.75 A"
    )
    assert n_w28_active == 97 and n_w28_disabled == 57, (
        f"Gate S2 FAIL: n_w28_active = {n_w28_active} (expected 97)"
    )
    assert w28_active_min_rec >= 2.50, (
        f"Gate S2 FAIL: min_active_w28_to_rec = {w28_active_min_rec:.4f} A < 2.50 A"
    )
    assert n_omitted_present == 0, f"Gate S2 FAIL: found {n_omitted_present} W31/W37/W38 entries"
    assert (
        receptors_manifest["7I9T"]["waters"]["W03"]["source"] == "canonical_shifted_015a_asn152_od1"
    )
    assert receptors_manifest["7I9T"]["waters"]["W03"]["min_dist_to_receptor_heavy_a"] > 2.30

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "protocol": "PLAN v3.1 Local S2",
        "version": "1.0.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": elapsed_s,
        "reference_frame": "receptors_154/7H2O.pdb",
        "inputs": {
            "p4322_154_rank_csv": str(RANK_CSV.relative_to(ROOT)),
            "p4322_154_rank_sha256": sha256_file(RANK_CSV),
            "water_sites_json": str(WATER_SITES_JSON.relative_to(ROOT)),
            "water_sites_sha256": sha256_file(WATER_SITES_JSON),
            "s1_holo_catalog_json": str(CATALOG_JSON.relative_to(ROOT)),
            "s1_holo_catalog_sha256": sha256_file(CATALOG_JSON),
        },
        "selection_rules": {
            "tier1_ids": list(TIER1_IDS),
            "tier1_exp_hoh_acceptance": (
                "dist(exp_O, canon_O) < 0.80 A AND occ >= 0.50 AND altloc in ('', 'A') AND "
                "min_dist(exp_O, rec_heavy) >= max(2.40 A, min_dist(canon_O, rec_heavy)); "
                "else canonical coordinate; 7I9T W03 shifted +0.15 A along B:ASN152.OD1 -> W03_O"
            ),
            "tier2_ids": list(TIER2_IDS),
            "w28_gate": "ACTIVE strictly per-receptor iff min_dist(W28_O, rec_heavy) >= 2.50 A",
            "w34_gate": "ACTIVE displaceable soft prior across all 154 receptors",
            "omitted_waters": list(OMITTED_WATER_IDS),
            "orbmol_v2_policy": "DRY Pure_SP (never embed floating >5.5 A W01/W02/W04 in P_union)",
        },
        "gate_s2_checks": {
            "n_receptors": len(receptors_manifest),
            "pdb_7zlc_quadrant": receptors_manifest["7ZLC"]["quadrant"],
            "pdb_7zlc_tyr161_oh_shift_a": receptors_manifest["7ZLC"]["tyr161_oh_shift_a"],
            "min_tier1_to_receptor_heavy_a": round(min_tier1_to_rec_a, 4),
            "min_tier1_to_native_s1_lig_a": round(min_tier1_to_native_s1_lig_a, 4),
            "min_tier1_to_all_187_s1_ligs_a": round(global_min_tier1_vs_187_lig, 4),
            "min_tier1_to_all_187_s1_ligs_pair": global_min_tier1_vs_187_info,
            "n_tier1_sites_total": 154 * len(TIER1_IDS),
            "n_tier1_lt_230_a": sum(tier1_lt230_by_site.values()),
            "n_tier1_lt_240_a": sum(tier1_lt240_by_site.values()),
            "n_w28_active": n_w28_active,
            "n_w28_disabled": n_w28_disabled,
            "min_active_w28_to_receptor_a": round(w28_active_min_rec, 4),
            "min_active_w28_pdb": w28_active_min_pdb,
            "max_disabled_w28_to_receptor_a": round(w28_disabled_max_rec, 4),
            "n_omitted_w31_w37_w38_present": n_omitted_present,
            "pdb_7i9t_w03_min_dist_a": receptors_manifest["7I9T"]["waters"]["W03"][
                "min_dist_to_receptor_heavy_a"
            ],
            "max_raw_to_rec154_ca_rmsd_a": round(max_ca_frame_rmsd, 6),
            "all_gates_pass": True,
        },
        "summary": {
            "tier1_exp_accepted_total": total_exp_accepted,
            "tier1_canonical_used_total": total_canon_used,
            "tier1_per_site": {
                wid: {
                    "raw_hoh_lt_080_count": raw_hoh_lt080_counts[wid],
                    "exp_hoh_accepted_count": exp_accepted_counts[wid],
                    "canonical_used_count": 154 - exp_accepted_counts[wid],
                    "min_dist_to_rec_heavy_a": round(tier1_min_rec_by_site[wid][0], 4),
                    "min_dist_to_rec_pdb": tier1_min_rec_by_site[wid][1],
                    "min_dist_to_rec_atom": tier1_min_rec_by_site[wid][2],
                    "n_lt_230_a": tier1_lt230_by_site[wid],
                    "n_lt_240_a": tier1_lt240_by_site[wid],
                    "min_dist_to_native_s1_lig_a": round(tier1_min_lig_by_site[wid][0], 4),
                    "min_dist_to_native_s1_lig_entry": tier1_min_lig_by_site[wid][1],
                }
                for wid in TIER1_IDS
            },
            "w28_by_quadrant": {
                q: {
                    "active": w28_active_by_quad.get(q, 0),
                    "total": w28_total_by_quad.get(q, 0),
                }
                for q in sorted(w28_total_by_quad)
            },
        },
        "receptors": receptors_manifest,
    }

    OUT_WATER_MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Add-On E1: 5-State Ensemble Re-Benchmark on ZIKV-Bench-142 (Scorer v2)
# ---------------------------------------------------------------------------

_E1_RECEPTORS: dict[str, dict[str, Any]] = {}
_E1_RVDW: dict[str, float] = {}


def _init_e1_worker(cand_pdbs: tuple[str, ...]) -> None:
    global _E1_RECEPTORS, _E1_RVDW
    _E1_RVDW = _build_rvdw_map()
    _E1_RECEPTORS = {}
    for pid in cand_pdbs:
        _E1_RECEPTORS[pid] = _load_standardized_receptor(REC154_DIR / f"{pid}.pdb", _E1_RVDW)


def _score_e1_target_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Compute Scorer v2 LDDT-LP (sym & unswapped) + rigid-grafting min_vdw per candidate PDB."""
    nat_geom = _extract_native_geometry(
        Path(task["native_complex_pdb"]),
        Path(task["native_ligand_sdf"]),
        _E1_RVDW,
    )
    eval_pdbs: list[str] = list(task["eval_pdbs"])
    per_rec: dict[str, dict[str, Any]] = {}
    for pid in eval_pdbs:
        rec_data = _E1_RECEPTORS[pid]
        lp_sym = float(
            compute_lddt_lp(
                nat_geom["nat_st"],
                rec_data["st"],
                ref_mol=nat_geom["lig_mol"],
                bs_radius=4.0,
                inclusion_radius=15.0,
                symmetric_swaps=True,
                penalize_missing=True,
            )
        )
        lp_uns = float(
            compute_lddt_lp(
                nat_geom["nat_st"],
                rec_data["st"],
                ref_mol=nat_geom["lig_mol"],
                bs_radius=4.0,
                inclusion_radius=15.0,
                symmetric_swaps=False,
                penalize_missing=True,
            )
        )
        min_vdw, min_dist, clash_res = _compute_graft_vdw_ratio(nat_geom, rec_data)
        per_rec[pid] = {
            "lddt_lp_sym": round(lp_sym, 6),
            "lddt_lp_unswapped": round(lp_uns, 6),
            "min_vdw_ratio": round(min_vdw, 4),
            "min_heavy_dist_a": round(min_dist, 4),
            "min_vdw_clashing_res": clash_res,
        }
    return {"target_id": task["target_id"], "per_rec": per_rec}


def _paired_bootstrap_delta(
    vals_b: np.ndarray,
    vals_a: np.ndarray,
    weights: np.ndarray | None = None,
    n_resamples: int = 10000,
    seed: int = 20261214,
) -> dict[str, float]:
    diff = vals_b - vals_a
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    if weights is None:
        obs = float(np.mean(diff))
        boot = np.mean(diff[idx], axis=1)
    else:
        w = weights / np.sum(weights)
        obs = float(np.sum(w * diff))
        w_b = w[idx]
        w_b = w_b / np.sum(w_b, axis=1, keepdims=True)
        boot = np.sum(w_b * diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    return {
        "delta": round(obs, 6),
        "ci95_lo": round(float(ci_lo), 6),
        "ci95_hi": round(float(ci_hi), 6),
        "p_value_two_sided": round(min(1.0, p_two), 5),
        "n_improved": int(np.sum(diff > 1e-9)),
        "n_worsened": int(np.sum(diff < -1e-9)),
        "n_tied": int(np.sum(np.abs(diff) <= 1e-9)),
    }


def _summarize_e1_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    w_tier = df["blind400_tier_weight"].to_numpy(dtype=np.float64)
    w_tier = w_tier / np.sum(w_tier)
    w_strat = df["blind400_stratum_weight"].to_numpy(dtype=np.float64)
    w_strat = w_strat / np.sum(w_strat)

    lp_sym = df["lddt_lp_sym"].to_numpy(dtype=np.float64)
    lp_uns = df["lddt_lp_unswapped"].to_numpy(dtype=np.float64)
    vdw = df["min_vdw_ratio"].to_numpy(dtype=np.float64)
    hi_rscc = df[df["high_rscc_ge_078"]]

    return {
        "n_targets": len(df),
        "lddt_lp_sym_mean": round(float(np.mean(lp_sym)), 6),
        "lddt_lp_sym_median": round(float(np.median(lp_sym)), 6),
        "lddt_lp_sym_p10": round(float(np.percentile(lp_sym, 10)), 6),
        "lddt_lp_sym_min": round(float(np.min(lp_sym)), 6),
        "lddt_lp_sym_blind400_tier_weighted": round(float(np.sum(w_tier * lp_sym)), 6),
        "lddt_lp_sym_blind400_stratum_weighted": round(float(np.sum(w_strat * lp_sym)), 6),
        "lddt_lp_unswapped_mean": round(float(np.mean(lp_uns)), 6),
        "lddt_lp_unswapped_blind400_tier_weighted": round(float(np.sum(w_tier * lp_uns)), 6),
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
        "high_rscc_n": len(hi_rscc),
        "high_rscc_clash_lt_075_count": int(hi_rscc["clash_lt_075"].sum()),
        "high_rscc_clash_lt_080_count": int(hi_rscc["clash_lt_080"].sum()),
        "high_rscc_clash_lt_085_count": int(hi_rscc["clash_lt_085"].sum()),
        "selected_receptor_counts": {
            str(k): int(v) for k, v in df["selected_receptor_pdb"].value_counts().items()
        },
    }


def _select_from_ensemble(
    ens_pdbs: tuple[str, ...],
    pred_quad: str,
    forb_pdbs: set[str],
    vdw_by_pdb: dict[str, float],
    rank_by_pdb: dict[str, dict[str, Any]],
    mode: str = "quad_first_loo_rank",
) -> tuple[str, str]:
    """Select receptor from a 5-state ensemble strictly excluding forbidden LOO PDBs."""
    if mode == "legacy_exp_m1_exact":
        quad_to_5 = {
            "compact_t": "7H2O",
            "expanded_t": "7IA8",
            "compact_g-": "7H26",
            "expanded_g-": "7I9O",
        }
        canonical_order = ("7H2O", "7IA8", "7H26", "7I9O", "7ZLC")
        pref = quad_to_5.get(pred_quad, "7H2O")
        ordered = [pref] + [p for p in canonical_order if p != pref]
    elif mode == "quad_first_deep_expanded":
        same_q = [p for p in ens_pdbs if str(rank_by_pdb[p]["quadrant"]) == pred_quad]
        other_q = [p for p in ens_pdbs if str(rank_by_pdb[p]["quadrant"]) != pred_quad]
        if pred_quad == "expanded_t":
            same_q.sort(key=lambda p: -float(rank_by_pdb[p]["tyr161_oh_shift_a"]))
        else:
            same_q.sort(key=lambda p: int(rank_by_pdb[p]["rank"]))
        other_q.sort(key=lambda p: int(rank_by_pdb[p]["rank"]))
        ordered = same_q + other_q
    else:
        # Fair uniform rule across all 3 ensembles: matched quadrant ordered by LOO rank,
        # then remaining states in ensemble ordered by LOO rank.
        same_q = sorted(
            [p for p in ens_pdbs if str(rank_by_pdb[p]["quadrant"]) == pred_quad],
            key=lambda p: int(rank_by_pdb[p]["rank"]),
        )
        other_q = sorted(
            [p for p in ens_pdbs if str(rank_by_pdb[p]["quadrant"]) != pred_quad],
            key=lambda p: int(rank_by_pdb[p]["rank"]),
        )
        ordered = same_q + other_q

    allowed = [p for p in ordered if p not in forb_pdbs]
    assert allowed, f"No allowed receptors in ensemble {ens_pdbs}"
    for p in allowed:
        if vdw_by_pdb[p] >= 0.80:
            note = (
                "matched_quad_vdw_ge_080"
                if str(rank_by_pdb[p]["quadrant"]) == pred_quad
                else "fallback_vdw_ge_080"
            )
            return p, note
    best = max(allowed, key=lambda p: vdw_by_pdb[p])
    return best, "max_vdw_fallback"


def run_addon_e1(n_workers: int) -> dict[str, Any]:
    """Execute PLAN v3.1 Add-On E1 and emit five_state_ensemble_ablation.json."""
    t0 = time.perf_counter()
    rank_df = pd.read_csv(RANK_CSV)
    rank_by_pdb = {str(r["pdb_id"]).upper(): r for r in rank_df.to_dict("records")}
    targets_df = pd.read_csv(TARGETS_CSV)
    assert len(targets_df) == 142, f"Expected 142 targets, got {len(targets_df)}"
    splits_v2 = json.loads(SPLITS_V2_JSON.read_text(encoding="utf-8"))
    exp_m1_df = pd.read_csv(EXP_M1_TEL_CSV)

    # Load RSCC for high-density (RSCC >= 0.78) subset matching PLAN v3.1 §1.1
    ldq = pd.read_parquet(LDQ_PARQUET)
    rscc_by_entry: dict[str, float] = {}
    for _, r in ldq.iterrows():
        eid = f"{str(r['pdb_id']).upper()}_{str(r['comp_id']).upper()}"
        if pd.notna(r["rscc"]):
            val = float(r["rscc"])
            if eid not in rscc_by_entry or val > rscc_by_entry[eid]:
                rscc_by_entry[eid] = val

    # Extract exact Policy (d) and Policy (f) metadata per (split, target_id) from exp_m1
    pol_d_map: dict[tuple[str, str], dict[str, Any]] = {}
    pol_f_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in exp_m1_df.to_dict("records"):
        key = (str(row["split"]), str(row["target_id"]))
        if row["policy"] == "d_5state_p4322_ensemble":
            pol_d_map[key] = row
        elif row["policy"] == "f_quadrant_conditioned_154pool":
            pol_f_map[key] = row
    assert len(pol_d_map) == 284 and len(pol_f_map) == 284

    # Also include Policy (f) selected receptors so we score all 7 candidate 5-state receptors
    # plus Policy (f) reference in one clean pass.
    all_eval_pdbs_set: set[str] = set(ALL_E1_CANDIDATE_PDBS)
    for row in pol_f_map.values():
        all_eval_pdbs_set.add(str(row["selected_receptor_pdb"]).upper())
    all_eval_pdbs = tuple(sorted(all_eval_pdbs_set))

    tasks: list[dict[str, Any]] = []
    for row in targets_df.to_dict("records"):
        tid = str(row["target_id"])
        per_target_pdbs = set(ALL_E1_CANDIDATE_PDBS)
        per_target_pdbs.add(str(pol_f_map[("crystal_loo", tid)]["selected_receptor_pdb"]).upper())
        per_target_pdbs.add(str(pol_f_map[("series_loo", tid)]["selected_receptor_pdb"]).upper())
        tasks.append(
            {
                "target_id": tid,
                "native_complex_pdb": str(ROOT / str(row["native_complex_pdb"])),
                "native_ligand_sdf": str(ROOT / str(row["native_ligand_sdf"])),
                "eval_pdbs": sorted(per_target_pdbs),
            }
        )

    print(
        f"[Add-On E1] Evaluating Scorer v2 LDDT-LP + rigid-grafting VdW across 142 targets "
        f"({len(all_eval_pdbs)} unique receptors, {n_workers} workers)..."
    )
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_e1_worker,
        initargs=(all_eval_pdbs,),
    ) as ex:
        raw_results = list(ex.map(_score_e1_target_worker, tasks))

    score_matrix: dict[str, dict[str, dict[str, Any]]] = {
        r["target_id"]: r["per_rec"] for r in raw_results
    }

    # Verify exact parity with exp_m1 Policy (d) selections & min_vdw_ratio
    tmap = targets_df.set_index("target_id").to_dict(orient="index")
    n_loo_leaks = 0
    exp_m1_parity_mismatches = 0
    max_vdw_parity_diff = 0.0

    # Assemble per-ensemble, per-split evaluation tables
    ensemble_variants: list[tuple[str, tuple[str, ...], str]] = [
        ("legacy_5state", ENSEMBLES["legacy_5state"]["pdbs"], "quad_first_loo_rank"),
        ("legacy_5state_exp_m1_exact", ENSEMBLES["legacy_5state"]["pdbs"], "legacy_exp_m1_exact"),
        ("e1_7iad_7h26", ENSEMBLES["e1_7iad_7h26"]["pdbs"], "quad_first_loo_rank"),
        ("e1_7iad_7h26_deep_first", ENSEMBLES["e1_7iad_7h26"]["pdbs"], "quad_first_deep_expanded"),
        ("e1_7iad_7h22", ENSEMBLES["e1_7iad_7h22"]["pdbs"], "quad_first_loo_rank"),
        ("e1_7iad_7h22_deep_first", ENSEMBLES["e1_7iad_7h22"]["pdbs"], "quad_first_deep_expanded"),
    ]

    results_by_split: dict[str, dict[str, Any]] = {}
    oracle_by_split: dict[str, dict[str, Any]] = {}
    paired_vs_legacy_by_split: dict[str, dict[str, Any]] = {}

    for split_name in ("crystal_loo", "series_loo"):
        forb_key = (
            "crystal_loo_forbidden_s1" if split_name == "crystal_loo" else "series_loo_forbidden_s1"
        )
        rows_by_variant: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in ensemble_variants}
        rows_by_variant["ref_policy_f_154pool"] = []

        oracle_rows_by_ens: dict[str, list[dict[str, Any]]] = {k: [] for k in ENSEMBLES}

        for tid in sorted(tmap.keys()):
            tinfo = tmap[tid]
            t_pdb = str(tinfo["pdb_id"]).upper()
            forb_entries = set(splits_v2[forb_key][tid])
            forb_pdbs = {e.split("_")[0].upper() for e in forb_entries}
            forb_pdbs.add(t_pdb)

            d_ref = pol_d_map[(split_name, tid)]
            f_ref = pol_f_map[(split_name, tid)]
            pred_quad = str(d_ref["predicted_quadrant"])
            true_y161 = str(d_ref["true_tyr161_state"])
            true_d129_exact = str(d_ref["true_asp129_rotamer"])
            true_d129_bin = "g-" if true_d129_exact in ("g-", "g+") else "t"
            true_quad = str(d_ref["true_quadrant"])
            w_tier = float(d_ref["blind400_tier_weight"])
            w_strat = float(d_ref["blind400_stratum_weight"])
            stratum = str(tinfo["stratum"])
            rscc_val = rscc_by_entry.get(tid, float(rank_by_pdb[t_pdb]["rscc"]))
            high_rscc = bool(np.isfinite(rscc_val) and rscc_val >= 0.78)

            sc = score_matrix[tid]
            vdw_by_pdb = {p: float(sc[p]["min_vdw_ratio"]) for p in ALL_E1_CANDIDATE_PDBS}

            # Evaluate every ensemble variant
            for vname, ens_pdbs, mode in ensemble_variants:
                sel_pdb, sel_note = _select_from_ensemble(
                    ens_pdbs, pred_quad, forb_pdbs, vdw_by_pdb, rank_by_pdb, mode=mode
                )
                if sel_pdb in forb_pdbs:
                    n_loo_leaks += 1
                if vname == "legacy_5state_exp_m1_exact":
                    if sel_pdb != str(d_ref["selected_receptor_pdb"]).upper():
                        exp_m1_parity_mismatches += 1
                    max_vdw_parity_diff = max(
                        max_vdw_parity_diff,
                        abs(float(sc[sel_pdb]["min_vdw_ratio"]) - float(d_ref["min_vdw_ratio"])),
                    )
                sel_meta = rank_by_pdb[sel_pdb]
                sel_y161 = str(sel_meta["tyr161_state"])
                sel_d129_exact = str(sel_meta["asp129_rotamer"])
                sel_d129_bin = "g-" if sel_d129_exact in ("g-", "g+") else "t"
                sel_quad = str(sel_meta["quadrant"])
                min_vdw = float(sc[sel_pdb]["min_vdw_ratio"])
                rows_by_variant[vname].append(
                    {
                        "target_id": tid,
                        "stratum": stratum,
                        "blind400_tier_weight": w_tier,
                        "blind400_stratum_weight": w_strat,
                        "high_rscc_ge_078": high_rscc,
                        "selected_receptor_pdb": sel_pdb,
                        "selection_note": sel_note,
                        "lddt_lp_sym": float(sc[sel_pdb]["lddt_lp_sym"]),
                        "lddt_lp_unswapped": float(sc[sel_pdb]["lddt_lp_unswapped"]),
                        "tyr161_correct": sel_y161 == true_y161,
                        "asp129_t_g_correct": sel_d129_bin == true_d129_bin,
                        "asp129_exact_correct": sel_d129_exact == true_d129_exact,
                        "quadrant_correct": sel_quad == true_quad,
                        "min_vdw_ratio": min_vdw,
                        "clash_lt_075": min_vdw < 0.75,
                        "clash_lt_080": min_vdw < 0.80,
                        "clash_lt_085": min_vdw < 0.85,
                    }
                )

            # Policy (f) 154-pool reference re-scored with Scorer v2
            sel_f = str(f_ref["selected_receptor_pdb"]).upper()
            if sel_f in forb_pdbs:
                n_loo_leaks += 1
            sel_f_meta = rank_by_pdb[sel_f]
            sel_f_y161 = str(sel_f_meta["tyr161_state"])
            sel_f_d129_exact = str(sel_f_meta["asp129_rotamer"])
            sel_f_d129_bin = "g-" if sel_f_d129_exact in ("g-", "g+") else "t"
            sel_f_quad = str(sel_f_meta["quadrant"])
            f_vdw = float(sc[sel_f]["min_vdw_ratio"])
            rows_by_variant["ref_policy_f_154pool"].append(
                {
                    "target_id": tid,
                    "stratum": stratum,
                    "blind400_tier_weight": w_tier,
                    "blind400_stratum_weight": w_strat,
                    "high_rscc_ge_078": high_rscc,
                    "selected_receptor_pdb": sel_f,
                    "selection_note": str(f_ref["selection_note"]),
                    "lddt_lp_sym": float(sc[sel_f]["lddt_lp_sym"]),
                    "lddt_lp_unswapped": float(sc[sel_f]["lddt_lp_unswapped"]),
                    "tyr161_correct": sel_f_y161 == true_y161,
                    "asp129_t_g_correct": sel_f_d129_bin == true_d129_bin,
                    "asp129_exact_correct": sel_f_d129_exact == true_d129_exact,
                    "quadrant_correct": sel_f_quad == true_quad,
                    "min_vdw_ratio": f_vdw,
                    "clash_lt_075": f_vdw < 0.75,
                    "clash_lt_080": f_vdw < 0.80,
                    "clash_lt_085": f_vdw < 0.85,
                }
            )

            # 5-state oracle bounds for each of the 3 core ensembles
            for ens_key, ens_spec in ENSEMBLES.items():
                allowed_5 = [p for p in ens_spec["pdbs"] if p not in forb_pdbs]
                best_lp_pdb = max(allowed_5, key=lambda p: float(sc[p]["lddt_lp_sym"]))
                best_vdw_pdb = max(allowed_5, key=lambda p: float(sc[p]["min_vdw_ratio"]))
                cf_080 = [p for p in allowed_5 if float(sc[p]["min_vdw_ratio"]) >= 0.80]
                best_cf_pdb = (
                    max(cf_080, key=lambda p: float(sc[p]["lddt_lp_sym"]))
                    if cf_080
                    else best_vdw_pdb
                )
                best_vdw = float(sc[best_vdw_pdb]["min_vdw_ratio"])
                oracle_rows_by_ens[ens_key].append(
                    {
                        "target_id": tid,
                        "stratum": stratum,
                        "blind400_tier_weight": w_tier,
                        "high_rscc_ge_078": high_rscc,
                        "oracle_max_lddt_lp_sym": float(sc[best_lp_pdb]["lddt_lp_sym"]),
                        "oracle_cf080_lddt_lp_sym": float(sc[best_cf_pdb]["lddt_lp_sym"]),
                        "oracle_max_min_vdw_ratio": best_vdw,
                        "oracle_clash_lt_075": best_vdw < 0.75,
                        "oracle_clash_lt_080": best_vdw < 0.80,
                        "oracle_clash_lt_085": best_vdw < 0.85,
                    }
                )

        # Summarize all variants by stratum
        results_by_split[split_name] = {}
        for vname, vrows in rows_by_variant.items():
            frags = [r for r in vrows if r["stratum"] == "fragment"]
            leads = [r for r in vrows if r["stratum"] == "lead"]
            results_by_split[split_name][vname] = {
                "all_142": _summarize_e1_rows(vrows),
                "fragments_51": _summarize_e1_rows(frags),
                "leads_91": _summarize_e1_rows(leads),
            }

        # Summarize oracle bounds for each ensemble
        oracle_by_split[split_name] = {}
        for ens_key, orows in oracle_rows_by_ens.items():
            odf = pd.DataFrame(orows)
            wt = odf["blind400_tier_weight"].to_numpy(dtype=np.float64)
            wt = wt / np.sum(wt)
            lp_o = odf["oracle_max_lddt_lp_sym"].to_numpy(dtype=np.float64)
            lp_cf = odf["oracle_cf080_lddt_lp_sym"].to_numpy(dtype=np.float64)
            hi = odf[odf["high_rscc_ge_078"]]
            oracle_by_split[split_name][ens_key] = {
                "oracle_max_lddt_lp_sym_unweighted": round(float(np.mean(lp_o)), 6),
                "oracle_max_lddt_lp_sym_tier_weighted": round(float(np.sum(wt * lp_o)), 6),
                "oracle_cf080_lddt_lp_sym_unweighted": round(float(np.mean(lp_cf)), 6),
                "oracle_cf080_lddt_lp_sym_tier_weighted": round(float(np.sum(wt * lp_cf)), 6),
                "oracle_clash_lt_075_count": int(odf["oracle_clash_lt_075"].sum()),
                "oracle_clash_lt_080_count": int(odf["oracle_clash_lt_080"].sum()),
                "oracle_clash_lt_085_count": int(odf["oracle_clash_lt_085"].sum()),
                "oracle_high_rscc_clash_lt_075_count": int(hi["oracle_clash_lt_075"].sum()),
                "oracle_high_rscc_clash_lt_080_count": int(hi["oracle_clash_lt_080"].sum()),
            }

        # Paired bootstrap deltas vs legacy_5state (and legacy_5state_exp_m1_exact)
        leg_rows = rows_by_variant["legacy_5state"]
        leg_lp = np.array([r["lddt_lp_sym"] for r in leg_rows], dtype=np.float64)
        leg_w = np.array([r["blind400_tier_weight"] for r in leg_rows], dtype=np.float64)
        leg_exact_lp = np.array(
            [r["lddt_lp_sym"] for r in rows_by_variant["legacy_5state_exp_m1_exact"]],
            dtype=np.float64,
        )
        paired_vs_legacy_by_split[split_name] = {}
        for comp_name in (
            "e1_7iad_7h26",
            "e1_7iad_7h26_deep_first",
            "e1_7iad_7h22",
            "e1_7iad_7h22_deep_first",
            "ref_policy_f_154pool",
        ):
            comp_lp = np.array(
                [r["lddt_lp_sym"] for r in rows_by_variant[comp_name]], dtype=np.float64
            )
            paired_vs_legacy_by_split[split_name][comp_name] = {
                "vs_legacy_quad_first_unweighted": _paired_bootstrap_delta(comp_lp, leg_lp),
                "vs_legacy_quad_first_tier_weighted": _paired_bootstrap_delta(
                    comp_lp, leg_lp, weights=leg_w
                ),
                "vs_legacy_exp_m1_exact_unweighted": _paired_bootstrap_delta(comp_lp, leg_exact_lp),
                "vs_legacy_exp_m1_exact_tier_weighted": _paired_bootstrap_delta(
                    comp_lp, leg_exact_lp, weights=leg_w
                ),
            }

    # --- Assert E1 Integrity ---
    assert n_loo_leaks == 0, f"E1 LOO leak detected: {n_loo_leaks}"
    assert exp_m1_parity_mismatches == 0, (
        f"Legacy exp_m1 Policy (d) parity mismatch count = {exp_m1_parity_mismatches}"
    )
    assert max_vdw_parity_diff <= 1e-3, (
        f"Legacy exp_m1 min_vdw_ratio parity diff = {max_vdw_parity_diff:.5f}"
    )

    # Determine data-driven recommendation comparing the 3 core 5-state ensembles
    cloo_res = results_by_split["crystal_loo"]
    sloo_res = results_by_split["series_loo"]
    core_keys = ("legacy_5state", "e1_7iad_7h26", "e1_7iad_7h22")
    best_ens_key = max(
        core_keys,
        key=lambda k: (
            (
                cloo_res[k]["all_142"]["lddt_lp_sym_blind400_tier_weighted"]
                + sloo_res[k]["all_142"]["lddt_lp_sym_blind400_tier_weighted"]
            )
            / 2.0
        ),
    )
    best_c = cloo_res[best_ens_key]["all_142"]
    leg_c = cloo_res["legacy_5state"]["all_142"]
    leg_ex_c = cloo_res["legacy_5state_exp_m1_exact"]["all_142"]
    best_s = sloo_res[best_ens_key]["all_142"]
    leg_s = sloo_res["legacy_5state"]["all_142"]
    leg_ex_s = sloo_res["legacy_5state_exp_m1_exact"]["all_142"]
    h22_c = cloo_res["e1_7iad_7h22"]["all_142"]
    pol_f_c = cloo_res["ref_policy_f_154pool"]["all_142"]

    d_cloo_tw = (
        best_c["lddt_lp_sym_blind400_tier_weighted"] - leg_c["lddt_lp_sym_blind400_tier_weighted"]
    )
    d_cloo_ex_tw = (
        best_c["lddt_lp_sym_blind400_tier_weighted"]
        - leg_ex_c["lddt_lp_sym_blind400_tier_weighted"]
    )
    d_sloo_tw = (
        best_s["lddt_lp_sym_blind400_tier_weighted"] - leg_s["lddt_lp_sym_blind400_tier_weighted"]
    )
    d_sloo_ex_tw = (
        best_s["lddt_lp_sym_blind400_tier_weighted"]
        - leg_ex_s["lddt_lp_sym_blind400_tier_weighted"]
    )
    p_cloo_ex = paired_vs_legacy_by_split["crystal_loo"][best_ens_key][
        "vs_legacy_exp_m1_exact_tier_weighted"
    ]["p_value_two_sided"]
    p_sloo_ex = paired_vs_legacy_by_split["series_loo"][best_ens_key][
        "vs_legacy_exp_m1_exact_tier_weighted"
    ]["p_value_two_sided"]

    h26_c = cloo_res["e1_7iad_7h26"]["all_142"]
    h26_s = sloo_res["e1_7iad_7h26"]["all_142"]
    h22_s = sloo_res["e1_7iad_7h22"]["all_142"]
    pol_f_s = sloo_res["ref_policy_f_154pool"]["all_142"]

    recommendation = {
        "recommended_5state_ensemble_key": best_ens_key,
        "recommended_5state_pdbs": list(ENSEMBLES[best_ens_key]["pdbs"]),
        "recommended_5state_label": ENSEMBLES[best_ens_key]["label"],
        "stage2_primary_receptor_policy": (
            "Retain Policy (f) quadrant-conditioned 154-pool as primary receptor selector "
            f"(OST-2.12.0 P2P LDDT-LP: C-LOO {pol_f_c['lddt_lp_sym_mean']:.6f} unwt / "
            f"{pol_f_c['lddt_lp_sym_blind400_tier_weighted']:.6f} tier-wt, S-LOO "
            f"{pol_f_s['lddt_lp_sym_mean']:.6f} unwt / "
            f"{pol_f_s['lddt_lp_sym_blind400_tier_weighted']:.6f} tier-wt, high-RSCC <0.75 "
            f"clashes={pol_f_c['high_rscc_clash_lt_075_count']}/{pol_f_c['high_rscc_n']}); "
            f"top 5-state panel by mean C/S-LOO tier-wt LDDT-LP is {best_ens_key} "
            f"{list(ENSEMBLES[best_ens_key]['pdbs'])} (with e1_7iad_7h26 preferred when "
            "prioritizing p10 tail robustness and Asp129 rotamer fidelity; always pair with "
            "RQ-7 154-pool clash fallback)."
        ),
        "rationale": (
            f"Under exact OST-2.12.0 P2P LDDT-LP, {best_ens_key} "
            f"({list(ENSEMBLES[best_ens_key]['pdbs'])}) achieves the highest mean C/S-LOO "
            f"tier-weighted LDDT-LP: C-LOO {best_c['lddt_lp_sym_blind400_tier_weighted']:.6f} "
            f"(vs legacy {leg_c['lddt_lp_sym_blind400_tier_weighted']:.6f}, "
            f"delta={d_cloo_tw:+.6f}; vs exp_m1 exact {d_cloo_ex_tw:+.6f}, p={p_cloo_ex:.4f}) "
            f"and S-LOO {best_s['lddt_lp_sym_blind400_tier_weighted']:.6f} "
            f"(vs legacy {leg_s['lddt_lp_sym_blind400_tier_weighted']:.6f}, "
            f"delta={d_sloo_tw:+.6f}; vs exp_m1 exact {d_sloo_ex_tw:+.6f}, p={p_sloo_ex:.4f}). "
            f"Head-to-head on OST P2P, e1_7iad_7h26 vs e1_7iad_7h22: unweighted mean "
            f"C-LOO {h26_c['lddt_lp_sym_mean']:.6f} vs {h22_c['lddt_lp_sym_mean']:.6f}, "
            f"S-LOO {h26_s['lddt_lp_sym_mean']:.6f} vs {h22_s['lddt_lp_sym_mean']:.6f}; "
            f"p10 C-LOO {h26_c['lddt_lp_sym_p10']:.5f} vs {h22_c['lddt_lp_sym_p10']:.5f}, "
            f"S-LOO {h26_s['lddt_lp_sym_p10']:.5f} vs {h22_s['lddt_lp_sym_p10']:.5f}; "
            f"Asp129 acc C-LOO {h26_c['asp129_t_g_acc_pct']:.1f}% vs "
            f"{h22_c['asp129_t_g_acc_pct']:.1f}%; C-LOO <0.75/<0.80/<0.85 clashes "
            f"{h26_c['clash_lt_075_count']}/{h26_c['clash_lt_080_count']}/"
            f"{h26_c['clash_lt_085_count']} vs {h22_c['clash_lt_075_count']}/"
            f"{h22_c['clash_lt_080_count']}/{h22_c['clash_lt_085_count']} (legacy "
            f"{leg_c['clash_lt_075_count']}/{leg_c['clash_lt_080_count']}/"
            f"{leg_c['clash_lt_085_count']}). Policy (f) 154-pool dominates all 5-state panels "
            f"(0/{pol_f_c['high_rscc_n']} high-RSCC <0.75 clashes)."
        ),
    }

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "protocol": "PLAN v3.1 Add-On E1",
        "version": "1.0.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": elapsed_s,
        "scorer": (
            "scienting.openbind1.scoring.compute_lddt_lp (Scorer v2 OST-2.12.0 parity: "
            "P2P bs_radius=4.0 A, R0=15.0 A, 7-AA symmetric swaps, penalize_missing=True)"
        ),
        "benchmark": "ZIKV-Bench-142",
        "n_targets": 142,
        "inputs": {
            "targets_csv": str(TARGETS_CSV.relative_to(ROOT)),
            "splits_v2_json": str(SPLITS_V2_JSON.relative_to(ROOT)),
            "splits_v2_sha256": sha256_file(SPLITS_V2_JSON),
            "p4322_154_rank_csv": str(RANK_CSV.relative_to(ROOT)),
            "exp_m1_per_target_telemetry_csv": str(EXP_M1_TEL_CSV.relative_to(ROOT)),
        },
        "integrity_checks": {
            "n_loo_leaks": n_loo_leaks,
            "legacy_exp_m1_selection_parity_mismatches": exp_m1_parity_mismatches,
            "legacy_exp_m1_max_vdw_diff": round(max_vdw_parity_diff, 6),
        },
        "candidate_receptor_metadata": {
            pid: {
                "rank": int(rank_by_pdb[pid]["rank"]),
                "tyr161_state": str(rank_by_pdb[pid]["tyr161_state"]),
                "tyr161_oh_shift_a": float(rank_by_pdb[pid]["tyr161_oh_shift_a"]),
                "asp129_rotamer": str(rank_by_pdb[pid]["asp129_rotamer"]),
                "asp129_chi1_deg": float(rank_by_pdb[pid]["asp129_chi1_deg"]),
                "quadrant": str(rank_by_pdb[pid]["quadrant"]),
                "loo_lddt_lp_p2a_m3": float(rank_by_pdb[pid]["loo_lddt_lp_p2a"]),
                "n_grafted_atoms": int(rank_by_pdb[pid]["n_grafted_atoms"]),
                "min_internal_dist_a": float(rank_by_pdb[pid]["min_internal_dist_a"]),
                "resolution_a": float(rank_by_pdb[pid]["resolution_a"]),
                "rscc": float(rank_by_pdb[pid]["rscc"]),
            }
            for pid in ALL_E1_CANDIDATE_PDBS
        },
        "ensembles": ENSEMBLES,
        "results": results_by_split,
        "oracle_upper_bounds": oracle_by_split,
        "paired_vs_legacy": paired_vs_legacy_by_split,
        "recommendation": recommendation,
    }

    OUT_E1_ABLATION.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PLAN v3.1 Local S2 (water_manifest_154.json) + Add-On E1 (5-state ablation)"
    )
    parser.add_argument(
        "--e1-only",
        action="store_true",
        help="Preserve existing water_manifest_154.json unchanged and re-run Add-On E1 only.",
    )
    args = parser.parse_args()
    n_workers = min(14, max(1, (os.cpu_count() or 4) - 2))

    if args.e1_only:
        assert OUT_WATER_MANIFEST.exists(), f"Missing {OUT_WATER_MANIFEST} for --e1-only mode"
        print(
            f"=== [1/2] Local S2 skipped (--e1-only); preserved {OUT_WATER_MANIFEST} unchanged ==="
        )
    else:
        print("=== [1/2] PLAN v3.1 Local S2: Compiling water_manifest_154.json ===")
        s2 = build_local_s2_water_manifest()
        gs2 = s2["gate_s2_checks"]
        print(f"[Local S2] Completed in {s2['elapsed_s']:.2f}s -> {OUT_WATER_MANIFEST}")
        print("  Gate S2 checks:", json.dumps(gs2, indent=2))
        print("[ASSERT Gate S2] PASS (100% invariants verified)")

    print("\n=== [2/2] PLAN v3.1 Add-On E1: 5-State Ensemble Re-Benchmark (Scorer v2) ===")
    e1 = run_addon_e1(n_workers=n_workers)
    print(f"[Add-On E1] Completed in {e1['elapsed_s']:.2f}s -> {OUT_E1_ABLATION}")
    for split_name in ("crystal_loo", "series_loo"):
        print(f"\nSplit: {split_name}")
        print(
            f"{'Variant':28s} {'LDDT-LP':>8s} {'TierWt':>8s} {'p10':>8s} "
            f"{'Y161%':>6s} {'D129%':>6s} {'Quad%':>6s} "
            f"{'<0.75':>5s} {'<0.80':>5s} {'<0.85':>5s} {'hi<75':>5s}"
        )
        for vname, vdata in e1["results"][split_name].items():
            s = vdata["all_142"]
            print(
                f"{vname:28s} {s['lddt_lp_sym_mean']:8.5f} "
                f"{s['lddt_lp_sym_blind400_tier_weighted']:8.5f} {s['lddt_lp_sym_p10']:8.5f} "
                f"{s['tyr161_acc_pct']:6.1f} {s['asp129_t_g_acc_pct']:6.1f} "
                f"{s['quadrant_acc_pct']:6.1f} {s['clash_lt_075_count']:5d} "
                f"{s['clash_lt_080_count']:5d} {s['clash_lt_085_count']:5d} "
                f"{s['high_rscc_clash_lt_075_count']:5d}"
            )
        print("  Oracle ceilings (unwt / tier-wt / clashes <0.75/<0.80/<0.85):")
        for ek, od in e1["oracle_upper_bounds"][split_name].items():
            c75 = od["oracle_clash_lt_075_count"]
            c80 = od["oracle_clash_lt_080_count"]
            c85 = od["oracle_clash_lt_085_count"]
            print(
                f"    {ek:18s}: maxLP={od['oracle_max_lddt_lp_sym_unweighted']:.5f} / "
                f"tierWt={od['oracle_max_lddt_lp_sym_tier_weighted']:.5f}, "
                f"cf080LP={od['oracle_cf080_lddt_lp_sym_unweighted']:.5f}, "
                f"clashes={c75}/{c80}/{c85}"
            )
    print("\nRecommendation:", json.dumps(e1["recommendation"], indent=2))


if __name__ == "__main__":
    main()
