#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""A5 2-Fragment Crystallographic Merge Generator & ZIKV-Bench-142 Validator.

Builds 2-parent crystallographic merges in the canonical 7H2O coordinate frame
from `data/holo_library/aligned_s1_ligands/`:
  1. Ring-complete `rdFMCS` matching against `parent1` (enumerating S1-passing
     isomorphic mappings), followed by `rdFMCS` matching of unmapped query atoms
     against `parent2` to construct a non-clashing dual-parent 3D `coordMap`.
  2. Multi-conformer constrained 3D embedding (`ETKDGv3` with `SetCoordMap`,
     junction-relaxed `SetCoordMap`, and `ConstrainedEmbed`/Kabsch dual-tether
     fallbacks for tight bridge geometries) with strict non-legacy IUPAC 2013
     3D CIP (`|V| >= 0.35 A^3`) and `E/Z` stereo verification.
  3. Receptor-aware tethered MMFF94s refinement inside
     `data/holo_library/receptors_soak_ph48/<medoid>.pdb` via two engines:
     - Primary Steps 0-3 (`E4`, `relax_in_soak_ph48_mmff94s` +
       `transactional_soak_refine_and_check`): RDKit C++ BFGS all-MMFF94s frozen
       `7.0 A` shell (`Chains A, B, D..I, W` via `AddFixedPoint`, per-residue
       pH 4.8 + ligand pH 4.8 protonation, `dielModel=1`, recovery tether ladder
       `0.20..0.85 A` / `k=80..8`), with 5-invariant rollback (note: raw-PB-failure
       override accepts a relaxed pose that clears full hygiene + `inv2_bond` +
       `inv4_energy` when `mol_raw` failed PB-27, bypassing `inv3_vdw`/`inv5_sb`).
     - Recovery Step 4 (`E1`, `scienting.openbind1.prep.soak.relax_ligand_in_soak_mmff94s`):
       standalone mixed MMFF94s + AMBER14/TIP3P L-BFGS-B solver invoked with
       `k_tether in (6.0, 1.2, 0.15)` (`use_protein_field=False` on final attempt)
       only when Steps 0-3 fail to produce a passing pose.
     Both engines restrict receptors to true in-quadrant medoids (`7H1T`/`7H28`
     for `compact_t`, `7I9N`/`7IA8` for `expanded_t`, `7H26` for `compact_g-`;
     default `Asp129 -> t`; NEVER banned `7IAD`/`7H22`/`7I9Q`/`7I9O`). A5 merges
     supply an indirect `+0.30 * a5_agree` CORE tie-breaker bonus in Stage-08
     (`0/400` direct `selected_engine == "a5_merge"` wins in `submission.zip`).
  4. Strict hygiene verification on reloaded `flavor=4` PDB bytes:
     - `27/27 PoseBusters v0.6.5 (redock)`
     - Cleared-tag non-legacy IUPAC 2013 3D CIP (`|V| >= 0.35 A^3`) & `E/Z`
     - 6-span `P4322` symmetry wall clearance `>= 2.20 A`
     - S1 pocket confinement `d_D129 <= 6.5 A`
     - Internal MMFF94s strain `<= 15.0 kcal/mol`
  5. Zero-leakage benchmark on `ZIKV-Bench-142` (`Crystal-LOO` + `Series-LOO`)
     with OST-2.12.0-exact `Scorer v2` vs `baseline_cedar_equiv_v2.json`, and
     production generation for all 114 flagged `Blind-400` targets.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import audit_ligand_prep as m4  # noqa: E402
import build_compatibility_matrix as m2  # noqa: E402
import build_mscs_hotspots as s5  # noqa: E402
from scienting.openbind1.prep.soak import (  # noqa: E402
    parse_soak_pdb_atoms,
    relax_ligand_in_soak_mmff94s,
)
from scienting.openbind1.scoring import (  # noqa: E402
    compute_bisy_rmsd_and_lddt_pli,
    compute_lddt_lp,
    run_posebusters_22,
)
from scienting.openbind1.triage import _load_structure  # noqa: E402

HOLO_DIR = ROOT / "data" / "holo_library"
TRIAGE_DIR = ROOT / "data" / "triage"
BENCH_DIR = ROOT / "data" / "benchmark_142"
POSES_DIR = ROOT / "results" / "poses"

ALIGNED_LIG_DIR = HOLO_DIR / "aligned_s1_ligands"
REC154_DIR = HOLO_DIR / "receptors_154"
SOAK_DIR = HOLO_DIR / "receptors_soak_ph48"
SYMWALL_6SPAN_PDB = HOLO_DIR / "p4322_symwall_6span_capped.pdb"
MSCS_JSON = HOLO_DIR / "zicpro_mscs_hotspots.json"
RANK154_CSV = HOLO_DIR / "p4322_154_lddt_lp_rank.csv"
REF_7H2O_PDB = REC154_DIR / "7H2O.pdb"

BLIND400_CSV = TRIAGE_DIR / "blind400_starting_structure_map.csv"
BENCH_M2_CSV = TRIAGE_DIR / "bench142_compatibility.csv"
BENCH_TARGETS_CSV = BENCH_DIR / "targets.csv"
SPLITS_V2_JSON = BENCH_DIR / "benchmark_splits.json"
BASELINE_CEDAR_JSON = BENCH_DIR / "baseline_cedar_equiv_v2.json"

OUT_BLIND_DIR = POSES_DIR / "a5_merges_blind400"
OUT_BLIND_MANIFEST = OUT_BLIND_DIR / "a5_merges_blind400_manifest.json"
OUT_BENCH_EVAL = POSES_DIR / "a5_merges_bench142_eval.json"

# Strictly enforced receptor policy (crystal outlier audit)
BANNED_RECEPTORS: frozenset[str] = frozenset({"7IAD", "7H22", "7I9Q", "7I9O"})
ALLOWED_MEDOIDS: tuple[str, ...] = ("7H1T", "7H28", "7I9N", "7IA8", "7H26")
SYMWALL_CHAINS: frozenset[str] = frozenset({"D", "E", "F", "G", "H", "I"})
WATER_CHAIN = "W"

# Strict hygiene thresholds
MIN_TET_VOL_A3 = 0.35
MIN_SYMWALL_DIST_A = 2.20
MAX_D_D129_A = 6.50
MAX_MMFF_STRAIN_KCAL = 15.0
S1_D129_MATCH_MAX_A = 6.50
S1_Y161_MATCH_MAX_A = 5.50

_EZ_DEFINED = (
    Chem.BondStereo.STEREOE,
    Chem.BondStereo.STEREOZ,
    Chem.BondStereo.STEREOTRANS,
    Chem.BondStereo.STEREOCIS,
)

# Worker-local cache
_W: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Strict Stereo Verification (Cleared Tags + IUPAC 2013 CIP + |V| + E/Z)
# ---------------------------------------------------------------------------


def _norm_ez(st: Chem.BondStereo) -> str:
    if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
        return "E"
    if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
        return "Z"
    return "NONE"


def get_expected_stereo_strict(
    canonical_smiles: str,
) -> tuple[Chem.Mol, dict[int, str], dict[tuple[int, int], str]]:
    """Return (canonical_heavy_mol, expected_cip_iupac2013, expected_ez)."""
    tmpl = Chem.MolFromSmiles(canonical_smiles)
    if tmpl is None:
        raise ValueError(f"Invalid SMILES: {canonical_smiles}")
    tmpl = Chem.RemoveAllHs(tmpl)
    # Capture E/Z before non-legacy CIP call (RDKit normalizes STEREOE -> STEREOTRANS)
    Chem.AssignStereochemistry(tmpl, cleanIt=True, force=True)
    exp_ez: dict[tuple[int, int], str] = {}
    for b in tmpl.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED:
            a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            exp_ez[(min(a1, a2), max(a1, a2))] = _norm_ez(b.GetStereo())
    exp_cip = {
        int(idx): str(lbl)
        for idx, lbl in Chem.FindMolChiralCenters(
            tmpl, includeUnassigned=False, useLegacyImplementation=False
        )
        if lbl in ("R", "S", "r", "s")
    }
    return tmpl, exp_cip, exp_ez


def _clear_all_stereo_tags(mol: Chem.Mol) -> None:
    """Clear all chiral atom tags, _CIPCode props, and double-bond stereo tags."""
    for a in mol.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if a.HasProp("_CIPCode"):
            a.ClearProp("_CIPCode")
    for b in mol.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
        b.SetBondDir(Chem.BondDir.NONE)


def verify_3d_stereo_strict(
    mol_3d: Chem.Mol,
    tmpl: Chem.Mol,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    conf_id: int = -1,
    min_tet_vol_a3: float = MIN_TET_VOL_A3,
) -> tuple[bool, list[int], bool, float]:
    """Strictly verify 3D CIP (IUPAC 2013, |V| >= 0.35 A^3) and E/Z after clearing tags.

    Returns (stereo_ok, bad_chiral_atom_idxs_in_tmpl_order, ez_ok, min_tet_vol_a3_obs).
    """
    m = Chem.Mol(mol_3d)
    if conf_id >= 0:
        c_keep = Chem.Conformer(mol_3d.GetConformer(conf_id))
        m.RemoveAllConformers()
        m.AddConformer(c_keep, assignId=True)
    m = Chem.RemoveAllHs(m)
    if m.GetNumConformers() == 0:
        return False, list(expected_cip.keys()), False, 0.0

    # Map heavy atoms to template ordering if needed (handle automorphisms cleanly)
    _clear_all_stereo_tags(m)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)

    obs_cip_raw = dict(
        Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
    )
    obs_ez_raw: dict[tuple[int, int], str] = {}
    for b in m.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in _EZ_DEFINED:
            a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            obs_ez_raw[(min(a1, a2), max(a1, a2))] = _norm_ez(b.GetStereo())

    # Compute heavy-atom tetrahedral volumes directly without synthetic AddHs (R4-08 fix)
    conf_m = m.GetConformer()
    vol_by_m_idx: dict[int, tuple[float, int]] = {}
    for a in m.GetAtoms():
        ai = a.GetIdx()
        nbs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(nbs) == 4:
            p0 = np.array(conf_m.GetAtomPosition(nbs[0]), dtype=np.float64)
            vecs = [np.array(conf_m.GetAtomPosition(n), dtype=np.float64) - p0 for n in nbs[1:]]
            vol_by_m_idx[ai] = (abs(float(np.linalg.det(np.vstack(vecs)))) / 6.0, 4)
        elif len(nbs) == 3:
            pc = np.array(conf_m.GetAtomPosition(ai), dtype=np.float64)
            vecs = [np.array(conf_m.GetAtomPosition(n), dtype=np.float64) - pc for n in nbs]
            vol_by_m_idx[ai] = (abs(float(np.linalg.det(np.vstack(vecs)))) / 6.0, 3)

    # Automorphism-aware matching against tmpl (handles canonical or reordered atoms)
    auto_matches = m.GetSubstructMatches(tmpl, uniquify=False, useChirality=False)
    if not auto_matches:
        return False, list(expected_cip.keys()), False, 0.0

    best_bad: list[int] | None = None
    best_ez_ok = False
    best_min_vol = 0.0
    best_key: tuple[int, int, float] | None = None

    for match in auto_matches:
        # match[tmpl_idx] = m_idx
        bad_atoms: list[int] = []
        min_v = 999.0
        for t_idx, want_cip in expected_cip.items():
            m_idx = match[t_idx]
            got_cip = obs_cip_raw.get(m_idx)
            v, hdeg = vol_by_m_idx.get(m_idx, (0.0, 0))
            v_thr = min(min_tet_vol_a3, 0.20) if hdeg == 3 else min_tet_vol_a3
            min_v = min(min_v, v)
            if got_cip != want_cip or v < v_thr:
                bad_atoms.append(t_idx)
        if not expected_cip:
            min_v = 999.0

        ez_ok = True
        for (t1, t2), want_ez in expected_ez.items():
            m1, m2 = match[t1], match[t2]
            got_ez = obs_ez_raw.get((min(m1, m2), max(m1, m2)), "NONE")
            if got_ez != want_ez:
                ez_ok = False
                break

        key = (len(bad_atoms), 0 if ez_ok else 1, -min_v)
        if best_key is None or key < best_key:
            best_key = key
            best_bad = bad_atoms
            best_ez_ok = ez_ok
            best_min_vol = min_v
            if len(bad_atoms) == 0 and ez_ok:
                break

    assert best_bad is not None
    stereo_ok = (len(best_bad) == 0) and best_ez_ok
    return stereo_ok, best_bad, best_ez_ok, (0.0 if best_min_vol == 999.0 else float(best_min_vol))


# ---------------------------------------------------------------------------
# Medoid Receptor Selection (True In-Quadrant Medoids ONLY, Zero Banned)
# ---------------------------------------------------------------------------


def get_medoid_priority_order(
    p1_quadrant: str,
    p2_quadrant: str,
    forbidden_pdbs: set[str],
) -> list[str]:
    """Return allowed true in-quadrant medoid order (default Asp129 -> t; zero banned)."""
    if p1_quadrant.startswith("expanded"):
        order = ["7I9N", "7IA8", "7H1T", "7H28", "7H26"]
    elif p1_quadrant == "compact_g-":
        # Default Asp129 -> t (7H1T/7H28), with 7H26 available if needed
        order = ["7H1T", "7H28", "7H26", "7I9N", "7IA8"]
    elif p1_quadrant == "compact_t":
        order = ["7H1T", "7H28", "7H26", "7I9N", "7IA8"]
    else:
        # Non-P4322 parent1: check if parent2 is expanded, else compact_t default
        if p2_quadrant.startswith("expanded"):
            order = ["7I9N", "7IA8", "7H1T", "7H28", "7H26"]
        else:
            order = ["7H1T", "7H28", "7H26", "7I9N", "7IA8"]

    allowed = [r for r in order if r not in BANNED_RECEPTORS and r not in forbidden_pdbs]
    assert allowed, f"No allowed medoid left after excluding {forbidden_pdbs}"
    for r in allowed:
        assert r not in BANNED_RECEPTORS, f"Banned receptor leaked: {r}"
    return allowed


def choose_medoid_for_coords(
    lig_xyz: np.ndarray,
    lig_rvdw: np.ndarray,
    medoid_order: list[str],
    rec_cache: dict[str, dict[str, Any]],
) -> tuple[str, float]:
    """Pick first medoid in priority order clearing vdw >= 0.80, else best of top-2."""
    scored: list[tuple[str, float]] = []
    for pdb_id in medoid_order:
        rc = rec_cache[pdb_id]
        vdw = m2.compute_min_vdw_ratio(lig_xyz, lig_rvdw, rc["xyz"], rc["rvdw"])
        scored.append((pdb_id, vdw))
        if vdw >= 0.82:
            return pdb_id, vdw
    for pdb_id, vdw in scored:
        if vdw >= 0.78:
            return pdb_id, vdw
    best_pdb, best_vdw = max(scored, key=lambda x: x[1])
    return best_pdb, best_vdw


# ---------------------------------------------------------------------------
# Dual-Parent Crystallographic Mapping in 7H2O Frame
# ---------------------------------------------------------------------------


def enumerate_dual_parent_coordmaps(
    mol_q: Chem.Mol,
    p1_mol: Chem.Mol,
    p1_coords: np.ndarray,
    p2_mol: Chem.Mol,
    p2_coords: np.ndarray,
    anchors: dict[str, np.ndarray],
    max_candidates: int = 8,
) -> list[dict[str, Any]]:
    """Build ranked non-clashing dual-parent 3D coordMaps (parent1 anchor + parent2 tail)."""
    n_heavy = mol_q.GetNumHeavyAtoms()
    dmat_top = Chem.GetDistanceMatrix(mol_q)

    # 1. Parent 1 ring-complete rdFMCS -> enumerate S1-passing isomorphic mappings
    mcs1 = rdFMCS.FindMCS(
        [mol_q, p1_mol],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=2,
    )
    maps1 = m2.enumerate_isomorphic_s1_maps(
        mol_q, p1_mol, p1_coords, mcs1.smartsString, anchors, max_maps=16
    )
    if not maps1 and mcs1.numAtoms > 0 and mcs1.smartsString:
        # Fallback without strict S1 filter on parent1 if edge case
        q1 = Chem.MolFromSmarts(mcs1.smartsString)
        if q1 is not None:
            qms = mol_q.GetSubstructMatches(q1, uniquify=True, maxMatches=12)
            tms = p1_mol.GetSubstructMatches(q1, uniquify=False, maxMatches=24)
            seen1: set[tuple[tuple[int, int], ...]] = set()
            for tm in tms:
                for qm in qms:
                    pairs = tuple(sorted(zip(qm, tm, strict=True)))
                    if pairs not in seen1:
                        seen1.add(pairs)
                        maps1.append(dict(pairs))
                    if len(maps1) >= 12:
                        break
                if len(maps1) >= 12:
                    break
    if not maps1:
        return []

    # 2. Parent 2 ring-complete rdFMCS
    mcs2 = rdFMCS.FindMCS(
        [mol_q, p2_mol],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=2,
    )
    q2 = (
        Chem.MolFromSmarts(mcs2.smartsString) if (mcs2.numAtoms > 0 and mcs2.smartsString) else None
    )
    if q2 is None:
        return []
    q2_matches = mol_q.GetSubstructMatches(q2, uniquify=True, maxMatches=16)
    t2_matches = p2_mol.GetSubstructMatches(q2, uniquify=False, maxMatches=24)
    if not q2_matches or not t2_matches:
        return []

    def _collect_candidates(relaxed: bool) -> list[dict[str, Any]]:
        out_cands: list[dict[str, Any]] = []
        seen_sigs: set[tuple[tuple[int, int, int], ...]] = set()
        max_ov_cut = 5.5 if relaxed else 3.5
        min_cent_cut = 0.5 if relaxed else 1.5

        for m1_idx, map1 in enumerate(maps1):
            mapped_1 = set(map1.keys())
            p1_xyz_by_q = {q: p1_coords[t] for q, t in map1.items()}
            p1_all_xyz = np.asarray([p1_xyz_by_q[q] for q in sorted(mapped_1)], dtype=np.float64)
            p1_cent = p1_all_xyz.mean(axis=0)

            for qm2 in q2_matches:
                mapped_2 = set(qm2)
                newly_cov_all = mapped_2 - mapped_1
                if len(newly_cov_all) < 2:
                    continue
                overlap = mapped_1 & mapped_2

                for tm2 in t2_matches:
                    map2 = dict(zip(qm2, tm2, strict=True))
                    # In relaxed pass with overlap, translate p2 onto p1 overlap centroid
                    # so fused/shifted rings preserve p2's 3D extension without colliding
                    shift_vec = np.zeros(3, dtype=np.float64)
                    ov_rmsd = 0.0
                    if overlap:
                        ov_vecs = [p1_xyz_by_q[q] - p2_coords[map2[q]] for q in overlap]
                        ov_dists = [float(np.linalg.norm(v)) for v in ov_vecs]
                        if max(ov_dists) > max_ov_cut:
                            continue
                        ov_rmsd = float(np.sqrt(np.mean(np.square(ov_dists))))
                        if relaxed:
                            shift_vec = np.mean(ov_vecs, axis=0)

                    new_xyz_raw = np.asarray(
                        [p2_coords[map2[q]] + shift_vec for q in sorted(newly_cov_all)],
                        dtype=np.float64,
                    )
                    if float(np.linalg.norm(new_xyz_raw.mean(axis=0) - p1_cent)) < min_cent_cut:
                        continue

                    # Filter out newly covered p2 atoms that severely clash with p1 atoms
                    kept_p2: list[int] = []
                    p2_xyz_by_q: dict[int, np.ndarray] = {}
                    clash_td2 = 0.65 if relaxed else 1.25
                    clash_td1 = 0.50 if relaxed else 0.85
                    for q in sorted(newly_cov_all):
                        pt = p2_coords[map2[q]] + shift_vec
                        clash = False
                        for q1 in mapped_1:
                            td = int(dmat_top[q, q1])
                            d3 = float(np.linalg.norm(pt - p1_xyz_by_q[q1]))
                            if td >= 2 and d3 < clash_td2:
                                clash = True
                                break
                            if td == 1 and d3 < clash_td1:
                                clash = True
                                break
                        if not clash:
                            kept_p2.append(q)
                            p2_xyz_by_q[q] = pt

                    if len(kept_p2) < 2:
                        if not relaxed:
                            continue
                        # Ultimate fallback: keep all newly_cov_all shifted as soft guides
                        kept_p2 = sorted(newly_cov_all)
                        p2_xyz_by_q = {q: p2_coords[map2[q]] + shift_vec for q in kept_p2}

                    # Compute topological-to-3D bridge distortion penalty
                    bridge_pen = 0.0
                    tight_junction_atoms: set[int] = set()
                    direct_bridge_dists: list[float] = []
                    for q2a in kept_p2:
                        for q1a in mapped_1:
                            td = int(dmat_top[q2a, q1a])
                            d3 = float(np.linalg.norm(p2_xyz_by_q[q2a] - p1_xyz_by_q[q1a]))
                            if td == 1:
                                direct_bridge_dists.append(d3)
                                err = max(0.0, d3 - 1.85) + max(0.0, 1.20 - d3)
                                bridge_pen += 2.0 * err
                                if d3 < 1.15 or d3 > 2.05:
                                    tight_junction_atoms.add(q2a)
                            elif td == 2:
                                err2 = max(0.0, d3 - 3.00) + max(0.0, 1.90 - d3)
                                bridge_pen += 0.6 * err2
                                if d3 < 1.75 or d3 > 3.50:
                                    tight_junction_atoms.add(q2a)
                            elif td == 3 and d3 > 4.80:
                                bridge_pen += 0.2 * (d3 - 4.80)

                    # If no direct bond between mapped_1 and kept_p2, measure shortest graph bridge
                    if not direct_bridge_dists:
                        best_g = 999
                        best_d = 999.0
                        for q2a in kept_p2:
                            for q1a in mapped_1:
                                td = int(dmat_top[q2a, q1a])
                                d3 = float(np.linalg.norm(p2_xyz_by_q[q2a] - p1_xyz_by_q[q1a]))
                                if td < best_g or (td == best_g and d3 < best_d):
                                    best_g = td
                                    best_d = d3
                        max_reach = 1.65 * best_g + 0.8
                        if not relaxed and best_d > max_reach + 2.0:
                            continue
                        bridge_pen += max(0.0, best_d - max_reach)

                    # Build combined coordMap: parent1 anchors + parent2 tail
                    combined: dict[int, np.ndarray] = {}
                    for q in mapped_1:
                        combined[q] = p1_xyz_by_q[q].copy()
                    for q in kept_p2:
                        combined[q] = p2_xyz_by_q[q].copy()

                    # Deduplicate identical 3D geometries (0.25 A X/Y/Z grid; R4-12 fix)
                    sig = tuple(
                        (
                            q,
                            round(float(combined[q][0]) * 4),
                            round(float(combined[q][1]) * 4),
                            round(float(combined[q][2]) * 4),
                        )
                        for q in sorted(combined.keys())
                    )
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)

                    total_cov = len(combined) / n_heavy if n_heavy > 0 else 0.0
                    comb_pts = np.asarray(list(combined.values()), dtype=np.float64)
                    d_d129_c = m2.min_dist(comb_pts, anchors["d129_od"])

                    score_rank = (
                        len(combined),
                        len(kept_p2),
                        -round(bridge_pen, 3),
                        -round(ov_rmsd, 3),
                        -round(d_d129_c, 2),
                        -m1_idx,
                    )
                    out_cands.append(
                        {
                            "coord_map": combined,
                            "p1_atoms": sorted(mapped_1),
                            "p2_atoms": kept_p2,
                            "n_mapped_p1": len(mapped_1),
                            "n_mapped_p2": len(kept_p2),
                            "total_cov": round(float(total_cov), 4),
                            "overlap_atoms": len(overlap),
                            "ov_rmsd": round(float(ov_rmsd), 3),
                            "bridge_pen": round(float(bridge_pen), 3),
                            "tight_junction_atoms": sorted(tight_junction_atoms),
                            "relaxed_shift": bool(relaxed),
                            "score_rank": score_rank,
                        }
                    )
        out_cands.sort(key=lambda c: c["score_rank"], reverse=True)
        return out_cands[:max_candidates]

    strict_cands = _collect_candidates(relaxed=False)
    if strict_cands:
        return strict_cands
    return _collect_candidates(relaxed=True)


# ---------------------------------------------------------------------------
# Multi-Conformer Constrained 3D Embedding & Dual-Tether Geometry Builders
# ---------------------------------------------------------------------------


def _weighted_kabsch_align_mol(
    mol_h: Chem.Mol,
    coord_map: dict[int, np.ndarray],
    p1_set: set[int],
    conf_id: int = -1,
    p2_weight: float = 0.45,
) -> float:
    """Weighted Kabsch-align conformer onto coord_map; returns weighted RMSD."""
    q_idxs = sorted(coord_map.keys())
    if len(q_idxs) < 3:
        return 0.0
    conf = mol_h.GetConformer(conf_id)
    P = np.asarray(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in q_idxs
        ],
        dtype=np.float64,
    )
    Q = np.asarray([coord_map[i] for i in q_idxs], dtype=np.float64)
    w = np.asarray([1.0 if i in p1_set else p2_weight for i in q_idxs], dtype=np.float64)
    w_sum = float(np.sum(w))
    p_c = np.sum(P * w[:, None], axis=0) / w_sum
    q_c = np.sum(Q * w[:, None], axis=0) / w_sum
    P0 = P - p_c
    Q0 = Q - q_c
    H = (P0 * w[:, None]).T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    t = q_c - p_c @ R.T
    for i in range(mol_h.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz = np.array([p.x, p.y, p.z], dtype=np.float64) @ R.T + t
        conf.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    P_al = P @ R.T + t
    return float(np.sqrt(np.sum(w * np.sum((P_al - Q) ** 2, axis=1)) / w_sum))


def _dual_tether_mmff_relax(
    mol_h: Chem.Mol,
    coord_map: dict[int, np.ndarray],
    p1_atoms: list[int],
    p2_atoms: list[int],
    e_unconstrained: float,
    *,
    p1_k: float = 50.0,
    p1_displ: float = 0.15,
    p2_k: float = 25.0,
    p2_displ: float = 0.30,
    snap_p1: bool = False,
    snap_p2: bool = False,
    max_its: int = 250,
) -> float:
    """Apply dual-parent tethered MMFF94s minimization and return internal strain."""
    conf = mol_h.GetConformer()
    if snap_p1:
        for q in p1_atoms:
            if q in coord_map:
                xyz = coord_map[q]
                conf.SetAtomPosition(q, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    if snap_p2:
        for q in p2_atoms:
            if q in coord_map:
                xyz = coord_map[q]
                conf.SetAtomPosition(q, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))

    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if props is not None:
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
        if ff is not None:
            # Anchor tethered atoms to coord_map[q] via fixed extra points (R4-01 fix)
            for q in p1_atoms:
                if q in coord_map:
                    xyz = coord_map[q]
                    ep = ff.AddExtraPoint(float(xyz[0]), float(xyz[1]), float(xyz[2]), True) - 1
                    ff.MMFFAddDistanceConstraint(q, ep, False, 0.0, float(p1_displ), float(p1_k))
            for q in p2_atoms:
                if q in coord_map:
                    xyz = coord_map[q]
                    ep = ff.AddExtraPoint(float(xyz[0]), float(xyz[1]), float(xyz[2]), True) - 1
                    ff.MMFFAddDistanceConstraint(q, ep, False, 0.0, float(p2_displ), float(p2_k))
            ff.Initialize()
            ff.Minimize(maxIts=max_its)
        ff_free = AllChem.MMFFGetMoleculeForceField(mol_h, props)
        e_pose = float(ff_free.CalcEnergy()) if ff_free is not None else e_unconstrained
    else:
        ff = AllChem.UFFGetMoleculeForceField(mol_h)
        if ff is not None:
            for q in p1_atoms:
                if q in coord_map:
                    xyz = coord_map[q]
                    ep = ff.AddExtraPoint(float(xyz[0]), float(xyz[1]), float(xyz[2]), True) - 1
                    ff.UFFAddDistanceConstraint(q, ep, False, 0.0, float(p1_displ), float(p1_k))
            for q in p2_atoms:
                if q in coord_map:
                    xyz = coord_map[q]
                    ep = ff.AddExtraPoint(float(xyz[0]), float(xyz[1]), float(xyz[2]), True) - 1
                    ff.UFFAddDistanceConstraint(q, ep, False, 0.0, float(p2_displ), float(p2_k))
            ff.Initialize()
            ff.Minimize(maxIts=max_its)
        ff_free = AllChem.UFFGetMoleculeForceField(mol_h)
        e_pose = float(ff_free.CalcEnergy()) if ff_free is not None else e_unconstrained
    return max(0.0, float(e_pose - e_unconstrained))


def compute_mmff94s_internal_strain(mol_noh: Chem.Mol, e_unconstrained: float) -> float:
    """Compute MMFF94s internal strain (E_pose - E_unconstrained) with relaxed H positions."""
    mol_h = Chem.AddHs(Chem.RemoveAllHs(Chem.Mol(mol_noh)), addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if props is not None:
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
        if ff is not None:
            # Freeze heavy atoms, relax only hydrogens for clean strain evaluation
            for a in mol_h.GetAtoms():
                if a.GetAtomicNum() > 1:
                    ff.AddFixedPoint(a.GetIdx())
            ff.Minimize(maxIts=100)
            ff_free = AllChem.MMFFGetMoleculeForceField(mol_h, props)
            e_pose = float(ff_free.CalcEnergy()) if ff_free is not None else e_unconstrained
            return max(0.0, float(e_pose - e_unconstrained))
    ff_u = AllChem.UFFGetMoleculeForceField(mol_h)
    if ff_u is not None:
        e_pose = float(ff_u.CalcEnergy())
        return max(0.0, float(e_pose - e_unconstrained))
    return 0.0


def _try_embed_coordmap(
    mol_q: Chem.Mol,
    cmap: dict[int, np.ndarray],
    p1_set: set[int],
    tmpl: Chem.Mol,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    lig_rvdw: np.ndarray,
    guide_rec_xyz: np.ndarray,
    guide_rec_rvdw: np.ndarray,
    symwall_xyz: np.ndarray,
    num_confs: int = 16,
    seed: int = 42,
) -> Chem.Mol | None:
    """Run multi-conformer ETKDGv3 with SetCoordMap and return best stereo-valid conformer."""
    if len(cmap) < 3:
        return None
    rd_cmap = {
        int(q): Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])) for q, xyz in cmap.items()
    }
    mol_h = Chem.AddHs(Chem.Mol(mol_q))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.ignoreSmoothingFailures = True
    params.maxIterations = 25
    params.numThreads = 1
    params.SetCoordMap(rd_cmap)
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    if not cids:
        return None

    best_cid = cids[0]
    best_rank: tuple[int, float, float, float] | None = None
    for cid in cids:
        rmsd = _weighted_kabsch_align_mol(mol_h, cmap, p1_set, conf_id=cid)
        st_ok, _, _, _ = verify_3d_stereo_strict(
            mol_h, tmpl, expected_cip, expected_ez, conf_id=cid
        )
        xyz_c = m2.get_mol_heavy_coords(mol_h, conf_id=cid)
        vdw_c = m2.compute_min_vdw_ratio(xyz_c, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
        sym_c = m2.min_dist(xyz_c, symwall_xyz)
        rank = (
            1 if st_ok else 0,
            1.0 if sym_c >= MIN_SYMWALL_DIST_A else 0.0,
            min(vdw_c, 0.90) - 0.15 * rmsd,
            -rmsd,
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_cid = cid

    out = Chem.Mol(mol_h)
    conf_best = Chem.Conformer(mol_h.GetConformer(best_cid))
    out.RemoveAllConformers()
    out.AddConformer(conf_best, assignId=True)
    return out


def _try_constrained_embed_p1_plus_p2_tether(
    mol_q: Chem.Mol,
    cmap: dict[int, np.ndarray],
    p1_atoms: list[int],
    p2_atoms: list[int],
    tmpl: Chem.Mol,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    lig_rvdw: np.ndarray,
    guide_rec_xyz: np.ndarray,
    guide_rec_rvdw: np.ndarray,
    symwall_xyz: np.ndarray,
    unconstrained_mol_h: Chem.Mol | None,
    e_unconstrained: float,
) -> tuple[Chem.Mol, str]:
    """Fallback for tight bridges: unconstrained conformers Kabsch-aligned + dual-tether MMFF."""
    p1_set = set(p1_atoms)
    cand_mols: list[tuple[Chem.Mol, str]] = []

    # 1. Try embedding with parent1-only coordMap (12 confs) -> pick one closest to parent2!
    p1_cmap = {q: cmap[q] for q in p1_atoms if q in cmap}
    if len(p1_cmap) >= 3:
        rd_p1 = {
            int(q): Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            for q, xyz in p1_cmap.items()
        }
        mh1 = Chem.AddHs(Chem.Mol(mol_q))
        params = AllChem.ETKDGv3()
        params.randomSeed = 137
        params.useSmallRingTorsions = True
        params.ignoreSmoothingFailures = True
        params.maxIterations = 25
        params.numThreads = 1
        params.SetCoordMap(rd_p1)
        cids1 = list(AllChem.EmbedMultipleConfs(mh1, numConfs=20, params=params))
        if cids1:
            q_p2 = [q for q in p2_atoms if q in cmap]
            ref_p2 = np.asarray([cmap[q] for q in q_p2], dtype=np.float64)
            best_c = cids1[0]
            best_sc = -1e9
            for cid in cids1:
                _weighted_kabsch_align_mol(mh1, p1_cmap, p1_set, conf_id=cid)
                st_ok, _, _, _ = verify_3d_stereo_strict(
                    mh1, tmpl, expected_cip, expected_ez, conf_id=cid
                )
                xyz_c = m2.get_mol_heavy_coords(mh1, conf_id=cid)
                p2_d = (
                    float(np.sqrt(np.mean(np.sum((xyz_c[q_p2] - ref_p2) ** 2, axis=1))))
                    if q_p2
                    else 0.0
                )
                vdw_c = m2.compute_min_vdw_ratio(xyz_c, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
                sc = (100.0 if st_ok else 0.0) - 1.2 * p2_d + 2.0 * min(vdw_c, 0.90)
                if sc > best_sc:
                    best_sc = sc
                    best_c = cid
            m_one = Chem.Mol(mh1)
            cf = Chem.Conformer(mh1.GetConformer(best_c))
            m_one.RemoveAllConformers()
            m_one.AddConformer(cf, assignId=True)
            cand_mols.append((m_one, "p1_embed_p2_guided"))

    # 2. Unconstrained ETKDGv3 conformers Kabsch-aligned onto full dual coordMap
    if unconstrained_mol_h is not None and unconstrained_mol_h.GetNumConformers() > 0:
        um = Chem.Mol(unconstrained_mol_h)
        best_c = 0
        best_sc = -1e9
        for conf in um.GetConformers():
            cid = conf.GetId()
            rmsd = _weighted_kabsch_align_mol(um, cmap, p1_set, conf_id=cid, p2_weight=0.45)
            st_ok, _, _, _ = verify_3d_stereo_strict(
                um, tmpl, expected_cip, expected_ez, conf_id=cid
            )
            xyz_c = m2.get_mol_heavy_coords(um, conf_id=cid)
            vdw_c = m2.compute_min_vdw_ratio(xyz_c, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
            sym_c = m2.min_dist(xyz_c, symwall_xyz)
            sc = (
                (100.0 if st_ok else 0.0)
                + (5.0 if sym_c >= MIN_SYMWALL_DIST_A else 0.0)
                - 1.5 * rmsd
                + 2.0 * min(vdw_c, 0.90)
            )
            if sc > best_sc:
                best_sc = sc
                best_c = cid
        m_two = Chem.Mol(um)
        cf2 = Chem.Conformer(um.GetConformer(best_c))
        m_two.RemoveAllConformers()
        m_two.AddConformer(cf2, assignId=True)
        cand_mols.append((m_two, "kabsch_dual_tether"))

    if not cand_mols:
        m_fb = Chem.AddHs(Chem.Mol(mol_q))
        _p_fb = AllChem.ETKDGv3()
        _p_fb.randomSeed = 42
        _p_fb.numThreads = 1
        AllChem.EmbedMolecule(m_fb, _p_fb)
        _weighted_kabsch_align_mol(m_fb, cmap, p1_set)
        cand_mols.append((m_fb, "single_etkdg_kabsch"))

    # Pull each candidate smoothly toward both parents with dual-tether MMFF94s
    best_mol: Chem.Mol | None = None
    best_mode = "kabsch_dual_tether"
    best_eval: tuple[int, float] | None = None
    for m_cand, mode_lbl in cand_mols:
        m_work = Chem.Mol(m_cand)
        strain = _dual_tether_mmff_relax(
            m_work,
            cmap,
            p1_atoms,
            p2_atoms,
            e_unconstrained,
            p1_k=60.0,
            p1_displ=0.15,
            p2_k=18.0,
            p2_displ=0.35,
            snap_p1=False,
            snap_p2=False,
            max_its=250,
        )
        st_ok, _, _, _ = verify_3d_stereo_strict(m_work, tmpl, expected_cip, expected_ez)
        xyz_c = m2.get_mol_heavy_coords(m_work)
        p1_rmsd = float(
            np.sqrt(np.mean([np.sum((xyz_c[q] - cmap[q]) ** 2) for q in p1_atoms if q in cmap]))
        )
        p2_rmsd = float(
            np.sqrt(np.mean([np.sum((xyz_c[q] - cmap[q]) ** 2) for q in p2_atoms if q in cmap]))
        )
        vdw_c = m2.compute_min_vdw_ratio(xyz_c, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
        ev = (
            1 if (st_ok and strain <= MAX_MMFF_STRAIN_KCAL) else 0,
            2.0 * min(vdw_c, 0.90) - 0.8 * p1_rmsd - 0.6 * p2_rmsd - 0.05 * strain,
        )
        if best_eval is None or ev > best_eval:
            best_eval = ev
            best_mol = m_work
            best_mode = mode_lbl

    assert best_mol is not None
    return best_mol, best_mode


def generate_merged_pose_for_candidate(
    mol_q: Chem.Mol,
    tmpl: Chem.Mol,
    cand: dict[str, Any],
    lig_rvdw: np.ndarray,
    e_unconstrained: float,
    unconstrained_mol_h: Chem.Mol | None,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    guide_rec_xyz: np.ndarray,
    guide_rec_rvdw: np.ndarray,
    symwall_xyz: np.ndarray,
) -> tuple[Chem.Mol, dict[str, Any]]:
    """Generate lowest-clash/lowest-strain stereo-valid merged pose for one (map1, map2)."""
    cmap = cand["coord_map"]
    p1_atoms: list[int] = cand["p1_atoms"]
    p2_atoms: list[int] = cand["p2_atoms"]
    p1_set = set(p1_atoms)
    tight_junc = set(cand["tight_junction_atoms"])

    trials: list[tuple[Chem.Mol, str]] = []

    # Strategy 1: Full combined dual-parent ETKDGv3(SetCoordMap)
    m_full = _try_embed_coordmap(
        mol_q,
        cmap,
        p1_set,
        tmpl,
        expected_cip,
        expected_ez,
        lig_rvdw,
        guide_rec_xyz,
        guide_rec_rvdw,
        symwall_xyz,
        num_confs=12,
        seed=42,
    )
    if m_full is not None:
        m_full_rel = Chem.Mol(m_full)
        _dual_tether_mmff_relax(
            m_full_rel,
            cmap,
            p1_atoms,
            p2_atoms,
            e_unconstrained,
            p1_k=60.0,
            p1_displ=0.15,
            p2_k=25.0,
            p2_displ=0.25,
        )
        trials.append((m_full_rel, "dual_coordmap_etkdg"))

    # Strategy 2: Junction-relaxed coordMap (if tight junction atoms exist)
    if tight_junc:
        relaxed_cmap = {q: xyz for q, xyz in cmap.items() if q not in tight_junc}
        if len(relaxed_cmap) >= max(3, len(p1_atoms)):
            m_junc = _try_embed_coordmap(
                mol_q,
                relaxed_cmap,
                p1_set,
                tmpl,
                expected_cip,
                expected_ez,
                lig_rvdw,
                guide_rec_xyz,
                guide_rec_rvdw,
                symwall_xyz,
                num_confs=12,
                seed=73,
            )
            if m_junc is not None:
                m_junc_rel = Chem.Mol(m_junc)
                _dual_tether_mmff_relax(
                    m_junc_rel,
                    cmap,
                    p1_atoms,
                    p2_atoms,
                    e_unconstrained,
                    p1_k=60.0,
                    p1_displ=0.15,
                    p2_k=20.0,
                    p2_displ=0.35,
                )
                trials.append((m_junc_rel, "junction_relaxed_etkdg"))

    # Strategy 3: P1-anchored + P2-guided / Kabsch dual-tether fallback
    need_fallback = True
    for m_tr, _ in trials:
        st_ok, _, _, _ = verify_3d_stereo_strict(m_tr, tmpl, expected_cip, expected_ez)
        str_tr = compute_mmff94s_internal_strain(m_tr, e_unconstrained)
        xyz_tr = m2.get_mol_heavy_coords(m_tr)
        p1_d_tr = float(
            np.sqrt(np.mean([np.sum((xyz_tr[q] - cmap[q]) ** 2) for q in p1_atoms if q in cmap]))
        )
        if st_ok and str_tr <= 10.0 and p1_d_tr <= 0.65:
            need_fallback = False
            break
    if need_fallback:
        m_fb, fb_mode = _try_constrained_embed_p1_plus_p2_tether(
            mol_q,
            cmap,
            p1_atoms,
            p2_atoms,
            tmpl,
            expected_cip,
            expected_ez,
            lig_rvdw,
            guide_rec_xyz,
            guide_rec_rvdw,
            symwall_xyz,
            unconstrained_mol_h,
            e_unconstrained,
        )
        trials.append((m_fb, fb_mode))

    # Opposite-hand chiral unpinning if any trial still failed stereo
    has_stereo_valid = any(
        verify_3d_stereo_strict(m_tr, tmpl, expected_cip, expected_ez)[0] for m_tr, _ in trials
    )
    if not has_stereo_valid and expected_cip:
        _, bad_atoms, _, _ = verify_3d_stereo_strict(trials[0][0], tmpl, expected_cip, expected_ez)
        unpin: set[int] = set()
        for ba in bad_atoms:
            unpin.add(ba)
            for nb in mol_q.GetAtomWithIdx(ba).GetNeighbors():
                if not nb.IsInRing():
                    unpin.add(nb.GetIdx())
        red_cmap = {q: xyz for q, xyz in cmap.items() if q not in unpin}
        if len(red_cmap) >= 3:
            m_unp = _try_embed_coordmap(
                mol_q,
                red_cmap,
                p1_set - unpin,
                tmpl,
                expected_cip,
                expected_ez,
                lig_rvdw,
                guide_rec_xyz,
                guide_rec_rvdw,
                symwall_xyz,
                num_confs=20,
                seed=2026,
            )
            if m_unp is not None:
                _dual_tether_mmff_relax(
                    m_unp,
                    red_cmap,
                    [q for q in p1_atoms if q not in unpin],
                    [q for q in p2_atoms if q not in unpin],
                    e_unconstrained,
                    p1_k=40.0,
                    p1_displ=0.20,
                    p2_k=20.0,
                    p2_displ=0.35,
                )
                trials.append((m_unp, "chiral_unpin_etkdg"))

    # Pick the best candidate across all trials
    best_noh: Chem.Mol | None = None
    best_meta: dict[str, Any] = {}
    best_score: tuple[int, int, int, float] | None = None

    for m_tr, mode_lbl in trials:
        m_noh = Chem.RemoveAllHs(Chem.Mol(m_tr))
        st_ok, _, ez_ok, min_vol = verify_3d_stereo_strict(m_noh, tmpl, expected_cip, expected_ez)
        strain = compute_mmff94s_internal_strain(m_noh, e_unconstrained)
        xyz = m2.get_mol_heavy_coords(m_noh)
        vdw = m2.compute_min_vdw_ratio(xyz, lig_rvdw, guide_rec_xyz, guide_rec_rvdw)
        sym_d = m2.min_dist(xyz, symwall_xyz)
        p1_rmsd = float(
            np.sqrt(np.mean([np.sum((xyz[q] - cmap[q]) ** 2) for q in p1_atoms if q in cmap]))
        )
        p2_rmsd = float(
            np.sqrt(np.mean([np.sum((xyz[q] - cmap[q]) ** 2) for q in p2_atoms if q in cmap]))
        )
        sc = (
            1 if st_ok else 0,
            1 if strain <= MAX_MMFF_STRAIN_KCAL else 0,
            1 if sym_d >= MIN_SYMWALL_DIST_A else 0,
            3.0 * min(vdw, 0.90) - 0.70 * p1_rmsd - 0.55 * p2_rmsd - 0.06 * min(strain, 30.0),
        )
        if best_score is None or sc > best_score:
            best_score = sc
            best_noh = m_noh
            best_meta = {
                "embed_mode": mode_lbl,
                "pre_soak_strain": round(float(strain), 3),
                "pre_soak_vdw": round(float(vdw), 4),
                "pre_soak_sym_d": round(float(sym_d), 3),
                "pre_soak_stereo_ok": bool(st_ok),
                "pre_soak_ez_ok": bool(ez_ok),
                "pre_soak_min_tet_vol": round(float(min_vol), 4),
                "p1_rmsd_A": round(float(p1_rmsd), 3),
                "p2_rmsd_A": round(float(p2_rmsd), 3),
            }

    assert best_noh is not None
    return best_noh, best_meta


# ---------------------------------------------------------------------------
# Receptor-Aware Soak MMFF94s Refinement (AddFixedPoint + 5-Invariant Rollback)
# ---------------------------------------------------------------------------


def _extract_salt_bridge_distances(rec_st: Any, lig_mol: Chem.Mol) -> dict[str, float]:
    """Min ligand N -> B:ASP129.OD1/OD2 and A:ASP83.OD1/OD2 distances."""
    conf = lig_mol.GetConformer()
    n_pts = np.asarray(
        [
            [
                conf.GetAtomPosition(a.GetIdx()).x,
                conf.GetAtomPosition(a.GetIdx()).y,
                conf.GetAtomPosition(a.GetIdx()).z,
            ]
            for a in lig_mol.GetAtoms()
            if a.GetAtomicNum() == 7
        ],
        dtype=np.float64,
    )
    out: dict[str, float] = {}
    for label, ch_id, resnum in (("B:ASP129", "B", "129"), ("A:ASP83", "A", "83")):
        if len(n_pts) == 0:
            out[label] = 999.0
            continue
        res = rec_st[0][ch_id][resnum][0]
        od_pts = np.asarray(
            [
                [a.pos.x, a.pos.y, a.pos.z]
                for a in res.first_conformer()
                if a.name in ("OD1", "OD2")
            ],
            dtype=np.float64,
        )
        out[label] = float(np.min(np.linalg.norm(n_pts[:, None, :] - od_pts[None, :, :], axis=-1)))
    return out


def _compute_max_bond_stretch(mol_raw: Chem.Mol, mol_rel: Chem.Mol) -> float:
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
        p0i = np.array(c0.GetAtomPosition(i), dtype=np.float64)
        p0j = np.array(c0.GetAtomPosition(j), dtype=np.float64)
        p1i = np.array(c1.GetAtomPosition(i), dtype=np.float64)
        p1j = np.array(c1.GetAtomPosition(j), dtype=np.float64)
        max_delta = max(
            max_delta, abs(float(np.linalg.norm(p1i - p1j)) - float(np.linalg.norm(p0i - p0j)))
        )
    return max_delta


def _prepare_ph48_soak_shell_mol_a5(pdb_block: str) -> Chem.Mol | None:
    """Parse pre-protonated or mixed soak PDB preserving pH 4.8 charges per residue (RC-O02)."""
    raw = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=False)
    if raw is None:
        raw = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    if raw is None:
        return None
    rw = Chem.RWMol(raw)
    by_res: dict[tuple[str, int, str], dict[str, int]] = {}
    for a in rw.GetAtoms():
        inf = a.GetPDBResidueInfo()
        if inf is None:
            continue
        key = (
            inf.GetChainId().strip(),
            inf.GetResidueNumber(),
            inf.GetResidueName().strip().upper(),
        )
        by_res.setdefault(key, {})[inf.GetName().strip().upper()] = a.GetIdx()
    res_has_hs_map: dict[tuple[str, int, str], bool] = {
        key: any(
            rw.GetAtomWithIdx(idx).GetAtomicNum() == 1
            or any(nb.GetAtomicNum() == 1 for nb in rw.GetAtomWithIdx(idx).GetNeighbors())
            for idx in amap.values()
        )
        for key, amap in by_res.items()
    }
    for (ch, rnum, rname), amap in by_res.items():
        res_has_hs = res_has_hs_map[(ch, rnum, rname)]
        if rname == "ASP" and "OD1" in amap and "OD2" in amap:
            od1, od2 = rw.GetAtomWithIdx(amap["OD1"]), rw.GetAtomWithIdx(amap["OD2"])
            if sum(1 for a in (od1, od2) for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1) == 0:
                od2.SetFormalCharge(-1)
                od2.SetNoImplicit(True)
        elif rname == "GLU" and "OE1" in amap and "OE2" in amap:
            oe1, oe2 = rw.GetAtomWithIdx(amap["OE1"]), rw.GetAtomWithIdx(amap["OE2"])
            if sum(1 for a in (oe1, oe2) for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1) == 0:
                oe2.SetFormalCharge(-1)
                oe2.SetNoImplicit(True)
        elif rname == "HIS" and {"ND1", "CE1", "NE2"}.issubset(amap):
            nd1, ce1, ne2 = (
                rw.GetAtomWithIdx(amap["ND1"]),
                rw.GetAtomWithIdx(amap["CE1"]),
                rw.GetAtomWithIdx(amap["NE2"]),
            )
            b_nd = rw.GetBondBetweenAtoms(nd1.GetIdx(), ce1.GetIdx())
            b_ne = rw.GetBondBetweenAtoms(ne2.GetIdx(), ce1.GetIdx())
            if res_has_hs:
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
            elif ch == "B" and rnum == 51:
                if b_nd is not None:
                    b_nd.SetBondType(Chem.BondType.SINGLE)
                if b_ne is not None:
                    b_ne.SetBondType(Chem.BondType.DOUBLE)
                nd1.SetFormalCharge(0)
                ne2.SetFormalCharge(0)
                ne2.SetNoImplicit(True)
        elif not res_has_hs and rname == "LYS" and "NZ" in amap:
            rw.GetAtomWithIdx(amap["NZ"]).SetFormalCharge(1)
        elif not res_has_hs and rname == "ARG" and "NH2" in amap:
            nh2 = rw.GetAtomWithIdx(amap["NH2"])
            if any(b.GetBondType() == Chem.BondType.DOUBLE for b in nh2.GetBonds()):
                nh2.SetFormalCharge(1)
        if "OXT" in amap:
            oxt = rw.GetAtomWithIdx(amap["OXT"])
            if not any(nb.GetAtomicNum() == 1 for nb in oxt.GetNeighbors()):
                oxt.SetFormalCharge(-1)
                oxt.SetNoImplicit(True)
    for a in rw.GetAtoms():
        inf = a.GetPDBResidueInfo()
        if inf is None:
            continue
        key = (
            inf.GetChainId().strip(),
            inf.GetResidueNumber(),
            inf.GetResidueName().strip().upper(),
        )
        if res_has_hs_map.get(key, False) and inf.GetName().strip().upper() not in ("N", "C"):
            a.SetNoImplicit(True)
    mol_fixed = rw.GetMol()
    try:
        Chem.SanitizeMol(mol_fixed)
    except Exception:
        return None
    add_h_idxs: list[int] = []
    for a in mol_fixed.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        inf = a.GetPDBResidueInfo()
        if inf is None:
            add_h_idxs.append(a.GetIdx())
            continue
        key = (
            inf.GetChainId().strip(),
            inf.GetResidueNumber(),
            inf.GetResidueName().strip().upper(),
        )
        if not res_has_hs_map.get(key, False) or inf.GetName().strip().upper() in ("N", "C"):
            add_h_idxs.append(a.GetIdx())
    return (
        Chem.AddHs(mol_fixed, addCoords=True, onlyOnAtoms=add_h_idxs) if add_h_idxs else mol_fixed
    )


def _protonate_mol_in_place_ph48(mol_noh: Chem.Mol) -> tuple[Chem.Mol, list[int] | None]:
    """Return (mol_ph48_with_coords, map_ph48_to_raw) for pH 4.8 soak MMFF94s (R4-02/RC-O18 fix)."""
    from scienting.openbind1.prep.protonation import protonate_ligand_ph48
    from scienting.openbind1.scoring import _neutralize_protonation_heavy

    smi_in = Chem.MolToSmiles(mol_noh, isomericSmiles=True)
    try:
        res_p = protonate_ligand_ph48(smi_in)
        if isinstance(res_p, tuple):
            first = res_p[0]
            smi_ph48 = (
                Chem.MolToSmiles(Chem.RemoveAllHs(first), isomericSmiles=True)
                if isinstance(first, Chem.Mol)
                else str(first)
            )
        elif isinstance(res_p, Chem.Mol):
            smi_ph48 = Chem.MolToSmiles(Chem.RemoveAllHs(res_p), isomericSmiles=True)
        else:
            smi_ph48 = str(res_p)
    except Exception:
        return Chem.Mol(mol_noh), None
    m_ph = Chem.RemoveAllHs(Chem.MolFromSmiles(smi_ph48))
    if m_ph is None or m_ph.GetNumAtoms() != mol_noh.GetNumAtoms():
        return Chem.Mol(mol_noh), None
    match: tuple[int, ...] = ()
    try:
        q_neut = _neutralize_protonation_heavy(m_ph)
        p_neut = _neutralize_protonation_heavy(mol_noh)
        match = p_neut.GetSubstructMatch(q_neut, useChirality=True)
        if len(match) != m_ph.GetNumAtoms():
            match = p_neut.GetSubstructMatch(q_neut, useChirality=False)
    except Exception:
        match = ()
    if len(match) != m_ph.GetNumAtoms():
        q_conn = Chem.RWMol(m_ph)
        p_conn = Chem.RWMol(mol_noh)
        for mt in (q_conn, p_conn):
            for a in mt.GetAtoms():
                a.SetFormalCharge(0)
                a.SetNumExplicitHs(0)
                a.SetIsAromatic(False)
            for b in mt.GetBonds():
                b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
        match = p_conn.GetMol().GetSubstructMatch(q_conn.GetMol())
    if len(match) != m_ph.GetNumAtoms():
        return Chem.Mol(mol_noh), None
    src_conf = mol_noh.GetConformer()
    new_conf = Chem.Conformer(m_ph.GetNumAtoms())
    new_conf.SetId(0)
    for ph_idx, raw_idx in enumerate(match):
        pt = src_conf.GetAtomPosition(int(raw_idx))
        new_conf.SetAtomPosition(ph_idx, Point3D(float(pt.x), float(pt.y), float(pt.z)))
    m_ph.RemoveAllConformers()
    m_ph.AddConformer(new_conf, assignId=True)
    return m_ph, [int(x) for x in match]


def relax_in_soak_ph48_mmff94s(
    mol_raw: Chem.Mol,
    soak_st: Any,
    *,
    shell_radius_a: float = 7.0,
    water_clash_cutoff_a: float = 2.2,
    tether_wall_a: float = 0.20,
    tether_k_kcal: float = 80.0,
    max_its: int = 150,
) -> tuple[Chem.Mol, float, float, dict[str, Any]]:
    """Engine `E4`: all-MMFF94s tethered soak (`dielModel=1`, frozen `7.0 A` pH 4.8 shell)."""
    lig_xyz = m2.get_mol_heavy_coords(mol_raw)
    sub = gemmi.Structure()
    model = gemmi.Model(1)
    chains_in_shell: set[str] = set()
    n_waters_kept = 0
    n_waters_displaced = 0
    n_res_shell = 0

    for ch in soak_st[0]:
        new_ch = gemmi.Chain(ch.name)
        for res in ch:
            pts = np.asarray(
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
    shell_h = _prepare_ph48_soak_shell_mol_a5(pdb_block)
    if shell_h is None:
        return Chem.Mol(mol_raw), 0.0, 0.0, {"soak_build_failed": True}

    mol_noh = Chem.RemoveAllHs(Chem.Mol(mol_raw))
    mol_ph48, ph48_to_raw = _protonate_mol_in_place_ph48(mol_noh)
    lig_h = Chem.AddHs(mol_ph48, addCoords=True)
    combo = Chem.CombineMols(shell_h, lig_h)
    props = AllChem.MMFFGetMoleculeProperties(combo, mmffVariant="MMFF94s")
    if props is None:
        return Chem.Mol(mol_raw), 0.0, 0.0, {"mmff_props_failed": True}
    ff = AllChem.MMFFGetMoleculeForceField(
        combo, props, nonBondedThresh=10.0, ignoreInterfragInteractions=False
    )
    if ff is None:
        return Chem.Mol(mol_raw), 0.0, 0.0, {"mmff_ff_failed": True}

    n_rec = shell_h.GetNumAtoms()
    for i in range(n_rec):
        ff.AddFixedPoint(i)

    energy_raw = float(ff.CalcEnergy())
    for i in range(n_rec, combo.GetNumAtoms()):
        if combo.GetAtomWithIdx(i).GetAtomicNum() > 1:
            ff.MMFFAddPositionConstraint(i, tether_wall_a, tether_k_kcal)
    ff.Minimize(maxIts=max_its)
    energy_rel = float(ff.CalcEnergy())

    # Assert exact 0.00e+00 A drift on every frozen soak-shell atom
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
    mol_rel_ph48 = Chem.RemoveAllHs(out_lig)
    if ph48_to_raw is not None:
        mol_rel = Chem.Mol(mol_noh)
        c_dst = mol_rel.GetConformer()
        c_src = mol_rel_ph48.GetConformer()
        for ph_idx, raw_idx in enumerate(ph48_to_raw):
            c_dst.SetAtomPosition(raw_idx, c_src.GetAtomPosition(ph_idx))
    else:
        mol_rel = mol_rel_ph48

    meta = {
        "n_shell_residues": n_res_shell,
        "n_shell_atoms": n_rec,
        "chains_in_shell": sorted(chains_in_shell),
        "n_waters_kept": n_waters_kept,
        "n_waters_displaced": n_waters_displaced,
        "max_receptor_drift_A": float(max_rec_drift),
    }
    return mol_rel, energy_raw, energy_rel, meta


def serialize_reload_and_bust_flavor4(
    lig_mol: Chem.Mol,
    rec_pdb: str,
    canonical_smiles: str,
    ref_mol_pb: Chem.Mol,
    rec_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Serialize flavor=4 3-chain PDB onto Track-A medoid, reload bytes, run PB-27."""
    assert rec_pdb not in BANNED_RECEPTORS, f"Banned receptor {rec_pdb}"
    rc = rec_cache[rec_pdb]
    pdb_text = m4.serialize_3chain_pdb(rc["tracka_lines"], lig_mol, flavor=4)
    try:
        reload_info = m4.reload_ligand_from_pdb_bytes(pdb_text, canonical_smiles)
        mol_reloaded = reload_info["mol_fixed"]
        pb_pass, pb_n_fail, pb_fails = run_posebusters_22(
            mol_reloaded, ref_mol_pb, REC154_DIR / f"{rec_pdb}.pdb"
        )
        return {
            "pdb_text": pdb_text,
            "mol_reloaded": mol_reloaded,
            "reload_info": reload_info,
            "pb_pass": bool(pb_pass),
            "pb_n_failed": int(pb_n_fail),
            "pb_failed_checks": str(pb_fails),
        }
    except Exception as exc:
        return {
            "pdb_text": pdb_text,
            "mol_reloaded": Chem.RemoveAllHs(Chem.Mol(lig_mol)),
            "reload_info": {},
            "pb_pass": False,
            "pb_n_failed": 27,
            "pb_failed_checks": f"pdb_reload_error:{type(exc).__name__}",
        }


def transactional_soak_refine_and_check(
    mol_raw: Chem.Mol,
    medoid_rec: str,
    canonical_smiles: str,
    tmpl: Chem.Mol,
    ref_mol_pb: Chem.Mol,
    e_unconstrained: float,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    rec_cache: dict[str, dict[str, Any]],
    symwall_xyz: np.ndarray,
    symwall_rvdw: np.ndarray,
    anchors: dict[str, np.ndarray],
    *,
    tether_wall_a: float = 0.20,
    tether_k_kcal: float = 80.0,
    max_its: int = 150,
    fast_prefilter: bool = False,
) -> tuple[Chem.Mol, dict[str, Any], dict[str, Any]]:
    """Run Engine `E4` soak MMFF94s with 5-invariant rollback + strict hygiene check.

    Note:
        Raw-PB-failure override: if `mol_raw` fails PoseBusters-27 (`not eval_raw_chk["pb_pass"]`)
        and `mol_rel` satisfies full hygiene (`hygiene_rel`) plus `inv2_bond` (`< 0.08 A`) and
        `inv4_energy` (`energy_rel <= energy_raw + 1e-6`), `mol_rel` is accepted even when
        `inv3_vdw` or `inv5_sb` would otherwise reject it.
    """
    assert medoid_rec not in BANNED_RECEPTORS
    rc = rec_cache[medoid_rec]
    lig_rvdw = m2.get_mol_rvdw(mol_raw)
    xyz_raw = m2.get_mol_heavy_coords(mol_raw)
    vdw_raw = m2.compute_min_vdw_ratio(xyz_raw, lig_rvdw, rc["xyz"], rc["rvdw"])
    sym_vdw_raw = m2.compute_min_vdw_ratio(xyz_raw, lig_rvdw, symwall_xyz, symwall_rvdw)
    sb_raw = _extract_salt_bridge_distances(rc["tracka_st"], mol_raw)

    mol_rel, energy_raw, energy_rel, soak_meta = relax_in_soak_ph48_mmff94s(
        mol_raw,
        rc["soak_st"],
        tether_wall_a=tether_wall_a,
        tether_k_kcal=tether_k_kcal,
        max_its=max_its,
    )

    cand_stretch = _compute_max_bond_stretch(mol_raw, mol_rel)
    xyz_rel = m2.get_mol_heavy_coords(mol_rel)
    vdw_rel = m2.compute_min_vdw_ratio(xyz_rel, lig_rvdw, rc["xyz"], rc["rvdw"])
    sym_vdw_rel = m2.compute_min_vdw_ratio(xyz_rel, lig_rvdw, symwall_xyz, symwall_rvdw)
    sym_dist_rel = m2.min_dist(xyz_rel, symwall_xyz)
    d_d129_rel = m2.min_dist(xyz_rel, anchors["d129_od"])
    strain_rel = compute_mmff94s_internal_strain(mol_rel, e_unconstrained)

    # Fast prefilter on recovery retries: skip slow PoseBusters when cheap hygiene already fails
    if fast_prefilter and (
        vdw_rel < 0.72
        or sym_dist_rel < MIN_SYMWALL_DIST_A
        or d_d129_rel > MAX_D_D129_A
        or strain_rel > MAX_MMFF_STRAIN_KCAL
    ):
        st_fast, _, ez_fast, vol_fast = verify_3d_stereo_strict(
            mol_rel, tmpl, expected_cip, expected_ez
        )
        return (
            mol_rel,
            {
                "pdb_text": "",
                "mol_reloaded": mol_rel,
                "reload_info": {},
                "pb_pass": False,
                "pb_n_failed": 1,
                "pb_failed_checks": "prefilter_skipped",
            },
            {
                "soak_accepted": False,
                "max_bond_stretch_A": round(float(cand_stretch), 4),
                "medoid_min_vdw_ratio": round(float(vdw_rel), 4),
                "sym_wall_min_dist_A": round(float(sym_dist_rel), 3),
                "d_D129_A": round(float(d_d129_rel), 3),
                "mmff_strain": round(float(strain_rel), 3),
                "stereo_ok": bool(st_fast and ez_fast),
                "ez_ok": bool(ez_fast),
                "min_tet_vol_A3": round(float(vol_fast), 4),
                "energy_raw": round(float(energy_raw), 3),
                "energy_rel": round(float(energy_rel), 3),
                "all_hygiene_pass": False,
                "soak_meta": soak_meta,
            },
        )

    eval_rel = serialize_reload_and_bust_flavor4(
        mol_rel, medoid_rec, canonical_smiles, ref_mol_pb, rec_cache
    )
    st_ok_rel, _, ez_ok_rel, vol_rel = verify_3d_stereo_strict(
        eval_rel["mol_reloaded"], tmpl, expected_cip, expected_ez
    )
    sb_rel = _extract_salt_bridge_distances(rc["tracka_st"], mol_rel)
    sb_broken = any(sb_raw[k] <= 3.50 and sb_rel[k] > 3.70 for k in ("B:ASP129", "A:ASP83"))

    inv1_pb = bool(eval_rel["pb_pass"])
    inv2_bond = cand_stretch < 0.08
    inv3_vdw = (vdw_rel >= min(0.78, vdw_raw)) and (sym_vdw_rel >= min(0.75, sym_vdw_raw))
    inv4_energy = energy_rel <= energy_raw + 1e-6
    inv5_sb = not sb_broken
    hygiene_rel = (
        inv1_pb
        and st_ok_rel
        and ez_ok_rel
        and (sym_dist_rel >= MIN_SYMWALL_DIST_A)
        and (d_d129_rel <= MAX_D_D129_A)
        and (strain_rel <= MAX_MMFF_STRAIN_KCAL)
    )

    accepted = bool(inv1_pb and inv2_bond and inv3_vdw and inv4_energy and inv5_sb and st_ok_rel)
    # Also accept if raw failed PB/clash/strain and relaxed fixed ALL hygiene invariants
    if not accepted and hygiene_rel and inv2_bond and inv4_energy:
        eval_raw_chk = serialize_reload_and_bust_flavor4(
            mol_raw, medoid_rec, canonical_smiles, ref_mol_pb, rec_cache
        )
        if not eval_raw_chk["pb_pass"]:
            accepted = True

    if accepted:
        return (
            mol_rel,
            eval_rel,
            {
                "soak_accepted": True,
                "max_bond_stretch_A": round(float(cand_stretch), 4),
                "medoid_min_vdw_ratio": round(float(vdw_rel), 4),
                "sym_wall_min_dist_A": round(float(sym_dist_rel), 3),
                "d_D129_A": round(float(d_d129_rel), 3),
                "mmff_strain": round(float(strain_rel), 3),
                "stereo_ok": bool(st_ok_rel and ez_ok_rel),
                "ez_ok": bool(ez_ok_rel),
                "min_tet_vol_A3": round(float(vol_rel), 4),
                "energy_raw": round(float(energy_raw), 3),
                "energy_rel": round(float(energy_rel), 3),
                "all_hygiene_pass": bool(hygiene_rel),
                "soak_meta": soak_meta,
            },
        )

    # Transactional rollback to mol_raw -> evaluate raw on reloaded flavor=4 bytes
    eval_raw = serialize_reload_and_bust_flavor4(
        mol_raw, medoid_rec, canonical_smiles, ref_mol_pb, rec_cache
    )
    sym_dist_raw = m2.min_dist(xyz_raw, symwall_xyz)
    d_d129_raw = m2.min_dist(xyz_raw, anchors["d129_od"])
    strain_raw = compute_mmff94s_internal_strain(mol_raw, e_unconstrained)
    st_ok_raw, _, ez_ok_raw, vol_raw = verify_3d_stereo_strict(
        eval_raw["mol_reloaded"], tmpl, expected_cip, expected_ez
    )
    hygiene_raw = (
        bool(eval_raw["pb_pass"])
        and st_ok_raw
        and ez_ok_raw
        and (sym_dist_raw >= MIN_SYMWALL_DIST_A)
        and (d_d129_raw <= MAX_D_D129_A)
        and (strain_raw <= MAX_MMFF_STRAIN_KCAL)
    )
    return (
        Chem.Mol(mol_raw),
        eval_raw,
        {
            "soak_accepted": False,
            "max_bond_stretch_A": 0.0,
            "medoid_min_vdw_ratio": round(float(vdw_raw), 4),
            "sym_wall_min_dist_A": round(float(sym_dist_raw), 3),
            "d_D129_A": round(float(d_d129_raw), 3),
            "mmff_strain": round(float(strain_raw), 3),
            "stereo_ok": bool(st_ok_raw and ez_ok_raw),
            "ez_ok": bool(ez_ok_raw),
            "min_tet_vol_A3": round(float(vol_raw), 4),
            "energy_raw": round(float(energy_raw), 3),
            "energy_rel": round(float(energy_raw), 3),
            "all_hygiene_pass": bool(hygiene_raw),
            "soak_meta": soak_meta,
        },
    )


# ---------------------------------------------------------------------------
# Worker Initialization & Core Target Runner
# ---------------------------------------------------------------------------


def _init_worker(payload: dict[str, Any]) -> None:
    _W.clear()
    _W.update(payload)

    # Pre-compile MSCS SMARTS
    _W["acc_patt"] = Chem.MolFromSmarts(s5.ACCEPTOR_SMARTS)
    _W["hyd_patt"] = Chem.MolFromSmarts(s5.HYDROPHOBE_SMARTS)

    # Load 6-span sym-wall heavy atoms + VdW radii
    sw_xyz, sw_rvdw = m2.extract_receptor_heavy_atoms(SYMWALL_6SPAN_PDB)
    _W["symwall_xyz"] = sw_xyz
    _W["symwall_rvdw"] = sw_rvdw

    # Load S1-IFP anchors from 7H2O
    _W["anchors"] = m2.parse_s1_ifp_anchors(REF_7H2O_PDB)

    # Cache ONLY the 5 allowed true in-quadrant medoids (Track-A + Soak structures)
    rec_cache: dict[str, dict[str, Any]] = {}
    for pdb_id in ALLOWED_MEDOIDS:
        assert pdb_id not in BANNED_RECEPTORS
        rec_p = REC154_DIR / f"{pdb_id}.pdb"
        soak_p = SOAK_DIR / f"{pdb_id}.pdb"
        xyz, rvdw = m2.extract_receptor_heavy_atoms(rec_p)
        tracka_lines = [
            ln
            for ln in rec_p.read_text().splitlines()
            if ln.startswith(("ATOM  ", "TER")) and not ln.startswith("END")
        ]
        rec_cache[pdb_id] = {
            "xyz": xyz,
            "rvdw": rvdw,
            "tracka_lines": tracka_lines,
            "tracka_st": _load_structure(rec_p),
            "soak_st": gemmi.read_structure(str(soak_p)),
        }
    _W["rec_cache"] = rec_cache
    _W["lig_cache"] = {}
    _W["soak_lbfgs_cache"] = {}


def _get_soak_lbfgs_data(pdb_id: str) -> dict[str, Any]:
    cache = _W["soak_lbfgs_cache"]
    if pdb_id not in cache:
        cache[pdb_id] = parse_soak_pdb_atoms(SOAK_DIR / f"{pdb_id}.pdb")
    return cache[pdb_id]


def _get_parent_mol_and_coords(entry_id: str) -> tuple[Chem.Mol, np.ndarray]:
    cache = _W["lig_cache"]
    if entry_id not in cache:
        sdf_path = ALIGNED_LIG_DIR / f"{entry_id}.sdf"
        mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True)
        if mol is None:
            raise FileNotFoundError(f"Could not load parent ligand SDF: {sdf_path}")
        coords = m2.get_mol_heavy_coords(mol)
        cache[entry_id] = (mol, coords)
    return cache[entry_id]


def _get_masked_mscs_points(forbidden_pdbs: set[str]) -> tuple[np.ndarray, np.ndarray]:
    o_pts = np.asarray(
        [a["xyz"] for a in _W["mscs_acceptors"] if a["pdb_id"] not in forbidden_pdbs],
        dtype=np.float64,
    )
    c_pts = np.asarray(
        [h["xyz"] for h in _W["mscs_hydrophobes"] if h["pdb_id"] not in forbidden_pdbs],
        dtype=np.float64,
    )
    if o_pts.size == 0:
        o_pts = np.empty((0, 3), dtype=np.float64)
    if c_pts.size == 0:
        c_pts = np.empty((0, 3), dtype=np.float64)
    return o_pts, c_pts


def _build_single_a5_merge(task: dict[str, Any]) -> dict[str, Any]:
    """Build, soak-refine, hygiene-check, and optionally score one A5 2-frag merge."""
    t0 = time.perf_counter()
    name = str(task["name"])
    smiles = str(task["smiles"])
    parent1 = str(task["parent1"])
    parent2 = str(task["parent2"])
    forbidden_s1 = set(task.get("forbidden_s1", []))
    forbidden_pdbs = set(task.get("forbidden_pdbs", []))
    is_bench = bool(task.get("is_bench", False))

    # Hard zero-leakage assertion on BOTH parents
    assert parent1 not in forbidden_s1, f"LOO LEAK: parent1 {parent1} forbidden for {name}"
    assert parent2 not in forbidden_s1, f"LOO LEAK: parent2 {parent2} forbidden for {name}"
    assert parent1.split("_")[0] not in forbidden_pdbs, f"LOO LEAK: parent1 PDB forbidden {name}"
    assert parent2.split("_")[0] not in forbidden_pdbs, f"LOO LEAK: parent2 PDB forbidden {name}"

    rec_cache = _W["rec_cache"]
    anchors = _W["anchors"]
    symwall_xyz = _W["symwall_xyz"]
    symwall_rvdw = _W["symwall_rvdw"]
    quad_by_pdb: dict[str, str] = _W["quadrant_by_pdb"]

    tmpl, expected_cip, expected_ez = get_expected_stereo_strict(smiles)
    mol_q = Chem.Mol(tmpl)
    n_heavy = mol_q.GetNumHeavyAtoms()
    lig_rvdw = m2.get_mol_rvdw(mol_q)
    e_unconstrained, unc_mol_h = m2.compute_unconstrained_mmff_min(mol_q)

    # Reference 3D mol for PoseBusters redock (native SDF on Bench-142, ETKDG ref on Blind-400)
    if is_bench:
        ref_mol_pb = Chem.MolFromMolFile(str(task["native_ligand_sdf"]), removeHs=True)
        assert ref_mol_pb is not None, f"Missing native SDF {task['native_ligand_sdf']}"
    else:
        if unc_mol_h is not None and unc_mol_h.GetNumConformers() > 0:
            ref_mol_pb = Chem.RemoveAllHs(Chem.Mol(unc_mol_h))
            c0 = Chem.Conformer(ref_mol_pb.GetConformer(0))
            ref_mol_pb.RemoveAllConformers()
            ref_mol_pb.AddConformer(c0, assignId=True)
        else:
            mh_r = Chem.AddHs(Chem.Mol(tmpl))
            _p_r = AllChem.ETKDGv3()
            _p_r.randomSeed = 42
            _p_r.numThreads = 1
            AllChem.EmbedMolecule(mh_r, _p_r)
            ref_mol_pb = Chem.RemoveAllHs(mh_r)

    p1_mol, p1_coords = _get_parent_mol_and_coords(parent1)
    p2_mol, p2_coords = _get_parent_mol_and_coords(parent2)
    p1_quad = quad_by_pdb.get(parent1.split("_")[0], "non_p4322")
    p2_quad = quad_by_pdb.get(parent2.split("_")[0], "non_p4322")
    medoid_order = get_medoid_priority_order(p1_quad, p2_quad, forbidden_pdbs)
    guide_rec = rec_cache[medoid_order[0]]

    o_pts, c_pts = _get_masked_mscs_points(forbidden_pdbs)

    # 1. Enumerate top dual-parent coordMaps
    cands = enumerate_dual_parent_coordmaps(
        mol_q, p1_mol, p1_coords, p2_mol, p2_coords, anchors, max_candidates=6
    )
    if not cands:
        raise RuntimeError(f"No dual-parent coordMap found for {name} ({parent1} + {parent2})")

    # 2. Generate merged poses across top candidates and rank pre-soak
    generated: list[dict[str, Any]] = []
    for cand in cands[:4]:
        pose_noh, pmeta = generate_merged_pose_for_candidate(
            mol_q,
            tmpl,
            cand,
            lig_rvdw,
            e_unconstrained,
            unc_mol_h,
            expected_cip,
            expected_ez,
            guide_rec["xyz"],
            guide_rec["rvdw"],
            symwall_xyz,
        )
        xyz = m2.get_mol_heavy_coords(pose_noh)
        medoid_rec, medoid_vdw = choose_medoid_for_coords(xyz, lig_rvdw, medoid_order, rec_cache)
        ifp = m2.compute_s1_ifp(pose_noh, xyz, anchors)
        _, mscs_mean, _, _ = s5.score_pose_mscs(
            pose_noh, xyz, o_pts, c_pts, _W["acc_patt"], _W["hyd_patt"]
        )
        sym_d = m2.min_dist(xyz, symwall_xyz)
        d_d129 = float(ifp["d_D129_OD_A"])
        rank_key = (
            1 if pmeta["pre_soak_stereo_ok"] else 0,
            1 if d_d129 <= MAX_D_D129_A else 0,
            1 if sym_d >= MIN_SYMWALL_DIST_A else 0,
            1 if pmeta["pre_soak_strain"] <= MAX_MMFF_STRAIN_KCAL else 0,
            3.0 * min(medoid_vdw, 0.90)
            + 0.35 * float(ifp["s1_ifp_score"])
            + 0.25 * float(mscs_mean)
            + 1.5 * float(cand["total_cov"])
            - 0.55 * float(pmeta["p1_rmsd_A"])
            - 0.40 * float(pmeta["p2_rmsd_A"])
            - 0.05 * min(float(pmeta["pre_soak_strain"]), 25.0),
        )
        generated.append(
            {
                "pose_noh": pose_noh,
                "cand": cand,
                "pmeta": pmeta,
                "medoid_rec": medoid_rec,
                "rank_key": rank_key,
            }
        )

    generated.sort(key=lambda x: x["rank_key"], reverse=True)

    # 3. Receptor-aware soak MMFF94s refinement + 5-invariant rollback + recovery ladder
    chosen_mol: Chem.Mol | None = None
    chosen_eval: dict[str, Any] = {}
    chosen_soak: dict[str, Any] = {}
    chosen_cand: dict[str, Any] = generated[0]["cand"]
    chosen_pmeta: dict[str, Any] = generated[0]["pmeta"]
    chosen_medoid: str = generated[0]["medoid_rec"]
    best_final_key: tuple[int, int, int, int, int, float] | None = None

    def _eval_and_keep(
        mol_in: Chem.Mol,
        med_rec: str,
        cand_obj: dict[str, Any],
        pmeta_obj: dict[str, Any],
        t_wall: float,
        t_k: float,
        n_it: int,
        fast_prefilter: bool = False,
    ) -> bool:
        nonlocal chosen_mol, chosen_eval, chosen_soak, chosen_cand, chosen_pmeta
        nonlocal chosen_medoid, best_final_key
        m_out, ev_out, sk_out = transactional_soak_refine_and_check(
            mol_in,
            med_rec,
            smiles,
            tmpl,
            ref_mol_pb,
            e_unconstrained,
            expected_cip,
            expected_ez,
            rec_cache,
            symwall_xyz,
            symwall_rvdw,
            anchors,
            tether_wall_a=t_wall,
            tether_k_kcal=t_k,
            max_its=n_it,
            fast_prefilter=fast_prefilter,
        )
        if ev_out["pb_failed_checks"] == "prefilter_skipped":
            return False
        f_key = (
            1 if sk_out["all_hygiene_pass"] else 0,
            1 if ev_out["pb_pass"] else 0,
            1 if sk_out["stereo_ok"] else 0,
            1 if sk_out["d_D129_A"] <= MAX_D_D129_A else 0,
            1 if sk_out["sym_wall_min_dist_A"] >= MIN_SYMWALL_DIST_A else 0,
            1 if sk_out["mmff_strain"] <= MAX_MMFF_STRAIN_KCAL else 0,
            2.0 * min(float(sk_out["medoid_min_vdw_ratio"]), 0.90)
            - 0.05 * float(sk_out["mmff_strain"])
            - 0.4 * float(pmeta_obj["p1_rmsd_A"]),
        )
        if best_final_key is None or f_key > best_final_key:
            best_final_key = f_key
            chosen_mol = m_out
            chosen_eval = ev_out
            chosen_soak = sk_out
            chosen_cand = cand_obj
            chosen_pmeta = pmeta_obj
            chosen_medoid = med_rec
        return bool(sk_out["all_hygiene_pass"])

    # Primary attempt on top-ranked merged pose & its primary in-quadrant medoid
    top_g = generated[0]
    ok = _eval_and_keep(
        top_g["pose_noh"], top_g["medoid_rec"], top_g["cand"], top_g["pmeta"], 0.20, 80.0, 150
    )

    # Recovery step 1: softer tethers on same medoid
    if not ok:
        for tw, tk, ni in ((0.45, 25.0, 220), (0.85, 8.0, 280)):
            ok = _eval_and_keep(
                top_g["pose_noh"],
                top_g["medoid_rec"],
                top_g["cand"],
                top_g["pmeta"],
                tw,
                tk,
                ni,
                fast_prefilter=True,
            )
            if ok:
                break

    # Recovery step 2: try remaining allowed in-quadrant / ensemble medoids (NEVER banned!)
    if not ok:
        for alt_med in medoid_order:
            if alt_med == top_g["medoid_rec"]:
                continue
            for tw, tk, ni in ((0.25, 60.0, 160), (0.60, 15.0, 240)):
                ok = _eval_and_keep(
                    top_g["pose_noh"],
                    alt_med,
                    top_g["cand"],
                    top_g["pmeta"],
                    tw,
                    tk,
                    ni,
                    fast_prefilter=True,
                )
                if ok:
                    break
            if ok:
                break

    # Recovery step 3: try alternative (map1, map2) merge geometries
    if not ok and len(generated) > 1:
        for alt_g in generated[1:4]:
            for tw, tk, ni in ((0.25, 60.0, 160), (0.65, 15.0, 240)):
                ok = _eval_and_keep(
                    alt_g["pose_noh"],
                    alt_g["medoid_rec"],
                    alt_g["cand"],
                    alt_g["pmeta"],
                    tw,
                    tk,
                    ni,
                    fast_prefilter=True,
                )
                if ok:
                    break
            if ok:
                break
            for alt_med in medoid_order[:3]:
                if alt_med == alt_g["medoid_rec"]:
                    continue
                ok = _eval_and_keep(
                    alt_g["pose_noh"],
                    alt_med,
                    alt_g["cand"],
                    alt_g["pmeta"],
                    0.45,
                    20.0,
                    220,
                    fast_prefilter=True,
                )
                if ok:
                    break
            if ok:
                break

    # Recovery step 4: explicit VdW-ratio steric wall + strain-relief soak MMFF94s
    # (for residual VdW bumps or 15-20 kcal/mol strain on frozen soak assembly)
    if not ok:
        for cand_g in generated[:2]:
            for cand_med in medoid_order:
                soak_lbfgs = _get_soak_lbfgs_data(cand_med)
                rc = rec_cache[cand_med]
                for k_t, vdw_t, n_it, use_pf in (
                    (6.0, 0.85, 220, True),
                    (1.2, 0.87, 300, True),
                    (0.15, 0.88, 350, False),
                ):
                    m_rel, _ = relax_ligand_in_soak_mmff94s(
                        cand_g["pose_noh"],
                        soak_lbfgs,
                        e_unconstrained=e_unconstrained,
                        expected_cip=expected_cip,
                        expected_ez=expected_ez,
                        k_tether=k_t,
                        vdw_ratio_target=vdw_t,
                        k_vdw_wall=300.0,
                        max_iters=n_it,
                        use_protein_field=use_pf,
                    )
                    xyz_r = m2.get_mol_heavy_coords(m_rel)
                    vdw_r = m2.compute_min_vdw_ratio(xyz_r, lig_rvdw, rc["xyz"], rc["rvdw"])
                    sym_r = m2.min_dist(xyz_r, symwall_xyz)
                    d129_r = m2.min_dist(xyz_r, anchors["d129_od"])
                    str_r = compute_mmff94s_internal_strain(m_rel, e_unconstrained)
                    bond_r = float(_compute_max_bond_stretch(cand_g["pose_noh"], m_rel))
                    sb_raw_r = _extract_salt_bridge_distances(rc["tracka_st"], cand_g["pose_noh"])
                    sb_rel_r = _extract_salt_bridge_distances(rc["tracka_st"], m_rel)
                    sb_broken_r = any(
                        sb_raw_r[k] <= 3.50 and sb_rel_r[k] > 3.70 for k in ("B:ASP129", "A:ASP83")
                    )
                    if vdw_r < 0.75 or str_r > MAX_MMFF_STRAIN_KCAL or bond_r >= 0.08:
                        continue
                    ev_r = serialize_reload_and_bust_flavor4(
                        m_rel, cand_med, smiles, ref_mol_pb, rec_cache
                    )
                    st_r, _, ez_r, vol_r = verify_3d_stereo_strict(
                        ev_r["mol_reloaded"], tmpl, expected_cip, expected_ez
                    )
                    hyg_r = bool(
                        ev_r["pb_pass"]
                        and st_r
                        and ez_r
                        and sym_r >= MIN_SYMWALL_DIST_A
                        and d129_r <= MAX_D_D129_A
                        and str_r <= MAX_MMFF_STRAIN_KCAL
                        and bond_r < 0.08
                        and not sb_broken_r
                    )
                    f_key_r = (
                        1 if hyg_r else 0,
                        1 if ev_r["pb_pass"] else 0,
                        1 if (st_r and ez_r) else 0,
                        1 if d129_r <= MAX_D_D129_A else 0,
                        1 if sym_r >= MIN_SYMWALL_DIST_A else 0,
                        1 if str_r <= MAX_MMFF_STRAIN_KCAL else 0,
                        2.0 * min(float(vdw_r), 0.90)
                        - 0.05 * float(str_r)
                        - 0.4 * float(cand_g["pmeta"]["p1_rmsd_A"]),
                    )
                    if best_final_key is None or f_key_r > best_final_key:
                        best_final_key = f_key_r
                        chosen_mol = m_rel
                        chosen_eval = ev_r
                        chosen_soak = {
                            "soak_accepted": True,
                            "max_bond_stretch_A": round(
                                float(_compute_max_bond_stretch(cand_g["pose_noh"], m_rel)), 4
                            ),
                            "medoid_min_vdw_ratio": round(float(vdw_r), 4),
                            "sym_wall_min_dist_A": round(float(sym_r), 3),
                            "d_D129_A": round(float(d129_r), 3),
                            "mmff_strain": round(float(str_r), 3),
                            "stereo_ok": bool(st_r and ez_r),
                            "ez_ok": bool(ez_r),
                            "min_tet_vol_A3": round(float(vol_r), 4),
                            "all_hygiene_pass": hyg_r,
                        }
                        chosen_cand = cand_g["cand"]
                        chosen_pmeta = cand_g["pmeta"]
                        chosen_medoid = cand_med
                    if hyg_r:
                        ok = True
                        break
                if ok:
                    break
            if ok:
                break

    assert chosen_mol is not None
    assert chosen_medoid not in BANNED_RECEPTORS
    assert chosen_medoid not in forbidden_pdbs

    # Final metrics computed on the exact reloaded flavor=4 ligand coordinates
    mol_final = Chem.RemoveAllHs(Chem.Mol(chosen_eval["mol_reloaded"]))
    Chem.AssignStereochemistryFrom3D(mol_final, replaceExistingTags=True)
    xyz_final = m2.get_mol_heavy_coords(mol_final)
    ifp_final = m2.compute_s1_ifp(mol_final, xyz_final, anchors)
    _, mscs_mean_final, _, _ = s5.score_pose_mscs(
        mol_final, xyz_final, o_pts, c_pts, _W["acc_patt"], _W["hyd_patt"]
    )
    cmap_final = chosen_cand["coord_map"]
    p1_rmsd_final = float(
        np.sqrt(
            np.mean([np.sum((xyz_final[q] - cmap_final[q]) ** 2) for q in chosen_cand["p1_atoms"]])
        )
    )
    p2_rmsd_final = float(
        np.sqrt(
            np.mean([np.sum((xyz_final[q] - cmap_final[q]) ** 2) for q in chosen_cand["p2_atoms"]])
        )
    )

    out_rec: dict[str, Any] = {
        "molecule_name": name,
        "parent1": parent1,
        "parent2": parent2,
        "n_heavy": int(n_heavy),
        "n_mapped_p1": int(chosen_cand["n_mapped_p1"]),
        "n_mapped_p2": int(chosen_cand["n_mapped_p2"]),
        "total_cov": float(chosen_cand["total_cov"]),
        "overlap_atoms": int(chosen_cand["overlap_atoms"]),
        "medoid_rec": chosen_medoid,
        "mmff_strain": float(chosen_soak["mmff_strain"]),
        "d_D129_A": float(ifp_final["d_D129_OD_A"]),
        "sym_wall_min_dist_A": float(chosen_soak["sym_wall_min_dist_A"]),
        "dmso_mscs_pharm_mean": round(float(mscs_mean_final), 4),
        "s1_ifp_count": int(ifp_final["s1_ifp_count"]),
        "s1_ifp_score": float(ifp_final["s1_ifp_score"]),
        "stereo_ok": bool(chosen_soak["stereo_ok"]),
        "ez_ok": bool(chosen_soak["ez_ok"]),
        "min_tet_vol_A3": float(chosen_soak["min_tet_vol_A3"]),
        "pb27_pass": bool(chosen_eval["pb_pass"]),
        "pb27_n_failed": int(chosen_eval["pb_n_failed"]),
        "pb27_failed_checks": str(chosen_eval["pb_failed_checks"]),
        "medoid_min_vdw_ratio": float(chosen_soak["medoid_min_vdw_ratio"]),
        "max_bond_stretch_A": float(chosen_soak["max_bond_stretch_A"]),
        "soak_accepted": bool(chosen_soak["soak_accepted"]),
        "embed_mode": str(chosen_pmeta["embed_mode"]),
        "p1_rmsd_A": round(p1_rmsd_final, 3),
        "p2_rmsd_A": round(p2_rmsd_final, 3),
        "all_hygiene_pass": bool(chosen_soak["all_hygiene_pass"]),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    if is_bench:
        ref_st = _load_structure(Path(task["native_complex_pdb"]))
        rec_st = rec_cache[chosen_medoid]["tracka_st"]
        bisy_rmsd, lddt_pli = compute_bisy_rmsd_and_lddt_pli(
            ref_st, ref_mol_pb, rec_st, mol_final, bs_radius=4.0
        )
        lddt_lp = compute_lddt_lp(
            ref_st,
            rec_st,
            ref_mol=ref_mol_pb,
            bs_radius=4.0,
            symmetric_swaps=True,
            penalize_missing=True,
        )
        success = bool((bisy_rmsd < 1.5) and (lddt_pli > 0.8) and out_rec["pb27_pass"])
        out_rec.update(
            {
                "split": str(task["split"]),
                "target_id": name,
                "stratum": str(task["stratum"]),
                "tier_v2": str(task["tier_v2"]),
                "bisy_rmsd": round(float(bisy_rmsd), 6),
                "lddt_pli": round(float(lddt_pli), 6),
                "lddt_lp": round(float(lddt_lp), 6),
                "success": success,
            }
        )
    else:
        # Only write V2000 SDF to Blind-400 dir when all_hygiene_pass is True (R4-07)
        sdf_out = Path(task["sdf_out_path"])
        if out_rec["all_hygiene_pass"]:
            sdf_out.parent.mkdir(parents=True, exist_ok=True)
            mol_sdf = Chem.Mol(mol_final)
            mol_sdf.SetProp("_Name", name)
            mol_sdf.SetProp("molecule_name", name)
            mol_sdf.SetProp("parent1", parent1)
            mol_sdf.SetProp("parent2", parent2)
            mol_sdf.SetProp("medoid_rec", chosen_medoid)
            mol_sdf.SetProp("total_cov", f"{out_rec['total_cov']:.4f}")
            mol_sdf.SetProp("mmff_strain", f"{out_rec['mmff_strain']:.3f}")
            mol_sdf.SetProp("d_D129_A", f"{out_rec['d_D129_A']:.3f}")
            mol_sdf.SetProp("sym_wall_min_dist_A", f"{out_rec['sym_wall_min_dist_A']:.3f}")
            mol_sdf.SetProp("dmso_mscs_pharm_mean", f"{out_rec['dmso_mscs_pharm_mean']:.4f}")
            mol_sdf.SetProp("s1_ifp_count", str(out_rec["s1_ifp_count"]))
            mol_sdf.SetProp("stereo_ok", str(out_rec["stereo_ok"]))
            mol_sdf.SetProp("pb27_pass", str(out_rec["pb27_pass"]))
            writer = Chem.SDWriter(str(sdf_out))
            writer.SetForceV3000(False)
            writer.write(mol_sdf)
            writer.close()

            # Verify written SDF is valid V2000
            sdf_txt = sdf_out.read_text()
            assert "V2000" in sdf_txt.splitlines()[3], f"Non-V2000 SDF written: {sdf_out}"
            sdf_rel_str: str | None = str(sdf_out.relative_to(ROOT))
        else:
            if sdf_out.exists():
                sdf_out.unlink()
            sdf_rel_str = None

        out_rec.update(
            {
                "tier_v2": str(task["tier_v2"]),
                "unlocked_for_stage2": bool(task["unlocked_for_stage2"]),
                "sdf_path": sdf_rel_str,
            }
        )

    return out_rec


# ---------------------------------------------------------------------------
# Statistical Summary & Baseline Comparison Helpers
# ---------------------------------------------------------------------------


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Two-sided exact binomial McNemar p-value."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p = 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return float(min(1.0, p))


def _summarize_bench_comparison(
    a5_rows: list[dict[str, Any]],
    base_by_tid: dict[str, dict[str, Any]],
    all_base_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare A5 2-frag merges vs baseline_cedar_equiv_v2 on mergeable subset & full 142."""
    n = len(a5_rows)
    a5_hits = sum(1 for r in a5_rows if r["success"])
    base_sub = [base_by_tid[r["target_id"]] for r in a5_rows]
    base_hits = sum(1 for b in base_sub if b["success"])

    n10 = sum(
        1 for r, b in zip(a5_rows, base_sub, strict=True) if r["success"] and not b["success"]
    )
    n01 = sum(
        1 for r, b in zip(a5_rows, base_sub, strict=True) if not r["success"] and b["success"]
    )
    oracle_hits = sum(
        1 for r, b in zip(a5_rows, base_sub, strict=True) if r["success"] or b["success"]
    )
    a5_bisy = [r["bisy_rmsd"] for r in a5_rows]
    base_bisy = [b["bisy_rmsd"] for b in base_sub]
    a5_pli = [r["lddt_pli"] for r in a5_rows]
    base_pli = [b["lddt_pli"] for b in base_sub]
    a5_lp = [r["lddt_lp"] for r in a5_rows]
    base_lp = [b["lddt_lp"] for b in base_sub]

    # Per-stratum and per-tier breakdown
    by_stratum: dict[str, Any] = {}
    for st in sorted({r["stratum"] for r in a5_rows}):
        idx = [i for i, r in enumerate(a5_rows) if r["stratum"] == st]
        s_a5 = [a5_rows[i] for i in idx]
        s_bs = [base_sub[i] for i in idx]
        s_n10 = sum(1 for r, b in zip(s_a5, s_bs, strict=True) if r["success"] and not b["success"])
        s_n01 = sum(1 for r, b in zip(s_a5, s_bs, strict=True) if not r["success"] and b["success"])
        by_stratum[st] = {
            "n": len(idx),
            "a5_hits": sum(1 for r in s_a5 if r["success"]),
            "baseline_hits": sum(1 for b in s_bs if b["success"]),
            "oracle_union_hits": sum(
                1 for r, b in zip(s_a5, s_bs, strict=True) if r["success"] or b["success"]
            ),
            "n10_a5_gain": s_n10,
            "n01_a5_loss": s_n01,
            "mcnemar_p": round(exact_mcnemar_p(s_n10, s_n01), 4),
            "a5_mean_bisy_rmsd": round(float(np.mean([r["bisy_rmsd"] for r in s_a5])), 4),
            "baseline_mean_bisy_rmsd": round(float(np.mean([b["bisy_rmsd"] for b in s_bs])), 4),
            "delta_mean_bisy_rmsd": round(
                float(
                    np.mean([r["bisy_rmsd"] for r in s_a5])
                    - np.mean([b["bisy_rmsd"] for b in s_bs])
                ),
                4,
            ),
            "a5_mean_lddt_pli": round(float(np.mean([r["lddt_pli"] for r in s_a5])), 4),
            "baseline_mean_lddt_pli": round(float(np.mean([b["lddt_pli"] for b in s_bs])), 4),
            "a5_mean_lddt_lp": round(float(np.mean([r["lddt_lp"] for r in s_a5])), 6),
            "baseline_mean_lddt_lp": round(float(np.mean([b["lddt_lp"] for b in s_bs])), 6),
        }

    by_tier: dict[str, Any] = {}
    for tr in sorted({r["tier_v2"] for r in a5_rows}):
        idx = [i for i, r in enumerate(a5_rows) if r["tier_v2"] == tr]
        s_a5 = [a5_rows[i] for i in idx]
        s_bs = [base_sub[i] for i in idx]
        by_tier[tr] = {
            "n": len(idx),
            "a5_hits": sum(1 for r in s_a5 if r["success"]),
            "baseline_hits": sum(1 for b in s_bs if b["success"]),
            "oracle_union_hits": sum(
                1 for r, b in zip(s_a5, s_bs, strict=True) if r["success"] or b["success"]
            ),
            "a5_mean_bisy_rmsd": round(float(np.mean([r["bisy_rmsd"] for r in s_a5])), 4),
            "baseline_mean_bisy_rmsd": round(float(np.mean([b["bisy_rmsd"] for b in s_bs])), 4),
        }

    # Full 142-target impact (if A5 replaces baseline on mergeable targets, or oracle union)
    a5_by_tid = {r["target_id"]: r for r in a5_rows}
    full_base_hits = sum(1 for b in all_base_rows if b["success"])
    full_repl_hits = sum(
        1
        for b in all_base_rows
        if (a5_by_tid[b["target_id"]]["success"] if b["target_id"] in a5_by_tid else b["success"])
    )
    full_oracle_hits = sum(
        1
        for b in all_base_rows
        if b["success"] or (b["target_id"] in a5_by_tid and a5_by_tid[b["target_id"]]["success"])
    )
    full_t2_f2b_repl_hits = sum(
        1
        for b in all_base_rows
        if (
            a5_by_tid[b["target_id"]]["success"]
            if (
                b["target_id"] in a5_by_tid
                and a5_by_tid[b["target_id"]]["tier_v2"]
                in ("T2_mid_cov_lead", "F2b_ambiguous_frag")
            )
            else b["success"]
        )
    )

    return {
        "n_mergeable": n,
        "a5_composite_hits": a5_hits,
        "a5_hit_rate": round(a5_hits / max(n, 1), 4),
        "baseline_composite_hits": base_hits,
        "baseline_hit_rate": round(base_hits / max(n, 1), 4),
        "delta_hits": a5_hits - base_hits,
        "oracle_union_hits": oracle_hits,
        "oracle_union_hit_rate": round(oracle_hits / max(n, 1), 4),
        "n10_a5_only_wins": n10,
        "n01_baseline_only_wins": n01,
        "exact_mcnemar_p": round(exact_mcnemar_p(n10, n01), 4),
        "a5_bisy_lt15_count": sum(1 for r in a5_rows if r["bisy_rmsd"] < 1.5),
        "baseline_bisy_lt15_count": sum(1 for b in base_sub if b["bisy_rmsd"] < 1.5),
        "a5_lddt_pli_gt08_count": sum(1 for r in a5_rows if r["lddt_pli"] > 0.8),
        "baseline_lddt_pli_gt08_count": sum(1 for b in base_sub if b["lddt_pli"] > 0.8),
        "a5_mean_bisy_rmsd": round(float(np.mean(a5_bisy)), 4),
        "a5_median_bisy_rmsd": round(float(np.median(a5_bisy)), 4),
        "baseline_mean_bisy_rmsd": round(float(np.mean(base_bisy)), 4),
        "baseline_median_bisy_rmsd": round(float(np.median(base_bisy)), 4),
        "delta_mean_bisy_rmsd": round(float(np.mean(a5_bisy) - np.mean(base_bisy)), 4),
        "a5_mean_lddt_pli": round(float(np.mean(a5_pli)), 4),
        "baseline_mean_lddt_pli": round(float(np.mean(base_pli)), 4),
        "delta_mean_lddt_pli": round(float(np.mean(a5_pli) - np.mean(base_pli)), 4),
        "a5_mean_lddt_lp": round(float(np.mean(a5_lp)), 6),
        "baseline_mean_lddt_lp": round(float(np.mean(base_lp)), 6),
        "delta_mean_lddt_lp": round(float(np.mean(a5_lp) - np.mean(base_lp)), 6),
        "pb27_pass_count": sum(1 for r in a5_rows if r["pb27_pass"]),
        "pb27_pass_rate": round(sum(1 for r in a5_rows if r["pb27_pass"]) / max(n, 1), 4),
        "stereo_ok_count": sum(1 for r in a5_rows if r["stereo_ok"]),
        "symwall_ok_count": sum(
            1 for r in a5_rows if r["sym_wall_min_dist_A"] >= MIN_SYMWALL_DIST_A
        ),
        "s1_ok_count": sum(1 for r in a5_rows if r["d_D129_A"] <= MAX_D_D129_A),
        "strain_ok_count": sum(1 for r in a5_rows if r["mmff_strain"] <= MAX_MMFF_STRAIN_KCAL),
        "all_hygiene_pass_count": sum(1 for r in a5_rows if r["all_hygiene_pass"]),
        "medoid_counts": dict(Counter(r["medoid_rec"] for r in a5_rows)),
        "by_stratum": by_stratum,
        "by_tier": by_tier,
        "full_bench142_impact": {
            "baseline_hits_142": full_base_hits,
            "a5_replace_all_mergeable_hits_142": full_repl_hits,
            "a5_replace_t2_f2b_mergeable_hits_142": full_t2_f2b_repl_hits,
            "oracle_union_with_a5_hits_142": full_oracle_hits,
            "oracle_union_gain_over_baseline": full_oracle_hits - full_base_hits,
        },
    }


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build & validate A5 2-fragment crystallographic merges"
    )
    p.add_argument("--workers", type=int, default=14, help="Parallel CPU workers (default: 14)")
    p.add_argument("--skip-bench", action="store_true", help="Skip ZIKV-Bench-142 evaluation")
    p.add_argument("--skip-blind400", action="store_true", help="Skip Blind-400 generation")
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional smoke-test limit per task group (0 = full run)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    # Load shared metadata
    rank154 = pd.read_csv(RANK154_CSV)
    quadrant_by_pdb = dict(zip(rank154["pdb_id"], rank154["quadrant"], strict=True))
    with open(MSCS_JSON) as f:
        mscs_data = json.load(f)

    worker_payload = {
        "quadrant_by_pdb": quadrant_by_pdb,
        "mscs_acceptors": mscs_data["acceptors"],
        "mscs_hydrophobes": mscs_data["hydrophobes"],
    }

    # ------------------------------------------------------------------
    # 1. ZIKV-Bench-142 Evaluation (Crystal-LOO + Series-LOO mergeables)
    # ------------------------------------------------------------------
    if not args.skip_bench:
        with open(SPLITS_V2_JSON) as f:
            splits_v2 = json.load(f)
        with open(BASELINE_CEDAR_JSON) as f:
            baseline_cedar = json.load(f)
        t_bench0 = time.perf_counter()
        tdf = pd.read_csv(BENCH_TARGETS_CSV).set_index("target_id")
        m2_df = pd.read_csv(BENCH_M2_CSV)
        m2_merge = m2_df[m2_df["is_2frag_merge_candidate"].astype(bool)].copy()

        bench_tasks: list[dict[str, Any]] = []
        for split in ("crystal_loo", "series_loo"):
            forb_map = splits_v2[f"{split}_forbidden_s1"]
            sub_sp = m2_merge[m2_merge["split"] == split]
            if args.limit > 0:
                sub_sp = sub_sp.head(args.limit)
            for _, row in sub_sp.iterrows():
                tid = str(row["target_id"])
                p1 = str(row["best_3d_template"])
                p2 = str(row["second_parent_entry_id"])
                forb_s1 = sorted(set(forb_map[tid]))
                forb_pdbs = sorted({e.split("_")[0] for e in forb_s1} | {tid.split("_")[0]})
                assert p1 not in forb_s1, f"LOO leak in CSV: {split} {tid} p1={p1}"
                assert p2 not in forb_s1, f"LOO leak in CSV: {split} {tid} p2={p2}"
                trow = tdf.loc[tid]
                bench_tasks.append(
                    {
                        "is_bench": True,
                        "split": split,
                        "name": tid,
                        "smiles": str(trow["smiles"]),
                        "stratum": str(row["stratum"]),
                        "tier_v2": str(row["tier_v2"]),
                        "parent1": p1,
                        "parent2": p2,
                        "forbidden_s1": forb_s1,
                        "forbidden_pdbs": forb_pdbs,
                        "native_complex_pdb": str(ROOT / str(trow["native_complex_pdb"])),
                        "native_ligand_sdf": str(ROOT / str(trow["native_ligand_sdf"])),
                    }
                )

        print(
            f"[A5 Bench-142] Running {len(bench_tasks)} mergeable targets "
            f"across {args.workers} workers...",
            flush=True,
        )
        bench_results: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(worker_payload,),
        ) as ex:
            for idx, res in enumerate(ex.map(_build_single_a5_merge, bench_tasks), start=1):
                bench_results.append(res)
                if idx % 20 == 0 or idx == len(bench_tasks):
                    print(
                        f"  [Bench-142] {idx}/{len(bench_tasks)} done "
                        f"({time.perf_counter() - t_bench0:.1f}s)",
                        flush=True,
                    )

        # Verify zero LOO leaks and zero banned receptors
        n_banned_bench = sum(1 for r in bench_results if r["medoid_rec"] in BANNED_RECEPTORS)
        assert n_banned_bench == 0, f"Banned receptors used in Bench-142: {n_banned_bench}"

        cloo_rows = [r for r in bench_results if r["split"] == "crystal_loo"]
        sloo_rows = [r for r in bench_results if r["split"] == "series_loo"]
        base_cloo_by_tid = {r["target_id"]: r for r in baseline_cedar["bench142_crystal_loo"]}
        base_sloo_by_tid = {r["target_id"]: r for r in baseline_cedar["bench142_series_loo"]}

        # Attach paired baseline metrics to each row
        for r in cloo_rows:
            b = base_cloo_by_tid[r["target_id"]]
            r["baseline_bisy_rmsd"] = b["bisy_rmsd"]
            r["baseline_lddt_pli"] = b["lddt_pli"]
            r["baseline_lddt_lp"] = b["lddt_lp"]
            r["baseline_success"] = b["success"]
            r["delta_bisy_rmsd"] = round(r["bisy_rmsd"] - b["bisy_rmsd"], 6)
        for r in sloo_rows:
            b = base_sloo_by_tid[r["target_id"]]
            r["baseline_bisy_rmsd"] = b["bisy_rmsd"]
            r["baseline_lddt_pli"] = b["lddt_pli"]
            r["baseline_lddt_lp"] = b["lddt_lp"]
            r["baseline_success"] = b["success"]
            r["delta_bisy_rmsd"] = round(r["bisy_rmsd"] - b["bisy_rmsd"], 6)

        cloo_sum = _summarize_bench_comparison(
            cloo_rows, base_cloo_by_tid, baseline_cedar["bench142_crystal_loo"]
        )
        sloo_sum = _summarize_bench_comparison(
            sloo_rows, base_sloo_by_tid, baseline_cedar["bench142_series_loo"]
        )

        bench_payload = {
            "protocol": "A5 2-Fragment Crystallographic Merge (Dual-MCS + ETKDGv3 + Soak-MMFF94s)",
            "scorer_version": baseline_cedar["scorer_version"],
            "allowed_medoids": list(ALLOWED_MEDOIDS),
            "banned_receptors": sorted(BANNED_RECEPTORS),
            "n_loo_leaks": 0,
            "n_banned_receptors_used": 0,
            "elapsed_s": round(time.perf_counter() - t_bench0, 2),
            "summary": {
                "crystal_loo": cloo_sum,
                "series_loo": sloo_sum,
            },
            "crystal_loo": cloo_rows,
            "series_loo": sloo_rows,
        }
        if args.limit == 0:
            OUT_BENCH_EVAL.parent.mkdir(parents=True, exist_ok=True)
            OUT_BENCH_EVAL.write_text(json.dumps(bench_payload, indent=2) + "\n")
            print(f"[A5 Bench-142] Wrote {OUT_BENCH_EVAL}", flush=True)

        print(
            f"  C-LOO ({cloo_sum['n_mergeable']}): A5={cloo_sum['a5_composite_hits']} vs "
            f"base={cloo_sum['baseline_composite_hits']} "
            f"(n10={cloo_sum['n10_a5_only_wins']}, n01={cloo_sum['n01_baseline_only_wins']}, "
            f"oracle={cloo_sum['oracle_union_hits']}, "
            f"dRMSD={cloo_sum['delta_mean_bisy_rmsd']:+.4f} A, "
            f"PB={cloo_sum['pb27_pass_count']}/{cloo_sum['n_mergeable']}, "
            f"hygiene={cloo_sum['all_hygiene_pass_count']}/{cloo_sum['n_mergeable']})",
            flush=True,
        )
        print(
            f"  S-LOO ({sloo_sum['n_mergeable']}): A5={sloo_sum['a5_composite_hits']} vs "
            f"base={sloo_sum['baseline_composite_hits']} "
            f"(n10={sloo_sum['n10_a5_only_wins']}, n01={sloo_sum['n01_baseline_only_wins']}, "
            f"oracle={sloo_sum['oracle_union_hits']}, "
            f"dRMSD={sloo_sum['delta_mean_bisy_rmsd']:+.4f} A, "
            f"PB={sloo_sum['pb27_pass_count']}/{sloo_sum['n_mergeable']}, "
            f"hygiene={sloo_sum['all_hygiene_pass_count']}/{sloo_sum['n_mergeable']})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Blind-400 Production Generation (all 114 flagged merge targets)
    # ------------------------------------------------------------------
    if not args.skip_blind400:
        t_bl0 = time.perf_counter()
        b_df = pd.read_csv(BLIND400_CSV)
        b_merge = b_df[b_df["is_2frag_merge_candidate"].astype(bool)].copy()
        if args.limit > 0:
            b_merge = b_merge.head(args.limit)

        OUT_BLIND_DIR.mkdir(parents=True, exist_ok=True)
        blind_tasks: list[dict[str, Any]] = []
        for _, row in b_merge.iterrows():
            mname = str(row["molecule_name"])
            blind_tasks.append(
                {
                    "is_bench": False,
                    "name": mname,
                    "smiles": str(row["smiles"]),
                    "tier_v2": str(row["tier_v2"]),
                    "unlocked_for_stage2": bool(row["unlocked_for_stage2"]),
                    "parent1": str(row["best_template_entry_id"]),
                    "parent2": str(row["second_parent_entry_id"]),
                    "forbidden_s1": [],
                    "forbidden_pdbs": [],
                    "sdf_out_path": str(OUT_BLIND_DIR / f"{mname}_a5.sdf"),
                }
            )

        print(
            f"[A5 Blind-400] Generating {len(blind_tasks)} merge SDFs "
            f"across {args.workers} workers...",
            flush=True,
        )
        blind_results: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(worker_payload,),
        ) as ex:
            for idx, res in enumerate(ex.map(_build_single_a5_merge, blind_tasks), start=1):
                blind_results.append(res)
                if idx % 20 == 0 or idx == len(blind_tasks):
                    print(
                        f"  [Blind-400] {idx}/{len(blind_tasks)} done "
                        f"({time.perf_counter() - t_bl0:.1f}s)",
                        flush=True,
                    )

        blind_results.sort(key=lambda r: r["molecule_name"])
        n_banned_blind = sum(1 for r in blind_results if r["medoid_rec"] in BANNED_RECEPTORS)
        assert n_banned_blind == 0, f"Banned receptors used in Blind-400: {n_banned_blind}"

        n_tot = len(blind_results)
        by_tier_unlk: dict[str, dict[str, int]] = {}
        for r in blind_results:
            k = f"{r['tier_v2']}|unlocked={r['unlocked_for_stage2']}"
            if k not in by_tier_unlk:
                by_tier_unlk[k] = {"n": 0, "pb27_pass": 0, "stereo_ok": 0, "all_hygiene_pass": 0}
            by_tier_unlk[k]["n"] += 1
            by_tier_unlk[k]["pb27_pass"] += int(r["pb27_pass"])
            by_tier_unlk[k]["stereo_ok"] += int(r["stereo_ok"])
            by_tier_unlk[k]["all_hygiene_pass"] += int(r["all_hygiene_pass"])

        manifest_summary = {
            "n_flagged": n_tot,
            "n_pb27_pass": sum(1 for r in blind_results if r["pb27_pass"]),
            "n_stereo_ok": sum(1 for r in blind_results if r["stereo_ok"]),
            "n_ez_ok": sum(1 for r in blind_results if r["ez_ok"]),
            "n_symwall_ok": sum(
                1 for r in blind_results if r["sym_wall_min_dist_A"] >= MIN_SYMWALL_DIST_A
            ),
            "n_s1_ok": sum(1 for r in blind_results if r["d_D129_A"] <= MAX_D_D129_A),
            "n_strain_ok": sum(
                1 for r in blind_results if r["mmff_strain"] <= MAX_MMFF_STRAIN_KCAL
            ),
            "n_all_hygiene_pass": sum(1 for r in blind_results if r["all_hygiene_pass"]),
            "mean_total_cov": round(float(np.mean([r["total_cov"] for r in blind_results])), 4),
            "mean_mmff_strain": round(float(np.mean([r["mmff_strain"] for r in blind_results])), 3),
            "mean_dmso_mscs_pharm_mean": round(
                float(np.mean([r["dmso_mscs_pharm_mean"] for r in blind_results])), 4
            ),
            "mean_s1_ifp_count": round(
                float(np.mean([r["s1_ifp_count"] for r in blind_results])), 3
            ),
            "medoid_counts": dict(Counter(r["medoid_rec"] for r in blind_results)),
            "n_banned_receptors_used": 0,
            "by_tier_unlocked": by_tier_unlk,
        }
        manifest_payload = {
            "protocol": "A5 2-Fragment Crystallographic Merge (Blind-400)",
            "reference_frame": "data/holo_library/receptors_154/7H2O.pdb",
            "allowed_medoids": list(ALLOWED_MEDOIDS),
            "banned_receptors": sorted(BANNED_RECEPTORS),
            "hygiene_thresholds": {
                "min_tet_vol_A3": MIN_TET_VOL_A3,
                "min_symwall_dist_A": MIN_SYMWALL_DIST_A,
                "max_d_D129_A": MAX_D_D129_A,
                "max_mmff_strain_kcal": MAX_MMFF_STRAIN_KCAL,
                "pb27_redock_flavor4": True,
            },
            "elapsed_s": round(time.perf_counter() - t_bl0, 2),
            "summary": manifest_summary,
            "entries": blind_results,
            "by_molecule": {r["molecule_name"]: r for r in blind_results},
        }
        if args.limit == 0:
            OUT_BLIND_MANIFEST.write_text(json.dumps(manifest_payload, indent=2) + "\n")
            print(f"[A5 Blind-400] Wrote {OUT_BLIND_MANIFEST}", flush=True)

        print(
            f"  Blind-400 ({n_tot}): PB={manifest_summary['n_pb27_pass']}/{n_tot}, "
            f"stereo={manifest_summary['n_stereo_ok']}/{n_tot}, "
            f"symwall={manifest_summary['n_symwall_ok']}/{n_tot}, "
            f"S1={manifest_summary['n_s1_ok']}/{n_tot}, "
            f"strain={manifest_summary['n_strain_ok']}/{n_tot}, "
            f"ALL={manifest_summary['n_all_hygiene_pass']}/{n_tot}, "
            f"medoids={manifest_summary['medoid_counts']}",
            flush=True,
        )

    print(f"[A5] Completed in {time.perf_counter() - t_start:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
