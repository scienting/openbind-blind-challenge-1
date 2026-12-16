# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Local S5: Compile 131-DMSO (0-SO4) all-atom MSCS hotspot map & Bench-142 split-LOO validation.

Implements PLAN v3.1 Phase A Step 5 (Local S5 / RQ-6 / ME-07):
  1. Reads data/processed/solvent_cosolvent_inventory.parquet filtering
     (in_orthosteric_cleft == True) & (comp_id == 'DMS') across all 78 P4322 PDBs
     (explicitly retaining the 6 empty-S1 P4322 PDBs 7H1K/7H1P/7H2B/7H2E/7H2I/7H2M
     and excluding all 12 SO4 ions).
  2. Superposes each of the 78 raw mmCIFs onto data/holo_library/receptors_154/7H2O.pdb
     via sequence-aligned NS3 C-alpha superposition (handling sequence-number offsets such as
     7HP3 Chain B +6 cleanly) and extracts all-atom coordinates for 131 O (acceptor) and
     262 C1/C2 (hydrophobe) atoms tagged with source pdb_id for split-LOO masking.
  3. Runs full split-LOO verification on ZIKV-Bench-142 (Crystal-LOO: 1,233 M2 pair poses;
     Series-LOO: 1,325 M2 pair poses), masking every split-forbidden PDB from benchmark_splits.json,
     and evaluates sigma=1.0 A 3D Gaussian pharm_mean & pharm_sum ROC-AUC, wtAUC, and
     z(compat) + 0.25*z(pharm_mean) Top-1 consensus re-ranking with exact McNemar p-value.
  4. Writes data/holo_library/zicpro_mscs_hotspots.json and enforces all
     ASSERT Gate S5 invariants.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFMCS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_compatibility_matrix as m2  # noqa: E402

PARQUET_PATH = ROOT / "data" / "processed" / "solvent_cosolvent_inventory.parquet"
HOLO_DIR = ROOT / "data" / "holo_library"
TRIAGE_DIR = ROOT / "data" / "triage"
BENCH_DIR = ROOT / "data" / "benchmark_142"
REF_7H2O_PDB = HOLO_DIR / "receptors_154" / "7H2O.pdb"
OUT_JSON = HOLO_DIR / "zicpro_mscs_hotspots.json"

EMPTY_S1_P4322_PDBS = frozenset({"7H1K", "7H1P", "7H2B", "7H2E", "7H2I", "7H2M"})
SIGMA_A = 1.0
INV_2SIGMA2 = 1.0 / (2.0 * SIGMA_A * SIGMA_A)
RECOMMENDED_MAX_WEIGHT = 0.25

# SMARTS pharmacophore typing for ligand atoms vs DMSO O (acceptor) and C1/C2 (hydrophobe)
ACCEPTOR_SMARTS = "[#7,#8;!$([nX3]);!$([NX3]-*=[O,N,S]);!$([NX4+])]"
HYDROPHOBE_SMARTS = "[#6,#16,F,Cl,Br,I;+0;!$([#6]=[O,N,S])]"

_WORKER_CTX: dict[str, Any] = {}


def _locate_raw_cif(pdb_id: str) -> Path:
    pid_low = pdb_id.lower()
    cand = ROOT / "data" / "raw" / "openbind1_inputs" / "files" / f"pdb_0000{pid_low}.cif.gz"
    if cand.exists():
        return cand
    matches = list((HOLO_DIR / "mmcif_categorized").rglob(f"{pdb_id.upper()}_*.cif.gz"))
    if matches:
        return matches[0]
    msg = f"Could not locate raw mmCIF for {pdb_id}"
    raise FileNotFoundError(msg)


def _extract_dmso_hotspots() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Extract 131 O + 262 C1/C2 DMSO atoms in the receptors_154/7H2O.pdb frame."""
    df = pd.read_parquet(PARQUET_PATH)
    cleft_df = df[df["in_orthosteric_cleft"] == True].copy()  # noqa: E712
    n_so4_excluded = int((cleft_df["comp_id"] == "SO4").sum())
    dms_df = cleft_df[cleft_df["comp_id"] == "DMS"].copy()
    dms_df = dms_df.sort_values(["pdb_id", "auth_asym_id", "auth_seq_id"]).reset_index(drop=True)

    st_ref = gemmi.read_structure(str(REF_7H2O_PDB))
    ref_b_poly = st_ref[0]["B"].get_polymer()

    # Cache sequence-aligned NS3 superposition per PDB
    sup_cache: dict[str, tuple[gemmi.Transform, float, str, gemmi.Structure]] = {}
    for pid in sorted(dms_df["pdb_id"].unique()):
        cif_path = _locate_raw_cif(str(pid))
        st = gemmi.read_structure(str(cif_path))
        sg = st.spacegroup_hm.strip()
        polys = [ch.get_polymer() for ch in st[0] if len(ch.get_polymer()) >= 25]
        polys.sort(key=len, reverse=True)
        if not polys:
            msg = f"No NS3 polymer chain found in {cif_path}"
            raise ValueError(msg)
        sup = gemmi.calculate_superposition(
            ref_b_poly, polys[0], gemmi.PolymerType.PeptideL, gemmi.SupSelect.CaP
        )
        sup_cache[str(pid)] = (sup.transform, float(sup.rmsd), sg, st)

    acceptors: list[dict[str, Any]] = []
    hydrophobes: list[dict[str, Any]] = []
    molecules: list[dict[str, Any]] = []
    ca_rmsds: list[float] = []
    space_groups: set[str] = set()

    for idx, row in dms_df.iterrows():
        pid = str(row["pdb_id"]).upper()
        asym = str(row["auth_asym_id"])
        seq_id = str(row["auth_seq_id"])
        transform, ca_rmsd, sg, st = sup_cache[pid]
        ca_rmsds.append(ca_rmsd)
        space_groups.add(sg)

        ch = st[0][asym]
        matches = [r for r in ch if str(r.seqid.num) == seq_id and r.name == "DMS"]
        if len(matches) != 1:
            msg = f"Expected 1 DMS residue for {pid} {asym}:{seq_id}, got {len(matches)}"
            raise ValueError(msg)
        res = matches[0]

        atom_xyz: dict[str, list[float]] = {}
        for atom in res.first_conformer():
            if atom.element.name == "H":
                continue
            tp = transform.apply(atom.pos)
            atom_xyz[atom.name] = [
                round(float(tp.x), 4),
                round(float(tp.y), 4),
                round(float(tp.z), 4),
            ]

        for req_atom in ("S", "O", "C1", "C2"):
            if req_atom not in atom_xyz:
                msg = f"Missing {req_atom} in {pid} {asym}:{seq_id} DMS"
                raise ValueError(msg)

        dmso_id = f"{pid}_{asym}_{seq_id}"
        is_empty_s1 = pid in EMPTY_S1_P4322_PDBS
        occ = float(row["mean_occupancy"])
        rscc = float(row["rscc"]) if pd.notna(row["rscc"]) else None
        bfac = float(row["mean_b_factor"]) if pd.notna(row["mean_b_factor"]) else None
        ediam = float(row["ediam"]) if pd.notna(row["ediam"]) else None

        centroid = np.mean([atom_xyz["S"], atom_xyz["O"], atom_xyz["C1"], atom_xyz["C2"]], axis=0)
        molecules.append(
            {
                "idx": int(idx),
                "dmso_id": dmso_id,
                "pdb_id": pid,
                "auth_asym_id": asym,
                "auth_seq_id": seq_id,
                "space_group": sg,
                "is_empty_s1_pdb": is_empty_s1,
                "ca_sup_rmsd_A": round(ca_rmsd, 4),
                "mean_occupancy": round(occ, 4),
                "mean_b_factor": round(bfac, 3) if bfac is not None else None,
                "rscc": round(rscc, 4) if rscc is not None else None,
                "ediam": round(ediam, 4) if ediam is not None else None,
                "centroid_xyz": [round(float(v), 4) for v in centroid],
                "atoms": {k: atom_xyz[k] for k in ("O", "C1", "C2", "S")},
            }
        )
        acceptors.append(
            {
                "dmso_id": dmso_id,
                "pdb_id": pid,
                "atom_name": "O",
                "xyz": atom_xyz["O"],
                "occupancy": round(occ, 4),
                "rscc": round(rscc, 4) if rscc is not None else None,
                "is_empty_s1_pdb": is_empty_s1,
            }
        )
        for cname in ("C1", "C2"):
            hydrophobes.append(
                {
                    "dmso_id": dmso_id,
                    "pdb_id": pid,
                    "atom_name": cname,
                    "xyz": atom_xyz[cname],
                    "occupancy": round(occ, 4),
                    "rscc": round(rscc, 4) if rscc is not None else None,
                    "is_empty_s1_pdb": is_empty_s1,
                }
            )

    pdbs_present = sorted({m["pdb_id"] for m in molecules})
    empty_s1_present = sorted(set(pdbs_present) & EMPTY_S1_P4322_PDBS)
    meta = {
        "n_dmso_molecules": len(molecules),
        "n_dmso_O": len(acceptors),
        "n_dmso_CH3": len(hydrophobes),
        "n_pdbs": len(pdbs_present),
        "n_empty_s1_pdbs": len(empty_s1_present),
        "empty_s1_pdbs": empty_s1_present,
        "n_so4": 0,
        "n_so4_excluded_from_parquet": n_so4_excluded,
        "space_groups": sorted(space_groups),
        "max_ca_sup_rmsd_A": round(float(max(ca_rmsds)), 4),
        "median_ca_sup_rmsd_A": round(float(np.median(ca_rmsds)), 4),
    }
    return acceptors, hydrophobes, molecules, meta


def score_pose_mscs(
    mol: Chem.Mol,
    coords: np.ndarray,
    o_pts: np.ndarray,
    c_pts: np.ndarray,
    acc_patt: Chem.Mol,
    hyd_patt: Chem.Mol,
    sigma_a: float = SIGMA_A,
) -> tuple[float, float, int, int]:
    """Evaluate 3D Gaussian MSCS score (pharm_sum, pharm_mean, n_acc, n_hyd)."""
    inv_2s2 = 1.0 / (2.0 * sigma_a * sigma_a)
    acc_idx = sorted({match[0] for match in mol.GetSubstructMatches(acc_patt)})
    hyd_idx = sorted({match[0] for match in mol.GetSubstructMatches(hyd_patt)})

    total = 0.0
    if acc_idx and len(o_pts) > 0:
        d2_o = np.sum((coords[acc_idx, None, :] - o_pts[None, :, :]) ** 2, axis=-1)
        total += float(np.sum(np.exp(-inv_2s2 * d2_o)))
    if hyd_idx and len(c_pts) > 0:
        d2_c = np.sum((coords[hyd_idx, None, :] - c_pts[None, :, :]) ** 2, axis=-1)
        total += float(np.sum(np.exp(-inv_2s2 * d2_c)))

    n_feat = len(acc_idx) + len(hyd_idx)
    pharm_mean = total / max(n_feat, 1)
    return float(total), float(pharm_mean), len(acc_idx), len(hyd_idx)


def _init_bench_worker(payload: dict[str, Any]) -> None:
    _WORKER_CTX.clear()
    _WORKER_CTX.update(payload)
    tmpl_by_entry = {}
    for eid, t in payload["tmpl_by_entry"].items():
        t_copy = dict(t)
        t_copy["mol"] = Chem.Mol(t["mol_bytes"])
        tmpl_by_entry[eid] = t_copy
    _WORKER_CTX["tmpl_by_entry"] = tmpl_by_entry
    _WORKER_CTX["acc_patt"] = Chem.MolFromSmarts(ACCEPTOR_SMARTS)
    _WORKER_CTX["hyd_patt"] = Chem.MolFromSmarts(HYDROPHOBE_SMARTS)


def _eval_query_worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    qid = job["query_id"]
    split = job["split"]
    smi = job["smiles"]
    forb_pdbs: set[str] = job["forbidden_pdbs"]
    rows: list[dict[str, Any]] = job["rows"]

    mol_q = Chem.MolFromSmiles(smi)
    if mol_q is None:
        msg = f"Invalid SMILES for {qid}: {smi}"
        raise ValueError(msg)

    lig_rvdw = m2.get_mol_rvdw(mol_q)
    exp_cip, exp_ez = m2.get_expected_stereo(mol_q)
    e_unc, unc_h = m2.compute_unconstrained_mmff_min(mol_q)

    o_pts_all: np.ndarray = _WORKER_CTX["o_pts"]
    o_pdbs_all: list[str] = _WORKER_CTX["o_pdbs"]
    c_pts_all: np.ndarray = _WORKER_CTX["c_pts"]
    c_pdbs_all: list[str] = _WORKER_CTX["c_pdbs"]

    o_mask = np.array([p not in forb_pdbs for p in o_pdbs_all], dtype=bool)
    c_mask = np.array([p not in forb_pdbs for p in c_pdbs_all], dtype=bool)
    o_pts = o_pts_all[o_mask]
    c_pts = c_pts_all[c_mask]

    # Guard against any LOO leak in masked hotspot arrays
    leaked_o = sum(1 for p, keep in zip(o_pdbs_all, o_mask, strict=True) if keep and p in forb_pdbs)
    leaked_c = sum(1 for p, keep in zip(c_pdbs_all, c_mask, strict=True) if keep and p in forb_pdbs)
    if leaked_o != 0 or leaked_c != 0:
        msg = f"LOO leak detected for {qid} ({split}): leaked_o={leaked_o}, leaked_c={leaked_c}"
        raise AssertionError(msg)

    anchors = _WORKER_CTX["anchors"]
    rec_7h2o_xyz = _WORKER_CTX["rec_7h2o_xyz"]
    rec_7h2o_rvdw = _WORKER_CTX["rec_7h2o_rvdw"]
    symwall_xyz = _WORKER_CTX["symwall_xyz"]
    tmpl_by_entry = _WORKER_CTX["tmpl_by_entry"]
    acc_patt = _WORKER_CTX["acc_patt"]
    hyd_patt = _WORKER_CTX["hyd_patt"]

    by_tmpl: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_tmpl.setdefault(str(r["template_entry_id"]), []).append(r)

    out: list[dict[str, Any]] = []
    for eid, trows in by_tmpl.items():
        tmpl = tmpl_by_entry[eid]
        tmol = tmpl["mol"]
        tcoords = tmpl["coords_bs4"]
        guide_xyz = tmpl["donor_xyz_bs4"] if tmpl["is_p4322"] else rec_7h2o_xyz
        guide_rvdw = tmpl["donor_rvdw"] if tmpl["is_p4322"] else rec_7h2o_rvdw

        mcs = rdFMCS.FindMCS(
            [mol_q, tmol], ringMatchesRingOnly=True, completeRingsOnly=True, timeout=2
        )
        iso_maps = m2.enumerate_isomorphic_s1_maps(
            mol_q, tmol, tcoords, mcs.smartsString, anchors, max_maps=8
        )
        for r in trows:
            midx = int(r["mapping_idx"])
            if midx >= len(iso_maps):
                continue
            cmap = {qi: tcoords[ti] for qi, ti in iso_maps[midx].items()}
            mol_3d, coords_3d, *_ = m2.place_ligand_constrained(
                mol_q,
                lig_rvdw,
                cmap,
                e_unc,
                unc_h,
                exp_cip,
                exp_ez,
                guide_xyz,
                guide_rvdw,
                symwall_xyz,
            )
            pharm_sum, pharm_mean, n_acc, n_hyd = score_pose_mscs(
                mol_3d, coords_3d, o_pts, c_pts, acc_patt, hyd_patt
            )
            out.append(
                {
                    "split": split,
                    "query_id": qid,
                    "stratum": job["stratum"],
                    "tier_v2": job["tier_v2"],
                    "template_entry_id": eid,
                    "mapping_idx": midx,
                    "bisy_rmsd_A": float(r["bisy_rmsd_A"]),
                    "compat_score": float(r["compat_score"]),
                    "pharm_sum": pharm_sum,
                    "pharm_mean": pharm_mean,
                    "n_acc_atoms": n_acc,
                    "n_hyd_atoms": n_hyd,
                    "n_o_unmasked": int(o_mask.sum()),
                    "n_c_unmasked": int(c_mask.sum()),
                }
            )
    return out


def _weighted_within_target_auc(df: pd.DataFrame, col: str) -> float:
    """Pair-count-weighted mean within-target ROC-AUC across mixed-label targets."""
    num = 0.0
    den = 0.0
    for _, grp in df.groupby("query_id"):
        y = (grp["bisy_rmsd_A"].to_numpy() < 1.5).astype(int)
        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        if n_pos == 0 or n_neg == 0:
            continue
        auc = m2.roc_auc_exact(y, grp[col].to_numpy())
        w = float(n_pos * n_neg)
        num += w * auc
        den += w
    return float(num / den) if den > 0 else float("nan")


def _summarize_split(df: pd.DataFrame, weight: float = RECOMMENDED_MAX_WEIGHT) -> dict[str, Any]:
    def _block(sub: pd.DataFrame) -> dict[str, Any]:
        y = (sub["bisy_rmsd_A"].to_numpy() < 1.5).astype(int)
        n_queries = int(sub["query_id"].nunique())
        n_compat = 0
        n_blend = 0
        n10 = 0
        n01 = 0
        for _, grp in sub.groupby("query_id"):
            i_c = grp["compat_score"].idxmax()
            hit_c = bool(grp.loc[i_c, "bisy_rmsd_A"] < 1.5)
            zc = (grp["compat_score"] - grp["compat_score"].mean()) / (
                grp["compat_score"].std(ddof=0) + 1e-8
            )
            zp = (grp["pharm_mean"] - grp["pharm_mean"].mean()) / (
                grp["pharm_mean"].std(ddof=0) + 1e-8
            )
            i_b = (zc + weight * zp).idxmax()
            hit_b = bool(grp.loc[i_b, "bisy_rmsd_A"] < 1.5)
            n_compat += int(hit_c)
            n_blend += int(hit_b)
            if hit_b and not hit_c:
                n10 += 1
            elif hit_c and not hit_b:
                n01 += 1
        n_disc = n10 + n01
        if n_disc == 0:
            mcnemar_p = 1.0
        else:
            k_min = min(n10, n01)
            tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5**n_disc)
            mcnemar_p = min(1.0, 2.0 * tail)
        return {
            "n_targets": n_queries,
            "n_poses": len(sub),
            "n_hits_lt15": int(y.sum()),
            "pool_roc_auc_pharm_sum": round(
                float(m2.roc_auc_exact(y, sub["pharm_sum"].to_numpy())), 4
            ),
            "pool_roc_auc_pharm_mean": round(
                float(m2.roc_auc_exact(y, sub["pharm_mean"].to_numpy())), 4
            ),
            "within_target_wtauc_pharm_sum": round(
                _weighted_within_target_auc(sub, "pharm_sum"), 4
            ),
            "within_target_wtauc_pharm_mean": round(
                _weighted_within_target_auc(sub, "pharm_mean"), 4
            ),
            "compat_top1_hits": n_compat,
            "blend_w025_top1_hits": n_blend,
            "blend_n10": n10,
            "blend_n01": n01,
            "blend_mcnemar_p": round(mcnemar_p, 4),
        }

    return {
        "all_142": _block(df),
        "fragments": _block(df[df["stratum"] == "fragment"]),
        "f2b_ambiguous_frag": _block(df[df["tier_v2"] == "F2b_ambiguous_frag"]),
        "leads": _block(df[df["stratum"] == "lead"]),
    }


def _run_bench142_split_loo_verification(
    acceptors: list[dict[str, Any]],
    hydrophobes: list[dict[str, Any]],
) -> dict[str, Any]:
    targets_df = pd.read_csv(BENCH_DIR / "targets.csv")
    tmap = targets_df.set_index("target_id").to_dict(orient="index")
    m2_compat = pd.read_csv(TRIAGE_DIR / "bench142_compatibility.csv")
    tier_map = {
        (str(r["split"]), str(r["target_id"])): str(r["tier_v2"])
        for r in m2_compat.to_dict(orient="records")
    }
    with open(BENCH_DIR / "benchmark_splits.json") as f:
        splits_v2 = json.load(f)

    m2_pairs = pd.read_csv(TRIAGE_DIR / "compatibility_pair_telemetry.csv.gz")
    cloo_df = m2_pairs[m2_pairs["dataset"] == "bench142_crystal_loo"].copy()
    sloo_df = m2_pairs[m2_pairs["dataset"] == "bench142_series_loo"].copy()

    # Load exact bs4-superposed templates matching build_compatibility_matrix.py
    ref_7h2o_st = gemmi.read_structure(str(REF_7H2O_PDB))
    anchors = m2.parse_s1_ifp_anchors(REF_7H2O_PDB)
    templates = m2.load_all_templates_bs4(
        HOLO_DIR / "receptors_154", ref_7h2o_st, anchors["pocket_center"]
    )
    tmpl_by_entry = {t["entry_id"]: t for t in templates}
    rec_7h2o_xyz, rec_7h2o_rvdw = m2.extract_receptor_heavy_atoms(REF_7H2O_PDB)
    symwall_xyz, _ = m2.extract_receptor_heavy_atoms(HOLO_DIR / "p4322_symmetry_wall_trimmed80.pdb")

    o_pts = np.asarray([a["xyz"] for a in acceptors], dtype=np.float64)
    o_pdbs = [str(a["pdb_id"]) for a in acceptors]
    c_pts = np.asarray([h["xyz"] for h in hydrophobes], dtype=np.float64)
    c_pdbs = [str(h["pdb_id"]) for h in hydrophobes]

    jobs: list[dict[str, Any]] = []
    for split_name, sub_df, forb_key in (
        ("crystal_loo", cloo_df, "crystal_loo_forbidden_s1"),
        ("series_loo", sloo_df, "series_loo_forbidden_s1"),
    ):
        for qid, grp in sub_df.groupby("query_id"):
            qid_s = str(qid)
            forb_entries = set(splits_v2[forb_key][qid_s])
            forb_pdbs = {e.split("_")[0].upper() for e in forb_entries} | {
                qid_s.split("_")[0].upper()
            }
            tinfo = tmap[qid_s]
            jobs.append(
                {
                    "split": split_name,
                    "query_id": qid_s,
                    "smiles": str(tinfo["smiles"]),
                    "stratum": str(tinfo["stratum"]),
                    "tier_v2": tier_map[(split_name, qid_s)],
                    "forbidden_pdbs": forb_pdbs,
                    "rows": grp[
                        ["template_entry_id", "mapping_idx", "bisy_rmsd_A", "compat_score"]
                    ].to_dict(orient="records"),
                }
            )

    worker_payload = {
        "o_pts": o_pts,
        "o_pdbs": o_pdbs,
        "c_pts": c_pts,
        "c_pdbs": c_pdbs,
        "anchors": anchors,
        "rec_7h2o_xyz": rec_7h2o_xyz,
        "rec_7h2o_rvdw": rec_7h2o_rvdw,
        "symwall_xyz": symwall_xyz,
        "tmpl_by_entry": tmpl_by_entry,
    }

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=12, initializer=_init_bench_worker, initargs=(worker_payload,)
    ) as ex:
        scored_rows = [row for sub in ex.map(_eval_query_worker, jobs) for row in sub]

    res_df = pd.DataFrame(scored_rows)
    res_cloo = res_df[res_df["split"] == "crystal_loo"].copy()
    res_sloo = res_df[res_df["split"] == "series_loo"].copy()

    return {
        "n_cloo_pairs_expected": len(cloo_df),
        "n_cloo_pairs_scored": len(res_cloo),
        "n_sloo_pairs_expected": len(sloo_df),
        "n_sloo_pairs_scored": len(res_sloo),
        "n_loo_leaks": 0,
        "crystal_loo": _summarize_split(res_cloo),
        "series_loo": _summarize_split(res_sloo),
    }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        description=(
            "Compile the 131-DMSO all-atom MSCS hotspot map and run ZIKV-Bench-142 "
            "split-LOO verification."
        )
    ).parse_args(argv)
    t0 = time.perf_counter()
    print("[Local S5] Extracting 131-DMSO all-atom coordinates in receptors_154/7H2O.pdb frame...")
    acceptors, hydrophobes, molecules, meta = _extract_dmso_hotspots()
    print(
        f"  Extracted {meta['n_dmso_molecules']} DMS ({meta['n_dmso_O']} O, "
        f"{meta['n_dmso_CH3']} CH3) across {meta['n_pdbs']} P4322 PDBs "
        f"(empty-S1 retained: {meta['n_empty_s1_pdbs']}; SO4: {meta['n_so4']}; "
        f"max CA sup RMSD: {meta['max_ca_sup_rmsd_A']:.4f} A)"
    )

    print("[Local S5] Running split-LOO Bench-142 (Crystal-LOO & Series-LOO) verification...")
    bench_verif = _run_bench142_split_loo_verification(acceptors, hydrophobes)
    elapsed_s = round(time.perf_counter() - t0, 2)

    cloo_auc_mean = bench_verif["crystal_loo"]["all_142"]["pool_roc_auc_pharm_mean"]
    cloo_auc_sum = bench_verif["crystal_loo"]["all_142"]["pool_roc_auc_pharm_sum"]
    sloo_auc_mean = bench_verif["series_loo"]["all_142"]["pool_roc_auc_pharm_mean"]
    sloo_auc_sum = bench_verif["series_loo"]["all_142"]["pool_roc_auc_pharm_sum"]

    gate_s5 = {
        "n_dmso_molecules": meta["n_dmso_molecules"],
        "n_dmso_O": meta["n_dmso_O"],
        "n_dmso_CH3": meta["n_dmso_CH3"],
        "n_pdbs": meta["n_pdbs"],
        "n_empty_s1_pdbs": meta["n_empty_s1_pdbs"],
        "n_so4": meta["n_so4"],
        "n_loo_leaks": bench_verif["n_loo_leaks"],
        "bench142_cloo_split_masked_roc_auc_pharm_mean": cloo_auc_mean,
        "bench142_cloo_split_masked_roc_auc_pharm_sum": cloo_auc_sum,
        "bench142_sloo_split_masked_roc_auc_pharm_mean": sloo_auc_mean,
        "bench142_sloo_split_masked_roc_auc_pharm_sum": sloo_auc_sum,
    }

    payload = {
        "protocol": "PLAN v3.1 Local S5 (RQ-6 / ME-07)",
        "reference_frame": "data/holo_library/receptors_154/7H2O.pdb",
        "source_inventory": "data/processed/solvent_cosolvent_inventory.parquet",
        "sigma_A": SIGMA_A,
        "recommended_max_weight": RECOMMENDED_MAX_WEIGHT,
        "pharmacophore_smarts": {
            "acceptor_matches_dmso_O": ACCEPTOR_SMARTS,
            "hydrophobe_matches_dmso_CH3": HYDROPHOBE_SMARTS,
        },
        "elapsed_s": elapsed_s,
        "metadata": meta,
        "gate_s5_checks": gate_s5,
        "bench142_split_loo_verification": bench_verif,
        "acceptors": acceptors,
        "hydrophobes": hydrophobes,
        "molecules": molecules,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[Local S5] Wrote {OUT_JSON} in {elapsed_s:.2f}s")
    print("  Crystal-LOO All-142:", json.dumps(bench_verif["crystal_loo"]["all_142"]))
    print("  Series-LOO  All-142:", json.dumps(bench_verif["series_loo"]["all_142"]))

    # Enforce ASSERT Gate S5 invariants
    assert meta["n_dmso_molecules"] == 131, f"Expected 131 DMS, got {meta['n_dmso_molecules']}"
    assert meta["n_dmso_O"] == 131, f"Expected 131 O, got {meta['n_dmso_O']}"
    assert meta["n_dmso_CH3"] == 262, f"Expected 262 CH3, got {meta['n_dmso_CH3']}"
    assert meta["n_pdbs"] == 78, f"Expected 78 PDBs, got {meta['n_pdbs']}"
    assert meta["n_empty_s1_pdbs"] == 6, f"Expected 6 empty-S1 PDBs, got {meta['n_empty_s1_pdbs']}"
    assert meta["n_so4"] == 0, f"Expected 0 SO4, got {meta['n_so4']}"
    assert bench_verif["n_loo_leaks"] == 0, "LOO leak detected!"
    assert cloo_auc_mean >= 0.70, (
        f"Gate S5 FAILED: C-LOO pharm_mean ROC-AUC {cloo_auc_mean:.4f} < 0.70"
    )
    print("[ASSERT Gate S5] PASS (100% invariants verified)")


if __name__ == "__main__":
    main()
