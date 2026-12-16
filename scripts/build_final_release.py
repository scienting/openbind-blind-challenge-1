#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Build & 4-Way Certify Final Stage-08 Submission Release (`results/releases/submission.zip`).

Starts verbatim from immutable Stage-08 `base_assembly` (`results/releases/base_assembly.zip`,
sha256 `2eeebd3e9144550c325564008370b1c067013c27962b3028dacce31f55ce3dd4`)
and applies ONLY 7 deterministic, zero-synthetic-drift, existing-pool fixes
(`393/400` PDBs strictly byte-identical to `base_assembly`):

  1. Rule (a) [PR1-02 lone-outlier guard]: `blind_challenge_372`
     (reverts rank-19 b2_soak lone outlier to verbatim Track-1 physics trunk; crystal MCS
      RMSD `1.411 -> 0.522 A` vs `7IAF_A1B9K`, series `1.256 -> 0.808 A` vs `365`).
  2. Rule (b) [Co-fold peptide-bond hygiene `|d_pep - 1.329| <= 0.15 A`]:
     `blind_challenge_294`, `blind_challenge_339` (clean `<= 0.15 A` sibling CIFs).
  3. Existing-Pool Crystal/Series Medoid Arbitration (4 raw Policy (a) targets; exact
     `cry_mcs_rmsd` from `submission.telemetry.json`):
     - `blind_challenge_067`: OF3 7-pose crystal-consistent medoid
       (`1.644 -> 0.826 A` vs `7IA2_A1B8J`, `1.545 -> 0.618 A` vs `058`;
        resolves 8/10 PB-failing Protenix clash-voting distortion).
     - `blind_challenge_354`: OF3 7-pose crystal-consistent medoid
       (`2.869 -> 0.667 A` vs constitutional homologue `7H2O_UWD`, `tan=0.57, cov=0.83`).
     - `blind_challenge_137`: Protenix `seed_707` raw Policy (a)
       (`1.482 -> 0.971 A` vs `7I9J_A1B89`, `tan=0.57, cov=0.73`; drops soak).
     - `blind_challenge_356`: OF3 6-pose Policy (a) crystal-consistent medoid
       (`1.755 -> 1.179 A` vs `7H1S_A1AJQ`, `tan=0.64, cov=0.94`; drops soak).

Hard Stage-08/Stage-09 certification gates (all must pass before release):
  - `393/400` PDBs strictly byte-identical to `base_assembly`, `base_assembly` zip SHA-256 unchanged
  - `400/400` PoseBusters v0.6.5 (`redock`), `400/400` IUPAC 3D CIP + E/Z stereo
  - `400/400` live isolated `.pixi/envs/dev/bin/python` `MDAnalysis 2.11.0` + official validator (`0` errors)
  - `0/400` banned receptors (`7IAD/7H22/7I9Q/7I9O`), `0/400` symwall `< 2.35 A`
  - `0/400` co-fold peptide bonds with `|d_pep - 1.329| > 0.15 A`
  - `122/122` locked Track-1 physics targets `0.000 A` drift
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import apply_hygiene_rules as dry  # noqa: E402
import select_and_assemble as s3  # noqa: E402
from scienting.openbind1.physics.release_arbitration import (  # noqa: E402
    MIN_CRYSTAL_MCS_COV,
    MIN_CRYSTAL_TANIMOTO,
    AlgorithmicMedoidCandidate,
    compute_symmetry_aware_mcs_rmsd,
    select_algorithmic_crystal_medoid,
)

BASE_ASSEMBLY_ZIP = REPO_ROOT / "results" / "releases" / "base_assembly.zip"
BASE_ASSEMBLY_TELEMETRY = REPO_ROOT / "results" / "releases" / "base_assembly.telemetry.json"
STAGE4_BASE_ZIP = BASE_ASSEMBLY_ZIP
STAGE4_BASE_TELEMETRY = BASE_ASSEMBLY_TELEMETRY
HYGIENE_ZIP = REPO_ROOT / "results" / "releases" / "hygiene_stage" / "hygiene_rules_ab.zip"
HYGIENE_SUMMARY = (
    REPO_ROOT / "results" / "releases" / "hygiene_stage" / "hygiene_rules_ab_summary.json"
)
DEFAULT_OUT_ZIP = REPO_ROOT / "results" / "releases" / "submission.zip"
DEFAULT_OUT_TEL = REPO_ROOT / "results" / "releases" / "submission.telemetry.json"
DEFAULT_OUT_SYMLINK: Path | None = None
STAGE2_CHUNKS_DIR = REPO_ROOT / "results" / "cofold_chunks"
S1_CATALOG_CSV = REPO_ROOT / "data" / "holo_library" / "s1_holo_catalog.csv"

# Deterministic existing-pool Policy (a) crystal/series medoid arbitration specs
ARBITRATION_SPECS: dict[str, dict[str, Any]] = {
    "blind_challenge_067": {
        "rule": "existing_pool_crystal_series_medoid",
        "selected_engine": "openfold3",
        "selected_pose_tag": "blind_challenge_067_195aa__seed_1239194420__blind_challenge_067_195aa_seed_1239194420_sample_1_model",
        "ref_crystal": "7IA2_A1B8J",
        "ref_series_anchor": "blind_challenge_058",
        "rationale": "8/10 Protenix poses failed Stage-2 PB-27 (minimum_distance_to_protein clash) and outvoted the 7/10 Policy-(a) crystal-consistent OpenFold3 cluster; selecting the true cluster medoid (mean_d=0.185 A) restores crystal/series alignment.",
    },
    "blind_challenge_354": {
        "rule": "existing_pool_crystal_medoid",
        "selected_engine": "openfold3",
        "selected_pose_tag": "blind_challenge_354_195aa__seed_4170868291__blind_challenge_354_195aa_seed_4170868291_sample_1_model",
        "ref_crystal": "7H2O_UWD",
        "ref_series_anchor": None,
        "rationale": "Zero-cross-engine split (dPO=3.99 A) on 12-atom constitutional homologue of 7H2O_UWD (tan=0.571, cov=0.833); 7/10 OpenFold3 poses sit <=1.0 A vs 0/10 Protenix (2.75-3.38 A); selects true cluster medoid (mean_d=0.292 A).",
    },
    "blind_challenge_137": {
        "rule": "existing_pool_crystal_policy_a",
        "selected_engine": "protenix",
        "selected_pose_tag": "blind_challenge_137_195aa__seed_707__blind_challenge_137_195aa_sample_0",
        "ref_crystal": "7I9J_A1B89",
        "ref_series_anchor": None,
        "rationale": "8/10 Protenix poses sit <=1.25 A to 7I9J_A1B89 (tan=0.569, cov=0.733) vs 0/10 OpenFold3; seed_707 is the unique Protenix pose clearing all gates raw under Policy (a) without soaking (0.983 A vs 1.481 A).",
    },
    "blind_challenge_356": {
        "rule": "existing_pool_crystal_medoid",
        "selected_engine": "openfold3",
        "selected_pose_tag": "blind_challenge_356_195aa__seed_3968448422__blind_challenge_356_195aa_seed_3968448422_sample_2_model",
        "ref_crystal": "7H1S_A1AJQ",
        "ref_series_anchor": None,
        "rationale": "7-Cl analogue of 7H1S_A1AJQ (tan=0.641, cov=0.941); stage4_base Protenix soak drifted to 1.757 A while 6 raw Policy-(a) poses sit <=1.35 A; selects true cluster medoid (mean_d=0.381 A, strain=4.8 kcal/mol, zero soak).",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sym_mcs_rmsd(mq: Chem.Mol, xq: np.ndarray, mt: Chem.Mol, xt: np.ndarray) -> float:
    mcs = rdFMCS.FindMCS(
        [mq, mt],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        timeout=2,
    )
    patt = Chem.MolFromSmarts(mcs.smartsString)
    qm = mq.GetSubstructMatches(patt, uniquify=False, maxMatches=64)
    tm = mt.GetSubstructMatches(patt, uniquify=False, maxMatches=64)
    return float(
        math.sqrt(
            min(
                float(np.mean(np.sum((xq[list(a)] - xt[list(b)]) ** 2, axis=1)))
                for a in qm
                for b in tm
            )
        )
    )


def _assemble_policy_a_pose(
    tid: str,
    spec: dict[str, Any],
    smi: str,
    st_7h2o: gemmi.Structure,
    ref_3d_mol: Chem.Mol,
    symwall_pts: np.ndarray,
) -> dict[str, Any]:
    pred_st = s3._load_structure_from_cofold_spec(spec)
    raw_mol, _ = s3.extract_cofold_ligand_mol(pred_st, smi)
    r_mat, t_vec, ca_rmsd, n_ca = s3.compute_bs4_transform_to_receptor(
        pred_st, raw_mol, st_7h2o, construct="195aa", bs_radius_a=4.0
    )
    mol_7h2o = s3.reorder_mol_to_canonical_smiles(
        s3.apply_rigid_transform_to_mol(raw_mol, r_mat, t_vec), smi
    )
    _rec_st, rec_lines, n_rec_heavy = s3.canonicalize_cofold_receptor_to_7h2o(
        pred_st, r_mat, t_vec, construct="195aa"
    )
    assert n_rec_heavy == 1476, f"{tid}: expected 1476 receptor heavy atoms, got {n_rec_heavy}"
    pdb_text = s3.serialize_canonical_flavor4_pdb(rec_lines, mol_7h2o)

    # Verify protein bonds (hard + strict Rule b <= 0.15 A peptide tolerance)
    rec_pdb_st = gemmi.read_pdb_string("\n".join(rec_lines) + "\nEND\n")
    pbonds_ok, pbonds_msg = s3.check_protein_bond_integrity(rec_pdb_st)
    assert pbonds_ok, f"{tid}: protein bond integrity failed: {pbonds_msg}"
    max_pep_dev, pep_flags = dry._max_peptide_dev_from_pdb_text(pdb_text)
    assert not pep_flags, f"{tid}: peptide bond >0.15 A deviation: {pep_flags}"

    # Verify PB-27 + stereo + format
    ver = s3.reload_and_verify_pdb_text(pdb_text, smi, ref_3d_mol)
    assert ver["ok"], f"{tid}: reload_and_verify failed: {ver}"

    # Verify P4322 symmetry clearance >= 2.35 A
    sym_ok, min_sym_d, _ = s3.check_p4322_symmetry_clearance(
        gemmi.read_pdb_string(pdb_text), min_clearance=s3.P4322_GATE_MIN_CLEARANCE_A
    )
    assert sym_ok, f"{tid}: P4322 symwall clearance failed ({min_sym_d:.3f} A)"
    d_sw = dry._check_symwall_min_dist(pdb_text, smi, symwall_pts, st_7h2o)
    assert d_sw >= s3.MIN_SYMWALL_CLEARANCE_A, (
        f"{tid}: symwall dist {d_sw:.3f} A < {s3.MIN_SYMWALL_CLEARANCE_A}"
    )

    strain = s3._compute_hrel_mmff_strain_kcal(ver["mol_reloaded"])
    assert strain is not None and strain <= s3.MAX_COFOLD_RAW_STRAIN_KCAL, (
        f"{tid}: strain {strain} > 25 kcal/mol"
    )

    return {
        "pdb_text": pdb_text,
        "mol_7h2o": mol_7h2o,
        "verify": {k: v for k, v in ver.items() if k != "mol_reloaded"},
        "max_pep_dev_A": round(max_pep_dev, 4),
        "min_symwall_dist_A": round(d_sw, 4),
        "strain_kcal": round(float(strain), 2),
        "ca_align_rmsd_A": round(float(ca_rmsd), 4),
        "n_bs4_ca": int(n_ca),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("replay", "full_gpu"),
        default=None,
        help="Execution mode: 'replay' enforces pinned pose-tag arbitration; 'full_gpu' runs generalized algorithmic medoid arbitration.",
    )
    parser.add_argument("--out-zip", type=Path, default=DEFAULT_OUT_ZIP)
    parser.add_argument("--out-telemetry", type=Path, default=DEFAULT_OUT_TEL)
    parser.add_argument("--out-symlink", type=Path, default=DEFAULT_OUT_SYMLINK)
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument(
        "--allow-base-sha-drift",
        action="store_true",
        help="Allow non-canonical stage4_base SHA-256 (for fresh full_gpu runs; never use in replay mode).",
    )
    args = parser.parse_args()
    is_replay = (
        (args.mode == "replay") if args.mode is not None else (not args.allow_base_sha_drift)
    )
    allow_drift = bool(args.allow_base_sha_drift or not is_replay)
    args.out_zip = args.out_zip.resolve()
    args.out_telemetry = args.out_telemetry.resolve()
    try:
        out_zip_label = str(args.out_zip.relative_to(REPO_ROOT))
    except ValueError:
        out_zip_label = str(args.out_zip)

    t0 = time.time()
    base_pre_sha = _sha256_file(STAGE4_BASE_ZIP)
    if not allow_drift:
        assert base_pre_sha == dry.STAGE4_BASE_EXPECTED_SHA256, (
            f"stage4_base SHA mismatch: {base_pre_sha}"
        )
    assert HYGIENE_ZIP.exists() and HYGIENE_SUMMARY.exists(), "Run apply_hygiene_rules.py first"

    smi_map = dry._load_blind_smiles()
    tel_base = json.loads(STAGE4_BASE_TELEMETRY.read_text(encoding="utf-8"))
    hyg_sum = json.loads(HYGIENE_SUMMARY.read_text(encoding="utf-8"))
    by_tid_base = {r["target_id"]: r for r in tel_base["per_target"]}
    locked_set = {r["target_id"] for r in tel_base["per_target"] if not r["unlocked"]}

    with zipfile.ZipFile(STAGE4_BASE_ZIP, "r") as zb:
        base_bytes = {n: zb.read(n) for n in sorted(zb.namelist())}
    with zipfile.ZipFile(HYGIENE_ZIP, "r") as zh:
        hyg_bytes = {n: zh.read(n) for n in sorted(zh.namelist())}
    with zipfile.ZipFile(dry.TRACK1_PHYSICS_ZIP, "r") as z1:
        track1_txts = {
            Path(n).stem: z1.read(n).decode("utf-8") for n in z1.namelist() if n.endswith(".pdb")
        }

    # Load 7H2O reference & symwall + S1 catalog crystals for crystal-RMSD logging
    st_7h2o = gemmi.read_structure(str(s3.REF_7H2O_PDB))
    symwall_st = gemmi.read_structure(str(s3.SYMWALL_6SPAN_PDB))
    symwall_pts, _ = s3._extract_heavy_xyz_rvdw_from_st(symwall_st)
    s1_ligs: dict[str, tuple[Chem.Mol, np.ndarray]] = {}
    with S1_CATALOG_CSV.open() as fh:
        for row in csv.DictReader(fh):
            sdf = REPO_ROOT / row["sdf_path"]
            if sdf.exists():
                m = Chem.SDMolSupplier(str(sdf), removeHs=True)[0]
                if m is not None:
                    c = m.GetConformer()
                    s1_ligs[row["entry_id"]] = (
                        m,
                        np.array(
                            [list(c.GetAtomPosition(i)) for i in range(m.GetNumAtoms())],
                            dtype=float,
                        ),
                    )

    # 1. Start with Rules (a)+(b) exact verified PDBs from hygiene stage
    rules_ab_tids = (
        ["blind_challenge_294", "blind_challenge_339", "blind_challenge_372"]
        if is_replay
        else sorted(hyg_sum["hygiene_archive"]["changed_targets"])
    )
    new_pdb_bytes: dict[str, bytes] = {}
    surgical_log: dict[str, dict[str, Any]] = {}
    for tid in rules_ab_tids:
        fname = f"{tid}.pdb"
        assert hyg_bytes[fname] != base_bytes[fname], f"{tid} unchanged in hygiene zip"
        new_pdb_bytes[fname] = hyg_bytes[fname]
        surgical_log[tid] = hyg_sum["reassembled_targets"][tid]

    # 2. Existing-pool Policy (a) crystal/series medoid arbitration
    tar_paths = sorted(STAGE2_CHUNKS_DIR.glob("*/*_raw_cofold_outputs.tar.gz"))
    arbitrated_tids: set[str] = set()
    if is_replay:
        cofold_specs = s3.discover_cofold_inputs(
            tar_paths, valid_targets=set(ARBITRATION_SPECS.keys())
        )
        for tid, cfg in sorted(ARBITRATION_SPECS.items()):
            smi = smi_map[tid]
            ref_3d_mol = s3.make_ref_3d_mol(smi)
            autos = s3.get_heavy_automorphisms(smi)
            target_spec = next(
                (
                    sp
                    for sp in cofold_specs.get(tid, [])
                    if sp["pose_tag"] == cfg["selected_pose_tag"]
                ),
                None,
            )
            assert target_spec is not None, (
                f"{tid}: pose_tag {cfg['selected_pose_tag']} not found in Stage-3 tarballs"
            )

            asm = _assemble_policy_a_pose(tid, target_spec, smi, st_7h2o, ref_3d_mol, symwall_pts)

            st_b, lig_b, _ = s3.extract_cedar_receptor_and_ligand(
                base_bytes[f"{tid}.pdb"].decode("utf-8"), smi
            )
            r_b, t_b, _, _ = s3.compute_bs4_transform_to_receptor(
                st_b, lig_b, st_7h2o, construct="195aa"
            )
            lig_b_7 = s3.reorder_mol_to_canonical_smiles(
                s3.apply_rigid_transform_to_mol(lig_b, r_b, t_b), smi
            )
            x_b = s3.get_heavy_coords(lig_b_7)
            x_sub = s3.get_heavy_coords(asm["mol_7h2o"])
            rmsd_vs_base = float(s3.symmetry_aware_rmsd(x_sub, x_b, autos))

            tm, tx = s1_ligs[cfg["ref_crystal"]]
            cry_before = _sym_mcs_rmsd(lig_b_7, x_b, tm, tx)
            cry_after = _sym_mcs_rmsd(asm["mol_7h2o"], x_sub, tm, tx)

            new_pdb_bytes[f"{tid}.pdb"] = asm["pdb_text"].encode("utf-8")
            arbitrated_tids.add(tid)
            surgical_log[tid] = {
                "rule": cfg["rule"],
                "old_engine": by_tid_base[tid]["selected_engine"],
                "new_engine": cfg["selected_engine"],
                "old_pose_tag": by_tid_base[tid]["selected_pose_tag"],
                "new_pose_tag": cfg["selected_pose_tag"],
                "old_policy": by_tid_base[tid]["receptor_policy"],
                "new_policy": "hybrid_a_raw_cofold",
                "old_receptor_id": by_tid_base[tid]["receptor_id"],
                "new_receptor_id": f"COFOLD_{cfg['selected_engine'].upper()}",
                "rmsd_vs_stage4_base_A": round(rmsd_vs_base, 4),
                "ref_crystal": cfg["ref_crystal"],
                "cry_mcs_rmsd_before_A": round(cry_before, 4),
                "cry_mcs_rmsd_after_A": round(cry_after, 4),
                "strain_kcal": asm["strain_kcal"],
                "max_pep_dev_A": asm["max_pep_dev_A"],
                "min_symwall_dist_A": asm["min_symwall_dist_A"],
                "verify": asm["verify"],
                "rationale": cfg["rationale"],
            }
    else:
        # Generalized algorithmic arbitration for fresh full_gpu runs (zero hardcoded pose tags)
        with dry.TRIAGE_CSV.open() as fh_tr:
            triage_rows = {r["molecule_name"]: r for r in csv.DictReader(fh_tr)}
        homologue_tids: dict[str, str] = {}
        for r in tel_base["per_target"]:
            tid = r["target_id"]
            if not r.get("unlocked", False) or f"{tid}.pdb" in new_pdb_bytes or tid in surgical_log:
                continue
            tr = triage_rows.get(tid, {})
            tan_v = float(tr.get("tan_s1") or 0.0)
            cov_v = float(tr.get("mcs_s1_cov") or 0.0)
            ref_eid = str(tr.get("best_s1_template") or "")
            if (
                tan_v >= MIN_CRYSTAL_TANIMOTO
                and cov_v >= MIN_CRYSTAL_MCS_COV
                and ref_eid in s1_ligs
            ):
                homologue_tids[tid] = ref_eid

        cofold_specs = (
            s3.discover_cofold_inputs(tar_paths, valid_targets=set(homologue_tids.keys()))
            if homologue_tids
            else {}
        )
        for tid, ref_eid in sorted(homologue_tids.items()):
            smi = smi_map[tid]
            tm, tx = s1_ligs[ref_eid]
            st_b, lig_b, _ = s3.extract_cedar_receptor_and_ligand(
                base_bytes[f"{tid}.pdb"].decode("utf-8"), smi
            )
            r_b, t_b, _, _ = s3.compute_bs4_transform_to_receptor(
                st_b, lig_b, st_7h2o, construct="195aa"
            )
            lig_b_7 = s3.reorder_mol_to_canonical_smiles(
                s3.apply_rigid_transform_to_mol(lig_b, r_b, t_b), smi
            )
            x_b = s3.get_heavy_coords(lig_b_7)
            cry_before = compute_symmetry_aware_mcs_rmsd(lig_b_7, x_b, tm, tx)
            if cry_before is None or cry_before <= 1.45:
                continue

            ref_3d_mol = s3.make_ref_3d_mol(smi)
            autos = s3.get_heavy_automorphisms(smi)
            eng_rmsds: dict[str, list[float]] = {}
            valid_cands: list[AlgorithmicMedoidCandidate] = []
            n_skipped_specs = 0
            for spec in cofold_specs.get(tid, []):
                eng = str(spec["engine"])
                try:
                    pred_st = s3._load_structure_from_cofold_spec(spec)
                    raw_mol, _ = s3.extract_cofold_ligand_mol(pred_st, smi)
                    r_m, t_m, _, _ = s3.compute_bs4_transform_to_receptor(
                        pred_st, raw_mol, st_7h2o, construct="195aa", bs_radius_a=4.0
                    )
                    m7 = s3.reorder_mol_to_canonical_smiles(
                        s3.apply_rigid_transform_to_mol(raw_mol, r_m, t_m), smi
                    )
                    x7 = s3.get_heavy_coords(m7)
                    d_cry = compute_symmetry_aware_mcs_rmsd(m7, x7, tm, tx)
                except (ValueError, KeyError, RuntimeError):
                    n_skipped_specs += 1
                    continue
                if d_cry is None:
                    continue
                eng_rmsds.setdefault(eng, []).append(d_cry)
                if d_cry <= 1.25:
                    try:
                        asm = _assemble_policy_a_pose(
                            tid, spec, smi, st_7h2o, ref_3d_mol, symwall_pts
                        )
                    except AssertionError:
                        continue
                    valid_cands.append(
                        AlgorithmicMedoidCandidate(
                            engine=eng,
                            pose_tag=str(spec["pose_tag"]),
                            coords_7h2o=s3.get_heavy_coords(asm["mol_7h2o"]),
                            crystal_mcs_rmsd_a=d_cry,
                            assembly_payload=asm,
                        )
                    )

            if n_skipped_specs:
                print(
                    f"[INFO] {tid}: skipped {n_skipped_specs} unparseable co-fold specs during medoid scan"
                )
            picked = select_algorithmic_crystal_medoid(
                base_crystal_rmsd_a=cry_before,
                raw_candidates=valid_cands,
                all_engine_crystal_rmsds=eng_rmsds,
                rmsd_fn=lambda a, b, _autos=autos: float(s3.symmetry_aware_rmsd(a, b, _autos)),
            )
            if picked is None:
                continue
            medoid, mean_cluster_d, n_close = picked
            asm = medoid.assembly_payload
            rmsd_vs_base = float(s3.symmetry_aware_rmsd(medoid.coords_7h2o, x_b, autos))
            new_pdb_bytes[f"{tid}.pdb"] = asm["pdb_text"].encode("utf-8")
            arbitrated_tids.add(tid)
            surgical_log[tid] = {
                "rule": "algorithmic_crystal_policy_a_medoid",
                "old_engine": by_tid_base[tid]["selected_engine"],
                "new_engine": medoid.engine,
                "old_pose_tag": by_tid_base[tid]["selected_pose_tag"],
                "new_pose_tag": medoid.pose_tag,
                "old_policy": by_tid_base[tid]["receptor_policy"],
                "new_policy": "hybrid_a_raw_cofold",
                "old_receptor_id": by_tid_base[tid]["receptor_id"],
                "new_receptor_id": f"COFOLD_{medoid.engine.upper()}",
                "rmsd_vs_stage4_base_A": round(rmsd_vs_base, 4),
                "ref_crystal": ref_eid,
                "cry_mcs_rmsd_before_A": round(cry_before, 4),
                "cry_mcs_rmsd_after_A": round(medoid.crystal_mcs_rmsd_a, 4),
                "n_engine_crystal_poses": n_close,
                "medoid_mean_cluster_rmsd_A": mean_cluster_d,
                "strain_kcal": asm["strain_kcal"],
                "max_pep_dev_A": asm["max_pep_dev_A"],
                "min_symwall_dist_A": asm["min_symwall_dist_A"],
                "verify": asm["verify"],
            }

    expected_changed = set(rules_ab_tids) | arbitrated_tids
    if is_replay:
        assert len(expected_changed) == 7

    # 3. Write deterministic final submission zip
    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in sorted(base_bytes.keys()):
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zout.writestr(zi, new_pdb_bytes.get(name, base_bytes[name]))
    submission_sha = _sha256_file(args.out_zip)

    # Create/refresh symlink in results/releases/
    if args.out_symlink is not None:
        args.out_symlink.parent.mkdir(parents=True, exist_ok=True)
        if args.out_symlink.is_symlink() or args.out_symlink.exists():
            args.out_symlink.unlink()
        rel_target = os.path.relpath(args.out_zip, args.out_symlink.parent)
        args.out_symlink.symlink_to(rel_target)

    # 4. Strict 4-Way Certification across all 400 PDBs
    with zipfile.ZipFile(args.out_zip, "r") as zsub:
        identical_to_base = [n for n in sorted(base_bytes.keys()) if zsub.read(n) == base_bytes[n]]
        diff_from_base = [
            Path(n).stem for n in sorted(base_bytes.keys()) if zsub.read(n) != base_bytes[n]
        ]
    if is_replay:
        assert len(identical_to_base) == 393, (
            f"Expected 393/400 byte-identical to stage4_base, got {len(identical_to_base)}"
        )
        assert set(diff_from_base) == expected_changed, f"Unexpected diff set: {diff_from_base}"
    else:
        assert len(identical_to_base) + len(diff_from_base) == 400
        assert set(diff_from_base) <= expected_changed, f"Unexpected diff set: {diff_from_base}"

    zip_audit = s3.verify_final_zip_bytes(
        args.out_zip,
        smi_map,
        track1_txts,
        locked_set,
        "verbatim_track1",
        max_workers=args.max_workers,
    )
    assert zip_audit["all_pass"], f"verify_final_zip_bytes FAILED: {zip_audit}"

    mda_audit = dry._run_isolated_mdanalysis_validation(args.out_zip)
    assert mda_audit["official_ok"] and mda_audit["official_val_errors"] == 0, (
        f"MDAnalysis FAILED: {mda_audit}"
    )

    # 5. Update per_target telemetry cleanly and verify 0 banned, 0 peptide >0.15 A, 0 symwall <2.35 A
    new_per_target: list[dict[str, Any]] = []
    banned_receptors: list[tuple[str, str]] = []
    cofold_pep_gt_150: list[dict[str, Any]] = []
    symwall_lt_235: list[tuple[str, float]] = []

    with zipfile.ZipFile(args.out_zip, "r") as zsub:
        for r in tel_base["per_target"]:
            tid = r["target_id"]
            rec = dict(r)
            if tid in surgical_log:
                sl = surgical_log[tid]
                if tid in arbitrated_tids:
                    rec["selected_engine"] = sl["new_engine"]
                    rec["selected_pose_tag"] = sl["new_pose_tag"]
                    rec["receptor_policy"] = sl["new_policy"]
                    rec["receptor_id"] = sl["new_receptor_id"]
                    rec["soak_tel"] = None
                    rec["verify"] = sl["verify"]
                else:
                    rec["selected_engine"] = sl.get("new_engine", rec["selected_engine"])
                    rec["selected_pose_tag"] = sl.get("new_pose_tag", rec["selected_pose_tag"])
                    rec["receptor_policy"] = sl["new_policy"]
                    rec["receptor_id"] = sl["new_receptor_id"]
                    if sl["new_policy"] == "hybrid_c_track1_verbatim":
                        rec["mode"] = "rule_a_reverted_track1"
                        rec["chiral_rebuilt_winner"] = False
                        rec["soak_tel"] = None
                rec["surgical_patch"] = sl
            if any(b in str(rec["receptor_id"]) for b in s3.BANNED_RECEPTORS):
                banned_receptors.append((tid, str(rec["receptor_id"])))
            pdb_txt = zsub.read(f"{tid}.pdb").decode("utf-8")
            if rec["receptor_policy"] in {"hybrid_a_raw_cofold", "hybrid_b1_cofold_soak"}:
                _, pflags = dry._max_peptide_dev_from_pdb_text(pdb_txt)
                if pflags:
                    cofold_pep_gt_150.append({"target_id": tid, "flags": pflags})
            if tid in expected_changed:
                d_sw = dry._check_symwall_min_dist(pdb_txt, smi_map[tid], symwall_pts, st_7h2o)
                if d_sw < s3.MIN_SYMWALL_CLEARANCE_A:
                    symwall_lt_235.append((tid, d_sw))
            new_per_target.append(rec)

    assert len(banned_receptors) == 0, f"Banned receptors: {banned_receptors}"
    assert len(cofold_pep_gt_150) == 0, f"Co-fold peptide >0.15 A: {cofold_pep_gt_150}"
    assert len(symwall_lt_235) == 0, f"Symwall <2.35 A: {symwall_lt_235}"

    # Assert stage4_base immutability
    assert _sha256_file(STAGE4_BASE_ZIP) == base_pre_sha
    if not allow_drift:
        assert base_pre_sha == dry.STAGE4_BASE_EXPECTED_SHA256

    # Recompute summary counts
    def _counts(key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for x in new_per_target:
            v = str(x[key])
            out[v] = out.get(v, 0) + 1
        return out

    tel_sub = {
        "protocol": "Stage-4 Final Submission Release (stage4_base + 3 Rules a/b Hygiene + 4 Existing-Pool Crystal/Series Medoids)",
        "base_release_zip": str(STAGE4_BASE_ZIP.relative_to(REPO_ROOT)),
        "base_release_sha256": base_pre_sha,
        "final_release_zip": out_zip_label,
        "sha256": submission_sha,
        "bytes": args.out_zip.stat().st_size,
        "locked_policy": "verbatim_track1",
        "banned_receptors": list(s3.BANNED_RECEPTORS),
        "elapsed_s": round(time.time() - t0, 2),
        "n_byte_identical_to_stage4_base": len(identical_to_base),
        "n_changed_vs_stage4_base": len(diff_from_base),
        "changed_targets": diff_from_base,
        "surgical_patches": surgical_log,
        "summary": {
            "n_targets": 400,
            "n_locked": sum(1 for x in new_per_target if not x["unlocked"]),
            "n_unlocked": sum(1 for x in new_per_target if x["unlocked"]),
            "mode_counts": _counts("mode"),
            "receptor_policy_counts": _counts("receptor_policy"),
            "receptor_id_counts": _counts("receptor_id"),
            "selected_engine_counts": _counts("selected_engine"),
        },
        "final_zip_audit": zip_audit,
        "mdanalysis_isolated_audit": mda_audit,
        "zero_banned_receptors": True,
        "zero_cofold_peptide_gt_015A": True,
        "zero_symwall_lt_235A": True,
        "per_target": new_per_target,
    }
    args.out_telemetry.parent.mkdir(parents=True, exist_ok=True)
    args.out_telemetry.write_text(json.dumps(tel_sub, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "PASS",
                "final_release_zip": out_zip_label,
                "sha256": submission_sha,
                "bytes": args.out_zip.stat().st_size,
                "elapsed_s": tel_sub["elapsed_s"],
                "n_byte_identical_to_stage4_base": len(identical_to_base),
                "changed_targets": diff_from_base,
                "pb27_pass": zip_audit["n_pb27_pass"],
                "stereo_pass": zip_audit["n_stereo_pass"],
                "gates_full_pass": zip_audit["gates_full_pass"],
                "official_ok": mda_audit["official_ok"],
                "official_val_errors": mda_audit["official_val_errors"],
                "locked_max_bisy_vs_track1_A": zip_audit["locked_max_bisy_vs_track1_A"],
                "cofold_pep_gt_150A": len(cofold_pep_gt_150),
                "symwall_lt_235A": len(symwall_lt_235),
                "summary": tel_sub["summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
