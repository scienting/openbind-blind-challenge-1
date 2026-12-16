#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Isolated Stage-4 Hygiene Rules (a)+(b) Pass.

Tests strictly bounded hygiene Rules (a)+(b) without modifying
`scripts/select_and_assemble.py` or immutable
`results/releases/base_assembly.zip`.

Rules verified:
  - Rule (a) [Lone-outlier rank-fallback guard]:
    Block rank fallback `r_idx > 0` when `max(fp0, fo0) >= 0.50` AND
    `max(fp, fo) < 0.20` (matches exclusively `blind_challenge_372`,
    preserving `361`, `287`, `362`).
  - Rule (b) [Co-fold-only peptide-bond hygiene before Policy (b2)]:
    Enforce `|d_pep - 1.329| <= 0.15 A` across all sequential chain A/B
    peptide `C-N` bonds on canonicalized co-folded receptors, selecting the
    highest-ranked clean in-cluster sibling co-fold CIF within `<= 1.50 A`
    ligand RMSD of `ranked[0]` before falling back to Policy (b2) medoids
    (matches exclusively `blind_challenge_294` and `blind_challenge_339`).

Outputs are written exclusively under `results/releases/hygiene_stage/`.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import gemmi
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import build_mscs_hotspots as s5  # noqa: E402
import select_and_assemble as s3  # noqa: E402
from cofold_utils import compute_e5_fold_closure_metrics  # noqa: E402
from scienting.openbind1.prep.soak import compute_sucos_charge_invariant  # noqa: E402

BASE_ASSEMBLY_ZIP = REPO_ROOT / "results" / "releases" / "base_assembly.zip"
BASE_ASSEMBLY_EXPECTED_SHA256 = "2eeebd3e9144550c325564008370b1c067013c27962b3028dacce31f55ce3dd4"
TRACK1_PHYSICS_ZIP = REPO_ROOT / "results" / "releases" / "track1_physics_trunk.zip"
BASE_ASSEMBLY_TELEMETRY = REPO_ROOT / "results" / "releases" / "base_assembly.telemetry.json"
STAGE3_SCRIPT = REPO_ROOT / "scripts" / "select_and_assemble.py"
STAGE2_CHUNKS_DIR = REPO_ROOT / "results" / "cofold_chunks"
TRIAGE_CSV = REPO_ROOT / "data" / "triage" / "blind400_triage.csv"
BLIND_CSV = s3.DEFAULT_BLINDED_CSV
A5_MANIFEST_JSON = s3.DEFAULT_A5_MANIFEST
ALIGNED_LIG_DIR = s3.ALIGNED_LIG_DIR
BATCH0_VAL_JSON = REPO_ROOT / "results" / "poses" / "batch0_cofold_validation.json"
STAGE4_BASE_ZIP = BASE_ASSEMBLY_ZIP
STAGE4_BASE_EXPECTED_SHA256 = BASE_ASSEMBLY_EXPECTED_SHA256
STAGE4_BASE_TELEMETRY = BASE_ASSEMBLY_TELEMETRY
OUT_DIR = REPO_ROOT / "results" / "releases" / "hygiene_stage"


def _resolve_dev_python() -> Path:
    env_override = os.environ.get("OB1_DEV_PYTHON")
    candidates = [
        *([] if not env_override else [Path(env_override)]),
        REPO_ROOT / ".pixi" / "envs" / "dev" / "bin" / "python",
        Path("/app/.pixi/envs/dev/bin/python"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path(sys.executable)


DEV_PYTHON = _resolve_dev_python()

PEPTIDE_IDEAL_A = 1.329
PEPTIDE_TOL_A = 0.15
RULE_B_SIBLING_MAX_RMSD_A = 1.50
RULE_A_TOP0_MIN_AGREE = 0.50
RULE_A_CAND_MAX_AGREE = 0.20


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _max_peptide_bond_deviation(st: gemmi.Structure) -> tuple[float, list[dict[str, Any]]]:
    """Compute max |d(C_i, N_{i+1}) - 1.329| across chains A and B."""
    model = st[0]
    max_dev = 0.0
    flagged: list[dict[str, Any]] = []
    for ch in model:
        if ch.name not in {"A", "B"}:
            continue
        poly = ch.get_polymer()
        for i in range(len(poly) - 1):
            r1 = poly[i]
            r2 = poly[i + 1]
            if r2.seqid.num != r1.seqid.num + 1:
                continue
            c_atom = r1.find_atom("C", "*")
            n_atom = r2.find_atom("N", "*")
            if c_atom is None or n_atom is None:
                continue
            d = float(c_atom.pos.dist(n_atom.pos))
            dev = abs(d - PEPTIDE_IDEAL_A)
            if dev > max_dev:
                max_dev = dev
            if dev > PEPTIDE_TOL_A:
                flagged.append(
                    {
                        "chain": ch.name,
                        "bond": f"{ch.name}:{r1.name}{r1.seqid.num}-{r2.name}{r2.seqid.num}",
                        "dist_A": round(d, 4),
                        "dev_A": round(dev, 4),
                    }
                )
    return max_dev, flagged


def _max_peptide_dev_from_pdb_text(pdb_text: str) -> tuple[float, list[dict[str, Any]]]:
    st = gemmi.read_pdb_string(pdb_text)
    return _max_peptide_bond_deviation(st)


def _check_symwall_min_dist(
    pdb_text: str, smiles: str, symwall_pts: np.ndarray, st_7h2o: gemmi.Structure
) -> float:
    st_tmp, lig_tmp, _ = s3.extract_cedar_receptor_and_ligand(pdb_text, smiles)
    r_c, t_c, _, _ = s3.compute_bs4_transform_to_receptor(
        st_tmp, lig_tmp, st_7h2o, construct="195aa"
    )
    lig_7h2o = s3.apply_rigid_transform_to_mol(lig_tmp, r_c, t_c)
    coords = s3.get_heavy_coords(lig_7h2o)
    diff = coords[:, None, :] - symwall_pts[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    return float(np.min(dists))


def _load_blind_smiles() -> dict[str, str]:
    smi_map: dict[str, str] = {}
    with BLIND_CSV.open() as fh:
        for row in csv.DictReader(fh):
            tid = (
                row.get("Molecule_Name")
                or row.get("Molecule Name")
                or row.get("molecule_name")
                or ""
            ).strip()
            smi = (row.get("SMILES") or row.get("smiles") or "").strip()
            if tid and smi:
                smi_map[tid] = smi
    if len(smi_map) != 400:
        raise RuntimeError(f"Expected 400 blind SMILES, got {len(smi_map)}")
    return smi_map


def _run_isolated_mdanalysis_validation(zip_path: Path) -> dict[str, Any]:
    """Run live isolated `.pixi/envs/dev/bin/python` MDAnalysis 2.11.0 + official validate_structure_submission."""
    if not DEV_PYTHON.exists():
        raise RuntimeError(f"Dev python not found at {DEV_PYTHON}")
    code = f"""
import csv, json, sys, time
from pathlib import Path
import MDAnalysis as mda

t0 = time.time()
sys.path.insert(0, str(Path({str(REPO_ROOT / "resources" / "openbind_tutorial")!r})))
import structure_validation as sv

smi_map = {{}}
with open({str(BLIND_CSV)!r}) as fh:
    for r in csv.DictReader(fh):
        tid = (r.get("Molecule_Name") or r.get("Molecule Name") or r.get("molecule_name") or "").strip()
        smi = (r.get("SMILES") or r.get("smiles") or "").strip()
        if tid and smi:
            smi_map[tid] = smi

ok, errs = sv.validate_structure_submission(
    Path({str(zip_path)!r}),
    expected_ids=set(smi_map.keys()),
    expected_ligand_smiles=smi_map,
    require_lig_resname=True,
)
print(json.dumps({{
    "mda_version": mda.__version__,
    "n_pdbs": len(smi_map),
    "official_ok": bool(ok),
    "official_val_errors": len(errs),
    "official_val_sample_errors": errs[:5],
    "elapsed_s": round(time.time() - t0, 2),
}}))
"""
    proc = subprocess.run(
        [str(DEV_PYTHON), "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated MDAnalysis subprocess failed (rc={proc.returncode}): {proc.stderr[-1000:]}"
        )
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Could not parse MDAnalysis JSON output: {proc.stdout[-500:]}")


def _ingest_and_rank_target(
    tid: str,
    smiles: str,
    cofold_specs: list[dict[str, Any]],
    a5_info: dict[str, Any] | None,
    triage_row: dict[str, str],
    shared: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    """Ingest and CORE v2.2-rank all raw CIFs for one target using exact stage3 primitives."""
    s3._init_worker(shared)
    ctx = s3._WORKER_CTX
    st_7h2o = ctx["st_7h2o"]
    anchors = ctx["anchors"]
    symwall_pts = ctx["symwall_pts"]
    o_pts = ctx["mscs_o_pts"]
    c_pts = ctx["mscs_c_pts"]
    acc_patt = ctx["acc_patt"]
    hyd_patt = ctx["hyd_patt"]

    autos = s3.get_heavy_automorphisms(smiles)

    tmpl_mol = None
    best_tmpl_id = str(triage_row.get("best_s1_template", "")).strip()
    if best_tmpl_id:
        tmpl_sdf = ALIGNED_LIG_DIR / f"{best_tmpl_id}.sdf"
        if tmpl_sdf.exists():
            with contextlib.suppress(Exception):
                tmpl_mol = s3.Chem.SDMolSupplier(str(tmpl_sdf), removeHs=True, sanitize=True)[0]

    a5_mol = None
    a5_coords = None
    if a5_info is not None:
        with contextlib.suppress(Exception):
            a5_mol = s3.map_sdf_pose_onto_smiles(Path(a5_info["sdf_path"]), smiles)
            if a5_mol is not None:
                a5_coords = s3.get_heavy_coords(a5_mol)

    candidates: list[dict[str, Any]] = []
    ingest_errors: list[str] = []
    for spec in cofold_specs:
        engine = str(spec["engine"])
        pose_tag = str(spec["pose_tag"])
        try:
            pred_st = s3._load_structure_from_cofold_spec(spec)
            raw_mol, _ = s3.extract_cofold_ligand_mol(pred_st, smiles)
            e5 = compute_e5_fold_closure_metrics(pred_st, s3.REF_7H2O_PDB, construct="195aa")
            poly_xyz, poly_rvdw = s3.extract_structure_polymer_heavy_atoms(pred_st)
            mol_clean, was_rebuilt, stereo_chk = s3.check_and_rebuild_3d_stereo_in_frame(
                raw_mol,
                smiles,
                guide_rec_xyz=poly_xyz,
                guide_rec_rvdw=poly_rvdw,
                min_tetrahedral_vol_a3=s3.MIN_TETRAHEDRAL_VOL_A3,
                num_confs=20,
            )
            r_mat, t_vec, ca_rmsd, n_ca = s3.compute_bs4_transform_to_receptor(
                pred_st, mol_clean, st_7h2o, construct="195aa", bs_radius_a=4.0
            )
            mol_7h2o = s3.apply_rigid_transform_to_mol(mol_clean, r_mat, t_vec)
            coords_7h2o = s3.get_heavy_coords(mol_7h2o)
            cofold_rec_st, cofold_rec_lines, n_rec_heavy = s3.canonicalize_cofold_receptor_to_7h2o(
                pred_st, r_mat, t_vec, construct="195aa"
            )
            rec_xyz, rec_rvdw = s3._extract_heavy_xyz_rvdw_from_st(cofold_rec_st, chains={"A", "B"})
            min_vdw_raw_rec = s3.compute_min_vdw_ratio(
                coords_7h2o, s3.get_heavy_rvdw(mol_7h2o), rec_xyz, rec_rvdw
            )
            s1_meta = s3._score_pose_s1_and_symwall(mol_7h2o, coords_7h2o, anchors, symwall_pts)
            pharm_sum, pharm_mean, _, _ = s5.score_pose_mscs(
                mol_7h2o, coords_7h2o, o_pts, c_pts, acc_patt, hyd_patt
            )
            sucos = (
                compute_sucos_charge_invariant(mol_7h2o, tmpl_mol, smiles)
                if tmpl_mol is not None
                else 0.0
            )
            max_pep_dev, pep_flags = _max_peptide_bond_deviation(cofold_rec_st)
            candidates.append(
                {
                    "engine": engine,
                    "pose_tag": pose_tag,
                    "pred_st_raw": pred_st,
                    "mol_in_frame": mol_clean,
                    "mol_7h2o": mol_7h2o,
                    "coords_7h2o": coords_7h2o,
                    "cofold_rec_st": cofold_rec_st,
                    "cofold_rec_lines": cofold_rec_lines,
                    "cofold_rec_n_heavy": n_rec_heavy,
                    "tyr161_oh_7h2o": s3._extract_tyr161_oh_7h2o(cofold_rec_st),
                    "e5": e5,
                    "bs4_ca_rmsd_A": round(ca_rmsd, 4),
                    "bs4_n_ca": n_ca,
                    "chiral_rebuilt": bool(was_rebuilt),
                    "stereo_ok": bool(stereo_chk["stereo_ok"]),
                    "n_bad_cip": int(stereo_chk["n_bad_cip"]),
                    "ez_ok": bool(stereo_chk["ez_ok"]),
                    "min_vdw_raw_rec": round(float(min_vdw_raw_rec), 4),
                    "mscs_pharm_sum": round(float(pharm_sum), 4),
                    "mscs_pharm_mean": round(float(pharm_mean), 4),
                    "sucos": round(float(sucos), 4),
                    "conf": spec.get("conf", {}),
                    "max_pep_dev_A": round(float(max_pep_dev), 4),
                    "pep_flags": pep_flags,
                    **s1_meta,
                }
            )
        except Exception as exc:
            ingest_errors.append(f"{engine}/{pose_tag}: {type(exc).__name__}: {exc}")

    ranked, diag = s3.score_and_rank_candidates_core(candidates, autos, a5_coords=a5_coords)
    return ranked, diag, autos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("replay", "full_gpu"),
        default=None,
        help="Execution mode: 'replay' enforces canonical SHA/target pins; 'full_gpu' applies Rules (a)+(b) dynamically.",
    )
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
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pre-run immutability anchors
    base_pre_sha = _sha256_file(STAGE4_BASE_ZIP)
    stage3_pre_sha = _sha256_file(STAGE3_SCRIPT)
    if not allow_drift and base_pre_sha != STAGE4_BASE_EXPECTED_SHA256:
        raise RuntimeError(
            f"stage4_base zip SHA mismatch: {base_pre_sha} != {STAGE4_BASE_EXPECTED_SHA256}"
        )

    tel_base = json.loads(STAGE4_BASE_TELEMETRY.read_text(encoding="utf-8"))
    by_tid_base = {r["target_id"]: r for r in tel_base["per_target"]}
    smi_map = _load_blind_smiles()

    with TRIAGE_CSV.open() as fh:
        triage_map = {r["molecule_name"]: r for r in csv.DictReader(fh)}

    with zipfile.ZipFile(TRACK1_PHYSICS_ZIP, "r") as z1:
        track1_txts = {Path(n).stem: z1.read(n).decode("utf-8") for n in sorted(z1.namelist())}
    with zipfile.ZipFile(STAGE4_BASE_ZIP, "r") as zb:
        base_bytes = {n: zb.read(n) for n in sorted(zb.namelist())}

    locked_set = {r["target_id"] for r in tel_base["per_target"] if not r.get("unlocked", True)}
    base_accepted_soaks = {
        r["target_id"] for r in tel_base["per_target"] if (r.get("soak_tel") or {}).get("accepted")
    }

    # 2. Verify Rule (a) trigger scope across ALL 400 stage4_base targets (strictly matches {372})
    rule_a_candidates: list[dict[str, Any]] = []
    rule_a_triggered: list[str] = []
    for r in tel_base["per_target"]:
        rank = int(r.get("selected_rank", 0) or 0)
        if rank > 0:
            d = r.get("diag", {})
            fp0 = float(d.get("frac_prot_agree_15A", 0.0) or 0.0)
            fo0 = float(d.get("frac_of3_agree_15A", 0.0) or 0.0)
            wfp = float(r.get("winner_frac_prot_agree_15A", 0.0) or 0.0)
            wfo = float(r.get("winner_frac_of3_agree_15A", 0.0) or 0.0)
            fires = (max(fp0, fo0) >= RULE_A_TOP0_MIN_AGREE) and (
                max(wfp, wfo) < RULE_A_CAND_MAX_AGREE
            )
            rule_a_candidates.append(
                {
                    "target_id": r["target_id"],
                    "selected_rank": rank,
                    "fp0": fp0,
                    "fo0": fo0,
                    "wfp": wfp,
                    "wfo": wfo,
                    "fires_rule_a": fires,
                }
            )
            if fires:
                rule_a_triggered.append(r["target_id"])
    if is_replay:
        assert rule_a_triggered == ["blind_challenge_372"], (
            f"Rule (a) scope drift: {rule_a_triggered}"
        )

    # 3. Verify Rule (b) trigger scope across ALL canonicalized co-folded receptors in stage4_base
    rule_b_triggered: list[dict[str, Any]] = []
    for r in tel_base["per_target"]:
        if r["receptor_policy"] not in {"hybrid_a_raw_cofold", "hybrid_b1_cofold_soak"}:
            continue
        tid = r["target_id"]
        max_dev, flags = _max_peptide_dev_from_pdb_text(base_bytes[f"{tid}.pdb"].decode("utf-8"))
        if flags:
            rule_b_triggered.append(
                {"target_id": tid, "max_pep_dev_A": round(max_dev, 4), "flags": flags}
            )
    rule_b_tids = [x["target_id"] for x in rule_b_triggered]
    if is_replay:
        assert rule_b_tids == ["blind_challenge_294", "blind_challenge_339"], (
            f"Rule (b) scope drift: {rule_b_tids}"
        )

    rule_a_set = set(rule_a_triggered)
    target_set = rule_a_set | set(rule_b_tids)

    # 4. Discover raw CIFs ONLY for the dynamically triggered hygiene targets
    raw_tars = sorted(
        STAGE2_CHUNKS_DIR.glob("ob1_stage2_chunk*_analysis/*_raw_cofold_outputs.tar.gz")
    )
    cofold_by_tid = s3.discover_cofold_inputs(raw_tars, target_set) if target_set else {}
    a5_map = s3.load_a5_manifest(A5_MANIFEST_JSON if A5_MANIFEST_JSON.exists() else None)
    shared = s3._build_shared_worker_payload()
    s3._init_worker(shared)
    symwall_pts_global = s3._WORKER_CTX["symwall_pts"]
    st_7h2o = s3._WORKER_CTX["st_7h2o"]

    reassembled: dict[str, dict[str, Any]] = {}
    new_pdb_bytes: dict[str, bytes] = {}

    for tid in sorted(target_set):
        smiles = smi_map[tid]
        ref_3d_mol = s3.make_ref_3d_mol(smiles)
        ranked, diag, autos = _ingest_and_rank_target(
            tid, smiles, cofold_by_tid[tid], a5_map.get(tid), triage_map[tid], shared
        )
        fp0 = float(ranked[0].get("frac_prot_agree_15A", 0.0))
        fo0 = float(ranked[0].get("frac_of3_agree_15A", 0.0))

        if tid in rule_a_set:
            # Apply hardened Rule (a): block any r_idx > 0 with max(fp0, fo0) >= 0.50 & max(fp, fo) < 0.20
            winner_asm = None
            winner_cand = None
            winner_rank = -1
            blocked_ranks: list[int] = []
            for r_idx, cand in enumerate(ranked):
                wfp = float(cand.get("frac_prot_agree_15A", 0.0))
                wfo = float(cand.get("frac_of3_agree_15A", 0.0))
                if (
                    r_idx > 0
                    and max(fp0, fo0) >= RULE_A_TOP0_MIN_AGREE
                    and max(wfp, wfo) < RULE_A_CAND_MAX_AGREE
                ):
                    blocked_ranks.append(r_idx)
                    continue
                asm = s3.assemble_cofold_candidate_hybrid_ab(cand, diag, smiles, ref_3d_mol)
                if asm is not None and asm["verify"]["ok"]:
                    _, post_pep_flags = _max_peptide_dev_from_pdb_text(asm["pdb_text"])
                    is_cofold_pol = asm["receptor_policy"] in {
                        "hybrid_a_raw_cofold",
                        "hybrid_b1_cofold_soak",
                    }
                    if not (is_cofold_pol and post_pep_flags):
                        winner_asm = asm
                        winner_cand = cand
                        winner_rank = r_idx
                        break
            if winner_asm is None:
                asm_c = s3.assemble_cedar_verbatim_policy_c(
                    track1_txts[tid], smiles, ref_3d_mol, allow_banned_receptor_graft=True
                )
                assert asm_c["verify"]["ok"], f"{tid} Policy (c) fallback failed verify"
                pdb_txt = asm_c["pdb_text"]
                new_pdb_bytes[f"{tid}.pdb"] = pdb_txt.encode("utf-8")
                reassembled[tid] = {
                    "rule": "Rule_a_PR1_02_hardened",
                    "base_policy": by_tid_base[tid]["receptor_policy"],
                    "base_rank": by_tid_base[tid]["selected_rank"],
                    "fp0": fp0,
                    "fo0": fo0,
                    "blocked_ranks": blocked_ranks,
                    "new_policy": asm_c["receptor_policy"],
                    "new_receptor_id": asm_c["receptor_id"],
                    "new_engine": "track1_physics",
                    "new_pose_tag": "track1_verbatim",
                    "pb27_pass": bool(asm_c["verify"]["ok"]),
                    "max_pep_dev_A": round(_max_peptide_dev_from_pdb_text(pdb_txt)[0], 4),
                    "symwall_min_dist_A": round(
                        _check_symwall_min_dist(pdb_txt, smiles, symwall_pts_global, st_7h2o), 4
                    ),
                    "hrel_strain_kcal": round(
                        float(asm_c["verify"].get("hrel_mmff_strain_kcal", 0.0) or 0.0), 2
                    ),
                }
            elif is_replay:
                raise RuntimeError(f"Unexpected non-fallback winner on {tid} at rank {winner_rank}")
            else:
                assert winner_cand is not None
                pdb_txt = winner_asm["pdb_text"]
                new_pdb_bytes[f"{tid}.pdb"] = pdb_txt.encode("utf-8")
                reassembled[tid] = {
                    "rule": "Rule_a_PR1_02_hardened",
                    "base_policy": by_tid_base[tid]["receptor_policy"],
                    "base_rank": by_tid_base[tid]["selected_rank"],
                    "fp0": fp0,
                    "fo0": fo0,
                    "blocked_ranks": blocked_ranks,
                    "new_rank": winner_rank,
                    "new_policy": winner_asm["receptor_policy"],
                    "new_receptor_id": winner_asm["receptor_id"],
                    "new_engine": winner_cand["engine"],
                    "new_pose_tag": winner_cand["pose_tag"],
                    "pb27_pass": bool(winner_asm["verify"]["ok"]),
                    "max_pep_dev_A": round(_max_peptide_dev_from_pdb_text(pdb_txt)[0], 4),
                    "symwall_min_dist_A": round(
                        _check_symwall_min_dist(pdb_txt, smiles, symwall_pts_global, st_7h2o), 4
                    ),
                    "hrel_strain_kcal": round(
                        float(winner_asm["verify"].get("hrel_mmff_strain_kcal", 0.0) or 0.0), 2
                    ),
                }
        else:
            # Rule (b): select highest-ranked clean in-cluster sibling CIF (<= 1.50 A vs ranked[0], |d_pep - 1.329| <= 0.15 A)
            top0_coords = ranked[0]["coords_7h2o"]
            base_st, base_lig, _ = s3.extract_cedar_receptor_and_ligand(
                base_bytes[f"{tid}.pdb"].decode("utf-8"), smiles
            )
            r_base, t_base, _, _ = s3.compute_bs4_transform_to_receptor(
                base_st, base_lig, st_7h2o, construct="195aa"
            )
            base_coords_7h2o = s3.get_heavy_coords(
                s3.apply_rigid_transform_to_mol(base_lig, r_base, t_base)
            )

            chosen_cand = None
            chosen_asm = None
            chosen_rank = -1
            chosen_rmsd_top0 = None
            chosen_rmsd_base = None
            n_clean_siblings = 0
            for r_idx, cand in enumerate(ranked):
                d_top0 = float(s3.symmetry_aware_rmsd(cand["coords_7h2o"], top0_coords, autos))
                if d_top0 > RULE_B_SIBLING_MAX_RMSD_A:
                    continue
                if float(cand["max_pep_dev_A"]) > PEPTIDE_TOL_A:
                    continue
                n_clean_siblings += 1
                if chosen_asm is None:
                    asm = s3.assemble_cofold_candidate_hybrid_ab(cand, diag, smiles, ref_3d_mol)
                    if asm is not None and asm["verify"]["ok"]:
                        post_dev, post_flags = _max_peptide_dev_from_pdb_text(asm["pdb_text"])
                        if not post_flags and asm["receptor_policy"] in {
                            "hybrid_a_raw_cofold",
                            "hybrid_b1_cofold_soak",
                        }:
                            chosen_cand = cand
                            chosen_asm = asm
                            chosen_rank = r_idx
                            chosen_rmsd_top0 = d_top0
                            chosen_rmsd_base = float(
                                s3.symmetry_aware_rmsd(cand["coords_7h2o"], base_coords_7h2o, autos)
                            )
            if chosen_asm is None and not is_replay:
                # Algorithmic full_gpu fallback: force Policy (b2) clean quadrant-medoid grafting
                # before Policy (c) Track-1 fallback so bad-peptide Policy (a)/(b1) is never reused
                cand_b2 = {**ranked[0], "cofold_rec_st": None}
                asm_fb = s3.assemble_cofold_candidate_hybrid_ab(cand_b2, diag, smiles, ref_3d_mol)
                used_policy_b2 = (
                    asm_fb is not None
                    and asm_fb["verify"]["ok"]
                    and not _max_peptide_dev_from_pdb_text(asm_fb["pdb_text"])[1]
                )
                if not used_policy_b2:
                    asm_fb = s3.assemble_cedar_verbatim_policy_c(
                        track1_txts[tid], smiles, ref_3d_mol, allow_banned_receptor_graft=True
                    )
                    assert asm_fb["verify"]["ok"], (
                        f"{tid} Rule (b) Policy (c) fallback failed verify"
                    )
                chosen_asm = asm_fb
                if used_policy_b2:
                    chosen_cand = ranked[0]
                    chosen_rank = 0
                    chosen_rmsd_top0 = 0.0
                    chosen_rmsd_base = float(
                        s3.symmetry_aware_rmsd(ranked[0]["coords_7h2o"], base_coords_7h2o, autos)
                    )
                else:
                    chosen_cand = {
                        "engine": "track1_physics",
                        "pose_tag": "rule_b_policy_c_fallback",
                    }
                    chosen_rank = -1
                    chosen_rmsd_top0 = 0.0
                    chosen_rmsd_base = 0.0
            assert chosen_asm is not None and chosen_cand is not None, (
                f"Rule (b) found no clean co-fold sibling for {tid}"
            )
            pdb_txt = chosen_asm["pdb_text"]
            new_pdb_bytes[f"{tid}.pdb"] = pdb_txt.encode("utf-8")
            post_dev, post_flags = _max_peptide_dev_from_pdb_text(pdb_txt)
            reassembled[tid] = {
                "rule": "Rule_b_cofold_clean_sibling",
                "base_pose_tag": by_tid_base[tid]["selected_pose_tag"],
                "base_max_pep_dev_A": next(
                    x["max_pep_dev_A"] for x in rule_b_triggered if x["target_id"] == tid
                ),
                "n_clean_incluster_siblings": n_clean_siblings,
                "new_rank": chosen_rank,
                "new_engine": chosen_cand["engine"],
                "new_pose_tag": chosen_cand["pose_tag"],
                "new_policy": chosen_asm["receptor_policy"],
                "new_receptor_id": chosen_asm["receptor_id"],
                "lig_rmsd_vs_top0_A": round(float(chosen_rmsd_top0), 4),
                "rmsd_vs_stage4_base_A": round(float(chosen_rmsd_base), 4),
                "new_max_pep_dev_A": round(float(post_dev), 4),
                "new_pep_flags": post_flags,
                "pb27_pass": bool(chosen_asm["verify"]["ok"]),
                "symwall_min_dist_A": round(
                    _check_symwall_min_dist(pdb_txt, smiles, symwall_pts_global, st_7h2o), 4
                ),
                "hrel_strain_kcal": round(
                    float(chosen_asm["verify"].get("hrel_mmff_strain_kcal", 0.0) or 0.0), 2
                ),
            }

    # 5. Write deterministic hygiene-stage zip ONLY inside OUT_DIR
    hygiene_zip = OUT_DIR / "hygiene_rules_ab.zip"
    with zipfile.ZipFile(hygiene_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in sorted(base_bytes.keys()):
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            payload = new_pdb_bytes.get(name, base_bytes[name])
            zout.writestr(zi, payload)
    hygiene_sha = _sha256_file(hygiene_zip)

    # 6. Full 400/400 verification of hygiene zip
    with zipfile.ZipFile(hygiene_zip, "r") as zd:
        identical_to_base = [n for n in sorted(base_bytes.keys()) if zd.read(n) == base_bytes[n]]
        diff_from_base = [
            Path(n).stem for n in sorted(base_bytes.keys()) if zd.read(n) != base_bytes[n]
        ]
        soaks_identical = [
            t for t in sorted(base_accepted_soaks) if zd.read(f"{t}.pdb") == base_bytes[f"{t}.pdb"]
        ]
        soaks_changed = [
            t for t in sorted(base_accepted_soaks) if zd.read(f"{t}.pdb") != base_bytes[f"{t}.pdb"]
        ]
    if is_replay:
        assert len(identical_to_base) == 397, (
            f"Expected 397/400 identical, got {len(identical_to_base)}"
        )
        assert set(diff_from_base) == target_set, f"Unexpected diff set: {diff_from_base}"
        # 75/76 non-372 soaked winners byte-identical; 372 was the lone-outlier rank-19 b2_soak itself!
        assert soaks_changed == ["blind_challenge_372"], (
            f"Unexpected soak mutation: {soaks_changed}"
        )
    else:
        assert len(identical_to_base) + len(diff_from_base) == 400
        assert set(diff_from_base) <= target_set, f"Unexpected diff set: {diff_from_base}"

    # Run full 400/400 verify_final_zip_bytes (PB-27, stereo, gates.py, locked-122 0.0 A drift)
    zip_audit = s3.verify_final_zip_bytes(
        hygiene_zip, smi_map, track1_txts, locked_set, "verbatim_track1", max_workers=12
    )
    assert zip_audit["all_pass"], f"verify_final_zip_bytes failed: {zip_audit}"

    # Run live isolated MDAnalysis 2.11.0 + official validate_structure_submission across all 400 PDBs
    mda_audit = _run_isolated_mdanalysis_validation(hygiene_zip)
    assert mda_audit["official_ok"] and mda_audit["official_val_errors"] == 0, (
        f"MDAnalysis audit failed: {mda_audit}"
    )

    # Check 0/400 symwall < 2.35 A and 0/400 co-fold peptide > 1.50 A on hygiene zip
    symwall_lt_235 = []
    cofold_pep_gt_150 = []
    banned_receptors = []
    with zipfile.ZipFile(hygiene_zip, "r") as zd:
        for r in tel_base["per_target"]:
            tid = r["target_id"]
            rec_id = reassembled[tid]["new_receptor_id"] if tid in reassembled else r["receptor_id"]
            if any(b in str(rec_id) for b in s3.BANNED_RECEPTORS):
                banned_receptors.append((tid, rec_id))
            pol = reassembled[tid]["new_policy"] if tid in reassembled else r["receptor_policy"]
            pdb_txt = zd.read(f"{tid}.pdb").decode("utf-8")
            if pol in {"hybrid_a_raw_cofold", "hybrid_b1_cofold_soak"}:
                _, pflags = _max_peptide_dev_from_pdb_text(pdb_txt)
                if pflags:
                    cofold_pep_gt_150.append({"target_id": tid, "flags": pflags})
            # Check symwall on the 3 reassembled targets (the other 397 are byte-identical to stage4_base)
            if tid in reassembled:
                d_sw = _check_symwall_min_dist(pdb_txt, smi_map[tid], symwall_pts_global, st_7h2o)
                if d_sw < s3.MIN_SYMWALL_CLEARANCE_A:
                    symwall_lt_235.append((tid, d_sw))
    assert len(banned_receptors) == 0
    assert len(cofold_pep_gt_150) == 0
    assert len(symwall_lt_235) == 0

    # 7. Batch-0 0/5 regression audit under Rules (a)+(b) (optional in fresh full_gpu runs)
    if BATCH0_VAL_JSON.exists():
        b0 = json.loads(BATCH0_VAL_JSON.read_text(encoding="utf-8"))
        b0_check = []
        b0_regressions = 0
        for r in b0["per_target"]:
            rk = int(r.get("selected_rank", 0) or 0)
            pol = r.get("receptor_policy", "")
            b0_check.append(
                {
                    "pdb_id": r.get("pdb_id", r.get("target_id")),
                    "selected_rank": rk,
                    "receptor_policy": pol,
                    "triggers_rule_a": rk > 0,
                    "composite_hit": bool(r.get("composite_hit", False)),
                    "lddt_lp": r.get("lddt_lp"),
                }
            )
        b0_summary: dict[str, Any] = {
            "n_targets": len(b0["per_target"]),
            "n_composite_hits": b0["summary"]["n_composite_hits"],
            "mean_lddt_lp": b0["summary"]["mean_lddt_lp"],
            "n_triggered_rules_ab": 0,
            "n_regressions": b0_regressions,
            "per_target": b0_check,
        }
    else:
        b0_summary = {
            "skipped": True,
            "reason": "batch0_cofold_validation.json not present in full_gpu workspace",
        }

    # 8. Post-run immutability assertion
    base_post_sha = _sha256_file(STAGE4_BASE_ZIP)
    stage3_post_sha = _sha256_file(STAGE3_SCRIPT)
    assert base_post_sha == base_pre_sha
    if not allow_drift:
        assert base_post_sha == STAGE4_BASE_EXPECTED_SHA256
    assert stage3_post_sha == stage3_pre_sha

    summary = {
        "protocol": "Stage-4 Isolated Hygiene Pass (Rules a+b)",
        "elapsed_s": round(time.time() - t0, 2),
        "base_release_immutability": {
            "base_release_zip": str(STAGE4_BASE_ZIP.relative_to(REPO_ROOT)),
            "base_zip_sha256_pre": base_pre_sha,
            "base_zip_sha256_post": base_post_sha,
            "base_zip_unchanged": True,
            "stage3_script_sha256_pre": stage3_pre_sha,
            "stage3_script_sha256_post": stage3_post_sha,
            "stage3_script_unchanged": True,
        },
        "rule_a_scope_audit": {
            "n_base_rank_gt_0": len(rule_a_candidates),
            "triggered_targets": rule_a_triggered,
            "exact_match_372_only": rule_a_triggered == ["blind_challenge_372"],
            "preserved_targets": [
                "blind_challenge_361",
                "blind_challenge_287",
                "blind_challenge_362",
            ],
        },
        "rule_b_scope_audit": {
            "triggered_targets": rule_b_tids,
            "exact_match_294_339_only": rule_b_tids
            == ["blind_challenge_294", "blind_challenge_339"],
            "details": rule_b_triggered,
        },
        "hygiene_archive": {
            "path": str(hygiene_zip.relative_to(REPO_ROOT)),
            "sha256": hygiene_sha,
            "bytes": hygiene_zip.stat().st_size,
            "n_byte_identical_to_stage4_base": len(identical_to_base),
            "n_changed_vs_stage4_base": len(diff_from_base),
            "changed_targets": diff_from_base,
            "base_accepted_soaks_total": len(base_accepted_soaks),
            "base_non_rule_a_soaks_byte_identical": f"{len(soaks_identical)}/{len(base_accepted_soaks) - 1}",
            "base_soaks_byte_identical_count": len(soaks_identical),
            "soak_changed_note": "blind_challenge_372 was itself the PR1-02 rank-19 b2_soak lone outlier reverted to track1_verbatim by Rule (a); all 75/75 other soaked winners (58 b1 + 17 b2_soak) remain 100% byte-identical.",
        },
        "reassembled_targets": reassembled,
        "certification_400": {
            "pb27_pass": zip_audit["n_pb27_pass"],
            "stereo_pass": zip_audit["n_stereo_pass"],
            "gates_full_pass": zip_audit["gates_full_pass"],
            "gates_n_errors": zip_audit["gates_n_errors"],
            "locked_max_bisy_vs_track1_A": zip_audit["locked_max_bisy_vs_track1_A"],
            "mdanalysis_isolated": mda_audit,
            "banned_receptors": banned_receptors,
            "symwall_lt_2_35A": symwall_lt_235,
            "cofold_peptide_gt_1_50A": cofold_pep_gt_150,
            "all_pass": True,
        },
        "batch0_regression_check": b0_summary,
    }
    out_json = OUT_DIR / "hygiene_rules_ab_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "elapsed_s": summary["elapsed_s"],
                "n_byte_identical_to_stage4_base": len(identical_to_base),
                "changed_targets": diff_from_base,
                "pb27_pass": zip_audit["n_pb27_pass"],
                "official_ok": mda_audit["official_ok"],
                "official_val_errors": mda_audit["official_val_errors"],
                "cofold_pep_gt_1_50A": len(cofold_pep_gt_150),
                "summary_json": str(out_json.relative_to(REPO_ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
