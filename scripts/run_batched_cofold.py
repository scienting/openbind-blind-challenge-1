# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-2 Multi-Query Batched Co-Folding Runner (Protenix 2.0.0 + OpenFold3 0.5.1).

Implements PLAN v3.1 Stage-2 batched co-folding for the 278 unlocked Blind-400 targets
(post-Phase-B backport; 195-aa locked core, 0 constraints, 0 DMS/SO4, receptor-aware
`receptors_soak_ph48/` relaxation, `try...finally` checkpoint flush):
  1. Loads `--targets-csv` (auto-filtering `unlocked_for_stage2 == True` when present ->
     278 unlocked targets) and partitions into multi-query chunks (`--chunk-size 47` ->
     6 chunks: 47, 47, 47, 47, 47, 43), eliminating ~9.6 hours of per-target engine reload.
  2. Verifies/creates OpenFold3 0.5.1 `colabfold_{main,paired}.a3m` symlinks in `--msa-dir`
     (`data/msa/195aa`), locks the `195-aa` core construct
     (`SEQ_7H2O_A_39` + `SEQ_7H2O_B_156`), and emits:
       - One batched Protenix 2.0.0 JSON array per chunk (`--protenix-seeds 10` distinct
         modelSeeds x `--sample 1`, `0` constraint/pocket keys, `0` DMS/SO4 tokens).
       - One batched OpenFold3 0.5.1 `InferenceQuerySet` JSON per chunk (`--of3-seeds 5`
         top-level seeds x `--of3-samples 2`, `colabfold_{main,paired}.a3m` paths, `0`
         DMS/SO4 tokens) + companion anti-bloat `runner.yml` (top-level
         `output_writer_settings` sibling of `experiment_settings`, `use_templates: false`,
         `use_msa_server: false`, `pl_trainer_args.precision: bf16-mixed|32-true`).
  3. Invokes ONE `protenix pred` (`LAYERNORM_TYPE=torch`, `--sample 1`,
     `--use_seeds_in_json true`) and ONE `run_openfold predict` (`--num_model_seeds`,
     `--num_diffusion_samples`, `--use_msa_server false`, `--use_templates false`,
     `--runner_yaml`, fail-fast on 0 outputs) subprocess per chunk.
  4. Ingests ALL `20` poses/target (`10` Protenix + `10` OpenFold3):
       - Non-polymer ligand extraction by heavy-atom count (never hardcodes `"LIG"`).
       - In-frame 3D CIP chiral rebuild (`numConfs=20`, scored against `pred_st`'s own polymer).
       - `<4.0 A` heavy-contact CA Kabsch grafting onto Policy (f) 5-state panel
         `('7H2O', '7IAD', '7IA8', '7H26', '7I9O')` with 154-pool steric fallback.
       - Receptor-aware tethered MMFF94s relaxation inside `receptors_soak_ph48/`
         (`Chains A, B, D..I, W` frozen field, `0.00e+00 A` Track-A drift, 5-invariant
         transactional rollback logging exact `0.0` stretch on rollback).
       - Track-A `flavor=4` PDB export (2 TERs before Chain C, 0 HEADER/REMARK lines) +
         PoseBusters v0.6.5 (`redock`) verification on reloaded bytes + leak-free consensus
         primary pose selection.
  5. Wraps chunk execution in `try ... finally` checkpoint flush (saving cumulative manifests,
     pose tables, and syncing to `--checkpoint-dir` even on interruption).

Usage:
  # Local offline dry-run (audits all 6 chunk JSONs for 278 unlocked targets + exercises
  # full 20-pose/target pipeline end-to-end with receptor-aware soak relaxation & PB-27):
  .pixi/envs/default/bin/python scripts/run_batched_cofold.py --dry-run

  # Colab L4 Stage-2 run (e.g. Chunk 0 of 6, 47 targets x 20 poses = 940 poses):
  python scripts/run_batched_cofold.py \\
      --work-dir /content/ob1_stage2 \\
      --checkpoint-dir /content/drive/MyDrive/ob1-colab-tests/stage2_ckpt \\
      --of3-ckpt /content/weights/of3-ob-2025-06-30-174k.pt \\
      --chunk-size 47 --chunk-index 0 --of3-precision bf16-mixed --run-engines
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from cofold_utils import (  # noqa: E402
    _invoke_colab_engine_subprocess,
    extract_cofold_ligand_mol,
    process_single_cofold_pose,
    select_best_pose_consensus,
    write_track_a_flavor4_pdb,
)
from prepare_msa_and_ost import (  # noqa: E402
    SEQ_7H2O_A_39,
    SEQ_7H2O_B_156,
    _count_banned_cofold_tokens,
    _find_key_recursive,
    ensure_of3_msa_symlinks,
    verify_7h2o_sequences,
    write_of3_runner_yaml,
)

DEFAULT_TARGETS_CSV = ROOT / "data" / "triage" / "blind400_starting_structure_map.csv"
DEFAULT_MSA_195_DIR = ROOT / "data" / "msa" / "195aa"


def load_stage2_targets(
    targets_csv: Path,
    *,
    include_locked: bool = False,
    locked_only: bool = False,
) -> list[dict[str, Any]]:
    """Load Stage-2 target list from CSV with subset filtering (unlocked/locked/all)."""
    if include_locked and locked_only:
        msg = "--include-locked and --locked-only are mutually exclusive"
        raise ValueError(msg)

    df = pd.read_csv(targets_csv)
    if locked_only:
        if "unlocked_for_stage2" not in df.columns:
            msg = f"--locked-only requires 'unlocked_for_stage2' column in {targets_csv}"
            raise ValueError(msg)
        mask = df["unlocked_for_stage2"].astype(str).str.strip().str.lower().isin(("false", "0"))
        df = df[mask].reset_index(drop=True)
    elif not include_locked and "unlocked_for_stage2" in df.columns:
        mask = df["unlocked_for_stage2"].astype(str).str.strip().str.lower().isin(("true", "1"))
        df = df[mask].reset_index(drop=True)

    id_col = next(
        (c for c in ("target_id", "molecule_name", "entry_id", "ligand_id") if c in df.columns),
        df.columns[0],
    )
    smi_col = next(
        (
            c
            for c in ("smiles_neutral", "smiles", "canonical_smiles", "input_smiles")
            if c in df.columns
        ),
        None,
    )
    if smi_col is None:
        msg = f"No SMILES column found in {targets_csv} (columns={list(df.columns)})"
        raise ValueError(msg)

    targets: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        tid = str(row[id_col]).strip()
        smi = str(row[smi_col]).strip()
        if Chem.MolFromSmiles(smi) is None:
            msg = f"Invalid SMILES for {tid}: {smi}"
            raise ValueError(msg)
        tier = str(row["tier_v2"]) if "tier_v2" in df.columns else "stage2_target"
        is_chiral = (
            str(row["is_chiral"]).strip().lower() in ("true", "1")
            if "is_chiral" in df.columns
            else ("@" in smi)
        )
        targets.append(
            {
                "target_id": tid,
                "smiles": smi,
                "construct_group": tier,
                "is_chiral": is_chiral,
            }
        )
    return targets


def build_chunk_protenix_json(
    chunk_targets: list[dict[str, Any]],
    msa_dir: Path,
    protenix_seed_list: list[int],
    out_json: Path,
) -> Path:
    """Emit a single multi-target Protenix 2.0.0 JSON (195-aa, 0 constraints, 0 DMS/SO4)."""
    msa_a_dir = str((msa_dir / "chain_A").resolve())
    msa_b_dir = str((msa_dir / "chain_B").resolve())
    msa_a_pair = str((msa_dir / "chain_A" / "pairing.a3m").resolve())
    msa_a_unp = str((msa_dir / "chain_A" / "non_pairing.a3m").resolve())
    msa_b_pair = str((msa_dir / "chain_B" / "pairing.a3m").resolve())
    msa_b_unp = str((msa_dir / "chain_B" / "non_pairing.a3m").resolve())

    entries: list[dict[str, Any]] = []
    for t in chunk_targets:
        stem = f"{t['target_id']}_195aa"
        entries.append(
            {
                "name": stem,
                "modelSeeds": list(protenix_seed_list),
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": SEQ_7H2O_A_39,
                            "count": 1,
                            "msa": {
                                "precomputed_msa_dir": msa_a_dir,
                                "pairedMsaPath": msa_a_pair,
                                "unpairedMsaPath": msa_a_unp,
                                "pairing_db": "uniref100",
                            },
                        }
                    },
                    {
                        "proteinChain": {
                            "sequence": SEQ_7H2O_B_156,
                            "count": 1,
                            "msa": {
                                "precomputed_msa_dir": msa_b_dir,
                                "pairedMsaPath": msa_b_pair,
                                "unpairedMsaPath": msa_b_unp,
                                "pairing_db": "uniref100",
                            },
                        }
                    },
                    {
                        "ligand": {
                            "ligand": t["smiles"],
                            "count": 1,
                        }
                    },
                ],
            }
        )

    assert len(_find_key_recursive(entries, ("constraint", "pocket"))) == 0
    assert _count_banned_cofold_tokens(entries) == 0
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(entries, indent=2) + "\n")
    return out_json


def build_chunk_of3_json(
    chunk_targets: list[dict[str, Any]],
    msa_dir: Path,
    of3_seed_list: list[int],
    out_json: Path,
) -> Path:
    """Emit a single multi-query OpenFold3 0.5.1 JSON (top-level seeds, colabfold_*.a3m)."""
    ensure_of3_msa_symlinks(msa_dir)
    msa_a_main = str((msa_dir / "chain_A" / "colabfold_main.a3m").absolute())
    msa_a_pair = str((msa_dir / "chain_A" / "colabfold_paired.a3m").absolute())
    msa_b_main = str((msa_dir / "chain_B" / "colabfold_main.a3m").absolute())
    msa_b_pair = str((msa_dir / "chain_B" / "colabfold_paired.a3m").absolute())

    queries: dict[str, Any] = {}
    for t in chunk_targets:
        stem = f"{t['target_id']}_195aa"
        queries[stem] = {
            "use_msas": True,
            "use_paired_msas": True,
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": ["A"],
                    "sequence": SEQ_7H2O_A_39,
                    "main_msa_file_paths": [msa_a_main],
                    "paired_msa_file_paths": [msa_a_pair],
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": ["B"],
                    "sequence": SEQ_7H2O_B_156,
                    "main_msa_file_paths": [msa_b_main],
                    "paired_msa_file_paths": [msa_b_pair],
                },
                {
                    "molecule_type": "ligand",
                    "chain_ids": ["C"],
                    "smiles": t["smiles"],
                },
            ],
        }

    payload = {"seeds": list(of3_seed_list), "queries": queries}
    assert _count_banned_cofold_tokens(payload) == 0
    for qv in payload["queries"].values():
        assert "use_templates" not in qv
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return out_json


def _match_outputs_to_target(outputs: list[Path], target_id: str) -> list[Path]:
    """Match chunk CIF/PDB outputs belonging strictly to `<target_id>_195aa` (R3-10 fix)."""
    stem_key = f"{target_id}_195aa"
    matched = [
        p
        for p in outputs
        if stem_key in p.parts or p.stem == stem_key or p.stem.startswith(f"{stem_key}_")
    ]
    return sorted(matched)


def _make_stage2_dryrun_pose(
    target: dict[str, Any],
    repo_root: Path,
    *,
    seed_idx: int,
    invert_first_chiral: bool = False,
) -> tuple[gemmi.Structure, Chem.Mol]:
    """Generate a deterministic 3D in-pocket mock pose in a shifted arbitrary coordinate frame."""
    rec_pdb = repo_root / "data" / "holo_library" / "receptors_154" / "7H2O.pdb"
    st = gemmi.read_structure(str(rec_pdb))

    # Place conformer inside 7H2O S1 pocket center (computed from 9RM6_A1JHN reference centroid)
    ref_sdf = repo_root / "data" / "holo_library" / "aligned_s1_ligands" / "9RM6_A1JHN.sdf"
    ref_lig = Chem.MolFromMolFile(str(ref_sdf), removeHs=True)
    ref_c = ref_lig.GetConformer()
    s1_center = np.mean(
        [
            [ref_c.GetAtomPosition(i).x, ref_c.GetAtomPosition(i).y, ref_c.GetAtomPosition(i).z]
            for i in range(ref_lig.GetNumAtoms())
        ],
        axis=0,
    )

    smi_to_embed = target["smiles"]
    if invert_first_chiral and "[C@H]" in smi_to_embed:
        smi_to_embed = smi_to_embed.replace("[C@H]", "[C@@H]", 1)
    elif invert_first_chiral and "[C@@H]" in smi_to_embed:
        smi_to_embed = smi_to_embed.replace("[C@@H]", "[C@H]", 1)

    mol_h = Chem.AddHs(Chem.MolFromSmiles(smi_to_embed))
    params = AllChem.ETKDGv3()
    params.randomSeed = 1000 + seed_idx
    params.useSmallRingTorsions = True
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=1000 + seed_idx, useRandomCoords=True)
    AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=50)
    mol = Chem.RemoveAllHs(mol_h)

    conf = mol.GetConformer()
    pts = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    # Center ligand at S1 pocket centroid, then rigidly shift BOTH receptor + ligand by +42 A
    # to verify in-frame chiral rebuild and <4.0 A CA grafting from an arbitrary co-fold frame.
    jitter = np.array([0.05 * ((seed_idx % 5) - 2), 0.04 * ((seed_idx % 3) - 1), 0.0], dtype=float)
    shift = np.array([42.0 + 0.25 * seed_idx, -19.0, 17.0], dtype=np.float64)
    delta = (s1_center + jitter - pts.mean(axis=0)) + shift
    for i in range(mol.GetNumAtoms()):
        p = pts[i] + delta
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))

    for ch in st[0]:
        for res in ch:
            for atom in res:
                atom.pos = gemmi.Position(
                    atom.pos.x + shift[0], atom.pos.y + shift[1], atom.pos.z + shift[2]
                )
    return st, mol


def _atomic_copy2(src: Path, dst: Path) -> None:
    """Copy a file to dst via a sibling temporary file + os.replace to avoid partial writes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)


def _discover_raw_chunk_indices(
    work_dir: Path,
    subset_tag: str | None = None,
) -> list[int]:
    """Return sorted chunk indices that have raw Protenix or OpenFold3 output directories."""
    indices: set[int] = set()
    for eng_name in ("protenix_out", "of3_out"):
        eng_dir = work_dir / eng_name
        if not eng_dir.exists():
            continue
        scan_roots: list[Path] = []
        if subset_tag:
            scan_roots.append(eng_dir / subset_tag)
        scan_roots.append(eng_dir)
        # Also discover any subset_tag subdirectories if subset_tag was omitted
        if subset_tag is None:
            for sub in eng_dir.iterdir():
                if sub.is_dir() and not sub.name.startswith("chunk_"):
                    scan_roots.append(sub)
        for root in scan_roots:
            if not root.exists():
                continue
            for sub in root.iterdir():
                if sub.is_dir() and sub.name.startswith("chunk_"):
                    suffix = sub.name.removeprefix("chunk_")
                    if suffix.isdigit():
                        indices.add(int(suffix))
    return sorted(indices)


def _collect_raw_chunk_files(
    work_dir: Path,
    chunk_index: int,
    subset_tag: str | None = None,
) -> list[Path]:
    """Collect all raw Protenix + OF3 CIF/PDB/confidence JSON files for one chunk."""
    raw_exts = {".cif", ".pdb", ".json"}
    files: list[Path] = []
    seen: set[Path] = set()
    chunk_dir_name = f"chunk_{chunk_index:02d}"
    for eng_name in ("protenix_out", "of3_out"):
        candidates: list[Path] = []
        if subset_tag:
            candidates.append(work_dir / eng_name / subset_tag / chunk_dir_name)
        candidates.append(work_dir / eng_name / chunk_dir_name)
        for cdir in candidates:
            if not cdir.exists():
                continue
            for p in sorted(cdir.rglob("*")):
                if (
                    p.is_file()
                    and p.suffix.lower() in raw_exts
                    and "template" not in p.parts
                    and p not in seen
                ):
                    seen.add(p)
                    files.append(p)
    return files


def flush_stage2_checkpoint(
    work_dir: Path,
    manifest_payload: dict[str, Any],
    all_poses: list[dict[str, Any]],
    target_summaries: list[dict[str, Any]],
    checkpoint_dir: Path | None = None,
    chunk_indices: list[int] | None = None,
    *,
    require_raw_files: bool = False,
) -> None:
    """Persist cumulative Stage-2 manifest, CSVs, and per-chunk raw co-fold tarballs."""
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "stage2_manifest.json"
    poses_csv = work_dir / "stage2_poses.csv"
    summary_csv = work_dir / "stage2_targets_summary.csv"

    # Pack per-chunk raw Protenix + OF3 CIFs & confidence JSONs before writing manifest
    subset_tag = str(manifest_payload.get("target_subset", "unlocked"))
    tar_meta: dict[str, dict[str, Any]] = manifest_payload.setdefault("raw_cofold_tarballs", {})
    target_chunks = (
        sorted(set(chunk_indices))
        if chunk_indices is not None
        else _discover_raw_chunk_indices(work_dir, subset_tag=subset_tag)
    )
    packed_tars: list[Path] = []
    for ci in target_chunks:
        raw_files = _collect_raw_chunk_files(work_dir, ci, subset_tag=subset_tag)
        if not raw_files:
            if require_raw_files:
                msg = (
                    f"No raw Protenix/OF3 files found for subset={subset_tag!r} chunk={ci:02d} "
                    f"under {work_dir}"
                )
                raise RuntimeError(msg)
            continue
        tar_name = (
            f"raw_cofold_outputs_chunk{ci:02d}.tar.gz"
            if subset_tag == "unlocked"
            else f"raw_cofold_outputs_{subset_tag}_chunk{ci:02d}.tar.gz"
        )
        local_tar = work_dir / tar_name
        chunk_key = (
            f"chunk_{ci:02d}" if subset_tag == "unlocked" else f"{subset_tag}_chunk_{ci:02d}"
        )
        prev = tar_meta.get(chunk_key, {})
        needs_repack = (
            not local_tar.exists()
            or prev.get("n_files") != len(raw_files)
            or prev.get("size_bytes") != local_tar.stat().st_size
        )
        if needs_repack:
            tmp_tar = work_dir / f".{tar_name}.tmp"
            with tarfile.open(tmp_tar, "w:gz") as tf:
                for rf in raw_files:
                    tf.add(rf, arcname=str(rf.relative_to(work_dir)))
            os.replace(tmp_tar, local_tar)
            tar_meta[chunk_key] = {
                "filename": tar_name,
                "subset_tag": subset_tag,
                "n_files": len(raw_files),
                "n_cifs": sum(1 for rf in raw_files if rf.suffix.lower() == ".cif"),
                "n_jsons": sum(1 for rf in raw_files if rf.suffix.lower() == ".json"),
                "size_bytes": local_tar.stat().st_size,
            }
        packed_tars.append(local_tar)

    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n")
    if all_poses:
        pd.DataFrame(all_poses).to_csv(poses_csv, index=False)
    if target_summaries:
        pd.DataFrame(target_summaries).to_csv(summary_csv, index=False)

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for src in (manifest_path, poses_csv, summary_csv):
            if src.exists():
                _atomic_copy2(src, checkpoint_dir / src.name)
        for local_tar in packed_tars:
            dst_tar = checkpoint_dir / local_tar.name
            if (not dst_tar.exists()) or (dst_tar.stat().st_size != local_tar.stat().st_size):
                _atomic_copy2(local_tar, dst_tar)
        exp_dir = work_dir / "exported_pdbs"
        if exp_dir.exists():
            dst_exp = checkpoint_dir / "exported_pdbs"
            dst_exp.mkdir(parents=True, exist_ok=True)
            for pdb in exp_dir.glob("*.pdb"):
                shutil.copy2(pdb, dst_exp / pdb.name)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage-2 Multi-Query Batched Dual-Engine Co-Folding Runner (195-aa locked)"
    )
    ap.add_argument(
        "--targets-csv",
        type=Path,
        default=DEFAULT_TARGETS_CSV,
        help="Target CSV (auto-filters unlocked_for_stage2==True when present; default 278).",
    )
    subset_group = ap.add_mutually_exclusive_group()
    subset_group.add_argument(
        "--include-locked",
        action="store_true",
        help="Include all rows in --targets-csv even if unlocked_for_stage2 is False.",
    )
    subset_group.add_argument(
        "--locked-only",
        action="store_true",
        help=(
            "Filter --targets-csv to unlocked_for_stage2 == False "
            "(122 locked targets -> 3 chunks [41, 41, 40] at --chunk-size 41)."
        ),
    )
    ap.add_argument(
        "--skip-inline-relax",
        action="store_true",
        default=False,
        help=(
            "After Protenix + OpenFold3 finish and pass raw-output verification, skip inline "
            "CPU grafting / soak-relax / PB-27 so GPU VMs spend 100%% of time on co-folding."
        ),
    )
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=47,
        help="Targets per batched Protenix/OpenFold3 CLI invocation (default 47 -> 6 chunks).",
    )
    ap.add_argument(
        "--chunk-index",
        type=int,
        default=None,
        help="Optional 0-based chunk index to execute (omit to run all chunks sequentially).",
    )
    ap.add_argument(
        "--msa-dir",
        type=Path,
        default=DEFAULT_MSA_195_DIR,
        help="Frozen 195-aa MSA cache dir (default data/msa/195aa).",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("OB1_STAGE2_DIR", "/tmp/ob1_stage2_batched")),
        help="Working directory for chunk JSONs, raw CIFs, relaxed poses, and exports.",
    )
    ap.add_argument("--repo-root", type=Path, default=ROOT)
    ap.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional persistent Drive/backup directory flushed inside try...finally.",
    )
    ap.add_argument(
        "--protenix-seeds",
        type=int,
        default=10,
        help="Number of distinct Protenix modelSeeds (x 1 sample = 10 poses/target).",
    )
    ap.add_argument(
        "--of3-seeds",
        type=int,
        default=5,
        help="Number of OpenFold3 model seeds (--num_model_seeds, default 5).",
    )
    ap.add_argument(
        "--of3-samples",
        type=int,
        default=2,
        help="OpenFold3 diffusion samples per seed (--num_diffusion_samples, default 2 -> 10).",
    )
    ap.add_argument(
        "--of3-precision",
        type=str,
        choices=("bf16-mixed", "32-true"),
        default="bf16-mixed",
        help="OpenFold3 trainer precision in runner.yml (bf16-mixed for L4/A100, 32-true for T4).",
    )
    ap.add_argument("--of3-ckpt", type=Path, default=None, help="Path to OpenFold3 checkpoint.")
    ap.add_argument(
        "--run-engines",
        action="store_true",
        help="Invoke live batched Protenix 2.0.0 & OpenFold3 0.5.1 CLIs on GPU.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline dry-run: audit all chunk JSONs + run 20-pose/target pipeline on sample.",
    )
    ap.add_argument(
        "--dry-run-targets",
        type=int,
        default=1,
        help="Number of unlocked targets to run full 20-pose pipeline on in --dry-run (default 1).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    rec154_dir = args.repo_root / "data" / "holo_library" / "receptors_154"
    rec_7h2o = rec154_dir / "7H2O.pdb"
    verify_7h2o_sequences(rec_7h2o if rec_7h2o.exists() else None)

    if not args.msa_dir.exists():
        msg = f"195-aa MSA cache directory missing: {args.msa_dir}"
        raise FileNotFoundError(msg)
    ensure_of3_msa_symlinks(args.msa_dir)

    targets = load_stage2_targets(
        args.targets_csv,
        include_locked=args.include_locked,
        locked_only=args.locked_only,
    )
    if not targets:
        msg = f"No Stage-2 targets loaded from {args.targets_csv}"
        raise ValueError(msg)
    target_subset = "locked" if args.locked_only else ("all" if args.include_locked else "unlocked")

    protenix_seed_list = [101 + 101 * k for k in range(args.protenix_seeds)]
    of3_seed_list = [101 + 101 * k for k in range(args.of3_seeds)]
    expected_of3_per_target = args.of3_seeds * args.of3_samples
    expected_total_per_target = args.protenix_seeds + expected_of3_per_target

    args.work_dir.mkdir(parents=True, exist_ok=True)
    runner_yaml = write_of3_runner_yaml(
        args.work_dir / "openfold3_runner.yml",
        seeds=of3_seed_list,
        precision=args.of3_precision,
    )

    chunks = [targets[i : i + args.chunk_size] for i in range(0, len(targets), args.chunk_size)]
    chunk_indices = [args.chunk_index] if args.chunk_index is not None else list(range(len(chunks)))
    for ci in chunk_indices:
        if ci < 0 or ci >= len(chunks):
            msg = f"--chunk-index {ci} out of range [0, {len(chunks) - 1}]"
            raise ValueError(msg)

    # Emit & audit batched Protenix + OpenFold3 JSONs for every selected chunk up front
    chunk_manifests: list[dict[str, Any]] = []
    for ci in chunk_indices:
        ct = chunks[ci]
        p_json = build_chunk_protenix_json(
            ct,
            args.msa_dir,
            protenix_seed_list,
            args.work_dir / "chunk_inputs" / f"chunk_{ci:02d}_protenix.json",
        )
        o_json = build_chunk_of3_json(
            ct,
            args.msa_dir,
            of3_seed_list,
            args.work_dir / "chunk_inputs" / f"chunk_{ci:02d}_of3.json",
        )
        chunk_manifests.append(
            {
                "chunk_index": ci,
                "n_targets": len(ct),
                "protenix_json": str(p_json),
                "of3_json": str(o_json),
                "status": "pending",
            }
        )

    all_poses: list[dict[str, Any]] = []
    target_summaries: list[dict[str, Any]] = []
    manifest_payload: dict[str, Any] = {
        "protocol": "PLAN v3.1 Stage-2 Batched Co-Folding (195-aa, Receptor-Aware Soak MMFF94s)",
        "dry_run": bool(args.dry_run),
        "skip_inline_relax": bool(args.skip_inline_relax),
        "target_subset": target_subset,
        "construct_locked": "195aa",
        "targets_csv": str(args.targets_csv),
        "n_targets_total": len(targets),
        "chunk_size": args.chunk_size,
        "chunk_sizes": [len(c) for c in chunks],
        "n_chunks_total": len(chunks),
        "protenix_seeds": protenix_seed_list,
        "of3_seeds": of3_seed_list,
        "of3_samples": args.of3_samples,
        "of3_precision": args.of3_precision,
        "expected_poses_per_target": expected_total_per_target,
        "msa_dir": str(args.msa_dir.resolve()),
        "of3_runner_yaml": str(runner_yaml),
        "n_protenix_constraints": 0,
        "n_dms_so4_tokens": 0,
        "chunks": chunk_manifests,
        "raw_cofold_tarballs": {},
        "status": "running",
    }

    try:
        if args.dry_run:
            if args.skip_inline_relax:
                for cm in chunk_manifests:
                    cm["skip_inline_relax"] = True
                    cm["n_protenix_cifs"] = 0
                    cm["n_of3_cifs"] = 0
                    cm["status"] = "dry_run_raw_only_audited"
            else:
                # Prefer chiral target(s) first so in-frame chiral rebuild is exercised live
                chiral_first = sorted(targets, key=lambda r: (not r["is_chiral"], r["target_id"]))
                sample_targets = chiral_first[: max(1, args.dry_run_targets)]
                for t in sample_targets:
                    tid = t["target_id"]
                    smi = t["smiles"]
                    target_entries: list[tuple[dict[str, Any], Chem.Mol]] = []
                    for s_i in range(args.protenix_seeds):
                        st_p, mol_p = _make_stage2_dryrun_pose(
                            t, args.repo_root, seed_idx=s_i, invert_first_chiral=(s_i == 0)
                        )
                        rec_out, final_mol, _, _, _ = process_single_cofold_pose(
                            target_id=tid,
                            pdb_id=None,
                            comp_id=None,
                            construct_group=t["construct_group"],
                            smiles=smi,
                            engine="protenix",
                            pose_tag=f"protenix_seed_{protenix_seed_list[s_i]}",
                            pred_st=st_p,
                            pred_mol=mol_p,
                            work_dir=args.work_dir,
                            repo_root=args.repo_root,
                            score_against_gt=False,
                        )
                        all_poses.append(rec_out)
                        target_entries.append((rec_out, final_mol))

                    for s_i in range(expected_of3_per_target):
                        seed_id = of3_seed_list[s_i // args.of3_samples]
                        smp_id = (s_i % args.of3_samples) + 1
                        st_o, mol_o = _make_stage2_dryrun_pose(
                            t,
                            args.repo_root,
                            seed_idx=500 + s_i,
                            invert_first_chiral=(s_i == 0),
                        )
                        rec_out, final_mol, _, _, _ = process_single_cofold_pose(
                            target_id=tid,
                            pdb_id=None,
                            comp_id=None,
                            construct_group=t["construct_group"],
                            smiles=smi,
                            engine="openfold3",
                            pose_tag=f"of3_seed_{seed_id}_sample_{smp_id}",
                            pred_st=st_o,
                            pred_mol=mol_o,
                            work_dir=args.work_dir,
                            repo_root=args.repo_root,
                            score_against_gt=False,
                        )
                        all_poses.append(rec_out)
                        target_entries.append((rec_out, final_mol))

                    assert len(target_entries) == expected_total_per_target
                    best_rec, best_mol = select_best_pose_consensus(target_entries)
                    sel_rec_path = rec154_dir / f"{best_rec['selected_receptor_pdb']}.pdb"
                    export_pdb = args.work_dir / "exported_pdbs" / f"{tid}.pdb"
                    write_track_a_flavor4_pdb(sel_rec_path, best_mol, export_pdb)
                    summ = dict(best_rec)
                    summ["n_poses_ingested"] = len(target_entries)
                    summ["export_pdb"] = str(export_pdb)
                    target_summaries.append(summ)

                for cm in chunk_manifests:
                    cm["skip_inline_relax"] = False
                    cm["status"] = "dry_run_audited"
        elif args.run_engines:
            subset_tag = str(manifest_payload.get("target_subset", "unlocked"))
            for cm in chunk_manifests:
                ci = cm["chunk_index"]
                ct = chunks[ci]
                p_out_dir = args.work_dir / "protenix_out" / subset_tag / f"chunk_{ci:02d}"
                o_out_dir = args.work_dir / "of3_out" / subset_tag / f"chunk_{ci:02d}"

                print(
                    f"[Stage-2 Chunk {ci:02d}] Launching batched Protenix "
                    f"({len(ct)} targets x {args.protenix_seeds} seeds)..."
                )
                t_p0 = time.perf_counter()
                p_outs = _invoke_colab_engine_subprocess(
                    "protenix", Path(cm["protenix_json"]), p_out_dir
                )
                t_p_s = round(time.perf_counter() - t_p0, 2)

                print(
                    f"[Stage-2 Chunk {ci:02d}] Launching batched OpenFold3 "
                    f"({len(ct)} targets x {args.of3_seeds} seeds x {args.of3_samples} samples, "
                    f"precision={args.of3_precision})..."
                )
                t_o0 = time.perf_counter()
                o_outs = _invoke_colab_engine_subprocess(
                    "openfold3",
                    Path(cm["of3_json"]),
                    o_out_dir,
                    of3_ckpt=args.of3_ckpt,
                    of3_runner_yaml=runner_yaml,
                    of3_num_model_seeds=args.of3_seeds,
                    of3_num_samples=args.of3_samples,
                )
                t_o_s = round(time.perf_counter() - t_o0, 2)

                # Fail-fast raw-output verification + chunk telemetry
                n_protenix_cifs = len(p_outs)
                n_of3_cifs = len(o_outs)
                n_protenix_jsons = len(list(p_out_dir.rglob("*.json")))
                n_of3_jsons = len(list(o_out_dir.rglob("*.json")))
                per_target_p: dict[str, list[Path]] = {}
                per_target_o: dict[str, list[Path]] = {}
                missing_targets: list[str] = []
                for t in ct:
                    tid = t["target_id"]
                    t_p_files = _match_outputs_to_target(p_outs, tid)
                    t_o_files = _match_outputs_to_target(o_outs, tid)
                    per_target_p[tid] = t_p_files
                    per_target_o[tid] = t_o_files
                    if (
                        len(t_p_files) < args.protenix_seeds
                        or len(t_o_files) < expected_of3_per_target
                    ):
                        missing_targets.append(
                            f"{tid}(protenix={len(t_p_files)}/{args.protenix_seeds},"
                            f"of3={len(t_o_files)}/{expected_of3_per_target})"
                        )

                cm["n_protenix_cifs"] = n_protenix_cifs
                cm["n_of3_cifs"] = n_of3_cifs
                cm["n_protenix_jsons"] = n_protenix_jsons
                cm["n_of3_jsons"] = n_of3_jsons
                cm["protenix_elapsed_s"] = t_p_s
                cm["of3_elapsed_s"] = t_o_s
                cm["n_targets_with_protenix"] = sum(1 for v in per_target_p.values() if v)
                cm["n_targets_with_of3"] = sum(1 for v in per_target_o.values() if v)
                cm["min_protenix_cifs_per_target"] = min(len(v) for v in per_target_p.values())
                cm["min_of3_cifs_per_target"] = min(len(v) for v in per_target_o.values())
                cm["skip_inline_relax"] = bool(args.skip_inline_relax)

                if n_protenix_cifs <= 0 or n_of3_cifs <= 0 or missing_targets:
                    msg = (
                        f"Chunk {ci:02d} failed raw-output verification: "
                        f"n_protenix_cifs={n_protenix_cifs}, n_of3_cifs={n_of3_cifs}, "
                        f"missing={missing_targets[:10]}"
                    )
                    raise RuntimeError(msg)

                if args.skip_inline_relax:
                    print(
                        f"[Stage-2 Chunk {ci:02d}] Raw co-fold verified "
                        f"(protenix_cifs={n_protenix_cifs}, of3_cifs={n_of3_cifs}, "
                        f"protenix_s={t_p_s}, of3_s={t_o_s}) — skipping inline CPU relax/PB-27."
                    )
                    cm["status"] = "completed_raw_only"
                    flush_stage2_checkpoint(
                        args.work_dir,
                        manifest_payload,
                        all_poses,
                        target_summaries,
                        checkpoint_dir=args.checkpoint_dir,
                        chunk_indices=[ci],
                    )
                    continue

                for t in ct:
                    tid = t["target_id"]
                    smi = t["smiles"]
                    t_p_files = per_target_p[tid]
                    t_o_files = per_target_o[tid]

                    target_entries = []
                    for idx, p_file in enumerate(t_p_files):
                        st = gemmi.read_structure(str(p_file))
                        mol, _ = extract_cofold_ligand_mol(st, smi)
                        rec_out, final_mol, _, _, _ = process_single_cofold_pose(
                            target_id=tid,
                            pdb_id=None,
                            comp_id=None,
                            construct_group=t["construct_group"],
                            smiles=smi,
                            engine="protenix",
                            pose_tag=f"protenix_{idx:02d}_{p_file.stem}",
                            pred_st=st,
                            pred_mol=mol,
                            work_dir=args.work_dir,
                            repo_root=args.repo_root,
                            score_against_gt=False,
                        )
                        all_poses.append(rec_out)
                        target_entries.append((rec_out, final_mol))

                    for idx, o_file in enumerate(t_o_files):
                        st = gemmi.read_structure(str(o_file))
                        mol, _ = extract_cofold_ligand_mol(st, smi)
                        rec_out, final_mol, _, _, _ = process_single_cofold_pose(
                            target_id=tid,
                            pdb_id=None,
                            comp_id=None,
                            construct_group=t["construct_group"],
                            smiles=smi,
                            engine="openfold3",
                            pose_tag=f"of3_{idx:02d}_{o_file.stem}",
                            pred_st=st,
                            pred_mol=mol,
                            work_dir=args.work_dir,
                            repo_root=args.repo_root,
                            score_against_gt=False,
                        )
                        all_poses.append(rec_out)
                        target_entries.append((rec_out, final_mol))

                    best_rec, best_mol = select_best_pose_consensus(target_entries)
                    sel_rec_path = rec154_dir / f"{best_rec['selected_receptor_pdb']}.pdb"
                    export_pdb = args.work_dir / "exported_pdbs" / f"{tid}.pdb"
                    write_track_a_flavor4_pdb(sel_rec_path, best_mol, export_pdb)
                    summ = dict(best_rec)
                    summ["n_poses_ingested"] = len(target_entries)
                    summ["export_pdb"] = str(export_pdb)
                    target_summaries.append(summ)

                cm["status"] = "completed"
                flush_stage2_checkpoint(
                    args.work_dir,
                    manifest_payload,
                    all_poses,
                    target_summaries,
                    checkpoint_dir=args.checkpoint_dir,
                    chunk_indices=[ci],
                    require_raw_files=True,
                )
        else:
            for cm in chunk_manifests:
                cm["status"] = "manifests_emitted_only"

        manifest_payload["status"] = "completed"
    finally:
        manifest_payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
        manifest_payload["total_protenix_cifs"] = sum(
            int(cm.get("n_protenix_cifs", 0)) for cm in chunk_manifests
        )
        manifest_payload["total_of3_cifs"] = sum(
            int(cm.get("n_of3_cifs", 0)) for cm in chunk_manifests
        )
        manifest_payload["n_poses_processed"] = len(all_poses)
        manifest_payload["n_targets_exported"] = len(target_summaries)
        manifest_payload["n_chiral_inversions_final"] = sum(
            r["n_chiral_inversions_final"] for r in all_poses
        )
        manifest_payload["max_receptor_drift_A"] = (
            max(r["max_receptor_drift_A"] for r in all_poses) if all_poses else 0.0
        )
        manifest_payload["max_bond_stretch_A"] = (
            max(r["max_bond_stretch_A"] for r in all_poses) if all_poses else 0.0
        )
        if manifest_payload.get("status") == "running":
            manifest_payload["status"] = "failed"
        flush_stage2_checkpoint(
            args.work_dir,
            manifest_payload,
            all_poses,
            target_summaries,
            checkpoint_dir=args.checkpoint_dir,
            chunk_indices=chunk_indices,
        )

    # Post-flush assertions
    if all_poses:
        assert manifest_payload["n_chiral_inversions_final"] == 0
        assert manifest_payload["max_receptor_drift_A"] == 0.0
        assert manifest_payload["max_bond_stretch_A"] < 0.08
        assert all(r["pb27_pass"] for r in target_summaries)
    print(
        f"[Stage-2 Batched] Done in {manifest_payload['elapsed_s']:.2f}s | "
        f"subset={target_subset} skip_inline_relax={args.skip_inline_relax} | "
        f"targets={len(targets)} chunks={len(chunk_manifests)}/{len(chunks)} "
        f"(size={args.chunk_size}, chunk_sizes={manifest_payload['chunk_sizes']}) | "
        f"raw_cifs=(ptx={manifest_payload['total_protenix_cifs']}, "
        f"of3={manifest_payload['total_of3_cifs']}) | "
        f"poses_processed={len(all_poses)} exported={len(target_summaries)} | "
        f"manifest={args.work_dir / 'stage2_manifest.json'}"
    )


if __name__ == "__main__":
    main()
