#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-10 (Opt-In) post-mortem structural evaluation, calibration, and leaderboard analysis.

Evaluates the certified OpenBind Blind Challenge 1 submission against locally provided unblinded
crystal structures and the official full leaderboard CSV, emitting coordinate-free processed
Parquet tables under ``data/processed/postmortem_*.parquet`` plus
``results/audit/postmortem_summary.json``. Also supports standalone PoseBusters v0.6.5 PB-27
regeneration for ``results/releases/track1_physics_trunk.zip`` via ``--write-s5-pb27-audit``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path

import polars as pl

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from scienting.openbind1.postmortem import (
    PostmortemConfig,
    run_archive_pb27_audit,
    run_cofold_pool_pb27_audit,
    run_postmortem_analysis,
)

_PATH_ARGS: tuple[tuple[str, str], ...] = (
    ("--unblinded-dir", "data/raw/structure-dataset-unblinded"),
    ("--leaderboard-csv", "data/raw/structure_leaderboard_rpahli8m.csv"),
    ("--submission-zip", "results/releases/submission.zip"),
    ("--track1-physics-zip", "results/releases/track1_physics_trunk.zip"),
    ("--track1-physics-pb27-json", "results/audit/track1_physics_trunk_posebusters.json"),
    ("--cofold-pool-pb27-json", "results/audit/cofold_pool_posebusters.json"),
    ("--submission-telemetry", "results/releases/submission.telemetry.json"),
    ("--base-assembly-telemetry", "results/releases/base_assembly.telemetry.json"),
    ("--risk-triage-csv", "results/audit/blind400_prospective_risk_triage.csv"),
    ("--risk-manifest-json", "results/audit/blind400_prospective_risk_manifest.json"),
    ("--pocket-prior-parquet", "results/audit/blind400_pocket_prior.parquet"),
    ("--blind-triage-csv", "data/triage/blind400_triage.csv"),
    ("--starting-map-csv", "data/triage/blind400_starting_structure_map.csv"),
    ("--ligand-prep-csv", "data/triage/ligand_prep_telemetry.csv"),
    ("--blind-physicochem-parquet", "data/processed/blind400_physicochemical.parquet"),
    ("--protomer-pairs-json", "data/triage/protomer_pairs_175.json"),
    ("--ring-nh-tautomers-json", "data/triage/ring_nh_tautomers_blind400.json"),
    ("--a5-manifest-json", "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json"),
    ("--ref-7h2o-pdb", "data/holo_library/ref_7h2o_canonical.pdb"),
    ("--receptors-154-dir", "data/holo_library/receptors_154"),
    ("--submission-leaderboard-json", "results/audit/submission_leaderboard.json"),
    ("--cofold-chunks-dir", "results/cofold_chunks"),
    ("--cofold-sha256sums", "results/cofold_chunks/SHA256SUMS.txt"),
    ("--base-assembly-zip", "results/releases/base_assembly.zip"),
    ("--processed-dir", "data/processed"),
    ("--out-summary-json", "results/audit/postmortem_summary.json"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Stage-10 post-mortem analysis pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default_rel in _PATH_ARGS:
        parser.add_argument(flag, type=Path, default=Path(default_rel))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument(
        "--require-release-assets",
        action="store_true",
        help="Fail fast if the six raw co-fold tarballs or base_assembly.zip are missing.",
    )
    parser.add_argument(
        "--write-s5-pb27-audit",
        action="store_true",
        help="Regenerate --track1-physics-pb27-json via PoseBusters v0.6.5 (requires physics env).",
    )
    parser.add_argument(
        "--write-cofold-pool-pb27-audit",
        action="store_true",
        help="Regenerate --cofold-pool-pb27-json across all 5,560 raw CIFs (requires physics env).",
    )
    parser.add_argument(
        "--pb27-only",
        action="store_true",
        help="Exit after regenerating requested PB-27 ledger(s) (no unblinded crystals required).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Validate local inputs and execute the Stage-10 post-mortem analysis pipeline."""
    args = parse_args(argv)
    if args.write_s5_pb27_audit or args.write_cofold_pool_pb27_audit or args.pb27_only:
        triage_df = pl.read_csv(args.blind_triage_csv).select(["molecule_name", "smiles"])
        target_smiles = dict(
            zip(
                triage_df["molecule_name"].to_list(),
                triage_df["smiles"].to_list(),
                strict=True,
            )
        )
        pb_out: dict[str, object] = {}
        if args.write_s5_pb27_audit or (args.pb27_only and not args.write_cofold_pool_pb27_audit):
            pb_doc = run_archive_pb27_audit(
                archive_zip=args.track1_physics_zip,
                target_smiles=target_smiles,
                out_json=args.track1_physics_pb27_json,
                workers=args.workers,
            )
            pb_out["s5_pb27"] = {
                "out_json": str(args.track1_physics_pb27_json),
                "archive_sha256": pb_doc["archive_sha256"],
                "posebusters_version": pb_doc["posebusters_version"],
                "n_pb27_pass": pb_doc["n_pb27_pass"],
                "n_total": pb_doc["n_total"],
            }
        if args.write_cofold_pool_pb27_audit:
            pool_pb = run_cofold_pool_pb27_audit(
                cofold_chunks_dir=args.cofold_chunks_dir,
                cofold_sha256sums=args.cofold_sha256sums,
                target_smiles=target_smiles,
                out_json=args.cofold_pool_pb27_json,
                workers=args.workers,
            )
            pb_out["cofold_pool_pb27"] = {
                "out_json": str(args.cofold_pool_pb27_json),
                "posebusters_version": pool_pb["posebusters_version"],
                "n_targets": pool_pb["n_targets"],
                "n_extract_ok": pool_pb["n_extract_ok"],
                "n_pb27_pass": pool_pb["n_pb27_pass"],
                "n_total": pool_pb["n_total"],
            }
        if args.pb27_only:
            print(json.dumps(pb_out, indent=2))
            return 0

    if not args.unblinded_dir.is_dir():
        msg = (
            f"Unblinded crystal directory not found: {args.unblinded_dir}. "
            "Place the local unblinded PDB archive under data/raw/ or pass --unblinded-dir."
        )
        raise FileNotFoundError(msg)
    if not args.leaderboard_csv.is_file():
        msg = (
            f"Full leaderboard CSV not found: {args.leaderboard_csv}. "
            "Place the local leaderboard CSV under data/raw/ or pass --leaderboard-csv."
        )
        raise FileNotFoundError(msg)

    config = PostmortemConfig(
        unblinded_dir=args.unblinded_dir,
        leaderboard_csv=args.leaderboard_csv,
        submission_zip=args.submission_zip,
        track1_physics_zip=args.track1_physics_zip,
        track1_physics_pb27_json=args.track1_physics_pb27_json,
        cofold_pool_pb27_json=args.cofold_pool_pb27_json,
        submission_telemetry_json=args.submission_telemetry,
        base_assembly_telemetry_json=args.base_assembly_telemetry,
        risk_triage_csv=args.risk_triage_csv,
        risk_manifest_json=args.risk_manifest_json,
        pocket_prior_parquet=args.pocket_prior_parquet,
        blind_triage_csv=args.blind_triage_csv,
        starting_map_csv=args.starting_map_csv,
        ligand_prep_csv=args.ligand_prep_csv,
        blind_physicochem_parquet=args.blind_physicochem_parquet,
        protomer_pairs_json=args.protomer_pairs_json,
        ring_nh_tautomers_json=args.ring_nh_tautomers_json,
        a5_manifest_json=args.a5_manifest_json,
        ref_7h2o_pdb=args.ref_7h2o_pdb,
        receptors_154_dir=args.receptors_154_dir,
        submission_leaderboard_json=args.submission_leaderboard_json,
        cofold_chunks_dir=args.cofold_chunks_dir,
        cofold_sha256sums=args.cofold_sha256sums,
        base_assembly_zip=args.base_assembly_zip,
        require_release_assets=args.require_release_assets,
        processed_dir=args.processed_dir,
        out_summary_json=args.out_summary_json,
        workers=args.workers,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )
    summary = run_postmortem_analysis(config)
    if isinstance(summary, dict):
        print(json.dumps(summary, indent=2, default=str))
    elif is_dataclass(summary) and not isinstance(summary, type):
        print(json.dumps(asdict(summary), indent=2, default=str))
    else:
        print(json.dumps({"out_summary_json": str(config.out_summary_json)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
