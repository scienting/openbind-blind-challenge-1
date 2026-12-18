#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-10 (Opt-In) post-mortem structural evaluation, calibration, and leaderboard analysis.

Evaluates the certified OpenBind Blind Challenge 1 submission against locally provided unblinded
crystal structures and the official full leaderboard CSV, emitting the seven processed Parquet
tables under ``data/processed/postmortem_*.parquet`` plus ``results/audit/postmortem_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from scienting.openbind1.postmortem import PostmortemConfig, run_postmortem_analysis

_PATH_ARGS: tuple[tuple[str, str], ...] = (
    ("--unblinded-dir", "data/raw/structure-dataset-unblinded"),
    ("--leaderboard-csv", "data/raw/structure_leaderboard_rpahli8m.csv"),
    ("--submission-zip", "results/releases/submission.zip"),
    ("--track1-physics-zip", "results/releases/track1_physics_trunk.zip"),
    ("--track1-physics-pb27-json", "results/audit/track1_physics_trunk_posebusters.json"),
    ("--submission-telemetry", "results/releases/submission.telemetry.json"),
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
    ("--submission-leaderboard-json", "results/audit/submission_leaderboard.json"),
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Validate local unblinded inputs and execute the post-mortem analysis pipeline."""
    args = parse_args(argv)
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
        submission_telemetry_json=args.submission_telemetry,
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
        submission_leaderboard_json=args.submission_leaderboard_json,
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
