#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-10 (Opt-In) zero-leaderboard prospective failure-risk calibration and Blind-400 triage.

Strictly post-hoc diagnostic: calibrates monotone GLMs on Bench-142 strict Murcko-scaffold CV
and combines post-hoc GNINA+Vina scores with 5,520-CIF Track-2 OST-parity LOSO bootstrap
without touching any leaderboard file or altering submission candidate poses.
"""

from __future__ import annotations

import argparse
import os
import pathlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from scienting.openbind1.risk_triage import (
    ZeroLeaderboardTracker,
    run_blind400_calibration_and_triage,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path("results/audit/risk_triage_cache"),
    )
    p.add_argument(
        "--bench142-report",
        type=pathlib.Path,
        default=pathlib.Path("results/audit/bench142_gnina_oof_report.json"),
    )
    p.add_argument(
        "--bench142-csv", type=pathlib.Path, default=pathlib.Path("data/benchmark_142/targets.csv")
    )
    p.add_argument(
        "--holo-catalog",
        type=pathlib.Path,
        default=pathlib.Path("data/holo_library/s1_holo_catalog.csv"),
    )
    p.add_argument(
        "--plasticity-parquet",
        type=pathlib.Path,
        default=pathlib.Path("data/processed/pocket_plasticity.parquet"),
    )
    p.add_argument(
        "--receptors-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/holo_library/receptors_154"),
    )
    p.add_argument(
        "--aligned-ligands-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/holo_library/aligned_s1_ligands"),
    )
    p.add_argument(
        "--ref-7h2o-pdb",
        type=pathlib.Path,
        default=pathlib.Path("data/holo_library/receptors_154/7H2O.pdb"),
    )
    p.add_argument(
        "--sym-wall-pdb",
        type=pathlib.Path,
        default=pathlib.Path("data/holo_library/p4322_symmetry_wall.pdb"),
    )
    p.add_argument(
        "--submission-zip",
        type=pathlib.Path,
        default=pathlib.Path("results/releases/submission.zip"),
    )
    p.add_argument(
        "--submission-telemetry",
        type=pathlib.Path,
        default=pathlib.Path("results/releases/submission.telemetry.json"),
    )
    p.add_argument(
        "--blind-triage-csv",
        type=pathlib.Path,
        default=pathlib.Path("data/triage/blind400_triage.csv"),
    )
    p.add_argument(
        "--ligand-prep-csv",
        type=pathlib.Path,
        default=pathlib.Path("data/triage/ligand_prep_telemetry.csv"),
    )
    p.add_argument(
        "--out-csv",
        type=pathlib.Path,
        default=pathlib.Path("results/audit/blind400_prospective_risk_triage.csv"),
    )
    p.add_argument(
        "--out-manifest",
        type=pathlib.Path,
        default=pathlib.Path("results/audit/blind400_prospective_risk_manifest.json"),
    )
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261216)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Calibrate Bench-142 GLMs and write Blind-400 prospective risk triage CSV + manifest."""
    args = parse_args(argv)
    tracker = ZeroLeaderboardTracker()
    tracker.install()
    run_blind400_calibration_and_triage(
        cache_dir=args.cache_dir,
        bench142_report=args.bench142_report,
        bench142_csv=args.bench142_csv,
        holo_catalog=args.holo_catalog,
        plasticity_parquet=args.plasticity_parquet,
        receptors_dir=args.receptors_dir,
        aligned_ligands_dir=args.aligned_ligands_dir,
        ref_7h2o_pdb=args.ref_7h2o_pdb,
        sym_wall_pdb=args.sym_wall_pdb,
        submission_zip=args.submission_zip,
        submission_telemetry=args.submission_telemetry,
        blind_triage_csv=args.blind_triage_csv,
        ligand_prep_csv=args.ligand_prep_csv,
        out_csv=args.out_csv,
        out_manifest=args.out_manifest,
        tracker=tracker,
        n_boot=args.n_boot,
        n_workers=args.workers,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
