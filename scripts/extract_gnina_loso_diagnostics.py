#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-10 (Opt-In) pure-CPU GNINA+Vina & Track-2 LOSO diagnostic feature extractor.

Strictly post-hoc diagnostic: GNINA and AutoDock Vina poses generated here were NEVER
considered as candidate poses during submission generation, consensus selection, or
assembly. Enforces zero leaderboard access via ``ZeroLeaderboardTracker``.
"""

from __future__ import annotations

import argparse
import os
import pathlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from scienting.openbind1.risk_triage import (
    GninaOracleConfig,
    ZeroLeaderboardTracker,
    resolve_gnina_binary,
    run_bench142_oof_extraction,
    run_blind400_diagnostic_extraction,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bench142-csv", type=pathlib.Path, default=pathlib.Path("data/benchmark_142/targets.csv")
    )
    p.add_argument(
        "--native-complexes-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/benchmark_142/native_complexes"),
    )
    p.add_argument(
        "--native-ligands-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/benchmark_142/native_ligands"),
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
        "--cofold-chunks-dir",
        type=pathlib.Path,
        default=pathlib.Path("results/cofold_chunks"),
    )
    p.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path("results/audit/risk_triage_cache"),
    )
    p.add_argument(
        "--out-bench142-report",
        type=pathlib.Path,
        default=pathlib.Path("results/audit/bench142_gnina_oof_report.json"),
    )
    p.add_argument("--gnina-bin", type=str, default="")
    p.add_argument("--gnina-ld-library-path", type=str, default="")
    p.add_argument("--cnn-preset", type=str, default="fast")
    p.add_argument("--exhaustiveness", type=int, default=8)
    p.add_argument("--num-modes", type=int, default=10)
    p.add_argument("--workers", type=int, default=10)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Extract Bench-142 and Blind-400 post-hoc GNINA+Vina and Track-2 LOSO diagnostics."""
    args = parse_args(argv)
    tracker = ZeroLeaderboardTracker()
    tracker.install()
    gnina_bin = resolve_gnina_binary(args.gnina_bin or None)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    g_cfg = GninaOracleConfig(
        gnina_bin=gnina_bin,
        ld_library_path=args.gnina_ld_library_path or None,
        exhaustiveness=args.exhaustiveness,
        num_modes=args.num_modes,
        cnn_preset=args.cnn_preset,
    )
    run_bench142_oof_extraction(
        bench142_csv=args.bench142_csv,
        native_complexes_dir=args.native_complexes_dir,
        native_ligands_dir=args.native_ligands_dir,
        holo_catalog=args.holo_catalog,
        plasticity_parquet=args.plasticity_parquet,
        receptors_dir=args.receptors_dir,
        aligned_ligands_dir=args.aligned_ligands_dir,
        ref_7h2o_pdb=args.ref_7h2o_pdb,
        sym_wall_pdb=args.sym_wall_pdb,
        ligand_prep_csv=args.ligand_prep_csv,
        cache_dir=args.cache_dir,
        out_report_json=args.out_bench142_report,
        gnina_config=g_cfg,
        tracker=tracker,
        n_workers=args.workers,
    )
    run_blind400_diagnostic_extraction(
        submission_zip=args.submission_zip,
        submission_telemetry=args.submission_telemetry,
        blind_triage_csv=args.blind_triage_csv,
        cofold_chunks_dir=args.cofold_chunks_dir,
        ref_7h2o_pdb=args.ref_7h2o_pdb,
        sym_wall_pdb=args.sym_wall_pdb,
        cache_dir=args.cache_dir,
        gnina_config=g_cfg,
        n_workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
