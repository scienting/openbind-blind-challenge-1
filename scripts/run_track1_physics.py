#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-2 CLI: Build Track-1 pure-physics archive from raw provsnap inputs.

Executes the end-to-end pure-physics pipeline (zero co-folding):
  1. Closed holo template manifold (ik14-deduplicated) + Pocket-PCA pH 4.8 Amber microstates
  2. Multi-template MCS + non-MCS tail rotamers + 4-channel EDensity SE(3) multi-start
  3. Iso-pocket GFN2-xTB + ALPB(water) scoring
  4. Dual-Tyr161 {7H1T, 7I9N} cQM-IntCycle refinement on high-coverage leads (HA>=18, cov>=0.80)
  5. Deterministic 400-PDB packaging (flavor=4 CONECT, 2 TERs) and release-gate verification
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scienting.openbind1.physics import Track1Config, run_track1_physics_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Stage-2 Track-1 pure-physics generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-openbind-dir",
        type=Path,
        default=Path("data/raw/openbind1_inputs/files"),
        help="Directory containing provsnap-exported ZIKV model mmCIFs.",
    )
    parser.add_argument(
        "--raw-ccd-dir",
        type=Path,
        default=Path("data/raw/zikv_ccd/files/ccd"),
        help="Directory containing provsnap-exported CCD mmCIFs.",
    )
    parser.add_argument(
        "--ref-29hn-cif",
        type=Path,
        default=Path("data/holo_library/pdb_000029hn.cif.gz"),
        help="Canonical 29HN P 4_3 2 2 reference mmCIF.",
    )
    parser.add_argument(
        "--ldq-parquet",
        type=Path,
        default=Path("data/processed/ligand_density_quality.parquet"),
        help="Stage-1a ligand density quality table.",
    )
    parser.add_argument(
        "--entries-parquet",
        type=Path,
        default=Path("data/processed/zikv_entries_catalog.parquet"),
        help="Stage-1a ZIKV entries catalog table.",
    )
    parser.add_argument(
        "--blinded-csv",
        type=Path,
        default=Path(
            "data/raw/openbind1_inputs/files/huggingface/dataset/openadmet/"
            "openbind-blind-challenge-1/openbind-blind-challenge-1-TEST-BLINDED.csv"
        ),
        help="Blind-400 SMILES CSV table.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("data/interim/track1_physics"),
        help="Intermediate workspace for manifold, Pocket-PCA Amber receptors, and PDBs.",
    )
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=Path("results/releases/track1_physics_trunk.zip"),
        help="Destination 400-PDB Track-1 pure-physics archive.",
    )
    parser.add_argument(
        "--out-telemetry",
        type=Path,
        default=Path("results/releases/track1_physics_trunk.telemetry.json"),
        help="Destination JSON telemetry summary.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker budget.")
    parser.add_argument(
        "--limit-targets",
        type=int,
        default=None,
        help="Optional target cap for local smoke tests (omit for full 400-target build).",
    )
    parser.add_argument("--skip-gfn2", action="store_true", help="Disable GFN2-xTB scoring.")
    parser.add_argument("--skip-cqm", action="store_true", help="Disable dual-Tyr161 cQM-IntCycle.")
    parser.add_argument("--skip-posebusters", action="store_true", help="Skip PoseBusters checks.")
    parser.add_argument("--xtb-bin", type=Path, default=None, help="Explicit path to xtb binary.")
    parser.add_argument("--tleap-bin", type=Path, default=None, help="Explicit path to tleap.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Stage-2 Track-1 pure-physics build and print concise JSON summary."""
    args = parse_args(argv)
    config = Track1Config(
        raw_openbind_dir=args.raw_openbind_dir,
        raw_ccd_dir=args.raw_ccd_dir,
        ref_29hn_cif=args.ref_29hn_cif,
        ldq_parquet=args.ldq_parquet,
        entries_parquet=args.entries_parquet,
        blinded_csv=args.blinded_csv,
        work_dir=args.work_dir,
        out_zip=args.out_zip,
        out_telemetry=args.out_telemetry,
        run_gfn2_scoring=not args.skip_gfn2,
        run_cqm_intcycle=not args.skip_cqm,
        run_posebusters=not args.skip_posebusters,
        max_workers=int(args.workers),
        xtb_bin=args.xtb_bin,
        tleap_bin=args.tleap_bin,
    )
    telemetry = run_track1_physics_pipeline(config, limit_targets=args.limit_targets)
    summary = {k: v for k, v in telemetry.items() if k != "per_target"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
