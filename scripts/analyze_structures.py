#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-1 raw crystallographic structure, density, geometry, SASA, and interaction analyzer.

Runs immediately after Stage-0 ``provsnap`` acquisition to materialize all 15 Parquet
tables under ``data/processed/`` plus the compact report ledger at
``results/audit/crystallographic_stats.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from scienting.openbind1.structure_analysis import StructureAnalysisConfig, run_structure_analysis

_RAW_BLINDED_CSV = Path(
    "data/raw/openbind1_inputs/files/huggingface/dataset/openadmet/"
    "openbind-blind-challenge-1/openbind-blind-challenge-1-TEST-BLINDED.csv"
)
_LOCAL_BLINDED_CSV = Path("data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv")
_CANONICAL_7H2O_PDB = Path("data/holo_library/ref_7h2o_canonical.pdb")
_LEGACY_7H2O_PDB = Path("data/holo_library/receptors_154/7H2O.pdb")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for Stage-1 structure analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openbind-lock",
        type=Path,
        default=Path("data/manifests/openbind1_inputs.lock"),
        help="Path to openbind1_inputs.lock.",
    )
    parser.add_argument(
        "--openbind-raw-dir",
        type=Path,
        default=Path("data/raw/openbind1_inputs"),
        help="Exported provsnap directory for openbind1_inputs.",
    )
    parser.add_argument(
        "--homolog-raw-dir",
        type=Path,
        default=Path("data/raw/flavivirus_homolog_holo"),
        help="Exported provsnap directory for flavivirus_homolog_holo.",
    )
    parser.add_argument(
        "--ccd-raw-dir",
        type=Path,
        default=Path("data/raw/zikv_ccd"),
        help="Exported provsnap directory for zikv_ccd.",
    )
    parser.add_argument(
        "--ref-7h2o-pdb",
        type=Path,
        default=(_CANONICAL_7H2O_PDB if _CANONICAL_7H2O_PDB.exists() else _LEGACY_7H2O_PDB),
        help="Canonical 7H2O.pdb reference frame.",
    )
    parser.add_argument(
        "--blinded-csv",
        type=Path,
        default=(_RAW_BLINDED_CSV if _RAW_BLINDED_CSV.exists() else _LOCAL_BLINDED_CSV),
        help="Blind-400 SMILES CSV table.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for processed Parquet tables.",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=Path("results/audit/crystallographic_stats.json"),
        help="Output path for the compact report summary JSON.",
    )
    parser.add_argument(
        "--skip-lock-verify",
        action="store_true",
        help="Skip provsnap.verify(lock) check (use only when store is offline).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Stage-1 structure analysis and print summary JSON."""
    args = parse_args(argv)
    config = StructureAnalysisConfig(
        openbind_lock=args.openbind_lock,
        openbind_raw_dir=args.openbind_raw_dir,
        homolog_raw_dir=args.homolog_raw_dir,
        ccd_raw_dir=args.ccd_raw_dir,
        ref_7h2o_pdb=args.ref_7h2o_pdb,
        blinded_csv=args.blinded_csv,
        processed_dir=args.processed_dir,
        stats_json_path=args.stats_json,
        verify_lock=not args.skip_lock_verify,
    )
    summary = run_structure_analysis(config)
    payload = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(summary).items()}
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
