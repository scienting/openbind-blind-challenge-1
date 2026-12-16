# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Opt-in submission packaging & verification CLI strictly obeying stage0_verdict.json (TASK-09)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

from scienting.openbind1.stage0_audit import (
    GateRoute,
    Stage0AuditError,
    extract_locked_target_ids_from_telemetry,
    sha256_file,
    verify_locked124_immutability,
)
from scienting.openbind1.validation.gates import validate_submission_archive

EXPECTED_LOCKED_COUNT: int = 124
EXPECTED_SUBMISSION_TARGETS: int = 400


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for verdict-gated submission packaging."""
    parser = argparse.ArgumentParser(
        description="Package and verify blind submission strictly according to stage0_verdict.json."
    )
    parser.add_argument("--verdict", type=Path, required=True, help="Path to stage0_verdict.json.")
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Path to immutable S10 baseline submission.zip.",
    )
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=Path("results/releases/final_gated_submission.zip"),
        help="Destination path for verified submission archive.",
    )
    parser.add_argument(
        "--locked-ids-json",
        type=Path,
        default=None,
        help="JSON list of 124 locked target IDs (falls back to --telemetry-json if omitted).",
    )
    parser.add_argument(
        "--telemetry-json",
        type=Path,
        default=Path("results/releases/submission.telemetry.json"),
        help="Canonical submission.telemetry.json used to resolve Locked-124 IDs when omitted.",
    )
    parser.add_argument(
        "--blind-triage-csv",
        type=Path,
        default=Path("data/triage/blind400_triage.csv"),
        help="Blind-400 SMILES CSV required for real PoseBusters validation under --assert-pb-400.",
    )
    parser.add_argument(
        "--assert-locked-124",
        action="store_true",
        help="Require exact 124 locked target IDs and 0 SHA-256 mismatches vs baseline.",
    )
    parser.add_argument(
        "--assert-pb-400",
        action="store_true",
        help="Run full PoseBusters + post-serialization validation across all 400 non-empty PDBs.",
    )
    return parser.parse_args(argv)


def _resolve_locked_124_ids(
    locked_ids_json: Path | None,
    telemetry_json: Path,
) -> frozenset[str]:
    if locked_ids_json is not None:
        if not locked_ids_json.is_file():
            msg = f"Locked target IDs JSON not found: {locked_ids_json}"
            raise Stage0AuditError(msg)
        data = json.loads(locked_ids_json.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            msg = f"Expected JSON list of target IDs in {locked_ids_json}"
            raise Stage0AuditError(msg)
        ids = frozenset(str(x) for x in data if str(x).strip())
    else:
        ids = extract_locked_target_ids_from_telemetry(telemetry_json)
    if len(ids) != EXPECTED_LOCKED_COUNT:
        msg = (
            f"--assert-locked-124 requires exact {EXPECTED_LOCKED_COUNT} locked target IDs, "
            f"resolved {len(ids)}"
        )
        raise Stage0AuditError(msg)
    return ids


def _load_expected_smiles(triage_csv: Path) -> dict[str, str]:
    if not triage_csv.is_file():
        msg = f"Blind-400 triage CSV required for --assert-pb-400 not found: {triage_csv}"
        raise Stage0AuditError(msg)
    smap: dict[str, str] = {}
    with triage_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("molecule_name") or "").strip()
            smi = (row.get("smiles") or "").strip()
            if name and smi:
                smap[name] = smi
    if len(smap) != EXPECTED_SUBMISSION_TARGETS:
        msg = (
            f"Expected {EXPECTED_SUBMISSION_TARGETS} SMILES rows in {triage_csv}, found {len(smap)}"
        )
        raise Stage0AuditError(msg)
    return smap


def _assert_pb_400_full(zip_path: Path, triage_csv: Path) -> dict[str, object]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        if zf.testzip() is not None:
            msg = f"Corrupt ZIP CRC detected in {zip_path}"
            raise Stage0AuditError(msg)
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if len(infos) != EXPECTED_SUBMISSION_TARGETS:
            msg = (
                f"Expected {EXPECTED_SUBMISSION_TARGETS} target entries in {zip_path}, "
                f"found {len(infos)}"
            )
            raise Stage0AuditError(msg)
        empty_entries = [info.filename for info in infos if info.file_size <= 0]
        if empty_entries:
            msg = f"Zero-byte entries rejected by --assert-pb-400: {empty_entries[:5]}"
            raise Stage0AuditError(msg)

    smiles_map = _load_expected_smiles(triage_csv)
    report = validate_submission_archive(
        zip_path,
        expected_smiles_map=smiles_map,
        expected_count=EXPECTED_SUBMISSION_TARGETS,
        run_posebusters=True,
        require_official=False,
    )
    if (
        not bool(report.get("passed"))
        or int(report.get("n_pdbs", 0)) != EXPECTED_SUBMISSION_TARGETS
        or int(report.get("n_passed", 0)) != EXPECTED_SUBMISSION_TARGETS
    ):
        msg = (
            f"--assert-pb-400 PoseBusters validation failed on {zip_path}: "
            f"n_passed={report.get('n_passed')}/{report.get('n_pdbs')}, "
            f"missing={report.get('n_missing')}, sample_failures={report.get('failures', [])[:2]}"
        )
        raise Stage0AuditError(msg)
    return report


def main(argv: list[str] | None = None) -> int:
    """Enforce GATE-001 routing verdict and verify output archive immutability & PoseBusters."""
    args = parse_args(argv)
    verdict_doc = json.loads(args.verdict.read_text(encoding="utf-8"))
    route_str = str(verdict_doc["verdict"]["route"])
    route = GateRoute(route_str)

    if not args.baseline.is_file():
        msg = f"Baseline submission archive not found: {args.baseline}"
        raise FileNotFoundError(msg)

    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    if route in (GateRoute.GO_HYP005_HOLD_S10, GateRoute.KILL_BOTH_HOLD_S10):
        if args.baseline.resolve() != args.out_zip.resolve():
            shutil.copy2(args.baseline, args.out_zip)
        base_sha = sha256_file(args.baseline)
        out_sha = sha256_file(args.out_zip)
        if base_sha != out_sha:
            msg = f"HOLD S10 copy SHA-256 mismatch: {out_sha} != {base_sha}"
            raise Stage0AuditError(msg)
    else:
        msg = (
            f"Route {route.value} requires explicit swap/salvage candidate manifest before "
            "packaging; refusing silent fallback to unverified coordinates."
        )
        raise Stage0AuditError(msg)

    locked_verified = 0
    if args.assert_locked_124:
        locked_ids = _resolve_locked_124_ids(args.locked_ids_json, args.telemetry_json)
        n_bad, bad_ids = verify_locked124_immutability(args.baseline, args.out_zip, locked_ids)
        if n_bad > 0:
            msg = f"Locked-124 SHA-256 mismatch on {n_bad} targets: {bad_ids[:5]}"
            raise Stage0AuditError(msg)
        locked_verified = len(locked_ids)

    pb_verified = 0
    if args.assert_pb_400:
        pb_report = _assert_pb_400_full(args.out_zip, args.blind_triage_csv)
        pb_verified = int(str(pb_report.get("n_passed", 0)))

    print(
        json.dumps(
            {
                "route": route.value,
                "out_zip": str(args.out_zip),
                "sha256": sha256_file(args.out_zip),
                "edits_applied": 0,
                "locked_124_verified": locked_verified,
                "pb_400_verified": pb_verified,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
