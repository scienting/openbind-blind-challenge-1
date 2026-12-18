#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Read-only data integrity, provenance, staleness, and preservation auditor.

This script NEVER modifies, moves, or deletes any raw, interim, processed, or
results data file. Its only optional write is the structured JSON audit report
at ``--output`` (default: ``data/processed/data_preservation_audit.json``).
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Mapping from processed/results artifact paths (or prefixes) to governing source modules.
# If any governing source module has a newer mtime than the artifact, the artifact is flagged stale.
ARTIFACT_SOURCE_DEPENDENCIES: dict[str, list[str]] = {
    "data/triage/ligand_prep_audit.json": [
        "scripts/audit_ligand_prep.py",
        "src/scienting/openbind1/prep/protonation.py",
    ],
    "data/triage/compatibility_matrix_summary.json": [
        "scripts/build_compatibility_matrix.py",
    ],
    "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json": [
        "scripts/build_fragment_merges.py",
        "src/scienting/openbind1/prep/protonation.py",
        "src/scienting/openbind1/prep/soak.py",
    ],
}

SUBMISSION_SOURCE_DEPENDENCIES: dict[str, list[str]] = {}

SUPERSEDED_SUBMISSION_DIRS: set[str] = set()

EXPECTED_PRIMARY_MANIFESTS: dict[str, set[str]] = {}

PROCESSED_AUDIT_EXEMPT_NAMES = {
    ".gitkeep",
    ".provsnap_verified",
    "experiment_registry.json",
    "data_preservation_audit.json",
}

# Canonical tracked documentation files allowed directly under results/ in --scope v2-active.
V2_ACTIVE_RESULTS_DOC_WHITELIST: tuple[str, ...] = (
    "README.md",
    "SUBMISSION_CERTIFICATION.md",
    "FORENSIC_REPORT_*.md",
    "PHASE0_GROUND_UP_AUDIT_TRAIL.md",
)

# Frozen replay artifacts whose governing scripts received post-freeze opt-in hardening,
# canonical-path hygiene, or formatting edits without changing frozen S10 outputs
# (partitioned as informational in --scope v2-active; still reported in --scope all).
V2_FROZEN_STAGE1_ARTIFACTS: frozenset[str] = frozenset(
    {
        "data/triage/compatibility_matrix_summary.json",
        "data/triage/ligand_prep_audit.json",
        "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json",
    }
)

# Optional local unblinded post-mortem raw input dirs (strictly gitignored, no provsnap lock).
OPTIONAL_POSTMORTEM_RAW_DIRS: frozenset[str] = frozenset({"structure-dataset-unblinded"})


def _is_whitelisted_results_doc(filename: str) -> bool:
    """Return True if a top-level file in results/ is a canonical tracked report."""
    return any(fnmatch.fnmatch(filename, pat) for pat in V2_ACTIVE_RESULTS_DOC_WHITELIST)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    """Compute provsnap-compatible canonical JSON SHA-256 ('sha256:<hex>')."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def read_parquet_shape(path: Path) -> tuple[int | None, int | None, str | None]:
    """Read (rows, columns) from a Parquet file without loading full row data."""
    try:
        import pyarrow.parquet as pq

        meta = pq.read_metadata(path)
        return int(meta.num_rows), int(meta.num_columns), None
    except ImportError:
        pass
    except Exception as exc:
        return None, None, f"pyarrow_error: {exc}"

    try:
        import polars as pl

        df = pl.read_parquet(path)
        return int(df.height), int(df.width), None
    except Exception as exc:
        return None, None, f"polars_error: {exc}"


def audit_manifest_locks(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Verify every data/manifests/*.lock file's JSON structure and SHA-256 checksums."""
    manifests_dir = repo_root / "data" / "manifests"
    results: list[dict[str, Any]] = []
    by_snapshot_id: dict[str, dict[str, Any]] = {}

    if not manifests_dir.exists():
        return results, by_snapshot_id

    for lock_path in sorted(manifests_dir.glob("*.lock")):
        rel = lock_path.relative_to(repo_root).as_posix()
        file_digest = sha256_file(lock_path)
        entry: dict[str, Any] = {
            "path": rel,
            "size_bytes": lock_path.stat().st_size,
            "file_sha256": file_digest,
            "file_sha256_prefix": file_digest[:12],
            "status": "ok",
            "issues": [],
        }
        try:
            data = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception as exc:
            entry["status"] = "error"
            entry["issues"].append(f"invalid_json: {exc}")
            results.append(entry)
            continue

        entry["lock_version"] = data.get("lock_version")
        entry["snapshot_id"] = data.get("snapshot_id")
        entry["licensing_id"] = data.get("licensing_id")

        verdict_obj = (data.get("licensing") or {}).get("verdict") or {}
        entry["licensing_verdict"] = verdict_obj.get("verdict")
        entry["commercial_use"] = verdict_obj.get("commercial_use")

        if "content" in data and isinstance(data.get("snapshot_id"), str):
            computed_snap = canonical_json_sha256(data["content"])
            entry["snapshot_id_valid"] = computed_snap == data["snapshot_id"]
            if not entry["snapshot_id_valid"]:
                entry["status"] = "error"
                entry["issues"].append(
                    f"snapshot_id_mismatch: expected {data['snapshot_id']}, "
                    f"computed {computed_snap}"
                )
        else:
            entry["snapshot_id_valid"] = False
            entry["status"] = "error"
            entry["issues"].append("missing_content_or_snapshot_id")

        if "licensing" in data and isinstance(data.get("licensing_id"), str):
            computed_lic = canonical_json_sha256(data["licensing"])
            entry["licensing_id_valid"] = computed_lic == data["licensing_id"]
            if not entry["licensing_id_valid"]:
                entry["status"] = "error"
                entry["issues"].append(
                    f"licensing_id_mismatch: expected {data['licensing_id']}, "
                    f"computed {computed_lic}"
                )
        else:
            entry["licensing_id_valid"] = False
            entry["status"] = "error"
            entry["issues"].append("missing_licensing_or_licensing_id")

        if (
            entry["status"] == "ok"
            and entry["licensing_verdict"] == "blocked"
            and lock_path.name == "zikv_pubchem.lock"
        ):
            entry["status"] = "archived_blocked_parent"
            entry["issues"].append(
                "Parent lock has blocked commercial license; "
                "use derived zikv_pubchem_commercial.lock for exports."
            )
        elif entry["status"] == "ok" and entry["licensing_verdict"] == "blocked":
            entry["status"] = "warning"
            entry["issues"].append("Lockfile licensing verdict is blocked.")

        if isinstance(entry.get("snapshot_id"), str):
            by_snapshot_id[entry["snapshot_id"]] = entry
        results.append(entry)

    return results, by_snapshot_id


def audit_raw_exports(
    repo_root: Path, locks_by_snapshot_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Inspect materialized data/raw/* directories read-only against manifest locks."""
    raw_dir = repo_root / "data" / "raw"
    exports: list[dict[str, Any]] = []
    if not raw_dir.exists():
        return exports

    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        rel = sub.relative_to(repo_root).as_posix()
        file_count = sum(1 for p in sub.rglob("*") if p.is_file())
        snap_lock = sub / "snapshot.lock"
        if sub.name in OPTIONAL_POSTMORTEM_RAW_DIRS:
            exports.append(
                {
                    "path": rel,
                    "file_count": file_count,
                    "has_snapshot_lock": False,
                    "category": "local_unblinded_postmortem_input",
                    "status": "ok",
                    "issues": [],
                }
            )
            continue
        rec: dict[str, Any] = {
            "path": rel,
            "file_count": file_count,
            "has_snapshot_lock": snap_lock.exists(),
            "status": "ok",
            "issues": [],
        }
        if not snap_lock.exists():
            rec["status"] = "warning"
            rec["issues"].append("missing_snapshot_lock_in_raw_export")
            exports.append(rec)
            continue

        try:
            snap_data = json.loads(snap_lock.read_text(encoding="utf-8"))
            snap_id = snap_data.get("snapshot_id")
            rec["snapshot_id"] = snap_id
            computed = canonical_json_sha256(snap_data.get("content"))
            rec["snapshot_id_valid"] = computed == snap_id
            if not rec["snapshot_id_valid"]:
                rec["status"] = "error"
                rec["issues"].append("raw_snapshot_lock_checksum_mismatch")
            matched = locks_by_snapshot_id.get(str(snap_id))
            if matched is not None:
                rec["matched_manifest"] = matched["path"]
                if matched.get("licensing_verdict") == "blocked":
                    rec["status"] = "warning"
                    rec["issues"].append(
                        f"Raw export materialized from blocked-license lock {matched['path']}; "
                        "re-export from commercial-clean derived lock."
                    )
            else:
                rec["matched_manifest"] = None
                rec["status"] = "warning"
                rec["issues"].append("raw_export_snapshot_not_matched_to_manifest_lock")
        except Exception as exc:
            rec["status"] = "error"
            rec["issues"].append(f"invalid_raw_snapshot_lock: {exc}")

        exports.append(rec)

    return exports


def audit_experiment_registry(
    repo_root: Path,
) -> tuple[dict[str, Any], set[str]]:
    """Verify data/processed/experiment_registry.json checksums, sizes, rows, and columns."""
    registry_path = repo_root / "data" / "processed" / "experiment_registry.json"
    registered_paths: set[str] = set()

    if not registry_path.exists():
        return {
            "path": "data/processed/experiment_registry.json",
            "exists": False,
            "status": "missing",
            "experiments_count": 0,
            "artifacts": [],
        }, registered_paths

    try:
        experiments = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "path": "data/processed/experiment_registry.json",
            "exists": True,
            "status": "error",
            "error": f"invalid_json: {exc}",
            "experiments_count": 0,
            "artifacts": [],
        }, registered_paths

    artifact_checks: list[dict[str, Any]] = []
    for exp in experiments:
        exp_id = str(exp.get("exp_id", "UNKNOWN"))
        for art in exp.get("artifacts", []):
            rel_path = str(art.get("path", ""))
            if not rel_path:
                continue
            registered_paths.add(rel_path)
            full_path = repo_root / rel_path
            expected_prefix = art.get("sha256_prefix")
            expected_size = art.get("size_bytes")
            expected_rows = art.get("rows")
            expected_cols = art.get("columns")

            rec: dict[str, Any] = {
                "exp_id": exp_id,
                "path": rel_path,
                "exists": full_path.exists(),
                "expected_sha256_prefix": expected_prefix,
                "expected_size_bytes": expected_size,
                "expected_rows": expected_rows,
                "expected_columns": expected_cols,
                "status": "ok",
                "issues": [],
            }

            if not full_path.exists():
                rec["status"] = "missing"
                rec["issues"].append("artifact_missing_on_disk")
                artifact_checks.append(rec)
                continue

            if full_path.is_dir():
                files = [p for p in full_path.rglob("*") if p.is_file()]
                actual_dir_tag = f"dir({len(files)} files)"
                actual_size = sum(p.stat().st_size for p in files)
                rec["actual_sha256_prefix"] = actual_dir_tag
                rec["actual_size_bytes"] = actual_size
                if expected_prefix and actual_dir_tag != expected_prefix:
                    rec["status"] = "checksum_mismatch"
                    rec["issues"].append(
                        f"dir_file_count_mismatch: expected {expected_prefix}, got {actual_dir_tag}"
                    )
                if expected_size is not None and actual_size != expected_size:
                    if rec["status"] == "ok":
                        rec["status"] = "size_mismatch"
                    rec["issues"].append(
                        f"dir_size_mismatch: expected {expected_size}, got {actual_size}"
                    )
            else:
                actual_digest = sha256_file(full_path)
                actual_prefix = actual_digest[:12]
                actual_size = full_path.stat().st_size
                rec["actual_sha256_prefix"] = actual_prefix
                rec["actual_size_bytes"] = actual_size

                if expected_prefix and actual_prefix != expected_prefix:
                    rec["status"] = "checksum_mismatch"
                    rec["issues"].append(
                        f"sha256_prefix_mismatch: expected {expected_prefix}, got {actual_prefix}"
                    )
                if expected_size is not None and actual_size != expected_size:
                    if rec["status"] == "ok":
                        rec["status"] = "size_mismatch"
                    rec["issues"].append(
                        f"size_mismatch: expected {expected_size}, got {actual_size}"
                    )

                if full_path.suffix == ".parquet":
                    rows, cols, pq_err = read_parquet_shape(full_path)
                    rec["actual_rows"] = rows
                    rec["actual_columns"] = cols
                    if pq_err is not None:
                        rec["status"] = "schema_mismatch"
                        rec["issues"].append(pq_err)
                    else:
                        if expected_rows is not None and rows != expected_rows:
                            if rec["status"] == "ok":
                                rec["status"] = "schema_mismatch"
                            rec["issues"].append(
                                f"row_count_mismatch: expected {expected_rows}, got {rows}"
                            )
                        if expected_cols is not None and cols != expected_cols:
                            if rec["status"] == "ok":
                                rec["status"] = "schema_mismatch"
                            rec["issues"].append(
                                f"column_count_mismatch: expected {expected_cols}, got {cols}"
                            )

            artifact_checks.append(rec)

    has_errors = any(a["status"] != "ok" for a in artifact_checks)
    return {
        "path": "data/processed/experiment_registry.json",
        "exists": True,
        "status": "warning" if has_errors else "ok",
        "experiments_count": len(experiments),
        "artifacts": artifact_checks,
    }, registered_paths


def audit_staleness(repo_root: Path, *, scope: str = "all") -> list[dict[str, Any]]:
    """Detect processed parquets & submission artifacts older than governing source modules.

    Under ``scope="v2-active"``, frozen historical ``data/processed/*.parquet`` and
    legacy submission directories (as well as frozen Stage-1 triage JSONs) are partitioned
    out of active pipeline staleness checks.
    """
    findings: list[dict[str, Any]] = []

    def _check_artifact(art_path: Path, dep_rel_paths: list[str]) -> None:
        if not art_path.exists() or not art_path.is_file():
            return
        art_mtime = art_path.stat().st_mtime
        newer_sources: list[dict[str, Any]] = []
        for dep_rel in dep_rel_paths:
            dep_path = repo_root / dep_rel
            if not dep_path.exists():
                continue
            dep_mtime = dep_path.stat().st_mtime
            if dep_mtime > art_mtime:
                newer_sources.append(
                    {
                        "source": dep_rel,
                        "lag_seconds": round(dep_mtime - art_mtime, 2),
                    }
                )
        if newer_sources:
            findings.append(
                {
                    "path": art_path.relative_to(repo_root).as_posix(),
                    "artifact_mtime_utc": datetime.fromtimestamp(art_mtime, tz=UTC).isoformat(),
                    "stale": True,
                    "newer_sources": newer_sources,
                }
            )

    for rel_art, deps in sorted(ARTIFACT_SOURCE_DEPENDENCIES.items()):
        if scope == "v2-active" and (
            not rel_art.startswith(("data/", "results/")) or rel_art in V2_FROZEN_STAGE1_ARTIFACTS
        ):
            continue
        _check_artifact(repo_root / rel_art, deps)

    if scope != "v2-active":
        results_dir = repo_root / "results"
        if results_dir.exists():
            for sub_name, deps in sorted(SUBMISSION_SOURCE_DEPENDENCIES.items()):
                sub_dir = results_dir / sub_name
                if not sub_dir.is_dir():
                    continue
                for art in sorted(sub_dir.iterdir()):
                    if art.is_file() and art.suffix in {".zip", ".parquet"}:
                        _check_artifact(art, deps)

    return findings


def audit_orphaned_artifacts(
    repo_root: Path, registered_paths: set[str], *, scope: str = "all"
) -> list[dict[str, Any]]:
    """Flag unregistered processed files, orphaned manifests, scratch dirs, and superseded runs."""
    orphans: list[dict[str, Any]] = []

    processed_dir = repo_root / "data" / "processed"
    if processed_dir.exists() and registered_paths:
        for item in sorted(processed_dir.iterdir()):
            if item.name in PROCESSED_AUDIT_EXEMPT_NAMES:
                continue
            rel = item.relative_to(repo_root).as_posix()
            if rel not in registered_paths:
                orphans.append(
                    {
                        "path": rel,
                        "category": "unregistered_processed_artifact",
                        "severity": "info" if scope == "v2-active" else "warning",
                        "size_bytes": item.stat().st_size if item.is_file() else None,
                        "reason": (
                            "Historical v5-v7 diagnostic artifact in data/processed/ "
                            "(partitioned as info under --scope v2-active)"
                            if scope == "v2-active"
                            else "File in data/processed/ is not listed in experiment_registry.json"
                        ),
                    }
                )

    results_dir = repo_root / "results"
    if results_dir.exists():
        for sub in sorted(results_dir.iterdir()):
            if sub.name == ".gitkeep":
                continue
            if not sub.is_dir():
                if scope == "v2-active" and _is_whitelisted_results_doc(sub.name):
                    continue
                orphans.append(
                    {
                        "path": sub.relative_to(repo_root).as_posix(),
                        "category": "untracked_results_file",
                        "severity": "warning",
                        "size_bytes": sub.stat().st_size,
                        "reason": "Top-level loose file in results/ outside a submission directory",
                    }
                )
                continue

            sub_rel = sub.relative_to(repo_root).as_posix()
            is_superseded = sub.name in SUPERSEDED_SUBMISSION_DIRS
            if is_superseded:
                orphans.append(
                    {
                        "path": sub_rel,
                        "category": "superseded_submission",
                        "severity": "info",
                        "size_bytes": None,
                        "reason": (
                            f"Superseded submission directory ({sub.name}); retain read-only "
                            "in archival history per data/README.md policy."
                        ),
                    }
                )

            expected_manifests = EXPECTED_PRIMARY_MANIFESTS.get(sub.name)
            for child in sorted(sub.iterdir()):
                child_rel = child.relative_to(repo_root).as_posix()
                if child.is_dir() and child.name == "repair_tmp":
                    file_count = sum(1 for p in child.rglob("*") if p.is_file())
                    orphans.append(
                        {
                            "path": child_rel,
                            "category": "manual_repair_artifact",
                            "severity": (
                                "info" if (scope == "v2-active" and is_superseded) else "warning"
                            ),
                            "size_bytes": None,
                            "file_count": file_count,
                            "reason": (
                                "Out-of-band manual repair directory; submission builds must "
                                "pass the automated release gate with zero manual patching."
                            ),
                        }
                    )
                elif child.is_dir() and child.name in {"assembly_tmp", "tmp", "work"}:
                    file_count = sum(1 for p in child.rglob("*") if p.is_file())
                    orphans.append(
                        {
                            "path": child_rel,
                            "category": "temp_workspace",
                            "severity": "info",
                            "size_bytes": None,
                            "file_count": file_count,
                            "reason": "Intermediate submission assembly scratch directory.",
                        }
                    )
                elif (
                    child.is_file()
                    and child.suffix == ".parquet"
                    and expected_manifests is not None
                    and child.name not in expected_manifests
                ):
                    orphans.append(
                        {
                            "path": child_rel,
                            "category": "orphaned_manifest",
                            "severity": (
                                "info" if (scope == "v2-active" and is_superseded) else "warning"
                            ),
                            "size_bytes": child.stat().st_size,
                            "reason": (
                                f"Unrecognized/duplicate manifest parquet in {sub.name}/ "
                                f"(expected: {sorted(expected_manifests)})."
                            ),
                        }
                    )

    return orphans


def run_audit(
    repo_root: Path, *, read_only_verified: bool = True, scope: str = "all"
) -> dict[str, Any]:
    """Execute complete read-only data integrity & preservation audit."""
    if scope not in {"all", "v2-active"}:
        raise ValueError(f"Unsupported audit scope: {scope!r} (expected 'all' or 'v2-active')")
    repo_root = repo_root.resolve()
    manifests, locks_by_snap = audit_manifest_locks(repo_root)
    raw_exports = audit_raw_exports(repo_root, locks_by_snap)
    registry, registered_paths = audit_experiment_registry(repo_root)
    staleness = audit_staleness(repo_root, scope=scope)
    orphans = audit_orphaned_artifacts(repo_root, registered_paths, scope=scope)

    historical_staleness: list[dict[str, Any]] = []
    if scope == "v2-active":
        active_paths = {s["path"] for s in staleness}
        historical_staleness = [
            s for s in audit_staleness(repo_root, scope="all") if s["path"] not in active_paths
        ]

    locks_failed = sum(1 for m in manifests if m["status"] == "error")
    locks_valid = sum(
        1 for m in manifests if m.get("snapshot_id_valid") and m.get("licensing_id_valid")
    )
    raw_warnings = sum(1 for r in raw_exports if r["status"] != "ok")

    reg_arts = registry.get("artifacts", [])
    reg_ok = sum(1 for a in reg_arts if a["status"] == "ok")
    reg_missing = sum(1 for a in reg_arts if a["status"] == "missing")
    reg_mismatched = sum(1 for a in reg_arts if a["status"] not in {"ok", "missing"})

    orphan_warnings = sum(1 for o in orphans if o["severity"] in {"warning", "error"})

    if locks_failed > 0 or any(r["status"] == "error" for r in raw_exports):
        overall_status = "error"
    elif (
        raw_warnings > 0
        or reg_missing > 0
        or reg_mismatched > 0
        or len(staleness) > 0
        or orphan_warnings > 0
        or registry.get("status") == "error"
    ):
        overall_status = "warning"
    else:
        overall_status = "ok"

    result: dict[str, Any] = {
        "audit_schema_version": "1.0.0",
        "scope": scope,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "repo_root": str(repo_root),
        "read_only_verified": bool(read_only_verified),
        "summary": {
            "overall_status": overall_status,
            "scope": scope,
            "locks_total": len(manifests),
            "locks_valid": locks_valid,
            "locks_failed": locks_failed,
            "raw_exports_checked": len(raw_exports),
            "raw_export_warnings": raw_warnings,
            "registry_exists": registry.get("exists", False),
            "registry_artifacts_total": len(reg_arts),
            "registry_artifacts_ok": reg_ok,
            "registry_artifacts_mismatched": reg_mismatched,
            "registry_artifacts_missing": reg_missing,
            "stale_artifacts_count": len(staleness),
            "historical_stale_artifacts_count": len(historical_staleness),
            "orphaned_artifacts_total": len(orphans),
            "orphaned_artifacts_warnings": orphan_warnings,
        },
        "manifests": manifests,
        "raw_exports": raw_exports,
        "registry": registry,
        "staleness": staleness,
        "orphans": orphans,
    }
    if scope == "v2-active":
        result["historical_staleness"] = historical_staleness
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only data integrity & preservation auditor for OpenBind Blind Challenge 1."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root directory (default: current working directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/data_preservation_audit.json"),
        help="Destination JSON report path (relative paths resolve against --repo-root).",
    )
    parser.add_argument(
        "--scope",
        choices=("all", "v2-active"),
        default="all",
        help=(
            "Audit scope: 'all' checks full historical v5-v7 + v2 workspace (default); "
            "'v2-active' partitions frozen historical v5-v7 artifacts and whitelists "
            "canonical tracked results/ docs while keeping data/raw/ lock checks fatal."
        ),
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print audit JSON to stdout without writing any file to disk.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero exit code if overall_status is 'error' or registry mismatches exist.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    report = run_audit(repo_root, read_only_verified=bool(args.no_write), scope=args.scope)
    rendered = json.dumps(report, indent=2) + "\n"

    if args.no_write:
        sys.stdout.write(rendered)
    else:
        out_path = args.output if args.output.is_absolute() else (repo_root / args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        sys.stdout.write(json.dumps(report["summary"], indent=2) + "\n")

    if args.strict and (
        report["summary"]["overall_status"] != "ok"
        or report["summary"]["registry_artifacts_mismatched"] > 0
        or report["summary"]["locks_failed"] > 0
        or report["summary"]["stale_artifacts_count"] > 0
        or report["summary"]["raw_export_warnings"] > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
