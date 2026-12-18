# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Offline active-v2 license guard and 955/955 provsnap raw_sha256 integrity test.

Asserts:
  1. Zero active references in ``scripts/`` (and ``src/scienting/openbind1/``) to unpinned or
     blocked-license datasets (``rcsb_refresh_2026``, ``zikv_pubchem``, ``zikv_chembl_affinities``).
  2. Zero unpinned or blocked-license directories remain under ``data/raw/``.
  3. All ``955 / 955`` materialized raw files across ``data/raw/{openbind1_inputs,
     flavivirus_homolog_holo,zikv_ccd}/files`` match their cryptographic ``raw_sha256`` digests
     recorded in ``*.files.parquet``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data" / "raw"

BLOCKED_DATASET_TOKENS: tuple[str, ...] = (
    "rcsb_refresh_2026",
    "zikv_pubchem",
    "zikv_chembl_affinities",
)

ACTIVE_RAW_DATASETS: tuple[str, ...] = (
    "openbind1_inputs",
    "flavivirus_homolog_holo",
    "zikv_ccd",
)

OPTIONAL_POSTMORTEM_RAW_DIRS: frozenset[str] = frozenset({"structure-dataset-unblinded"})

EXPECTED_TOTAL_RAW_FILES: int = 955


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_zero_active_v2_references_to_blocked_or_unpinned_datasets() -> None:
    """Assert 0 active scripts/ or src/ references to blocked or unpinned datasets."""
    hits: list[str] = []
    # verify_provenance.py defines the quarantined dataset blocklist itself
    scanner_exempt = {"verify_provenance.py"}
    scan_roots = (REPO_ROOT / "scripts", REPO_ROOT / "src" / "scienting" / "openbind1")
    for root in scan_roots:
        for py_path in sorted(root.rglob("*.py")):
            if py_path.name in scanner_exempt:
                continue
            for lineno, line in enumerate(
                py_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
            ):
                for tok in BLOCKED_DATASET_TOKENS:
                    if tok in line:
                        hits.append(f"{py_path.relative_to(REPO_ROOT)}:{lineno}: {tok}")
    assert not hits, (
        "Found blocked/unpinned dataset references in scripts/ or src/scienting/openbind1/:\n"
        + "\n".join(hits)
    )


@pytest.mark.skipif(
    not any(RAW_ROOT.glob("*/snapshot.lock")),
    reason="Requires Stage 01 provsnap fetch",
)
def test_raw_directory_contains_only_clean_locked_exports() -> None:
    """Assert no quarantined/blocked raw directories exist under data/raw/."""
    present_dirs = {p.name for p in RAW_ROOT.iterdir() if p.is_dir()}
    required_dirs = set(ACTIVE_RAW_DATASETS)
    allowed_dirs = required_dirs | OPTIONAL_POSTMORTEM_RAW_DIRS
    assert required_dirs.issubset(present_dirs), (
        f"Missing active raw datasets in data/raw/: {sorted(required_dirs - present_dirs)}"
    )
    assert present_dirs.issubset(allowed_dirs), (
        f"Unexpected directories in data/raw/: {sorted(present_dirs - allowed_dirs)}"
    )


def test_postmortem_raw_inputs_strictly_gitignored() -> None:
    """Assert unblinded post-mortem structures and leaderboard CSV are gitignored and untracked."""
    protected_paths = (
        "data/raw/structure-dataset-unblinded",
        "data/raw/structure-dataset-unblinded/blind_challenge_001.pdb",
        "data/raw/structure_leaderboard_rpahli8m.csv",
    )
    ignore_proc = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=REPO_ROOT,
        input="\n".join(protected_paths) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert ignore_proc.returncode == 0, (
        f"Expected all post-mortem raw inputs to be gitignored; stderr={ignore_proc.stderr!r}"
    )
    ignored = {line.strip() for line in ignore_proc.stdout.splitlines() if line.strip()}
    missing_ignores = sorted(set(protected_paths) - ignored)
    assert not missing_ignores, f"Post-mortem raw inputs not gitignored: {missing_ignores}"

    tracked = subprocess.check_output(
        ["git", "ls-files", "--", *protected_paths],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()
    assert not tracked, f"Post-mortem raw inputs must never be tracked in Git: {tracked}"


@pytest.mark.skipif(
    not any(RAW_ROOT.glob("*/snapshot.lock")),
    reason="Requires Stage 01 provsnap fetch",
)
def test_offline_955_of_955_raw_sha256_integrity() -> None:
    """Verify 955/955 materialized raw files match provsnap *.files.parquet raw_sha256."""
    total_files = 0
    total_matched = 0
    mismatches: list[str] = []

    for ds_name in ACTIVE_RAW_DATASETS:
        ds_dir = RAW_ROOT / ds_name
        assert (ds_dir / "snapshot.lock").is_file(), f"Missing snapshot.lock in {ds_dir}"
        expected_hashes: set[str] = set()
        for pq_path in sorted(ds_dir.glob("*.files.parquet")):
            df = pl.read_parquet(pq_path)
            for digest in df["raw_sha256"].to_list():
                expected_hashes.add(str(digest).removeprefix("sha256:"))

        files_on_disk = sorted(p for p in (ds_dir / "files").rglob("*") if p.is_file())
        assert files_on_disk, f"No files materialized in {ds_dir / 'files'}"
        for fpath in files_on_disk:
            total_files += 1
            if _sha256_file(fpath) in expected_hashes:
                total_matched += 1
            else:
                mismatches.append(str(fpath.relative_to(REPO_ROOT)))

    assert not mismatches, f"raw_sha256 mismatches: {mismatches[:10]}"
    assert total_files == EXPECTED_TOTAL_RAW_FILES, (
        f"Expected {EXPECTED_TOTAL_RAW_FILES} raw files, found {total_files}"
    )
    assert total_matched == EXPECTED_TOTAL_RAW_FILES


def test_protenix_weights_remain_apache_v1_and_mdanalysis_lgpl_floor() -> None:
    """Guard against proprietary Protenix-v2 weights and GPL-3.0 MDAnalysis<2.8 resolution."""
    prov = json.loads(
        (REPO_ROOT / "results/audit/MODEL_PROVENANCE.json").read_text(encoding="utf-8")
    )
    protenix_entries = [m for m in prov["cofolding_models"] if m["engine"] == "protenix"]
    assert protenix_entries, "Expected Protenix model entry in MODEL_PROVENANCE.json"
    for entry in protenix_entries:
        assert entry["license"] == "Apache-2.0"
        assert entry["checkpoint_family"] == "Protenix-v1"
        assert "v1.0.0" in str(entry["checkpoint_name"])
        assert "v2" not in str(entry["checkpoint_name"]).lower()

    pixi_cfg = tomllib.loads((REPO_ROOT / "pixi.toml").read_text(encoding="utf-8"))
    mda_pixi = str(pixi_cfg["feature"]["validation"]["dependencies"]["mdanalysis"])
    assert not mda_pixi.startswith(">=2.7"), f"MDAnalysis<2.8 resolves GPL-3.0: {mda_pixi!r}"

    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for extra in ("validation", "physics"):
        for dep in pyproj["project"]["optional-dependencies"][extra]:
            if dep.lower().startswith("mdanalysis"):
                assert ">=2.7" not in dep, f"MDAnalysis<2.8 resolves GPL-3.0 in {extra}: {dep!r}"
