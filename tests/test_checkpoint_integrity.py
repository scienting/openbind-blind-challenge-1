# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Cryptographic checkpoint manifest, replay-readiness, naming, link, and schema guards.

Enforces repository-wide reproducibility invariants across Stages 01-10:
  1. ``results/audit/checkpoint_manifest.json`` schema, storage-class counts, and exact
     byte-size + SHA-256 verification for 100% of ``git_tracked`` checkpoints (and 0
     undocumented or gitignored checkpoints under ``data/`` and ``results/``).
  2. Cross-consistency of all 7 ``release_asset`` entries and git-tracked
     ``results/releases/track1_physics_trunk.zip`` and ``results/releases/submission.zip``
     SHA-256 digests and byte counts across
     ``checkpoint_manifest.json``, ``MODEL_PROVENANCE.json``, ``SHA256SUMS.txt``, and
     ``config/workflow.yaml`` (plus exact SHA-256 verification of all 18 tracked chunk JSONs).
  3. CLI verification via ``scripts/build_checkpoint_manifest.py --check``.
  4. ``mode=replay`` Snakemake input git-tracking and ``.gitignore`` leak guard (including
     all 187 ``data/holo_library/aligned_s1_ligands/*.sdf`` files).
  5. Stage 01-10 structural 1-to-1 correspondence (``workflow/rules/*.smk`` <->
     ``stages/*/README.md``) and zero stale legacy stage/checkpoint names or private paths.
  6. Zero broken local relative links across all Markdown documentation files.
  7. Schema, key, and row-count contracts across canonical Stage 01-10 checkpoints.
  8. Colab notebook PII/legacy-path scrubbing and REUSE 3.3 / SPDX / citation lockstep guards.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import gemmi
import polars as pl
import yaml

import scienting.openbind1 as openbind1_pkg

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "results" / "audit" / "checkpoint_manifest.json"
MODEL_PROVENANCE_PATH = REPO_ROOT / "results" / "audit" / "MODEL_PROVENANCE.json"
COFOLD_SHA256SUMS_PATH = REPO_ROOT / "results" / "cofold_chunks" / "SHA256SUMS.txt"
WORKFLOW_YAML_PATH = REPO_ROOT / "config" / "workflow.yaml"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
STAGE_IDS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(1, 11))
BINARY_SKIP_SUFFIXES: frozenset[str] = frozenset(
    {".gz", ".parquet", ".png", ".pdf", ".zip", ".jpg", ".jpeg", ".gif", ".sif", ".pyc"}
)

# Construct forbidden tokens dynamically so this test module never contains literal leaks.
PRIVATE_PATH_TOKENS: tuple[str, ...] = (
    "/home/" + "alex",
    "openbind-blind-challenge-1-" + "private",
)
COLAB_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "execution" + "Info",
    "user" + "Id",
    "display" + "Name",
    "MyDrive/" + "ob1-colab-tests",
    "scripts/" + "v2/",
)
SPDX_LICENSE_TAG: str = "SPDX-License-" + "Identifier:"
LEGACY_ANALYSIS_TOKEN: str = "analysis_" + "v2"
LEGACY_STAGE_TOKENS: tuple[str, ...] = (
    "00_" + "data",
    "01a" + "_",
    "stage4_" + "base",
    "stage0_gate_" + "run_",
)
STALE_PRERENAME_FILENAMES: tuple[str, ...] = (
    "exp_" + "m3_telemetry.json",
    "exp_" + "m1_per_target_telemetry.csv",
    "exp_" + "m1_receptor_mapping.json",
    "map_" + "receptors.json",
    "exp_" + "m2_bench142_compat.csv",
    "exp_" + "m2_pair_telemetry.csv.gz",
    "exp_" + "m2_summary.json",
    "exp_" + "m4_ligand_telemetry.csv",
    "exp_" + "m4_prep_audit.json",
    "audit_" + "ligand_prep.json",
    "five_state_ensemble_ablation_" + "e1.json",
    "stage3_batch0_" + "validation.json",
    "blind400_triage_" + "v2.csv",
    "blind400_triage_" + "v2.json",
    "splits_" + "v2.json",
    "e4_ost_" + "parity/",
    "e4_ost_" + "jsons",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_ls_files(*paths: str) -> list[str]:
    cmd = ["git", "ls-files", *paths]
    out = subprocess.check_output(cmd, cwd=REPO_ROOT, text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


def _git_check_ignored(rel_paths: list[str]) -> set[str]:
    if not rel_paths:
        return set()
    proc = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=REPO_ROOT,
        input="\n".join(rel_paths) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def _load_manifest() -> dict[str, Any]:
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_checkpoint_manifest_schema_and_sha256_integrity() -> None:
    """Validate checkpoint_manifest.json schema, exact counts, git tracking, and SHA-256s."""
    manifest = _load_manifest()
    assert manifest["schema_version"] == "1.0.0"
    assert manifest["repo"] == "openbind-blind-challenge-1"

    policy = manifest["inclusion_policy"]
    assert policy["git_tracked_roots"] == ["data", "results"]
    assert ".gitkeep" in policy["excluded_filenames"]
    assert ".md" in policy["excluded_suffixes"]
    assert "results/audit/checkpoint_manifest.json" in policy["excluded_paths"]

    summary = manifest["summary"]
    checkpoints = manifest["checkpoints"]
    assert isinstance(checkpoints, list)
    assert summary["total_entries"] == len(checkpoints) == 479
    assert summary["counts_by_storage_class"] == {
        "git_tracked": 449,
        "release_asset": 7,
        "generated_on_demand": 23,
    }
    counts_by_stage = summary["counts_by_stage"]
    assert tuple(sorted(counts_by_stage.keys())) == STAGE_IDS
    assert sum(counts_by_stage.values()) == summary["total_entries"]
    assert all(count > 0 for count in counts_by_stage.values())

    git_tracked_all = set(_git_ls_files("data", "results"))
    seen_paths: set[str] = set()
    tracked_manifest_paths: list[str] = []
    tracked_total_bytes = 0
    release_total_bytes = 0

    for entry in checkpoints:
        rel = entry["path"]
        assert isinstance(rel, str) and rel
        assert rel not in seen_paths, f"Duplicate checkpoint path: {rel}"
        seen_paths.add(rel)

        assert entry["stage"] in STAGE_IDS
        assert isinstance(entry["rule"], str) and entry["rule"]
        assert isinstance(entry["description"], str) and entry["description"]

        cls = entry["storage_class"]
        if cls == "git_tracked":
            tracked_manifest_paths.append(rel)
            assert rel in git_tracked_all, f"Manifest git_tracked path not in git ls-files: {rel}"
            full_path = REPO_ROOT / rel
            assert full_path.is_file(), f"Missing git_tracked checkpoint on disk: {rel}"
            disk_size = int(full_path.stat().st_size)
            assert disk_size > 0, f"Empty git_tracked checkpoint file: {rel}"
            assert entry["bytes"] == disk_size, (
                f"Size mismatch for {rel}: manifest={entry['bytes']} != disk={disk_size}"
            )
            assert isinstance(entry["sha256"], str) and SHA256_RE.match(entry["sha256"])
            disk_sha = _sha256_file(full_path)
            assert entry["sha256"] == disk_sha, (
                f"SHA-256 mismatch for {rel}: manifest={entry['sha256']} != disk={disk_sha}"
            )
            tracked_total_bytes += disk_size
        elif cls == "release_asset":
            assert isinstance(entry["sha256"], str) and SHA256_RE.match(entry["sha256"])
            assert isinstance(entry["bytes"], int) and entry["bytes"] > 0
            release_total_bytes += int(entry["bytes"])
        elif cls == "generated_on_demand":
            assert entry["sha256"] is None
            assert entry["bytes"] is None
        else:
            raise AssertionError(f"Unknown storage_class {cls!r} for {rel}")

    assert tracked_total_bytes == summary["git_tracked_total_bytes"]
    assert release_total_bytes == summary["release_asset_total_bytes"]

    # No git_tracked checkpoint may match .gitignore.
    ignored = _git_check_ignored(tracked_manifest_paths)
    assert not ignored, f"git_tracked checkpoints matched by .gitignore: {sorted(ignored)}"

    # Every git-tracked file under data/ and results/ (excluding policy exclusions) must be listed.
    excluded_names = set(policy["excluded_filenames"])
    excluded_suffixes = {s.lower() for s in policy["excluded_suffixes"]}
    excluded_paths = set(policy["excluded_paths"])
    expected_tracked = {
        rel
        for rel in git_tracked_all
        if Path(rel).name not in excluded_names
        and Path(rel).suffix.lower() not in excluded_suffixes
        and rel not in excluded_paths
    }
    manifest_tracked_set = set(tracked_manifest_paths)
    missing_from_manifest = sorted(expected_tracked - manifest_tracked_set)
    extra_in_manifest = sorted(manifest_tracked_set - expected_tracked)
    assert not missing_from_manifest, (
        f"Git-tracked checkpoints missing from manifest: {missing_from_manifest[:10]}"
    )
    assert not extra_in_manifest, (
        f"Manifest git_tracked entries outside inclusion policy: {extra_in_manifest[:10]}"
    )


def test_release_assets_match_provenance_workflow_and_sha256sums() -> None:
    """Verify all 7 release_asset entries and tracked release zips match provenance/SHA256SUMS."""
    manifest = _load_manifest()
    all_by_path = {entry["path"]: entry for entry in manifest["checkpoints"]}
    release_by_path = {
        entry["path"]: entry
        for entry in manifest["checkpoints"]
        if entry["storage_class"] == "release_asset"
    }
    assert len(release_by_path) == 7

    prov = json.loads(MODEL_PROVENANCE_PATH.read_text(encoding="utf-8"))
    wf_cfg = yaml.safe_load(WORKFLOW_YAML_PATH.read_text(encoding="utf-8"))

    # 1. Cross-check 3 zip archives against MODEL_PROVENANCE.json and config/workflow.yaml
    archive_pairs = (
        ("track1_physics_trunk", "track1_physics_zip", "track1_physics_sha256", "git_tracked"),
        ("base_assembly", "base_assembly_zip", "base_assembly_sha256", "release_asset"),
        ("submission", "submission_zip", "submission_sha256", "git_tracked"),
    )
    for prov_key, wf_path_key, wf_sha_key, expected_storage in archive_pairs:
        p_rec = prov["pipeline_archives"][prov_key]
        rel = p_rec["path"]
        assert wf_cfg["anchors"][wf_path_key] == rel
        assert wf_cfg["anchors"][wf_sha_key] == p_rec["sha256"]
        assert rel in all_by_path, f"Archive missing from manifest: {rel}"
        assert all_by_path[rel]["storage_class"] == expected_storage
        assert all_by_path[rel]["sha256"] == p_rec["sha256"]
        assert all_by_path[rel]["bytes"] == p_rec["bytes"]

    # 2. Cross-check 6 cofold chunk tarballs against MODEL_PROVENANCE.json and SHA256SUMS.txt
    prov_tarballs = prov["colab_execution_provenance"]["stage2_chunks_tarballs"]
    assert len(prov_tarballs) == 6
    sums_map: dict[str, str] = {}
    for line in COFOLD_SHA256SUMS_PATH.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            sums_map[f"results/cofold_chunks/{parts[1]}"] = parts[0]

    assert len(sums_map) == 24  # 6 chunk tarballs + 18 tracked chunk JSON manifests
    for rel, meta in prov_tarballs.items():
        assert rel in release_by_path
        assert release_by_path[rel]["sha256"] == meta["sha256"]
        assert release_by_path[rel]["bytes"] == meta["bytes"]
        assert sums_map.get(rel) == meta["sha256"]

    # 3. Verify all 18 git-tracked JSON manifests pinned in results/cofold_chunks/SHA256SUMS.txt
    tracked_json_entries = [
        (rel, sha) for rel, sha in sums_map.items() if not rel.endswith(".tar.gz")
    ]
    assert len(tracked_json_entries) == 18
    for rel, expected_sha in tracked_json_entries:
        fpath = REPO_ROOT / rel
        assert fpath.is_file(), f"Missing SHA256SUMS tracked file: {rel}"
        assert _sha256_file(fpath) == expected_sha, f"SHA256SUMS mismatch for {rel}"


def test_build_checkpoint_manifest_cli_check_passes() -> None:
    """Run scripts/build_checkpoint_manifest.py --check and assert exit code 0."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_checkpoint_manifest.py"), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Manifest --check failed:\n{proc.stderr}\n{proc.stdout}"
    assert "Checkpoint manifest check PASSED" in proc.stdout


def test_replay_readiness_and_gitignore_leak_guard() -> None:
    """Assert every mode=replay static Snakemake input is tracked in git and not gitignored."""
    manifest = _load_manifest()
    release_asset_paths = {
        e["path"] for e in manifest["checkpoints"] if e["storage_class"] == "release_asset"
    }
    wf_cfg = yaml.safe_load(WORKFLOW_YAML_PATH.read_text(encoding="utf-8"))
    anchors = wf_cfg["anchors"]

    # Collect outputs produced by replay-active rules (outside `if MODE == "full_gpu":` blocks)
    # and static inputs required by those replay-active rules.
    replay_inputs: set[str] = set()
    replay_outputs: set[str] = set()

    smk_paths = [
        REPO_ROOT / "workflow" / "Snakefile",
        *sorted((REPO_ROOT / "workflow" / "rules").glob("*.smk")),
    ]
    quoted_path_re = re.compile(r'"((?:data|results|config|logs)/[^"{}]*)"')
    anchor_ref_re = re.compile(r'config\["anchors"\]\["([a-zA-Z0-9_]+)"\]')

    for smk_path in smk_paths:
        lines = smk_path.read_text(encoding="utf-8").splitlines()
        in_full_gpu_block = False
        section: str | None = None
        for line in lines:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" "))
            if stripped.startswith('if MODE == "full_gpu":') or stripped.startswith(
                "if MODE == 'full_gpu':"
            ):
                in_full_gpu_block = True
                section = None
                continue
            if in_full_gpu_block and stripped and indent == 0 and not stripped.startswith("#"):
                in_full_gpu_block = False
            if in_full_gpu_block:
                continue

            if stripped.startswith("rule "):
                section = None
                continue
            if stripped == "input:":
                section = "input"
                continue
            if stripped == "output:":
                section = "output"
                continue
            if stripped.endswith(":") and indent <= 4 and not stripped.startswith(("#", '"', "'")):
                section = None
                continue

            if section not in ("input", "output"):
                continue

            target_set = replay_inputs if section == "input" else replay_outputs
            for m in quoted_path_re.finditer(line):
                target_set.add(m.group(1))
            for m in anchor_ref_re.finditer(line):
                key = m.group(1)
                if key in anchors:
                    target_set.add(str(anchors[key]))
            if "data/manifests/{dataset}.lock" in line:
                for ds in ("openbind1_inputs", "flavivirus_homolog_holo", "zikv_ccd"):
                    target_set.add(f"data/manifests/{ds}.lock")
            if "ob1_stage2_chunk{chunk_id}_raw_cofold_outputs.tar.gz" in line:
                for idx in range(6):
                    target_set.add(
                        f"results/cofold_chunks/ob1_stage2_chunk{idx:02d}_analysis/"
                        f"ob1_stage2_chunk{idx:02d}_raw_cofold_outputs.tar.gz"
                    )

    static_replay_inputs = sorted(
        p
        for p in replay_inputs
        if p not in replay_outputs and p not in release_asset_paths and not p.startswith("logs/")
    )
    assert len(static_replay_inputs) >= 15, (
        f"Expected >= 15 static replay inputs parsed, got {len(static_replay_inputs)}"
    )

    tracked_set = set(_git_ls_files())
    missing_disk = [p for p in static_replay_inputs if not (REPO_ROOT / p).is_file()]
    untracked = [p for p in static_replay_inputs if p not in tracked_set]
    ignored = sorted(_git_check_ignored(static_replay_inputs))

    assert not missing_disk, f"mode=replay inputs missing on disk: {missing_disk}"
    assert not untracked, f"mode=replay inputs NOT tracked in git: {untracked}"
    assert not ignored, f"mode=replay inputs matched by .gitignore: {ignored}"

    # Explicit guard against aligned_s1_ligands/ .gitignore regression (187 SDFs must be tracked)
    aligned_sdfs = sorted(_git_ls_files("data/holo_library/aligned_s1_ligands"))
    assert len(aligned_sdfs) == 187, (
        f"Expected 187 git-tracked aligned_s1_ligands/*.sdf files, found {len(aligned_sdfs)}"
    )
    assert not _git_check_ignored(aligned_sdfs)


def test_stage_01_to_10_structural_and_naming_uniformity() -> None:
    """Assert 1-to-1 correspondence between workflow/rules/01..10_*.smk and stages/01..10_*."""
    smk_stems = sorted(p.stem for p in (REPO_ROOT / "workflow" / "rules").glob("*.smk"))
    stage_dirs = sorted(
        p.name
        for p in (REPO_ROOT / "stages").iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    assert len(smk_stems) == 10
    assert smk_stems == stage_dirs, (
        f"Stage directory mismatch vs workflow/rules/*.smk:\n"
        f"  rules:  {smk_stems}\n"
        f"  stages: {stage_dirs}"
    )
    for idx, name in enumerate(stage_dirs, start=1):
        assert name.startswith(f"{idx:02d}_"), f"Unexpected stage numbering: {name}"
        readme = REPO_ROOT / "stages" / name / "README.md"
        assert readme.is_file() and readme.stat().st_size > 0, f"Missing stage README: {readme}"

    # Verify zero stale legacy stage names in workflow/, config/, stages/, and root docs.
    scan_paths: list[Path] = []
    for rel in _git_ls_files("workflow", "config", "stages"):
        p = REPO_ROOT / rel
        if p.is_file() and p.suffix not in BINARY_SKIP_SUFFIXES:
            scan_paths.append(p)
    for root_doc in ("README.md", "WALKTHROUGH.md", "CHECKPOINTS.md"):
        p = REPO_ROOT / root_doc
        if p.is_file():
            scan_paths.append(p)

    hits: list[str] = []
    for path in scan_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        for tok in LEGACY_STAGE_TOKENS:
            if tok in text:
                hits.append(f"{path.relative_to(REPO_ROOT)}: {tok}")
    assert not hits, "Found stale legacy stage naming:\n" + "\n".join(hits)


def test_zero_private_paths_legacy_workspace_prefix_and_stale_filenames() -> None:
    """Assert zero private paths, zero non-immutable legacy prefixes, and zero stale names."""
    scan_files = sorted(
        set(_git_ls_files())
        | {p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tests").rglob("*.py")}
    )
    private_hits: list[str] = []
    legacy_prefix_hits: list[str] = []
    stale_name_hits: list[str] = []

    for rel in scan_files:
        fpath = REPO_ROOT / rel
        if not fpath.is_file() or fpath.suffix.lower() in BINARY_SKIP_SUFFIXES:
            continue
        text = fpath.read_text(encoding="utf-8", errors="replace")

        for tok in PRIVATE_PATH_TOKENS:
            if tok in text:
                private_hits.append(f"{rel}: {tok}")

        if (
            rel.startswith(("data/", "results/", "scripts/", "src/", "workflow/", "tests/"))
            and not rel.startswith("results/cofold_chunks/ob1_stage2_chunk0")
            and LEGACY_ANALYSIS_TOKEN in text
        ):
            legacy_prefix_hits.append(rel)

        if rel.startswith(("src/", "scripts/", "workflow/", "tests/")):
            for tok in STALE_PRERENAME_FILENAMES:
                if tok in text:
                    stale_name_hits.append(f"{rel}: {tok}")

    assert not private_hits, "Private path leaks detected:\n" + "\n".join(private_hits)
    assert not legacy_prefix_hits, (
        "Legacy private workspace prefix detected outside immutable cofold chunks:\n"
        + "\n".join(legacy_prefix_hits)
    )
    assert not stale_name_hits, (
        "Stale pre-rename checkpoint filenames detected in code/workflow/tests:\n"
        + "\n".join(stale_name_hits)
    )


def test_markdown_local_relative_link_integrity() -> None:
    """Scan all Markdown files in the repository and assert zero broken local relative links."""
    md_files: set[Path] = set()
    for rel in _git_ls_files():
        if rel.endswith(".md"):
            p = REPO_ROOT / rel
            if p.is_file():
                md_files.add(p)
    # Also pick up newly added navigation docs even before git-add.
    for candidate in (
        REPO_ROOT / "CHECKPOINTS.md",
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "results" / "README.md",
    ):
        if candidate.is_file():
            md_files.add(candidate)

    required_docs = {
        REPO_ROOT / "README.md",
        REPO_ROOT / "WALKTHROUGH.md",
        REPO_ROOT / "containers" / "README.md",
        REPO_ROOT / "results" / "SUBMISSION_CERTIFICATION.md",
    }
    assert required_docs.issubset(md_files)
    assert sum(1 for p in md_files if p.parent.parent == REPO_ROOT / "stages") == 10

    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    inline_code_re = re.compile(r"`[^`]*`")
    broken: list[str] = []

    for md_path in sorted(md_files):
        in_fence = False
        for lineno, raw_line in enumerate(
            md_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            stripped = raw_line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            cleaned_line = inline_code_re.sub("", raw_line)
            for match in link_re.finditer(cleaned_line):
                raw_target = match.group(1).strip()
                # Strip optional Markdown link title: (path "title")
                target = raw_target.split()[0].strip("<>") if raw_target else ""
                if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_target = target.split("#", 1)[0]
                if not rel_target:
                    continue
                resolved = (md_path.parent / rel_target).resolve()
                if not resolved.exists():
                    broken.append(f"{md_path.relative_to(REPO_ROOT)}:{lineno} -> {target}")

    assert not broken, "Broken local relative Markdown links found:\n" + "\n".join(broken)


def test_tracked_checkpoint_schema_contracts() -> None:
    """Validate required columns, keys, and row counts across canonical Stage 01-10 checkpoints."""
    # Stage 02: All 15 crystallographic processed Parquet tables exist and are non-empty,
    # alongside the 11 Stage-10 post-mortem Parquet tables (26 total under data/processed/).
    all_parquets = sorted((REPO_ROOT / "data" / "processed").glob("*.parquet"))
    stage02_parquets = [p for p in all_parquets if not p.name.startswith("postmortem_")]
    postmortem_parquets = [p for p in all_parquets if p.name.startswith("postmortem_")]
    assert len(stage02_parquets) == 15
    assert len(postmortem_parquets) == 11
    for pq_path in all_parquets:
        df_pq = pl.read_parquet(pq_path)
        assert len(df_pq) > 0, f"Empty processed parquet: {pq_path.name}"

    stats = json.loads(
        (REPO_ROOT / "results" / "audit" / "crystallographic_stats.json").read_text(
            encoding="utf-8"
        )
    )
    assert {"schema_version", "reference_frame_7h2o", "dataset_curation_funnel"}.issubset(stats)

    channels = json.loads(
        (
            REPO_ROOT / "results" / "molstar" / "channels" / "solvent_channels_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert channels["pdb_id"] == "7H2O"
    assert channels["critical_bulk_percolation_diameter_a"] == 11.3
    assert channels["critical_pocket_access_diameter_a"] == 7.1

    # Stage 03: mmCIF catalog, S1 holo catalog + 187 SDFs, 154 rank table, trimmed80 wall.
    mmcif_cat = pl.read_csv(REPO_ROOT / "data/holo_library/mmcif_categorized/CATALOG.csv")
    assert len(mmcif_cat) == 243
    assert {"pdb_id", "category", "ns2b_state", "space_group"}.issubset(mmcif_cat.columns)

    s1_csv = pl.read_csv(REPO_ROOT / "data/holo_library/s1_holo_catalog.csv")
    s1_json = json.loads(
        (REPO_ROOT / "data/holo_library/s1_holo_catalog.json").read_text(encoding="utf-8")
    )
    assert len(s1_csv) == 187
    assert len(s1_json["entries"]) == 187
    assert {"entry_id", "pdb_id", "comp_id", "canonical_smiles", "sdf_path", "sdf_sha256"}.issubset(
        s1_csv.columns
    )
    sdf_stems = {p.stem for p in (REPO_ROOT / "data/holo_library/aligned_s1_ligands").glob("*.sdf")}
    assert len(sdf_stems) == 187
    assert sdf_stems == set(s1_csv["entry_id"].to_list())

    rank154 = pl.read_csv(REPO_ROOT / "data/holo_library/p4322_154_lddt_lp_rank.csv")
    assert len(rank154) == 154
    assert {"rank", "pdb_id", "quadrant", "loo_lddt_lp", "tyr161_state", "asp129_rotamer"}.issubset(
        rank154.columns
    )
    assert rank154["pdb_id"].n_unique() == 154

    wall80 = gemmi.read_structure(
        str(REPO_ROOT / "data/holo_library/p4322_symmetry_wall_trimmed80.pdb")
    )
    assert sum(1 for c in wall80[0] for r in c for _ in r) == 80

    # Stage 04: Triage, starting map, compatibility, receptor mapping, ligand prep.
    triage_csv = pl.read_csv(REPO_ROOT / "data/triage/blind400_triage.csv")
    triage_json = json.loads(
        (REPO_ROOT / "data/triage/blind400_triage.json").read_text(encoding="utf-8")
    )
    assert len(triage_csv) == 400
    assert len(triage_json["ligands"]) == 400
    assert {"molecule_name", "smiles", "tier_v2", "mcs_s1_cov", "tan_s1"}.issubset(
        triage_csv.columns
    )

    smap = pl.read_csv(REPO_ROOT / "data/triage/blind400_starting_structure_map.csv")
    assert len(smap) == 400
    assert {"molecule_name", "unlocked_for_stage2", "assigned_primary_receptor"}.issubset(
        smap.columns
    )
    n_unlocked = int(smap["unlocked_for_stage2"].cast(pl.Boolean).sum())
    assert n_unlocked == 278 and (400 - n_unlocked) == 122

    assert len(pl.read_csv(REPO_ROOT / "data/holo_library/receptor_mapping_per_target.csv")) == 1704
    assert len(pl.read_csv(REPO_ROOT / "data/triage/bench142_compatibility.csv")) == 284
    assert len(pl.read_csv(REPO_ROOT / "data/triage/compatibility_pair_telemetry.csv.gz")) == 6185
    lig_tel = pl.read_csv(REPO_ROOT / "data/triage/ligand_prep_telemetry.csv")
    assert len(lig_tel) == 542
    assert set(lig_tel["dataset"].unique().to_list()) == {"blind400", "bench142"}

    # Stage 05: Waters, MSCS hotspots, protomers, tautomers.
    waters = json.loads(
        (REPO_ROOT / "data/holo_library/water_manifest_154.json").read_text(encoding="utf-8")
    )
    assert len(waters["receptors"]) == 154

    mscs = json.loads(
        (REPO_ROOT / "data/holo_library/zicpro_mscs_hotspots.json").read_text(encoding="utf-8")
    )
    assert len(mscs["molecules"]) == 131
    assert len(mscs["acceptors"]) == 131
    assert len(mscs["hydrophobes"]) == 262

    prot = json.loads(
        (REPO_ROOT / "data/triage/protomer_pairs_175.json").read_text(encoding="utf-8")
    )
    assert prot["n_targets"] == len(prot["protomer_pairs"]) == 175

    taut = json.loads(
        (REPO_ROOT / "data/triage/ring_nh_tautomers_blind400.json").read_text(encoding="utf-8")
    )
    assert taut["n_blind400_scanned"] == 400
    assert taut["n_ph48_asymmetric_targets"] == 82
    assert taut["n_deprot_state_asymmetric_targets"] == 3

    # Stage 07, 08, 10: A5 merges, submission telemetry, Stage-10 audits.
    a5 = json.loads(
        (REPO_ROOT / "results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert a5["summary"]["n_flagged"] == len(a5["entries"]) == 114
    assert a5["summary"]["n_all_hygiene_pass"] == 81

    base_tel = json.loads(
        (REPO_ROOT / "results/releases/base_assembly.telemetry.json").read_text(encoding="utf-8")
    )
    assert base_tel["summary"]["n_targets"] == 400
    assert base_tel["sha256"] == "2eeebd3e9144550c325564008370b1c067013c27962b3028dacce31f55ce3dd4"

    sub = json.loads(
        (REPO_ROOT / "results/releases/submission.telemetry.json").read_text(encoding="utf-8")
    )
    assert len(sub["per_target"]) == 400
    assert sub["final_zip_audit"]["all_pass"] is True

    stage0 = json.loads(
        (REPO_ROOT / "results/audit/stage0_verdict.json").read_text(encoding="utf-8")
    )
    assert {"schema_version", "gate_id", "verdict", "archive_checks"}.issubset(stage0)

    pp_sum = json.loads(
        (REPO_ROOT / "results/audit/pocket_prior_summary.json").read_text(encoding="utf-8")
    )
    assert {"schema_version", "n_holo_training_examples", "blind400_summary"}.issubset(pp_sum)
    assert len(pl.read_parquet(REPO_ROOT / "results/audit/blind400_pocket_prior.parquet")) == 400

    b142_rep = json.loads(
        (REPO_ROOT / "results/audit/bench142_gnina_oof_report.json").read_text(encoding="utf-8")
    )
    assert b142_rep["strictly_diagnostic_not_candidate_poses"] is True
    assert b142_rep["leaderboard_file_accessed"] == 0
    assert b142_rep["n_targets"] == 142

    rt_man = json.loads(
        (REPO_ROOT / "results/audit/blind400_prospective_risk_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert rt_man["strictly_diagnostic_not_candidate_poses"] is True
    assert rt_man["leaderboard_file_accessed"] == 0
    assert rt_man["overall"]["n"] == 400
    rt_csv = REPO_ROOT / "results/audit/blind400_prospective_risk_triage.csv"
    assert len(pl.read_csv(rt_csv)) == 400
    assert _sha256_file(rt_csv) == rt_man["preregistered_csv_sha256"]

    pm_sum = json.loads(
        (REPO_ROOT / "results/audit/postmortem_summary.json").read_text(encoding="utf-8")
    )
    assert pm_sum["scorer_parity"]["parity_verified"] is True
    assert pm_sum["scorer_parity"]["binary_counts"]["pass_official"]["local"] == 290
    assert len(pl.read_parquet(REPO_ROOT / "data/processed/postmortem_per_target.parquet")) == 400
    assert (
        len(pl.read_parquet(REPO_ROOT / "data/processed/postmortem_unblinded_crystals.parquet"))
        == 400
    )
    assert len(pl.read_parquet(REPO_ROOT / "data/processed/postmortem_leaderboard.parquet")) == 56
    assert (
        len(pl.read_parquet(REPO_ROOT / "data/processed/postmortem_physics_vs_cofold.parquet"))
        == 400
    )
    assert pm_sum["physics_vs_cofold_counterfactual"]["headline"]["all_400"]["s5_hits"] == 268
    assert pm_sum["physics_vs_cofold_counterfactual"]["headline"]["all_400"]["delta_hits"] == 22
    assert (
        pm_sum["physics_vs_cofold_counterfactual"]["leaderboard_and_split_generalization"][
            "s5_rank_all_56"
        ]
        == 25
    )
    assert (
        pm_sum["physics_vs_cofold_counterfactual"]["leaderboard_and_split_generalization"][
            "oracle_rank_all_56"
        ]
        == 8
    )
    s5_pb = json.loads(
        (REPO_ROOT / "results/audit/track1_physics_trunk_posebusters.json").read_text(
            encoding="utf-8"
        )
    )
    assert s5_pb["n_total"] == 400 and s5_pb["n_pb27_pass"] == 400 and s5_pb["n_pb27_fail"] == 0
    assert s5_pb["archive_sha256"] == _sha256_file(
        REPO_ROOT / "results/releases/track1_physics_trunk.zip"
    )


def test_colab_notebooks_free_of_pii_and_legacy_paths() -> None:
    """Assert all tracked *.ipynb files are clean nbformat v4 notebooks with zero PII tokens."""
    ipynb_files = sorted(rel for rel in _git_ls_files() if rel.endswith(".ipynb"))
    assert ipynb_files, "Expected at least one git-tracked Jupyter notebook (*.ipynb)"

    token_hits: list[str] = []
    dirty_cells: list[str] = []

    for rel in ipynb_files:
        nb_path = REPO_ROOT / rel
        assert nb_path.is_file(), f"Missing tracked notebook on disk: {rel}"
        raw_text = nb_path.read_text(encoding="utf-8")
        for tok in COLAB_FORBIDDEN_TOKENS:
            if tok in raw_text:
                token_hits.append(f"{rel}: {tok}")

        nb_data = json.loads(raw_text)
        assert isinstance(nb_data, dict) and nb_data.get("nbformat") == 4, (
            f"{rel}: expected valid nbformat v4 JSON"
        )
        legacy_pathlib_re = re.compile(r"""["']scripts["']\s*/\s*["']v2["']""")
        for idx, cell in enumerate(nb_data.get("cells", [])):
            cell_src = "".join(cell.get("source", []))
            if legacy_pathlib_re.search(cell_src):
                token_hits.append(f'{rel}: cell[{idx}] legacy "scripts" / "v2" path')
            if cell.get("cell_type") == "code":
                if cell.get("outputs"):
                    dirty_cells.append(f"{rel}: cell[{idx}] has non-empty outputs")
                if cell.get("execution_count") is not None:
                    dirty_cells.append(f"{rel}: cell[{idx}] has non-null execution_count")

    assert not token_hits, "Forbidden Colab PII / legacy tokens in *.ipynb:\n" + "\n".join(
        token_hits
    )
    assert not dirty_cells, "Unstripped notebook execution state in *.ipynb:\n" + "\n".join(
        dirty_cells
    )


def test_reuse_spdx_headers_and_citation_version_lockstep() -> None:
    """Verify LICENSES/, REUSE.toml, CITATION.cff version lockstep, and Python SPDX headers."""
    for license_name in ("Apache-2.0.txt", "CC-BY-4.0.txt", "CC0-1.0.txt"):
        lic_path = REPO_ROOT / "LICENSES" / license_name
        assert lic_path.is_file() and lic_path.stat().st_size > 1000, (
            f"Missing or truncated SPDX license text: {lic_path.relative_to(REPO_ROOT)}"
        )

    reuse_path = REPO_ROOT / "REUSE.toml"
    assert reuse_path.is_file(), "Missing REUSE.toml"
    reuse_cfg = tomllib.loads(reuse_path.read_text(encoding="utf-8"))
    assert reuse_cfg.get("version") == 1

    citation = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cit_ver = str(citation["version"])
    pyproj_ver = str(pyproject["project"]["version"])
    pkg_ver = str(openbind1_pkg.__version__)
    assert cit_ver == pyproj_ver == pkg_ver, (
        f"Version mismatch: CITATION.cff={cit_ver!r}, "
        f"pyproject.toml={pyproj_ver!r}, __version__={pkg_ver!r}"
    )

    py_files = sorted(
        rel for rel in _git_ls_files("src", "scripts", "tests") if rel.endswith(".py")
    )
    assert py_files, "Expected git-tracked Python files under src/, scripts/, tests/"
    missing_spdx: list[str] = []
    for rel in py_files:
        head = "\n".join(
            (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines()[:10]
        )
        if SPDX_LICENSE_TAG not in head:
            missing_spdx.append(rel)

    assert not missing_spdx, (
        f"Python files missing inline {SPDX_LICENSE_TAG} header:\n" + "\n".join(missing_spdx)
    )
