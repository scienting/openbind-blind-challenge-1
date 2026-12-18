# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Exact before/after post-mortem audit of the Stage-08 +7 surgical hygiene refinements."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from scienting.openbind1.postmortem.counterfactual_summary import mcnemar_exact_p
from scienting.openbind1.postmortem.evaluator import evaluate_target_complex
from scienting.openbind1.postmortem.types import (
    EXPECTED_BASE_ASSEMBLY_SHA256,
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    PostmortemError,
)
from scienting.openbind1.structure_analysis import alignment as sa_align


def _sha256_file(path: Path) -> str:
    """Return streaming lowercase hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_and_verify_base_telemetry(
    base_tel_json: Path,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Verify ``base_assembly.telemetry.json`` SHA-256 and 400/400 PB-27 certification."""
    if not base_tel_json.is_file():
        raise PostmortemError(f"Missing base_assembly telemetry JSON: {base_tel_json}")
    doc = json.loads(base_tel_json.read_text(encoding="utf-8"))
    if str(doc.get("sha256", "")) != EXPECTED_BASE_ASSEMBLY_SHA256:
        raise PostmortemError("base_assembly.telemetry.json sha256 does not match pinned archive")
    audit = doc.get("final_zip_audit") or {}
    if not (audit.get("all_pass") is True and int(audit.get("n_pb27_pass", 0)) == 400):
        raise PostmortemError("base_assembly.telemetry.json does not certify 400/400 PB-27 pass")
    by_tid = {str(r["target_id"]): r for r in doc.get("per_target", [])}
    if len(by_tid) != 400:
        raise PostmortemError(f"Expected 400 base telemetry records, got {len(by_tid)}")
    return by_tid, _sha256_file(base_tel_json)


def evaluate_surgical_patches_before_after(
    *,
    base_assembly_zip: Path | None,
    base_assembly_telemetry_json: Path,
    submission_zip: Path,
    sub_tel: Mapping[str, Any],
    target_smiles: Mapping[str, str],
    unblinded_dir: Path,
    ref_7h2o_pdb: Path,
    df_per_target: pl.DataFrame,
    require: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any], str, str] | None:
    """Verify ``base_assembly.zip`` and score exact before/after metrics on all 7 targets."""
    if base_assembly_zip is None or not base_assembly_zip.is_file():
        if require:
            raise PostmortemError("base_assembly.zip missing with require_release_assets=True")
        return None
    base_sha = _sha256_file(base_assembly_zip)
    if base_sha != EXPECTED_BASE_ASSEMBLY_SHA256:
        raise PostmortemError(
            f"base_assembly.zip SHA-256 mismatch: {base_sha} != {EXPECTED_BASE_ASSEMBLY_SHA256}"
        )
    base_tel_by_tid, base_tel_sha = _load_and_verify_base_telemetry(base_assembly_telemetry_json)

    patches: dict[str, dict[str, Any]] = dict(sub_tel.get("surgical_patches") or {})
    changed_ids = sorted(patches)
    if len(changed_ids) != 7:
        raise PostmortemError(
            f"Expected exactly 7 surgical_patches targets, got {len(changed_ids)}"
        )

    # Cryptographically verify that all 393 non-patched targets are byte-identical.
    n_byte_identical = 0
    base_pdb_by_tid: dict[str, str] = {}
    with (
        zipfile.ZipFile(base_assembly_zip, "r") as z_base,
        zipfile.ZipFile(submission_zip, "r") as z_sub,
    ):
        for tid in sorted(target_smiles):
            name = f"{tid}.pdb"
            b_raw, s_raw = z_base.read(name), z_sub.read(name)
            if tid in patches:
                base_pdb_by_tid[tid] = b_raw.decode("utf-8", errors="replace")
            else:
                if b_raw != s_raw:
                    raise PostmortemError(
                        f"Non-patched target {tid} differs between base_assembly and submission"
                    )
                n_byte_identical += 1

    ref_7h2o = sa_align.load_reference_7h2o(ref_7h2o_pdb)
    after_by_tid = {
        str(r["target_id"]): r
        for r in df_per_target.filter(pl.col("target_id").is_in(changed_ids)).iter_rows(named=True)
    }

    rows: list[dict[str, Any]] = []
    for tid in changed_ids:
        ref_txt = (unblinded_dir / f"{tid}.pdb").read_text(encoding="utf-8", errors="replace")
        before_rec = evaluate_target_complex(
            target_id=tid,
            smiles=target_smiles[tid],
            ref_pdb_text=ref_txt,
            pred_pdb_text=base_pdb_by_tid[tid],
            ref_7h2o=ref_7h2o,
        )
        after = after_by_tid[tid]
        pmeta = patches[tid]
        bmeta = base_tel_by_tid[tid]
        b_verify = bmeta.get("verify") or {}
        before_pb = bool(b_verify.get("pb_pass", False))
        before_pass = (
            (before_rec.bisy_rmsd_a < OFFICIAL_BISY_MAX_A)
            and (before_rec.lddt_pli > OFFICIAL_LDDT_PLI_MIN)
            and before_pb
        )
        after_pass = bool(after["pass_official"])
        if before_pass and after_pass:
            outcome = "both_pass"
        elif (not before_pass) and after_pass:
            outcome = "patch_rescued"
        elif before_pass and (not after_pass):
            outcome = "patch_regressed"
        else:
            outcome = "both_fail"
        old_eng = str(pmeta.get("old_engine") or bmeta.get("selected_engine") or "")
        old_pol = str(
            pmeta.get("old_policy")
            or pmeta.get("stage4_base_policy")
            or bmeta.get("receptor_policy")
            or ""
        )
        rows.append(
            {
                "target_id": tid,
                "surgical_patch_rule": str(pmeta.get("rule", "")),
                "old_engine": old_eng,
                "new_engine": str(pmeta.get("new_engine", after["selected_engine"])),
                "old_policy": old_pol,
                "new_policy": str(pmeta.get("new_policy", after["receptor_policy"])),
                "ref_crystal": str(pmeta.get("ref_crystal", "")),
                "cry_mcs_rmsd_before_a": (
                    float(pmeta["cry_mcs_rmsd_before_A"])
                    if pmeta.get("cry_mcs_rmsd_before_A") is not None
                    else None
                ),
                "cry_mcs_rmsd_after_a": (
                    float(pmeta["cry_mcs_rmsd_after_A"])
                    if pmeta.get("cry_mcs_rmsd_after_A") is not None
                    else None
                ),
                "before_pb27_pass": before_pb,
                "before_bisy_rmsd_a": before_rec.bisy_rmsd_a,
                "after_bisy_rmsd_a": float(after["bisy_rmsd_a"]),
                "delta_bisy_rmsd_a": round(float(after["bisy_rmsd_a"]) - before_rec.bisy_rmsd_a, 6),
                "before_lddt_pli": before_rec.lddt_pli,
                "after_lddt_pli": float(after["lddt_pli"]),
                "delta_lddt_pli": round(float(after["lddt_pli"]) - before_rec.lddt_pli, 6),
                "before_lddt_lp": before_rec.lddt_lp,
                "after_lddt_lp": float(after["lddt_lp"]),
                "delta_lddt_lp": round(float(after["lddt_lp"]) - before_rec.lddt_lp, 6),
                "before_pass_official": before_pass,
                "after_pass_official": after_pass,
                "patch_outcome": outcome,
                "before_quadrant": before_rec.sub_quadrant,
                "after_quadrant": str(after["sub_quadrant"]),
                "exp_quadrant": str(after["exp_quadrant"]),
            }
        )

    df = pl.DataFrame(rows, infer_schema_length=None).sort("target_id")
    k_before = int(df["before_pass_official"].cast(pl.Int64).sum())
    k_after = int(df["after_pass_official"].cast(pl.Int64).sum())
    n_rescued = int((df["patch_outcome"] == "patch_rescued").cast(pl.Int64).sum())
    n_regressed = int((df["patch_outcome"] == "patch_regressed").cast(pl.Int64).sum())
    n_s10_total = int(df_per_target["pass_official"].cast(pl.Int64).sum())
    n_base_total = n_s10_total - (k_after - k_before)

    by_rule: dict[str, Any] = {}
    for rule in sorted(df["surgical_patch_rule"].unique().to_list()):
        sub = df.filter(pl.col("surgical_patch_rule") == rule)
        kb = int(sub["before_pass_official"].cast(pl.Int64).sum())
        ka = int(sub["after_pass_official"].cast(pl.Int64).sum())
        by_rule[str(rule)] = {
            "n": sub.height,
            "before_hits": kb,
            "after_hits": ka,
            "delta_hits": ka - kb,
            "mean_delta_bisy_a": float(np.mean(sub["delta_bisy_rmsd_a"].to_numpy())),
            "mean_delta_lddt_pli": float(np.mean(sub["delta_lddt_pli"].to_numpy())),
            "mean_delta_lddt_lp": float(np.mean(sub["delta_lddt_lp"].to_numpy())),
        }

    summary = {
        "n_byte_identical_unchanged": n_byte_identical,
        "n_patched_targets": df.height,
        "base_assembly_total_hits_400": n_base_total,
        "submission_total_hits_400": n_s10_total,
        "patched_before_hits": k_before,
        "patched_after_hits": k_after,
        "net_delta_hits": k_after - k_before,
        "n_rescued": n_rescued,
        "n_regressed": n_regressed,
        "mcnemar_exact_p": mcnemar_exact_p(n_rescued, n_regressed),
        "mean_delta_bisy_a": float(np.mean(df["delta_bisy_rmsd_a"].to_numpy())),
        "mean_delta_lddt_pli": float(np.mean(df["delta_lddt_pli"].to_numpy())),
        "mean_delta_lddt_lp": float(np.mean(df["delta_lddt_lp"].to_numpy())),
        "by_rule": by_rule,
        "per_target": [dict(r) for r in df.iter_rows(named=True)],
    }
    return df, summary, base_sha, base_tel_sha
