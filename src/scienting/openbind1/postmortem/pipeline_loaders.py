# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Cryptographic anchor verification and auxiliary telemetry/metadata loaders for post-mortem."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from scienting.openbind1.postmortem.types import (
    EXPECTED_TRACK1_PHYSICS_SHA256,
    PostmortemConfig,
    PostmortemError,
)

_COFOLD_REC_FLOATS: tuple[str, ...] = (
    "consensus_score",
    "core_score",
    "cross_engine_score",
    "selected_lig_iptm",
    "selected_cal_conf",
    "winner_frac_prot_agree_15A",
    "winner_frac_of3_agree_15A",
)
_COFOLD_DIAG_FLOATS: tuple[str, ...] = ("d_medoid_prot_of3_A", "prot_intra_disp_A")


def sha256_file(path: Path) -> str:
    """Compute streaming hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unblinded_corpus_digest(unblinded_dir: Path) -> tuple[int, str]:
    """Compute deterministic count and SHA-256 manifest digest over sorted unblinded PDBs."""
    pdb_paths = sorted(unblinded_dir.glob("*.pdb"))
    if not pdb_paths:
        raise PostmortemError(f"No PDB files found in unblinded directory: {unblinded_dir}")
    h = hashlib.sha256()
    for p in pdb_paths:
        h.update(f"{p.name}\t{sha256_file(p)}\n".encode())
    return len(pdb_paths), h.hexdigest()


def verify_cryptographic_anchors(
    config: PostmortemConfig, sub_tel: dict[str, Any], risk_man: dict[str, Any]
) -> dict[str, str]:
    """Verify frozen archive, risk-triage CSV, PB-27 ledger, and unblinded corpus SHA-256s."""
    sub_sha, exp_sub = sha256_file(config.submission_zip), str(sub_tel.get("sha256", ""))
    if sub_sha != exp_sub:
        raise PostmortemError(f"submission.zip SHA-256 mismatch: {sub_sha} != {exp_sub}")
    risk_sha = sha256_file(config.risk_triage_csv)
    exp_risk = str(risk_man.get("preregistered_csv_sha256", ""))
    if risk_sha != exp_risk:
        raise PostmortemError(f"risk_triage_csv SHA-256 mismatch: {risk_sha} != {exp_risk}")
    exp_risk_sub = str(risk_man.get("submission_zip_sha256", ""))
    if exp_risk_sub != sub_sha:
        raise PostmortemError(
            f"risk_manifest submission_zip_sha256 mismatch: {exp_risk_sub} != {sub_sha}"
        )
    t1_sha = sha256_file(config.track1_physics_zip)
    if t1_sha != EXPECTED_TRACK1_PHYSICS_SHA256:
        raise PostmortemError(f"track1_physics_trunk.zip SHA-256 mismatch: {t1_sha}")
    if not config.track1_physics_pb27_json.is_file():
        raise PostmortemError(f"Missing S5 PB-27 ledger: {config.track1_physics_pb27_json}")
    t1_pb_doc = json.loads(config.track1_physics_pb27_json.read_text(encoding="utf-8"))
    if str(t1_pb_doc.get("archive_sha256", "")) != t1_sha:
        raise PostmortemError("S5 PB-27 ledger archive_sha256 does not match track1_physics_zip")
    n_crys, crys_corpus_sha = unblinded_corpus_digest(config.unblinded_dir)
    return {
        "submission_zip_sha256": sub_sha,
        "track1_physics_zip_sha256": t1_sha,
        "track1_physics_pb27_json_sha256": sha256_file(config.track1_physics_pb27_json),
        "risk_triage_csv_sha256": risk_sha,
        "leaderboard_csv_sha256": sha256_file(config.leaderboard_csv),
        "unblinded_crystals_count": str(n_crys),
        "unblinded_crystals_corpus_sha256": crys_corpus_sha,
    }


def _opt_float(mapping: dict[str, Any], key: str) -> float | None:
    """Return ``float(mapping[key])`` when present and non-null, else ``None``."""
    val = mapping.get(key)
    return float(val) if val is not None else None


def extract_telemetry_df(sub_tel: dict[str, Any]) -> pl.DataFrame:
    """Flatten ``submission.telemetry.json`` per-target and surgical patch records into Polars."""
    patches: dict[str, dict[str, Any]] = dict(sub_tel.get("surgical_patches") or {})
    rows: list[dict[str, Any]] = []
    for rec in sub_tel["per_target"]:
        tid, diag, verify = str(rec["target_id"]), rec.get("diag") or {}, rec.get("verify") or {}
        patch, sel_rank, sel_engine = (
            patches.get(tid),
            rec.get("selected_rank"),
            str(rec.get("selected_engine", "")),
        )
        is_cofold = sel_engine != "track1_physics"
        rows.append(
            {
                "target_id": tid,
                "unlocked": bool(rec.get("unlocked", False)),
                "selected_engine": sel_engine,
                "selected_rank": int(sel_rank) if (is_cofold and sel_rank is not None) else None,
                "receptor_id": str(rec.get("receptor_id", "")),
                "predicted_quadrant": str(rec.get("predicted_quadrant", "")),
                **{k: (_opt_float(rec, k) if is_cofold else None) for k in _COFOLD_REC_FLOATS},
                **{k: (_opt_float(diag, k) if is_cofold else None) for k in _COFOLD_DIAG_FLOATS},
                "a5_loaded": bool(rec.get("a5_loaded", False)),
                "chiral_rebuilt_winner": bool(rec.get("chiral_rebuilt_winner", False)),
                "n_poses_chiral_rebuilt": int(rec.get("n_poses_chiral_rebuilt", 0)),
                "pass_pb27": bool(verify.get("pb_pass", False)),
                "was_surgically_patched": patch is not None,
                "surgical_patch_rule": str(patch["rule"]) if patch is not None else "none",
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def load_auxiliary_metadata(config: PostmortemConfig) -> pl.DataFrame:
    """Join Blind-400 triage, physicochemical, prep, protomer, tautomer, and A5 metadata."""
    triage_df = pl.read_csv(config.blind_triage_csv).select(
        [pl.col("molecule_name").alias("target_id"), "tier_v2", "murcko_scaffold"]
    )
    phys_df = pl.read_parquet(config.blind_physicochem_parquet).select(
        [
            pl.col("molecule_name").alias("target_id"),
            "heavy_atoms",
            "molecular_weight_da",
            "clogp",
            "tpsa_a2",
            "rotatable_bonds",
            "qed",
            "formal_charge_input",
            "formal_charge_ph48",
            "charge_changed_at_ph48",
            "defined_stereo_centers",
            "undefined_stereo_centers",
        ]
    )
    prep_df = (
        pl.read_csv(config.ligand_prep_csv)
        .filter(pl.col("dataset") == "blind400")
        .select(
            [
                pl.col("ligand_id").alias("target_id"),
                "is_fragment",
                "needs_dual_protomer_tracking",
            ]
        )
    )
    prior_df = pl.read_parquet(config.pocket_prior_parquet).select(
        [
            pl.col("molecule_name").alias("target_id"),
            pl.col("modal_quadrant").alias("prior_modal_quadrant"),
            "p_compact_t",
            "p_expanded_t",
            "p_compact_gminus",
            "p_expanded_gminus",
            "p_tyr161_expanded",
            "p_asp129_gminus",
            "shannon_entropy_bits",
            "effective_neighbor_count",
            "nearest_holo_entry_id",
        ]
    )
    prot_json = json.loads(config.protomer_pairs_json.read_text(encoding="utf-8"))
    prot_ids = set(prot_json.get("protomer_pairs", {}).keys())
    taut_json = json.loads(config.ring_nh_tautomers_json.read_text(encoding="utf-8"))
    taut_ids = set(taut_json.get("targets", {}).keys()) | set(
        taut_json.get("deprot_protomer_state_targets", {}).keys()
    )
    a5_json = json.loads(config.a5_manifest_json.read_text(encoding="utf-8"))
    a5_ids = set(a5_json.get("by_molecule", {}).keys())
    flags_df = triage_df.select("target_id").with_columns(
        pl.col("target_id").is_in(list(prot_ids)).alias("in_protomer_pairs_175"),
        pl.col("target_id").is_in(list(taut_ids)).alias("has_ring_nh_tautomer"),
        pl.col("target_id").is_in(list(a5_ids)).alias("is_a5_merge_candidate"),
    )
    return (
        triage_df.join(phys_df, on="target_id", how="inner")
        .join(prep_df, on="target_id", how="inner")
        .join(prior_df, on="target_id", how="inner")
        .join(flags_df, on="target_id", how="inner")
    )
