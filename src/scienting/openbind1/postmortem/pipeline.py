# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""End-to-end OpenBind Blind Challenge 1 post-mortem orchestration and Parquet writer."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from scienting.openbind1.postmortem.calibration import (
    build_confidence_calibration_table,
    build_risk_coverage_table,
    build_stratified_breakdown_table,
    classify_failure_taxonomy,
)
from scienting.openbind1.postmortem.counterfactual import run_physics_vs_cofold_counterfactual
from scienting.openbind1.postmortem.crystals import analyze_all_unblinded_crystals
from scienting.openbind1.postmortem.evaluator import evaluate_all_targets
from scienting.openbind1.postmortem.leaderboard import (
    load_and_analyze_leaderboard,
    verify_local_vs_official_parity,
)
from scienting.openbind1.postmortem.summary import build_postmortem_summary
from scienting.openbind1.postmortem.types import (
    EXPECTED_TRACK1_PHYSICS_SHA256,
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    TRIAGE_BISY_MAX_A,
    TRIAGE_LDDT_PLI_MIN,
    PostmortemConfig,
    PostmortemError,
)


def _sha256_file(path: Path) -> str:
    """Compute streaming hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unblinded_corpus_digest(unblinded_dir: Path) -> tuple[int, str]:
    """Compute deterministic count and SHA-256 manifest digest over sorted unblinded PDBs."""
    pdb_paths = sorted(unblinded_dir.glob("*.pdb"))
    if not pdb_paths:
        raise PostmortemError(f"No PDB files found in unblinded directory: {unblinded_dir}")
    h = hashlib.sha256()
    for p in pdb_paths:
        h.update(f"{p.name}\t{_sha256_file(p)}\n".encode())
    return len(pdb_paths), h.hexdigest()


def _verify_cryptographic_anchors(
    config: PostmortemConfig, sub_tel: dict[str, Any], risk_man: dict[str, Any]
) -> dict[str, str]:
    """Verify frozen archive, risk-triage CSV, PB-27 ledger, and unblinded corpus SHA-256s."""
    sub_sha, exp_sub = _sha256_file(config.submission_zip), str(sub_tel.get("sha256", ""))
    if sub_sha != exp_sub:
        raise PostmortemError(f"submission.zip SHA-256 mismatch: {sub_sha} != {exp_sub}")
    risk_sha = _sha256_file(config.risk_triage_csv)
    exp_risk = str(risk_man.get("preregistered_csv_sha256", ""))
    if risk_sha != exp_risk:
        raise PostmortemError(f"risk_triage_csv SHA-256 mismatch: {risk_sha} != {exp_risk}")
    t1_sha = _sha256_file(config.track1_physics_zip)
    if t1_sha != EXPECTED_TRACK1_PHYSICS_SHA256:
        msg = f"track1_physics_trunk.zip SHA-256 mismatch: {t1_sha}"
        raise PostmortemError(msg)
    if not config.track1_physics_pb27_json.is_file():
        raise PostmortemError(f"Missing S5 PB-27 ledger: {config.track1_physics_pb27_json}")
    t1_pb_doc = json.loads(config.track1_physics_pb27_json.read_text(encoding="utf-8"))
    if str(t1_pb_doc.get("archive_sha256", "")) != t1_sha:
        raise PostmortemError("S5 PB-27 ledger archive_sha256 does not match track1_physics_zip")
    n_crys, crys_corpus_sha = _unblinded_corpus_digest(config.unblinded_dir)
    return {
        "submission_zip_sha256": sub_sha,
        "track1_physics_zip_sha256": t1_sha,
        "track1_physics_pb27_json_sha256": _sha256_file(config.track1_physics_pb27_json),
        "risk_triage_csv_sha256": risk_sha,
        "leaderboard_csv_sha256": _sha256_file(config.leaderboard_csv),
        "unblinded_crystals_count": str(n_crys),
        "unblinded_crystals_corpus_sha256": crys_corpus_sha,
    }


def _opt_float(mapping: dict[str, Any], key: str) -> float | None:
    """Return float(mapping[key]) when present and non-null, else None."""
    val = mapping.get(key)
    return float(val) if val is not None else None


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


def _extract_telemetry_df(sub_tel: dict[str, Any]) -> pl.DataFrame:
    """Flatten submission.telemetry.json per-target and surgical patch records into Polars."""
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
        row: dict[str, Any] = {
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
        rows.append(row)
    return pl.DataFrame(rows)


def _load_auxiliary_metadata(config: PostmortemConfig) -> pl.DataFrame:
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


def _assemble_master_per_target(
    eval_df: pl.DataFrame,
    crys_df: pl.DataFrame,
    tel_df: pl.DataFrame,
    risk_df: pl.DataFrame,
    aux_df: pl.DataFrame,
) -> pl.DataFrame:
    """Join evaluation, crystal, telemetry, pre-registered risk, and chemistry metadata."""
    crys_cols = [
        "target_id",
        "resolution_angstrom",
        "r_free",
        "lig_mean_occupancy",
        "lig_has_altloc",
        "lig_b_ratio",
        "has_modeled_dmso",
        "exp_min_symmate_dist_a",
        "exp_has_symmate_contact_lt_4a",
        "exp_has_symmate_contact_lt_3a",
        "exp_tyr161_oh_shift_a",
        "exp_tyr161_state",
        "exp_asp129_chi1_deg",
        "exp_asp129_rotamer",
        "exp_quadrant",
        "exp_n_bridging_waters_3p5a",
        "exp_subpocket_class",
    ]
    joined = (
        eval_df.join(crys_df.select(crys_cols), on="target_id", how="inner")
        .join(tel_df, on="target_id", how="inner")
        .join(risk_df, on="target_id", how="inner")
        .join(aux_df, on="target_id", how="inner")
    )
    if joined.height != 400:
        msg = f"Expected exactly 400 joined post-mortem targets, got {joined.height}"
        raise PostmortemError(msg)

    pass_bisy_1p5 = pl.col("bisy_rmsd_a") < OFFICIAL_BISY_MAX_A
    pass_bisy_2p0 = pl.col("bisy_rmsd_a") < TRIAGE_BISY_MAX_A
    pass_pli = pl.col("lddt_pli") > OFFICIAL_LDDT_PLI_MIN
    pass_pli_tri = pl.col("lddt_pli") > TRIAGE_LDDT_PLI_MIN
    pass_off = pass_bisy_1p5 & pass_pli & pl.col("pass_pb27")
    pass_tri = pass_bisy_2p0 & pass_pli_tri

    prior_p_exp = (
        pl.when(pl.col("exp_quadrant") == "compact_t")
        .then(pl.col("p_compact_t"))
        .when(pl.col("exp_quadrant") == "expanded_t")
        .then(pl.col("p_expanded_t"))
        .when(pl.col("exp_quadrant") == "compact_g-")
        .then(pl.col("p_compact_gminus"))
        .when(pl.col("exp_quadrant") == "expanded_g-")
        .then(pl.col("p_expanded_gminus"))
        .otherwise(None)
    )
    blindspot = (
        (pl.col("track") == "Track-2")
        & (pl.col("p_ens_loso").fill_null(1.0) <= 0.15)
        & pl.col("GNINA_DISAGREE_FLAG").fill_null(False)
    )
    pi_exprs: list[pl.Expr] = []
    for pfx, obs, pred in (
        ("bisy", "bisy_rmsd_a", "BiSyRMSD"),
        ("pli", "lddt_pli", "lDDT_PLI"),
        ("lp", "lddt_lp", "lDDT_LP"),
    ):
        err = pl.col(obs) - pl.col(f"{pred}_hat")
        lo_c, hi_c = pl.col(f"{pred}_lo90"), pl.col(f"{pred}_hi90")
        pi_exprs.extend(
            [
                err.alias(f"{pfx}_err"),
                err.abs().alias(f"{pfx}_abs_err"),
                ((pl.col(obs) >= lo_c) & (pl.col(obs) <= hi_c)).alias(f"{pfx}_in_pi90"),
                (hi_c - lo_c).alias(f"{pfx}_pi90_width"),
            ]
        )
    enriched = joined.with_columns(
        pass_bisy_1p5.alias("pass_bisy_1p5"),
        pass_bisy_2p0.alias("pass_bisy_2p0"),
        pass_pli.alias("pass_lddt_pli"),
        pass_off.alias("pass_official"),
        (~pass_off).alias("fail_official"),
        pass_tri.alias("pass_triage_2p0"),
        (~pass_tri).alias("fail_triage_2p0"),
        *pi_exprs,
        ((pl.col("bisy_rmsd_a") + 1.0).log() - (pl.col("BiSyRMSD_hat") + 1.0).log()).alias(
            "bisy_log1p_err"
        ),
        (pl.col("BiSyRMSD_hat") > pl.col("BiSyRMSD_hi90")).alias("bisy_pi_anomaly_hat_gt_hi90"),
        blindspot.alias("shared_cofold_blindspot_flag"),
        (pl.col("sub_quadrant") == pl.col("exp_quadrant")).alias("sub_matches_exp_quadrant"),
        (pl.col("sub_tyr161_state") == pl.col("exp_tyr161_state")).alias("sub_matches_exp_tyr161"),
        (pl.col("sub_asp129_rotamer") == pl.col("exp_asp129_rotamer")).alias(
            "sub_matches_exp_asp129"
        ),
        (pl.col("prior_modal_quadrant") == pl.col("exp_quadrant")).alias(
            "prior_matches_exp_quadrant"
        ),
        prior_p_exp.alias("prior_p_exp_quadrant"),
    )
    return classify_failure_taxonomy(enriched).sort("target_id")


def run_postmortem_analysis(config: PostmortemConfig) -> dict[str, Any]:
    """Execute the full post-mortem analysis and write all 7 Parquets plus summary JSON.

    Args:
        config: Paths and deterministic resampling settings for post-mortem execution.

    Returns:
        Compact summary dictionary serialized to ``config.out_summary_json``.

    Raises:
        PostmortemError: If cryptographic anchors, target counts, or leaderboard parity fail.
    """
    sub_tel = json.loads(config.submission_telemetry_json.read_text(encoding="utf-8"))
    risk_man = json.loads(config.risk_manifest_json.read_text(encoding="utf-8"))
    input_digests = _verify_cryptographic_anchors(config, sub_tel, risk_man)

    triage_smiles_df = pl.read_csv(config.blind_triage_csv).select(["molecule_name", "smiles"])
    target_smiles = dict(
        zip(
            triage_smiles_df["molecule_name"].to_list(),
            triage_smiles_df["smiles"].to_list(),
            strict=True,
        )
    )

    eval_records = evaluate_all_targets(
        target_smiles=target_smiles,
        unblinded_dir=config.unblinded_dir,
        submission_zip=config.submission_zip,
        ref_7h2o_pdb=config.ref_7h2o_pdb,
        workers=config.workers,
    )
    crys_records = analyze_all_unblinded_crystals(
        unblinded_dir=config.unblinded_dir,
        ref_7h2o_pdb=config.ref_7h2o_pdb,
        workers=config.workers,
    )
    eval_df = pl.DataFrame([dataclasses.asdict(r) for r in eval_records])
    crys_df = pl.DataFrame([dataclasses.asdict(r) for r in crys_records]).sort("target_id")
    tel_df = _extract_telemetry_df(sub_tel)
    risk_df = pl.read_csv(config.risk_triage_csv)
    aux_df = _load_auxiliary_metadata(config)

    df_per_target = _assemble_master_per_target(eval_df, crys_df, tel_df, risk_df, aux_df)
    df_lb, lb_summary = load_and_analyze_leaderboard(
        leaderboard_csv=config.leaderboard_csv,
        submission_leaderboard_json=config.submission_leaderboard_json,
    )
    parity = verify_local_vs_official_parity(df_per_target=df_per_target, lb_summary=lb_summary)

    df_cal, cal_summary = build_confidence_calibration_table(
        df_per_target, n_boot=config.n_boot, n_perm=config.n_perm, seed=config.seed
    )
    df_rc = build_risk_coverage_table(df_per_target)
    df_strat = build_stratified_breakdown_table(df_per_target)
    df_cf, cf_summary = run_physics_vs_cofold_counterfactual(
        config=config, target_smiles=target_smiles, df_per_target=df_per_target, df_lb=df_lb
    )

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    df_per_target.write_parquet(config.processed_dir / "postmortem_per_target.parquet")
    crys_df.write_parquet(config.processed_dir / "postmortem_unblinded_crystals.parquet")
    df_cal.write_parquet(config.processed_dir / "postmortem_confidence_calibration.parquet")
    df_rc.write_parquet(config.processed_dir / "postmortem_risk_coverage.parquet")
    df_strat.write_parquet(config.processed_dir / "postmortem_stratified_breakdown.parquet")
    df_lb.write_parquet(config.processed_dir / "postmortem_leaderboard.parquet")
    df_cf.write_parquet(config.processed_dir / "postmortem_physics_vs_cofold.parquet")

    summary = build_postmortem_summary(
        input_digests=input_digests,
        parity=parity,
        df_per_target=df_per_target,
        df_crystals=crys_df,
        df_cal=df_cal,
        cal_summary=cal_summary,
        df_rc=df_rc,
        df_strat=df_strat,
        df_lb=df_lb,
        lb_summary=lb_summary,
        df_cf=df_cf,
        cf_summary=cf_summary,
    )
    config.out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    config.out_summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
