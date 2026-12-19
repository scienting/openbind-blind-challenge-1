# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""End-to-end OpenBind Blind Challenge 1 post-mortem orchestration and Parquet writer."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import polars as pl

from scienting.openbind1.postmortem.a5_merges import evaluate_a5_merges_oracle
from scienting.openbind1.postmortem.calibration import (
    build_confidence_calibration_table,
    build_risk_coverage_table,
    build_stratified_breakdown_table,
    classify_failure_taxonomy,
)
from scienting.openbind1.postmortem.cofold_pool import evaluate_cofold_pool
from scienting.openbind1.postmortem.cofold_pool_summary import summarize_cofold_pool_oracle
from scienting.openbind1.postmortem.counterfactual import run_physics_vs_cofold_counterfactual
from scienting.openbind1.postmortem.crystals import analyze_all_unblinded_crystals
from scienting.openbind1.postmortem.evaluator import evaluate_all_targets
from scienting.openbind1.postmortem.interactions_audit import run_interaction_recovery_audit
from scienting.openbind1.postmortem.leaderboard import (
    load_and_analyze_leaderboard,
    verify_local_vs_official_parity,
)
from scienting.openbind1.postmortem.pipeline_loaders import (
    extract_telemetry_df,
    load_auxiliary_metadata,
    verify_cryptographic_anchors,
)
from scienting.openbind1.postmortem.summary import build_postmortem_summary
from scienting.openbind1.postmortem.surgical_patches import evaluate_surgical_patches_before_after
from scienting.openbind1.postmortem.types import (
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    TRIAGE_BISY_MAX_A,
    TRIAGE_LDDT_PLI_MIN,
    PostmortemConfig,
    PostmortemError,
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
        raise PostmortemError(f"Expected exactly 400 joined targets, got {joined.height}")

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
    """Execute the full post-mortem analysis and write coordinate-free Parquets plus summary JSON.

    Args:
        config: Paths and deterministic resampling settings for post-mortem execution.

    Returns:
        Compact summary dictionary serialized to ``config.out_summary_json``.

    Raises:
        PostmortemError: If cryptographic anchors, target counts, or leaderboard parity fail.
    """
    sub_tel = json.loads(config.submission_telemetry_json.read_text(encoding="utf-8"))
    risk_man = json.loads(config.risk_manifest_json.read_text(encoding="utf-8"))
    input_digests: dict[str, Any] = verify_cryptographic_anchors(config, sub_tel, risk_man)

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
    eval_df = pl.DataFrame([dataclasses.asdict(r) for r in eval_records], infer_schema_length=None)
    crys_df = pl.DataFrame(
        [dataclasses.asdict(r) for r in crys_records], infer_schema_length=None
    ).sort("target_id")
    tel_df = extract_telemetry_df(sub_tel)
    risk_df = pl.read_csv(config.risk_triage_csv)
    aux_df = load_auxiliary_metadata(config)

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

    # Unconditional Git-tracked audits: A5 81-merge oracle & native 3D interaction recovery.
    df_a5, a5_summary = evaluate_a5_merges_oracle(
        a5_manifest_json=config.a5_manifest_json,
        receptors_154_dir=config.receptors_154_dir,
        target_smiles=target_smiles,
        unblinded_dir=config.unblinded_dir,
        track1_physics_zip=config.track1_physics_zip,
        submission_zip=config.submission_zip,
        ref_7h2o_pdb=config.ref_7h2o_pdb,
        df_per_target=df_per_target,
        df_cf=df_cf,
        workers=config.workers,
    )
    df_int, int_summary = run_interaction_recovery_audit(
        target_ids=target_smiles.keys(),
        unblinded_dir=config.unblinded_dir,
        track1_physics_zip=config.track1_physics_zip,
        submission_zip=config.submission_zip,
        ref_7h2o_pdb=config.ref_7h2o_pdb,
        df_per_target=df_per_target,
        df_cf=df_cf,
        target_smiles=target_smiles,
        workers=config.workers,
    )

    # Optional release-asset audits (strict when config.require_release_assets=True).
    df_pool: pl.DataFrame | None = None
    pool_summary: dict[str, Any] | None = None
    pool_res = evaluate_cofold_pool(
        cofold_chunks_dir=config.cofold_chunks_dir,
        cofold_sha256sums=config.cofold_sha256sums,
        cofold_pool_pb27_json=config.cofold_pool_pb27_json,
        target_smiles=target_smiles,
        sub_tel=sub_tel,
        unblinded_dir=config.unblinded_dir,
        submission_zip=config.submission_zip,
        ref_7h2o_pdb=config.ref_7h2o_pdb,
        workers=config.workers,
        require=config.require_release_assets,
    )
    if pool_res is not None:
        df_pool, pool_digests, pool_pb_sha = pool_res
        input_digests["cofold_tarballs_sha256"] = pool_digests
        input_digests["cofold_pool_pb27_json_sha256"] = pool_pb_sha
        pool_summary = summarize_cofold_pool_oracle(
            df_pool=df_pool, df_per_target=df_per_target, df_cf=df_cf
        )

    df_patches: pl.DataFrame | None = None
    patches_summary: dict[str, Any] | None = None
    patch_res = evaluate_surgical_patches_before_after(
        base_assembly_zip=config.base_assembly_zip,
        base_assembly_telemetry_json=config.base_assembly_telemetry_json,
        submission_zip=config.submission_zip,
        sub_tel=sub_tel,
        target_smiles=target_smiles,
        unblinded_dir=config.unblinded_dir,
        ref_7h2o_pdb=config.ref_7h2o_pdb,
        df_per_target=df_per_target,
        require=config.require_release_assets,
    )
    if patch_res is not None:
        df_patches, patches_summary, base_sha, base_tel_sha = patch_res
        input_digests["base_assembly_zip_sha256"] = base_sha
        input_digests["base_assembly_telemetry_json_sha256"] = base_tel_sha

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    df_per_target.write_parquet(config.processed_dir / "postmortem_per_target.parquet")
    crys_df.write_parquet(config.processed_dir / "postmortem_unblinded_crystals.parquet")
    df_cal.write_parquet(config.processed_dir / "postmortem_confidence_calibration.parquet")
    df_rc.write_parquet(config.processed_dir / "postmortem_risk_coverage.parquet")
    df_strat.write_parquet(config.processed_dir / "postmortem_stratified_breakdown.parquet")
    df_lb.write_parquet(config.processed_dir / "postmortem_leaderboard.parquet")
    df_cf.write_parquet(config.processed_dir / "postmortem_physics_vs_cofold.parquet")
    df_a5.write_parquet(config.processed_dir / "postmortem_a5_merges.parquet")
    df_int.write_parquet(config.processed_dir / "postmortem_interaction_recovery.parquet")
    if df_pool is not None:
        df_pool.write_parquet(config.processed_dir / "postmortem_cofold_pool_oracle.parquet")
    if df_patches is not None:
        df_patches.write_parquet(config.processed_dir / "postmortem_surgical_patches.parquet")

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
        df_pool=df_pool,
        pool_summary=pool_summary,
        df_patches=df_patches,
        patches_summary=patches_summary,
        df_a5=df_a5,
        a5_summary=a5_summary,
        df_int=df_int,
        int_summary=int_summary,
    )
    config.out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    config.out_summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
