# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Sampling-vs.-ranking oracle and PB-27-symmetric Stage-08 audit over the 5,560-pose pool."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

from scienting.openbind1.postmortem.counterfactual_summary import mcnemar_exact_p
from scienting.openbind1.postmortem.metrics import wilson_ci95
from scienting.openbind1.postmortem.types import PostmortemError


def _csum(series: pl.Series) -> int:
    """Return integer sum of a boolean or integer Polars series."""
    return int(series.cast(pl.Int64).sum())


def _rate_block(k: int, n: int) -> dict[str, Any]:
    """Return hit count, denominator, rate, and Wilson 95% CI."""
    lo, hi = wilson_ci95(k, n) if n > 0 else (math.nan, math.nan)
    return {
        "n": int(n),
        "hits": int(k),
        "rate": (k / float(n)) if n > 0 else math.nan,
        "wilson95": [lo, hi],
    }


def _paired_transition_block(
    raw_pass: list[bool],
    shipped_pass: list[bool],
    d_bisy: list[float],
    d_pli: list[float],
    d_lp: list[float],
    d_lig_shift: list[float],
) -> dict[str, Any]:
    """Summarize exact 2x2 transition counts, McNemar p-value, and paired metric deltas."""
    n = len(raw_pass)
    both_pass = sum(r and s for r, s in zip(raw_pass, shipped_pass, strict=True))
    rescued = sum((not r) and s for r, s in zip(raw_pass, shipped_pass, strict=True))
    regressed = sum(r and (not s) for r, s in zip(raw_pass, shipped_pass, strict=True))
    both_fail = n - both_pass - rescued - regressed
    arr_b = np.asarray(d_bisy, dtype=np.float64)
    arr_p = np.asarray(d_pli, dtype=np.float64)
    arr_l = np.asarray(d_lp, dtype=np.float64)
    arr_s = np.asarray([x for x in d_lig_shift if math.isfinite(x)], dtype=np.float64)
    return {
        "n": n,
        "raw_hits": both_pass + regressed,
        "shipped_hits": both_pass + rescued,
        "delta_hits": rescued - regressed,
        "delta_rate_pp": (100.0 * (rescued - regressed) / float(n)) if n > 0 else math.nan,
        "both_pass": both_pass,
        "rescued_by_stage08": rescued,
        "regressed_by_stage08": regressed,
        "both_fail": both_fail,
        "mcnemar_exact_p": mcnemar_exact_p(rescued, regressed),
        "mean_delta_bisy_a": float(np.mean(arr_b)) if arr_b.size else math.nan,
        "median_delta_bisy_a": float(np.median(arr_b)) if arr_b.size else math.nan,
        "mean_delta_lddt_pli": float(np.mean(arr_p)) if arr_p.size else math.nan,
        "mean_delta_lddt_lp": float(np.mean(arr_l)) if arr_l.size else math.nan,
        "median_lig_rmsd_raw_to_shipped_a": float(np.median(arr_s)) if arr_s.size else math.nan,
        "max_lig_rmsd_raw_to_shipped_a": float(np.max(arr_s)) if arr_s.size else math.nan,
    }


def _top1_selector_vs_s10(
    df_pool_t2: pl.DataFrame,
    s10_map: dict[str, bool],
    *,
    score_col: str,
    engine_filter: str | None = None,
) -> dict[str, Any]:
    """Select the highest-scoring extracted pose per target and compare symmetrically vs. S10."""
    sub = (
        df_pool_t2
        if engine_filter is None
        else df_pool_t2.filter(pl.col("engine") == engine_filter)
    )
    # Valid extracted poses rank ahead of extract_ok=False; NaN and null scores sort last.
    top1 = (
        sub.with_columns(pl.col(score_col).cast(pl.Float64).fill_nan(None))
        .sort(
            ["target_id", "extract_ok", score_col, "pose_tag"],
            descending=[False, True, True, False],
            nulls_last=[False, False, True, False],
        )
        .group_by("target_id", maintain_order=True)
        .first()
    )
    tids = top1["target_id"].to_list()
    sel_pass = top1["pass_raw_official"].to_list()
    sel_gs = top1["pass_raw_geom_stereo_1p5"].to_list()
    sel_geom = top1["pass_geometry_only_1p5"].to_list()
    s10_pass = [s10_map[t] for t in tids]
    s10_wins = sum(s and (not b) for b, s in zip(sel_pass, s10_pass, strict=True))
    base_wins = sum(b and (not s) for b, s in zip(sel_pass, s10_pass, strict=True))
    k_sel, k_gs, k_geom, k_s10, n = (
        sum(sel_pass),
        sum(sel_gs),
        sum(sel_geom),
        sum(s10_pass),
        len(tids),
    )
    return {
        **_rate_block(k_sel, n),
        "geom_stereo_no_pb27_hits": int(k_gs),
        "geom_stereo_no_pb27_rate": (k_gs / float(n)) if n > 0 else math.nan,
        "geometry_only_hits": int(k_geom),
        "geometry_only_rate": (k_geom / float(n)) if n > 0 else math.nan,
        "s10_hits": int(k_s10),
        "delta_s10_minus_baseline_hits": int(k_s10 - k_sel),
        "delta_s10_minus_baseline_pp": (100.0 * (k_s10 - k_sel) / float(n)) if n > 0 else math.nan,
        "s10_only_wins": int(s10_wins),
        "baseline_only_wins": int(base_wins),
        "mcnemar_exact_p": mcnemar_exact_p(s10_wins, base_wins),
    }


def _aggregate_target_oracles(df_pool: pl.DataFrame) -> pl.DataFrame:
    """Collapse per-pose rows to per-target official PB-27, geom+stereo, and geom-only ceilings."""
    all_agg = df_pool.group_by("target_id").agg(
        pl.len().alias("n_poses"),
        pl.col("extract_ok").sum().alias("n_extract_ok"),
        (pl.col("extract_ok") & pl.col("raw_cif_stereo_ok")).sum().alias("n_raw_stereo_ok"),
        pl.col("raw_cif_pb27_pass").sum().alias("n_raw_pb27_pass"),
        pl.col("pass_raw_official").any().alias("oracle_20_official_pass"),
        pl.col("pass_raw_official").sum().alias("n_poses_official_pass"),
        pl.col("pass_raw_geom_stereo_1p5").any().alias("oracle_20_geom_stereo_pass"),
        pl.col("pass_geometry_only_1p5").any().alias("oracle_20_geom_pass"),
        pl.col("bisy_rmsd_a").min().alias("best_raw_bisy_a"),
        pl.col("bisy_rmsd_nonchiral_a").min().alias("best_geom_bisy_a"),
        pl.col("lddt_pli").max().alias("best_raw_pli"),
    )
    ptx_agg = (
        df_pool.filter(pl.col("engine") == "protenix")
        .group_by("target_id")
        .agg(
            pl.col("pass_raw_official").any().alias("oracle_ptx10_official_pass"),
            pl.col("pass_raw_geom_stereo_1p5").any().alias("oracle_ptx10_geom_stereo_pass"),
            pl.col("pass_geometry_only_1p5").any().alias("oracle_ptx10_geom_pass"),
        )
    )
    of3_agg = (
        df_pool.filter(pl.col("engine") == "openfold3")
        .group_by("target_id")
        .agg(
            pl.col("pass_raw_official").any().alias("oracle_of310_official_pass"),
            pl.col("pass_raw_geom_stereo_1p5").any().alias("oracle_of310_geom_stereo_pass"),
            pl.col("pass_geometry_only_1p5").any().alias("oracle_of310_geom_pass"),
        )
    )
    return all_agg.join(ptx_agg, on="target_id", how="left").join(
        of3_agg, on="target_id", how="left"
    )


def summarize_cofold_pool_oracle(
    *,
    df_pool: pl.DataFrame,
    df_per_target: pl.DataFrame,
    df_cf: pl.DataFrame,
) -> dict[str, Any]:
    """Build PB-27-symmetric oracle ceilings, ranking baselines, and causal Stage-08 audit."""
    t_oracles = _aggregate_target_oracles(df_pool)
    meta = df_per_target.select(
        [
            "target_id",
            "track",
            "unlocked",
            "selected_engine",
            "receptor_policy",
            "tier_v2",
            "chiral_rebuilt_winner",
            "bisy_rmsd_a",
            "lddt_pli",
            "lddt_lp",
            "pass_official",
        ]
    ).join(df_cf.select(["target_id", "s5_pass_official"]), on="target_id", how="inner")
    joined_u = meta.join(t_oracles, on="target_id", how="inner")
    if joined_u.filter(~pl.col("unlocked")).height > 0:
        raise PostmortemError("Co-fold pool contains locked (unlocked=False) targets")
    t2 = joined_u.filter(pl.col("selected_engine") != "track1_physics")
    reverts = joined_u.filter(pl.col("selected_engine") == "track1_physics").sort("target_id")
    locked = meta.filter(~pl.col("unlocked"))
    if joined_u.height != 278:
        raise PostmortemError(f"Expected 278 unlocked co-fold targets, got {joined_u.height}")
    n_total = locked.height + joined_u.height

    k_locked = _csum(locked["s5_pass_official"])
    k_u_off = _csum(joined_u["oracle_20_official_pass"])
    k_u_gs = _csum(joined_u["oracle_20_geom_stereo_pass"])
    k_u_geom = _csum(joined_u["oracle_20_geom_pass"])
    s5_p = joined_u["s5_pass_official"]
    k_u_e_off = _csum(joined_u["oracle_20_official_pass"] | s5_p)
    k_u_e_gs = _csum(joined_u["oracle_20_geom_stereo_pass"] | s5_p)
    k_u_e_geom = _csum(joined_u["oracle_20_geom_pass"] | s5_p)

    t2_misses = t2.filter(~pl.col("pass_official"))
    n_t2_miss = t2_misses.height
    n_rank_off = _csum(t2_misses["oracle_20_official_pass"])
    n_rank_gs = _csum(t2_misses["oracle_20_geom_stereo_pass"])
    n_rank_geom = _csum(t2_misses["oracle_20_geom_pass"])

    by_tier: dict[str, Any] = {}
    for tier in sorted(t2["tier_v2"].unique().to_list()):
        sub = t2.filter(pl.col("tier_v2") == tier)
        sub_m = sub.filter(~pl.col("pass_official"))
        by_tier[str(tier)] = {
            "n": sub.height,
            "s10_hits": _csum(sub["pass_official"]),
            "oracle_20_official_hits": _csum(sub["oracle_20_official_pass"]),
            "oracle_20_geom_stereo_hits": _csum(sub["oracle_20_geom_stereo_pass"]),
            "oracle_20_geom_hits": _csum(sub["oracle_20_geom_pass"]),
            "oracle_ptx10_official_hits": _csum(sub["oracle_ptx10_official_pass"]),
            "oracle_of310_official_hits": _csum(sub["oracle_of310_official_pass"]),
            "n_misses": sub_m.height,
            "n_ranking_failures_official": _csum(sub_m["oracle_20_official_pass"]),
            "n_sampling_failures_official": _csum(~sub_m["oracle_20_official_pass"]),
            "n_ranking_failures_geom_stereo": _csum(sub_m["oracle_20_geom_stereo_pass"]),
        }

    t2_ids = list(t2["target_id"].to_list())
    df_pool_t2 = df_pool.filter(pl.col("target_id").is_in(t2_ids))
    s10_map = dict(zip(t2_ids, [bool(x) for x in t2["pass_official"].to_list()], strict=True))
    ranking_baselines = {
        "top1_raw_lig_iptm": _top1_selector_vs_s10(df_pool_t2, s10_map, score_col="lig_iptm"),
        "top1_calibrated_conf": _top1_selector_vs_s10(df_pool_t2, s10_map, score_col="cal_conf"),
        "top1_ranking_score": _top1_selector_vs_s10(df_pool_t2, s10_map, score_col="ranking_score"),
        "top1_protenix_lig_iptm": _top1_selector_vs_s10(
            df_pool_t2, s10_map, score_col="lig_iptm", engine_filter="protenix"
        ),
        "top1_openfold3_lig_iptm": _top1_selector_vs_s10(
            df_pool_t2, s10_map, score_col="lig_iptm", engine_filter="openfold3"
        ),
    }

    win_raw = df_pool_t2.filter(pl.col("is_submitted_winner")).rename(
        {
            "bisy_rmsd_a": "raw_bisy_a",
            "lddt_pli": "raw_lddt_pli",
            "lddt_lp": "raw_lddt_lp",
            "bisy_rmsd_nonchiral_a": "raw_bisy_nc_a",
            "lddt_pli_nonchiral": "raw_pli_nc",
        }
    )
    win_pair = t2.join(win_raw, on="target_id", how="inner")
    if win_pair.height != t2.height:
        raise PostmortemError(
            f"Winner pose_tag matched {win_pair.height}/{t2.height} Track-2 targets in raw pool"
        )
    e2_pols = ["hybrid_b1_cofold_soak", "hybrid_b2_quadrant_medoid_soak"]
    is_e2 = pl.col("receptor_policy").is_in(e2_pols)
    causal_slices: dict[str, pl.DataFrame] = {
        "all_track2_winners": win_pair,
        **{
            pol: win_pair.filter(pl.col("receptor_policy") == pol)
            for pol in (
                "hybrid_a_raw_cofold",
                "hybrid_b1_cofold_soak",
                "hybrid_b2_quadrant_medoid",
                "hybrid_b2_quadrant_medoid_soak",
            )
        },
        "all_e2_soaked": win_pair.filter(is_e2),
        "chiral_rebuilt_winners": win_pair.filter(pl.col("chiral_rebuilt_winner")),
        "e2_soaked_excl_chiral_rebuilt": win_pair.filter(
            is_e2 & (~pl.col("chiral_rebuilt_winner"))
        ),
    }
    causal_stage08: dict[str, Any] = {}
    for label, sub in causal_slices.items():
        raw_p = [bool(x) for x in sub["pass_raw_official"].to_list()]
        raw_gs = [bool(x) for x in sub["pass_raw_geom_stereo_1p5"].to_list()]
        raw_g = [bool(x) for x in sub["pass_geometry_only_1p5"].to_list()]
        shp_p = [bool(x) for x in sub["pass_official"].to_list()]
        d_bisy = (sub["bisy_rmsd_a"] - sub["raw_bisy_a"]).to_list()
        d_pli = (sub["lddt_pli"] - sub["raw_lddt_pli"]).to_list()
        d_lp = (sub["lddt_lp"] - sub["raw_lddt_lp"]).to_list()
        d_shift = [
            float(x) if x is not None else math.nan
            for x in sub["lig_rmsd_to_submitted_a"].to_list()
        ]
        d_bisy_nc = (sub["bisy_rmsd_a"] - sub["raw_bisy_nc_a"]).to_list()
        blk = _paired_transition_block(raw_p, shp_p, d_bisy, d_pli, d_lp, d_shift)
        blk["raw_pb27_pass_count"] = _csum(sub["raw_cif_pb27_pass"])
        blk["raw_tet_vol_pass_count"] = _csum(sub["raw_cif_tet_vol_ok"])
        blk["geom_stereo_no_pb27_raw_hits"] = sum(raw_gs)
        blk["geom_stereo_no_pb27_rescued"] = sum(
            (not r) and s for r, s in zip(raw_gs, shp_p, strict=True)
        )
        blk["geom_stereo_no_pb27_regressed"] = sum(
            r and (not s) for r, s in zip(raw_gs, shp_p, strict=True)
        )
        blk["geometry_only_raw_hits"] = sum(raw_g)
        blk["geometry_only_rescued"] = sum((not r) and s for r, s in zip(raw_g, shp_p, strict=True))
        blk["geometry_only_regressed"] = sum(
            r and (not s) for r, s in zip(raw_g, shp_p, strict=True)
        )
        blk["geometry_only_mean_delta_bisy_a"] = (
            float(np.mean(d_bisy_nc)) if d_bisy_nc else math.nan
        )
        causal_stage08[label] = blk

    revert_rows = [
        {
            "target_id": str(r["target_id"]),
            "s5_pass_official": bool(r["s5_pass_official"]),
            "s10_pass_official": bool(r["pass_official"]),
            "s10_bisy_rmsd_a": float(r["bisy_rmsd_a"]),
            "oracle_20_official_pass": bool(r["oracle_20_official_pass"]),
            "oracle_20_geom_stereo_pass": bool(r["oracle_20_geom_stereo_pass"]),
            "oracle_20_geom_pass": bool(r["oracle_20_geom_pass"]),
            "n_poses_official_pass": int(r["n_poses_official_pass"]),
            "best_raw_bisy_a": float(r["best_raw_bisy_a"]),
        }
        for r in reverts.iter_rows(named=True)
    ]

    ext_ok = df_pool["extract_ok"]
    return {
        "pool_coverage": {
            "n_unlocked_targets": joined_u.height,
            "n_track2_shipped_targets": t2.height,
            "n_track1_reverted_targets": reverts.height,
            "n_total_poses": df_pool.height,
            "n_extract_ok": _csum(ext_ok),
            "n_extract_failed": _csum(~ext_ok),
            "n_raw_stereo_failed_poses": _csum(ext_ok & (~df_pool["raw_cif_stereo_ok"])),
            "n_targets_with_any_raw_stereo_fail": _csum(
                t_oracles["n_raw_stereo_ok"] < t_oracles["n_extract_ok"]
            ),
            "n_raw_tet_vol_failed_poses": _csum(
                ext_ok & df_pool["raw_cif_stereo_ok"] & (~df_pool["raw_cif_tet_vol_ok"])
            ),
            "n_raw_pb27_pass_poses": _csum(df_pool["raw_cif_pb27_pass"]),
            "n_raw_pb27_fail_poses": _csum(ext_ok & (~df_pool["raw_cif_pb27_pass"])),
        },
        "track2_oracle_ceilings": {
            "s10_shipped": _rate_block(_csum(t2["pass_official"]), t2.height),
            "oracle_20_official_pb27": _rate_block(_csum(t2["oracle_20_official_pass"]), t2.height),
            "oracle_20_geom_stereo_no_pb27": _rate_block(
                _csum(t2["oracle_20_geom_stereo_pass"]), t2.height
            ),
            "oracle_20_geometry_only": _rate_block(_csum(t2["oracle_20_geom_pass"]), t2.height),
            "oracle_protenix_10_official_pb27": _rate_block(
                _csum(t2["oracle_ptx10_official_pass"]), t2.height
            ),
            "oracle_openfold3_10_official_pb27": _rate_block(
                _csum(t2["oracle_of310_official_pass"]), t2.height
            ),
            "oracle_protenix_10_geom": _rate_block(_csum(t2["oracle_ptx10_geom_pass"]), t2.height),
            "oracle_openfold3_10_geom": _rate_block(_csum(t2["oracle_of310_geom_pass"]), t2.height),
        },
        "full400_hybrid_ceilings": {
            "locked122_s5_plus_unlocked278_oracle20_official_pb27": _rate_block(
                k_locked + k_u_off, n_total
            ),
            "locked122_s5_plus_unlocked278_oracle20_geom_stereo_no_pb27": _rate_block(
                k_locked + k_u_gs, n_total
            ),
            "locked122_s5_plus_unlocked278_oracle20_geom": _rate_block(
                k_locked + k_u_geom, n_total
            ),
            "all400_s5_or_oracle20_official_pb27": _rate_block(k_locked + k_u_e_off, n_total),
            "all400_s5_or_oracle20_geom_stereo_no_pb27": _rate_block(k_locked + k_u_e_gs, n_total),
            "all400_s5_or_oracle20_geom": _rate_block(k_locked + k_u_e_geom, n_total),
        },
        "track2_miss_decomposition": {
            "n_track2_misses": n_t2_miss,
            "n_ranking_failures_official_pb27": n_rank_off,
            "n_sampling_failures_official_pb27": n_t2_miss - n_rank_off,
            "frac_misses_ranking_official_pb27": (n_rank_off / float(n_t2_miss))
            if n_t2_miss > 0
            else math.nan,
            "n_ranking_failures_geom_stereo_no_pb27": n_rank_gs,
            "n_sampling_failures_geom_stereo_no_pb27": n_t2_miss - n_rank_gs,
            "n_ranking_failures_geom": n_rank_geom,
            "n_sampling_failures_geom": n_t2_miss - n_rank_geom,
            "by_tier": by_tier,
        },
        "ranking_baselines_track2": ranking_baselines,
        "causal_stage08_postprocessing": causal_stage08,
        "track1_reverted_targets_audit": revert_rows,
    }
