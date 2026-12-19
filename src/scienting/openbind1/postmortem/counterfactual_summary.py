# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Summary statistics for paired pure-physics (S5) vs. hybrid co-folding (S10) counterfactual."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from scienting.openbind1.postmortem import metrics as pm

_CASE_COLS: tuple[str, ...] = (
    "target_id",
    "tier_v2",
    "max_tan_holo",
    "heavy_atoms",
    "selected_engine",
    "receptor_policy",
    "chiral_rebuilt_winner",
    "triage_tier",
    "P_hat_fail",
    "ENGINE_SPLIT_FLAG",
    "s5_bisy_rmsd_a",
    "s10_bisy_rmsd_a",
    "s5_lddt_pli",
    "s10_lddt_pli",
    "rmsd_s5_s10_a",
    "delta_bisy_rmsd_a",
)
_DECOMP_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("lig_centroid_shift_a", "s5_lig_centroid_shift_a", "s10_lig_centroid_shift_a"),
    ("lig_internal_rmsd_a", "s5_lig_internal_rmsd_a", "s10_lig_internal_rmsd_a"),
    (
        "lig_rotational_component_a",
        "s5_lig_rotational_component_a",
        "s10_lig_rotational_component_a",
    ),
    ("pocket_ca_rmsd_a", "s5_pocket_ca_rmsd_a", "s10_pocket_ca_rmsd_a"),
    ("pocket_heavy_rmsd_a", "s5_pocket_heavy_rmsd_a", "s10_pocket_heavy_rmsd_a"),
    ("tyr161_oh_err_a", "s5_tyr161_oh_err_a", "s10_tyr161_oh_err_a"),
    ("asp129_od_err_a", "s5_asp129_od_err_a", "s10_asp129_od_err_a"),
    ("loop157_159_ca_rmsd_a", "s5_loop157_159_ca_rmsd_a", "s10_loop157_159_ca_rmsd_a"),
)
_STRAT_COLS: tuple[str, ...] = (
    "tier_v2",
    "is_fragment",
    "tan_bin",
    "pose_displacement_bin",
    "receptor_policy",
    "is_soaked_policy",
    "selected_engine",
    "chiral_rebuilt_winner",
    "triage_tier",
    "exp_quadrant",
    "exp_subpocket_class",
)


def mcnemar_exact_p(n_rescued: int, n_regressed: int) -> float:
    """Return exact two-sided binomial McNemar p-value for discordant paired outcomes."""
    if n_rescued < 0 or n_regressed < 0:
        raise ValueError(f"McNemar counts must be non-negative, got ({n_rescued}, {n_regressed})")
    n = n_rescued + n_regressed
    if n == 0:
        return 1.0
    k = min(n_rescued, n_regressed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (1 << n)
    return min(1.0, 2.0 * float(tail))


def _paired_slice(
    df: pl.DataFrame,
    label: str,
    *,
    with_ci: bool = False,
    n_boot: int = 1000,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Compute paired S5 vs. S10 contingency, exact McNemar p, and optional bootstrap CIs."""
    n = df.height
    if n == 0:
        return {"label": label, "n": 0}
    s5p = df["s5_pass_official"].to_numpy().astype(bool)
    s10p = df["s10_pass_official"].to_numpy().astype(bool)
    bp, res = int(np.sum(s5p & s10p)), int(np.sum((~s5p) & s10p))
    reg, bf = int(np.sum(s5p & (~s10p))), int(np.sum((~s5p) & (~s10p)))
    b5 = df["s5_bisy_rmsd_a"].to_numpy().astype(np.float64)
    b10 = df["s10_bisy_rmsd_a"].to_numpy().astype(np.float64)
    p5 = df["s5_lddt_pli"].to_numpy().astype(np.float64)
    p10 = df["s10_lddt_pli"].to_numpy().astype(np.float64)
    l5 = df["s5_lddt_lp"].to_numpy().astype(np.float64)
    l10 = df["s10_lddt_lp"].to_numpy().astype(np.float64)
    oracle = bp + res + reg
    rec: dict[str, Any] = {
        "label": label,
        "n": n,
        "s5_hits": int(np.sum(s5p)),
        "s5_rate_pct": round(100.0 * float(np.mean(s5p)), 2),
        "s10_hits": int(np.sum(s10p)),
        "s10_rate_pct": round(100.0 * float(np.mean(s10p)), 2),
        "delta_hits": res - reg,
        "delta_pp": round(100.0 * (res - reg) / float(n), 2),
        "both_pass": bp,
        "cofold_rescued": res,
        "cofold_regressed": reg,
        "both_fail": bf,
        "mcnemar_exact_p": round(mcnemar_exact_p(res, reg), 6),
        "oracle_hits": oracle,
        "oracle_rate_pct": round(100.0 * oracle / float(n), 2),
        "s5_bisy_mean": round(float(np.mean(b5)), 4),
        "s10_bisy_mean": round(float(np.mean(b10)), 4),
        "delta_bisy_mean": round(float(np.mean(b10 - b5)), 4),
        "s5_bisy_median": round(float(np.median(b5)), 4),
        "s10_bisy_median": round(float(np.median(b10)), 4),
        "s5_pli_mean": round(float(np.mean(p5)), 4),
        "s10_pli_mean": round(float(np.mean(p10)), 4),
        "delta_pli_mean": round(float(np.mean(p10 - p5)), 4),
        "s5_lp_mean": round(float(np.mean(l5)), 5),
        "s10_lp_mean": round(float(np.mean(l10)), 5),
        "delta_lp_mean": round(float(np.mean(l10 - l5)), 5),
    }
    if with_ci and n_boot > 0:
        if "murcko_scaffold" not in df.columns:
            raise ValueError("_paired_slice(with_ci=True) requires 'murcko_scaffold' column")
        clusters = [str(v) for v in df["murcko_scaffold"].fill_null("NONE").to_list()]
        ci_keys = (
            "delta_pp_ci95",
            "delta_bisy_mean_ci95",
            "delta_pli_mean_ci95",
            "delta_lp_mean_ci95",
        )
        if len(set(clusters)) < 2:
            for key in ci_keys:
                rec[key] = [math.nan, math.nan]
            return rec
        dp = s10p.astype(np.float64) - s5p.astype(np.float64)
        db, dpl, dlp = b10 - b5, p10 - p5, l10 - l5
        b_dp = np.empty(n_boot, dtype=np.float64)
        b_db = np.empty(n_boot, dtype=np.float64)
        b_pl = np.empty(n_boot, dtype=np.float64)
        b_lp = np.empty(n_boot, dtype=np.float64)
        for bi, idx in enumerate(pm._iter_cluster_resamples(clusters, n, n_boot, seed)):
            b_dp[bi] = float(np.mean(dp[idx])) * 100.0
            b_db[bi] = float(np.mean(db[idx]))
            b_pl[bi] = float(np.mean(dpl[idx]))
            b_lp[bi] = float(np.mean(dlp[idx]))
        for key, vals in zip(ci_keys, (b_dp, b_db, b_pl, b_lp), strict=True):
            lo, hi = np.percentile(vals, [2.5, 97.5])
            rec[key] = [round(float(lo), 4), round(float(hi), 4)]
    return rec


def _revert_simulations(
    t1_hits: int,
    t2: pl.DataFrame,
    n_total: int,
) -> list[dict[str, Any]]:
    """Evaluate counterfactual prospective revert rules back to Track-1 physics (S5)."""
    s5p = t2["s5_pass_official"].to_numpy().astype(bool)
    s10p = t2["s10_pass_official"].to_numpy().astype(bool)
    rules = (
        ("revert_p_hat_fail_ge_0p50", pl.col("P_hat_fail") >= 0.50),
        ("revert_chiral_rebuilt_winner", pl.col("chiral_rebuilt_winner")),
        (
            "revert_p_hat_ge_0p50_or_chiral_rebuilt",
            (pl.col("P_hat_fail") >= 0.50) | pl.col("chiral_rebuilt_winner"),
        ),
        ("revert_policy_b1_soak", pl.col("receptor_policy") == "hybrid_b1_cofold_soak"),
        ("revert_engine_split_flag", pl.col("ENGINE_SPLIT_FLAG")),
    )
    out: list[dict[str, Any]] = []
    for rname, expr in rules:
        rev = t2.select(expr.fill_null(False).alias("r"))["r"].to_numpy().astype(bool)
        gained = int(np.sum(rev & s5p & (~s10p)))
        lost = int(np.sum(rev & (~s5p) & s10p))
        tot = t1_hits + int(np.sum(np.where(rev, s5p, s10p)))
        out.append(
            {
                "rule": rname,
                "n_reverted": int(np.sum(rev)),
                "gained_from_s5": gained,
                "lost_cofold_rescues": lost,
                "net_delta_hits": gained - lost,
                "total_hits_400": tot,
                "rate_400_pct": round(100.0 * tot / float(n_total), 2),
            }
        )
    return out


def _load_public200_hits(submission_leaderboard_json: Path) -> tuple[int, int]:
    """Load audited S5 and S10 Public-200 hit counts from ``submission_leaderboard.json``."""
    if not submission_leaderboard_json.is_file():
        raise ValueError(f"Submission leaderboard JSON not found: {submission_leaderboard_json}")
    doc = json.loads(submission_leaderboard_json.read_text(encoding="utf-8"))
    s5_block = doc.get("track1_physics_s5_public_200_milestone")
    s10_block = doc.get("public_200_metrics")
    if not isinstance(s5_block, dict) or "hits_200" not in s5_block:
        msg = f"Missing S5 Public-200 hits_200 in {submission_leaderboard_json}"
        raise ValueError(msg)
    if not isinstance(s10_block, dict) or "hits_200" not in s10_block:
        raise ValueError(f"Missing public_200_metrics.hits_200 in {submission_leaderboard_json}")
    return int(s5_block["hits_200"]), int(s10_block["hits_200"])


def summarize_physics_vs_cofold(
    df_cf: pl.DataFrame,
    df_lb: pl.DataFrame,
    *,
    submission_leaderboard_json: Path | None = None,
    s5_public200_hits: int | None = None,
    s10_public200_hits: int | None = None,
    n_boot: int = 1000,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Summarize paired S5 vs. S10 counterfactual statistics for ``postmortem_summary.json``."""
    if submission_leaderboard_json is not None:
        s5_pub, s10_pub = _load_public200_hits(submission_leaderboard_json)
    elif s5_public200_hits is not None and s10_public200_hits is not None:
        s5_pub, s10_pub = int(s5_public200_hits), int(s10_public200_hits)
    else:
        raise ValueError(
            "Provide submission_leaderboard_json or both s5_public200_hits and s10_public200_hits"
        )
    t1 = df_cf.filter(pl.col("selected_engine") == "track1_physics")
    t2 = df_cf.filter(pl.col("selected_engine") != "track1_physics")
    s5_hits = int(df_cf["s5_pass_official"].cast(pl.Int64).sum())
    s10_hits = int(df_cf["s10_pass_official"].cast(pl.Int64).sum())
    s5_rate = 100.0 * s5_hits / float(df_cf.height)
    oracle_hits = int(df_cf["oracle_either_pass"].cast(pl.Int64).sum())
    oracle_rate = 100.0 * oracle_hits / float(df_cf.height)
    peers = df_lb.filter(~pl.col("is_scienting"))

    def _lb_rank(hits: int) -> int:
        return int(peers.filter(pl.col("successes") > hits).height) + 1

    def _mean_pair(c5: str, c10: str) -> dict[str, float]:
        sub = t2.select([c5, c10]).drop_nulls()
        a5 = sub[c5].to_numpy().astype(np.float64)
        a10 = sub[c10].to_numpy().astype(np.float64)
        return {
            "s5_mean": round(float(np.mean(a5)), 4),
            "s10_mean": round(float(np.mean(a10)), 4),
            "delta_mean": round(float(np.mean(a10 - a5)), 4),
        }

    def _by_col(col: str) -> list[dict[str, Any]]:
        vals = sorted((v for v in t2[col].unique().to_list() if v is not None), key=str)
        return [_paired_slice(t2.filter(pl.col(col) == v), str(v)) for v in vals]

    reasons = sorted(
        {
            tok.strip()
            for v in t2["unlock_reasons"].drop_nulls().to_list()
            for tok in str(v).replace(";", ",").split(",")
            if tok.strip() and tok.strip() != "none"
        }
    )
    t1_hits = int(t1["s10_pass_official"].cast(pl.Int64).sum())
    s5_hid, s10_hid = s5_hits - s5_pub, s10_hits - s10_pub

    def _strict_max(ser: pl.Series, *, take_abs: bool = False) -> float:
        if ser.len() == 0:
            return 0.0
        if ser.null_count() > 0:
            return math.nan
        arr = np.asarray(ser.cast(pl.Float64).to_numpy(), dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            return math.nan
        return float(np.max(np.abs(arr) if take_abs else arr))

    max_t1_bisy = _strict_max(t1["delta_bisy_rmsd_a"], take_abs=True)
    max_t1_rmsd = _strict_max(t1["rmsd_s5_s10_a"])
    s5_pb_cnt = (
        int(df_cf["s5_pass_pb27"].cast(pl.Int64).sum()) if "s5_pass_pb27" in df_cf.columns else None
    )
    return {
        "track1_verbatim_sanity": {
            "n_track1_policy_c": t1.height,
            "max_abs_delta_bisy_a": round(max_t1_bisy, 6),
            "max_pose_rmsd_s5_s10_a": round(max_t1_rmsd, 6),
            "s5_pb27_pass_count": s5_pb_cnt,
            "s5_nonchiral_fallback_count": int(
                df_cf["s5_used_nonchiral_fallback"].cast(pl.Int64).sum()
            ),
        },
        "headline": {
            "all_400": _paired_slice(df_cf, "all_400", with_ci=True, n_boot=n_boot, seed=seed),
            "track1_124": _paired_slice(t1, "track1_124"),
            "track2_276": _paired_slice(
                t2, "track2_276", with_ci=True, n_boot=n_boot, seed=seed + 1
            ),
        },
        "leaderboard_and_split_generalization": {
            "s5_public200_hits": s5_pub,
            "s10_public200_hits": s10_pub,
            "s5_blind400_hits": s5_hits,
            "s5_blind400_rate_pct": round(s5_rate, 2),
            "s5_rank_all_56": _lb_rank(s5_hits),
            "s5_implied_hidden200_hits": s5_hid,
            "s5_implied_hidden200_rate_pct": round(0.5 * s5_hid, 2),
            "s10_implied_hidden200_hits": s10_hid,
            "s10_implied_hidden200_rate_pct": round(0.5 * s10_hid, 2),
            "implied_hidden200_delta_pp": round(0.5 * (s10_hid - s5_hid), 2),
            "oracle_hybrid_hits": oracle_hits,
            "oracle_hybrid_rate_pct": round(oracle_rate, 2),
            "oracle_rank_all_56": _lb_rank(oracle_hits),
        },
        "track2_error_decomposition": {
            **{k: _mean_pair(c5, c10) for k, c5, c10 in _DECOMP_PAIRS},
            **{
                f"{tag}_match_pct": {
                    "s5": round(100.0 * float(t2[f"s5_matches_exp_{tag}"].mean() or 0.0), 2),  # type: ignore[arg-type]
                    "s10": round(100.0 * float(t2[f"s10_matches_exp_{tag}"].mean() or 0.0), 2),  # type: ignore[arg-type]
                }
                for tag in ("tyr161", "asp129", "quadrant")
            },
        },
        "track2_stratified": {
            **{f"by_{c}": _by_col(c) for c in _STRAT_COLS},
            "by_unlock_reason": [
                _paired_slice(
                    t2.filter(pl.col("unlock_reasons").str.contains(tok, literal=True)), tok
                )
                for tok in reasons
            ],
        },
        "prospective_revert_simulations": _revert_simulations(t1_hits, t2, df_cf.height),
        "top_10_rescues": [
            dict(r)
            for r in t2.filter(pl.col("outcome_2x2") == "cofold_rescued")
            .sort(["delta_bisy_rmsd_a", "target_id"])
            .select(list(_CASE_COLS))
            .head(10)
            .iter_rows(named=True)
        ],
        "all_regressions": [
            dict(r)
            for r in t2.filter(pl.col("outcome_2x2") == "cofold_regressed")
            .sort(["delta_bisy_rmsd_a", "target_id"], descending=[True, False])
            .select(list(_CASE_COLS))
            .iter_rows(named=True)
        ],
    }
