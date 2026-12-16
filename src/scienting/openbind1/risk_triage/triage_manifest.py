# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Pre-registered Blind-400 prospective triage CSV and strict RFC-8259 manifest serialization."""

from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Any

import pandas as pd

from scienting.openbind1.risk_triage.corpus import sanitize_json_value
from scienting.openbind1.risk_triage.glms import sha256_file


def maybe_round(val: float, digits: int) -> float | None:
    """Round finite floats to ``digits`` decimal places, returning None for NaN/Inf."""
    return round(val, digits) if math.isfinite(val) else None


def write_triage_csv_and_manifest(
    *,
    out_rows: list[dict[str, Any]],
    out_csv: pathlib.Path,
    out_manifest: pathlib.Path,
    submission_zip: pathlib.Path,
    bench142_report: pathlib.Path,
    leaderboard_access_count: int,
    best_lam: float,
    q_logr: float,
    q_pli: float,
    p_pg_ref: float,
    wall_s: float,
) -> dict[str, Any]:
    """Write canonical Blind-400 prospective risk triage CSV and strict RFC-8259 JSON manifest."""
    out_df = pd.DataFrame(out_rows)
    out_df["priority_rank"] = out_df["P_hat_fail"].rank(ascending=False, method="first").astype(int)
    out_df = out_df.sort_values("target_id").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    t2_sub = out_df[out_df["track"] == "Track-2"]
    shared_bs = t2_sub[(t2_sub["p_ens_loso"] <= 0.15) & (t2_sub["GNINA_DISAGREE_FLAG"])]
    by_track = {
        str(trk): {
            "n": len(sub),
            "expected_fail_rate": float(sub["P_hat_fail"].mean()),
            "expected_pass_rate": float(1.0 - sub["P_hat_fail"].mean()),
            "median_bisy_hat": float(sub["BiSyRMSD_hat"].median()),
            "median_pli_hat": float(sub["lDDT_PLI_hat"].median()),
            "median_lp_hat": float(sub["lDDT_LP_hat"].median()),
            "median_sub_cnn": float(sub["sub_cnn_raw"].median()),
            "median_sub_vina_min": float(sub["sub_vina_min"].median()),
            "tier_counts": sub["triage_tier"].value_counts().to_dict(),
            "n_engine_split": int(sub["ENGINE_SPLIT_FLAG"].sum()),
            "n_gnina_disagree": int(sub["GNINA_DISAGREE_FLAG"].sum()),
            "n_pocket_conflict": int(sub["POCKET_CONFLICT_FLAG"].sum()),
            "n_chem_ambig": int(sub["CHEM_AMBIGUITY_FLAG"].sum()),
        }
        for trk, sub in out_df.groupby("track")
    }
    cols_hi = [
        "target_id",
        "track",
        "triage_tier",
        "P_hat_fail",
        "BiSyRMSD_hat",
        "lDDT_PLI_hat",
        "sub_cnn_raw",
        "sub_vina_min",
        "min_mode_bisy",
        "p_ens_loso",
        "primary_risk_driver",
    ]
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "strictly_diagnostic_not_candidate_poses": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "leaderboard_file_accessed": leaderboard_access_count,
        "submission_zip_sha256": sha256_file(submission_zip),
        "bench142_report_sha256": sha256_file(bench142_report),
        "preregistered_csv_path": out_csv.as_posix(),
        "preregistered_csv_sha256": sha256_file(out_csv),
        "best_lambda": best_lam,
        "conformal_q90_logr": q_logr,
        "conformal_q90_pli": q_pli,
        "clean_anchor_p_pg_ref": p_pg_ref,
        "overall": {
            "n": len(out_df),
            "expected_fail_rate": float(out_df["P_hat_fail"].mean()),
            "expected_pass_rate": float(1.0 - out_df["P_hat_fail"].mean()),
            "expected_pass_count": float((1.0 - out_df["P_hat_fail"]).sum()),
            "tier_counts": out_df["triage_tier"].value_counts().to_dict(),
            "n_shared_cofold_blindspots_t2": len(shared_bs),
        },
        "by_track": by_track,
        "top20_highest_risk": (
            out_df.sort_values("P_hat_fail", ascending=False)
            .head(20)[cols_hi]
            .to_dict(orient="records")
        ),
        "top10_safest": (
            out_df.sort_values("P_hat_fail", ascending=True)
            .head(10)[cols_hi[:-1]]
            .to_dict(orient="records")
        ),
        "wall_s": wall_s,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(
        json.dumps(sanitize_json_value(manifest), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest
