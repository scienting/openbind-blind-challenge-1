# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Full Blind-400 leaderboard analyzer, implied Hidden-200 decomposition, and parity gate."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from scienting.openbind1.postmortem.metrics import wilson_ci95

BLIND_TOTAL_TARGETS: int = 400
SPLIT_HALF_TARGETS: int = 200
MAX_ABS_DELTA_PLI_MEAN: float = 5.0e-4
MAX_ABS_DELTA_LP_MEAN: float = 5.0e-4
MAX_ABS_DELTA_BISY_MEAN: float = 1.0e-2
_CSV_HEADER_SPEC = (
    "Rank|Username|Success Rate (%)|Submitted|Model Report Link|Significance (CLD)|"
    "LDDT-PLI (mean)|LDDT-PLI std|BiSyRMSD (mean)|BiSyRMSD std|LDDT-LP (mean)|LDDT-LP std|"
    "Successes|PoseBusters Successes|LDDT-PLI Successes|BiSyRMSD Successes|"
    "Proprietary Data|Open Code"
)
REQUIRED_CSV_COLUMNS: tuple[str, ...] = tuple(_CSV_HEADER_SPEC.split("|"))
_SPLIT_SPEC = (
    "hits success_rate wilson_ci95 pb_successes bisy_successes pli_successes "
    "bisy_mean pli_mean lp_mean"
)
_DELTA_SPEC = "hits success_rate_pp bisy_successes pli_successes bisy_mean pli_mean lp_mean"
_SPLIT_KEYS: tuple[str, ...] = tuple(_SPLIT_SPEC.split())
_DELTA_KEYS: tuple[str, ...] = tuple(_DELTA_SPEC.split())


def _parse_yes_no(value: str, field: str) -> bool:
    """Parse strict Yes/No leaderboard flag."""
    cleaned = value.strip().lower()
    if cleaned in {"yes", "no"}:
        return cleaned == "yes"
    raise ValueError(f"Unexpected boolean flag for {field}: {value!r}")


def _parse_int_count(value: str, field: str) -> int:
    """Parse integer count potentially serialized as a whole-number float string."""
    fval = float(value.strip())
    ival = round(fval)
    if not math.isfinite(fval) or abs(fval - float(ival)) > 1.0e-9:
        raise ValueError(f"Non-integer count in {field}: {value!r}")
    return int(ival)


def _parse_finite_float(value: str, field: str) -> float:
    """Parse finite float from CSV field, rejecting NaN and +/-inf."""
    fval = float(value.strip())
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite float in {field}: {value!r}")
    return fval


def _cld_tokens(cld_str: str) -> frozenset[str]:
    """Split comma-separated Compact Letter Display tokens."""
    return frozenset(tok.strip() for tok in cld_str.split(",") if tok.strip())


def _metric_ranks(rows: list[dict[str, Any]], key: str, *, descending: bool) -> list[int]:
    """Compute 1-indexed standard competition ranks (ties share min rank) across ``rows``."""
    vals = [float(r[key]) for r in rows]
    order = sorted(
        range(len(rows)),
        key=lambda i: (-vals[i] if descending else vals[i], str(rows[i]["username"])),
    )
    ranks = [0] * len(rows)
    for pos, idx in enumerate(order, start=1):
        if pos > 1 and vals[idx] == vals[order[pos - 2]]:
            ranks[idx] = ranks[order[pos - 2]]
        else:
            ranks[idx] = pos
    return ranks


def _split_dict(
    hits: int, pb: int, bs: int, ps: int, bm: float, pm: float, lm: float
) -> dict[str, Any]:
    """Format a 200-target Public/Hidden split metrics summary."""
    ci = list(wilson_ci95(hits, SPLIT_HALF_TARGETS))
    vals: tuple[Any, ...] = (hits, hits / float(SPLIT_HALF_TARGETS), ci, pb, bs, ps, bm, pm, lm)
    return dict(zip(_SPLIT_KEYS, vals, strict=True))


def _parse_leaderboard_rows(leaderboard_csv: Path, username: str) -> list[dict[str, Any]]:
    """Read and normalize all rows from ``leaderboard_csv`` renaming SEMs to ``*_se``."""
    rows: list[dict[str, Any]] = []
    with leaderboard_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Leaderboard CSV is empty: {leaderboard_csv}")
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Leaderboard CSV missing required columns: {missing}")
        for raw in reader:
            uname = raw["Username"].strip()
            succ = _parse_int_count(raw["Successes"], "Successes")
            pb = _parse_int_count(raw["PoseBusters Successes"], "PoseBusters Successes")
            pli_s = _parse_int_count(raw["LDDT-PLI Successes"], "LDDT-PLI Successes")
            bisy_s = _parse_int_count(raw["BiSyRMSD Successes"], "BiSyRMSD Successes")
            rows.append(
                {
                    "rank": _parse_int_count(raw["Rank"], "Rank"),
                    "username": uname,
                    "success_rate_pct": _parse_finite_float(
                        raw["Success Rate (%)"], "Success Rate (%)"
                    ),
                    "submitted_utc": raw["Submitted"].strip(),
                    "model_report_url": raw["Model Report Link"].strip(),
                    "significance_cld": raw["Significance (CLD)"].strip(),
                    "lddt_pli_mean": _parse_finite_float(raw["LDDT-PLI (mean)"], "LDDT-PLI (mean)"),
                    "lddt_pli_se": _parse_finite_float(raw["LDDT-PLI std"], "LDDT-PLI std"),
                    "bisy_rmsd_mean": _parse_finite_float(
                        raw["BiSyRMSD (mean)"], "BiSyRMSD (mean)"
                    ),
                    "bisy_rmsd_se": _parse_finite_float(raw["BiSyRMSD std"], "BiSyRMSD std"),
                    "lddt_lp_mean": _parse_finite_float(raw["LDDT-LP (mean)"], "LDDT-LP (mean)"),
                    "lddt_lp_se": _parse_finite_float(raw["LDDT-LP std"], "LDDT-LP std"),
                    "successes": succ,
                    "posebusters_successes": pb,
                    "lddt_pli_successes": pli_s,
                    "bisy_rmsd_successes": bisy_s,
                    "proprietary_data": _parse_yes_no(raw["Proprietary Data"], "Proprietary Data"),
                    "open_code": _parse_yes_no(raw["Open Code"], "Open Code"),
                    "is_baseline": uname.startswith("baseline-"),
                    "is_scienting": uname == username,
                    "pb_fail_count": BLIND_TOTAL_TARGETS - pb,
                    "bisy_only_gap": pli_s - bisy_s,
                    "composite_drag": min(bisy_s, pli_s, pb) - succ,
                }
            )
    if not rows:
        raise ValueError(f"Leaderboard CSV has zero data rows: {leaderboard_csv}")
    return rows


def load_and_analyze_leaderboard(
    *, leaderboard_csv: Path, submission_leaderboard_json: Path, username: str = "scient.ing"
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Parse all Blind-400 leaderboard entries and derive exact implied Hidden-200 metrics.

    Official CSV ``LDDT-PLI std``, ``BiSyRMSD std``, and ``LDDT-LP std`` columns are SEMs
    (``sd / sqrt(400)``) and are explicitly renamed to ``*_se``.
    """
    if not leaderboard_csv.is_file():
        raise ValueError(f"Leaderboard CSV not found: {leaderboard_csv}")
    if not submission_leaderboard_json.is_file():
        raise ValueError(f"Submission leaderboard JSON not found: {submission_leaderboard_json}")
    rows = sorted(
        _parse_leaderboard_rows(leaderboard_csv, username),
        key=lambda r: (int(r["rank"]), -int(r["successes"]), str(r["username"])),
    )
    sc_matches = [r for r in rows if r["is_scienting"]]
    if len(sc_matches) != 1:
        raise ValueError(f"Expected 1 row for {username!r}, found {len(sc_matches)}")
    sc, sc_cld = sc_matches[0], _cld_tokens(str(sc_matches[0]["significance_cld"]))

    lp_r = _metric_ranks(rows, "lddt_lp_mean", descending=True)
    pli_r = _metric_ranks(rows, "lddt_pli_mean", descending=True)
    bisy_r = _metric_ranks(rows, "bisy_rmsd_mean", descending=False)
    delta_cols = (
        ("success_rate_pct", "success_rate_pct"),
        ("lddt_pli", "lddt_pli_mean"),
        ("bisy_rmsd", "bisy_rmsd_mean"),
        ("lddt_lp", "lddt_lp_mean"),
    )
    for i, r in enumerate(rows):
        r["lddt_lp_rank"], r["lddt_pli_rank"], r["bisy_rmsd_rank"] = lp_r[i], pli_r[i], bisy_r[i]
        r["statistically_indistinguishable_from_scienting"] = bool(
            sc_cld & _cld_tokens(str(r["significance_cld"]))
        )
        r["delta_vs_scienting_successes"] = int(r["successes"]) - int(sc["successes"])
        for sfx, col in delta_cols:
            r[f"delta_vs_scienting_{sfx}"] = float(r[col]) - float(sc[col])

    sub_json = json.loads(submission_leaderboard_json.read_text(encoding="utf-8"))
    if "public_200_metrics" not in sub_json:
        raise ValueError(f"Missing 'public_200_metrics' in {submission_leaderboard_json}")
    pub = sub_json["public_200_metrics"]
    p_h, p_pb = int(pub["hits_200"]), int(pub["pb_successes_200"])
    p_bs, p_ps = int(pub["bisy_rmsd_successes_200"]), int(pub["lddt_pli_successes_200"])
    p_bm, p_pm, p_lm = (
        float(pub["bisy_rmsd_mean"]),
        float(pub["lddt_pli_mean"]),
        float(pub["lddt_lp_mean"]),
    )
    h_h, h_pb = int(sc["successes"]) - p_h, int(sc["posebusters_successes"]) - p_pb
    h_bs, h_ps = int(sc["bisy_rmsd_successes"]) - p_bs, int(sc["lddt_pli_successes"]) - p_ps
    h_bm = 2.0 * float(sc["bisy_rmsd_mean"]) - p_bm
    h_pm = 2.0 * float(sc["lddt_pli_mean"]) - p_pm
    h_lm = 2.0 * float(sc["lddt_lp_mean"]) - p_lm

    indist = [r for r in rows if r["statistically_indistinguishable_from_scienting"]]
    baselines = [r for r in rows if r["is_baseline"]]
    bl_k = (
        "rank",
        "successes",
        "success_rate_pct",
        "bisy_rmsd_mean",
        "lddt_pli_mean",
        "lddt_lp_mean",
    )
    d_pp = (h_h - p_h) * 100.0 / float(SPLIT_HALF_TARGETS)
    d_v = (h_h - p_h, d_pp, h_bs - p_bs, h_ps - p_ps, h_bm - p_bm, h_pm - p_pm, h_lm - p_lm)
    lb_summary: dict[str, Any] = {
        "n_total_entries": len(rows),
        "n_baselines": len(baselines),
        "n_eligible_participants": len(rows) - len(baselines),
        "scienting_row": dict(sc),
        "scienting_wilson_ci95": list(wilson_ci95(int(sc["successes"]), BLIND_TOTAL_TARGETS)),
        "cld_indistinguishable_span": {
            "scienting_cld": sc["significance_cld"],
            "n_teams": len(indist),
            "min_rank": min(int(r["rank"]) for r in indist),
            "max_rank": max(int(r["rank"]) for r in indist),
            "top_username": indist[0]["username"],
            "bottom_username": indist[-1]["username"],
            "usernames": [r["username"] for r in indist],
        },
        "baselines": {r["username"]: {k: r[k] for k in bl_k} for r in baselines},
        "public_200_vs_implied_hidden_200": {
            "public_200": _split_dict(p_h, p_pb, p_bs, p_ps, p_bm, p_pm, p_lm),
            "implied_hidden_200": _split_dict(h_h, h_pb, h_bs, h_ps, h_bm, h_pm, h_lm),
            "delta_hidden_minus_public": dict(zip(_DELTA_KEYS, d_v, strict=True)),
        },
    }
    return pl.DataFrame(rows), lb_summary


def verify_local_vs_official_parity(
    *, df_per_target: pl.DataFrame, lb_summary: dict[str, Any]
) -> dict[str, Any]:
    """Assert exact binary-count parity and tight continuous-mean parity vs official leaderboard."""
    req = ("pass_official", "pass_bisy_1p5", "pass_lddt_pli", "bisy_rmsd_a", "lddt_pli", "lddt_lp")
    if missing := [c for c in req if c not in df_per_target.columns]:
        raise ValueError(f"df_per_target missing columns required for parity check: {missing}")
    n = df_per_target.height
    if n != BLIND_TOTAL_TARGETS:
        raise ValueError(f"Expected {BLIND_TOTAL_TARGETS} rows for parity verification, got {n}")

    sc, errs = lb_summary["scienting_row"], []
    bin_out: dict[str, dict[str, int]] = {}
    for col, off_k in (
        ("pass_official", "successes"),
        ("pass_bisy_1p5", "bisy_rmsd_successes"),
        ("pass_lddt_pli", "lddt_pli_successes"),
    ):
        loc, off = int(df_per_target[col].cast(pl.Int64).sum()), int(sc[off_k])
        bin_out[col] = {"local": loc, "official": off, "delta": loc - off}
        if loc != off:
            errs.append(f"{col} {loc} != official {off}")

    sqrt_n = math.sqrt(float(n))
    cont_out: dict[str, dict[str, float]] = {}
    cont_specs = (
        ("bisy_rmsd_a", "bisy_rmsd_mean", "bisy_rmsd_se", MAX_ABS_DELTA_BISY_MEAN),
        ("lddt_pli", "lddt_pli_mean", "lddt_pli_se", MAX_ABS_DELTA_PLI_MEAN),
        ("lddt_lp", "lddt_lp_mean", "lddt_lp_se", MAX_ABS_DELTA_LP_MEAN),
    )
    cont_k = ("local", "official", "delta", "local_se", "official_se")
    for col, mk, sk, tol in cont_specs:
        ser = df_per_target[col].cast(pl.Float64)
        arr = np.asarray(ser.fill_null(math.nan).to_numpy(), dtype=np.float64)
        off_m, off_se = float(sc[mk]), float(sc[sk])
        if ser.null_count() > 0 or not bool(np.all(np.isfinite(arr))):
            errs.append(f"non-finite or null values in local {col}")
            cont_out[col] = dict(
                zip(cont_k, (math.nan, off_m, math.nan, math.nan, off_se), strict=True)
            )
            continue
        if not (math.isfinite(off_m) and math.isfinite(off_se)):
            errs.append(f"non-finite official leaderboard value for {col}")
            cont_out[col] = dict(
                zip(cont_k, (math.nan, off_m, math.nan, math.nan, off_se), strict=True)
            )
            continue
        loc_m, loc_se = float(np.mean(arr)), float(np.std(arr, ddof=1) / sqrt_n)
        delta = loc_m - off_m
        cont_out[col] = dict(zip(cont_k, (loc_m, off_m, delta, loc_se, off_se), strict=True))
        if not math.isfinite(delta) or abs(delta) > tol:
            errs.append(f"|delta {col}|={abs(delta):.6g} > {tol}")
    if errs:
        raise ValueError("Local vs official leaderboard parity failed: " + "; ".join(errs))
    return {
        "parity_verified": True,
        "n_targets": n,
        "binary_counts": bin_out,
        "continuous_means": cont_out,
    }
