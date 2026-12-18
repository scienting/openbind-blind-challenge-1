# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Corpus-wide, Track-2, and pharmacophore interaction recovery summaries for S5 vs. S10."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

TYPED_CLASSES: tuple[str, ...] = (
    "hbond",
    "hydrophobic",
    "salt_bridge",
    "halogen_bond",
    "pi_stack",
)
PHARM_FLAGS: tuple[str, ...] = (
    "asp129_salt_bridge",
    "asp129_hbond",
    "tyr161_pi_stack",
    "tyr161_hbond",
    "his51_pi_stack",
    "his51_hbond",
    "oxyanion_hbond",
    "ns2b_salt_bridge",
    "ns2b_hbond",
)


def _micro_prf(df: pl.DataFrame, prefix: str, cls_name: str) -> dict[str, Any]:
    """Compute corpus-level micro-pooled precision, recall, F1, Jaccard, and macro F1."""
    tp, fp, fn = (int(df[f"{prefix}_{cls_name}_{s}"].sum()) for s in ("tp", "fp", "fn"))
    f1_vals = df[f"{prefix}_{cls_name}_f1"].drop_nulls().to_numpy()
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": tp / float(tp + fp) if (tp + fp) > 0 else math.nan,
        "micro_recall": tp / float(tp + fn) if (tp + fn) > 0 else math.nan,
        "micro_f1": (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else math.nan,
        "micro_jaccard": tp / float(tp + fp + fn) if (tp + fp + fn) > 0 else math.nan,
        "macro_f1": float(np.mean(f1_vals)) if f1_vals.size else math.nan,
        "n_targets_defined": int(f1_vals.size),
    }


def _pharm_confusion(df: pl.DataFrame, prefix: str, flag: str) -> dict[str, Any]:
    """Compute binary TP/FP/FN/TN confusion matrix for a specific crystallographic pharmacophore."""
    exp_a = df[f"exp_{flag}"].to_numpy().astype(bool)
    prd_a = df[f"{prefix}_{flag}"].to_numpy().astype(bool)
    tp, fp = int(np.sum(exp_a & prd_a)), int(np.sum((~exp_a) & prd_a))
    fn, tn = int(np.sum(exp_a & (~prd_a))), int(np.sum((~exp_a) & (~prd_a)))
    return {
        "n_exp_positive": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / float(tp + fp) if (tp + fp) > 0 else math.nan,
        "recall": tp / float(tp + fn) if (tp + fn) > 0 else math.nan,
        "f1": (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else math.nan,
    }


def summarize_interaction_recovery(
    df_int: pl.DataFrame, df_per_target: pl.DataFrame, df_cf: pl.DataFrame
) -> dict[str, Any]:
    """Summarize corpus-wide, Track-2, and pharmacophore interaction recovery for S5 vs. S10."""
    joined = df_int.join(
        df_per_target.select(["target_id", "track", "selected_engine", "pass_official"]),
        on="target_id",
        how="inner",
    ).join(df_cf.select(["target_id", "outcome_2x2"]), on="target_id", how="inner")
    classes = ("contacts_4a", "typed_plif", *TYPED_CLASSES)
    subsets = (
        ("all_400", joined),
        ("Track-1", joined.filter(pl.col("track") == "Track-1")),
        ("Track-2", joined.filter(pl.col("track") == "Track-2")),
        ("s10_pass_official", joined.filter(pl.col("pass_official"))),
        ("s10_fail_official", joined.filter(~pl.col("pass_official"))),
        ("cofold_rescued", joined.filter(pl.col("outcome_2x2") == "cofold_rescued")),
        ("cofold_regressed", joined.filter(pl.col("outcome_2x2") == "cofold_regressed")),
    )
    by_subset: dict[str, Any] = {}
    for label, sub in subsets:
        d_plif = sub["delta_s10_minus_s5_plif_f1"].drop_nulls().to_numpy()
        s5_ds = sub["s5_delta_buried_sasa_a2"].to_numpy()
        s10_ds = sub["s10_delta_buried_sasa_a2"].to_numpy()
        by_subset[label] = {
            "n": sub.height,
            "s5": {c: _micro_prf(sub, "s5", c) for c in classes},
            "s10": {c: _micro_prf(sub, "s10", c) for c in classes},
            "mean_delta_s10_minus_s5_plif_f1": float(np.mean(d_plif)) if d_plif.size else math.nan,
            "s5_buried_sasa_mae_a2": float(np.mean(np.abs(s5_ds))) if sub.height else math.nan,
            "s5_buried_sasa_bias_a2": float(np.mean(s5_ds)) if sub.height else math.nan,
            "s10_buried_sasa_mae_a2": float(np.mean(np.abs(s10_ds))) if sub.height else math.nan,
            "s10_buried_sasa_bias_a2": float(np.mean(s10_ds)) if sub.height else math.nan,
        }
    t2 = joined.filter(pl.col("track") == "Track-2")
    key_pharm = {
        flag: {
            "s5": _pharm_confusion(joined, "s5", flag),
            "s10": _pharm_confusion(joined, "s10", flag),
            "track2_s5": _pharm_confusion(t2, "s5", flag),
            "track2_s10": _pharm_confusion(t2, "s10", flag),
        }
        for flag in PHARM_FLAGS
    }
    return {"by_subset": by_subset, "key_pharmacophores": key_pharm}
