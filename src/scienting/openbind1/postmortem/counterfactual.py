# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Paired pure-physics (S5) vs. hybrid co-folding (S10) counterfactual table builder."""

from __future__ import annotations

import dataclasses
import json
import math
import zipfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from rdkit import RDLogger

from scienting.openbind1 import scoring
from scienting.openbind1.postmortem.chem_utils import nonchiral_matches as _nonchiral_matches
from scienting.openbind1.postmortem.counterfactual_summary import (
    mcnemar_exact_p,
    summarize_physics_vs_cofold,
)
from scienting.openbind1.postmortem.evaluator import evaluate_all_targets
from scienting.openbind1.postmortem.types import (
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    TRIAGE_BISY_MAX_A,
    PostmortemConfig,
    PostmortemError,
    TargetEvalRecord,
)

__all__ = [
    "build_physics_vs_cofold_table",
    "compute_pose_to_pose_rmsd",
    "mcnemar_exact_p",
    "run_physics_vs_cofold_counterfactual",
    "summarize_physics_vs_cofold",
]

_S5_RENAMES: tuple[tuple[str, str], ...] = (
    ("bisy_rmsd_a", "s5_bisy_rmsd_a"),
    ("lddt_pli", "s5_lddt_pli"),
    ("lddt_lp", "s5_lddt_lp"),
    ("used_nonchiral_fallback", "s5_used_nonchiral_fallback"),
    ("lig_centroid_shift_a", "s5_lig_centroid_shift_a"),
    ("lig_internal_rmsd_a", "s5_lig_internal_rmsd_a"),
    ("lig_rotational_component_a", "s5_lig_rotational_component_a"),
    ("pred_pocket_ca_rmsd_a", "s5_pocket_ca_rmsd_a"),
    ("pred_pocket_heavy_rmsd_a", "s5_pocket_heavy_rmsd_a"),
    ("pred_tyr161_oh_err_a", "s5_tyr161_oh_err_a"),
    ("pred_asp129_od_err_a", "s5_asp129_od_err_a"),
    ("pred_loop157_159_ca_rmsd_a", "s5_loop157_159_ca_rmsd_a"),
    ("sub_quadrant", "s5_quadrant"),
    ("sub_tyr161_state", "s5_tyr161_state"),
    ("sub_asp129_rotamer", "s5_asp129_rotamer"),
)
_S10_META_COLS: tuple[str, ...] = (
    "target_id",
    "track",
    "unlocked",
    "selected_engine",
    "receptor_policy",
    "chiral_rebuilt_winner",
    "was_surgically_patched",
    "surgical_patch_rule",
    "tier_v2",
    "is_fragment",
    "heavy_atoms",
    "max_tan_holo",
    "mcs_s1_cov",
    "murcko_scaffold",
    "triage_tier",
    "P_hat_fail",
    "ENGINE_SPLIT_FLAG",
    "shared_cofold_blindspot_flag",
    "d_medoid_prot_of3_A",
    "selected_cal_conf",
    "exp_tyr161_state",
    "exp_asp129_rotamer",
    "exp_quadrant",
    "exp_subpocket_class",
)
_S10_RENAMES: tuple[tuple[str, str], ...] = (
    ("bisy_rmsd_a", "s10_bisy_rmsd_a"),
    ("lddt_pli", "s10_lddt_pli"),
    ("lddt_lp", "s10_lddt_lp"),
    ("pass_bisy_1p5", "s10_pass_bisy_1p5"),
    ("pass_bisy_2p0", "s10_pass_bisy_2p0"),
    ("pass_lddt_pli", "s10_pass_lddt_pli"),
    ("pass_official", "s10_pass_official"),
    ("lig_centroid_shift_a", "s10_lig_centroid_shift_a"),
    ("lig_internal_rmsd_a", "s10_lig_internal_rmsd_a"),
    ("lig_rotational_component_a", "s10_lig_rotational_component_a"),
    ("pred_pocket_ca_rmsd_a", "s10_pocket_ca_rmsd_a"),
    ("pred_pocket_heavy_rmsd_a", "s10_pocket_heavy_rmsd_a"),
    ("pred_tyr161_oh_err_a", "s10_tyr161_oh_err_a"),
    ("pred_asp129_od_err_a", "s10_asp129_od_err_a"),
    ("pred_loop157_159_ca_rmsd_a", "s10_loop157_159_ca_rmsd_a"),
    ("sub_quadrant", "s10_quadrant"),
    ("sub_tyr161_state", "s10_tyr161_state"),
    ("sub_asp129_rotamer", "s10_asp129_rotamer"),
    ("sub_matches_exp_quadrant", "s10_matches_exp_quadrant"),
    ("sub_matches_exp_tyr161", "s10_matches_exp_tyr161"),
    ("sub_matches_exp_asp129", "s10_matches_exp_asp129"),
)
_DELTA_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("s10_bisy_rmsd_a", "s5_bisy_rmsd_a", "delta_bisy_rmsd_a"),
    ("s10_lddt_pli", "s5_lddt_pli", "delta_lddt_pli"),
    ("s10_lddt_lp", "s5_lddt_lp", "delta_lddt_lp"),
    ("s10_lig_centroid_shift_a", "s5_lig_centroid_shift_a", "delta_centroid_shift_a"),
    ("s10_lig_internal_rmsd_a", "s5_lig_internal_rmsd_a", "delta_internal_rmsd_a"),
    (
        "s10_lig_rotational_component_a",
        "s5_lig_rotational_component_a",
        "delta_rotational_component_a",
    ),
    ("s10_pocket_heavy_rmsd_a", "s5_pocket_heavy_rmsd_a", "delta_pocket_heavy_rmsd_a"),
    ("s10_loop157_159_ca_rmsd_a", "s5_loop157_159_ca_rmsd_a", "delta_loop157_159_ca_rmsd_a"),
)


def _pose_rmsd_worker(task: tuple[str, str, str, str]) -> tuple[str, float]:
    """Compute binding-site-superposed heavy-atom BiSyRMSD between S5 and S10 poses."""
    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    tid, smi, pdb5, pdb10 = task
    st5, st10 = gemmi.read_pdb_string(pdb5), gemmi.read_pdb_string(pdb10)
    for st in (st5, st10):
        st.remove_alternative_conformations()
        for ch in st[0]:
            for res in ch:
                if (std := scoring._std_aa_name(res.name)) != res.name:
                    res.name = std
    m5, c5_raw = scoring.extract_ligand_mol_from_structure(st5, "LIG", smi)
    m10, c10_raw = scoring.extract_ligand_mol_from_structure(st10, "LIG", smi)
    c5, c10 = np.asarray(c5_raw, dtype=np.float64), np.asarray(c10_raw, dtype=np.float64)
    if not (np.all(np.isfinite(c5)) and np.all(np.isfinite(c10))):
        raise PostmortemError(f"Non-finite S5 or S10 ligand coordinates for {tid}")
    tr, _ = scoring._binding_site_superpose(st5, st10, c5, bs_radius=4.0, pred_lig_coords=c10)
    r_mat = np.array(tr.mat.tolist(), dtype=np.float64)
    t_vec = np.array([tr.vec.x, tr.vec.y, tr.vec.z], dtype=np.float64)
    c10_sup = c10 @ r_mat.T + t_vec
    matches = scoring._get_chiral_symmetry_matches(m5, m10) or _nonchiral_matches(m5, m10)
    if not matches:
        raise PostmortemError(f"Zero S5-vs-S10 ligand graph matches for {tid}")
    best = min(
        float(np.sqrt(np.mean(np.sum((c10_sup[list(m)] - c5) ** 2, axis=1)))) for m in matches
    )
    if not math.isfinite(best):
        raise PostmortemError(f"Non-finite S5-vs-S10 pose RMSD for {tid}")
    return tid, round(best, 6)


def compute_pose_to_pose_rmsd(
    *,
    target_smiles: Mapping[str, str],
    track1_physics_zip: Path,
    submission_zip: Path,
    workers: int = 8,
) -> dict[str, float]:
    """Compute binding-site-superposed BiSyRMSD between S5 and S10 predicted poses."""
    if not track1_physics_zip.is_file() or not submission_zip.is_file():
        raise PostmortemError("Missing Track-1 physics or submission archive for pose RMSD")
    tasks: list[tuple[str, str, str, str]] = []
    with (
        zipfile.ZipFile(track1_physics_zip, "r") as z5,
        zipfile.ZipFile(submission_zip, "r") as z10,
    ):
        m5_set, m10_set = set(z5.namelist()), set(z10.namelist())
        for tid in sorted(target_smiles):
            name = f"{tid}.pdb"
            if name not in m5_set or name not in m10_set:
                raise PostmortemError(f"Missing {name} in S5 or S10 archive")
            tasks.append(
                (
                    tid,
                    target_smiles[tid],
                    z5.read(name).decode("utf-8", errors="replace"),
                    z10.read(name).decode("utf-8", errors="replace"),
                )
            )
    if workers <= 1:
        return dict(_pose_rmsd_worker(t) for t in tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_pose_rmsd_worker, tasks))


def _load_s5_pb27_map(pb27_json: Path, expected_target_ids: set[str]) -> dict[str, bool]:
    """Load per-target PoseBusters v0.6.5 PB-27 pass flags for the frozen S5 trunk."""
    if not pb27_json.is_file():
        raise PostmortemError(f"Missing S5 PoseBusters PB-27 audit ledger: {pb27_json}")
    doc = json.loads(pb27_json.read_text(encoding="utf-8"))
    per_target = doc.get("per_target")
    if not isinstance(per_target, list):
        raise PostmortemError(f"Invalid S5 PB-27 ledger (missing per_target list): {pb27_json}")
    pb_map = {str(r["target_id"]): bool(r["pb_pass"]) for r in per_target}
    if set(pb_map) != expected_target_ids:
        raise PostmortemError(
            f"S5 PB-27 ledger target coverage mismatch: {len(pb_map)} vs {len(expected_target_ids)}"
        )
    return pb_map


def build_physics_vs_cofold_table(
    *,
    df_per_target: pl.DataFrame,
    s5_eval_records: list[TargetEvalRecord],
    pose_rmsd_map: Mapping[str, float],
    starting_map_csv: Path,
    s5_pb27_map: Mapping[str, bool],
) -> pl.DataFrame:
    """Build coordinate-free 400-target paired S5 pure-physics vs. S10 hybrid table."""
    s5_df = (
        pl.DataFrame([dataclasses.asdict(r) for r in s5_eval_records], infer_schema_length=None)
        .select([pl.col("target_id"), *[pl.col(src).alias(dst) for src, dst in _S5_RENAMES]])
        .with_columns(
            (pl.col("s5_bisy_rmsd_a") < OFFICIAL_BISY_MAX_A).alias("s5_pass_bisy_1p5"),
            (pl.col("s5_bisy_rmsd_a") < TRIAGE_BISY_MAX_A).alias("s5_pass_bisy_2p0"),
            (pl.col("s5_lddt_pli") > OFFICIAL_LDDT_PLI_MIN).alias("s5_pass_lddt_pli"),
            pl.col("target_id")
            .replace_strict(dict(s5_pb27_map), return_dtype=pl.Boolean)
            .alias("s5_pass_pb27"),
            pl.col("target_id")
            .replace_strict(dict(pose_rmsd_map), return_dtype=pl.Float64)
            .alias("rmsd_s5_s10_a"),
        )
        .with_columns(
            (
                pl.col("s5_pass_bisy_1p5") & pl.col("s5_pass_lddt_pli") & pl.col("s5_pass_pb27")
            ).alias("s5_pass_official")
        )
    )
    smap = pl.read_csv(starting_map_csv).select(
        [
            pl.col("molecule_name").alias("target_id"),
            pl.col("unlock_reasons").fill_null("none").cast(pl.String),
            pl.col("cliff_risk_3d").cast(pl.Float64),
        ]
    )
    s10_sel = df_per_target.select(
        [*_S10_META_COLS, *[pl.col(src).alias(dst) for src, dst in _S10_RENAMES]]
    )
    joined = (
        s10_sel.join(s5_df, on="target_id", how="inner")
        .join(smap, on="target_id", how="inner")
        .with_columns(
            pl.col("receptor_policy").str.contains("soak").alias("is_soaked_policy"),
            (pl.col("s5_quadrant") == pl.col("exp_quadrant")).alias("s5_matches_exp_quadrant"),
            (pl.col("s5_tyr161_state") == pl.col("exp_tyr161_state")).alias(
                "s5_matches_exp_tyr161"
            ),
            (pl.col("s5_asp129_rotamer") == pl.col("exp_asp129_rotamer")).alias(
                "s5_matches_exp_asp129"
            ),
            *[(pl.col(c10) - pl.col(c5)).alias(out) for c10, c5, out in _DELTA_PAIRS],
            (pl.col("s5_pass_official") | pl.col("s10_pass_official")).alias("oracle_either_pass"),
            pl.when(pl.col("s5_pass_official") & pl.col("s10_pass_official"))
            .then(pl.lit("both_pass"))
            .when((~pl.col("s5_pass_official")) & pl.col("s10_pass_official"))
            .then(pl.lit("cofold_rescued"))
            .when(pl.col("s5_pass_official") & (~pl.col("s10_pass_official")))
            .then(pl.lit("cofold_regressed"))
            .otherwise(pl.lit("both_fail"))
            .alias("outcome_2x2"),
            pl.when(
                pl.col("max_tan_holo").is_null() | pl.col("max_tan_holo").cast(pl.Float64).is_nan()
            )
            .then(pl.lit("unknown"))
            .when(pl.col("max_tan_holo") < 0.30)
            .then(pl.lit("<0.30"))
            .when(pl.col("max_tan_holo") < 0.40)
            .then(pl.lit("0.30-0.40"))
            .when(pl.col("max_tan_holo") < 0.50)
            .then(pl.lit("0.40-0.50"))
            .when(pl.col("max_tan_holo") < 0.65)
            .then(pl.lit("0.50-0.65"))
            .otherwise(pl.lit(">=0.65"))
            .alias("tan_bin"),
            pl.when(
                pl.col("rmsd_s5_s10_a").is_null()
                | pl.col("rmsd_s5_s10_a").cast(pl.Float64).is_nan()
            )
            .then(pl.lit("unknown"))
            .when(pl.col("rmsd_s5_s10_a") < 0.01)
            .then(pl.lit("identical_lt_0p01A"))
            .when(pl.col("rmsd_s5_s10_a") <= 1.50)
            .then(pl.lit("refinement_le_1p5A"))
            .when(pl.col("rmsd_s5_s10_a") <= 2.00)
            .then(pl.lit("shift_1p5_2p0A"))
            .otherwise(pl.lit("switch_gt_2p0A"))
            .alias("pose_displacement_bin"),
        )
        .sort("target_id")
    )
    if joined.height != df_per_target.height:
        raise PostmortemError(
            f"Paired counterfactual row mismatch: {joined.height} != {df_per_target.height}"
        )
    t1 = joined.filter(pl.col("selected_engine") == "track1_physics")
    if t1.height > 0:
        d_s = t1["delta_bisy_rmsd_a"].cast(pl.Float64)
        p_s = t1["rmsd_s5_s10_a"].cast(pl.Float64)
        if d_s.null_count() > 0 or p_s.null_count() > 0:
            raise PostmortemError("Track-1 verbatim Policy (c) parity violated: null drift values")
        d_arr = np.asarray(d_s.to_numpy(), dtype=np.float64)
        p_arr = np.asarray(p_s.to_numpy(), dtype=np.float64)
        if not (bool(np.all(np.isfinite(d_arr))) and bool(np.all(np.isfinite(p_arr)))):
            raise PostmortemError("Track-1 verbatim Policy (c) parity violated: non-finite drift")
        max_drift = float(np.max(np.abs(d_arr)))
        max_pose = float(np.max(p_arr))
        if max_drift > 1e-5 or max_pose > 1e-5:
            raise PostmortemError(
                f"Track-1 verbatim Policy (c) parity violated: "
                f"max |dBiSy|={max_drift:.6f} A, max pose RMSD={max_pose:.6f} A"
            )
    return joined


def run_physics_vs_cofold_counterfactual(
    *,
    config: PostmortemConfig,
    target_smiles: Mapping[str, str],
    df_per_target: pl.DataFrame,
    df_lb: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Evaluate Track-1 physics archive and build paired S5 vs. S10 table and summary."""
    s5_records = evaluate_all_targets(
        target_smiles=target_smiles,
        unblinded_dir=config.unblinded_dir,
        submission_zip=config.track1_physics_zip,
        ref_7h2o_pdb=config.ref_7h2o_pdb,
        workers=config.workers,
    )
    pose_rmsd = compute_pose_to_pose_rmsd(
        target_smiles=target_smiles,
        track1_physics_zip=config.track1_physics_zip,
        submission_zip=config.submission_zip,
        workers=config.workers,
    )
    s5_pb27_map = _load_s5_pb27_map(config.track1_physics_pb27_json, set(target_smiles))
    df_cf = build_physics_vs_cofold_table(
        df_per_target=df_per_target,
        s5_eval_records=s5_records,
        pose_rmsd_map=pose_rmsd,
        starting_map_csv=config.starting_map_csv,
        s5_pb27_map=s5_pb27_map,
    )
    summary = summarize_physics_vs_cofold(
        df_cf,
        df_lb,
        submission_leaderboard_json=config.submission_leaderboard_json,
        n_boot=config.n_boot,
        seed=config.seed,
    )
    return df_cf, summary
