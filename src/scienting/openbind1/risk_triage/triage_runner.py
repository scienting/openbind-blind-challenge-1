# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Blind-400 zero-leaderboard monotone GLM calibration and bootstrap aggregation runner."""

from __future__ import annotations

import json
import math
import pathlib
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from rdkit import DataStructs

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.calibration import (
    bootstrap_murcko_logistic_replicates,
    build_combined_feature_matrix,
    classify_prospective_tier,
    format_risk_drivers,
    select_lambda_and_conformal,
)
from scienting.openbind1.risk_triage.corpus import load_p4322_holo_corpus
from scienting.openbind1.risk_triage.geometry import ZeroLeaderboardTracker, ligand_size_bin
from scienting.openbind1.risk_triage.glms import (
    fit_monotone_glm_set,
    predict_monotone_glms,
    sigmoid,
    standardize_features,
)
from scienting.openbind1.risk_triage.holo_kernel import (
    eval_holo_kernel_for_target,
    fit_holo_cluster_kernel,
    morgan_fp,
    murcko_scaffolds,
)
from scienting.openbind1.risk_triage.loso_bootstrap import (
    aggregate_track2_with_bootstrap,
    sample_holo_lp_mixture,
)
from scienting.openbind1.risk_triage.pocket_lddt import (
    build_canonical_receptor_template,
    compute_pocket_mask_for_ligand,
    fast_lddt_lp_cached,
    project_receptor_to_cache,
)
from scienting.openbind1.risk_triage.triage_manifest import (
    maybe_round,
    write_triage_csv_and_manifest,
)


def _holo_lp_for_blind_target(
    args: tuple[int, str, str, list[str]],
) -> tuple[int, NDArray[np.float64]]:
    idx, smiles, sub_pdb_str, medoid_pdbs = args
    sub_st = gemmi.read_pdb_string(sub_pdb_str)
    rec_dimer = scoring.extract_active_heterodimer(sub_st)
    sub_mol, _ = scoring.extract_ligand_mol_from_structure(sub_st, "LIG", smiles)
    pmask = compute_pocket_mask_for_ligand(rec_dimer, sub_mol, radius_aa=6.0)
    pcache = build_canonical_receptor_template(rec_dimer, pmask)
    mc, mp = project_receptor_to_cache(rec_dimer, pcache)
    ell = np.empty(len(medoid_pdbs), dtype=np.float64)
    for slot, mpdb in enumerate(medoid_pdbs):
        rc, rp = project_receptor_to_cache(gemmi.read_pdb_string(mpdb), pcache)
        ell[slot] = fast_lddt_lp_cached(rc, rp, mc, mp, pcache)
    return idx, ell


def run_blind400_calibration_and_triage(
    *,
    cache_dir: pathlib.Path,
    bench142_report: pathlib.Path,
    bench142_csv: pathlib.Path,
    holo_catalog: pathlib.Path,
    plasticity_parquet: pathlib.Path,
    receptors_dir: pathlib.Path,
    aligned_ligands_dir: pathlib.Path,
    ref_7h2o_pdb: pathlib.Path,
    sym_wall_pdb: pathlib.Path,
    submission_zip: pathlib.Path,
    submission_telemetry: pathlib.Path,
    blind_triage_csv: pathlib.Path,
    ligand_prep_csv: pathlib.Path,
    out_csv: pathlib.Path,
    out_manifest: pathlib.Path,
    tracker: ZeroLeaderboardTracker,
    n_boot: int = 1000,
    n_workers: int = 10,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Calibrate Bench-142 GLMs and write Blind-400 prospective risk triage CSV + manifest."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    b_df = pd.read_parquet(cache_dir / "bench142_gnina_features.parquet")
    g_df = (
        pd.read_parquet(cache_dir / "blind400_gnina_features.parquet")
        .sort_values("idx")
        .reset_index(drop=True)
    )
    l_df = pd.read_parquet(cache_dir / "blind400_track2_loso.parquet").set_index("target_id")
    b142_meta = pd.read_csv(bench142_csv)
    triage = pd.read_csv(blind_triage_csv).set_index("molecule_name")
    lp_tel = pd.read_csv(ligand_prep_csv)
    lp_b400 = lp_tel[lp_tel["dataset"] == "blind400"].set_index("ligand_id")
    tel_json = json.loads(submission_telemetry.read_text(encoding="utf-8"))
    per_t = {str(r["target_id"]): r for r in tel_json["per_target"]}

    corpus = load_p4322_holo_corpus(
        holo_catalog,
        plasticity_parquet,
        receptors_dir,
        aligned_ligands_dir,
        ref_7h2o_pdb,
        sym_wall_pdb,
        n_workers=n_workers,
    )
    n_holo = len(corpus.records)
    full_kernel = fit_holo_cluster_kernel(
        corpus.lp_matrix, corpus.quadrants, np.arange(n_holo, dtype=np.int32), target_k=32
    )
    medoid_pdbs = [str(corpus.records[int(m)]["pdb_str"]) for m in full_kernel.medoid_global_idx]
    r05_full = float(np.quantile([hr["rvdw"] for hr in corpus.records], 0.05))
    c10_full = {
        bn: float(
            np.quantile(
                [
                    hr["s1_den"]
                    for hr in corpus.records
                    if ligand_size_bin(int(hr["n_heavy"])) == bn
                ],
                0.10,
            )
        )
        for bn in ("le15", "16_25", "gt25")
    }

    pdb_by_tid: dict[str, str] = {}
    with zipfile.ZipFile(submission_zip, "r") as zf:
        zmap = {pathlib.Path(n).stem: n for n in zf.namelist() if n.endswith(".pdb")}
        for tid in g_df["target_id"]:
            pdb_by_tid[str(tid)] = zf.read(zmap[str(tid)]).decode("utf-8")

    lp_tasks = [
        (i, str(triage.loc[str(tid), "smiles"]), pdb_by_tid[str(tid)], medoid_pdbs)
        for i, tid in enumerate(g_df["target_id"])
    ]
    ell_b400 = np.zeros((len(g_df), len(medoid_pdbs)), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, ell in ex.map(_holo_lp_for_blind_target, lp_tasks):
            ell_b400[idx] = ell

    n_b400 = len(g_df)
    mu_lp, var_lp, neff_arr = (np.zeros(n_b400) for _ in range(3))
    alpha_list: list[NDArray[np.float64]] = []
    f1, f2, f3, f4, g1, g2, max_tan_arr, mcs_arr = (np.zeros(n_b400) for _ in range(8))
    for i, r in enumerate(g_df.itertuples(index=False)):
        tid = str(r.target_id)
        tv = np.asarray(
            DataStructs.BulkTanimotoSimilarity(
                morgan_fp(str(triage.loc[tid, "smiles"])), corpus.fps
            ),
            dtype=np.float64,
        )
        mu_i, var_i, a_i, nf_i = eval_holo_kernel_for_target(
            tv, ell_b400[i], full_kernel, gamma_lp=8.0
        )
        mu_lp[i], var_lp[i], neff_arr[i] = mu_i, var_i, nf_i
        alpha_list.append(a_i)
        max_tan_arr[i] = float(np.max(tv))
        raw_mcs = triage.loc[tid, "mcs_s1_cov"]
        mcs_arr[i] = float(raw_mcs) if pd.notna(raw_mcs) else 0.0
        dual_p = (
            1.0
            if (tid in lp_b400.index and bool(lp_b400.loc[tid, "needs_dual_protomer_tracking"]))
            else 0.0
        )
        ch_u = 0.0
        if tid in lp_b400.index:
            ncu = lp_b400.loc[tid, "n_chiral_unspecified"]
            neu = lp_b400.loc[tid, "n_ez_unspecified"]
            if (pd.notna(ncu) and int(ncu) > 0) or (pd.notna(neu) and int(neu) > 0):
                ch_u = 1.0
        f1[i], f2[i] = 1.0 - mu_i, max(0.0, r05_full - float(r.rvdw))
        f3[i] = max(0.0, c10_full[ligand_size_bin(int(r.n_heavy))] - float(r.s1_den))
        f4[i], g1[i] = 0.5 * dual_p + 0.5 * ch_u, 1.0 - max_tan_arr[i]
        g2[i] = math.log1p(int(r.n_rot)) * (1.0 - mcs_arr[i])

    for col, arr in (("f1", f1), ("f2", f2), ("f3", f3), ("f4", f4), ("g1", g1), ("g2", g2)):
        g_df[col] = arr

    x_b142, x_b400 = build_combined_feature_matrix(b_df), build_combined_feature_matrix(g_df)
    yf, yb, yp = (b_df[c].to_numpy(dtype=np.float64) for c in ("y_fail", "bisy", "pli"))
    folds = b_df["fold"].to_numpy(dtype=np.int64)
    best_lam, q_logr, q_pli = select_lambda_and_conformal(x_b142, yf, yb, yp, folds)
    full_mod = fit_monotone_glm_set(x_b142, yf, yb, yp, f4_col=3, lam=best_lam)

    x_clean = np.zeros((1, x_b142.shape[1]), dtype=np.float64)
    x_clean[0, 0] = float(np.median(x_b142[:, 0]))
    x_clean[0, 6:] = np.median(x_b142[yf == 0.0, 6:], axis=0)
    z_clean = standardize_features(x_clean, full_mod)[0]
    z_b142, z_b400 = standardize_features(x_b142, full_mod), standardize_features(x_b400, full_mod)
    z_pg = z_b400.copy()
    z_pg[:, 4:6] = z_clean[4:6]

    scafs = [murcko_scaffolds(str(s))[0] for s in b142_meta["smiles"]]
    b0_bt, b_bt = bootstrap_murcko_logistic_replicates(
        z_b142, yf, scafs, full_mod, n_boot=n_boot, rng=rng
    )
    p_t1, r_t1, s_t1 = predict_monotone_glms(full_mod, x_b400)
    p_ref = float(sigmoid(np.array([full_mod.beta0 + float(z_clean @ full_mod.beta)]))[0])
    r_ref = float(np.exp(np.clip(full_mod.alpha0 + float(z_clean @ full_mod.alpha), -15.0, 10.0)))
    s_ref = float(sigmoid(np.array([full_mod.gamma0 - float(z_clean @ full_mod.gamma)]))[0])
    p_pg = sigmoid(full_mod.beta0 + z_pg @ full_mod.beta)
    r_pg = np.exp(np.clip(full_mod.alpha0 + z_pg @ full_mod.alpha, -15.0, 10.0))
    s_pg = sigmoid(full_mod.gamma0 - z_pg @ full_mod.gamma)
    p_exc = np.clip((p_pg - p_ref) / max(1e-6, 1.0 - p_ref), 0.0, 1.0)
    dr_exc = np.maximum(0.0, r_pg - r_ref)
    dpli_exc = np.clip((s_ref - s_pg) / max(1e-6, s_ref), 0.0, 1.0)
    p_t1_bt = sigmoid(b0_bt[:, None] + b_bt @ z_b400.T)
    p_pg_bt = sigmoid(b0_bt[:, None] + b_bt @ z_pg.T)
    p_ref_bt = sigmoid(b0_bt + b_bt @ z_clean)
    p_exc_bt = np.clip(
        (p_pg_bt - p_ref_bt[:, None]) / np.maximum(1e-6, 1.0 - p_ref_bt[:, None]), 0.0, 1.0
    )

    out_rows: list[dict[str, Any]] = []
    for i, r in enumerate(g_df.itertuples(index=False)):
        tid, track = str(r.target_id), str(r.track)
        lp_dr = sample_holo_lp_mixture(
            ell_b400[i], alpha_list[i], float(neff_arr[i]), full_kernel, n_boot=n_boot, rng=rng
        )
        g_dis = bool(
            (not bool(r.gnina_ok))
            or float(r.sub_cnn_raw) < 0.50
            or float(r.min_mode_bisy) >= 2.50
            or float(r.delta_vina_gap) >= 1.50
            or float(r.sub_min_rmsd) >= 1.00
        )
        c_amb = bool(f4[i] > 0.0)
        if track == "Track-1":
            p_h = float(p_t1[i])
            p_lo, p_hi = (
                float(x) for x in np.quantile(p_t1_bt[:, i], [0.05, 0.95], method="weibull")
            )
            r_h = float(r_t1[i])
            r_lo = max(0.0, (1.0 + r_h) * math.exp(-q_logr) - 1.0)
            r_hi = (1.0 + r_h) * math.exp(q_logr) - 1.0
            s_h = float(s_t1[i])
            s_lo, s_hi = max(0.0, s_h - q_pli), min(1.0, s_h + q_pli)
            lp_h = float(mu_lp[i])
            lp_lo, lp_hi = (float(x) for x in np.quantile(lp_dr, [0.05, 0.95], method="weibull"))
            mnar = "TRACK1_GNINA_VINA_ORACLE"
            ep = eo = qlp = pens = rens = pliens = float("nan")
            n_ptx = n_of3 = 0
            e_split = p_conf = False
        else:
            lr = l_df.loc[tid]
            we = str(lr["winner_engine"]) if pd.notna(lr["winner_engine"]) else None
            wc = int(lr["winner_cluster_idx"]) if pd.notna(lr["winner_cluster_idx"]) else None
            t2 = aggregate_track2_with_bootstrap(
                json.loads(str(lr["ptx_clusters_json"])),
                json.loads(str(lr["of3_clusters_json"])),
                we,
                wc,
                p_exc_bt[:, i],
                np.full(n_boot, dr_exc[i]),
                np.full(n_boot, dpli_exc[i]),
                r_t1=float(r_t1[i]),
                s_t1=float(s_t1[i]),
                mu_lp_holo=float(mu_lp[i]),
                sigma_lp_tot_sq=float(var_lp[i]),
                lp_holo_draws=lp_dr,
                rng=rng,
            )
            p_h, (p_lo, p_hi) = t2.p_hat_fail, t2.p_fail_ci90
            r_h, (r_lo, r_hi) = t2.bisy_hat, t2.bisy_pi90
            s_h, (s_lo, s_hi) = t2.pli_hat, t2.pli_pi90
            lp_h, (lp_lo, lp_hi) = t2.lp_hat, t2.lp_pi90
            mnar, ep, eo, qlp = t2.mnar_status, t2.e_ptx_f, t2.e_of3_f, t2.q_lp_ens
            pens = 0.5 * (ep + eo)
            rens = max(0.0, r_h - float(dr_exc[i]))
            pliens = s_h / max(1e-6, 1.0 - float(dpli_exc[i])) if dpli_exc[i] < 0.99 else s_h
            n_ptx = max(
                0, int(lr["n_ptx_seeds"]) - (1 if we == "protenix" and wc is not None else 0)
            )
            n_of3 = max(
                0, int(lr["n_of3_seeds"]) - (1 if we == "openfold3" and wc is not None else 0)
            )
            e_split = bool(
                abs(ep - eo) > 0.30 or mnar in {"SINGLE_ENGINE_COLLAPSE", "DUAL_ENGINE_COLLAPSE"}
            )
            p_conf = bool(abs(qlp - float(mu_lp[i])) > 0.08)

        tier = classify_prospective_tier(
            p_hat=p_h,
            p_lo=p_lo,
            p_hi=p_hi,
            bisy_hat=r_h,
            pli_hat=s_h,
            mnar_status=mnar,
            engine_split=e_split,
            pocket_conflict=p_conf,
            gnina_disagree=g_dis,
        )
        out_rows.append(
            {
                "target_id": tid,
                "track": track,
                "receptor_policy": str(r.receptor_policy),
                "triage_tier": tier,
                "P_hat_fail": round(p_h, 5),
                "P_fail_lo90": round(p_lo, 5),
                "P_fail_hi90": round(p_hi, 5),
                "BiSyRMSD_hat": round(r_h, 4),
                "BiSyRMSD_lo90": round(r_lo, 4),
                "BiSyRMSD_hi90": round(r_hi, 4),
                "lDDT_PLI_hat": round(s_h, 4),
                "lDDT_PLI_lo90": round(s_lo, 4),
                "lDDT_PLI_hi90": round(s_hi, 4),
                "lDDT_LP_hat": round(lp_h, 4),
                "lDDT_LP_lo90": round(lp_lo, 4),
                "lDDT_LP_hi90": round(lp_hi, 4),
                "sub_cnn_raw": maybe_round(float(r.sub_cnn_raw), 4),
                "sub_cnnaff_raw": maybe_round(float(r.sub_cnnaff_raw), 4),
                "sub_vina_raw": maybe_round(float(r.sub_vina_raw), 3),
                "sub_vina_min": maybe_round(float(r.sub_vina_min), 3),
                "sub_min_rmsd": maybe_round(float(r.sub_min_rmsd), 3),
                "top1_cnn_score": maybe_round(float(r.top1_cnn_score), 4),
                "top1_cnn_bisy": maybe_round(float(r.top1_cnn_bisy), 3),
                "top1_vina_score": maybe_round(float(r.top1_vina_score), 3),
                "min_mode_bisy": maybe_round(float(r.min_mode_bisy), 3),
                "gnina_ens_bisy": maybe_round(float(r.gnina_ens_bisy), 3),
                "gnina_ens_pli": maybe_round(float(r.gnina_ens_pli), 4),
                "vina_ens_bisy": maybe_round(float(r.vina_ens_bisy), 3),
                "vina_ens_pli": maybe_round(float(r.vina_ens_pli), 4),
                "delta_vina_gap": maybe_round(float(r.delta_vina_gap), 3),
                "delta_cnn_gap": maybe_round(float(r.delta_cnn_gap), 4),
                "E_PTX_F": maybe_round(ep, 4),
                "E_OF3_F": maybe_round(eo, 4),
                "p_ens_loso": maybe_round(pens, 4),
                "r_ens_loso": maybe_round(rens, 4),
                "pli_ens_loso": maybe_round(pliens, 4),
                "q_lp_ens": maybe_round(qlp, 4),
                "mu_LP_holo": round(float(mu_lp[i]), 4),
                "p_phys_gnina_exc": round(float(p_exc[i]), 4),
                "n_ptx_loso": n_ptx,
                "n_of3_loso": n_of3,
                "mnar_status": mnar,
                "max_tan_holo": round(float(max_tan_arr[i]), 4),
                "mcs_s1_cov": round(float(mcs_arr[i]), 4),
                "rvdw_heavy_env": round(float(r.rvdw), 4),
                "ENGINE_SPLIT_FLAG": e_split,
                "GNINA_DISAGREE_FLAG": g_dis,
                "POCKET_CONFLICT_FLAG": p_conf,
                "CHEM_AMBIGUITY_FLAG": c_amb,
                "CHIRAL_REBUILT_WINNER_FLAG": bool(per_t[tid].get("chiral_rebuilt_winner", False)),
                "n_cofold_chiral_rebuilt": int(per_t[tid].get("n_poses_chiral_rebuilt", 0) or 0),
                "primary_risk_driver": format_risk_drivers(
                    track=track,
                    engine_split=e_split,
                    e_ptx_f=ep,
                    e_of3_f=eo,
                    p_ens_loso=pens,
                    gnina_disagree=g_dis,
                    sub_cnn_raw=float(r.sub_cnn_raw),
                    min_mode_bisy=float(r.min_mode_bisy),
                    delta_vina_gap=float(r.delta_vina_gap),
                    max_tan=float(max_tan_arr[i]),
                    f2_val=float(f2[i]),
                    rvdw=float(r.rvdw),
                    pocket_conflict=p_conf,
                    q_lp_ens=qlp,
                    mu_lp=float(mu_lp[i]),
                    chem_ambig=c_amb,
                ),
            }
        )

    return write_triage_csv_and_manifest(
        out_rows=out_rows,
        out_csv=out_csv,
        out_manifest=out_manifest,
        submission_zip=submission_zip,
        bench142_report=bench142_report,
        leaderboard_access_count=tracker.access_count,
        best_lam=best_lam,
        q_logr=q_logr,
        q_pli=q_pli,
        p_pg_ref=p_ref,
        wall_s=time.perf_counter() - t0,
    )
