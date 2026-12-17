# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Post-hoc Bench-142 GNINA+Vina strict Murcko-scaffold OOF diagnostic extractor.

Strictly post-hoc diagnostic: GNINA and Vina poses are NEVER candidate poses in submission assembly.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import time
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.calibration import (
    build_combined_feature_matrix,
    compute_raw_signal_diagnostics,
    eval_nested_murcko_oof_suite,
)
from scienting.openbind1.risk_triage.corpus import (
    load_p4322_holo_corpus,
    load_ref_dimer_and_ca,
    run_cached_pool,
    sanitize_json_value,
)
from scienting.openbind1.risk_triage.geometry import (
    ZeroLeaderboardTracker,
    compute_heavy_physical_geometry,
    extract_wall_heavy,
    ligand_size_bin,
)
from scienting.openbind1.risk_triage.glms import compute_auroc, safe_spearman
from scienting.openbind1.risk_triage.gnina_oracle import run_gnina_oracle_single
from scienting.openbind1.risk_triage.holo_kernel import (
    build_strict_murcko_folds,
    eval_holo_kernel_for_target,
    fit_holo_cluster_kernel,
    morgan_fp,
    murcko_scaffolds,
)
from scienting.openbind1.risk_triage.mcs_transfer import build_3d_invariant_template_pose
from scienting.openbind1.risk_triage.pocket_lddt import (
    build_canonical_receptor_template,
    compute_pocket_mask_for_ligand,
    fast_lddt_lp_cached,
    project_receptor_to_cache,
)
from scienting.openbind1.risk_triage.types import GninaOracleConfig


def compute_permutation_p_value(
    perm_stats: NDArray[np.float64],
    observed: float,
) -> float:
    """Return Phipson & Smyth (2010) Monte Carlo permutation p-value ``(b + 1) / (B + 1)``.

    Args:
        perm_stats: 1D array of null permutation test statistics.
        observed: Observed test statistic evaluated on unpermuted labels.

    Returns:
        Strictly positive finite-sample permutation p-value in ``(0, 1]``.

    Raises:
        ValueError: If ``perm_stats`` is not a non-empty 1D array.
    """
    if perm_stats.ndim != 1 or len(perm_stats) == 0:
        msg = f"perm_stats must be a non-empty 1D array, got shape {perm_stats.shape}"
        raise ValueError(msg)
    # Phipson & Smyth (2010), Stat. Appl. Genet. Mol. Biol. 9(1):39: (b + 1) / (B + 1)
    return float((int(np.sum(perm_stats >= observed)) + 1) / (len(perm_stats) + 1))


def _bench142_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        b_idx,
        target_id,
        smiles,
        f4_val,
        n_rot,
        n_heavy,
        nat_pdb_s,
        nat_sdf_s,
        tmpl_pdb,
        tmpl_sdf,
        best_tan,
        seed,
        ref_s,
        wall_s,
        g_cfg_d,
    ) = args
    _, ref_ca = load_ref_dimer_and_ca(pathlib.Path(ref_s))
    wall_xyz, wall_vdw = extract_wall_heavy(pathlib.Path(wall_s))
    nat_st = gemmi.read_structure(nat_pdb_s)
    nat_mol = Chem.SDMolSupplier(nat_sdf_s, removeHs=True)[0]
    tmpl_st = gemmi.read_pdb_string(tmpl_pdb)
    tmpl_mol = Chem.MolFromMolBlock(tmpl_sdf, removeHs=True)

    pred_mol, mcs_cov, mcs_s = build_3d_invariant_template_pose(
        smiles, tmpl_mol, tmpl_st, ref_ca, wall_xyz, wall_vdw, seed=seed
    )
    rvdw, s1_den, tot_den = compute_heavy_physical_geometry(
        tmpl_st, pred_mol, ref_ca, wall_xyz, wall_vdw
    )
    bisy, pli = scoring.compute_bisy_rmsd_and_lddt_pli(
        nat_st, nat_mol, tmpl_st, pred_mol, bs_radius=4.0, add_mdl_contacts=True
    )
    pmask = compute_pocket_mask_for_ligand(nat_st, nat_mol, radius_aa=6.0)
    pcache = build_canonical_receptor_template(nat_st, pmask)
    rc, rp = project_receptor_to_cache(nat_st, pcache)
    mc, mp = project_receptor_to_cache(tmpl_st, pcache)
    lp = fast_lddt_lp_cached(rc, rp, mc, mp, pcache)

    g_sum = run_gnina_oracle_single(
        tmpl_st, pred_mol, smiles, config=GninaOracleConfig(**g_cfg_d), seed=seed
    )
    g_dict = dataclasses.asdict(g_sum)
    oracle_bisy = float("nan")
    oracle_pli = float("nan")
    top1_blk = g_dict.pop("top1_cnn_mol_block", "")
    if g_sum.gnina_ok and top1_blk:
        top1_mol = Chem.MolFromMolBlock(top1_blk, removeHs=True)
        if top1_mol is not None:
            ob, op = scoring.compute_bisy_rmsd_and_lddt_pli(
                nat_st, nat_mol, tmpl_st, top1_mol, bs_radius=4.0, add_mdl_contacts=True
            )
            oracle_bisy, oracle_pli = float(ob), float(np.clip(op, 0.0, 1.0))

    row: dict[str, Any] = {
        "b_idx": b_idx,
        "target_id": target_id,
        "n_heavy": n_heavy,
        "n_rot": n_rot,
        "f4": f4_val,
        "best_tan": best_tan,
        "mcs_cov": mcs_cov,
        "mcs_s": mcs_s,
        "rvdw": rvdw,
        "s1_den": s1_den,
        "tot_den": tot_den,
        "bisy": float(bisy),
        "pli": float(np.clip(pli, 0.0, 1.0)),
        "lp": float(np.clip(lp, 0.0, 1.0)),
        "y_fail": 1.0 if (bisy >= 2.0 or pli <= 0.80) else 0.0,
        "oracle_vs_nat_bisy": oracle_bisy,
        "oracle_vs_nat_pli": oracle_pli,
        "pred_sdf_block": Chem.MolToMolBlock(pred_mol),
    }
    row.update(g_dict)
    return row


def run_bench142_oof_extraction(
    *,
    bench142_csv: pathlib.Path,
    native_complexes_dir: pathlib.Path,
    native_ligands_dir: pathlib.Path,
    holo_catalog: pathlib.Path,
    plasticity_parquet: pathlib.Path,
    receptors_dir: pathlib.Path,
    aligned_ligands_dir: pathlib.Path,
    ref_7h2o_pdb: pathlib.Path,
    sym_wall_pdb: pathlib.Path,
    ligand_prep_csv: pathlib.Path,
    cache_dir: pathlib.Path,
    out_report_json: pathlib.Path,
    gnina_config: GninaOracleConfig,
    tracker: ZeroLeaderboardTracker,
    n_workers: int = 10,
) -> dict[str, Any]:
    """Run strict Murcko-scaffold OOF GNINA+Vina diagnostic benchmark on ZIKV-Bench-142."""
    t0 = time.perf_counter()
    corpus = load_p4322_holo_corpus(
        holo_catalog,
        plasticity_parquet,
        receptors_dir,
        aligned_ligands_dir,
        ref_7h2o_pdb,
        sym_wall_pdb,
        n_workers=n_workers,
    )
    b142 = pd.read_csv(bench142_csv)
    lp_tel = pd.read_csv(ligand_prep_csv)
    lp_b142 = (
        lp_tel[lp_tel["dataset"] != "blind400"]
        .set_index("ligand_id")["needs_dual_protomer_tracking"]
        .to_dict()
    )
    b_scafs = [murcko_scaffolds(str(s)) for s in b142["smiles"]]
    b_fps = [morgan_fp(str(s)) for s in b142["smiles"]]
    b_folds = build_strict_murcko_folds(b_scafs, n_folds=5)
    h_by_f = {
        f: np.asarray(
            [
                h
                for h, (he, hg) in enumerate(corpus.scaffolds)
                if he not in {b_scafs[i][0] for i in np.where(b_folds == f)[0]}
                and hg not in {b_scafs[i][1] for i in np.where(b_folds == f)[0]}
            ],
            dtype=np.int32,
        )
        for f in range(5)
    }
    tan_m = np.array(
        [DataStructs.BulkTanimotoSimilarity(fp, corpus.fps) for fp in b_fps], dtype=np.float64
    )
    best_h_arr = np.zeros(len(b142), dtype=np.int32)
    g_cfg_d = dataclasses.asdict(gnina_config)
    tasks: list[tuple[Any, ...]] = []
    for bi, row in enumerate(b142.itertuples(index=False)):
        ht = h_by_f[int(b_folds[bi])]
        bh = int(ht[int(np.argmax(tan_m[bi, ht]))])
        best_h_arr[bi] = bh
        npdb = native_complexes_dir / f"{row.target_id}.pdb"
        npdb = npdb if npdb.is_file() else (receptors_dir / f"{row.pdb_id}.pdb")
        nsdf = native_ligands_dir / f"{row.target_id}.sdf"
        nsdf = nsdf if nsdf.is_file() else (aligned_ligands_dir / f"{row.target_id}.sdf")
        if not npdb.is_file() or not nsdf.is_file():
            msg = f"Missing Bench-142 native structure/ligand for {row.target_id}: {npdb}, {nsdf}"
            raise FileNotFoundError(msg)
        mt = Chem.MolFromSmiles(str(row.smiles))
        n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(mt)) if mt is not None else 0
        f4_v = 0.5 if bool(lp_b142.get(str(row.target_id), False)) else 0.0
        tasks.append(
            (
                bi,
                str(row.target_id),
                str(row.smiles),
                f4_v,
                n_rot,
                int(row.heavy_atoms),
                str(npdb),
                str(nsdf),
                corpus.records[bh]["pdb_str"],
                corpus.records[bh]["sdf_block"],
                float(tan_m[bi, bh]),
                42 + bi,
                str(ref_7h2o_pdb),
                str(sym_wall_pdb),
                g_cfg_d,
            )
        )

    t_dk = time.perf_counter()
    results = run_cached_pool(
        cache_dir / "bench142_gnina_cache.jsonl",
        "b_idx",
        tasks,
        _bench142_worker,
        n_workers=n_workers,
    )
    dock_s = time.perf_counter() - t_dk

    mu_lp_oof = np.zeros(len(results), dtype=np.float64)
    for f in range(5):
        ht = h_by_f[f]
        kf = fit_holo_cluster_kernel(corpus.lp_matrix, corpus.quadrants, ht, target_k=32)
        r05 = float(np.quantile([corpus.records[h]["rvdw"] for h in ht], 0.05))
        c10 = {
            bn: float(
                np.quantile(
                    [
                        corpus.records[h]["s1_den"]
                        for h in ht
                        if ligand_size_bin(int(corpus.records[h]["n_heavy"])) == bn
                    ],
                    0.10,
                )
            )
            for bn in ("le15", "16_25", "gt25")
        }
        for bi in np.where(b_folds == f)[0]:
            d = results[bi]
            tst = corpus.structures[int(best_h_arr[bi])]
            pmol = Chem.MolFromMolBlock(str(d["pred_sdf_block"]), removeHs=True)
            pc = build_canonical_receptor_template(
                tst, compute_pocket_mask_for_ligand(tst, pmol, radius_aa=6.0)
            )
            tc, tp = project_receptor_to_cache(tst, pc)
            ell = np.array(
                [
                    fast_lddt_lp_cached(
                        *project_receptor_to_cache(corpus.structures[int(m)], pc), tc, tp, pc
                    )
                    for m in kf.medoid_global_idx
                ],
                dtype=np.float64,
            )
            mu_lp, _, _, _ = eval_holo_kernel_for_target(tan_m[bi], ell, kf, gamma_lp=8.0)
            mu_lp_oof[bi] = mu_lp
            d.update(
                {
                    "fold": f,
                    "mu_lp_oof": float(mu_lp),
                    "f1": float(1.0 - mu_lp),
                    "f2": float(max(0.0, r05 - float(d["rvdw"]))),
                    "f3": float(
                        max(0.0, c10[ligand_size_bin(int(d["n_heavy"]))] - float(d["s1_den"]))
                    ),
                    "g1": float(1.0 - float(np.max(tan_m[bi, ht]))),
                    "g2": float(math.log1p(int(d["n_rot"])) * (1.0 - float(d["mcs_cov"]))),
                }
            )
            d.pop("pred_sdf_block", None)

    df = pd.DataFrame(results)
    df.to_parquet(cache_dir / "bench142_gnina_features.parquet", index=False)
    yf, yb, yp, yl = (df[c].to_numpy(dtype=np.float64) for c in ("y_fail", "bisy", "pli", "lp"))
    xc = build_combined_feature_matrix(df)
    rs = eval_nested_murcko_oof_suite(xc[:, :6], 3, b_folds, yf, yb, yp)
    rg = eval_nested_murcko_oof_suite(xc[:, 6:], -1, b_folds, yf, yb, yp)
    rc_m = eval_nested_murcko_oof_suite(xc, 3, b_folds, yf, yb, yp)
    rng = np.random.default_rng(20261216)
    p_aucs = np.array([compute_auroc(rng.permutation(yf), rc_m["oof_p"]) for _ in range(1000)])
    ob = df["oracle_vs_nat_bisy"].dropna().to_numpy(dtype=np.float64)
    op = df["oracle_vs_nat_pli"].dropna().to_numpy(dtype=np.float64)
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "strictly_diagnostic_not_candidate_poses": True,
        "n_targets": len(df),
        "gnina_ok_count": int(df["gnina_ok"].sum()),
        "dock_wall_s": dock_s,
        "total_wall_s": time.perf_counter() - t0,
        "leaderboard_file_accessed": tracker.access_count,
        "bench142_fail_rate": float(np.mean(yf)),
        "gnina_oracle_self_accuracy_diagnostic": {
            "median_bisy_vs_crystal": float(np.median(ob)) if len(ob) else None,
            "frac_lt_2A": float(np.mean(ob < 2.0)) if len(ob) else None,
            "frac_success_2A_080": float(np.mean((ob < 2.0) & (op > 0.80))) if len(ob) else None,
        },
        "raw_zero_param_signals": compute_raw_signal_diagnostics(df, yf, yb, yp),
        "models_strict_murcko_oof": {
            "stage0_static_6feat": {k: v for k, v in rs.items() if not isinstance(v, np.ndarray)},
            "gnina_vina_only_8feat": {k: v for k, v in rg.items() if not isinstance(v, np.ndarray)},
            "combined_static_gnina_vina_14feat": {
                k: v for k, v in rc_m.items() if not isinstance(v, np.ndarray)
            },
        },
        "combined_perm_null_mean_auroc": float(np.mean(p_aucs)),
        # Phipson & Smyth (2010): (b + 1) / (B + 1) prevents zero permutation p-values
        "combined_perm_p_value": compute_permutation_p_value(p_aucs, float(rc_m["auroc"])),
        "rho_lp_oof": safe_spearman(mu_lp_oof, yl),
    }
    out_report_json.parent.mkdir(parents=True, exist_ok=True)
    out_report_json.write_text(
        json.dumps(sanitize_json_value(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
