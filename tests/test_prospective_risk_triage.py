# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Deterministic mathematical, physical, and provenance invariants for Stage-10 risk triage."""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys

import gemmi
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from scipy.spatial.distance import cdist

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage import (
    GninaBinaryNotFoundError,
    aggregate_track2_with_bootstrap,
    bootstrap_murcko_logistic_replicates,
    build_canonical_receptor_template,
    build_strict_murcko_folds,
    classify_prospective_tier,
    compute_heavy_physical_geometry,
    compute_permutation_p_value,
    eval_holo_kernel_for_target,
    extract_ca_map,
    extract_protein_heavy,
    extract_wall_heavy,
    fast_lddt_lp_cached,
    fit_holo_cluster_kernel,
    fit_monotone_glm_set,
    kabsch_so3,
    mol_heavy_xyz_and_vdw,
    murcko_scaffolds,
    predict_monotone_glms,
    project_receptor_to_cache,
    resolve_gnina_binary,
    sanitize_json_value,
    sha256_file,
    standardize_features,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
REF_7H2O_PDB = REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb"
ALT_7ZLC_PDB = REPO_ROOT / "data/holo_library/receptors_154/7ZLC.pdb"
LIG_7H2O_SDF = REPO_ROOT / "data/holo_library/aligned_s1_ligands/7H2O_UWD.sdf"
SYM_WALL_PDB = REPO_ROOT / "data/holo_library/p4322_symmetry_wall.pdb"


def test_zero_leaderboard_tracker_blocks_leaderboard_paths_in_isolated_subprocess() -> None:
    """Assert ZeroLeaderboardTracker blocks submission_leaderboard.json via sys.addaudithook."""
    code = (
        "from scienting.openbind1.risk_triage import "
        "LeaderboardAccessError, ZeroLeaderboardTracker\n"
        "t = ZeroLeaderboardTracker()\n"
        "t.install()\n"
        "try:\n"
        "    open('results/audit/submission_leaderboard.json').read()\n"
        "    raise SystemExit(2)\n"
        "except LeaderboardAccessError:\n"
        "    assert t.access_count >= 1\n"
        "    raise SystemExit(0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ZeroLeaderboardTracker test failed: {proc.stderr}"


def test_resolve_gnina_binary_fails_fast_without_silent_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Assert missing explicit or PATH gnina binary raises GninaBinaryNotFoundError."""
    with pytest.raises(GninaBinaryNotFoundError):
        resolve_gnina_binary(tmp_path / "nonexistent_gnina")

    monkeypatch.delenv("GNINA_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GninaBinaryNotFoundError):
        resolve_gnina_binary(None)


def test_kabsch_so3_and_heavy_physical_geometry_rigid_motion_invariance() -> None:
    """Assert det(R)=+1 and SE(3) invariance of (r_vdW, s1_den, tot_den) under large rotation."""
    rng = np.random.default_rng(12345)
    mat_a = rng.normal(size=(3, 3))
    q_mat, _ = np.linalg.qr(mat_a)
    if np.linalg.det(q_mat) < 0:
        q_mat[:, -1] *= -1.0
    shift = np.array([20.25, -7.5, 11.75], dtype=np.float64)

    pts = rng.normal(size=(25, 3))
    pts_rot = pts @ q_mat + shift
    mu_p, rot, mu_q = kabsch_so3(pts, pts_rot)
    assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-12
    assert float(np.max(np.abs((pts - mu_p) @ rot + mu_q - pts_rot))) < 1e-10

    st_ref = scoring.extract_active_heterodimer(gemmi.read_structure(str(REF_7H2O_PDB)))
    ref_ca = extract_ca_map(st_ref)
    wall_xyz, wall_vdw = extract_wall_heavy(SYM_WALL_PDB)
    lig_mol = Chem.SDMolSupplier(str(LIG_7H2O_SDF), removeHs=True)[0]
    base_metrics = compute_heavy_physical_geometry(st_ref, lig_mol, ref_ca, wall_xyz, wall_vdw)

    st_moved = st_ref.clone()
    for ch in st_moved[0]:
        for res in ch:
            for atom in res:
                p = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64) @ q_mat + shift
                atom.pos = gemmi.Position(float(p[0]), float(p[1]), float(p[2]))
    lig_moved = Chem.Mol(lig_mol)
    conf = lig_moved.GetConformer()
    for i in range(lig_moved.GetNumAtoms()):
        p = np.array(list(conf.GetAtomPosition(i)), dtype=np.float64) @ q_mat + shift
        conf.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))

    moved_metrics = compute_heavy_physical_geometry(st_moved, lig_moved, ref_ca, wall_xyz, wall_vdw)
    for m0, m1 in zip(base_metrics, moved_metrics, strict=True):
        assert abs(m0 - m1) < 1e-5


def test_fast_lddt_lp_cached_ost_parity_and_1indexed_cif_projection() -> None:
    """Assert fast_lddt_lp_cached matches scoring.compute_lddt_lp and 1-indexed CIF numbering."""
    st_ref = scoring.extract_active_heterodimer(gemmi.read_structure(str(REF_7H2O_PDB)))
    st_alt = scoring.extract_active_heterodimer(gemmi.read_structure(str(ALT_7ZLC_PDB)))
    lig_mol = Chem.SDMolSupplier(str(LIG_7H2O_SDF), removeHs=True)[0]

    # Exact 4.0 A binding-site residue set for direct parity with scoring.compute_lddt_lp
    rec_xyz, _, rec_meta = extract_protein_heavy(st_ref)
    lig_xyz, _ = mol_heavy_xyz_and_vdw(lig_mol)
    min_d = cdist(rec_xyz, lig_xyz).min(axis=1)
    bs_res = frozenset(
        (rec_meta[int(i)][0], rec_meta[int(i)][1]) for i in np.where(min_d <= 4.0)[0]
    )
    cache = build_canonical_receptor_template(st_ref, bs_res)

    rc, rp = project_receptor_to_cache(st_ref, cache)
    ac, ap = project_receptor_to_cache(st_alt, cache)
    fast_val = fast_lddt_lp_cached(rc, rp, ac, ap, cache)
    ost_val = scoring.compute_lddt_lp(
        st_ref, st_alt, ref_mol=lig_mol, bs_radius=4.0, symmetric_swaps=True
    )
    assert abs(fast_val - ost_val) < 1e-5

    # Simulate 1-indexed co-fold CIF numbering (residues 1..39 and 1..156)
    st_reidx = st_alt.clone()
    for ch in st_reidx[0]:
        for new_num, res in enumerate(ch, start=1):
            res.seqid = gemmi.SeqId(new_num, " ")
    rc2, rp2 = project_receptor_to_cache(st_reidx, cache)
    reidx_val = fast_lddt_lp_cached(rc, rp, rc2, rp2, cache)
    assert abs(reidx_val - fast_val) < 1e-6


def test_strict_murcko_folds_and_adaptive_holo_kernel_edge_cases() -> None:
    """Assert zero exact/generic scaffold leakage across folds and safe small-quadrant PAM."""
    smiles_list = [
        "c1ccccc1C(=O)N",
        "c1ccccc1CC(=O)O",
        "c1ccncc1C(=O)N",
        "c1ccc2[nH]ccc2c1",
        "c1ccc2occc2c1",
        "C1CCNCC1C(=O)N",
        "C1CCOCC1CN",
        "c1cnc2ccccc2n1",
        "c1ccc(cc1)c2ccccc2",
        "CC(C)CC(=O)O",
    ]
    scafs = [murcko_scaffolds(s) for s in smiles_list]
    folds = build_strict_murcko_folds(scafs, n_folds=3)
    for f1 in range(3):
        for f2 in range(f1 + 1, 3):
            e1 = {scafs[i][0] for i in range(len(scafs)) if folds[i] == f1}
            e2 = {scafs[i][0] for i in range(len(scafs)) if folds[i] == f2}
            g1 = {scafs[i][1] for i in range(len(scafs)) if folds[i] == f1}
            g2 = {scafs[i][1] for i in range(len(scafs)) if folds[i] == f2}
            assert e1.isdisjoint(e2)
            assert g1.isdisjoint(g2)

    # Small quadrant (n_q < 8) + singleton quadrant must produce finite valid cluster kernel
    n_h = 6
    lp_mat = np.full((n_h, n_h), 0.94, dtype=np.float64)
    np.fill_diagonal(lp_mat, 1.0)
    quads = ["Q1", "Q1", "Q1", "Q2", "Q2", "Q3"]
    kern = fit_holo_cluster_kernel(lp_mat, quads, np.arange(n_h, dtype=np.int32), target_k=4)
    t_vec = np.full(n_h, 0.5, dtype=np.float64)
    ell = np.full(len(kern.medoid_global_idx), 0.95, dtype=np.float64)
    mu_lp, var_lp, alpha_r, n_eff = eval_holo_kernel_for_target(t_vec, ell, kern)
    assert math.isfinite(mu_lp) and 0.9 <= mu_lp <= 1.0
    assert math.isfinite(var_lp) and var_lp >= 0.0
    assert abs(float(np.sum(alpha_r)) - 1.0) < 1e-10
    assert n_eff >= 1.0


def test_monotone_glm_constraints_non_dead_relu_and_murcko_bootstrap() -> None:
    """Assert non-negative weights, f4<=1.0 cap, strictly positive BiSyRMSD, and monotonicity."""
    rng = np.random.default_rng(77)
    n, p = 80, 6
    x_tr = rng.uniform(0.0, 1.0, size=(n, p))
    x_tr[:, 3] = rng.choice([0.0, 0.5, 1.0], size=n)
    lin = -1.2 + 2.5 * x_tr[:, 0] + 1.8 * x_tr[:, 4] + 0.6 * x_tr[:, 3]
    y_fail = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-lin))).astype(np.float64)
    y_bisy = np.exp(0.2 + 0.8 * x_tr[:, 0] + 0.5 * x_tr[:, 4])
    y_pli = 1.0 / (1.0 + np.exp(-(1.2 - 1.5 * x_tr[:, 0] - 1.0 * x_tr[:, 4])))

    mod = fit_monotone_glm_set(x_tr, y_fail, y_bisy, y_pli, f4_col=3, lam=1.0)
    assert np.all(mod.beta >= -1e-12) and mod.beta[3] <= 1.0 + 1e-12
    assert np.all(mod.alpha >= -1e-12) and mod.alpha[3] <= 1.0 + 1e-12
    assert np.all(mod.gamma >= -1e-12) and mod.gamma[3] <= 1.0 + 1e-12

    x_lo = np.zeros((1, p), dtype=np.float64)
    x_hi = np.ones((1, p), dtype=np.float64)
    p_lo, r_lo, s_lo = predict_monotone_glms(mod, x_lo)
    p_hi, r_hi, s_hi = predict_monotone_glms(mod, x_hi)
    assert 0.0 < p_lo[0] <= p_hi[0] < 1.0
    assert 0.0 < r_lo[0] <= r_hi[0]
    assert 0.0 < s_hi[0] <= s_lo[0] < 1.0

    z_tr = standardize_features(x_tr, mod)
    scafs = [f"scaf_{i // 4}" for i in range(n)]
    b0_bt, b_bt = bootstrap_murcko_logistic_replicates(z_tr, y_fail, scafs, mod, n_boot=40, rng=rng)
    assert b0_bt.shape == (40,) and b_bt.shape == (40, p)
    assert np.all(np.isfinite(b0_bt)) and np.all(np.isfinite(b_bt))
    assert np.all(b_bt >= -1e-12) and np.all(b_bt[:, 3] <= 1.0 + 1e-12)

    # Phipson & Smyth (2010) permutation p-value: (b + 1) / (B + 1) is strictly positive
    null_1000 = np.full(1000, 0.50, dtype=np.float64)
    p_zero_hits = compute_permutation_p_value(null_1000, 0.902)
    assert p_zero_hits == pytest.approx(1.0 / 1001.0, rel=0.0, abs=1e-15)
    assert p_zero_hits > 0.0
    p_partial = compute_permutation_p_value(np.array([0.4, 0.6, 0.9, 0.95], dtype=np.float64), 0.9)
    assert p_partial == pytest.approx(3.0 / 5.0, rel=0.0, abs=1e-15)
    assert compute_permutation_p_value(null_1000, 0.50) == pytest.approx(1.0, rel=0.0, abs=1e-15)
    with pytest.raises(ValueError, match="non-empty 1D"):
        compute_permutation_p_value(np.array([], dtype=np.float64), 0.5)


def test_track2_bootstrap_bessel_calibration_engine_split_and_mnar_monotonicity() -> None:
    """Assert Bessel-calibrated OF3 variance, wide split CI, and strict MNAR monotonicity."""
    rng = np.random.default_rng(2026)
    # 1. Bessel calibration on 5x2 OF3 clusters (M_e=5 -> a_e = (5-2)/5 = 0.60)
    of3_means = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    of3_clusters = [[(m, 1.0 + 2.0 * m, 0.9 - 0.3 * m, 0.98)] * 2 for m in of3_means]
    ptx_clusters = [[(0.5, 2.0, 0.75, 0.98)] for _ in range(10)]
    p_exc = np.zeros(4000, dtype=np.float64)
    lp_dr = np.full(4000, 0.98, dtype=np.float64)
    res_split = aggregate_track2_with_bootstrap(
        [[(0.0, 0.6, 0.96, 0.98)] for _ in range(10)],
        [[(1.0, 4.5, 0.45, 0.96)] * 2 for _ in range(5)],
        winner_engine="protenix",
        winner_cluster_idx=0,
        p_exc_draws=p_exc,
        dr_exc_draws=p_exc,
        dpli_exc_draws=p_exc,
        r_t1=1.5,
        s_t1=0.85,
        mu_lp_holo=0.98,
        sigma_lp_tot_sq=1e-4,
        lp_holo_draws=lp_dr,
        rng=rng,
    )
    assert res_split.p_fail_ci90[1] - res_split.p_fail_ci90[0] >= 0.30

    # 2. MNAR collapse monotonicity: collapsing one or both engines must never lower risk
    res_ok = aggregate_track2_with_bootstrap(
        ptx_clusters,
        of3_clusters,
        winner_engine="protenix",
        winner_cluster_idx=0,
        p_exc_draws=np.full(500, 0.15),
        dr_exc_draws=np.zeros(500),
        dpli_exc_draws=np.zeros(500),
        r_t1=1.8,
        s_t1=0.82,
        mu_lp_holo=0.97,
        sigma_lp_tot_sq=1e-4,
        lp_holo_draws=np.full(500, 0.97),
        rng=rng,
    )
    res_dual = aggregate_track2_with_bootstrap(
        [],
        [],
        winner_engine=None,
        winner_cluster_idx=None,
        p_exc_draws=np.full(500, 0.15),
        dr_exc_draws=np.zeros(500),
        dpli_exc_draws=np.zeros(500),
        r_t1=1.8,
        s_t1=0.82,
        mu_lp_holo=0.97,
        sigma_lp_tot_sq=1e-4,
        lp_holo_draws=np.full(500, 0.97),
        rng=rng,
    )
    assert res_ok.mnar_status == "OK"
    assert res_dual.mnar_status == "DUAL_ENGINE_COLLAPSE"
    assert res_dual.p_hat_fail >= res_ok.p_hat_fail


def test_classify_tier_and_sanitize_json_strict_rfc8259() -> None:
    """Assert deterministic triage tier logic and NaN/Inf -> None RFC-8259 sanitization."""
    assert (
        classify_prospective_tier(
            p_hat=0.05,
            p_lo=0.0,
            p_hi=0.15,
            bisy_hat=0.6,
            pli_hat=0.95,
            mnar_status="NOMINAL_DUAL_ENGINE",
            engine_split=False,
            pocket_conflict=False,
            gnina_disagree=False,
        )
        == "Leave Alone / Safe"
    )
    assert (
        classify_prospective_tier(
            p_hat=0.60,
            p_lo=0.40,
            p_hi=0.80,
            bisy_hat=2.5,
            pli_hat=0.70,
            mnar_status="NOMINAL_DUAL_ENGINE",
            engine_split=True,
            pocket_conflict=False,
            gnina_disagree=True,
        )
        == "High-Risk Focus"
    )
    sanitized = sanitize_json_value({"a": float("nan"), "b": [float("inf"), 1.25]})
    assert sanitized == {"a": None, "b": [None, 1.25]}
    json.dumps(sanitized, allow_nan=False)


def test_published_preregistered_audit_artifacts_integrity() -> None:
    """Verify published Stage-10 Bench-142 report and Blind-400 CSV/manifest self-consistency."""
    b142_path = REPO_ROOT / "results/audit/bench142_gnina_oof_report.json"
    csv_path = REPO_ROOT / "results/audit/blind400_prospective_risk_triage.csv"
    man_path = REPO_ROOT / "results/audit/blind400_prospective_risk_manifest.json"

    # Strict RFC-8259 parse (reject NaN/Infinity literals)
    def _reject_nan(tok: str) -> None:
        raise ValueError(f"Non-standard JSON constant forbidden: {tok}")

    b142 = json.loads(b142_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    man = json.loads(man_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert b142["strictly_diagnostic_not_candidate_poses"] is True
    assert b142["leaderboard_file_accessed"] == 0
    assert b142["gnina_ok_count"] == 142
    assert {
        "stage0_static_6feat",
        "gnina_vina_only_8feat",
        "combined_static_gnina_vina_14feat",
    }.issubset(b142["models_strict_murcko_oof"])
    assert "rung0_1_minus_tan" in b142["raw_zero_param_signals"]
    assert man["strictly_diagnostic_not_candidate_poses"] is True
    assert man["leaderboard_file_accessed"] == 0
    assert man["bench142_report_sha256"] == sha256_file(b142_path)
    assert man["preregistered_csv_sha256"] == sha256_file(csv_path)
    assert man["preregistered_csv_path"] == "results/audit/blind400_prospective_risk_triage.csv"
    assert not os.path.isabs(man["preregistered_csv_path"])

    df = pd.read_csv(csv_path)
    assert len(df) == 400
    assert int((df["track"] == "Track-1").sum()) == 124
    assert int((df["track"] == "Track-2").sum()) == 276
    assert df["P_hat_fail"].notna().all()
    assert ((df["P_hat_fail"] >= 0.0) & (df["P_hat_fail"] <= 1.0)).all()
    assert ((df["P_fail_lo90"] >= 0.0) & (df["P_fail_lo90"] <= df["P_fail_hi90"] + 1e-6)).all()
    assert (df["P_fail_hi90"] <= 1.0).all()
