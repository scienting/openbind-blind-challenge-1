# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for Stage-10 post-mortem evaluation, calibration, and artifacts."""

from __future__ import annotations

import ast
import json
import math
import subprocess
from pathlib import Path

import gemmi
import numpy as np
import polars as pl
import pytest

from scienting.openbind1.postmortem import (
    build_confidence_calibration_table,
    build_risk_coverage_table,
    build_stratified_breakdown_table,
    classify_failure_taxonomy,
    evaluate_target_complex,
    mcnemar_exact_p,
    summarize_physics_vs_cofold,
)
from scienting.openbind1.postmortem import metrics as pm
from scienting.openbind1.structure_analysis.alignment import load_reference_7h2o

REPO_ROOT = Path(__file__).resolve().parents[1]
POSTMORTEM_SRC = REPO_ROOT / "src" / "scienting" / "openbind1" / "postmortem"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SUMMARY_JSON = REPO_ROOT / "results" / "audit" / "postmortem_summary.json"
REF_7H2O_PDB = REPO_ROOT / "data" / "holo_library" / "ref_7h2o_canonical.pdb"

BANNED_HEAVY_DEPS: frozenset[str] = frozenset({"scipy", "sklearn", "statsmodels"})
FORBIDDEN_LEAK_TOKENS: tuple[str, ...] = (
    "/dls/" + "labxchem",
    "/home/" + "alex",
    "dcn" + "76311",
)


def test_postmortem_package_has_zero_scipy_or_sklearn_imports() -> None:
    """Assert every module in postmortem/ imports zero scipy/sklearn/statsmodels dependencies."""
    offenders: list[str] = []
    for py_path in sorted(POSTMORTEM_SRC.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in BANNED_HEAVY_DEPS:
                        offenders.append(f"{py_path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in BANNED_HEAVY_DEPS:
                    offenders.append(f"{py_path.name}: from {node.module} import ...")
    assert not offenders, "Forbidden heavy imports in postmortem/: " + ", ".join(offenders)


def test_pure_numpy_discrimination_calibration_and_hypothesis_primitives() -> None:
    """Verify exact analytical properties of pure-NumPy statistical primitives."""
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], dtype=np.float64)
    inverted = 1.0 - perfect
    constant = np.full(6, 0.5, dtype=np.float64)

    assert pm.compute_auroc(y, perfect) == pytest.approx(1.0)
    assert pm.compute_auroc(y, inverted) == pytest.approx(0.0)
    assert pm.compute_auroc(y, constant) == pytest.approx(0.5)
    assert pm.compute_auprc(y, perfect) == pytest.approx(1.0)
    assert pm.compute_brier(y, constant) == pytest.approx(0.25)
    assert pm.compute_bss(y, constant) == pytest.approx(0.0)
    assert pm.compute_bss(y, perfect) > 0.7
    assert pm.compute_ece_uniform(y, perfect) < 0.25
    assert pm.compute_ece_adaptive(y, perfect, n_bins=2) < 0.25

    # Tie-corrected Spearman & Kendall tau-b
    x_tie = np.array([1.0, 2.0, 2.0, 4.0, 5.0], dtype=np.float64)
    y_tie = np.array([10.0, 20.0, 20.0, 40.0, 50.0], dtype=np.float64)
    assert pm.compute_spearman_rho(x_tie, y_tie) == pytest.approx(1.0)
    assert pm.compute_kendall_tau_b(x_tie, y_tie) == pytest.approx(1.0)
    assert pm.compute_spearman_rho(x_tie, -y_tie) == pytest.approx(-1.0)
    assert pm.compute_kendall_tau_b(x_tie, -y_tie) == pytest.approx(-1.0)

    # Exact McNemar two-sided binomial p-value (symmetry, boundary, and Blind-400 40 vs 18)
    assert mcnemar_exact_p(0, 0) == pytest.approx(1.0)
    assert mcnemar_exact_p(5, 5) == pytest.approx(1.0)
    assert mcnemar_exact_p(40, 18) == pytest.approx(mcnemar_exact_p(18, 40), abs=1e-12)
    assert mcnemar_exact_p(40, 18) == pytest.approx(0.005355, abs=1e-5)

    # Exact Wilson 95% CI on Scienting Blind-400 (290/400)
    lo, hi = pm.wilson_ci95(290, 400)
    assert lo == pytest.approx(0.6793, abs=2e-4)
    assert hi == pytest.approx(0.7665, abs=2e-4)

    # Exact 2x2 Fisher test (Lady Tasting Tea: [[4, 0], [0, 4]] -> two-sided p = 2/70)
    odds, pval = pm.exact_fisher_2x2(4, 0, 0, 4)
    assert math.isinf(odds)
    assert pval == pytest.approx(2.0 / 70.0, abs=1e-12)

    # Cochran-Armitage trend test: monotonically rising failure rates
    z_stat, ca_p = pm.cochran_armitage_trend_test([5, 15, 35], [50, 50, 50], [0.0, 1.0, 2.0])
    assert z_stat > 5.0
    assert ca_p < 1e-6

    # Logistic recalibration on calibrated probabilities gives slope ~1, intercept ~0
    rng = np.random.default_rng(42)
    logits = np.linspace(-2.5, 2.5, 400)
    p_cal = 1.0 / (1.0 + np.exp(-logits))
    y_cal = (rng.random(400) < p_cal).astype(np.float64)
    a_hat, b_hat = pm.fit_logistic_recalibration(y_cal, p_cal)
    assert abs(a_hat) < 0.35
    assert 0.7 < b_hat < 1.3

    # Risk-coverage tie-block invariance & oracle excess AURC >= 0
    y_f = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    c_tie = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1], dtype=np.float64)
    perm_idx = np.array([3, 2, 1, 0, 6, 5, 4, 9, 8, 7])
    _, aurc1, e_aurc1 = pm.compute_risk_coverage_curve(y_f, c_tie)
    _, aurc2, e_aurc2 = pm.compute_risk_coverage_curve(y_f[perm_idx], c_tie[perm_idx])
    assert aurc1 == pytest.approx(aurc2, abs=1e-12)
    assert e_aurc1 == pytest.approx(e_aurc2, abs=1e-12)
    assert e_aurc1 >= -1e-12

    # Deterministic Murcko cluster bootstrap CI
    clusters = [f"scaf_{i % 3}" for i in range(6)]
    ci1 = pm.murcko_cluster_bootstrap_ci(y, perfect, clusters, pm.compute_auroc, n_boot=50, seed=7)
    ci2 = pm.murcko_cluster_bootstrap_ci(y, perfect, clusters, pm.compute_auroc, n_boot=50, seed=7)
    assert ci1 == ci2
    assert ci1[0] <= ci1[1]


def test_stereo_mismatch_nonchiral_fallback_synthetic() -> None:
    """Verify enantiomer inversion triggers nonchiral fallback with exact stereo diagnostics."""
    smiles_r = "N[C@H](C)C(=O)O"
    ref_st = gemmi.read_structure(str(REF_7H2O_PDB))
    # Build a synthetic chiral ligand inside the 7H2O orthosteric S1 pocket
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol_pred = Chem.AddHs(Chem.MolFromSmiles(smiles_r))
    assert AllChem.EmbedMolecule(mol_pred, randomSeed=13) == 0  # type: ignore[attr-defined]
    mol_pred = Chem.RemoveAllHs(mol_pred)
    conf_p = mol_pred.GetConformer()
    # Translate ligand near 7H2O Tyr161/Asp129 orthosteric pocket centroid
    ref_7h2o = load_reference_7h2o(REF_7H2O_PDB)
    center = ref_7h2o.orthosteric_centroid
    pts_p = np.array(
        [
            [conf_p.GetAtomPosition(i).x, conf_p.GetAtomPosition(i).y, conf_p.GetAtomPosition(i).z]
            for i in range(mol_pred.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    pts_p = pts_p - pts_p.mean(axis=0) + center
    # Mirror-invert along X around center to create the exact S enantiomer in the crystal
    pts_ref = pts_p.copy()
    pts_ref[:, 0] = 2.0 * center[0] - pts_ref[:, 0]

    def _attach_lig(base_st: gemmi.Structure, mol: Chem.Mol, coords: np.ndarray) -> str:
        st_c = base_st.clone()
        ch_c = gemmi.Chain("C")
        res = gemmi.Residue()
        res.name = "LIG"
        res.seqid = gemmi.SeqId("4000")
        for idx in range(mol.GetNumAtoms()):
            at = gemmi.Atom()
            sym = mol.GetAtomWithIdx(idx).GetSymbol()
            at.name = f"{sym}{idx + 1}"
            at.element = gemmi.Element(sym)
            at.pos = gemmi.Position(
                float(coords[idx, 0]), float(coords[idx, 1]), float(coords[idx, 2])
            )
            at.occ = 1.0
            at.b_iso = 25.0
            res.add_atom(at)
        ch_c.add_residue(res)
        st_c[0].add_chain(ch_c)
        return st_c.make_pdb_string()

    pred_pdb = _attach_lig(ref_st, mol_pred, pts_p)
    ref_pdb = _attach_lig(ref_st, mol_pred, pts_ref)
    rec = evaluate_target_complex(
        target_id="synthetic_enantiomer_test",
        smiles=smiles_r,
        ref_pdb_text=ref_pdb,
        pred_pdb_text=pred_pdb,
        ref_7h2o=ref_7h2o,
    )
    assert rec.used_nonchiral_fallback is True
    assert rec.n_chiral_matches == 0
    assert rec.n_nonchiral_matches >= 1
    assert rec.bisy_rmsd_chiral_a == pytest.approx(20.0)
    assert rec.lddt_pli_chiral == pytest.approx(0.0)
    assert 0.0 < rec.bisy_rmsd_a < 5.0
    assert rec.crystal_matches_input_stereo is False
    assert rec.crystal_stereo_mismatch_type == "enantiomer_inversion"


def test_materialized_postmortem_parquets_summary_parity_and_zero_leaks() -> None:
    """Validate schemas, row counts, official parity, zero leaks, and non-degeneracy on disk."""
    expected_parquets = (
        "postmortem_per_target.parquet",
        "postmortem_unblinded_crystals.parquet",
        "postmortem_confidence_calibration.parquet",
        "postmortem_risk_coverage.parquet",
        "postmortem_stratified_breakdown.parquet",
        "postmortem_leaderboard.parquet",
        "postmortem_physics_vs_cofold.parquet",
    )
    for name in expected_parquets:
        assert (PROCESSED_DIR / name).is_file(), f"Missing materialized Parquet: {name}"
    assert SUMMARY_JSON.is_file(), f"Missing summary ledger: {SUMMARY_JSON}"

    df_pt = pl.read_parquet(PROCESSED_DIR / "postmortem_per_target.parquet")
    df_cr = pl.read_parquet(PROCESSED_DIR / "postmortem_unblinded_crystals.parquet")
    df_cal = pl.read_parquet(PROCESSED_DIR / "postmortem_confidence_calibration.parquet")
    df_rc = pl.read_parquet(PROCESSED_DIR / "postmortem_risk_coverage.parquet")
    df_st = pl.read_parquet(PROCESSED_DIR / "postmortem_stratified_breakdown.parquet")
    df_lb = pl.read_parquet(PROCESSED_DIR / "postmortem_leaderboard.parquet")
    df_cf = pl.read_parquet(PROCESSED_DIR / "postmortem_physics_vs_cofold.parquet")

    assert df_pt.height == 400
    assert df_cr.height == 400
    assert df_lb.height == 56
    assert df_cf.height == 400
    assert df_cal.height >= 200
    assert df_rc.height >= 1000
    assert df_st.height >= 70
    assert int(df_cal["n"].min()) >= 10  # type: ignore[arg-type]
    assert int(df_rc["n_total"].min()) >= 10  # type: ignore[arg-type]

    # Exact official leaderboard parity on scient.ing & paired S5 vs S10 counterfactual invariants
    assert int(df_pt["pass_official"].cast(pl.Int64).sum()) == 290
    assert int(df_pt["pass_bisy_1p5"].cast(pl.Int64).sum()) == 292
    assert int(df_pt["pass_lddt_pli"].cast(pl.Int64).sum()) == 314
    assert int((~df_pt["crystal_matches_input_stereo"]).cast(pl.Int64).sum()) == 6
    assert int(df_cf["s5_pass_official"].cast(pl.Int64).sum()) == 268
    assert int(df_cf["s10_pass_official"].cast(pl.Int64).sum()) == 290
    assert int((df_cf["outcome_2x2"] == "cofold_rescued").cast(pl.Int64).sum()) == 40
    assert int((df_cf["outcome_2x2"] == "cofold_regressed").cast(pl.Int64).sum()) == 18
    assert int(df_cf["oracle_either_pass"].cast(pl.Int64).sum()) == 308
    t1_cf = df_cf.filter(pl.col("selected_engine") == "track1_physics")
    assert t1_cf.height == 124
    assert float(t1_cf["delta_bisy_rmsd_a"].abs().max()) == pytest.approx(0.0, abs=1e-6)  # type: ignore[arg-type]

    # Re-running deterministic taxonomy, risk-coverage, stratified, and counterfactual builders
    assert classify_failure_taxonomy(df_pt).height == 400
    assert build_risk_coverage_table(df_pt).shape == df_rc.shape
    assert build_stratified_breakdown_table(df_pt).shape == df_st.shape
    cal_recheck, _ = build_confidence_calibration_table(df_pt, n_boot=20, n_perm=20, seed=1)
    assert cal_recheck.shape == df_cal.shape
    cf_recheck = summarize_physics_vs_cofold(df_cf, df_lb, n_boot=50, seed=1)
    assert cf_recheck["headline"]["all_400"]["delta_hits"] == 22
    assert cf_recheck["leaderboard_and_split_generalization"]["oracle_rank_open_code"] == 1

    # Zero raw 3D coordinate columns and zero private/facility path strings in stored artifacts
    for name, df_check in (
        ("per_target", df_pt),
        ("unblinded_crystals", df_cr),
        ("leaderboard", df_lb),
        ("physics_vs_cofold", df_cf),
    ):
        assert not any(c.endswith(("_x", "_y", "_z")) for c in df_check.columns), (
            f"Raw 3D coordinate column found in {name}"
        )
        for col in df_check.columns:
            if df_check[col].dtype == pl.String:
                blob = "\n".join(str(v) for v in df_check[col].drop_nulls().to_list())
                for tok in FORBIDDEN_LEAK_TOKENS:
                    assert tok not in blob, f"Forbidden path token {tok!r} in {name}.{col}"

    summary_text = SUMMARY_JSON.read_text(encoding="utf-8")
    for tok in FORBIDDEN_LEAK_TOKENS:
        assert tok not in summary_text, f"Forbidden token {tok!r} in postmortem_summary.json"
    summary = json.loads(summary_text)
    assert summary["scorer_parity"]["parity_verified"] is True
    assert summary["leaderboard_summary"]["scienting_row"]["open_code_rank"] == 3
    assert summary["leaderboard_summary"]["scienting_row"]["lddt_lp_rank"] == 5

    # Raw postmortem data remains strictly gitignored
    proc = subprocess.run(
        [
            "git",
            "check-ignore",
            "data/raw/structure-dataset-unblinded",
            "data/raw/structure_leaderboard_rpahli8m.csv",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    ignored = set(proc.stdout.splitlines())
    assert "data/raw/structure-dataset-unblinded" in ignored
    assert "data/raw/structure_leaderboard_rpahli8m.csv" in ignored
