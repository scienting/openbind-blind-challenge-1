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
    load_and_analyze_leaderboard,
    mcnemar_exact_p,
    summarize_physics_vs_cofold,
)
from scienting.openbind1.postmortem import crystals as pm_crystals
from scienting.openbind1.postmortem import metrics as pm
from scienting.openbind1.postmortem.counterfactual_summary import _paired_slice
from scienting.openbind1.postmortem.evaluator import _nonchiral_matches
from scienting.openbind1.structure_analysis import types as sa_types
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

    # Risk-coverage tie-block invariance, exact Geifman-El-Yaniv AURC normalization (REV-005),
    # and oracle excess AURC >= 0.
    y_f = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    c_tie = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1], dtype=np.float64)
    perm_idx = np.array([3, 2, 1, 0, 6, 5, 4, 9, 8, 7])
    _, aurc1, e_aurc1 = pm.compute_risk_coverage_curve(y_f, c_tie)
    _, aurc2, e_aurc2 = pm.compute_risk_coverage_curve(y_f[perm_idx], c_tie[perm_idx])
    assert aurc1 == pytest.approx(aurc2, abs=1e-12)
    assert e_aurc1 == pytest.approx(e_aurc2, abs=1e-12)
    assert e_aurc1 >= -1e-12
    for n_const in (1, 2, 10):
        _, aurc_all1, e_all1 = pm.compute_risk_coverage_curve(
            np.ones(n_const, dtype=np.float64), np.linspace(1.0, 0.1, n_const)
        )
        assert aurc_all1 == pytest.approx(1.0, abs=1e-12)
        assert e_all1 == pytest.approx(0.0, abs=1e-12)
    _, aurc_worst, _ = pm.compute_risk_coverage_curve(
        np.array([1.0] + [0.0] * 9, dtype=np.float64), np.linspace(1.0, 0.1, 10)
    )
    assert aurc_worst == pytest.approx(float(np.mean(1.0 / np.arange(1, 11))), abs=1e-12)

    # Tie-invariant adaptive ECE never collapses distinct probability masses (REV-006)
    p_heavy_tie = np.array([0.0] * 19 + [1.0] * 2, dtype=np.float64)
    y_anti = np.array([1.0, 1.0] + [0.0] * 19, dtype=np.float64)
    assert pm.compute_ece_adaptive(y_anti, p_heavy_tie, n_bins=10) == pytest.approx(
        4.0 / 21.0, abs=1e-12
    )
    assert pm.compute_ece_adaptive(1.0 - y_anti[::-1], 1.0 - p_heavy_tie[::-1], n_bins=10) == (
        pytest.approx(4.0 / 21.0, abs=1e-12)
    )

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
    assert rec.n_nonchiral_matches == 2  # REV-003: carboxylate O1<->O2 resonance symmetry included
    assert rec.bisy_rmsd_chiral_a == pytest.approx(20.0)
    assert rec.lddt_pli_chiral == pytest.approx(0.0)
    assert 0.0 < rec.bisy_rmsd_a < 5.0
    assert rec.crystal_matches_input_stereo is False
    assert rec.crystal_stereo_mismatch_type == "enantiomer_inversion"

    # REV-003 direct unit check on _nonchiral_matches resonance symmetry
    q_ala = Chem.MolFromSmiles("N[C@H](C)C(=O)O")
    t_ala = Chem.MolFromSmiles("N[C@@H](C)C(=O)O")
    assert len(_nonchiral_matches(q_ala, t_ala)) == 2

    # REV-002 Case B: crystal matches input (R), prediction inverted (S) -> penalize prediction
    rec_inv_pred = evaluate_target_complex(
        target_id="synthetic_pred_inverted",
        smiles=smiles_r,
        ref_pdb_text=pred_pdb,
        pred_pdb_text=ref_pdb,
        ref_7h2o=ref_7h2o,
    )
    assert rec_inv_pred.crystal_matches_input_stereo is True
    assert rec_inv_pred.crystal_stereo_mismatch_type == "none"
    assert rec_inv_pred.used_nonchiral_fallback is False
    assert rec_inv_pred.bisy_rmsd_a == pytest.approx(20.0)
    assert rec_inv_pred.lddt_pli == pytest.approx(0.0)

    # REV-002 Case C: both crystal and prediction inverted (S) vs input (R)
    rec_both_inv = evaluate_target_complex(
        target_id="synthetic_both_inverted",
        smiles=smiles_r,
        ref_pdb_text=ref_pdb,
        pred_pdb_text=ref_pdb,
        ref_7h2o=ref_7h2o,
    )
    assert rec_both_inv.crystal_matches_input_stereo is False
    assert rec_both_inv.crystal_stereo_mismatch_type == "enantiomer_inversion"
    assert rec_both_inv.used_nonchiral_fallback is False

    # REV-002 Case D: unassigned SMILES chirality with R crystal vs S prediction
    rec_unassigned = evaluate_target_complex(
        target_id="synthetic_unassigned_smiles",
        smiles="NC(C)C(=O)O",
        ref_pdb_text=pred_pdb,
        pred_pdb_text=ref_pdb,
        ref_7h2o=ref_7h2o,
    )
    assert rec_unassigned.crystal_matches_input_stereo is True
    assert rec_unassigned.crystal_stereo_mismatch_type == "none"
    assert rec_unassigned.bisy_rmsd_a == pytest.approx(20.0)

    # REV-004: pure radial internal dilation (R == I, zero shift) -> 0 rotational RMSD
    pts_dil = center + 1.15 * (pts_p - center)
    dil_pdb = _attach_lig(ref_st, mol_pred, pts_dil)
    rec_dil = evaluate_target_complex(
        target_id="synthetic_radial_dilation",
        smiles=smiles_r,
        ref_pdb_text=pred_pdb,
        pred_pdb_text=dil_pdb,
        ref_7h2o=ref_7h2o,
    )
    assert rec_dil.lig_centroid_shift_a == pytest.approx(0.0, abs=1e-3)
    assert rec_dil.lig_internal_rmsd_a > 0.1
    assert rec_dil.lig_rotational_component_a == pytest.approx(0.0, abs=1e-3)


def test_counterfactual_cluster_bootstrap_lb_ranks_and_s2_ontology(tmp_path: Path) -> None:
    """Verify REV-007, REV-008, REV-011, and REV-012 statistical and ontology invariants."""
    # REV-011: crystals._S2_KEYS matches canonical structure_analysis S2_POCKET_RESIDUES
    assert pm_crystals._S2_KEYS == sa_types.S2_POCKET_RESIDUES
    assert ("B", 151) not in pm_crystals._S2_KEYS

    # REV-008: 4-cluster correlated-analog bootstrap CI must span 0.0 (not anticonservative i.i.d.)
    rows = []
    for c_i in range(4):
        s5_ok, s10_ok = (False, True) if c_i < 3 else (True, False)
        for m_i in range(10):
            rows.append(
                {
                    "target_id": f"t_{c_i}_{m_i}",
                    "murcko_scaffold": f"scaf_{c_i}",
                    "s5_pass_official": s5_ok,
                    "s10_pass_official": s10_ok,
                    "s5_bisy_rmsd_a": 1.0 if s5_ok else 3.0,
                    "s10_bisy_rmsd_a": 1.0 if s10_ok else 3.0,
                    "s5_lddt_pli": 0.9 if s5_ok else 0.5,
                    "s10_lddt_pli": 0.9 if s10_ok else 0.5,
                    "s5_lddt_lp": 0.98,
                    "s10_lddt_lp": 0.98,
                }
            )
    sl = _paired_slice(pl.DataFrame(rows), "clustered_4x10", with_ci=True, n_boot=1000, seed=0)
    assert sl["delta_pp"] == pytest.approx(50.0)
    assert sl["delta_pp_ci95"][0] <= 0.0 and sl["delta_pp_ci95"][1] >= 100.0

    # REV-012: unsorted leaderboard CSV rows & exact continuous-metric ties
    csv_header = (
        "Rank,Username,Success Rate (%),Submitted,Model Report Link,Significance (CLD),"
        "LDDT-PLI (mean),LDDT-PLI std,BiSyRMSD (mean),BiSyRMSD std,LDDT-LP (mean),LDDT-LP std,"
        "Successes,PoseBusters Successes,LDDT-PLI Successes,BiSyRMSD Successes,"
        "Proprietary Data,Open Code\n"
    )
    csv_rows = [
        "3,team_c,70.0,2026-12-16,https://c,a,0.85,0.01,1.60,0.10,0.98,0.001,280,400,300,285,No,Yes\n",
        "1,team_a,75.0,2026-12-16,https://a,a,0.85,0.01,1.50,0.10,0.99,0.001,300,400,320,305,No,Yes\n",
        "2,scient.ing,72.5,2026-12-16,https://s,a,0.86,0.01,1.55,0.10,0.98,0.001,290,400,314,292,No,Yes\n",
    ]
    shuf_csv = tmp_path / "lb_shuffled.csv"
    shuf_csv.write_text(csv_header + "".join(csv_rows), encoding="utf-8")
    df_lb_s, lb_sum_s = load_and_analyze_leaderboard(
        leaderboard_csv=shuf_csv,
        submission_leaderboard_json=REPO_ROOT / "results/audit/submission_leaderboard.json",
    )
    assert df_lb_s["username"].to_list() == ["team_a", "scient.ing", "team_c"]
    assert "open_code_rank" not in df_lb_s.columns
    assert lb_sum_s["cld_indistinguishable_span"]["top_username"] == "team_a"
    assert lb_sum_s["cld_indistinguishable_span"]["bottom_username"] == "team_c"
    # Exact tie on lddt_lp_mean (0.98 for scient.ing and team_c) gets equal competition rank 2
    lp_ranks = dict(
        zip(df_lb_s["username"].to_list(), df_lb_s["lddt_lp_rank"].to_list(), strict=True)
    )
    assert lp_ranks == {"team_a": 1, "scient.ing": 2, "team_c": 2}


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
    assert int(df_cf["s5_pass_pb27"].cast(pl.Int64).sum()) == 400
    assert int(df_cf["s5_pass_official"].cast(pl.Int64).sum()) == 268
    assert int(df_cf["s10_pass_official"].cast(pl.Int64).sum()) == 290
    assert int((df_cf["outcome_2x2"] == "cofold_rescued").cast(pl.Int64).sum()) == 40
    assert int((df_cf["outcome_2x2"] == "cofold_regressed").cast(pl.Int64).sum()) == 18
    assert int(df_cf["oracle_either_pass"].cast(pl.Int64).sum()) == 308
    # REV-010: all_400 calibration & risk-coverage tables contain homogeneous n=400 predictors only
    assert set(df_cal.filter(pl.col("stratum") == "all_400")["n"].unique().to_list()) == {400}
    assert set(df_rc.filter(pl.col("subset") == "all_400")["n_total"].unique().to_list()) == {400}
    t1_cf = df_cf.filter(pl.col("selected_engine") == "track1_physics")
    assert t1_cf.height == 124
    assert float(t1_cf["delta_bisy_rmsd_a"].abs().max()) == pytest.approx(0.0, abs=1e-6)  # type: ignore[arg-type]

    # Re-running deterministic taxonomy, risk-coverage, stratified, and counterfactual builders
    assert classify_failure_taxonomy(df_pt).height == 400
    assert build_risk_coverage_table(df_pt).shape == df_rc.shape
    assert build_stratified_breakdown_table(df_pt).shape == df_st.shape
    cal_recheck, _ = build_confidence_calibration_table(df_pt, n_boot=20, n_perm=20, seed=1)
    assert cal_recheck.shape == df_cal.shape
    cf_recheck = summarize_physics_vs_cofold(
        df_cf,
        df_lb,
        submission_leaderboard_json=REPO_ROOT / "results/audit/submission_leaderboard.json",
        n_boot=50,
        seed=1,
    )
    assert cf_recheck["headline"]["all_400"]["delta_hits"] == 22
    lb_gen = cf_recheck["leaderboard_and_split_generalization"]
    assert lb_gen["s5_rank_all_56"] == 25
    assert lb_gen["oracle_rank_all_56"] == 8
    assert "s5_rank_open_code" not in lb_gen
    assert "oracle_rank_open_code" not in lb_gen
    assert lb_gen["s5_public200_hits"] == 143
    assert lb_gen["s10_public200_hits"] == 146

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
    assert summary["leaderboard_summary"]["scienting_row"]["lddt_lp_rank"] == 5
    assert "open_code_rank" not in summary["leaderboard_summary"]["scienting_row"]
    # REV-013: cryptographic corpus digest and S5 PB-27 digest recorded in input_digests
    digs = summary["input_digests"]
    assert digs["unblinded_crystals_count"] == "400"
    assert len(digs["unblinded_crystals_corpus_sha256"]) == 64
    assert len(digs["track1_physics_pb27_json_sha256"]) == 64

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
