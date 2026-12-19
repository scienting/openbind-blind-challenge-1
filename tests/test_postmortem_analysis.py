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
    PostmortemConfig,
    PostmortemError,
    analyze_unblinded_crystal,
    build_a5_complex_pdb,
    build_confidence_calibration_table,
    build_risk_coverage_table,
    build_stratified_breakdown_table,
    classify_failure_taxonomy,
    compute_calibrated_lig_confidence,
    evaluate_surgical_patches_before_after,
    evaluate_target_complex,
    extract_complex_interactions,
    load_and_analyze_leaderboard,
    mcnemar_exact_p,
    parse_confidence_dict,
    run_archive_pb27_audit,
    set_prf_counts,
    summarize_physics_vs_cofold,
    verify_local_vs_official_parity,
)
from scienting.openbind1.postmortem import a5_merges as pm_a5
from scienting.openbind1.postmortem import breakdowns as pm_brk
from scienting.openbind1.postmortem import calibration as pm_cal
from scienting.openbind1.postmortem import chem_utils as pm_chem
from scienting.openbind1.postmortem import cofold_pool as pm_pool
from scienting.openbind1.postmortem import cofold_pool_io as pm_pool_io
from scienting.openbind1.postmortem import cofold_pool_summary as pm_pool_sum
from scienting.openbind1.postmortem import counterfactual as pm_cf
from scienting.openbind1.postmortem import crystals as pm_crystals
from scienting.openbind1.postmortem import leaderboard as pm_lb
from scienting.openbind1.postmortem import metrics as pm
from scienting.openbind1.postmortem import pb27_audit as pm_pb27
from scienting.openbind1.postmortem import pipeline_loaders as pm_loaders
from scienting.openbind1.postmortem import summary as pm_sum
from scienting.openbind1.postmortem.counterfactual_summary import _paired_slice
from scienting.openbind1.postmortem.evaluator import _nonchiral_matches
from scienting.openbind1.structure_analysis import types as sa_types
from scienting.openbind1.structure_analysis.alignment import load_reference_7h2o
from scienting.openbind1.validation import gates as val_gates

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
    "openbind-blind-challenge-1-" + "private",
    "analysis" + "_v2",
)


def test_postmortem_package_has_zero_scipy_or_sklearn_imports() -> None:
    """Assert every postmortem/ module is <= 400 lines with zero scipy/sklearn/top-level pb."""
    offenders: list[str] = []
    oversized: list[str] = []
    for py_path in sorted(POSTMORTEM_SRC.glob("*.py")):
        src_text = py_path.read_text(encoding="utf-8")
        n_lines = len(src_text.splitlines())
        if n_lines > 400:
            oversized.append(f"{py_path.name}: {n_lines} lines > 400")
        tree = ast.parse(src_text, filename=str(py_path))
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
        # Ensure posebusters is never imported at module top level (keeps default env runnable).
        for top_node in tree.body:
            if isinstance(top_node, ast.Import):
                for alias in top_node.names:
                    if alias.name.split(".", 1)[0] == "posebusters":
                        offenders.append(f"{py_path.name}: top-level import {alias.name}")
            elif (
                isinstance(top_node, ast.ImportFrom)
                and top_node.module
                and top_node.module.split(".", 1)[0] == "posebusters"
            ):
                offenders.append(f"{py_path.name}: top-level from {top_node.module}")
    assert not oversized, "Oversized postmortem/ modules: " + ", ".join(oversized)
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

    # REV-002 / REV-301 Case C: both crystal and prediction inverted (S) vs input (R) -> penalize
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
    assert rec_both_inv.bisy_rmsd_a == pytest.approx(20.0)
    assert rec_both_inv.lddt_pli == pytest.approx(0.0)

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


def test_cofold_pool_io_a5_builder_interactions_and_pb27_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify co-fold IO parsing, A5 PDB assembly, 3D interaction profiling, and PB-27 guards."""
    # Co-fold path inference and confidence parsing (Protenix matrix vs. OpenFold3 dict)
    assert (
        pm_pool_io.infer_engine_from_path(
            "of3_out/blind_challenge_002_195aa/seed_1/blind_challenge_002_195aa_sample_1_model.cif"
        )
        == "openfold3"
    )
    assert (
        pm_pool_io.infer_engine_from_path(
            "protenix_out/blind_challenge_002_195aa/seed_101/predictions/blind_challenge_002_195aa_sample_0.cif"
        )
        == "protenix"
    )
    ptx_conf = parse_confidence_dict(
        {
            "iptm": 0.90,
            "ranking_score": 0.88,
            "plddt": 0.95,
            "chain_pair_iptm": [[0.9, 0.9, 0.8], [0.9, 0.9, 0.915], [0.8, 0.915, 0.9]],
        },
        "protenix",
    )
    assert ptx_conf["lig_iptm"] == pytest.approx(0.915)
    assert compute_calibrated_lig_confidence(ptx_conf, "protenix", n_heavy=22) == pytest.approx(
        (0.915 - 0.84) / (0.99 - 0.84)
    )
    of3_conf = parse_confidence_dict(
        {"iptm": 0.85, "sample_ranking_score": 0.80, "chain_pair_iptm": {"(B, C)": 0.735}},
        "openfold3",
    )
    assert of3_conf["lig_iptm"] == pytest.approx(0.735)
    assert compute_calibrated_lig_confidence(of3_conf, "openfold3", n_heavy=12) == pytest.approx(
        (0.735 - 0.58) / (0.89 - 0.58)
    )

    # A5 complex assembly + native 3D interaction profiling + REV-005 serial/CONECT gate parity
    rec_txt = (REPO_ROOT / "data/holo_library/receptors_154/7H26.pdb").read_text(encoding="utf-8")
    a5_sdf = REPO_ROOT / "results/poses/a5_merges_blind400/blind_challenge_003_a5.sdf"
    a5_pdb = build_a5_complex_pdb(rec_txt, a5_sdf)
    st_a5 = gemmi.read_pdb_string(a5_pdb)
    assert [ch.name for ch in st_a5[0]] == ["A", "B", "C"]
    a5_path = tmp_path / "blind_challenge_003_a5.pdb"
    a5_path.write_text(a5_pdb, encoding="utf-8")
    fmt_ok, fmt_errs, _ = val_gates._check_pdb_format_and_conect(a5_path, st_a5)
    assert fmt_ok is True, f"A5 PDB failed gates serial/CONECT check: {fmt_errs}"
    from rdkit import Chem

    a5_smi = Chem.MolToSmiles(Chem.RemoveAllHs(Chem.SDMolSupplier(str(a5_sdf), removeHs=True)[0]))
    prof = extract_complex_interactions(st_a5, load_reference_7h2o(REF_7H2O_PDB), smiles=a5_smi)
    assert len(prof.contacts_4a) >= 5
    assert len(prof.typed_plif) >= 3
    assert ("A", 83) in prof.salt_bridges and ("A", 83) not in prof.hbonds
    assert prof.buried_sasa_a2 > 100.0
    # Exact empty-set and non-empty set_prf_counts contract
    assert set_prf_counts(frozenset(), frozenset()) == (0, 0, 0, None, None, None, None)
    tp, fp, fn, prec, rec, f1, jacc = set_prf_counts(
        frozenset({("B", 129), ("B", 161)}), frozenset({("B", 161), ("B", 51)})
    )
    assert (tp, fp, fn) == (1, 1, 1)
    assert prec == pytest.approx(0.5)
    assert rec == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)
    assert jacc == pytest.approx(1.0 / 3.0)

    # REV-010: rightmost 'results' label, H/HOH protein stripping, and explicit-CONECT guard
    assert (
        pm_pb27._display_archive_label(
            Path("/tmp/results/private/results/releases/track1_physics_trunk.zip")
        )
        == "results/releases/track1_physics_trunk.zip"
    )
    st_dirty = gemmi.read_pdb_string(rec_txt)
    hoh = gemmi.Residue()
    hoh.name = "HOH"
    hoh.seqid = gemmi.SeqId(901, " ")
    ow = gemmi.Atom()
    ow.name = "O"
    ow.element = gemmi.Element("O")
    ow.pos = gemmi.Position(0.0, 0.0, 0.0)
    hoh.add_atom(ow)
    st_dirty[0]["A"].add_residue(hoh)
    h_atom = gemmi.Atom()
    h_atom.name = "H"
    h_atom.element = gemmi.Element("H")
    h_atom.pos = gemmi.Position(1.0, 1.0, 1.0)
    st_dirty[0]["A"][0].add_atom(h_atom)
    clean_prot = gemmi.read_pdb_string(pm_pb27._extract_protein_only_pdb(st_dirty))
    assert all(res.name != "HOH" for ch in clean_prot[0] for res in ch)
    assert all(at.element != gemmi.Element("H") for ch in clean_prot[0] for res in ch for at in res)
    no_conect_pdb = "\n".join(ln for ln in a5_pdb.splitlines() if not ln.startswith("CONECT"))
    assert pm_pb27._extract_ligand_explicit_conect(a5_pdb, a5_smi).GetNumHeavyAtoms() > 5
    with pytest.raises(ValueError, match="Explicit-CONECT"):
        pm_pb27._extract_ligand_explicit_conect(no_conect_pdb, a5_smi)

    # PB-27 CLI helper fails fast with clear physics-env hint when posebusters is absent
    monkeypatch.setattr(pm_pb27.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(PostmortemError, match="pixi run -e physics"):
        run_archive_pb27_audit(
            archive_zip=REPO_ROOT / "results/releases/track1_physics_trunk.zip",
            target_smiles={"blind_challenge_001": "C"},
            out_json=tmp_path / "pb.json",
            workers=1,
        )


def test_r2_adversarial_civer_regressions(tmp_path: Path) -> None:
    """CIVER regression suite for Round-2 adversarial findings REV-001..REV-012."""
    import tarfile
    import warnings

    from rdkit import Chem
    from rdkit.Chem import AllChem

    # REV-001: check_heavy_tetrahedral_volume accepts 3D chiral C and rejects flattened center
    mol_tet = Chem.AddHs(Chem.MolFromSmiles("C[C@H](N)C(=O)O"))
    assert AllChem.EmbedMolecule(mol_tet, randomSeed=42) == 0
    mol_noh = Chem.RemoveHs(mol_tet)
    id_map = (tuple(range(mol_noh.GetNumAtoms())),)
    tet_ok, min_v = pm_pool.check_heavy_tetrahedral_volume(mol_noh, mol_noh, id_map)
    assert tet_ok is True and min_v is not None and min_v >= 0.20
    conf = mol_noh.GetConformer()
    for i in range(mol_noh.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x, p.y, 0.0))
    flat_ok, flat_v = pm_pool.check_heavy_tetrahedral_volume(mol_noh, mol_noh, id_map)
    assert flat_ok is False and flat_v == pytest.approx(0.0, abs=1e-9)

    # REV-002 + REV-001: double-inverted (S) CIF on (R)-input/(S)-crystal MUST be penalized,
    # and a PB-27-failing valid CIF must fail pass_raw_official while passing geom_stereo_1p5.
    ref_st = gemmi.read_structure(str(REF_7H2O_PDB))
    asp129_cg = ref_st[0]["B"]["129"][0]["CG"][0].pos
    center = np.array([asp129_cg.x + 3.5, asp129_cg.y, asp129_cg.z], dtype=np.float64)
    mol_r = Chem.AddHs(Chem.MolFromSmiles("N[C@H](C)C(=O)O"))
    assert AllChem.EmbedMolecule(mol_r, randomSeed=7) == 0
    mol_r = Chem.RemoveHs(mol_r)
    pts_r = mol_r.GetConformer().GetPositions()
    pts_r = pts_r - pts_r.mean(axis=0) + center
    pts_s = pts_r.copy()
    pts_s[:, 2] = 2.0 * center[2] - pts_s[:, 2]

    def _mk_complex(mol: Chem.Mol, pts: np.ndarray, *, as_cif: bool) -> str:
        st = ref_st.clone()
        ch = gemmi.Chain("C")
        res = gemmi.Residue()
        res.name = "LIG"
        res.seqid = gemmi.SeqId(1, " ")
        for idx, atom in enumerate(mol.GetAtoms()):
            ga = gemmi.Atom()
            ga.name = f"{atom.GetSymbol()}{idx + 1}"
            ga.element = gemmi.Element(atom.GetSymbol())
            ga.pos = gemmi.Position(float(pts[idx, 0]), float(pts[idx, 1]), float(pts[idx, 2]))
            res.add_atom(ga)
        ch.add_residue(res)
        st[0].add_chain(ch)
        return st.make_mmcif_document().as_string() if as_cif else st.make_pdb_string()

    ref_s_pdb = _mk_complex(mol_r, pts_s, as_cif=False)
    cif_s = _mk_complex(mol_r, pts_s, as_cif=True)
    cif_r = _mk_complex(mol_r, pts_r, as_cif=True)
    sub_r_pdb = _mk_complex(mol_r, pts_r, as_cif=False)
    pm_pool._init_pool_worker(str(REF_7H2O_PDB))
    recs = pm_pool._score_one_target_pool(
        (
            "syn_001",
            "N[C@H](C)C(=O)O",
            ref_s_pdb,
            sub_r_pdb,
            "ptx_r_pb_fail",
            [
                ("protenix", "ptx_s_double_inv", cif_s.encode("utf-8"), {"lig_iptm": 0.9}, True),
                ("protenix", "ptx_r_pb_fail", cif_r.encode("utf-8"), {"lig_iptm": 0.8}, False),
            ],
        )
    )
    by_tag = {r.pose_tag: r for r in recs}
    r_inv = by_tag["ptx_s_double_inv"]
    assert r_inv.raw_cif_stereo_ok is False
    assert r_inv.bisy_rmsd_a == pytest.approx(20.0)
    assert r_inv.lddt_pli == pytest.approx(0.0)
    assert r_inv.bisy_rmsd_nonchiral_a < 1.0
    assert r_inv.pass_raw_official is False and r_inv.pass_raw_geom_stereo_1p5 is False
    assert r_inv.pass_geometry_only_1p5 is True
    r_pbf = by_tag["ptx_r_pb_fail"]
    assert r_pbf.raw_cif_stereo_ok is True and r_pbf.raw_cif_tet_vol_ok is True
    assert r_pbf.raw_cif_pb27_pass is False
    assert r_pbf.pass_raw_geom_stereo_1p5 is True and r_pbf.pass_raw_official is False

    # REV-001 + REV-003 + REV-009: summarize_cofold_pool_oracle PB-27 rescue, stereo count,
    # and extract_ok=False / cal_conf=None ranking guard on synthetic 278-target pool.
    assert compute_calibrated_lig_confidence({}, "protenix", 22) is None
    bad_tar = tmp_path / "bad_conf_raw_cofold_outputs.tar.gz"
    import io

    with tarfile.open(bad_tar, "w:gz") as tf:
        for mname, payload in (
            (
                "protenix_out/blind_challenge_001_195aa/seed_1/predictions/"
                "blind_challenge_001_195aa_sample_0.cif",
                b"data_x\n",
            ),
            (
                "protenix_out/blind_challenge_001_195aa/seed_1/predictions/"
                "blind_challenge_001_195aa_summary_confidence_sample_0.json",
                b"{corrupt json",
            ),
        ):
            ti = tarfile.TarInfo(name=mname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    with pytest.raises(PostmortemError, match="Corrupt companion confidence JSON"):
        pm_pool_io.read_tarballs_by_target([bad_tar], {"blind_challenge_001"})
    tids_u = [f"t_{i:03d}" for i in range(278)]
    pool_rows: list[dict[str, object]] = []
    pt_rows: list[dict[str, object]] = []
    cf_rows: list[dict[str, object]] = []
    for i, tid in enumerate(tids_u):
        is_rev = i >= 276
        pt_rows.append(
            {
                "target_id": tid,
                "track": "Track-1" if is_rev else "Track-2",
                "unlocked": True,
                "selected_engine": "track1_physics" if is_rev else "protenix",
                "receptor_policy": "hybrid_c_track1_verbatim"
                if is_rev
                else "hybrid_b1_cofold_soak",
                "tier_v2": "T1_high_cov_lead",
                "chiral_rebuilt_winner": False,
                "bisy_rmsd_a": 0.8,
                "lddt_pli": 0.92,
                "lddt_lp": 0.98,
                "pass_official": True,
            }
        )
        cf_rows.append({"target_id": tid, "s5_pass_official": True})
        # Pose 0: for t_000, PB-27 fails on raw CIF (rescued by Stage-08); valid cal_conf=0.05
        pb_ok = i != 0
        pool_rows.append(
            {
                "target_id": tid,
                "engine": "protenix",
                "pose_tag": "p0",
                "extract_ok": True,
                "raw_cif_stereo_ok": True,
                "raw_cif_tet_vol_ok": True,
                "raw_min_tet_vol_a3": 0.5,
                "raw_cif_pb27_pass": pb_ok,
                "lig_iptm": 0.90,
                "cal_conf": 0.05,
                "ranking_score": 0.80,
                "bisy_rmsd_a": 0.8,
                "lddt_pli": 0.92,
                "lddt_lp": 0.98,
                "bisy_rmsd_nonchiral_a": 0.8,
                "lddt_pli_nonchiral": 0.92,
                "pass_raw_geom_stereo_1p5": True,
                "pass_raw_official": pb_ok,
                "pass_geometry_only_1p5": True,
                "is_submitted_winner": not is_rev,
                "lig_rmsd_to_submitted_a": 0.1,
            }
        )
        # Pose 1: for t_001, extract_ok=False with cal_conf=None (must NOT inflate stereo fails
        # or win top-1 selection over valid pose 0 with low cal_conf=0.05!)
        ext_ok = i != 1
        pool_rows.append(
            {
                "target_id": tid,
                "engine": "openfold3",
                "pose_tag": "p1",
                "extract_ok": ext_ok,
                "raw_cif_stereo_ok": ext_ok,
                "raw_cif_tet_vol_ok": ext_ok,
                "raw_min_tet_vol_a3": 0.5 if ext_ok else None,
                "raw_cif_pb27_pass": ext_ok,
                "lig_iptm": 0.95 if not ext_ok else 0.70,
                "cal_conf": None if not ext_ok else 0.01,
                "ranking_score": 0.70,
                "bisy_rmsd_a": 0.9 if ext_ok else 20.0,
                "lddt_pli": 0.90 if ext_ok else 0.0,
                "lddt_lp": 0.98 if ext_ok else 0.0,
                "bisy_rmsd_nonchiral_a": 0.9 if ext_ok else 20.0,
                "lddt_pli_nonchiral": 0.90 if ext_ok else 0.0,
                "pass_raw_geom_stereo_1p5": ext_ok,
                "pass_raw_official": ext_ok,
                "pass_geometry_only_1p5": ext_ok,
                "is_submitted_winner": False,
                "lig_rmsd_to_submitted_a": 0.2 if ext_ok else None,
            }
        )
    syn_sum = pm_pool_sum.summarize_cofold_pool_oracle(
        df_pool=pl.DataFrame(pool_rows, infer_schema_length=None),
        df_per_target=pl.DataFrame(pt_rows),
        df_cf=pl.DataFrame(cf_rows),
    )
    assert syn_sum["pool_coverage"]["n_extract_failed"] == 1
    assert syn_sum["pool_coverage"]["n_raw_stereo_failed_poses"] == 0
    assert syn_sum["pool_coverage"]["n_targets_with_any_raw_stereo_fail"] == 0
    e2_syn = syn_sum["causal_stage08_postprocessing"]["e2_soaked_excl_chiral_rebuilt"]
    assert e2_syn["rescued_by_stage08"] == 1
    assert e2_syn["geom_stereo_no_pb27_rescued"] == 0
    assert syn_sum["ranking_baselines_track2"]["top1_calibrated_conf"]["hits"] == 275
    assert syn_sum["ranking_baselines_track2"]["top1_raw_lig_iptm"]["hits"] == 275
    # REV-359: dynamic n_total (278 unlocked + 0 locked = 278, never hardcoded 400)
    assert syn_sum["full400_hybrid_ceilings"]["all400_s5_or_oracle20_official_pb27"]["n"] == 278

    # REV-004: interactions_audit selects dominant occupancy altloc & orthosteric S1 LIG
    ref_7h2o = load_reference_7h2o(REF_7H2O_PDB)
    st_alt = ref_st.clone()
    od1 = st_alt[0]["B"]["129"][0]["OD1"][0].pos
    ch_c = gemmi.Chain("C")
    res_alt = gemmi.Residue()
    res_alt.name = "LIG"
    res_alt.seqid = gemmi.SeqId(1, " ")
    for alt, occ, dx in (("A", 0.30, 12.0), ("B", 0.70, 2.8)):
        na = gemmi.Atom()
        na.name = "N1"
        na.altloc = alt
        na.occ = occ
        na.element = gemmi.Element("N")
        na.pos = gemmi.Position(od1.x + dx, od1.y, od1.z)
        res_alt.add_atom(na)
    ch_c.add_residue(res_alt)
    st_alt[0].add_chain(ch_c)
    prof_alt = extract_complex_interactions(st_alt, ref_7h2o)
    assert ("B", 129) in prof_alt.contacts_4a

    st_dup = ref_st.clone()
    ch_dup = gemmi.Chain("C")
    for seq_n, dx in ((1, 30.0), (2, 2.8)):
        r_lig = gemmi.Residue()
        r_lig.name = "LIG"
        r_lig.seqid = gemmi.SeqId(seq_n, " ")
        na = gemmi.Atom()
        na.name = "N1"
        na.element = gemmi.Element("N")
        na.pos = gemmi.Position(od1.x + dx, od1.y, od1.z)
        r_lig.add_atom(na)
        ch_dup.add_residue(r_lig)
    st_dup[0].add_chain(ch_dup)
    prof_dup = extract_complex_interactions(st_dup, ref_7h2o)
    assert ("B", 129) in prof_dup.contacts_4a

    # REV-012: empty-slice _slice_summary emits zero warnings; duplicate tarball basename fails
    empty_a5 = pl.read_parquet(PROCESSED_DIR / "postmortem_a5_merges.parquet").head(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        empty_res = pm_a5._slice_summary(empty_a5)
    assert not caught
    assert math.isnan(empty_res["a5_mean_lddt_lp"])

    d1, d2 = tmp_path / "a", tmp_path / "b"
    d1.mkdir()
    d2.mkdir()
    for d in (d1, d2):
        with tarfile.open(d / "dup_raw_cofold_outputs.tar.gz", "w:gz"):
            pass
    sha_file = tmp_path / "SHA256SUMS.txt"
    sha_file.write_text(f"{'0' * 64}  dup_raw_cofold_outputs.tar.gz\n", encoding="utf-8")
    with pytest.raises(PostmortemError, match="Duplicate"):
        pm_pool_io.discover_and_verify_cofold_tarballs(tmp_path, sha_file)

    # REV-006: 10_audits.smk declares all 11 Parquets, tracked inputs, and --require-release-assets
    smk_txt = (REPO_ROOT / "workflow/rules/10_audits.smk").read_text(encoding="utf-8")
    for token in (
        "cofold_pool_pb27_json=",
        "base_assembly_tel=",
        "a5_medoid_receptors=",
        "a5_merge_sdfs=",
        "cofold_pool_oracle=",
        "surgical_patches=",
        "--require-release-assets",
    ):
        assert token in smk_txt, f"Missing {token!r} in workflow/rules/10_audits.smk"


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
        "postmortem_cofold_pool_oracle.parquet",
        "postmortem_surgical_patches.parquet",
        "postmortem_a5_merges.parquet",
        "postmortem_interaction_recovery.parquet",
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
    df_pool = pl.read_parquet(PROCESSED_DIR / "postmortem_cofold_pool_oracle.parquet")
    df_pat = pl.read_parquet(PROCESSED_DIR / "postmortem_surgical_patches.parquet")
    df_a5 = pl.read_parquet(PROCESSED_DIR / "postmortem_a5_merges.parquet")
    df_int = pl.read_parquet(PROCESSED_DIR / "postmortem_interaction_recovery.parquet")

    assert df_pt.height == 400
    assert df_cr.height == 400
    assert df_lb.height == 56
    assert df_cf.height == 400
    assert df_pool.height == 5560
    assert df_pat.height == 7
    assert df_a5.height == 81
    assert df_int.height == 400
    assert df_cal.height == 200
    assert df_rc.height >= 1000
    assert df_st.height >= 70
    assert int(df_cal["n"].min()) >= 10  # type: ignore[arg-type]
    assert int(df_rc["n_total"].min()) >= 10  # type: ignore[arg-type]
    assert "pass_raw_stage08_strict" in df_pool.columns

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
    # REV-010 / REV-351: EVERY (threshold, stratum) calibration group has strictly homogeneous n
    for grp_vals in df_cal.group_by(["threshold", "stratum"]).agg(pl.col("n").n_unique())["n"]:
        assert int(grp_vals) == 1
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
        ("cofold_pool_oracle", df_pool),
        ("surgical_patches", df_pat),
        ("a5_merges", df_a5),
        ("interaction_recovery", df_int),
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
    pb27_text = (REPO_ROOT / "results/audit/track1_physics_trunk_posebusters.json").read_text(
        encoding="utf-8"
    )
    pool_pb27_text = (REPO_ROOT / "results/audit/cofold_pool_posebusters.json").read_text(
        encoding="utf-8"
    )
    for tok in FORBIDDEN_LEAK_TOKENS:
        assert tok not in summary_text, f"Forbidden token {tok!r} in postmortem_summary.json"
        assert tok not in pb27_text, f"Forbidden token {tok!r} in track1 PB-27 ledger"
        assert tok not in pool_pb27_text, f"Forbidden token {tok!r} in cofold pool PB-27 ledger"
    summary = json.loads(summary_text)
    assert summary["scorer_parity"]["parity_verified"] is True
    assert summary["leaderboard_summary"]["scienting_row"]["lddt_lp_rank"] == 5
    assert "open_code_rank" not in summary["leaderboard_summary"]["scienting_row"]
    # Cryptographic anchors: unblinded corpus, PB-27 ledgers, base_assembly + telemetry, 6 tarballs
    digs = summary["input_digests"]
    assert digs["unblinded_crystals_count"] == "400"
    assert len(digs["unblinded_crystals_corpus_sha256"]) == 64
    assert len(digs["track1_physics_pb27_json_sha256"]) == 64
    assert len(digs["cofold_pool_pb27_json_sha256"]) == 64
    assert len(digs["base_assembly_zip_sha256"]) == 64
    assert len(digs["base_assembly_telemetry_json_sha256"]) == 64
    assert len(digs["cofold_tarballs_sha256"]) == 6

    # New audit summary invariants: crystals, PB-27 co-fold pool, +7 patches, A5 merges, PLIF
    cr_s = summary["unblinded_crystals_summary"]
    assert cr_s["n_lig_altloc"] == 0
    assert cr_s["n_symmate_lt_4a"] == 58
    assert cr_s["n_symmate_lt_3a"] == 23
    pool_s = summary["cofold_pool_oracle"]
    cov = pool_s["pool_coverage"]
    assert cov["n_total_poses"] == 5560
    assert cov["n_extract_ok"] == 5551 and cov["n_extract_failed"] == 9
    assert cov["n_raw_stereo_failed_poses"] == 674
    assert cov["n_targets_with_any_raw_stereo_fail"] == 53
    assert cov["n_raw_tet_vol_failed_poses"] == 32
    assert cov["n_raw_pb27_pass_poses"] == 4656 and cov["n_raw_pb27_fail_poses"] == 895
    assert pool_s["track2_oracle_ceilings"]["oracle_20_official_pb27"]["hits"] == 217
    assert pool_s["track2_oracle_ceilings"]["oracle_20_geom_stereo_no_pb27"]["hits"] == 218
    assert pool_s["track2_oracle_ceilings"]["oracle_20_geometry_only"]["hits"] == 227
    assert pool_s["full400_hybrid_ceilings"]["all400_s5_or_oracle20_official_pb27"]["hits"] == 337
    assert (
        pool_s["full400_hybrid_ceilings"]["all400_s5_or_oracle20_geom_stereo_no_pb27"]["hits"]
        == 337
    )
    assert pool_s["full400_hybrid_ceilings"]["all400_s5_or_oracle20_geom"]["hits"] == 340
    assert pool_s["causal_stage08_postprocessing"]["all_track2_winners"]["rescued_by_stage08"] == 17
    assert (
        pool_s["causal_stage08_postprocessing"]["all_track2_winners"]["regressed_by_stage08"] == 0
    )
    assert (
        pool_s["causal_stage08_postprocessing"]["chiral_rebuilt_winners"]["rescued_by_stage08"]
        == 14
    )
    e2_nc = pool_s["causal_stage08_postprocessing"]["e2_soaked_excl_chiral_rebuilt"]
    assert e2_nc["rescued_by_stage08"] == 2 and e2_nc["regressed_by_stage08"] == 0
    assert e2_nc["geom_stereo_no_pb27_rescued"] == 0 and e2_nc["geom_stereo_no_pb27_regressed"] == 0
    assert (
        pool_s["causal_stage08_postprocessing"]["hybrid_a_raw_cofold"][
            "median_lig_rmsd_raw_to_shipped_a"
        ]
        < 0.01
    )

    # REV-008: all 7/7 surgical patch rows carry verified pre-patch engine, policy, and PB-27 pass
    assert all(bool(v) for v in df_pat["old_engine"].to_list())
    assert all(bool(v) for v in df_pat["old_policy"].to_list())
    assert all(bool(v) for v in df_pat["before_pb27_pass"].to_list())
    pat_s = summary["surgical_patches_before_after"]
    assert pat_s["n_byte_identical_unchanged"] == 393
    assert pat_s["base_assembly_total_hits_400"] == 292
    assert pat_s["submission_total_hits_400"] == 290
    assert pat_s["net_delta_hits"] == -2

    a5_s = summary["a5_merges_oracle"]
    assert a5_s["n_hygiene_pass_scored"] == 81
    assert a5_s["all_81"]["a5"]["hits"] == 32
    assert a5_s["all_81"]["a5_rescues_s10_miss_count"] == 0

    int_s = summary["interaction_recovery"]
    assert (
        int_s["by_subset"]["all_400"]["s10"]["typed_plif"]["micro_f1"]
        > int_s["by_subset"]["all_400"]["s5"]["typed_plif"]["micro_f1"]
    )
    assert (
        int_s["key_pharmacophores"]["asp129_salt_bridge"]["track2_s10"]["f1"]
        > int_s["key_pharmacophores"]["asp129_salt_bridge"]["track2_s5"]["f1"] + 0.15
    )

    # Raw postmortem data and external release assets remain strictly gitignored
    ignored_paths = [
        "data/raw/structure-dataset-unblinded",
        "data/raw/structure_leaderboard_rpahli8m.csv",
        "results/releases/base_assembly.zip",
        "results/cofold_chunks/ob1_stage2_chunk00_analysis/"
        "ob1_stage2_chunk00_raw_cofold_outputs.tar.gz",
    ]
    proc = subprocess.run(
        ["git", "check-ignore", *ignored_paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    ignored = set(proc.stdout.splitlines())
    for p in ignored_paths:
        assert p in ignored


def test_r3_adversarial_civer_regressions_3d_chem(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CIVER regression suite for Round-3 3D/chemistry/PB-27 findings REV-302..REV-311."""
    import hashlib
    import zipfile

    from rdkit import Chem
    from rdkit.Chem import AllChem

    ref_7h2o = load_reference_7h2o(REF_7H2O_PDB)
    ref_st = gemmi.read_structure(str(REF_7H2O_PDB))
    od1 = ref_st[0]["B"]["129"][0]["OD1"][0].pos
    center = ref_7h2o.orthosteric_centroid

    def _add_mol_chain(
        st: gemmi.Structure, mol: Chem.Mol, pts: np.ndarray, *, altloc: str = "", occ: float = 1.0
    ) -> None:
        ch = gemmi.Chain("C")
        res = gemmi.Residue()
        res.name = "LIG"
        res.seqid = gemmi.SeqId(1, " ")
        for idx, atom in enumerate(mol.GetAtoms()):
            ga = gemmi.Atom()
            ga.name = f"{atom.GetSymbol()}{idx + 1}"
            ga.element = gemmi.Element(atom.GetSymbol())
            ga.altloc = altloc or "\x00"
            ga.occ = occ
            ga.b_iso = 20.0
            ga.pos = gemmi.Position(float(pts[idx, 0]), float(pts[idx, 1]), float(pts[idx, 2]))
            res.add_atom(ga)
        ch.add_residue(res)
        st[0].add_chain(ch)

    # REV-302: raw CIF with 0 < |V| < 0.20 A^3, stereo_ok=True, pb27_ok=True passes official
    # (decoupled from pass_raw_stage08_strict).
    mol_ala_h = Chem.AddHs(Chem.MolFromSmiles("N[C@H](C)C(=O)O"))
    assert AllChem.EmbedMolecule(mol_ala_h, randomSeed=11) == 0  # type: ignore[attr-defined]
    mol_ala = Chem.RemoveHs(mol_ala_h)
    pts_ala = mol_ala.GetConformer().GetPositions()
    pts_ala = pts_ala - pts_ala.mean(axis=0) + center
    # Move only chiral C (idx 1) 90% toward the plane of its 3 heavy neighbors (0, 2, 3) so bonds
    # stay normal (~1.42 A) and chirality is preserved (|V| > 0) while |V| < 0.20 A^3.
    pts_shallow = pts_ala.copy()
    nbr_mean = pts_ala[[0, 2, 3]].mean(axis=0)
    pts_shallow[1] = 0.90 * nbr_mean + 0.10 * pts_ala[1]
    st_ref_ala = ref_st.clone()
    _add_mol_chain(st_ref_ala, mol_ala, pts_ala)
    st_sh = ref_st.clone()
    _add_mol_chain(st_sh, mol_ala, pts_shallow)
    pm_pool._init_pool_worker(str(REF_7H2O_PDB))
    recs_sh = pm_pool._score_one_target_pool(
        (
            "syn_tet",
            "N[C@H](C)C(=O)O",
            st_ref_ala.make_pdb_string(),
            st_ref_ala.make_pdb_string(),
            "p_shallow",
            [
                (
                    "protenix",
                    "p_shallow",
                    st_sh.make_mmcif_document().as_string().encode("utf-8"),
                    {"lig_iptm": 0.9},
                    True,
                ),
            ],
        )
    )
    r_sh = recs_sh[0]
    assert r_sh.raw_cif_stereo_ok is True
    assert r_sh.raw_cif_tet_vol_ok is False
    assert r_sh.pass_raw_official is True
    assert r_sh.pass_raw_stage08_strict is False

    # REV-303: 2-dimer ASU where Dimer 2 packing loop sits closer overall than Dimer 1 S1 quartet.
    st_2d = ref_st.clone()
    _add_mol_chain(st_2d, mol_ala, pts_ala)
    # Add a second dimer (D/E) shifted by +40 A, except one distal packing residue placed 2.0 A
    # from the ligand so all-atom distance favors D/E while S1 quartet strictly selects A/B.
    for old_n, new_n in (("A", "D"), ("B", "E")):
        ch_copy = st_2d[0][old_n].clone()
        ch_copy.name = new_n
        for res in ch_copy:
            for at in res:
                at.pos = gemmi.Position(at.pos.x + 40.0, at.pos.y, at.pos.z)
        if new_n == "E":
            # Move a non-S1 distal residue (seq 20) right next to the ligand.
            for at in ch_copy["20"][0]:
                at.pos = gemmi.Position(float(center[0] + 1.5), float(center[1]), float(center[2]))
        st_2d[0].add_chain(ch_copy)
    st_2d.cell = gemmi.UnitCell(120.0, 120.0, 120.0, 90.0, 90.0, 90.0)
    st_2d.spacegroup_hm = "P 1"
    pdb_2d = st_2d.make_pdb_string()
    ev_2d = evaluate_target_complex(
        target_id="syn_2dimer",
        smiles="N[C@H](C)C(=O)O",
        ref_pdb_text=pdb_2d,
        pred_pdb_text=st_ref_ala.make_pdb_string(),
        ref_7h2o=ref_7h2o,
    )
    assert ev_2d.bisy_rmsd_a < 0.05
    cr_2d = analyze_unblinded_crystal(target_id="syn_2dimer", pdb_text=pdb_2d, ref_7h2o=ref_7h2o)
    assert cr_2d.exp_tyr161_oh_shift_a < 0.1
    prof_2d = extract_complex_interactions(st_2d, ref_7h2o, smiles="N[C@H](C)C(=O)O")
    assert ("B", 129) in prof_2d.contacts_4a or ("B", 161) in prof_2d.contacts_4a

    # REV-304: altloc parity in crystals.py and evaluator.py (split A=0.30/B=0.70 and uniform B).
    st_unif_b = ref_st.clone()
    _add_mol_chain(st_unif_b, mol_ala, pts_ala, altloc="B", occ=0.55)
    st_unif_b.cell = gemmi.UnitCell(120.0, 120.0, 120.0, 90.0, 90.0, 90.0)
    st_unif_b.spacegroup_hm = "P 1"
    cr_unif = analyze_unblinded_crystal(
        target_id="syn_unif_b", pdb_text=st_unif_b.make_pdb_string(), ref_7h2o=ref_7h2o
    )
    assert cr_unif.lig_has_altloc is False
    assert cr_unif.lig_mean_occupancy == pytest.approx(0.55, abs=1e-3)

    st_split_tyr = ref_st.clone()
    _add_mol_chain(st_split_tyr, mol_ala, pts_ala)
    tyr_res = st_split_tyr[0]["B"]["161"][0]
    for at in list(tyr_res):
        at_b = at.clone()
        at.altloc, at.occ = "A", 0.30
        at.pos = gemmi.Position(at.pos.x + 3.0, at.pos.y, at.pos.z)  # minor conformer displaced
        at_b.altloc, at_b.occ = "B", 0.70  # dominant conformer matches pred
        tyr_res.add_atom(at_b)
    ev_alt = evaluate_target_complex(
        target_id="syn_split_tyr",
        smiles="N[C@H](C)C(=O)O",
        ref_pdb_text=st_split_tyr.make_pdb_string(),
        pred_pdb_text=st_ref_ala.make_pdb_string(),
        ref_7h2o=ref_7h2o,
    )
    assert ev_alt.pred_pocket_heavy_rmsd_a < 0.05

    # REV-305: bridging water requires polar N/O/S heavy atoms on both sides (all-C benzene -> 0).
    mol_bz_h = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    assert AllChem.EmbedMolecule(mol_bz_h, randomSeed=5) == 0  # type: ignore[attr-defined]
    mol_bz = Chem.RemoveHs(mol_bz_h)
    pts_bz = mol_bz.GetConformer().GetPositions()
    pts_bz = pts_bz - pts_bz.mean(axis=0) + np.array([od1.x + 3.5, od1.y, od1.z])
    st_bz = ref_st.clone()
    _add_mol_chain(st_bz, mol_bz, pts_bz)
    ch_w = gemmi.Chain("W")
    w_res = gemmi.Residue()
    w_res.name, w_res.seqid = "HOH", gemmi.SeqId(1, " ")
    wo = gemmi.Atom()
    wo.name, wo.element, wo.occ, wo.b_iso = "O", gemmi.Element("O"), 1.0, 20.0
    wo.pos = gemmi.Position(od1.x + 1.8, od1.y, od1.z)
    w_res.add_atom(wo)
    ch_w.add_residue(w_res)
    st_bz[0].add_chain(ch_w)
    st_bz.cell = gemmi.UnitCell(120.0, 120.0, 120.0, 90.0, 90.0, 90.0)
    st_bz.spacegroup_hm = "P 1"
    cr_bz = analyze_unblinded_crystal(
        target_id="syn_bz", pdb_text=st_bz.make_pdb_string(), ref_7h2o=ref_7h2o
    )
    assert cr_bz.exp_n_bridging_waters_3p5a == 0
    # Swap ligand to polar alanine placed next to OD1 + bridging water -> >= 1 bridging water.
    pts_pol = pts_ala - pts_ala.mean(axis=0) + np.array([od1.x + 3.6, od1.y, od1.z])
    st_pol = ref_st.clone()
    _add_mol_chain(st_pol, mol_ala, pts_pol)
    st_pol[0].add_chain(ch_w.clone())
    st_pol.cell = gemmi.UnitCell(120.0, 120.0, 120.0, 90.0, 90.0, 90.0)
    st_pol.spacegroup_hm = "P 1"
    cr_pol = analyze_unblinded_crystal(
        target_id="syn_pol", pdb_text=st_pol.make_pdb_string(), ref_7h2o=ref_7h2o
    )
    assert cr_pol.exp_n_bridging_waters_3p5a >= 1

    # REV-306: chemically typed pH-4.8 PLIF negative & positive controls.
    # 1) Neutral amide (N-methylacetamide) near Asp129.OD1 -> H-bond, NO salt bridge.
    mol_am_h = Chem.AddHs(Chem.MolFromSmiles("CC(=O)NC"))
    assert AllChem.EmbedMolecule(mol_am_h, randomSeed=3) == 0  # type: ignore[attr-defined]
    mol_am = Chem.RemoveHs(mol_am_h)
    pts_am = mol_am.GetConformer().GetPositions()
    n_idx = next(i for i, a in enumerate(mol_am.GetAtoms()) if a.GetSymbol() == "N")
    pts_am = pts_am - pts_am[n_idx] + np.array([od1.x + 2.8, od1.y, od1.z])
    st_am = ref_st.clone()
    _add_mol_chain(st_am, mol_am, pts_am)
    prof_am = extract_complex_interactions(st_am, ref_7h2o, smiles="CC(=O)NC")
    assert ("B", 129) not in prof_am.salt_bridges
    assert ("B", 129) in prof_am.hbonds
    # 2) Pure acceptor (acetone) near Asp129.OD1 & His51.NE2 -> NO H-bond to Asp129, NO salt bridge.
    mol_ac_h = Chem.AddHs(Chem.MolFromSmiles("CC(=O)C"))
    assert AllChem.EmbedMolecule(mol_ac_h, randomSeed=3) == 0  # type: ignore[attr-defined]
    mol_ac = Chem.RemoveHs(mol_ac_h)
    pts_ac = mol_ac.GetConformer().GetPositions()
    o_idx = next(i for i, a in enumerate(mol_ac.GetAtoms()) if a.GetSymbol() == "O")
    pts_ac = pts_ac - pts_ac[o_idx] + np.array([od1.x + 2.8, od1.y, od1.z])
    st_ac = ref_st.clone()
    _add_mol_chain(st_ac, mol_ac, pts_ac)
    prof_ac = extract_complex_interactions(st_ac, ref_7h2o, smiles="CC(=O)C")
    assert ("B", 129) not in prof_ac.hbonds
    assert ("B", 129) not in prof_ac.salt_bridges
    # 3) Positive control: protonated benzamidine near Asp129 -> salt bridge, NOT double-counted.
    mol_ba_h = Chem.AddHs(Chem.MolFromSmiles("NC(=N)c1ccccc1"))
    assert AllChem.EmbedMolecule(mol_ba_h, randomSeed=9) == 0  # type: ignore[attr-defined]
    mol_ba = Chem.RemoveHs(mol_ba_h)
    pts_ba = mol_ba.GetConformer().GetPositions()
    ba_n = next(i for i, a in enumerate(mol_ba.GetAtoms()) if a.GetSymbol() == "N")
    pts_ba = pts_ba - pts_ba[ba_n] + np.array([od1.x + 2.8, od1.y, od1.z])
    st_ba = ref_st.clone()
    _add_mol_chain(st_ba, mol_ba, pts_ba)
    prof_ba = extract_complex_interactions(st_ba, ref_7h2o, smiles="NC(=N)c1ccccc1")
    assert ("B", 129) in prof_ba.salt_bridges
    assert ("B", 129) not in prof_ba.hbonds

    # REV-307: IUPAC-2013 pseudo-asymmetric r/s center caught by check_heavy_tetrahedral_volume
    # and classified cleanly as cis_trans_ring_inversion vs flattened_stereocenter.
    meso_s = Chem.MolFromSmiles("C[C@H](O)[C@H](F)[C@H](O)C")
    meso_r = Chem.MolFromSmiles("C[C@H](O)[C@@H](F)[C@H](O)C")
    meso_flat = Chem.MolFromSmiles("C[C@H](O)C(F)[C@H](O)C")
    meso_h = Chem.AddHs(meso_s)
    assert AllChem.EmbedMolecule(meso_h, randomSeed=17) == 0  # type: ignore[attr-defined]
    meso_3d = Chem.RemoveHs(meso_h)
    cf_m = meso_3d.GetConformer()
    for i in range(meso_3d.GetNumAtoms()):
        p = cf_m.GetAtomPosition(i)
        cf_m.SetAtomPosition(i, (p.x, p.y, 0.0))
    ok_rs, vol_rs = pm_pool.check_heavy_tetrahedral_volume(
        meso_s, meso_3d, (tuple(range(meso_s.GetNumAtoms())),)
    )
    assert ok_rs is False and vol_rs == pytest.approx(0.0, abs=1e-9)
    m_rs, m_type, inp_s, _, crys_s = pm_chem.classify_stereo(meso_s, meso_r, meso_s, ())
    assert m_rs is False and m_type == "diastereomer_inversion"
    assert "3:s" in inp_s and "3:r" in crys_s
    # Pure r/s 1,4-disubstituted cyclohexane epimer classifies as cis_trans_ring_inversion
    cyc_cis = Chem.MolFromSmiles("C[C@H]1CC[C@@H](C)CC1")
    cyc_tr = Chem.MolFromSmiles("C[C@H]1CC[C@H](C)CC1")
    m_cy, cy_type, cy_in, _, cy_cr = pm_chem.classify_stereo(cyc_cis, cyc_tr, cyc_cis, ())
    assert m_cy is False and cy_type == "cis_trans_ring_inversion"
    assert cy_in == "1:s;4:s" and cy_cr == "1:r;4:r"
    _, flat_type, _, _, _ = pm_chem.classify_stereo(meso_s, meso_flat, meso_s, ())
    assert flat_type == "flattened_stereocenter"

    # REV-308: collinear Asp129 keeps extract_ok=True & cif_quadrant="missing"; empty CIF safe.
    st_col = st_ref_ala.clone()
    for an in ("CB", "CG", "OD1", "OD2"):
        st_col[0]["B"]["129"][0][an][0].pos = gemmi.Position(0.0, 0.0, 0.0)
    r_col = pm_pool._score_one_target_pool(
        (
            "syn_col",
            "N[C@H](C)C(=O)O",
            st_ref_ala.make_pdb_string(),
            st_ref_ala.make_pdb_string(),
            "p_col",
            [
                (
                    "protenix",
                    "p_col",
                    st_col.make_mmcif_document().as_string().encode("utf-8"),
                    {"lig_iptm": 0.9},
                    True,
                ),
                ("protenix", "p_empty", b"data_empty\n", {"lig_iptm": 0.5}, False),
            ],
        )
    )
    by_col = {r.pose_tag: r for r in r_col}
    assert by_col["p_col"].extract_ok is True
    assert by_col["p_col"].cif_quadrant == "missing"
    assert by_col["p_empty"].extract_ok is False
    with pytest.raises(ValueError, match="Empty structure"):
        pm_pb27._extract_protein_only_pdb(gemmi.Structure())

    # REV-309: _symmate_contacts ignores DMSO and returns None when no protein mate <= 12 A.
    st_p1 = ref_st.clone()
    _add_mol_chain(st_p1, mol_ala, pts_ala)
    st_p1.cell = gemmi.UnitCell(120.0, 120.0, 120.0, 90.0, 90.0, 90.0)
    st_p1.spacegroup_hm = "P 1"
    cr_p1 = analyze_unblinded_crystal(
        target_id="syn_p1", pdb_text=st_p1.make_pdb_string(), ref_7h2o=ref_7h2o
    )
    assert cr_p1.exp_min_symmate_dist_a is None
    assert cr_p1.exp_n_symmate_atoms_lt_4a == 0

    # REV-310: _extract_ligand_explicit_conect rejects extra CONECT & bad formal charge;
    # build_a5_complex_pdb strips REMARK/blank lines and rejects serial overflow > 99999.
    rec_txt = (REPO_ROOT / "data/holo_library/receptors_154/7H26.pdb").read_text(encoding="utf-8")
    a5_sdf = REPO_ROOT / "results/poses/a5_merges_blind400/blind_challenge_003_a5.sdf"
    a5_smi = Chem.MolToSmiles(Chem.RemoveAllHs(Chem.SDMolSupplier(str(a5_sdf), removeHs=True)[0]))
    noisy_rec = "REMARK synthetic header\n\n" + rec_txt + "\nREMARK trailing\n"
    clean_a5 = build_a5_complex_pdb(noisy_rec, a5_sdf)
    assert not any(ln.startswith(("REMARK", "HEADER")) for ln in clean_a5.splitlines())
    assert sum(1 for ln in clean_a5.splitlines() if ln.startswith("TER")) == 2
    a5_out = tmp_path / "noisy_a5.pdb"
    a5_out.write_text(clean_a5, encoding="utf-8")
    ok_fmt, errs_fmt, _ = val_gates._check_pdb_format_and_conect(
        a5_out, gemmi.read_pdb_string(clean_a5)
    )
    assert ok_fmt is True, f"Cleaned A5 failed gates: {errs_fmt}"
    # Spurious extra CONECT bond between first two ligand atoms must be rejected.
    het_sers = [int(ln[6:11]) for ln in clean_a5.splitlines() if ln.startswith("HETATM")]
    bad_conect = clean_a5 + f"CONECT{het_sers[0]:5d}{het_sers[-1]:5d}\n"
    with pytest.raises(ValueError, match="heavy-bond count mismatch"):
        pm_pb27._extract_ligand_explicit_conect(bad_conect, a5_smi)
    # Corrupted formal charge in PDB cols 79-80 must fail under strict_formal_charge=True.
    bad_chg_lines = []
    mutated = False
    for ln in clean_a5.splitlines():
        if ln.startswith("HETATM") and not mutated:
            ln = ln[:78].ljust(78) + "2+"
            mutated = True
        bad_chg_lines.append(ln)
    with pytest.raises(ValueError, match="formal-charge mismatch"):
        pm_pb27._extract_ligand_explicit_conect(
            "\n".join(bad_chg_lines) + "\n", a5_smi, strict_formal_charge=True
        )
    overflow_rec = rec_txt.replace("ATOM   1476", "ATOM  99998")
    with pytest.raises(PostmortemError, match="overflow"):
        build_a5_complex_pdb(overflow_rec, a5_sdf)

    # REV-311: direct synthetic integration test of evaluate_surgical_patches_before_after.
    tids_8 = [f"syn_t{i:02d}" for i in range(8)]
    base_zip = tmp_path / "base.zip"
    sub_zip = tmp_path / "sub.zip"
    unb_dir = tmp_path / "unb"
    unb_dir.mkdir()
    pdb_good = st_ref_ala.make_pdb_string()
    st_shifted = ref_st.clone()
    _add_mol_chain(st_shifted, mol_ala, pts_ala + np.array([5.0, 0.0, 0.0]))
    pdb_bad = st_shifted.make_pdb_string()
    with zipfile.ZipFile(base_zip, "w") as zb, zipfile.ZipFile(sub_zip, "w") as zs:
        for idx, tid in enumerate(tids_8):
            (unb_dir / f"{tid}.pdb").write_text(pdb_good, encoding="utf-8")
            zb.writestr(f"{tid}.pdb", pdb_good)
            # 7 patched (t00..t06): t00 regresses to pdb_bad, t01..t06 stay good; t07 unchanged.
            zs.writestr(f"{tid}.pdb", pdb_bad if idx == 0 else pdb_good)
    base_sha = hashlib.sha256(base_zip.read_bytes()).hexdigest()
    monkeypatch.setattr(
        "scienting.openbind1.postmortem.surgical_patches.EXPECTED_BASE_ASSEMBLY_SHA256",
        base_sha,
    )
    base_tel_path = tmp_path / "base.tel.json"
    base_tel_records = [
        {
            "target_id": tid if i < 8 else f"pad_{i:03d}",
            "selected_engine": "protenix",
            "receptor_policy": "hybrid_a_raw_cofold",
            "verify": {"pb_pass": True},
        }
        for i, tid in enumerate([*tids_8, *[f"pad_{j:03d}" for j in range(392)]])
    ]
    base_tel_path.write_text(
        json.dumps(
            {
                "sha256": base_sha,
                "final_zip_audit": {"all_pass": True, "n_pb27_pass": 400},
                "per_target": base_tel_records,
            }
        ),
        encoding="utf-8",
    )
    sub_tel_syn = {
        "surgical_patches": {
            tid: {
                "rule": "Rule_test",
                "new_engine": "protenix",
                "new_policy": "hybrid_a_raw_cofold",
            }
            for tid in tids_8[:7]
        }
    }
    df_pt_syn = pl.DataFrame(
        [
            {
                "target_id": tid,
                "selected_engine": "protenix",
                "receptor_policy": "hybrid_a_raw_cofold",
                "bisy_rmsd_a": 5.0 if i == 0 else 0.0,
                "lddt_pli": 0.1 if i == 0 else 1.0,
                "lddt_lp": 1.0,
                "pass_official": i != 0,
                "sub_quadrant": "compact_t",
                "exp_quadrant": "compact_t",
            }
            for i, tid in enumerate(tids_8)
        ]
    )
    res_pat = evaluate_surgical_patches_before_after(
        base_assembly_zip=base_zip,
        base_assembly_telemetry_json=base_tel_path,
        submission_zip=sub_zip,
        sub_tel=sub_tel_syn,
        target_smiles=dict.fromkeys(tids_8, "N[C@H](C)C(=O)O"),
        unblinded_dir=unb_dir,
        ref_7h2o_pdb=REF_7H2O_PDB,
        df_per_target=df_pt_syn,
        require=True,
    )
    assert res_pat is not None
    df_p_syn, sum_p_syn, _, _ = res_pat
    assert df_p_syn.height == 7
    assert sum_p_syn["n_byte_identical_unchanged"] == 1
    assert sum_p_syn["n_regressed"] == 1 and sum_p_syn["net_delta_hits"] == -1


def test_r3_adversarial_civer_regressions_stats_pipe(tmp_path: Path) -> None:
    """CIVER regression suite for Round-3 stats/schema/pipeline findings REV-351..REV-361."""
    # REV-352: NaN/null local columns or NaN CSV fields fail closed in leaderboard.py
    bad_csv = tmp_path / "nan_lb.csv"
    bad_csv.write_text(
        "Rank,Username,Success Rate (%),Submitted,Model Report Link,Significance (CLD),"
        "LDDT-PLI (mean),LDDT-PLI std,BiSyRMSD (mean),BiSyRMSD std,LDDT-LP (mean),LDDT-LP std,"
        "Successes,PoseBusters Successes,LDDT-PLI Successes,BiSyRMSD Successes,"
        "Proprietary Data,Open Code\n"
        "1,scient.ing,72.5,2026-12-16,https://s,a,NaN,0.01,1.60,0.10,0.98,0.001,"
        "290,400,314,292,No,Yes\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-finite float"):
        pm_lb._parse_leaderboard_rows(bad_csv, "scient.ing")

    df_nan_pt = pl.DataFrame(
        {
            "pass_official": [True] * 290 + [False] * 110,
            "pass_bisy_1p5": [True] * 292 + [False] * 108,
            "pass_lddt_pli": [True] * 314 + [False] * 86,
            "bisy_rmsd_a": [1.0] * 399 + [math.nan],
            "lddt_pli": [0.9] * 400,
            "lddt_lp": [0.98] * 400,
        }
    )
    lb_ok_sum = {
        "scienting_row": {
            "successes": 290,
            "bisy_rmsd_successes": 292,
            "lddt_pli_successes": 314,
            "bisy_rmsd_mean": 1.0,
            "lddt_pli_mean": 0.9,
            "lddt_lp_mean": 0.98,
            "bisy_rmsd_se": 0.1,
            "lddt_pli_se": 0.1,
            "lddt_lp_se": 0.01,
        }
    }
    with pytest.raises(ValueError, match=r"non-finite|null"):
        verify_local_vs_official_parity(df_per_target=df_nan_pt, lb_summary=lb_ok_sum)

    # REV-353: Track-1 parity summary reports NaN (not 0.0) when delta_bisy_rmsd_a has null/NaN
    df_cf_real = pl.read_parquet(PROCESSED_DIR / "postmortem_physics_vs_cofold.parquet")
    df_lb_real = pl.read_parquet(PROCESSED_DIR / "postmortem_leaderboard.parquet")
    first_t1_id = str(
        df_cf_real.filter(pl.col("selected_engine") == "track1_physics")["target_id"][0]
    )
    df_cf_nan = df_cf_real.with_columns(
        pl.when(pl.col("target_id") == first_t1_id)
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("delta_bisy_rmsd_a"))
        .alias("delta_bisy_rmsd_a")
    )
    cf_nan_sum = summarize_physics_vs_cofold(
        df_cf_nan,
        df_lb_real,
        submission_leaderboard_json=REPO_ROOT / "results/audit/submission_leaderboard.json",
        n_boot=20,
        seed=0,
    )
    assert math.isnan(cf_nan_sum["track1_verbatim_sanity"]["max_abs_delta_bisy_a"])

    # REV-354: single-cluster degenerate bootstrap returns NaN CIs/p-values, while length mismatch
    # still raises ValueError eagerly.
    y4 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    s4 = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    lo_1c, hi_1c = pm.murcko_cluster_bootstrap_ci(y4, s4, ["same"] * 4, pm.compute_auroc, n_boot=20)
    assert math.isnan(lo_1c) and math.isnan(hi_1c)
    d_1c, dlo, dhi, dp = pm.paired_murcko_bootstrap_delta(
        y4, s4, s4, ["same"] * 4, pm.compute_auroc, n_boot=20
    )
    assert d_1c == pytest.approx(0.0) and math.isnan(dlo) and math.isnan(dhi) and math.isnan(dp)
    with pytest.raises(ValueError, match="Invalid bootstrap args"):
        pm.murcko_cluster_bootstrap_ci(y4, s4, ["same"] * 3, pm.compute_auroc, n_boot=20)
    df_1c = pl.DataFrame(
        {
            "target_id": [f"t{i}" for i in range(4)],
            "murcko_scaffold": ["same"] * 4,
            "s5_pass_official": [False, False, True, True],
            "s10_pass_official": [True, True, True, True],
            "s5_bisy_rmsd_a": [3.0, 3.0, 0.8, 0.8],
            "s10_bisy_rmsd_a": [0.8, 0.8, 0.8, 0.8],
            "s5_lddt_pli": [0.5, 0.5, 0.9, 0.9],
            "s10_lddt_pli": [0.9, 0.9, 0.9, 0.9],
            "s5_lddt_lp": [0.98] * 4,
            "s10_lddt_lp": [0.98] * 4,
        }
    )
    sl_1c = _paired_slice(df_1c, "one_cluster", with_ci=True, n_boot=50, seed=0)
    assert all(math.isnan(v) for v in sl_1c["delta_pp_ci95"])

    # REV-355: mcnemar_exact_p rejects negative counts and handles n >= 1024 without OverflowError
    with pytest.raises(ValueError, match="non-negative"):
        mcnemar_exact_p(-1, 5)
    assert mcnemar_exact_p(512, 512) == pytest.approx(1.0, abs=1e-12)

    # REV-356: calibration._cal_row rejects out-of-domain probability scores (no silent clipping)
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        pm_cal._cal_row(
            ("triage_2p0", "all_400", "bad_prob", True),
            (y4, np.array([10.0, 20.0, 80.0, 90.0], dtype=np.float64), y4, y4),
            ["a", "b", "c", "d"],
            (10, 10, 0),
        )

    # REV-357: verify_cryptographic_anchors verifies risk_man["submission_zip_sha256"] == sub_sha
    f_sub = tmp_path / "sub.zip"
    f_sub.write_bytes(b"sub")
    f_risk = tmp_path / "risk.csv"
    f_risk.write_bytes(b"risk")
    sub_sha = pm_loaders.sha256_file(f_sub)
    risk_sha = pm_loaders.sha256_file(f_risk)
    cfg_bad = PostmortemConfig(
        unblinded_dir=tmp_path,
        leaderboard_csv=f_risk,
        submission_zip=f_sub,
        risk_triage_csv=f_risk,
    )
    with pytest.raises(PostmortemError, match="risk_manifest submission_zip_sha256 mismatch"):
        pm_loaders.verify_cryptographic_anchors(
            cfg_bad,
            {"sha256": sub_sha},
            {"preregistered_csv_sha256": risk_sha, "submission_zip_sha256": "0" * 64},
        )

    # REV-358: null/NaN bin values map cleanly to "unknown" (and None symmate -> ">=4.0A_none")
    df_bins_in = pl.DataFrame(
        {
            "max_tan_holo": [None, math.nan, 0.25],
            "heavy_atoms": [None, 12, 22],
            "resolution_angstrom": [None, math.nan, 1.5],
            "lig_mean_occupancy": [None, math.nan, 1.0],
            "exp_min_symmate_dist_a": [None, math.nan, 3.2],
            "defined_stereo_centers": [None, 0, 2],
        }
    )
    df_bins_out = pm_brk._ensure_bin_columns(df_bins_in)
    assert df_bins_out["tan_bin"].to_list() == ["unknown", "unknown", "<0.30"]
    assert df_bins_out["size_bin"].to_list() == ["unknown", "<=15_fragment", "21-25"]
    assert df_bins_out["resolution_bin"].to_list() == ["unknown", "unknown", "<=1.5A"]
    assert df_bins_out["occupancy_regime"].to_list() == ["unknown", "unknown", "full_1.0"]
    assert df_bins_out["symmate_contact_bin"].to_list() == [
        ">=4.0A_none",
        "unknown",
        "3.0-4.0A_contact",
    ]
    assert df_bins_out["stereo_bin"].to_list() == ["unknown", "achiral", ">=2_centers"]

    # REV-359: summarize_cofold_pool_oracle rejects unlocked=False overlap, uses dynamic n_total,
    # and sorts NaN score_col strictly last in _top1_selector_vs_s10.
    df_nan_rank = pl.DataFrame(
        {
            "target_id": ["t0", "t0"],
            "pose_tag": ["p_nan", "p_ok"],
            "extract_ok": [True, True],
            "lig_iptm": [math.nan, 0.65],
            "pass_raw_official": [False, True],
            "pass_raw_geom_stereo_1p5": [False, True],
            "pass_geometry_only_1p5": [False, True],
            "pass_official": [True, True],
        }
    )
    top1_nan = pm_pool_sum._top1_selector_vs_s10(df_nan_rank, {"t0": True}, score_col="lig_iptm")
    assert top1_nan["hits"] == 1
    df_bad_pool = pl.DataFrame(
        {
            "target_id": ["t0"],
            "engine": ["protenix"],
            "pose_tag": ["p0"],
            "extract_ok": [True],
            "raw_cif_stereo_ok": [True],
            "raw_cif_tet_vol_ok": [True],
            "raw_min_tet_vol_a3": [0.5],
            "raw_cif_pb27_pass": [True],
            "lig_iptm": [0.9],
            "cal_conf": [0.9],
            "ranking_score": [0.9],
            "bisy_rmsd_a": [0.8],
            "lddt_pli": [0.95],
            "lddt_lp": [0.98],
            "bisy_rmsd_nonchiral_a": [0.8],
            "lddt_pli_nonchiral": [0.95],
            "pass_raw_geom_stereo_1p5": [True],
            "pass_raw_official": [True],
            "pass_geometry_only_1p5": [True],
            "is_submitted_winner": [False],
            "lig_rmsd_to_submitted_a": [0.1],
        }
    )
    df_bad_pt = pl.DataFrame(
        {
            "target_id": ["t0"],
            "track": ["Track-1"],
            "unlocked": [False],
            "selected_engine": ["track1_physics"],
            "receptor_policy": ["hybrid_c_track1_verbatim"],
            "tier_v2": ["T1_high_cov_lead"],
            "chiral_rebuilt_winner": [False],
            "bisy_rmsd_a": [0.8],
            "lddt_pli": [0.95],
            "lddt_lp": [0.98],
            "pass_official": [True],
        }
    )
    with pytest.raises(PostmortemError, match="locked"):
        pm_pool_sum.summarize_cofold_pool_oracle(
            df_pool=df_bad_pool,
            df_per_target=df_bad_pt,
            df_cf=pl.DataFrame({"target_id": ["t0"], "s5_pass_official": [True]}),
        )

    # REV-360: extract_telemetry_df succeeds when >100 Track-1 None rows precede Track-2 floats
    tel_110 = {
        "per_target": [
            {
                "target_id": f"t_{i:03d}",
                "unlocked": i >= 105,
                "selected_engine": "track1_physics" if i < 105 else "protenix",
                "selected_rank": None if i < 105 else 1,
                "consensus_score": None if i < 105 else 0.88,
                "verify": {"pb_pass": True},
            }
            for i in range(110)
        ]
    }
    df_tel_110 = pm_loaders.extract_telemetry_df(tel_110)
    assert df_tel_110.height == 110
    assert float(df_tel_110.filter(pl.col("target_id") == "t_105")["consensus_score"][0]) == (
        pytest.approx(0.88)
    )

    # REV-361: deterministic tie-breaking across shuffled row order in summary & counterfactual
    df_tie_a = pl.DataFrame({"cat": ["b", "a", "c", "b", "a"]})
    df_tie_b = pl.DataFrame({"cat": ["a", "b", "c", "a", "b"]})
    assert list(pm_sum._group_counts(df_tie_a, "cat").items()) == list(
        pm_sum._group_counts(df_tie_b, "cat").items()
    )
    # Also verify pm_cf import used cleanly for Track-1 parity guard sanity
    assert callable(pm_cf.build_physics_vs_cofold_table)


def test_r4_r5_adversarial_civer_regressions() -> None:
    """CIVER regression suite for Round-4/5 findings REV-401, 402, 406, 501, 502, and 503."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from scienting.openbind1.postmortem import interactions_typing as pm_ityp

    ref_7h2o = load_reference_7h2o(REF_7H2O_PDB)
    ref_st = gemmi.read_structure(str(REF_7H2O_PDB))
    od1 = ref_st[0]["B"]["129"][0]["OD1"][0].pos
    gly151_n = ref_st[0]["B"]["151"][0]["N"][0].pos

    def _embed_complex(
        smiles: str, anchor_atom_idx: int, target_pos: gemmi.Position
    ) -> gemmi.Structure:
        mol_h = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(mol_h, randomSeed=19) == 0  # type: ignore[attr-defined]
        mol = Chem.RemoveHs(mol_h)
        pts = mol.GetConformer().GetPositions()
        pts = (
            pts - pts[anchor_atom_idx] + np.array([target_pos.x + 2.8, target_pos.y, target_pos.z])
        )
        st = ref_st.clone()
        ch = gemmi.Chain("C")
        res = gemmi.Residue()
        res.name, res.seqid = "LIG", gemmi.SeqId(1, " ")
        for i, atom in enumerate(mol.GetAtoms()):
            ga = gemmi.Atom()
            ga.name = f"{atom.GetSymbol()}{i + 1}"
            ga.element = gemmi.Element(atom.GetSymbol())
            ga.occ, ga.b_iso = 1.0, 20.0
            ga.pos = gemmi.Position(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]))
            res.add_atom(ga)
        ch.add_residue(res)
        st[0].add_chain(ch)
        return st

    # REV-401 PoC 1: protonated benzamidine nitrogens are cationic=True, hba=False -> zero
    # spurious H-bond against HBD-only B:Gly151.N (positioned on the N-side away from Gly151.O).
    smi_ba = "NC(=N)c1ccccc1"
    m_ba_p, _, _ = pm_ityp.protonate_ligand_ph48(
        smi_ba, v2_ph48=True, neutralize_all_carboxylates=False
    )
    pt_ba_p = pm_ityp._types_from_protonated_mol(m_ba_p)
    assert all(
        pt_ba_p[a.GetIdx()].cationic and not pt_ba_p[a.GetIdx()].hba
        for a in m_ba_p.GetAtoms()
        if a.GetAtomicNum() == 7
    )
    st_ba_gly = _embed_complex(smi_ba, 0, gemmi.Position(gly151_n.x - 5.6, gly151_n.y, gly151_n.z))
    prof_ba_gly = extract_complex_interactions(st_ba_gly, ref_7h2o, smiles=smi_ba)
    assert ("B", 151) in prof_ba_gly.contacts_4a
    assert ("B", 151) not in prof_ba_gly.hbonds
    # REV-401 PoC 2: unsymmetrical 5-methylbenzimidazolium & 2-aminopyridinium delocalize +1 onto
    # both conjugated N's (cationic=True, hba=False), catching Asp129 salt bridge cleanly.
    for smi_cat, n_idx in (("Cc1ccc2[nH]cnc2c1", 5), ("Nc1ncccc1", 0)):
        st_cat = _embed_complex(smi_cat, n_idx, od1)
        prof_cat = extract_complex_interactions(st_cat, ref_7h2o, smiles=smi_cat)
        assert ("B", 129) in prof_cat.salt_bridges
        assert ("B", 129) not in prof_cat.hbonds
        # Verify conjugated nitrogens have hba=False directly on protonated mol
        m_prot = Chem.MolFromSmiles(
            "Clc1ccc2[nH]c[nH+]c2c1" if "Cc1" in smi_cat else "Nc1[nH+]cccc1"
        )
        ptypes = pm_ityp._types_from_protonated_mol(m_prot)
        n_types = [ptypes[a.GetIdx()] for a in m_prot.GetAtoms() if a.GetAtomicNum() == 7]
        assert all(t.cationic and not t.hba for t in n_types)
    # REV-401 PoC 3: N-methylimidazole [nX3H0] has hba=False; pyridine-like [nX2] keeps hba=True
    m_nmeim = Chem.MolFromSmiles("Cn1ccnc1")
    pt_nmeim = pm_ityp._types_from_protonated_mol(m_nmeim)
    assert pt_nmeim[1].hba is False and pt_nmeim[4].hba is True
    # REV-401 C4 negative controls:
    # (a) 4-aminopyrimidinium (blind_challenge_026) [nX2H0] preserves cationic=False, hba=True
    m_b26 = Chem.MolFromSmiles("Cc1[nH+]cc(C)c(N)n1")
    pt_b26 = pm_ityp._types_from_protonated_mol(m_b26)
    n3_idx = next(
        a.GetIdx() for a in m_b26.GetAtoms() if a.GetAtomicNum() == 7 and a.GetTotalDegree() == 2
    )
    assert pt_b26[n3_idx].cationic is False and pt_b26[n3_idx].hba is True
    # (b) unconjugated [NH3+] substituent on pyrimidine does NOT spread cation onto ring N's
    m_nh3 = Chem.MolFromSmiles("[NH3+]c1ncccn1")
    pt_nh3 = pm_ityp._types_from_protonated_mol(m_nh3)
    assert pt_nh3[0].cationic is True
    assert all(
        not pt_nh3[a.GetIdx()].cationic
        for a in m_nh3.GetAtoms()
        if a.GetAtomicNum() == 7 and a.GetIdx() != 0
    )
    # (c) 2-nitropyridinium nitro N, 2-acetamidobenzimidazolium amide N, and exocyclic pyrrole N
    # on 2-(pyrrol-1-yl)pyridinium must stay non-cationic.
    for smi_guard, bad_smarts in (
        ("O=[N+]([O-])c1[nH+]cccc1", "[NX3+](=O)[O-]"),
        ("CC(=O)Nc1[nH]c2ccccc2[nH+]1", "[NX3]C=O"),
        ("c1ccn(c2[nH+]cccc2)c1", "[nX3]c2[nH+]cccc2"),
    ):
        mg = Chem.MolFromSmiles(smi_guard)
        ptg = pm_ityp._types_from_protonated_mol(mg)
        guard_idx = mg.GetSubstructMatch(Chem.MolFromSmarts(bad_smarts))[0]
        assert ptg[guard_idx].cationic is False

    # REV-402: classify_stereo minimizes (n_inv + n_flat, n_flat, n_inv) and requires opposite R/S
    m_dio_r = Chem.MolFromSmiles("C[C@H](O)C(O)C")
    m_dio_s = Chem.MolFromSmiles("C[C@@H](O)C(O)C")
    ok_d, kind_d, inp_sd, _, ref_sd = pm_chem.classify_stereo(m_dio_r, m_dio_s, m_dio_r, ())
    assert ok_d is False and kind_d == "enantiomer_inversion"
    assert inp_sd == "1:S" and ref_sd == "1:R"
    m_c3_rr = Chem.MolFromSmiles("C[C@H](O)c1cc([C@H](O)C)cc(C(O)C)c1")
    m_c3_sr = Chem.MolFromSmiles("C[C@@H](O)c1cc([C@H](O)C)cc(C(O)C)c1")
    ok_c3, kind_c3, _, _, _ = pm_chem.classify_stereo(m_c3_rr, m_c3_sr, m_c3_rr, ())
    assert ok_c3 is False and kind_c3 == "diastereomer_inversion"

    # REV-406: dominant_ligand_altloc breaks equal-occupancy non-A ties alphabetically (B before C)
    res_bc = gemmi.Residue()
    res_bc.name = "LIG"
    for alt in ("C", "B"):
        a = gemmi.Atom()
        a.name, a.element, a.altloc, a.occ = "C1", gemmi.Element("C"), alt, 0.50
        res_bc.add_atom(a)
    assert pm_chem.dominant_ligand_altloc(res_bc) == "B"

    # REV-501: SMILES-order invariance for linked amidinium motifs (no in-place cationic cascade)
    m_ord1, _, _ = pm_ityp.protonate_ligand_ph48(
        "Clc1c[nH]c(NC(=N)N)n1", v2_ph48=True, neutralize_all_carboxylates=False
    )
    m_ord2, _, _ = pm_ityp.protonate_ligand_ph48(
        "NC(=N)Nc1[nH]cc(Cl)n1", v2_ph48=True, neutralize_all_carboxylates=False
    )
    n_cat_1 = sum(t.cationic for t in pm_ityp._types_from_protonated_mol(m_ord1))
    n_cat_2 = sum(t.cationic for t in pm_ityp._types_from_protonated_mol(m_ord2))
    assert n_cat_1 == n_cat_2 == 3

    # REV-502: para-aminopyridinium / 4-aminopyrimidinium vinylogous amidinium resonance marks
    # para exocyclic N cationic=True, hba=False while preserving ring N3 hba=True and amide guard.
    m_4ap = Chem.MolFromSmiles("Nc1cc[nH+]cc1")
    pt_4ap = pm_ityp._types_from_protonated_mol(m_4ap)
    assert pt_4ap[0].cationic is True and pt_4ap[0].hba is False
    b26_exo = next(
        a.GetIdx() for a in m_b26.GetAtoms() if a.GetAtomicNum() == 7 and not a.GetIsAromatic()
    )
    assert pt_b26[b26_exo].cationic is True and pt_b26[b26_exo].hba is False
    assert pt_b26[n3_idx].cationic is False and pt_b26[n3_idx].hba is True
    m_362 = Chem.MolFromSmiles("CC(=O)Nc1cc[nH+]cc1N")
    pt_362 = pm_ityp._types_from_protonated_mol(m_362)
    amide_362 = m_362.GetSubstructMatch(Chem.MolFromSmarts("[NX3]C=O"))[0]
    assert pt_362[amide_362].cationic is False

    # REV-503: anionic delocalization excludes protonated -OH (GetTotalDegree() == 2)
    m_phos = Chem.MolFromSmiles("CP(=O)(O)[O-]")
    pt_phos = pm_ityp._types_from_protonated_mol(m_phos)
    oh_idx = next(
        a.GetIdx() for a in m_phos.GetAtoms() if a.GetAtomicNum() == 8 and a.GetTotalNumHs() == 1
    )
    assert pt_phos[oh_idx].anionic is False
    assert sum(t.anionic for t in pt_phos) == 2
