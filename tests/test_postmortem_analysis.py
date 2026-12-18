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
    PostmortemError,
    build_a5_complex_pdb,
    build_confidence_calibration_table,
    build_risk_coverage_table,
    build_stratified_breakdown_table,
    classify_failure_taxonomy,
    compute_calibrated_lig_confidence,
    evaluate_target_complex,
    extract_complex_interactions,
    load_and_analyze_leaderboard,
    mcnemar_exact_p,
    parse_confidence_dict,
    run_archive_pb27_audit,
    set_prf_counts,
    summarize_physics_vs_cofold,
)
from scienting.openbind1.postmortem import a5_merges as pm_a5
from scienting.openbind1.postmortem import cofold_pool as pm_pool
from scienting.openbind1.postmortem import cofold_pool_io as pm_pool_io
from scienting.openbind1.postmortem import cofold_pool_summary as pm_pool_sum
from scienting.openbind1.postmortem import crystals as pm_crystals
from scienting.openbind1.postmortem import metrics as pm
from scienting.openbind1.postmortem import pb27_audit as pm_pb27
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
    prof = extract_complex_interactions(st_a5, load_reference_7h2o(REF_7H2O_PDB))
    assert len(prof.contacts_4a) >= 5
    assert len(prof.typed_plif) >= 4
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
    from rdkit import Chem

    no_conect_pdb = "\n".join(ln for ln in a5_pdb.splitlines() if not ln.startswith("CONECT"))
    a5_smi = Chem.MolToSmiles(Chem.RemoveAllHs(Chem.SDMolSupplier(str(a5_sdf), removeHs=True)[0]))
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

    # New audit summary invariants: PB-27 co-fold pool, +7 patches, A5 merges, interactions
    pool_s = summary["cofold_pool_oracle"]
    cov = pool_s["pool_coverage"]
    assert cov["n_total_poses"] == 5560
    assert cov["n_extract_ok"] == 5551 and cov["n_extract_failed"] == 9
    assert cov["n_raw_stereo_failed_poses"] == 674
    assert cov["n_targets_with_any_raw_stereo_fail"] == 53
    assert cov["n_raw_tet_vol_failed_poses"] == 31
    assert cov["n_raw_pb27_pass_poses"] == 4656 and cov["n_raw_pb27_fail_poses"] == 895
    assert pool_s["track2_oracle_ceilings"]["oracle_20_official_pb27"]["hits"] == 216
    assert pool_s["track2_oracle_ceilings"]["oracle_20_geom_stereo_no_pb27"]["hits"] == 218
    assert pool_s["track2_oracle_ceilings"]["oracle_20_geometry_only"]["hits"] == 227
    assert pool_s["full400_hybrid_ceilings"]["all400_s5_or_oracle20_official_pb27"]["hits"] == 336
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
