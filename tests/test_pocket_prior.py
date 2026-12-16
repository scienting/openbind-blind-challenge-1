# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit and integration tests for the soft Tyr161/Asp129 receptor-state prior."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import gemmi
import pytest

from scienting.openbind1.pocket_prior import (
    QUADRANT_LABELS,
    HoloTrainingExample,
    S1LigandDescriptor,
    SoftReceptorStatePrior,
    featurize_s1_ligand,
    load_holo_training_examples,
    measure_receptor_quadrant,
)
from scienting.openbind1.structure_analysis.alignment import (
    align_unit_to_7h2o,
    find_protease_units,
    load_reference_7h2o,
)
from scienting.openbind1.structure_analysis.metrics import (
    extract_structure_geometry_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_example(eid: str, smi: str, quadrant: str) -> HoloTrainingExample:
    return HoloTrainingExample(
        entry_id=eid,
        pdb_id=eid[:4],
        comp_id="LIG",
        quadrant=quadrant,
        tyr161_oh_shift_a=1.40 if "expanded" in quadrant else 0.30,
        asp129_chi1_deg=-65.0 if "g-" in quadrant else -175.0,
        descriptor=featurize_s1_ligand(smi),
    )


def test_soft_prior_simplex_and_novel_reversion_to_base_rate() -> None:
    """Verify exact simplex normalization, marginal coherence, and low-N_eff base-rate reversion."""
    q_smi = "O=C(Nc1ccc2c(c1)CNC2)c1cccc2cc[nH]c12"
    examples = [
        _make_example("E001", "c1ccc2[nH]cnc2c1", "compact_t"),
        _make_example("E002", "Cc1ccc2[nH]cnc2c1", "compact_t"),
        _make_example("E003", "Fc1ccc2[nH]cnc2c1", "compact_t"),
        _make_example("E004", "O=C(Nc1ccc2c(c1)CNC2)c1cccc2cn[nH]c12", "expanded_t"),
        _make_example("E005", "O=C(Nc1ccc2c(c1)CNC2)c1cc(Cl)cc2cc[nH]c12", "expanded_t"),
        _make_example("E006", "O=C(Nc1ccc2c(c1)CNC2)c1cccc2cc[nH]c12", "expanded_t"),
        _make_example("E007", "O=C(Nc1ccc2c(c1)CNC2)c1cccc2[nH]ccc12", "expanded_t"),
        _make_example("E008", "O=C(Nc1ccc2c(c1)CNC2)c1cccc2cc[nH]c12", "expanded_t"),
        _make_example("E009", "O=C(Nc1ccc2c(c1)CNC2)c1cccc2cc[nH]c12", "expanded_t"),
        _make_example("E010", "NCCc1ccccc1", "compact_g-"),
    ]
    prior = SoftReceptorStatePrior(examples)

    pred_exp = prior.predict_smiles(query_id="Q_EXP", smiles=q_smi)
    assert abs(sum(pred_exp.quadrant_probs.values()) - 1.0) < 1.0e-12
    assert all(0.0 <= p <= 1.0 for p in pred_exp.quadrant_probs.values())
    assert (
        abs(
            pred_exp.p_tyr161_expanded
            - (pred_exp.quadrant_probs["expanded_t"] + pred_exp.quadrant_probs["expanded_g-"])
        )
        < 1.0e-12
    )
    assert pred_exp.modal_quadrant == "expanded_t"
    assert pred_exp.effective_neighbor_count >= 3.0

    # Completely unrelated perfluorinated alkyl fragment must revert exactly to base rates.
    pred_novel = prior.predict_smiles(query_id="Q_NOVEL", smiles="FC(F)(F)C(F)(F)C(F)(F)F")
    assert pred_novel.effective_neighbor_count == 0.0
    for q in QUADRANT_LABELS:
        assert abs(pred_novel.quadrant_probs[q] - prior.base_rates[q]) < 1.0e-12

    # Co-fold audit must flag a compact_t prediction when strong neighbors demand expanded_t.
    audit = prior.audit_cofold_pocket_state(
        target_id="Q_EXP",
        smiles=q_smi,
        observed_quadrant="compact_t",
        min_neff=3.0,
        max_observed_prob=0.30,
        min_modal_prob=0.60,
    )
    assert audit.is_induced_fit_discrepancy is True
    assert audit.prior_modal_quadrant == "expanded_t"


def test_distant_non_analogs_do_not_inflate_neff_rev006() -> None:
    """CIVER REV-006: 5 distant sim=0.21, dq=2, d_asa=300 non-analogs must have N_eff <= 0.07."""
    query_desc = S1LigandDescriptor(
        canonical_smiles="C",
        murcko_scaffold="C",
        formal_charge_ph48=0,
        heavy_atoms=10,
        aromatic_ring_count=1,
        fsp3=0.2,
        labute_asa=100.0,
        tpsa=20.0,
        has_amidine_guanidine=False,
        has_aliphatic_cation=False,
        has_basic_heterocycle=False,
        has_acidic_group=False,
        ecfp4_on_bits=frozenset(range(100)),
    )
    distant_examples: list[HoloTrainingExample] = []
    for k in range(5):
        desc = S1LigandDescriptor(
            canonical_smiles=f"C{k}",
            murcko_scaffold=f"S{k}",
            formal_charge_ph48=2,
            heavy_atoms=20,
            aromatic_ring_count=2,
            fsp3=0.4,
            labute_asa=400.0,
            tpsa=50.0,
            has_amidine_guanidine=False,
            has_aliphatic_cation=True,
            has_basic_heterocycle=False,
            has_acidic_group=False,
            # Tanimoto = 21 / 100 = 0.21 >= 0.20 cutoff.
            ecfp4_on_bits=frozenset(range(21)),
        )
        distant_examples.append(
            HoloTrainingExample(
                entry_id=f"D{k:03d}",
                pdb_id=f"D{k:03d}",
                comp_id="LIG",
                quadrant="expanded_t",
                tyr161_oh_shift_a=1.4,
                asp129_chi1_deg=-175.0,
                descriptor=desc,
            )
        )
    prior = SoftReceptorStatePrior(distant_examples)
    pred = prior.predict_descriptor(query_id="Q_DISTANT", descriptor=query_desc)
    assert pred.effective_neighbor_count <= 0.07


def test_ph48_standardization_and_basic_heterocycle_smarts() -> None:
    """Verify carboxylate vs acid standardization and non-basic pyrrole/indole exclusion."""
    d_anion = featurize_s1_ligand("O=C([O-])c1ccccc1")
    d_acid = featurize_s1_ligand("O=C(O)c1ccccc1")
    assert d_anion.ecfp4_on_bits == d_acid.ecfp4_on_bits
    assert d_anion.murcko_scaffold == d_acid.murcko_scaffold
    assert abs(d_anion.labute_asa - d_acid.labute_asa) < 1.0e-12

    assert featurize_s1_ligand("c1cc[nH]c1").has_basic_heterocycle is False
    assert featurize_s1_ligand("c1ccc2[nH]ccc2c1").has_basic_heterocycle is False
    assert featurize_s1_ligand("c1c[nH]cn1").has_basic_heterocycle is True


@pytest.mark.skipif(
    not (REPO_ROOT / "data/holo_library/s1_holo_catalog.csv").is_file()
    or not (REPO_ROOT / "data/processed/pocket_plasticity.parquet").is_file()
    or not (REPO_ROOT / "data/processed/zikv_entries_catalog.parquet").is_file(),
    reason="Pre-cutoff holo catalog, pocket_plasticity, or zikv_entries_catalog not present",
)
def test_live_holo_prior_no_leakage_skill_and_195ca_frame() -> None:
    """CIVER REV-003/013/017: zero post-cutoff leakage, LOSO-CV skill > null, 195-CA parity."""
    examples = load_holo_training_examples(
        s1_holo_catalog_csv=REPO_ROOT / "data/holo_library/s1_holo_catalog.csv",
        pocket_plasticity_parquet=REPO_ROOT / "data/processed/pocket_plasticity.parquet",
        entries_catalog_parquet=REPO_ROOT / "data/processed/zikv_entries_catalog.parquet",
    )
    leaked = {ex.pdb_id for ex in examples} & {"9QS2", "9QSP", "9RM4", "9RM6", "9RM7"}
    assert not leaked
    assert len(examples) == 149

    prior = SoftReceptorStatePrior(examples)
    cv = prior.evaluate_leave_one_scaffold_out_cv()
    assert cv.n_examples == 149
    assert cv.n_unique_scaffolds >= 20
    # CIVER REV-017: verify strict out-of-scaffold skill over the empirical null baseline.
    assert cv.quadrant_brier_model < cv.quadrant_brier_null
    assert cv.tyr161_brier_model < cv.tyr161_brier_null
    assert cv.asp129_brier_model < cv.asp129_brier_null
    assert cv.quadrant_logloss_model < cv.quadrant_logloss_null

    # CIVER REV-013: 195-CA frame parity when S1 residues B:129-132 & B:161 shift +1.15 A (+X)
    # and Amber residue naming (B:HIS51 -> HID) is present.
    ref_pdb = REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb"
    ref = load_reference_7h2o(ref_pdb)
    st_shifted = gemmi.read_structure(str(ref_pdb))
    for res in st_shifted[0]["B"]:
        if res.seqid.num == 51:
            res.name = "HID"
        if res.seqid.num in (129, 130, 131, 132, 161):
            for atom in res:
                atom.pos = gemmi.Position(atom.pos.x + 1.15, atom.pos.y, atom.pos.z)

    quad, tyr_shift, asp_chi1 = measure_receptor_quadrant(st_shifted, ref)
    assert quad == "expanded_t"
    assert tyr_shift is not None and tyr_shift >= 1.10
    assert asp_chi1 is not None and abs(asp_chi1) > 120.0

    # Compare directly against structure_analysis's canonical training-label pipeline.
    st_std = st_shifted.clone()
    for res in st_std[0]["B"]:
        if res.name == "HID":
            res.name = "HIS"
    unit = find_protease_units(st_std, ref)[0]
    xform, rot, trans = align_unit_to_7h2o(
        pdb_id="7H2O_SHIFT",
        source_dataset="test",
        unit_index=0,
        unit=unit,
        ref=ref,
    )
    row, _, _ = extract_structure_geometry_metrics(
        st=st_std, unit=unit, xform=xform, rot=rot, trans=trans, ref=ref
    )
    assert abs(tyr_shift - float(row["tyr161_oh_shift_a"])) < 1.0e-4


def test_run_pocket_prior_audit_missing_submission_zip_fails_fast(tmp_path: Path) -> None:
    """CIVER REV-019: explicit nonexistent --submission-zip must fail fast (non-zero exit)."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_pocket_prior_audit.py"),
            "--submission-zip",
            str(tmp_path / "does_not_exist.zip"),
            "--out-parquet",
            str(tmp_path / "out.parquet"),
            "--out-json",
            str(tmp_path / "out.json"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "FileNotFoundError" in proc.stderr or "not found" in proc.stderr.lower()
