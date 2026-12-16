# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for compute_lddt_lp, bs_radius=4.0 alignment, and PoseScore.lddt_lp."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path

import gemmi
import pandas as pd
import pytest
from rdkit import Chem

from scienting.openbind1.scoring import (
    LDDT_LP_INCLUSION_RADIUS,
    LDDT_THRESHOLDS,
    PoseScore,
    _binding_site_superpose,
    _get_polymer_residue_lists,
    _s1_quartet_min_dist,
    compute_bisy_rmsd_and_lddt_pli,
    compute_lddt_lp,
    extract_active_heterodimer,
    extract_ligand_mol_from_structure,
)
from scienting.openbind1.triage import _load_structure


def _locate_data_root() -> Path | None:
    candidates: list[Path] = [Path("data")]
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if common:
            candidates.append(Path(common).resolve().parent / "data")
    except Exception:
        pass
    for cand in candidates:
        if (cand / "raw" / "openbind1_inputs" / "files" / "pdb_00007h2o.cif.gz").exists():
            return cand
    return None


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = _locate_data_root()
HAS_RAW_DATA = DATA_ROOT is not None


def test_pose_score_lddt_lp_backward_compatible() -> None:
    """PoseScore accepts legacy 6-field construction (lddt_lp=None) and optional lddt_lp."""
    legacy = PoseScore(
        bisy_rmsd=0.85,
        lddt_pli=0.91,
        pb_all_pass=True,
        pb_n_failed=0,
        pb_failed_checks="",
        success=True,
    )
    assert legacy.lddt_lp is None

    with_lp = PoseScore(
        bisy_rmsd=0.85,
        lddt_pli=0.91,
        pb_all_pass=True,
        pb_n_failed=0,
        pb_failed_checks="",
        success=True,
        lddt_lp=0.985,
    )
    assert with_lp.lddt_lp == pytest.approx(0.985)


def test_bs_radius_defaults_to_openstructure_4a() -> None:
    """OST 2.12.0 defaults: bs_radius=4.0, add_mdl_contacts=True, pocket_mode='p2p'."""
    assert inspect.signature(_binding_site_superpose).parameters["bs_radius"].default == 4.0
    sig_pli = inspect.signature(compute_bisy_rmsd_and_lddt_pli)
    assert sig_pli.parameters["bs_radius"].default == 4.0
    assert sig_pli.parameters["add_mdl_contacts"].default is True
    sig_lp = inspect.signature(compute_lddt_lp)
    assert sig_lp.parameters["bs_radius"].default == 4.0
    assert sig_lp.parameters["pocket_mode"].default == "p2p"
    assert LDDT_LP_INCLUSION_RADIUS == 15.0
    assert LDDT_THRESHOLDS == (0.5, 1.0, 2.0, 4.0)


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_compute_lddt_lp_self_comparison_and_rigid_invariance() -> None:
    """Self-comparison of 7H2O yields exact 1.0, invariant to rigid-body transforms."""
    assert DATA_ROOT is not None
    cif_7h2o = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / "pdb_00007h2o.cif.gz"
    st_7h2o = _load_structure(cif_7h2o)

    # In-memory gemmi.Structure self-comparison
    assert compute_lddt_lp(st_7h2o, st_7h2o) == 1.0
    # Path-based self-comparison
    assert compute_lddt_lp(cif_7h2o, cif_7h2o) == 1.0

    # Rigid-body rotation + translation invariance
    st_moved = st_7h2o.clone()
    tr = gemmi.Transform(
        gemmi.Mat33([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        gemmi.Vec3(17.5, -23.2, 41.8),
    )
    st_moved[0].transform_pos_and_adp(tr)
    assert compute_lddt_lp(st_7h2o, st_moved) == 1.0


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_compute_lddt_lp_real_crystal_7h2o_7h1t_7i9n_ranking() -> None:
    """7H2O vs 7H1T vs 7I9N reproduces expected LDDT-LP range and confirms 7H2O beats 7I9N."""
    assert DATA_ROOT is not None
    files = DATA_ROOT / "raw" / "openbind1_inputs" / "files"
    st_7h2o = _load_structure(files / "pdb_00007h2o.cif.gz")
    st_7h1t = _load_structure(files / "pdb_00007h1t.cif.gz")
    st_7i9n = _load_structure(files / "pdb_00007i9n.cif.gz")

    lp_7h1t_7h2o = compute_lddt_lp(st_7h1t, st_7h2o)
    lp_7h1t_7i9n = compute_lddt_lp(st_7h1t, st_7i9n)
    lp_7h2o_7i9n = compute_lddt_lp(st_7h2o, st_7i9n)

    # Major-rotamer 7H2O matches major-rotamer 7H1T far more closely than minor-rotamer 7I9N
    assert lp_7h1t_7h2o > lp_7h1t_7i9n
    assert lp_7h1t_7h2o > 0.990
    # Cross-rotamer 7H1T vs 7I9N falls squarely in the known ~0.978-0.985 LDDT-LP band
    assert 0.978 <= lp_7h1t_7i9n <= 0.985
    # 7H2O vs 7I9N is ~0.9858 (also strictly below 7H1T vs 7H2O)
    assert 0.978 <= lp_7h2o_7i9n <= 0.988
    assert lp_7h1t_7h2o > lp_7h2o_7i9n


def test_compute_lddt_lp_pocket_mode_7h2o_7h1t_7i9n() -> None:
    """Pocket-scoped compute_lddt_lp (default OST P2P & explicit legacy P2A) ranks 7H2O > 7I9N."""
    holo_dir = REPO_ROOT / "data" / "holo_library"
    rec_7h2o = holo_dir / "receptors_154" / "7H2O.pdb"
    rec_7h1t = holo_dir / "receptors_154" / "7H1T.pdb"
    rec_7i9n = holo_dir / "receptors_154" / "7I9N.pdb"
    mol_7h2o = Chem.MolFromMolFile(str(holo_dir / "aligned_s1_ligands" / "7H2O_UWD.sdf"))
    mol_7h1t = Chem.MolFromMolFile(str(holo_dir / "aligned_s1_ligands" / "7H1T_W3S.sdf"))
    assert mol_7h2o is not None and mol_7h1t is not None

    # Self-comparison is exact 1.0 in both P2P (default) and P2A pocket modes
    assert compute_lddt_lp(rec_7h2o, rec_7h2o, ref_mol=mol_7h2o, bs_radius=4.0) == 1.0
    assert (
        compute_lddt_lp(rec_7h2o, rec_7h2o, ref_mol=mol_7h2o, bs_radius=4.0, pocket_mode="p2a")
        == 1.0
    )

    # Against 7H1T reference pocket, 7H2O clearly beats 7I9N at both 4.0 A and 6.0 A
    p4_7h2o = compute_lddt_lp(rec_7h1t, rec_7h2o, ref_mol=mol_7h1t, bs_radius=4.0)
    p4_7i9n = compute_lddt_lp(rec_7h1t, rec_7i9n, ref_mol=mol_7h1t, bs_radius=4.0)
    assert p4_7h2o > p4_7i9n

    # OST 2.12.0 default P2P mode: pocket-to-pocket pairs are slightly stricter than P2A
    # (7H2O vs 7I9N at bs_radius=6.0 A is 0.976122 in P2P vs ~0.980-0.985 in legacy P2A)
    p6_7h2o_vs_7i9n = compute_lddt_lp(rec_7h2o, rec_7i9n, ref_mol=mol_7h2o, bs_radius=6.0)
    p6_7h2o_vs_7h1t = compute_lddt_lp(rec_7h2o, rec_7h1t, ref_mol=mol_7h2o, bs_radius=6.0)
    assert 0.970 <= p6_7h2o_vs_7i9n <= 0.982
    assert p6_7h2o_vs_7h1t > p6_7h2o_vs_7i9n

    # Explicit legacy P2A mode preserves the historical 0.978-0.985 band
    p6_p2a_7h2o_vs_7i9n = compute_lddt_lp(
        rec_7h2o, rec_7i9n, ref_mol=mol_7h2o, bs_radius=6.0, pocket_mode="p2a"
    )
    assert 0.978 <= p6_p2a_7h2o_vs_7i9n <= 0.985

    with pytest.raises(ValueError, match="pocket_mode"):
        compute_lddt_lp(rec_7h2o, rec_7h2o, ref_mol=mol_7h2o, pocket_mode="invalid")


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_scorer_v2_missing_atom_penalty_and_7aa_symmetry() -> None:
    """Scorer v2 penalizes missing predicted atoms, swaps 7-AA symmetry, and never swaps ASN."""
    assert DATA_ROOT is not None
    files = DATA_ROOT / "raw" / "openbind1_inputs" / "files"
    st_ref = _load_structure(files / "pdb_00007h2o.cif.gz")

    # 1. Missing predicted heavy atom lowers LDDT-LP when penalize_missing=True
    st_missing = st_ref.clone()
    # Delete Tyr161 sidechain atoms beyond CB in pred
    res_y161 = st_missing[0]["B"]["161"][0]
    for aname in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"):
        res_y161.remove_atom(aname, "\0")
    lp_pen = compute_lddt_lp(st_ref, st_missing, penalize_missing=True)
    lp_nopen = compute_lddt_lp(st_ref, st_missing, penalize_missing=False)
    assert lp_pen < 1.0
    assert lp_nopen == 1.0

    # 2. Swapping TYR CD1<->CD2 and CE1<->CE2 keeps LDDT-LP == 1.0 with symmetric_swaps=True
    st_tyr_swap = st_ref.clone()
    ry = st_tyr_swap[0]["B"]["161"][0]
    cd1, cd2 = gemmi.Position(ry["CD1"][0].pos), gemmi.Position(ry["CD2"][0].pos)
    ce1, ce2 = gemmi.Position(ry["CE1"][0].pos), gemmi.Position(ry["CE2"][0].pos)
    ry["CD1"][0].pos, ry["CD2"][0].pos = cd2, cd1
    ry["CE1"][0].pos, ry["CE2"][0].pos = ce2, ce1
    assert compute_lddt_lp(st_ref, st_tyr_swap, symmetric_swaps=True) == 1.0
    assert compute_lddt_lp(st_ref, st_tyr_swap, symmetric_swaps=False) < 1.0

    # 3. Swapping ASN152 OD1<->ND2 is NEVER excused (strictly penalizes LDDT-LP)
    st_asn_swap = st_ref.clone()
    rn = st_asn_swap[0]["B"]["152"][0]
    od1, nd2 = gemmi.Position(rn["OD1"][0].pos), gemmi.Position(rn["ND2"][0].pos)
    rn["OD1"][0].pos, rn["ND2"][0].pos = nd2, od1
    assert compute_lddt_lp(st_ref, st_asn_swap, symmetric_swaps=True) < 1.0


def test_paired_bootstrap_and_promotion_gates_v2() -> None:
    """Paired bootstrap and 5-gate evaluator work deterministically."""
    import numpy as np

    from scienting.openbind1.scoring import evaluate_promotion_gates_v2, paired_bootstrap_test

    bh = np.array([1] * 20 + [0] * 20, dtype=float)
    ch = np.array([1] * 28 + [0] * 12, dtype=float)
    br = np.array([0.8] * 20 + [3.0] * 20, dtype=float)
    cr = np.array([0.7] * 28 + [2.8] * 12, dtype=float)
    res = paired_bootstrap_test(bh, ch, br, cr, n_resamples=2000, seed=42)
    assert res["n10"] == 8 and res["n01"] == 0 and res["p_hit_one_sided"] < 0.05

    base_rows = [
        {
            "target_id": f"t{i}",
            "success": bool(bh[i]),
            "bisy_rmsd": float(br[i]),
            "lddt_lp": 0.985,
            "pb_all_pass": True,
            "stratum": "lead",
        }
        for i in range(40)
    ]
    cand_rows = [
        {
            "target_id": f"t{i}",
            "success": bool(ch[i]),
            "bisy_rmsd": float(cr[i]),
            "lddt_lp": 0.986,
            "pb_all_pass": True,
            "stratum": "lead",
        }
        for i in range(40)
    ]
    gates = evaluate_promotion_gates_v2(base_rows, cand_rows, n_resamples=2000, seed=42)
    assert gates["all_gates_pass"] is True


def test_s1_quartet_min_dist_falls_back_when_quartet_absent() -> None:
    """_s1_quartet_min_dist safely falls back to whole-chain min distance if quartet absent."""
    import numpy as np

    r1 = gemmi.Residue()
    r1.name = "ALA"
    r1.seqid = gemmi.SeqId(901, " ")
    a1 = gemmi.Atom()
    a1.name = "CA"
    a1.element = gemmi.Element("C")
    a1.pos = gemmi.Position(10.0, 0.0, 0.0)
    r1.add_atom(a1)

    pts = np.array([[13.0, 0.0, 0.0]], dtype=np.float64)
    assert _s1_quartet_min_dist([r1], pts) == pytest.approx(3.0)


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
@pytest.mark.parametrize(
    ("pdb_id", "comp_id", "smiles"),
    [
        ("9RGF", "A1JF3", "Cc1ccc(C(=O)NC[C@H](C)N2CCc3sccc3C2)o1"),
        ("9RGG", "A1JF2", "Oc1nc2ccccc2cc1CNC[C@H](O)c1ccc(F)cc1F"),
        ("7IAR", "A1CD1", "Cc1ccc(CCN)s1"),
    ],
)
def test_p43212_multi_dimer_active_dimer_selection(
    pdb_id: str,
    comp_id: str,
    smiles: str,
) -> None:
    """4-chain P43212 crystals select active C/D dimer via NS3 S1 quartet (not grazing A/B)."""
    assert DATA_ROOT is not None
    cif = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / f"pdb_0000{pdb_id.lower()}.cif.gz"
    if not cif.exists():
        pytest.skip(f"{cif} not present")
    st = _load_structure(cif)
    mol, coords = extract_ligand_mol_from_structure(st, comp_id, smiles)

    ns2b, ns3 = _get_polymer_residue_lists(st[0], ref_lig_coords=coords)
    assert len(ns2b) >= 25 and len(ns3) >= 100
    # Selected NS3 chain must be the orthosteric S1 chain (< 4.0 A to S1 quartet, not ~6.6-8.6 A)
    assert _s1_quartet_min_dist(ns3, coords) < 4.0

    canon_st = extract_active_heterodimer(st, ref_lig_coords=coords)
    assert [c.name for c in canon_st[0]] == ["A", "B"]
    bisy, pli = compute_bisy_rmsd_and_lddt_pli(st, mol, canon_st, mol, bs_radius=4.0)
    lp = compute_lddt_lp(st, canon_st, ref_mol=mol, bs_radius=4.0)
    assert bisy == 0.0
    assert pli == 1.0
    assert lp == 1.0

    # Cross-check against canonical 7H2O + aligned S1 ligand if available (zero 14-18 A sort bug)
    rec_7h2o = Path("data/holo_library/receptors_154/7H2O.pdb")
    aligned_sdf = Path(f"data/holo_library/aligned_s1_ligands/{pdb_id}_{comp_id}.sdf")
    if rec_7h2o.exists() and aligned_sdf.exists():
        st_7h2o = _load_structure(rec_7h2o)
        aligned_mol = Chem.MolFromMolFile(str(aligned_sdf), removeHs=True)
        assert aligned_mol is not None
        bisy_7h2o, _ = compute_bisy_rmsd_and_lddt_pli(st, mol, st_7h2o, aligned_mol, bs_radius=4.0)
        assert bisy_7h2o < 2.0


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_dual_copy_s1_ligand_selection_7iax() -> None:
    """7IAX (B:201 non-S1 decoy vs D:201 orthosteric S1) extracts the S1 copy D:201."""
    assert DATA_ROOT is not None
    cif = DATA_ROOT / "raw" / "openbind1_inputs" / "files" / "pdb_00007iax.cif.gz"
    if not cif.exists():
        pytest.skip(f"{cif} not present")
    st = _load_structure(cif)
    smiles = "NCC[C@H]1CCCC1(F)F"

    # Both auth_seq_id=None and auth_seq_id="201" (shared by B:201 and D:201) pick D:201
    mol, coords = extract_ligand_mol_from_structure(st, "A1CDX", smiles, auth_seq_id=None)
    mol_201, coords_201 = extract_ligand_mol_from_structure(st, "A1CDX", smiles, auth_seq_id="201")
    assert mol.GetNumAtoms() == mol_201.GetNumAtoms()
    assert float(((coords - coords_201) ** 2).sum()) < 1e-8

    _, ns3 = _get_polymer_residue_lists(st[0], ref_lig_coords=coords)
    # D:201 is ~3.02 A from D S1 quartet (B:201 decoy is ~9.06 A from B S1 / 28.14 A from D S1)
    assert _s1_quartet_min_dist(ns3, coords) < 4.0

    canon_st = extract_active_heterodimer(st, ref_lig_coords=coords)
    bisy, pli = compute_bisy_rmsd_and_lddt_pli(st, mol, canon_st, mol, bs_radius=4.0)
    assert bisy == 0.0
    assert pli == 1.0

    rec_7h2o = Path("data/holo_library/receptors_154/7H2O.pdb")
    aligned_sdf = Path("data/holo_library/aligned_s1_ligands/7IAX_A1CDX.sdf")
    if rec_7h2o.exists() and aligned_sdf.exists():
        st_7h2o = _load_structure(rec_7h2o)
        aligned_mol = Chem.MolFromMolFile(str(aligned_sdf), removeHs=True)
        assert aligned_mol is not None
        bisy_7h2o, _ = compute_bisy_rmsd_and_lddt_pli(st, mol, st_7h2o, aligned_mol, bs_radius=4.0)
        assert bisy_7h2o < 2.0


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Requires local OpenBind raw mmCIF dataset")
def test_ost_2_12_0_parity_regression_10_complexes() -> None:
    """Scorer v2 matches real OpenStructure 2.12.0 across all 10 archived E4 complexes."""
    assert DATA_ROOT is not None
    e4_jsons_dir = Path("data/benchmark_142/ost_parity")
    rec_7h2o = Path("data/holo_library/receptors_154/7H2O.pdb")
    aligned_dir = Path("data/holo_library/aligned_s1_ligands")
    targets_csv = Path("data/benchmark_142/targets.csv")
    unseen17_csv = Path("data/benchmark_142/unseen17_manifest.csv")
    if not (
        e4_jsons_dir.exists()
        and rec_7h2o.exists()
        and aligned_dir.exists()
        and targets_csv.exists()
        and unseen17_csv.exists()
    ):
        pytest.skip("Requires local E4 OST parity archive and holo library")

    ost_json_paths = sorted(e4_jsons_dir.glob("*_ost.json"))
    assert len(ost_json_paths) == 10, f"Expected 10 archived OST JSONs, got {len(ost_json_paths)}"

    smi_map: dict[str, str] = {}
    for _, row in pd.read_csv(targets_csv).iterrows():
        smi_map[str(row["target_id"])] = str(row["smiles"])
    for _, row in pd.read_csv(unseen17_csv).iterrows():
        smi_map[str(row["entry_id"])] = str(row["canonical_smiles"])

    st_7h2o = _load_structure(rec_7h2o)
    max_diff_bisy = 0.0
    max_diff_pli = 0.0
    max_diff_lp = 0.0

    for ost_path in ost_json_paths:
        entry_id = ost_path.name.removesuffix("_ost.json")
        pdb_id, comp_id = entry_id.split("_", 1)
        ost_data = json.loads(ost_path.read_text(encoding="utf-8"))
        assert ost_data["status"] == "SUCCESS", f"{entry_id}: OST status != SUCCESS"
        assert ost_data["ost_version"] == "2.12.0", f"{entry_id}: unexpected ost_version"

        ost_bisy = float(ost_data["rmsd"]["assigned_scores"][0]["score"])
        ost_lp = float(ost_data["rmsd"]["assigned_scores"][0]["lddt_lp"])
        ost_pli = float(ost_data["lddt_pli"]["assigned_scores"][0]["score"])

        cif_path = (
            DATA_ROOT / "raw" / "openbind1_inputs" / "files" / f"pdb_0000{pdb_id.lower()}.cif.gz"
        )
        ref_st = _load_structure(cif_path)
        ref_mol, _ = extract_ligand_mol_from_structure(ref_st, comp_id, smi_map[entry_id])
        pred_mol = Chem.MolFromMolFile(str(aligned_dir / f"{entry_id}.sdf"), removeHs=True)
        assert pred_mol is not None, f"Failed to load aligned ligand SDF for {entry_id}"

        bisy, pli = compute_bisy_rmsd_and_lddt_pli(
            ref_st, ref_mol, st_7h2o, pred_mol, bs_radius=4.0
        )
        lp = compute_lddt_lp(ref_st, st_7h2o, ref_mol=ref_mol, bs_radius=4.0)

        diff_bisy = abs(bisy - ost_bisy)
        diff_pli = abs(pli - ost_pli)
        diff_lp = abs(lp - ost_lp)

        max_diff_bisy = max(max_diff_bisy, diff_bisy)
        max_diff_pli = max(max_diff_pli, diff_pli)
        max_diff_lp = max(max_diff_lp, diff_lp)

        assert diff_bisy < 1e-3, f"{entry_id}: |ΔBiSyRMSD|={diff_bisy:.6f} ({bisy} vs {ost_bisy})"
        assert diff_pli < 1e-3, f"{entry_id}: |ΔlDDT-PLI|={diff_pli:.6f} ({pli} vs {ost_pli})"
        assert diff_lp < 1e-4, f"{entry_id}: |ΔLDDT-LP|={diff_lp:.6f} ({lp} vs {ost_lp})"

    assert max_diff_bisy < 1e-3
    assert max_diff_pli < 1e-3
    assert max_diff_lp < 1e-4
