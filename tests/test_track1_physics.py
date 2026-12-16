# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Unit and numerical parity tests for Stage-2 Track-1 physics and Stage-4 full_gpu helpers."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import gemmi
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from scienting.openbind1.physics import (
    AlgorithmicMedoidCandidate,
    EDensityAtlas,
    PocketCutout,
    PoseCandidate,
    ReceptorPrepError,
    apply_gfn2_selection_and_margin_gate,
    build_cqm_relax_input_text,
    compute_dihedral_deg,
    compute_obc2_polar_energy_numpy,
    compute_symmetry_aware_mcs_rmsd,
    compute_xray_quality_weight,
    eval_field_energy_and_grad,
    extract_p4322_sym_wall_29hn,
    extract_pocket_feature_vector,
    measure_tyr161_rotamer,
    prepare_ph48_ligand_3d,
    project_heavy_coords_to_smiles_template,
    rotvec_to_matrix,
    select_algorithmic_crystal_medoid,
    select_pocket_pca_medoids,
    so3_left_jacobian,
    trilinear_eval_and_grad,
    type_ligand_atoms_ph48,
    write_canonical_complex_pdb,
)
from scienting.openbind1.physics.manifold_io import (
    find_dimer_alignment_to_29hn,
    load_ref_29hn_ca_maps,
    write_canonical_29hn_receptor,
)
from scienting.openbind1.physics.types import BOX1_CENTER_29HN_ANG, COULOMB_KCAL_ANG_E2
from scienting.openbind1.physics.xtb_runner import format_index_ranges
from scienting.openbind1.validation.gates import run_post_serialization_gate

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_7H2O_CIF = REPO_ROOT / "data/raw/openbind1_inputs/files/pdb_00007h2o.cif.gz"
TRACKED_7H2O_PDB = REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb"
TRACKED_7H1T_PDB = REPO_ROOT / "data/holo_library/receptors_154/7H1T.pdb"
TRACKED_7I9N_PDB = REPO_ROOT / "data/holo_library/receptors_154/7I9N.pdb"
TRACKED_29HN_CIF = REPO_ROOT / "data/holo_library/pdb_000029hn.cif.gz"


def _make_3d_mol(smiles: str, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42  # type: ignore[assignment]
    rdDistGeom.EmbedMolecule(mol, params)
    noh = Chem.RemoveAllHs(mol)
    conf = noh.GetConformer()
    pts = np.array([list(conf.GetAtomPosition(i)) for i in range(noh.GetNumAtoms())])
    shift = np.asarray(center, dtype=np.float64) - np.mean(pts, axis=0)
    for i in range(noh.GetNumAtoms()):
        p = pts[i] + shift
        conf.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))
    return noh


def test_extract_canonical_7h2o_matches_tracked_reference(tmp_path: Path) -> None:
    """Raw 7H2O mmCIF bootstrap reproduces tracked 1,476-atom canonical 7H2O.pdb to 0.000 A."""
    if not RAW_7H2O_CIF.is_file():
        pytest.skip("Raw provsnap 7H2O mmCIF not materialized locally")
    out_pdb = tmp_path / "ref_7h2o_canonical.pdb"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/extract_canonical_7h2o.py"),
            "--raw-cif",
            str(RAW_7H2O_CIF),
            "--out-pdb",
            str(out_pdb),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_pdb.is_file()

    text = out_pdb.read_text(encoding="utf-8")
    ter_lines = [ln for ln in text.splitlines() if ln.startswith("TER")]
    assert len(ter_lines) == 2

    st_new = gemmi.read_structure(str(out_pdb))
    st_ref = gemmi.read_structure(str(TRACKED_7H2O_PDB))
    new_atoms = [
        (ch.name, int(r.seqid.num or 0), r.name, a.name.strip(), a.pos)
        for ch in st_new[0]
        for r in ch
        for a in r
    ]
    ref_atoms = [
        (ch.name, int(r.seqid.num or 0), r.name, a.name.strip(), a.pos)
        for ch in st_ref[0]
        for r in ch
        for a in r
    ]
    assert len(new_atoms) == 1476
    assert len(new_atoms) == len(ref_atoms)
    max_diff = max(
        float(a_new[4].dist(a_ref[4])) for a_new, a_ref in zip(new_atoms, ref_atoms, strict=True)
    )
    assert max_diff < 1e-3


def test_xray_quality_weight_monotonicity() -> None:
    """X-ray quality weight increases with RSCC/tier and decreases with poor resolution/size."""
    w_gold = compute_xray_quality_weight(
        rscc=0.95, resolution_angstrom=1.5, benchmark_tier="Gold_P4322_Benchmark", heavy_atoms=20
    )
    w_silver = compute_xray_quality_weight(
        rscc=0.95,
        resolution_angstrom=1.5,
        benchmark_tier="Silver_PanDDA_PartialOcc",
        heavy_atoms=20,
    )
    w_low_rscc = compute_xray_quality_weight(
        rscc=0.65, resolution_angstrom=1.5, benchmark_tier="Gold_P4322_Benchmark", heavy_atoms=20
    )
    w_low_res = compute_xray_quality_weight(
        rscc=0.95, resolution_angstrom=3.0, benchmark_tier="Gold_P4322_Benchmark", heavy_atoms=20
    )
    w_large = compute_xray_quality_weight(
        rscc=0.95, resolution_angstrom=1.5, benchmark_tier="Gold_P4322_Benchmark", heavy_atoms=48
    )
    assert 0.0 <= w_low_rscc < w_gold <= 1.0
    assert w_silver < w_gold
    assert w_low_res < w_gold
    assert w_large < w_gold


def test_dihedral_and_live_pocket_pca_on_tracked_receptors() -> None:
    """Dihedral helper and Pocket-PCA distinguish 7H1T (major) vs 7I9N (minor) Tyr161 rotamers."""
    p0 = np.array([1.0, 0.0, 0.0])
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.0, 1.0, 0.0])
    p3_pos = np.array([0.0, 1.0, 1.0])
    p3_neg = np.array([0.0, 1.0, -1.0])
    assert math.isclose(compute_dihedral_deg(p0, p1, p2, p3_pos), -90.0, abs_tol=1e-6)
    assert math.isclose(compute_dihedral_deg(p0, p1, p2, p3_neg), 90.0, abs_tol=1e-6)

    st_7h1t = gemmi.read_structure(str(TRACKED_7H1T_PDB))
    st_7i9n = gemmi.read_structure(str(TRACKED_7I9N_PDB))
    ok1, _, cl1 = measure_tyr161_rotamer(st_7h1t)
    ok2, _, cl2 = measure_tyr161_rotamer(st_7i9n)
    assert ok1 is True
    assert cl1 == "major"
    assert ok2 is True
    assert cl2 == "minor"

    v1 = extract_pocket_feature_vector(st_7h1t, allow_partial=False)
    v2 = extract_pocket_feature_vector(st_7i9n, allow_partial=False)
    assert v1 is not None
    assert v2 is not None
    assert v1.shape == v2.shape
    assert float(np.linalg.norm(v1 - v2)) > 1.0

    rec_dir = REPO_ROOT / "data/holo_library/receptors_154"
    cands = [(p.stem, p, 1.6) for p in sorted(rec_dir.glob("*.pdb"))]
    # Inject banned outlier ID pointing to a clean file to verify hard ban guardrail
    cands.append(("7I9O", TRACKED_7H2O_PDB, 1.4))
    medoids = select_pocket_pca_medoids(cands, n_microstates=5)
    assert len(medoids) == 5
    assert "7H1T" in medoids
    assert "7I9N" in medoids
    assert not (set(medoids) & {"7IAD", "7H22", "7I9Q", "7I9O"})

    wall = extract_p4322_sym_wall_29hn(TRACKED_29HN_CIF)
    assert wall.ndim == 2
    assert wall.shape[1] == 3
    assert len(wall) > 50


def test_se3_and_trilinear_field_analytical_vs_finite_difference_gradients() -> None:
    """Analytical trilinear Cartesian and SO(3) left-Jacobian torque gradients match finite diff."""
    for omega in (np.array([1e-12, -2e-12, 3e-12]), np.array([0.42, -0.71, 0.53])):
        rot = rotvec_to_matrix(omega)
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-12)
        assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-12)

    rng = np.random.default_rng(2026)
    channels = rng.uniform(0.1, 2.0, size=(4, 12, 12, 12))
    origin = np.array([-2.0, -2.0, -2.0], dtype=np.float64)
    spacing = 0.5
    atlas = EDensityAtlas(origin=origin, grid_spacing=spacing, channels=channels, n_templates=1)

    pts = np.array([[0.32, -0.17, 0.64], [1.13, 0.41, -0.28], [-0.45, 0.88, 0.19]])
    vals, grads = trilinear_eval_and_grad(channels, pts, origin, spacing)
    assert vals.shape == (3, 4)
    assert grads.shape == (3, 4, 3)

    eps = 1e-6
    for i in range(len(pts)):
        for ax in range(3):
            p_hi, p_lo = pts.copy(), pts.copy()
            p_hi[i, ax] += eps
            p_lo[i, ax] -= eps
            v_hi, _ = trilinear_eval_and_grad(channels, p_hi, origin, spacing)
            v_lo, _ = trilinear_eval_and_grad(channels, p_lo, origin, spacing)
            fd = (v_hi[i] - v_lo[i]) / (2.0 * eps)
            assert np.allclose(grads[i, :, ax], fd, atol=1e-6)

    weights = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64
    )
    x0_c = pts - np.mean(pts, axis=0, keepdims=True)
    q0 = np.array([0.41, 0.12, -0.19, 0.37, -0.52, 0.24], dtype=np.float64)

    def _se3_energy_and_grad(q: np.ndarray) -> tuple[float, np.ndarray]:
        rot = rotvec_to_matrix(q[3:])
        p_rot = x0_c @ rot.T
        r_xyz = p_rot + q[:3][None, :]
        e, g_xyz = eval_field_energy_and_grad(r_xyz, weights, atlas)
        gt = np.sum(g_xyz, axis=0)
        torque = np.sum(np.cross(p_rot, g_xyz), axis=0)
        gom = so3_left_jacobian(q[3:]).T @ torque
        return e, np.concatenate([gt, gom])

    _, g_ana = _se3_energy_and_grad(q0)
    g_fd = np.zeros(6, dtype=np.float64)
    for k in range(6):
        qh, ql = q0.copy(), q0.copy()
        qh[k] += eps
        ql[k] -= eps
        g_fd[k] = (_se3_energy_and_grad(qh)[0] - _se3_energy_and_grad(ql)[0]) / (2.0 * eps)
    assert np.allclose(g_ana, g_fd, atol=1e-5)


def test_obc2_born_limit_and_se3_invariance() -> None:
    """OBC2 matches exact isolated Born sphere energy and is strictly SE(3)-invariant."""
    r0 = 1.70
    e_single = compute_obc2_polar_energy_numpy(
        coords_ang=np.array([[0.0, 0.0, 0.0]]),
        charges_e=np.array([1.0]),
        radii_ang=np.array([r0]),
        screens=np.array([0.72]),
        solute_dielectric=1.0,
        solvent_dielectric=78.4,
        salt_conc_molar=0.0,
    )
    born_r = r0 - 0.09
    expected = -0.5 * COULOMB_KCAL_ANG_E2 * (1.0 - 1.0 / 78.4) / born_r
    assert math.isclose(e_single, expected, abs_tol=1e-4)

    coords = np.array([[0.0, 0.0, 0.0], [2.8, 0.5, -0.4], [-1.2, 2.3, 1.1]])
    charges = np.array([0.8, -0.6, -0.2])
    radii = np.array([1.55, 1.50, 1.70])
    screens = np.array([0.79, 0.85, 0.72])
    e1 = compute_obc2_polar_energy_numpy(coords, charges, radii, screens)

    rot = rotvec_to_matrix(np.array([0.6, -0.9, 0.3]))
    coords_rot = coords @ rot.T + np.array([12.5, -4.3, 8.1])
    e2 = compute_obc2_polar_energy_numpy(coords_rot, charges, radii, screens)
    assert math.isclose(e1, e2, abs_tol=1e-10)
    assert compute_obc2_polar_energy_numpy(coords, np.zeros(3), radii, screens) == 0.0


def test_cqm_relax_input_builder_and_range_formatter() -> None:
    """cQM-Relax control file emits $fix ranges, 4-anchor tetrahedral $constrain, and $opt."""
    assert format_index_ranges([1, 2, 3, 5, 7, 8]) == "1-3,5,7-8"
    pocket = PocketCutout(
        label="test_pocket",
        receptor_key="7H1T",
        dg_rec0_prior_kcal=0.0,
        numbers=(6, 7, 8, 6, 8),
        coords_ang=np.zeros((5, 3), dtype=np.float64),
        charge=0,
        n_electrons=36,
        fixed_pocket_1idx=(1, 2, 3, 4),
        tethered_sidechain_heavy_1idx=(5,),
        tethered_water_o_1idx=(),
        anchor_fixed_1idx=(1, 2, 3, 4),
        mm_xyz_ang=np.zeros((0, 3), dtype=np.float64),
        mm_charges_unscreened_e=np.zeros((0,), dtype=np.float64),
        cutout_to_full_amber_idx={},
    )
    txt = build_cqm_relax_input_text(pocket, n_lig_atoms=4, mcs_lig_0idx=[0, 2], maxcycle=40)
    assert "$fix\n   atoms: 1-4\n$end" in txt
    assert "$constrain" in txt
    assert "distance: 6, 1, auto" in txt
    assert "distance: 8, 4, auto" in txt
    assert "$opt\n   maxcycle=40\n$end" in txt


def test_gfn2_selection_pb_demotion_and_high_cov_margin_guard() -> None:
    """PoseBusters failures are demoted and high-cov rank-1 poses enforce the -2.0 kcal/mol gate."""
    mol = _make_3d_mol("c1ccccc1")
    rec = gemmi.Structure()

    base = PoseCandidate(
        pose_id="base",
        source="template_mcs",
        receptor_key="7H1T",
        tmpl_tag="T1",
        tmpl_tier="Gold_P4322_Benchmark",
        lig_mol=mol,
        rec_st=rec,
        q_cov=0.90,
        sym_cov=0.88,
        e_gfn2_55_kcal=-100.0,
        edensity_energy=-2.0,
        posebusters_ok=True,
        is_base_rank1=True,
    )
    challenger_small = PoseCandidate(
        pose_id="small_gain",
        source="tail_rotamer",
        receptor_key="7H1T",
        tmpl_tag="T1",
        tmpl_tier="Gold_P4322_Benchmark",
        lig_mol=mol,
        rec_st=rec,
        q_cov=0.90,
        sym_cov=0.88,
        e_gfn2_55_kcal=-101.2,
        edensity_energy=-2.0,
        posebusters_ok=True,
    )
    pb_fail = PoseCandidate(
        pose_id="pb_fail",
        source="tail_rotamer",
        receptor_key="7H1T",
        tmpl_tag="T1",
        tmpl_tier="Gold_P4322_Benchmark",
        lig_mol=mol,
        rec_st=rec,
        q_cov=0.90,
        sym_cov=0.88,
        e_gfn2_55_kcal=-120.0,
        edensity_energy=-2.0,
        posebusters_ok=False,
    )

    ranked_guard = apply_gfn2_selection_and_margin_gate(
        [base, challenger_small, pb_fail], best_cov=0.90, top_sym_cov=0.88, top_q_cov=0.90
    )
    assert ranked_guard[0].pose_id == "base"
    assert ranked_guard[-1].pose_id == "pb_fail"

    challenger_big = PoseCandidate(
        pose_id="big_gain",
        source="tail_rotamer",
        receptor_key="7H1T",
        tmpl_tag="T1",
        tmpl_tier="Gold_P4322_Benchmark",
        lig_mol=mol,
        rec_st=rec,
        q_cov=0.90,
        sym_cov=0.88,
        e_gfn2_55_kcal=-104.5,
        edensity_energy=-2.0,
        posebusters_ok=True,
    )
    ranked_override = apply_gfn2_selection_and_margin_gate(
        [base, challenger_big, pb_fail], best_cov=0.90, top_sym_cov=0.88, top_q_cov=0.90
    )
    assert ranked_override[0].pose_id == "big_gain"
    assert ranked_override[-1].pose_id == "pb_fail"


def test_algorithmic_crystal_medoid_arbitration() -> None:
    """Generalized Stage-4 medoid policy fires on drift>1.45 A with >=5 single-engine poses."""
    mol = _make_3d_mol("c1ccccc1C(=N)N")
    conf = mol.GetConformer()
    pts = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    d_self = compute_symmetry_aware_mcs_rmsd(mol, pts, mol, pts)
    assert d_self is not None
    assert d_self < 1e-6

    def _l2_rmsd(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))

    cands = [
        AlgorithmicMedoidCandidate("of3", "p0", pts + np.array([0.0, 0.0, 0.0]), 0.40, {"id": 0}),
        AlgorithmicMedoidCandidate("of3", "p1", pts + np.array([0.05, 0.0, 0.0]), 0.45, {"id": 1}),
        AlgorithmicMedoidCandidate("of3", "p2", pts + np.array([0.02, 0.0, 0.0]), 0.42, {"id": 2}),
        AlgorithmicMedoidCandidate("of3", "p3", pts + np.array([0.40, 0.0, 0.0]), 0.70, {"id": 3}),
        AlgorithmicMedoidCandidate("of3", "p4", pts + np.array([-0.03, 0.0, 0.0]), 0.41, {"id": 4}),
        AlgorithmicMedoidCandidate(
            "protenix", "p5", pts + np.array([0.01, 0.0, 0.0]), 0.39, {"id": 5}
        ),
    ]
    eng_rmsds_pass = {"of3": [0.40, 0.45, 0.42, 0.70, 0.41], "protenix": [0.39]}
    eng_rmsds_split = {"of3": [0.40, 0.45, 0.41], "protenix": [0.42, 0.70]}

    # Must NOT fire when base is already within 1.45 A
    assert (
        select_algorithmic_crystal_medoid(
            base_crystal_rmsd_a=0.80,
            raw_candidates=cands,
            all_engine_crystal_rmsds=eng_rmsds_pass,
            rmsd_fn=_l2_rmsd,
        )
        is None
    )
    # Must NOT fire when no single engine reaches >= 5 close poses
    assert (
        select_algorithmic_crystal_medoid(
            base_crystal_rmsd_a=2.10,
            raw_candidates=cands,
            all_engine_crystal_rmsds=eng_rmsds_split,
            rmsd_fn=_l2_rmsd,
        )
        is None
    )
    # Must fire and pick true central medoid (p2 or p0 near 0.0) in winning engine
    picked = select_algorithmic_crystal_medoid(
        base_crystal_rmsd_a=2.10,
        raw_candidates=cands,
        all_engine_crystal_rmsds=eng_rmsds_pass,
        rmsd_fn=_l2_rmsd,
    )
    assert picked is not None
    medoid, mean_d, n_close = picked
    assert n_close == 5
    assert medoid.engine == "of3"
    assert medoid.pose_tag in {"p0", "p2"}
    assert mean_d < 0.2


def test_write_canonical_complex_pdb_passes_post_serialization_gate(tmp_path: Path) -> None:
    """29HN alignment preserves all 195 residues and canonical 3-chain PDB passes full gate."""
    ref_a, ref_b, ra, rb, sa, sb = load_ref_29hn_ca_maps(TRACKED_29HN_CIF)
    st_7h1t = gemmi.read_structure(str(TRACKED_7H1T_PDB))
    aligned = find_dimer_alignment_to_29hn(st_7h1t, ref_a, ref_b, ra, rb, sa, sb)
    assert aligned is not None
    map_a, map_b, rot, trans, ns3_rmsd, ns2b_rmsd = aligned
    assert len(map_a) == 39
    assert len(map_b) == 156
    assert ns3_rmsd < 0.5
    assert ns2b_rmsd < 0.5

    rec_29hn_pdb = tmp_path / "7H1T_29hn.pdb"
    rec_st = write_canonical_29hn_receptor("7H1T", map_a, map_b, rot, trans, rec_29hn_pdb)
    smi = "NC(=N)c1ccccc1"
    lig = _make_3d_mol(smi, center=BOX1_CENTER_29HN_ANG)
    out_pdb = tmp_path / "test_complex.pdb"
    write_canonical_complex_pdb(rec_st, lig, out_pdb)

    text = out_pdb.read_text(encoding="utf-8")
    assert sum(1 for ln in text.splitlines() if ln.startswith("TER")) == 2
    assert any(ln.startswith("CONECT") for ln in text.splitlines())

    gate = run_post_serialization_gate(
        out_pdb,
        expected_smiles=smi,
        ref_29hn_cif=TRACKED_29HN_CIF,
        run_posebusters=False,
    )
    assert gate.passed, f"Gate failed: {gate.errors}"


@pytest.mark.parametrize(
    "script_rel",
    [
        "scripts/extract_canonical_7h2o.py",
        "scripts/run_track1_physics.py",
        "scripts/apply_hygiene_rules.py",
        "scripts/build_final_release.py",
    ],
)
def test_stage_cli_help_exits_cleanly(script_rel: str) -> None:
    """All new and updated end-to-end pipeline CLIs expose clean --help output."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower()


def test_rev001_ph48_projection_restores_formal_charge_parity(tmp_path: Path) -> None:
    """REV-001: projecting pH 4.8 relaxed ligand back to expected SMILES passes gate cleanly."""
    ref_a, ref_b, ra, rb, sa, sb = load_ref_29hn_ca_maps(TRACKED_29HN_CIF)
    st_7h1t = gemmi.read_structure(str(TRACKED_7H1T_PDB))
    aligned = find_dimer_alignment_to_29hn(st_7h1t, ref_a, ref_b, ra, rb, sa, sb)
    assert aligned is not None
    map_a, map_b, rot, trans, _, _ = aligned
    rec_st = write_canonical_29hn_receptor("7H1T", map_a, map_b, rot, trans, tmp_path / "7H1T.pdb")

    for label, smi in (("cationic", "NC(=N)c1ccccc1"), ("anionic", "O=C([O-])c1ccccc1")):
        lig = _make_3d_mol(smi, center=BOX1_CENTER_29HN_ANG)
        mol_h, _, _, _ = prepare_ph48_ligand_3d(smi, lig)
        neutral = project_heavy_coords_to_smiles_template(mol_h, smi)
        assert Chem.GetFormalCharge(neutral) == Chem.GetFormalCharge(Chem.MolFromSmiles(smi))
        out_pdb = tmp_path / f"{label}.pdb"
        write_canonical_complex_pdb(rec_st, neutral, out_pdb)
        gate = run_post_serialization_gate(
            out_pdb,
            expected_smiles=smi,
            ref_29hn_cif=TRACKED_29HN_CIF,
            run_posebusters=False,
        )
        assert gate.passed, f"{label} gate failed: {gate.errors}"


def test_rev002_pocket_pca_rejects_non_1476_heavy_atom_receptors(tmp_path: Path) -> None:
    """REV-002: Pocket-PCA rejects truncated 1,474-atom receptors to preserve Stage-4 1,476 gate."""
    st = gemmi.read_structure(str(TRACKED_7H1T_PDB))
    del st[0]["A"][0][-1]
    del st[0]["A"][0][-1]
    bad_pdb = tmp_path / "truncated_1474.pdb"
    bad_pdb.write_text(st.make_pdb_string(), encoding="utf-8")

    with pytest.raises(ReceptorPrepError):
        select_pocket_pca_medoids([("BAD1", bad_pdb, 1.5)], n_microstates=1)

    picked = select_pocket_pca_medoids(
        [("BAD1", bad_pdb, 1.5), ("7H1T", TRACKED_7H1T_PDB, 1.6)], n_microstates=2
    )
    assert picked == ["7H1T"]


def test_rev004_ph48_pharmacophore_typing_is_permutation_invariant() -> None:
    """REV-004: non-canonical CCD atom order maps pH 4.8 cationic/donor weights to N, never C."""
    can_smi = Chem.MolToSmiles(Chem.MolFromSmiles("c1ccccc1C(=N)N"), canonical=True)
    mol_noncan = Chem.MolFromSmiles("c1ccccc1C(=N)N")
    assert mol_noncan.GetAtomWithIdx(0).GetSymbol() == "C"

    weights = type_ligand_atoms_ph48(mol_noncan, can_smi)
    # Phenyl carbons (atoms 0..5) must stay hydrophobic (col 0) and non-cationic (col 3 == 0)
    for idx in range(6):
        assert weights[idx, 0] == 1.0
        assert weights[idx, 3] == 0.0
    # At least one amidine nitrogen must carry cationic (col 3) AND donor (col 1) weight
    n_idxs = [a.GetIdx() for a in mol_noncan.GetAtoms() if a.GetAtomicNum() == 7]
    assert any(weights[i, 3] == 1.0 and weights[i, 1] == 1.0 for i in n_idxs)


def test_rev010_and_rev013_obc2_salt_complete_overlap_and_isotropic_tether() -> None:
    """REV-010/013: multi-atom OBC2 is continuous across complete-overlap and tethers isotropic."""
    coords = np.array([[0.0, 0.0, 0.0], [0.90, 0.0, 0.0], [3.20, 0.40, 0.10]], dtype=np.float64)
    charges = np.array([0.4, -0.6, 0.2], dtype=np.float64)
    radii = np.array([1.20, 1.85, 1.55], dtype=np.float64)
    screens = np.array([0.85, 0.96, 0.79], dtype=np.float64)
    # Check smooth continuity across complete-overlap boundary r = s_j - rho_tilde_i
    e_buried = compute_obc2_polar_energy_numpy(coords, charges, radii, screens, salt_conc_molar=0.0)
    coords_edge = coords.copy()
    coords_edge[1, 0] = 0.96 * (1.85 - 0.09) - (1.20 - 0.09) + 1e-4
    e_edge = compute_obc2_polar_energy_numpy(
        coords_edge, charges, radii, screens, salt_conc_molar=0.0
    )
    assert math.isfinite(e_buried) and math.isfinite(e_edge)
    assert abs(e_buried - e_edge) < 5.0

    # Verify Amber igb=5 salt screening reduces polar energy magnitude monotonically
    e_salt0 = compute_obc2_polar_energy_numpy(coords, charges, radii, screens, salt_conc_molar=0.0)
    e_salt15 = compute_obc2_polar_energy_numpy(
        coords, charges, radii, screens, salt_conc_molar=0.15
    )
    assert e_salt15 < e_salt0

    # REV-013: isotropic anchor counts on sidechains (equal count across all 4 tetrahedral anchors)
    pocket = PocketCutout(
        label="iso",
        receptor_key="7H1T",
        dg_rec0_prior_kcal=0.0,
        numbers=(6, 7, 8, 6, 8),
        coords_ang=np.zeros((5, 3), dtype=np.float64),
        charge=0,
        n_electrons=36,
        fixed_pocket_1idx=(1, 2, 3, 4),
        tethered_sidechain_heavy_1idx=(5,),
        tethered_water_o_1idx=(),
        anchor_fixed_1idx=(1, 2, 3, 4),
        mm_xyz_ang=np.zeros((0, 3), dtype=np.float64),
        mm_charges_unscreened_e=np.zeros((0,), dtype=np.float64),
        cutout_to_full_amber_idx={},
    )
    txt = build_cqm_relax_input_text(
        pocket, n_lig_atoms=2, mcs_lig_0idx=[0], k_mcs_kcal_a2=15.0, k_sidechain_kcal_a2=25.0
    )
    counts = [txt.count(f"distance: 5, {anc}, auto") for anc in (1, 2, 3, 4)]
    assert len(set(counts)) == 1 and counts[0] == 2


def test_rev003_and_rev007_stage4_full_gpu_hygiene_and_arbitration_guards() -> None:
    """REV-003/007: Stage-4 scripts guard filename keys, Rule (a) peptides, and Policy (b2)."""
    build_src = (REPO_ROOT / "scripts/build_final_release.py").read_text(encoding="utf-8")
    assert 'f"{tid}.pdb" in new_pdb_bytes' in build_src
    assert "or tid in new_pdb_bytes:" not in build_src

    hyg_src = (REPO_ROOT / "scripts/apply_hygiene_rules.py").read_text(encoding="utf-8")
    assert 'cand_b2 = {**ranked[0], "cofold_rec_st": None}' in hyg_src
    assert "used_policy_b2" in hyg_src
    assert "is_cofold_pol and post_pep_flags" in hyg_src
