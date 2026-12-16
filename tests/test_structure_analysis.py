# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Deterministic mathematical, geometric, and integration tests for structure_analysis."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import gemmi
import numpy as np
import pytest

from scienting.openbind1.structure_analysis import (
    Asp129Rotamer,
    StructureAnalysisError,
    Tyr161State,
    classify_quadrant,
    compute_ligand_rdkit_descriptors,
    compute_shrake_rupley_sasa,
    dihedral_deg,
    kabsch_superpose,
    load_reference_7h2o,
)
from scienting.openbind1.structure_analysis.alignment import align_chain_to_ref
from scienting.openbind1.structure_analysis.geometry import compute_backbone_peptide_stats
from scienting.openbind1.structure_analysis.interaction_geometry import (
    detect_planar_aromatic_rings,
    is_auffinger_halogen_bond,
    is_plip_pi_stack,
    ring_centroid_and_normal,
)
from scienting.openbind1.structure_analysis.interactions import extract_ligand_interactions
from scienting.openbind1.structure_analysis.molstar_helpers import select_plasticity_medoids
from scienting.openbind1.structure_analysis.molstar_mvs import load_molstar_style
from scienting.openbind1.structure_analysis.solvent_channels import analyze_periodic_percolation
from scienting.openbind1.structure_analysis.types import (
    CATALYTIC_TRIAD_RESIDUES,
    S1_FLOOR_RESIDUES,
    S1_POCKET_RESIDUES,
    S2_CATALYTIC_ANCHOR_RESIDUES,
    S2_POCKET_RESIDUES,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_kabsch_superpose_se3_exact_recovery_and_proper_rotation() -> None:
    """Verify Kabsch recovers known SE(3) rotation + translation with det(R) == +1."""
    rng = np.random.default_rng(42)
    mobile = rng.normal(size=(25, 3)) * 5.0
    theta = math.radians(53.0)
    rot_true = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    trans_true = np.array([12.5, -3.25, 7.75], dtype=np.float64)
    target = mobile @ rot_true.T + trans_true

    rot_est, trans_est, rmsd = kabsch_superpose(mobile, target)
    assert rmsd < 1.0e-12
    assert abs(float(np.linalg.det(rot_est)) - 1.0) < 1.0e-12
    assert np.allclose(rot_est, rot_true, atol=1.0e-12)
    assert np.allclose(trans_est, trans_true, atol=1.0e-12)


def test_kabsch_superpose_rejects_invalid_inputs() -> None:
    """Verify Kabsch fails fast on <3 points, shape mismatch, or NaN coordinates."""
    pts2 = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(StructureAnalysisError):
        kabsch_superpose(pts2, pts2)

    pts_nan = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan, 1.0, 0.0]])
    with pytest.raises(StructureAnalysisError):
        kabsch_superpose(pts_nan, np.zeros((3, 3)))


def test_dihedral_deg_canonical_angles_and_collinear_guard() -> None:
    """Verify exact signed IUPAC torsion angles (+90, -90, 180, 0) and degenerate guard."""
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([1.0, 0.0, 0.0])
    p0 = np.array([0.0, 1.0, 0.0])

    assert abs(dihedral_deg(p0, p1, p2, np.array([1.0, 1.0, 0.0])) - 0.0) < 1.0e-9
    assert abs(abs(dihedral_deg(p0, p1, p2, np.array([1.0, -1.0, 0.0]))) - 180.0) < 1.0e-9
    assert abs(dihedral_deg(p0, p1, p2, np.array([1.0, 0.0, 1.0])) - 90.0) < 1.0e-9
    assert abs(dihedral_deg(p0, p1, p2, np.array([1.0, 0.0, -1.0])) - (-90.0)) < 1.0e-9

    with pytest.raises(StructureAnalysisError):
        dihedral_deg(p0, p1, p1, np.array([1.0, 0.0, 1.0]))


def test_shrake_rupley_sasa_single_sphere_and_burial_monotonicity() -> None:
    """Verify isolated sphere equals 4*pi*(R+r_p)^2 and occlusion reduces SASA strictly."""
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    radii = np.array([1.70], dtype=np.float64)
    probe = 1.40
    sasa_single = compute_shrake_rupley_sasa(
        coords, radii, probe_radius_a=probe, n_sphere_points=256
    )
    expected = 4.0 * math.pi * (1.70 + probe) ** 2
    assert abs(float(sasa_single[0]) - expected) < 1.0e-9

    # Adding a close occluding atom must strictly reduce atom 0's SASA.
    pair_coords = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float64)
    pair_radii = np.array([1.70, 1.70], dtype=np.float64)
    sasa_pair = compute_shrake_rupley_sasa(
        pair_coords, pair_radii, subset_indices=np.array([0]), probe_radius_a=probe
    )
    assert 0.0 < float(sasa_pair[0]) < expected


def test_classify_quadrant_matches_canonical_boundaries() -> None:
    """Verify bimodal Tyr161 1.0 A threshold and Dunbrack Asp129 chi1 quadrant rules."""
    assert classify_quadrant(tyr161_oh_shift_a=0.35, asp129_chi1_deg=-175.0) == (
        Tyr161State.COMPACT,
        Asp129Rotamer.TRANS,
        "compact_t",
    )
    assert classify_quadrant(tyr161_oh_shift_a=1.45, asp129_chi1_deg=-65.0) == (
        Tyr161State.EXPANDED,
        Asp129Rotamer.GAUCHE_MINUS,
        "expanded_g-",
    )
    assert classify_quadrant(tyr161_oh_shift_a=0.50, asp129_chi1_deg=36.19) == (
        Tyr161State.COMPACT,
        Asp129Rotamer.GAUCHE_PLUS,
        "compact_g-",
    )
    assert classify_quadrant(tyr161_oh_shift_a=None, asp129_chi1_deg=-170.0) == (
        Tyr161State.MISSING,
        Asp129Rotamer.TRANS,
        "missing",
    )


def test_rdkit_descriptors_and_ph48_protonation() -> None:
    """Verify 2D RDKit descriptor extraction and fail-fast on invalid SMILES."""
    desc = compute_ligand_rdkit_descriptors("c1ccc2[nH]cnc2c1")  # benzimidazole (flips at pH 4.8)
    assert desc["heavy_atoms"] == 9
    assert desc["aromatic_ring_count"] == 2
    assert desc["formal_charge_ph48"] == 1
    assert isinstance(desc["smiles_ph48"], str) and len(desc["smiles_ph48"]) > 0
    assert desc["ro3_fragment_pass"] is True

    with pytest.raises(StructureAnalysisError):
        compute_ligand_rdkit_descriptors("not_a_valid_smiles_###")


def test_subpocket_ontologies_s1_floor_and_s2_anchor() -> None:
    """Verify S1_FLOOR_RESIDUES maps strictly to true S1 floor/wall anchored by B:Asp129."""
    assert S1_FLOOR_RESIDUES < S1_POCKET_RESIDUES
    assert ("B", 129) in S1_FLOOR_RESIDUES
    assert ("B", 161) not in S1_FLOOR_RESIDUES
    assert all(ch == "B" for ch, _ in S1_FLOOR_RESIDUES)
    assert S2_CATALYTIC_ANCHOR_RESIDUES == (S2_POCKET_RESIDUES | CATALYTIC_TRIAD_RESIDUES)


def test_plip_pi_stack_and_planar_ring_detector() -> None:
    """Verify PLIP centroid/offset/angle criteria and planar-ring vs. chair separation."""
    c1 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    nz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    nx = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Valid parallel (P) and T-shaped (T) stacking geometries.
    assert is_plip_pi_stack(c1, nz, np.array([0.5, 0.0, 3.8]), nz) is True
    assert is_plip_pi_stack(c1, nz, np.array([0.8, 0.0, 5.0]), nx) is True

    # Reject coplanar 8.28 A rings, excessive lateral offset > 2.0 A, and 45 deg oblique angle.
    assert is_plip_pi_stack(c1, nz, np.array([8.28, 0.0, 0.0]), nz) is False
    assert is_plip_pi_stack(c1, nz, np.array([3.0, 0.0, 3.5]), nz) is False
    oblique = np.array([math.sin(math.radians(45.0)), 0.0, math.cos(math.radians(45.0))])
    assert is_plip_pi_stack(c1, nz, np.array([0.0, 0.0, 3.8]), oblique) is False

    # Planar benzene + planar 5-membered heterocycle detected; puckered chair rejected.
    r_benz = 1.39
    benz_map = {
        f"C{i}": (
            np.array(
                [r_benz * math.cos(i * math.pi / 3.0), r_benz * math.sin(i * math.pi / 3.0), 0.0]
            ),
            "C",
            20.0,
            1.0,
        )
        for i in range(6)
    }
    assert len(detect_planar_aromatic_rings(benz_map)) == 1

    r_tri = 1.15
    tri_elems = ("C", "N", "N", "C", "N")
    tri_map = {
        f"{el}{i}": (
            np.array(
                [
                    r_tri * math.cos(2.0 * math.pi * i / 5.0),
                    r_tri * math.sin(2.0 * math.pi * i / 5.0),
                    0.0,
                ]
            ),
            el,
            20.0,
            1.0,
        )
        for i, el in enumerate(tri_elems)
    }
    assert len(detect_planar_aromatic_rings(tri_map)) == 1

    chair_map = {
        f"C{i}": (
            np.array(
                [
                    1.45 * math.cos(i * math.pi / 3.0),
                    1.45 * math.sin(i * math.pi / 3.0),
                    0.25 if i % 2 == 0 else -0.25,
                ]
            ),
            "C",
            20.0,
            1.0,
        )
        for i in range(6)
    }
    assert len(detect_planar_aromatic_rings(chair_map)) == 0


def test_auffinger_halogen_bond_sigma_hole_and_fluorine_exclusion() -> None:
    """Verify Auffinger (2004) Cl/Br/I sigma-hole angle >= 120 deg and F exclusion."""
    c_xyz = np.array([-1.75, 0.0, 0.0], dtype=np.float64)
    x_xyz = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # Linear C-Cl...O at 2.86 A (<= 1.75 + 1.52 = 3.27 A), Theta1 = 155 deg -> PASS.
    y_pass = np.array(
        [2.86 * math.cos(math.radians(25.0)), 2.86 * math.sin(math.radians(25.0)), 0.0]
    )
    assert is_auffinger_halogen_bond(c_xyz, x_xyz, "CL", y_pass, "O") is True

    # Fluorine excluded even at ideal linear distance.
    assert is_auffinger_halogen_bond(c_xyz, x_xyz, "F", np.array([2.80, 0.0, 0.0]), "O") is False

    # Side-on belt contact (Theta1 = 83 deg) and sub-threshold angle (108 deg) -> FAIL.
    y_83 = np.array(
        [-2.89 * math.cos(math.radians(83.0)), 2.89 * math.sin(math.radians(83.0)), 0.0]
    )
    assert is_auffinger_halogen_bond(c_xyz, x_xyz, "CL", y_83, "O") is False
    y_108 = np.array(
        [2.90 * math.cos(math.radians(72.0)), 2.90 * math.sin(math.radians(72.0)), 0.0]
    )
    assert is_auffinger_halogen_bond(c_xyz, x_xyz, "CL", y_108, "O") is False

    # Distance above Bondi vdW sum (3.40 > 3.27 A) or missing bonded C -> FAIL.
    assert is_auffinger_halogen_bond(c_xyz, x_xyz, "CL", np.array([3.40, 0.0, 0.0]), "O") is False
    assert is_auffinger_halogen_bond(None, x_xyz, "CL", y_pass, "O") is False


def test_backbone_peptide_stats_wwpdb_cis_twisted_and_chain_break_guard() -> None:
    """Verify wwPDB |w|<=30 cis, 30<|w|<150 twisted, and missing-residue chain-break skip."""

    def _pair_atoms(
        omega_deg: float, d_cn: float = 1.329
    ) -> tuple[
        dict[str, tuple[np.ndarray, str, float, float]],
        dict[str, tuple[np.ndarray, str, float, float]],
    ]:
        rad = math.radians(omega_deg)
        r1 = {
            "CA": (np.array([0.0, 1.5, 0.0]), "C", 20.0, 1.0),
            "C": (np.array([0.0, 0.0, 0.0]), "C", 20.0, 1.0),
        }
        r2 = {
            "N": (np.array([d_cn, 0.0, 0.0]), "N", 20.0, 1.0),
            "CA": (np.array([d_cn, 1.5 * math.cos(rad), 1.5 * math.sin(rad)]), "C", 20.0, 1.0),
        }
        return r1, r2

    # True cis (5 deg): 1 cis, 0 twisted.
    r1, r2 = _pair_atoms(5.0)
    dev, n_cis, n_tw = compute_backbone_peptide_stats(
        {("A", 50): r1, ("A", 51): r2}, {("A", 50): 50, ("A", 51): 51}
    )
    assert dev < 1.0e-3 and n_cis == 1 and n_tw == 0

    # Twisted syn (60 deg) and twisted anti (144 deg): 0 cis, 1 twisted each.
    r1, r2 = _pair_atoms(60.0)
    _, n_cis, n_tw = compute_backbone_peptide_stats(
        {("A", 50): r1, ("A", 51): r2}, {("A", 50): 50, ("A", 51): 51}
    )
    assert n_cis == 0 and n_tw == 1

    r1, r2 = _pair_atoms(144.0)
    _, n_cis, n_tw = compute_backbone_peptide_stats(
        {("A", 50): r1, ("A", 51): r2}, {("A", 50): 50, ("A", 51): 51}
    )
    assert n_cis == 0 and n_tw == 1

    # Missing-residue gap (seqid 50 -> 53, d=5.0 A, omega=50 deg) must be ignored completely.
    r1, r2 = _pair_atoms(50.0, d_cn=5.0)
    dev, n_cis, n_tw = compute_backbone_peptide_stats(
        {("A", 50): r1, ("A", 51): r2}, {("A", 50): 50, ("A", 51): 53}
    )
    assert dev == 0.0 and n_cis == 0 and n_tw == 0


def test_load_reference_7h2o_canonical_counts() -> None:
    """Verify canonical 7H2O.pdb loads 39 NS2B + 156 NS3 residues and finite centroids."""
    ref = load_reference_7h2o(REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb")
    assert len(ref.seq_a) == 39
    assert len(ref.seq_b) == 156
    assert np.all(np.isfinite(ref.orthosteric_centroid))
    assert np.all(np.isfinite(ref.triad_centroid))


@pytest.mark.skipif(
    not (REPO_ROOT / "results/audit/crystallographic_stats.json").is_file(),
    reason="crystallographic_stats.json not yet generated",
)
def test_crystallographic_stats_json_invariants() -> None:
    """Verify generated crystallographic_stats.json contains expected schema and counts."""
    payload = json.loads((REPO_ROOT / "results/audit/crystallographic_stats.json").read_text())
    assert payload["schema_version"] == "2.0.0"
    assert payload["dataset_curation_funnel"]["zikv_entries_total"] == 237
    assert payload["dataset_curation_funnel"]["homolog_entries_aligned"] == 6
    assert payload["blind400_chemical_space"]["n_ligands"] == 400
    assert len(payload["reference_frame_7h2o"]["orthosteric_pocket_centroid_a"]) == 3
    sym = payload["electron_density_quality"]["symmetry_mate_proximity"]
    assert sym["n_orthosteric_p4322"] >= 150
    assert 10.0 <= sym["all_lt_4a_pct"] <= 25.0
    pp_stats = payload["pocket_plasticity_p4322_closed"]
    assert pp_stats["d_asp75_gly82_ca_a"]["max"] < 10.0
    assert pp_stats["n_cis_peptides_total"] == 0
    assert pp_stats["n_twisted_peptides_total"] >= 1
    assert "s2_catalytic_anchor_heavy_rmsd_a" in pp_stats
    lig_stats = payload["ligand_interactions_summary"]
    assert "n_pi_stack_interactions" in lig_stats
    assert lig_stats["n_halogen_bonds"]["max"] <= 2

    import polars as pl

    pp_df = pl.read_parquet(REPO_ROOT / "data/processed/pocket_plasticity.parquet")
    # Open / super-open structures must fail is_closed_conformation despite low trimmed NS3 RMSD.
    for open_pid in ("5T1V", "9TPG"):
        sub = pp_df.filter(pl.col("pdb_id") == open_pid)
        assert sub.height >= 1
        assert not any(sub["is_closed_conformation"].to_list())
    # All 6 flavivirus homologs (including DENV-2 6MO0-6MO2) must detect NS2B >= 15 residues.
    hom = pp_df.filter(pl.col("source_dataset") == "flavivirus_homolog_holo")
    assert hom["pdb_id"].n_unique() == 6
    assert all(n >= 15 for n in hom["n_resolved_ns2b_res"].to_list())
    # Verify bimodal Tyr161 OH shift gap spans 1.0 A cleanly in closed P 4_3 2 2 structures.
    p4322_closed = pp_df.filter(
        pl.col("is_p4322")
        & pl.col("is_closed_conformation")
        & pl.col("tyr161_oh_shift_a").is_not_null()
    )
    compact_max = float(
        p4322_closed.filter(pl.col("tyr161_state") == "compact")["tyr161_oh_shift_a"].max()
    )
    expanded_min = float(
        p4322_closed.filter(pl.col("tyr161_state") == "expanded")["tyr161_oh_shift_a"].min()
    )
    assert compact_max < 1.0 < expanded_min
    assert (expanded_min - compact_max) >= 0.30


def test_load_molstar_style_yaml_contract() -> None:
    """Verify shared config/molstar_style.yaml loads with expected palette keys and contours."""
    style = load_molstar_style(REPO_ROOT / "config/molstar_style.yaml")
    assert style.background_color.startswith("#")
    for key in (
        "ns2b_scaffold",
        "ns3_scaffold",
        "catalytic_triad",
        "s1_pocket",
        "ligand_orthosteric",
        "density_2fofc",
        "channel_water",
        "channel_ligand",
    ):
        assert style.palette[key].startswith("#")
    assert style.density_2fofc_sigma > 0.0
    assert 0.0 < style.channel_water_isovalue_a < style.channel_ligand_isovalue_a


def test_periodic_percolation_distinguishes_channel_from_trapped_cavity() -> None:
    """Verify shift-BFS detects 1D periodic tube along z and rejects isolated internal voids."""
    grid = np.zeros((10, 10, 10), dtype=np.float32)
    grid[5, 5, :] = 3.5  # Continuous periodic tube spanning z.
    grid[1, 1, 1] = 3.5  # Isolated trapped bubble.

    m_tube, mask_tube = analyze_periodic_percolation(
        grid, probe_radius_a=2.0, pocket_voxel=(5, 5, 5)
    )
    assert m_tube.percolates is True
    assert m_tube.percolation_axes == (False, False, True)
    assert m_tube.pocket_reachable_from_bulk is True
    assert bool(mask_tube[5, 5, 5]) is True
    assert bool(mask_tube[1, 1, 1]) is False

    m_trap, _ = analyze_periodic_percolation(grid, probe_radius_a=2.0, pocket_voxel=(1, 1, 1))
    assert m_trap.pocket_reachable_from_bulk is False


@pytest.mark.skipif(
    not (REPO_ROOT / "results/molstar/README.md").is_file(),
    reason="Mol* visualization assets not yet generated",
)
def test_molstar_visualization_assets_parse_cleanly() -> None:
    """Verify curated Mol* .mvsx bundles, mmCIF ensembles, PDB scenes, and trimmed CCP4 maps."""
    molstar_dir = REPO_ROOT / "results/molstar"
    st_quads = gemmi.read_structure(str(molstar_dir / "01_apo_vs_holo_4quadrants.cif"))
    assert len(st_quads) == 6

    st_open = gemmi.read_structure(str(molstar_dir / "02_closed_vs_open_ns2b.cif"))
    assert len(st_open) == 4

    st_medoids = gemmi.read_structure(str(molstar_dir / "03_pocket_plasticity_medoids.cif"))
    assert 5 <= len(st_medoids) <= 8

    st_sub = gemmi.read_structure(str(molstar_dir / "06_pocket_subpockets.cif"))
    assert {"A", "B", "T", "O", "1", "2", "N"}.issubset({ch.name for ch in st_sub[0]})

    st_chemo = gemmi.read_structure(str(molstar_dir / "07_representative_chemotypes.cif"))
    assert 4 <= len(st_chemo) <= 6

    st_solv = gemmi.read_structure(str(molstar_dir / "08_waters_and_dmso_clusters.pdb"))
    ch_d = st_solv[0].find_chain("D")
    assert ch_d is not None and 2 <= len(ch_d) <= 8

    # Verify self-contained .mvsx archive contains valid index.mvsj and bundled structure.
    with zipfile.ZipFile(molstar_dir / "06_pocket_subpockets.mvsx", "r") as zf:
        assert "index.mvsj" in zf.namelist()
        assert "06_pocket_subpockets.cif" in zf.namelist()
        mvs = json.loads(zf.read("index.mvsj").decode("utf-8"))
        assert mvs["kind"] == "single"
        assert mvs["root"]["kind"] == "root"

    density_manifest = json.loads(
        (molstar_dir / "density/density_manifest.json").read_text(encoding="utf-8")
    )
    pairs = density_manifest["density_pairs"]
    assert len(pairs) >= 5
    first_map = gemmi.read_ccp4_map(str(molstar_dir / "density" / pairs[0]["ccp4_file"]))
    first_map.setup(float("nan"))
    assert first_map.grid.nu > 10 and first_map.grid.nv > 10 and first_map.grid.nw > 10
    with zipfile.ZipFile(molstar_dir / "density" / pairs[0]["mvsx_file"], "r") as zf:
        assert {"index.mvsj", pairs[0]["cif_file"], pairs[0]["ccp4_file"]}.issubset(zf.namelist())

    channels_dir = molstar_dir / "channels"
    if (channels_dir / "10_p4322_solvent_channels.mvsx").is_file():
        ch_summary = json.loads(
            (channels_dir / "solvent_channels_summary.json").read_text(encoding="utf-8")
        )
        assert ch_summary["spacegroup"] == "P 43 2 2"
        assert ch_summary["critical_bulk_percolation_radius_a"] >= 3.0
        assert ch_summary["critical_pocket_access_radius_a"] >= 1.4
        water_row = ch_summary["probe_profile"][0]
        assert water_row["probe_radius_a"] == 1.4
        assert water_row["percolates"] is True
        assert water_row["pocket_reachable_from_bulk"] is True
        assert 20.0 <= water_row["open_volume_pct"] <= 55.0

        ch_map = gemmi.read_ccp4_map(str(channels_dir / "10_p4322_channel_clearance.ccp4"))
        ch_map.setup(float("nan"))
        assert float(np.nanmax(np.array(ch_map.grid, copy=False))) >= 5.0
        with zipfile.ZipFile(channels_dir / "10_p4322_solvent_channels.mvsx", "r") as zf:
            assert {
                "index.mvsj",
                "10_p4322_crystal_packing.cif",
                "10_p4322_channel_clearance.ccp4",
            }.issubset(zf.namelist())


def test_align_chain_to_ref_engages_blosum62_conservative_substitutions() -> None:
    """Verify REV-001: 3-letter expansion engages BLOSUM62 so Ile vs Val aligns positively."""
    val_residues: list[gemmi.Residue] = []
    for idx in range(1, 16):
        res = gemmi.Residue()
        res.name = "VAL"
        res.seqid = gemmi.SeqId(str(idx))
        val_residues.append(res)
    mapping, frac_id = align_chain_to_ref("I" * 15, val_residues)
    assert len(mapping) == 15
    assert frac_id == 0.0


def test_plip_pi_stack_and_ring_normal_reject_degenerate_inputs() -> None:
    """Verify REV-002 & REV-005: non-finite, zero-norm, coincident, and collinear guards."""
    c1 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    c2 = np.array([0.5, 0.0, 3.8], dtype=np.float64)
    nz = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Unnormalized normals must be normalized internally rather than producing NaN/False.
    assert is_plip_pi_stack(c1, 10.0 * nz, c2, 5.0 * nz) is True
    # Zero-norm normal, coincident centroids, and NaN coordinates must fail cleanly.
    assert is_plip_pi_stack(c1, np.zeros(3), c2, nz) is False
    assert is_plip_pi_stack(c1, nz, c1.copy(), nz) is False
    assert is_plip_pi_stack(c1, nz, np.array([np.nan, 0.0, 3.8]), nz) is False

    # Collinear points and non-finite coordinates yield None from ring_centroid_and_normal.
    collinear = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    assert ring_centroid_and_normal(collinear) is None
    nonfinite = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, np.inf, 0.0]], dtype=np.float64)
    assert ring_centroid_and_normal(nonfinite) is None


def test_extract_ligand_interactions_halogen_donor_and_acceptor_guards() -> None:
    """Verify REV-003: halogen bonds require C-X donor and Lewis-base acceptor (not LYS:NZ/S-Cl)."""
    ref = load_reference_7h2o(REPO_ROOT / "data/holo_library/receptors_154/7H2O.pdb")
    anchor = ref.orthosteric_centroid.copy()

    def _run_case(prot_resname: str, prot_atom_name: str, prot_el: str, lig_nbr_el: str) -> int:
        st = gemmi.Structure()
        model = gemmi.Model("1")
        ch_b = gemmi.Chain("B")
        res_p = gemmi.Residue()
        res_p.name = prot_resname
        res_p.seqid = gemmi.SeqId("130")
        a_p = gemmi.Atom()
        a_p.name = prot_atom_name
        a_p.element = gemmi.Element(prot_el)
        a_p.pos = gemmi.Position(*(anchor + np.array([2.90, 0.0, 0.0])).tolist())
        res_p.add_atom(a_p)
        ch_b.add_residue(res_p)

        res_l = gemmi.Residue()
        res_l.name = "LIG"
        res_l.seqid = gemmi.SeqId("401")
        for aname, el, offset in (
            ("CL1", "Cl", np.array([0.0, 0.0, 0.0])),
            ("X1", lig_nbr_el, np.array([-1.75, 0.0, 0.0])),
            ("C2", "C", np.array([-3.00, 0.5, 0.0])),
            ("C3", "C", np.array([-3.00, -0.5, 0.0])),
            ("C4", "C", np.array([-4.20, 0.5, 0.0])),
            ("C5", "C", np.array([-4.20, -0.5, 0.0])),
        ):
            at = gemmi.Atom()
            at.name = aname
            at.element = gemmi.Element(el)
            at.pos = gemmi.Position(*(anchor + offset).tolist())
            res_l.add_atom(at)
        ch_b.add_residue(res_l)
        model.add_chain(ch_b)
        st.add_model(model)
        unit = {"unit_index": 0, "m_a": {}, "m_b": {114: res_p}}
        rows = extract_ligand_interactions(
            pdb_id="TEST",
            source_dataset="unit_test",
            st=st,
            unit=unit,
            rot=np.eye(3, dtype=np.float64),
            trans=np.zeros(3, dtype=np.float64),
            ref=ref,
        )
        assert len(rows) == 1
        return int(rows[0]["n_halogen_bonds"])

    # Valid C-Cl...TYR:OH -> 1 halogen bond.
    assert _run_case("TYR", "OH", "O", "C") == 1
    # Sulfonyl chloride S-Cl...TYR:OH -> rejected (non-carbon neighbor).
    assert _run_case("TYR", "OH", "O", "S") == 0
    # Cationic LYS:NZ -> rejected (non-acceptor nitrogen).
    assert _run_case("LYS", "NZ", "N", "C") == 0


def test_backbone_peptide_stats_reports_consecutive_broken_cn_bond() -> None:
    """Verify REV-004: consecutive seqid residues with broken C-N (>2.0 A) still report max_dev."""
    r1 = {
        "CA": (np.array([0.0, 1.5, 0.0]), "C", 20.0, 1.0),
        "C": (np.array([0.0, 0.0, 0.0]), "C", 20.0, 1.0),
    }
    r2 = {
        "N": (np.array([2.15, 0.0, 0.0]), "N", 20.0, 1.0),
        "CA": (np.array([2.15, -1.5, 0.0]), "C", 20.0, 1.0),
    }
    dev, n_cis, n_tw = compute_backbone_peptide_stats(
        {("B", 50): r1, ("B", 51): r2}, {("B", 50): 50, ("B", 51): 51}
    )
    assert abs(dev - (2.15 - 1.329)) < 1.0e-6
    assert n_cis == 0 and n_tw == 0


def test_select_plasticity_medoids_fails_fast_without_closed_column() -> None:
    """Verify REV-007: select_plasticity_medoids raises instead of silently falling back."""
    import polars as pl

    legacy_df = pl.DataFrame(
        {
            "source_dataset": ["openbind1_inputs"],
            "unit_index": [0],
            "is_p4322": [True],
            "ca_rmsd_to_7h2o_a": [0.5],
        }
    )
    with pytest.raises(StructureAnalysisError, match="is_closed_conformation"):
        select_plasticity_medoids(legacy_df)


def test_shrake_rupley_sasa_so3_variance_decreases_with_200_points() -> None:
    """Verify SO(3) rotational discretization variance drops from 92 to 200 Fibonacci points."""
    rng = np.random.default_rng(7)
    base_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [2.1, 1.2, 0.0],
            [1.4, 2.4, 0.0],
            [0.0, 2.4, 0.0],
            [-0.7, 1.2, 0.0],
            [3.5, 1.2, 0.3],
            [-1.9, 1.2, -0.4],
        ],
        dtype=np.float64,
    )
    radii = np.array([1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.52, 1.55], dtype=np.float64)
    rotations: list[np.ndarray] = []
    for _ in range(24):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        rotations.append(q)
    s92 = [
        float(compute_shrake_rupley_sasa(base_coords @ r.T, radii, n_sphere_points=92).sum())
        for r in rotations
    ]
    s200 = [
        float(compute_shrake_rupley_sasa(base_coords @ r.T, radii, n_sphere_points=200).sum())
        for r in rotations
    ]
    assert float(np.std(s200)) < float(np.std(s92))
