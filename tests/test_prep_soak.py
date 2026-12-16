# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Gate-1 falsifiable verification suite for `scienting.openbind1.prep.soak` (Patch 1b)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from scienting.openbind1 import prep
from scienting.openbind1.prep._soak_potential import (
    H_WALL_DA_FLOOR_A,
    H_WALL_NONDA_FLOOR_A,
    POLAR_H_LJ_EPS_KCAL,
    POLAR_H_LJ_RSTAR_A,
    POLAR_H_LJ_SIGMA_A,
    SOAK_CUTOFF_A,
    SOAK_NEIGHBOR_PAD_A,
    SOAK_SWITCH_ON_A,
    _eval_heavy_tether_energy_and_grad,
    _eval_soak_interaction_energy_and_grad,
    _eval_steric_walls_energy_and_grad,
    _precompute_soak_pair_tables,
)
from scienting.openbind1.prep._soak_roles import (
    _classify_lig_hbond_roles,
    _classify_rec_hbond_roles,
    _extract_lig_mmff_nb,
)
from scienting.openbind1.prep.lbfgsb import _numpy_lbfgsb_minimize
from scienting.openbind1.prep.protonation import protonate_ligand_ph48
from scienting.openbind1.prep.soak import (
    AMBER14_DATA_DIR,
    compute_sucos_charge_invariant,
    load_amber14_params,
    parse_soak_pdb_atoms,
    relax_ligand_in_soak_mmff94s,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOAK_DIR = REPO_ROOT / "data" / "holo_library" / "receptors_soak_ph48"
ALIGNED_LIG_DIR = REPO_ROOT / "data" / "holo_library" / "aligned_s1_ligands"


def _central_fd_grad(
    fn: Any,
    x: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute central finite-difference gradient in `float64`."""
    flat = np.asarray(x, dtype=np.float64).ravel()
    fd = np.zeros_like(flat)
    for idx in range(len(flat)):
        xp = flat.copy()
        xm = flat.copy()
        xp[idx] += eps
        xm[idx] -= eps
        ep, _ = fn(xp.reshape(x.shape))
        em, _ = fn(xm.reshape(x.shape))
        fd[idx] = (ep - em) / (2.0 * eps)
    return fd.reshape(x.shape)


def _get_d129_od_coords(pdb_path: Path) -> np.ndarray:
    """Extract `B:ASP129` `OD1`/`OD2` Cartesian coordinates from a soak PDB."""
    pts: list[list[float]] = []
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if (
            line.startswith(("ATOM  ", "HETATM"))
            and line[21].strip() == "B"
            and line[22:26].strip() == "129"
            and line[17:20].strip() == "ASP"
            and line[12:16].strip() in ("OD1", "OD2")
        ):
            pts.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(pts, dtype=np.float64)


def _protonate_in_place_3d(mol_noh: Chem.Mol) -> Chem.Mol:
    """Apply pH 4.8 protonation state while preserving exact 3D heavy-atom coordinates."""
    smi = Chem.MolToSmiles(mol_noh)
    m_ph = Chem.RemoveAllHs(protonate_ligand_ph48(smi)[0])
    if m_ph.GetNumAtoms() != mol_noh.GetNumAtoms():
        return Chem.Mol(mol_noh)
    q_c, p_c = Chem.RWMol(m_ph), Chem.RWMol(mol_noh)
    for mt in (q_c, p_c):
        for a in mt.GetAtoms():
            a.SetFormalCharge(0)
            a.SetNumExplicitHs(0)
            a.SetIsAromatic(False)
        for b in mt.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
    match = p_c.GetMol().GetSubstructMatch(q_c.GetMol())
    if len(match) != m_ph.GetNumAtoms():
        return Chem.Mol(mol_noh)
    src = mol_noh.GetConformer()
    conf = Chem.Conformer(m_ph.GetNumAtoms())
    for i, j in enumerate(match):
        conf.SetAtomPosition(i, src.GetAtomPosition(int(j)))
    m_ph.RemoveAllConformers()
    m_ph.AddConformer(conf, assignId=True)
    Chem.SanitizeMol(m_ph)
    return m_ph


def test_public_exports_and_constants() -> None:
    """Verify backward-compatible `prep` exports and exact Patch 1b physical constants."""
    assert prep.load_amber14_params is load_amber14_params
    assert prep.parse_soak_pdb_atoms is parse_soak_pdb_atoms
    assert prep.relax_ligand_in_soak_mmff94s is relax_ligand_in_soak_mmff94s
    assert prep.compute_sucos_charge_invariant is compute_sucos_charge_invariant
    assert abs(SOAK_SWITCH_ON_A - 7.5) < 1e-12
    assert abs(SOAK_CUTOFF_A - 8.5) < 1e-12
    assert SOAK_NEIGHBOR_PAD_A >= 11.0
    assert abs(POLAR_H_LJ_SIGMA_A - POLAR_H_LJ_RSTAR_A / (2.0 ** (1.0 / 6.0))) < 1e-4
    assert abs(POLAR_H_LJ_EPS_KCAL - 0.021574) < 1e-6


@pytest.mark.parametrize(
    "r_val",
    [1.10, 1.85, 3.20, 7.50, 7.65, 8.00, 8.35, 8.50, 8.80],
)
def test_central_fd_interaction_gradient_all_regimes(r_val: float) -> None:
    """Central FD (`eps=1e-6`) matches analytic gradient <= 1e-6 across core, switch, and cut."""
    tables = _precompute_soak_pair_tables(
        lig_q=np.array([-0.885, 0.35], dtype=np.float64),
        lig_sig=np.array([3.2251, 2.3286], dtype=np.float64),
        lig_eps=np.array([0.07625, 0.021574], dtype=np.float64),
        rec_q=np.array([0.4275, -0.8014], dtype=np.float64),
        rec_sig=np.array([1.0, 2.9599], dtype=np.float64),
        rec_eps=np.array([0.0, 0.210], dtype=np.float64),
        lig_is_polar_h=np.array([False, True]),
        lig_is_acceptor=np.array([True, False]),
        rec_is_polar_h=np.array([True, False]),
        rec_is_acceptor=np.array([False, True]),
    )
    assert bool(tables["has_lj"][0, 0])
    assert bool(tables["is_da"][0, 0])
    assert bool(tables["is_da"][1, 1])

    # Place receptor atoms along orthogonal directions so pair distances hit `r_val` exactly.
    rec_xyz = np.array([[0.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float64)
    x = np.array([[r_val, 0.0, 0.0], [0.0, 4.0 + r_val, 0.0]], dtype=np.float64)

    def _eval(coords: np.ndarray) -> tuple[float, np.ndarray]:
        return _eval_soak_interaction_energy_and_grad(coords, rec_xyz, tables)

    e_val, g_ana = _eval(x)
    g_fd = _central_fd_grad(_eval, x, eps=1e-6)
    max_err = float(np.max(np.abs(g_ana - g_fd)))
    assert max_err <= 1e-6, f"r={r_val}: max |g_ana - g_fd| = {max_err:.3e}"
    if r_val >= SOAK_CUTOFF_A:
        assert e_val == 0.0
        assert float(np.max(np.abs(g_ana))) == 0.0


def test_central_fd_tether_and_symmetric_walls() -> None:
    """Central FD matches harmonic/flat-bottom tether and symmetric `np.ix_` walls <= 1e-6."""
    x0 = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, -0.5]], dtype=np.float64)

    # Pure harmonic tether at exact zero and finite displacement.
    for disp in (0.0, 0.15, 0.40):
        x_cur = x0 + np.array([[disp, 0.0, 0.0], [0.0, -disp, 0.5 * disp]], dtype=np.float64)
        _, g_ana = _eval_heavy_tether_energy_and_grad(x_cur, x0, k_tether=12.0, tether_wall_a=0.0)
        g_fd = _central_fd_grad(
            lambda c: _eval_heavy_tether_energy_and_grad(c, x0, k_tether=12.0, tether_wall_a=0.0),
            x_cur,
            eps=1e-6,
        )
        assert float(np.max(np.abs(g_ana - g_fd))) <= 1e-6

    # Flat-bottom tether (tether_wall_a=0.20): inside deadband, at boundary, and outside wall.
    for disp in (0.0, 0.10, 0.20, 0.2001, 0.35):
        x_cur = x0 + np.array([[disp, 0.0, 0.0], [0.0, disp, 0.0]], dtype=np.float64)
        e_val, g_ana = _eval_heavy_tether_energy_and_grad(
            x_cur, x0, k_tether=25.0, tether_wall_a=0.20
        )
        assert np.all(np.isfinite(g_ana))
        if disp < 0.20:
            assert e_val == 0.0
            assert float(np.max(np.abs(g_ana))) == 0.0
        elif disp == 0.20:
            # 1-ULP float64 rounding in (2.0 + 0.20) - 2.0 leaves O(1e-16) excess.
            assert e_val == pytest.approx(0.0, abs=1e-28)
            assert float(np.max(np.abs(g_ana))) <= 1e-12
        else:
            g_fd = _central_fd_grad(
                lambda c: _eval_heavy_tether_energy_and_grad(
                    c, x0, k_tether=25.0, tether_wall_a=0.20
                ),
                x_cur,
                eps=1e-6,
            )
            assert float(np.max(np.abs(g_ana - g_fd))) <= 1e-6

    # Symmetric H-walls via `np.ix_`: lig_H vs rec_heavy AND lig_heavy vs rec_H + intra 2.15 A.
    x = np.array(
        [
            [0.0, 0.0, 0.0],  # heavy 0 (acceptor O)
            [1.95, 0.0, 0.0],  # heavy 1 (nonpolar C, intra 1-4+ < 2.15 A from atom 0)
            [0.0, 1.40, 0.0],  # lig H 2 (polar H)
        ],
        dtype=np.float64,
    )
    heavy_idx = np.array([0, 1], dtype=np.int64)
    h_idx = np.array([2], dtype=np.int64)
    rec_heavy_xyz = np.array([[0.0, 2.85, 0.0]], dtype=np.float64)  # 1.45 A from lig H 2
    rec_h_xyz = np.array([[0.0, -1.70, 0.0], [1.95, -1.70, 0.0]], dtype=np.float64)
    rsum_hh = np.array([[3.04], [3.22]], dtype=np.float64)
    # Pair (0,0) is DA (1.55 A -> inactive at 1.70 A); pair (1,1) is non-DA (1.85 A -> active!).
    is_da = np.array([[False, True, False], [False, False, False], [True, False, False]])
    rec_heavy_idx = np.array([0], dtype=np.int64)
    rec_h_idx = np.array([1, 2], dtype=np.int64)
    h_floor_lh = np.where(
        is_da[np.ix_(h_idx, rec_heavy_idx)], H_WALL_DA_FLOOR_A, H_WALL_NONDA_FLOOR_A
    )
    h_floor_lheavy = np.where(
        is_da[np.ix_(heavy_idx, rec_h_idx)], H_WALL_DA_FLOOR_A, H_WALL_NONDA_FLOOR_A
    )
    assert h_floor_lheavy[0, 0] == pytest.approx(H_WALL_DA_FLOOR_A)
    assert h_floor_lheavy[1, 1] == pytest.approx(H_WALL_NONDA_FLOOR_A)

    def _eval_w(coords: np.ndarray) -> tuple[float, np.ndarray]:
        return _eval_steric_walls_energy_and_grad(
            coords,
            heavy_idx,
            h_idx,
            rec_heavy_xyz,
            rec_h_xyz,
            rsum_hh,
            h_floor_lh,
            h_floor_lheavy,
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            vdw_ratio_target=0.82,
            k_vdw_wall=180.0,
        )

    e_w, g_w = _eval_w(x)
    g_fd = _central_fd_grad(_eval_w, x, eps=1e-6)
    assert e_w > 0.0
    assert float(np.max(np.abs(g_w - g_fd))) <= 1e-6
    # Nonpolar heavy atom 1 pushed +y away from rec_H at y=-1.70 (1.70 < 1.85 A), so grad_y < 0.
    assert g_w[1, 1] < -1.0
    # Acceptor heavy atom 0 is at 1.70 A > 1.55 A DA floor from rec_H at y=-1.70, so grad_y == 0.
    assert g_w[0, 1] == pytest.approx(0.0, abs=1e-12)


def test_1d_cutoff_crossing_converges_cleanly() -> None:
    """1D `8.35 -> 8.65 A` cutoff-crossing converges to `8.650000 A` in <= 10 evals."""
    tables = _precompute_soak_pair_tables(
        lig_q=np.array([1.0], dtype=np.float64),
        lig_sig=np.array([3.4], dtype=np.float64),
        lig_eps=np.array([0.1], dtype=np.float64),
        rec_q=np.array([-1.0], dtype=np.float64),
        rec_sig=np.array([3.4], dtype=np.float64),
        rec_eps=np.array([0.1], dtype=np.float64),
    )
    rec_xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    target_x = 8.65
    n_evals = 0

    def _obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal n_evals
        n_evals += 1
        x = x_flat.reshape(1, 3)
        e_int, g_int = _eval_soak_interaction_energy_and_grad(x, rec_xyz, tables)
        dx = x[0, 0] - target_x
        e_spr = 0.5 * 10.0 * dx * dx + 0.5 * 10.0 * (x[0, 1] ** 2 + x[0, 2] ** 2)
        g_spr = np.array([[10.0 * dx, 10.0 * x[0, 1], 10.0 * x[0, 2]]], dtype=np.float64)
        return e_int + e_spr, (g_int + g_spr).ravel()

    x_opt, _, conv, _ = _numpy_lbfgsb_minimize(
        _obj, np.array([8.35, 0.0, 0.0], dtype=np.float64), max_iters=50, gtol=1e-5
    )
    _, g_final = _obj(x_opt)
    assert conv is True
    assert abs(float(x_opt[0]) - target_x) <= 1e-5
    assert float(np.max(np.abs(g_final))) <= 1e-5
    assert n_evals - 1 <= 10, f"Expected <= 10 L-BFGS evals, got {n_evals - 1}"


@pytest.mark.parametrize(
    ("h_label", "q_h", "o_label", "q_o", "sig_o", "eps_o"),
    [
        ("SER135:HG", 0.4275, "COO-", -0.885, 3.2251, 0.07625),
        ("SER135:HG", 0.4275, "C=O", -0.570, 3.1118, 0.07625),
        ("TIP3P:H1", 0.4170, "COO-", -0.885, 3.2251, 0.07625),
        ("TIP3P:H1", 0.4170, "C=O", -0.570, 3.1118, 0.07625),
    ],
)
def test_1d_zero_lj_polar_h_fusion_immunity(
    h_label: str,
    q_h: float,
    o_label: str,
    q_o: float,
    sig_o: float,
    eps_o: float,
) -> None:
    """Zero-LJ AMBER14/TIP3P polar Hs equilibrate cleanly in `[1.65, 1.90] A` (zero fusion)."""
    tables = _precompute_soak_pair_tables(
        lig_q=np.array([q_o], dtype=np.float64),
        lig_sig=np.array([sig_o], dtype=np.float64),
        lig_eps=np.array([eps_o], dtype=np.float64),
        rec_q=np.array([q_h], dtype=np.float64),
        rec_sig=np.array([1.0], dtype=np.float64),
        rec_eps=np.array([0.0], dtype=np.float64),
        lig_is_polar_h=np.array([False]),
        lig_is_acceptor=np.array([True]),
        rec_is_polar_h=np.array([True]),
        rec_is_acceptor=np.array([False]),
    )
    assert bool(tables["has_lj"][0, 0]), f"{h_label} vs {o_label}: polar-H LJ floor missing"
    assert bool(tables["is_da"][0, 0])

    rec_xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)

    def _obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        e_int, g_int = _eval_soak_interaction_energy_and_grad(x_flat.reshape(1, 3), rec_xyz, tables)
        return e_int, g_int.ravel()

    x_opt, _, conv, _ = _numpy_lbfgsb_minimize(
        _obj, np.array([2.5, 0.0, 0.0], dtype=np.float64), max_iters=80, gtol=1e-6
    )
    r_eq = float(np.linalg.norm(x_opt))
    assert conv is True
    assert 1.65 <= r_eq <= 1.90, f"{h_label} vs {o_label}: r_eq={r_eq:.4f} A outside [1.65, 1.90]"


def test_receptor_hbond_role_classifier_exact_masks() -> None:
    """Verify receptor polar-H and acceptor masks against AMBER14/TIP3P ground truth."""
    records = [
        # (elem, aname, resname, q, expect_polar_h, expect_acceptor)
        ("N", "NZ", "LYS", -0.3854, False, False),
        ("N", "NH1", "ARG", -0.8627, False, False),
        ("N", "NH2", "ARG", -0.8627, False, False),
        ("N", "NE", "ARG", -0.5295, False, False),
        ("N", "ND2", "ASN", -0.9191, False, False),
        ("N", "NE2", "GLN", -0.9407, False, False),
        ("N", "NE1", "TRP", -0.3418, False, False),
        ("N", "ND1", "HID", -0.3811, False, False),
        ("N", "NE2", "HID", -0.5727, False, True),
        ("N", "ND1", "HIE", -0.5432, False, True),
        ("N", "NE2", "HIE", -0.2795, False, False),
        ("N", "ND1", "HIP", -0.1513, False, False),
        ("N", "NE2", "HIP", -0.1718, False, False),
        ("N", "N", "ALA", -0.4157, False, False),
        ("N", "NZ", "LYN", -1.0358, False, True),
        ("O", "OD1", "ASP", -0.8014, False, True),
        ("O", "OG", "SER", -0.6546, False, True),
        ("O", "O", "HOH", -0.8340, False, True),
        ("S", "SG", "CYS", -0.3119, False, True),
        ("S", "SD", "MET", -0.2737, False, True),
        ("H", "HE1", "HIP", 0.2681, False, False),
        ("H", "HD2", "HIP", 0.2317, False, False),
        ("H", "H1", "ACE", 0.1123, False, False),
        ("H", "HG", "LEU", -0.0361, False, False),
        ("ZN", "ZN", "ZN", 2.0000, False, False),
        ("MG", "MG", "MG", 2.0000, False, False),
        ("H", "HG", "CYS", 0.1933, True, False),
        ("H", "H1", "NALA", 0.1997, True, False),
        ("H", "HG", "SER", 0.4275, True, False),
        ("H", "HG1", "THR", 0.4102, True, False),
        ("H", "HH", "TYR", 0.3992, True, False),
        ("H", "HD2", "ASH", 0.4747, True, False),
        ("H", "HE2", "GLH", 0.4641, True, False),
        ("H", "H1", "HOH", 0.4170, True, False),
        ("H", "H", "ALA", 0.2719, True, False),
        ("H", "HZ1", "LYS", 0.3400, True, False),
        ("H", "HE", "ARG", 0.3456, True, False),
        ("H", "HH11", "ARG", 0.4478, True, False),
        ("H", "HD1", "HIP", 0.3866, True, False),
        ("H", "HE2", "HIP", 0.3911, True, False),
        ("H", "HE1", "TRP", 0.3412, True, False),
        ("H", "HD21", "ASN", 0.4196, True, False),
        ("H", "HE21", "GLN", 0.4251, True, False),
    ]
    elems = np.asarray([r[0] for r in records])
    anames = np.asarray([r[1] for r in records])
    resnames = np.asarray([r[2] for r in records])
    qs = np.asarray([r[3] for r in records], dtype=np.float64)

    pol_h, acc = _classify_rec_hbond_roles(elems, anames, qs, resnames)
    for idx, (el, an, rn, _, exp_h, exp_a) in enumerate(records):
        assert bool(pol_h[idx]) is exp_h, f"{rn}:{an} ({el}) polar_h mismatch"
        assert bool(acc[idx]) is exp_a, f"{rn}:{an} ({el}) acceptor mismatch"


def test_ligand_hbond_role_classifier_matches_mmff94s() -> None:
    """Verify ligand H-bond roles match RDKit MMFF94s `GetMMFFVdWParams` donor/acceptor rules."""
    water = Chem.AddHs(Chem.MolFromSmiles("O"))
    cases = [
        ("indole", "c1ccc2[nH]ccc2c1"),
        ("pyrrole", "c1cc[nH]c1"),
        ("triazole", "c1c[nH]nn1"),
        ("sulfonamide", "CS(=O)(=O)N"),
        ("sulfone", "CS(=O)(=O)C"),
        ("sulfoxide", "CS(=O)C"),
        ("guanidinium", "NC(=[NH2+])N"),
        ("amidinium", "CC(=[NH2+])N"),
        ("pyridinium", "c1cc[nH+]cc1"),
        ("methylammonium", "C[NH3+]"),
        ("pyridine", "c1ccncc1"),
        ("acetamide", "CC(=O)N"),
        ("carboxylate", "CC(=O)[O-]"),
        ("thioether", "CSC"),
    ]
    for label, smi in cases:
        mol_h = Chem.AddHs(Chem.MolFromSmiles(smi))
        props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")  # type: ignore[attr-defined]
        assert props is not None
        pol_h, acc = _classify_lig_hbond_roles(mol_h, props)

        # Cross-check every N/O/S atom against live RDKit MMFF94s DARAD scaling with water H.
        combo = Chem.CombineMols(mol_h, water)
        Chem.SanitizeMol(combo)
        c_props = AllChem.MMFFGetMoleculeProperties(combo, mmffVariant="MMFF94s")  # type: ignore[attr-defined]
        w_h = mol_h.GetNumAtoms() + 1
        r_wh = float(c_props.GetMMFFVdWParams(w_h, w_h)[0])
        for i in range(mol_h.GetNumAtoms()):
            at = mol_h.GetAtomWithIdx(i)
            z = at.GetAtomicNum()
            if z in (7, 8, 16):
                r_ii = float(c_props.GetMMFFVdWParams(i, i)[0])
                r_iw = float(c_props.GetMMFFVdWParams(i, w_h)[2])
                mmff_is_acc = (r_iw / (0.5 * (r_ii + r_wh))) < 0.85
                assert bool(acc[i]) is mmff_is_acc, f"{label} atom {i} ({at.GetSymbol()}) mismatch"
            elif z == 1:
                nb_z = at.GetNeighbors()[0].GetAtomicNum()
                assert bool(pol_h[i]) is (nb_z in (7, 8, 16))

    # Explicit negative spot-checks required by Gate 1.
    for smi, target_z in (
        ("c1ccc2[nH]ccc2c1", 7),  # indole [nH]
        ("CS(=O)(=O)N", 16),  # sulfonamide S
        ("NC(=[NH2+])N", 7),  # guanidinium Ns
    ):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        _, acc = _classify_lig_hbond_roles(m)
        for i in range(m.GetNumAtoms()):
            if m.GetAtomWithIdx(i).GetAtomicNum() == target_z:
                assert not bool(acc[i]), f"{smi}: Z={target_z} must NOT be classified acceptor"


def test_explicit_h_padded_neighbor_box_coverage() -> None:
    """Padded `x_h0 +/- 11.0 A` box captures receptor atoms within `8.5 A` of explicit ligand Hs."""
    # Single-heavy-atom water placed at origin with one H extending to (+0.96, 0, 0).
    mol_noh = Chem.MolFromSmiles("O")
    conf = Chem.Conformer(1)
    conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
    mol_noh.AddConformer(conf, assignId=True)
    mol_h_probe = Chem.AddHs(Chem.Mol(mol_noh), addCoords=True)
    h_coords = np.asarray(mol_h_probe.GetConformer().GetPositions(), dtype=np.float64)
    # Place a charged receptor O at 8.10 A beyond the farthest H along its unit direction:
    # distance to heavy atom is ~9.06 A (> 8.5 A old heavy box!), distance to H is 8.10 A (< 8.5 A).
    h_vecs = h_coords[1:]
    far_h = h_vecs[int(np.argmax(np.linalg.norm(h_vecs, axis=1)))]
    u_dir = far_h / float(np.linalg.norm(far_h))
    rec_pt = far_h + 8.10 * u_dir
    assert float(np.linalg.norm(rec_pt)) > SOAK_CUTOFF_A  # Outside legacy x0_heavy +/- 8.5 A box!
    assert float(np.linalg.norm(rec_pt - far_h)) < SOAK_CUTOFF_A  # Inside interaction cutoff of H!

    soak_data: dict[str, Any] = {
        "xyz": np.asarray([rec_pt], dtype=np.float64),
        "q": np.array([-0.834], dtype=np.float64),
        "sig": np.array([3.1506], dtype=np.float64),
        "eps": np.array([0.1521], dtype=np.float64),
        "rvdw": np.array([1.52], dtype=np.float64),
        "is_heavy": np.array([True], dtype=bool),
        "chains": np.array(["W"]),
        "elems": np.array(["O"]),
        "anames": np.array(["O"]),
        "resnames": np.array(["HOH"]),
    }
    _, meta = relax_ligand_in_soak_mmff94s(
        mol_noh,
        soak_data,
        e_unconstrained=0.0,
        expected_cip={},
        expected_ez={},
        k_tether=500.0,
        max_iters=5,
    )
    assert meta["e_inter_kcal"] != 0.0, "Receptor atom within 8.10 A of explicit H was clipped!"


@pytest.mark.skipif(
    not AMBER14_DATA_DIR.exists(),
    reason="Requires OpenMM AMBER14 XMLs (Pixi physics environment)",
)
def test_parse_soak_pdb_schema_and_real_zikv_regression() -> None:
    """Gate-1 real ZIKV soak-shell regression across `7H2O.pdb` and `7I9N.pdb`."""
    assert AMBER14_DATA_DIR.exists(), f"Missing AMBER14 XML dir: {AMBER14_DATA_DIR}"
    assert len(load_amber14_params()) >= 100

    p_7h2o = SOAK_DIR / "7H2O.pdb"
    p_7i9n = SOAK_DIR / "7I9N.pdb"
    soak_7h2o = parse_soak_pdb_atoms(p_7h2o)
    soak_7i9n = parse_soak_pdb_atoms(p_7i9n)

    required_keys = {
        "xyz",
        "q",
        "sig",
        "eps",
        "rvdw",
        "is_heavy",
        "chains",
        "elems",
        "anames",
        "resnames",
    }
    assert required_keys.issubset(soak_7h2o.keys())
    assert int(np.sum(soak_7h2o["eps"] <= 0.0)) == 45

    pol_h_7h2o, acc_7h2o = _classify_rec_hbond_roles(
        soak_7h2o["elems"], soak_7h2o["anames"], soak_7h2o["q"], soak_7h2o["resnames"]
    )
    # Every AMBER14/TIP3P zero-LJ atom in 7H2O.pdb is a genuine polar H.
    assert bool(np.all(pol_h_7h2o[soak_7h2o["eps"] <= 0.0]))
    # Zero cationic LYS:NZ / ARG:NH* or amide ASN:ND2 / GLN:NE2 marked as acceptors.
    bad_n_acc = acc_7h2o & np.isin(soak_7h2o["anames"], ("NZ", "NH1", "NH2", "NE", "ND2", "NE2"))
    # Exclude true HID:NE2 acceptors from bad_n_acc check.
    bad_n_acc = bad_n_acc & ~((soak_7h2o["resnames"] == "HID") & (soak_7h2o["anames"] == "NE2"))
    assert int(np.sum(bad_n_acc)) == 0

    # Central FD check on real 7I9N_A1B85 inside 7I9N soak shell.
    m_7i9n_h = Chem.AddHs(
        Chem.RemoveAllHs(
            Chem.MolFromMolFile(str(ALIGNED_LIG_DIR / "7I9N_A1B85.sdf"), removeHs=False)
        ),
        addCoords=True,
    )
    pr_7i9n = AllChem.MMFFGetMoleculeProperties(m_7i9n_h, mmffVariant="MMFF94s")  # type: ignore[attr-defined]
    lq, ls, le, _ = _extract_lig_mmff_nb(m_7i9n_h, pr_7i9n)
    lph, lacc = _classify_lig_hbond_roles(m_7i9n_h, pr_7i9n)
    x_probe = np.asarray(m_7i9n_h.GetConformer().GetPositions(), dtype=np.float64)
    lo, hi = x_probe.min(axis=0) - SOAK_NEIGHBOR_PAD_A, x_probe.max(axis=0) + SOAK_NEIGHBOR_PAD_A
    near = np.all((soak_7i9n["xyz"] >= lo) & (soak_7i9n["xyz"] <= hi), axis=1)
    rph, racc = _classify_rec_hbond_roles(
        soak_7i9n["elems"][near],
        soak_7i9n["anames"][near],
        soak_7i9n["q"][near],
        soak_7i9n["resnames"][near],
    )
    tab_7i9n = _precompute_soak_pair_tables(
        lq,
        ls,
        le,
        soak_7i9n["q"][near],
        soak_7i9n["sig"][near],
        soak_7i9n["eps"][near],
        lig_is_polar_h=lph,
        lig_is_acceptor=lacc,
        rec_is_polar_h=rph,
        rec_is_acceptor=racc,
    )
    rxyz_near = soak_7i9n["xyz"][near]
    _, g_ana_real = _eval_soak_interaction_energy_and_grad(x_probe, rxyz_near, tab_7i9n)
    # Finite-difference spot check on 6 atoms spanning heavy + polar H coordinates.
    for atom_idx in (0, 5, 10, 15, len(x_probe) - 2, len(x_probe) - 1):
        for axis in range(3):
            xp, xm = x_probe.copy(), x_probe.copy()
            xp[atom_idx, axis] += 1e-6
            xm[atom_idx, axis] -= 1e-6
            ep, _ = _eval_soak_interaction_energy_and_grad(xp, rxyz_near, tab_7i9n)
            em, _ = _eval_soak_interaction_energy_and_grad(xm, rxyz_near, tab_7i9n)
            g_fd_val = (ep - em) / 2e-6
            assert abs(float(g_ana_real[atom_idx, axis]) - g_fd_val) <= 1e-6

    # Real ZIKV soak-shell regression panel: 2 cognates + 4 Asp129 cations + 2 Ser/water acceptors.
    d129_7h2o = _get_d129_od_coords(p_7h2o)
    d129_7i9n = _get_d129_od_coords(p_7i9n)
    panel = [
        (soak_7h2o, d129_7h2o, "7H2O_UWD.sdf", True),
        (soak_7i9n, d129_7i9n, "7I9N_A1B85.sdf", True),
        (soak_7h2o, d129_7h2o, "7H1N_U4C.sdf", True),
        (soak_7h2o, d129_7h2o, "7H2Q_A1AKB.sdf", True),
        (soak_7h2o, d129_7h2o, "7IAR_A1CD1.sdf", True),
        (soak_7i9n, d129_7i9n, "7IAW_WQY.sdf", True),
        (soak_7h2o, d129_7h2o, "7I1S_A1BXL.sdf", False),
        (soak_7i9n, d129_7i9n, "7HOS_A1BGY.sdf", False),
    ]

    evals_per_iter: list[float] = []
    rmsds: list[float] = []
    d129_drifts: list[float] = []
    n_zlj_violations = 0

    for soak_d, d129_od, sdf_name, do_prot in panel:
        m0 = Chem.RemoveAllHs(Chem.MolFromMolFile(str(ALIGNED_LIG_DIR / sdf_name), removeHs=False))
        m_in = _protonate_in_place_3d(m0) if do_prot else m0
        m_rel, meta = relax_ligand_in_soak_mmff94s(
            m_in,
            soak_d,
            e_unconstrained=0.0,
            expected_cip={},
            expected_ez={},
            k_tether=12.0,
            tether_wall_a=0.0,
            max_iters=160,
        )
        assert meta["relaxed_ok"] is True
        assert meta["stereo_ok"] is True
        ratio = float(meta["lbfgs_evals"]) / max(int(meta["lbfgs_iters"]), 1)
        assert ratio <= 1.25, f"{sdf_name}: evals/iter={ratio:.3f} > 1.25"
        evals_per_iter.append(ratio)
        rmsds.append(float(meta["heavy_rmsd_disp_a"]))

        x0 = np.asarray(m_in.GetConformer().GetPositions(), dtype=np.float64)
        x1 = np.asarray(m_rel.GetConformer().GetPositions(), dtype=np.float64)
        pos_n = [
            a.GetIdx() for a in m_in.GetAtoms() if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0
        ]
        if pos_n:
            d0 = float(np.min(np.linalg.norm(x0[pos_n, None, :] - d129_od[None, :, :], axis=-1)))
            d1 = float(np.min(np.linalg.norm(x1[pos_n, None, :] - d129_od[None, :, :], axis=-1)))
            if d0 <= 3.50:
                d129_drifts.append(d1 - d0)

        zlj_xyz = soak_d["xyz"][soak_d["eps"] <= 0.0]
        min_zlj = float(np.min(np.linalg.norm(x1[:, None, :] - zlj_xyz[None, :, :], axis=-1)))
        if min_zlj < 1.60:
            n_zlj_violations += 1

    assert len(d129_drifts) == 4
    mean_evals_per_iter = float(np.mean(evals_per_iter))
    mean_d129_drift = float(np.mean(d129_drifts))
    mean_rmsd = float(np.mean(rmsds))

    assert mean_evals_per_iter <= 1.25
    assert -0.08 <= mean_d129_drift <= 0.08, f"mean Asp129 drift={mean_d129_drift:+.4f} A"
    assert n_zlj_violations == 0
    assert mean_rmsd <= 0.30, f"mean crystal RMSD={mean_rmsd:.4f} A > 0.30 A"
