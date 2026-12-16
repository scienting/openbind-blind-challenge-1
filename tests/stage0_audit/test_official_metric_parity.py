# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TASK-01 unit tests closing DEF-503 and DEF-106 (official OpenBind BC1 metric parity)."""

from __future__ import annotations

import math

import gemmi
import numpy as np
from rdkit import Chem

from scienting.openbind1.scoring import compute_bisy_rmsd_and_lddt_pli
from scienting.openbind1.stage0_audit import evaluate_official_composite


def _make_mol_with_coords(smiles: str, coords: np.ndarray) -> Chem.Mol:
    mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, xyz in enumerate(coords):
        conf.SetAtomPosition(i, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
    mol.AddConformer(conf, assignId=True)
    return mol


def _make_synthetic_complex(
    *,
    swap_sidechains: bool = False,
    exosite_rot_deg: float = 0.0,
    ligand_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[gemmi.Structure, Chem.Mol]:
    """Build a minimal synthetic protease with orthosteric S1 + 16 A exosite subdomain."""
    st = gemmi.Structure()
    st.name = "SYN"
    model = gemmi.Model(1)
    ch_b = gemmi.Chain("B")

    # Distant rigid scaffold residues (z = -12 A) so Chain B exceeds the 25-aa polymer floor
    # without entering either the <=4.0 A S1 or exosite binding-site shells.
    for rnum in range(20, 40):
        res = gemmi.Residue()
        res.name = "ALA"
        res.seqid = gemmi.SeqId(str(rnum))
        at = gemmi.Atom()
        at.name = "CA"
        at.element = gemmi.Element("C")
        at.pos = gemmi.Position(float(rnum - 20) * 0.5, 0.0, -12.0)
        res.add_atom(at)
        ch_b.add_residue(res)

    # Orthosteric domain (residues 129, 130, 161 around origin).
    ortho_specs = [
        (
            129,
            "ASP",
            [
                ("CA", "C", (0.0, 0.0, 0.0)),
                ("CB", "C", (1.2, 0.0, 0.0)),
                ("CG", "C", (2.4, 0.0, 0.0)),
                ("OD1", "O", (3.0, 1.1, 0.0)),
                ("OD2", "O", (3.0, -1.1, 0.0)),
            ],
        ),
        (
            130,
            "TYR",
            [
                ("CA", "C", (0.0, 4.0, 0.0)),
                ("CG", "C", (1.5, 4.0, 0.0)),
                ("CD1", "C", (2.2, 5.2, 0.0)),
                ("CD2", "C", (2.2, 2.8, 0.0)),
                ("CE1", "C", (3.6, 5.2, 0.0)),
                ("CE2", "C", (3.6, 2.8, 0.0)),
                ("CZ", "C", (4.3, 4.0, 0.0)),
                ("OH", "O", (5.6, 4.0, 0.0)),
            ],
        ),
        (
            161,
            "TYR",
            [
                ("CA", "C", (0.0, -4.0, 0.0)),
                ("CG", "C", (1.5, -4.0, 0.0)),
                ("CD1", "C", (2.2, -2.8, 0.0)),
                ("CD2", "C", (2.2, -5.2, 0.0)),
                ("CE1", "C", (3.6, -2.8, 0.0)),
                ("CE2", "C", (3.6, -5.2, 0.0)),
                ("CZ", "C", (4.3, -4.0, 0.0)),
                ("OH", "O", (5.6, -4.0, 0.0)),
            ],
        ),
    ]

    for rnum, rname, atoms in ortho_specs:
        res = gemmi.Residue()
        res.name = rname
        res.seqid = gemmi.SeqId(str(rnum))
        atom_map = {an: (el, pos) for an, el, pos in atoms}
        if swap_sidechains and rname == "ASP":
            atom_map["OD1"], atom_map["OD2"] = atom_map["OD2"], atom_map["OD1"]
        if swap_sidechains and rname == "TYR":
            atom_map["CD1"], atom_map["CD2"] = atom_map["CD2"], atom_map["CD1"]
            atom_map["CE1"], atom_map["CE2"] = atom_map["CE2"], atom_map["CE1"]
        for an, (el, pos) in atom_map.items():
            at = gemmi.Atom()
            at.name = an
            at.element = gemmi.Element(el)
            at.pos = gemmi.Position(*pos)
            res.add_atom(at)
        ch_b.add_residue(res)

    # Exosite subdomain centered ~16 A away along +X, rotated by exosite_rot_deg around origin.
    rad = math.radians(exosite_rot_deg)
    rot_z = np.array(
        [
            [math.cos(rad), -math.sin(rad), 0.0],
            [math.sin(rad), math.cos(rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    exo_positions = [
        (170, "ALA", (16.0, 2.0, 0.0)),
        (171, "ALA", (16.0, -2.0, 0.0)),
        (172, "ALA", (18.5, 0.0, 1.5)),
        (173, "ALA", (14.5, 0.0, -1.5)),
    ]
    for rnum, rname, pos in exo_positions:
        res = gemmi.Residue()
        res.name = rname
        res.seqid = gemmi.SeqId(str(rnum))
        xyz = np.array(pos, dtype=np.float64) @ rot_z.T
        at = gemmi.Atom()
        at.name = "CA"
        at.element = gemmi.Element("C")
        at.pos = gemmi.Position(*xyz.tolist())
        res.add_atom(at)
        ch_b.add_residue(res)

    model.add_chain(ch_b)
    st.add_model(model)

    # 3-atom acetone-like ligand placed either in S1 (when exosite_rot_deg == 0) or exosite.
    base_lig = np.array(
        [[4.5, 0.8, 1.2], [5.8, 0.8, 1.2], [5.1, 2.0, 1.2]],
        dtype=np.float64,
    )
    shift = np.array(ligand_shift, dtype=np.float64)
    lig_mol = _make_mol_with_coords("CCC", base_lig + shift)
    return st, lig_mol


def test_lddt_sidechain_symmetry_zero_drift() -> None:
    """Verify DEF-503(1): 180-deg chi2 swaps on Tyr161/Tyr130/Asp129 yield |delta_lDDT| == 0.0."""
    ref_st, ref_mol = _make_synthetic_complex(swap_sidechains=False)
    pred_same_st, pred_same_mol = _make_synthetic_complex(
        swap_sidechains=False, ligand_shift=(0.25, -0.15, 0.10)
    )
    pred_swap_st, pred_swap_mol = _make_synthetic_complex(
        swap_sidechains=True, ligand_shift=(0.25, -0.15, 0.10)
    )

    sc_base = evaluate_official_composite(
        ref_st, ref_mol, pred_same_st, pred_same_mol, pb_all_pass=True
    )
    sc_swap = evaluate_official_composite(
        ref_st, ref_mol, pred_swap_st, pred_swap_mol, pb_all_pass=True
    )
    assert abs(sc_base.lddt_pli - sc_swap.lddt_pli) == 0.0
    assert abs(sc_base.bisy_rmsd_a - sc_swap.bisy_rmsd_a) < 1.0e-12


def test_bisyrmsd_exosite_4deg_frame() -> None:
    """Verify DEF-503(2): per-ligand <=4.0 A binding-site frame cancels 4-deg exosite rotation."""
    ref_st, _ = _make_synthetic_complex(exosite_rot_deg=0.0)
    pred_st, _ = _make_synthetic_complex(exosite_rot_deg=4.0)

    rad = math.radians(4.0)
    rot_z = np.array(
        [
            [math.cos(rad), -math.sin(rad), 0.0],
            [math.sin(rad), math.cos(rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    exo_lig_ref = np.array([[16.0, 0.0, 0.0], [17.2, 0.0, 0.0], [16.6, 1.1, 0.0]], dtype=np.float64)
    exo_lig_pred = exo_lig_ref @ rot_z.T

    ref_mol = _make_mol_with_coords("CCC", exo_lig_ref)
    pred_mol = _make_mol_with_coords("CCC", exo_lig_pred)
    sc = evaluate_official_composite(ref_st, ref_mol, pred_st, pred_mol, pb_all_pass=True)
    assert sc.bisy_rmsd_a < 0.05
    assert sc.n_binding_site_ca == 4


def test_official_1p50_composite_cutoff() -> None:
    """Verify DEF-106: official cutoff strictly enforces BiSyRMSD < 1.50 A & lDDT > 0.80."""
    ref_st, ref_mol = _make_synthetic_complex()
    pred_pass_st, pred_pass_mol = _make_synthetic_complex(ligand_shift=(0.50, 0.0, 0.0))
    pred_fail_175_st, pred_fail_175_mol = _make_synthetic_complex(ligand_shift=(1.75, 0.0, 0.0))

    sc_pass = evaluate_official_composite(
        ref_st, ref_mol, pred_pass_st, pred_pass_mol, pb_all_pass=True
    )
    assert sc_pass.bisy_rmsd_a < 1.50
    assert sc_pass.lddt_pli > 0.80
    assert sc_pass.composite_pass is True

    # PoseBusters fail must force composite_pass == False even at low BiSyRMSD.
    sc_pb_fail = evaluate_official_composite(
        ref_st, ref_mol, pred_pass_st, pred_pass_mol, pb_all_pass=False
    )
    assert sc_pb_fail.composite_pass is False

    # 1.75 A pose (< 2.0 A legacy cutoff, > 1.50 A official cutoff) MUST fail composite_pass.
    sc_175 = evaluate_official_composite(
        ref_st, ref_mol, pred_fail_175_st, pred_fail_175_mol, pb_all_pass=True
    )
    assert 1.50 <= sc_175.bisy_rmsd_a <= 2.00
    assert sc_175.composite_pass is False


def test_missing_sidechains_penalized_and_protonation_parity_rev005() -> None:
    """CIVER REV-005: missing pred sidechains match scoring.py within 1e-6; protomers match."""
    ref_st, ref_mol = _make_synthetic_complex()
    pred_st, pred_mol = _make_synthetic_complex(ligand_shift=(0.50, 0.0, 0.0))
    for res in pred_st[0]["B"]:
        if res.seqid.num in (130, 161):
            for idx in reversed(range(len(res))):
                if res[idx].name != "CA":
                    del res[idx]

    sc_new = evaluate_official_composite(ref_st, ref_mol, pred_st, pred_mol, pb_all_pass=True)
    ref_bisy, ref_lddt = compute_bisy_rmsd_and_lddt_pli(ref_st, ref_mol, pred_st, pred_mol)
    assert abs(sc_new.lddt_pli - ref_lddt) < 1.0e-6
    assert abs(sc_new.bisy_rmsd_a - ref_bisy) < 1.0e-6
    assert sc_new.lddt_pli < 0.50

    # Neutral vs protonated amine in BOTH directions must succeed with 0.0 A RMSD.
    n_atoms = Chem.MolFromSmiles("NCCc1ccccc1").GetNumAtoms()
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        coords[i] = [4.0 + 0.5 * i, 0.5 * (i % 3), 1.0]
    mol_neut = _make_mol_with_coords("NCCc1ccccc1", coords)
    mol_prot = _make_mol_with_coords("[NH3+]CCc1ccccc1", coords)
    for r_m, p_m in ((mol_neut, mol_prot), (mol_prot, mol_neut)):
        sc_p = evaluate_official_composite(ref_st, r_m, ref_st, p_m, pb_all_pass=True)
        assert sc_p.bisy_rmsd_a < 1.0e-9
        assert abs(sc_p.lddt_pli - 1.0) < 1.0e-9
