# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TASK-02 unit tests closing DEF-502 and DEF-508 (Aut_res invariance and tautomer-safe A_nd)."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from scienting.openbind1.stage0_audit import (
    classify_non_donor_acceptor_atoms,
    evaluate_hard_geometric_defects,
    map_a_nd_to_pose_indices,
    resonance_invariant_rmsd,
)


def _embed_heavy(smiles: str) -> tuple[Chem.Mol, np.ndarray]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 20250630
    assert AllChem.EmbedMolecule(mol, params) == 0
    mol_h = Chem.RemoveAllHs(mol)
    conf = mol_h.GetConformer()
    pts = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol_h.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    return mol_h, pts


def test_nitro_sulfinate_serial_invariance() -> None:
    """Verify DEF-502(1): nitro and sulfinate oxygens are excluded from A_nd with 0 serial flips."""
    for smi in ("O=[N+]([O-])c1ccc(C(=O)N)cc1", "O=S([O-])c1ccccc1"):
        canon_mol, a_nd = classify_non_donor_acceptor_atoms(smi)
        # Verify resonance-equivalent nitro / sulfinate oxygens are NOT in A_nd.
        for pat_str in ("[N+](=O)[O-]", "S(=O)[O-]"):
            pat = Chem.MolFromSmarts(pat_str)
            for match in canon_mol.GetSubstructMatches(pat):
                for atom_idx in match:
                    if canon_mol.GetAtomWithIdx(atom_idx).GetAtomicNum() == 8:
                        assert atom_idx not in a_nd

        pose_mol, pts = _embed_heavy(smi)
        # Swap the two oxygen serial indices in a renumbered pose copy.
        oxy_idxs = [
            a.GetIdx() for a in pose_mol.GetAtoms() if a.GetAtomicNum() == 8 and a.GetDegree() == 1
        ]
        assert len(oxy_idxs) >= 2
        order = list(range(pose_mol.GetNumAtoms()))
        order[oxy_idxs[0]], order[oxy_idxs[1]] = order[oxy_idxs[1]], order[oxy_idxs[0]]
        pose_swapped = Chem.RenumberAtoms(pose_mol, order)
        pts_swapped = pts[order]

        # Place Tyr130:O 2.70 A from the first terminal oxygen (far from any amide O).
        tyr_o = pts[oxy_idxs[0]] + np.array([2.70, 0.0, 0.0], dtype=np.float64)
        a_nd_1 = map_a_nd_to_pose_indices(canon_mol, a_nd, pose_mol)
        a_nd_2 = map_a_nd_to_pose_indices(canon_mol, a_nd, pose_swapped)
        f1 = evaluate_hard_geometric_defects(
            ligand_coords=pts,
            a_nd_pose_indices=a_nd_1,
            tyr130_o_coord=tyr_o,
            receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
            confirmed_space_group=None,
        )
        f2 = evaluate_hard_geometric_defects(
            ligand_coords=pts_swapped,
            a_nd_pose_indices=a_nd_2,
            tyr130_o_coord=tyr_o,
            receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
            confirmed_space_group=None,
        )
        assert f1.blpr_tyr130 == f2.blpr_tyr130
        assert f1.blpr_tyr130 is False


def test_benzamidine_kekule_zero_rmsd() -> None:
    """Verify DEF-502(2): swapping Kekule =[NH2+]/-NH2 on benzamidine gives exact RMSD == 0.0."""
    mol_a, pts_a = _embed_heavy("c1ccccc1C(=[NH2+])N")
    n_idxs = [a.GetIdx() for a in mol_a.GetAtoms() if a.GetAtomicNum() == 7]
    assert len(n_idxs) == 2

    # Build a second conformer whose identical 3D coords have the two amidinium N labels swapped.
    order = list(range(mol_a.GetNumAtoms()))
    order[n_idxs[0]], order[n_idxs[1]] = order[n_idxs[1]], order[n_idxs[0]]
    pts_b = pts_a[order]

    rmsd = resonance_invariant_rmsd(pts_a, pts_b, mol_a, mol_a)
    assert rmsd == 0.0


def test_2pyridone_4hydroxycoumarin_excluded() -> None:
    """Verify DEF-508: tautomeric lactam/enol carbonyls are excluded from A_nd (BLPR==0)."""
    for smi in ("O=c1cccc[nH]1", "O=c1cc(O)c2ccccc2o1", "O=C1CC(=O)NC(=O)N1"):
        canon_mol, a_nd = classify_non_donor_acceptor_atoms(smi)
        # Every carbonyl oxygen in these tautomeric motifs must be excluded from A_nd.
        for atom in canon_mol.GetAtoms():
            if atom.GetAtomicNum() == 8 and atom.GetDegree() == 1:
                assert atom.GetIdx() not in a_nd

        pose_mol, pts = _embed_heavy(smi)
        oxy_idx = next(
            a.GetIdx() for a in pose_mol.GetAtoms() if a.GetAtomicNum() == 8 and a.GetDegree() == 1
        )
        tyr_o = pts[oxy_idx] + np.array([2.65, 0.0, 0.0], dtype=np.float64)
        mapped = map_a_nd_to_pose_indices(canon_mol, a_nd, pose_mol)
        flags = evaluate_hard_geometric_defects(
            ligand_coords=pts,
            a_nd_pose_indices=mapped,
            tyr130_o_coord=tyr_o,
            receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
            confirmed_space_group=None,
        )
        assert flags.blpr_tyr130 is False


def test_aryl_nitrile_diaryl_ether_included() -> None:
    """Verify non-tautomeric aryl nitriles and diaryl ethers remain admitted in A_nd (BLPR == 1)."""
    for smi, target_z in (("N#Cc1ccccc1", 7), ("c1ccc(Oc2ccccc2)cc1", 8)):
        canon_mol, a_nd = classify_non_donor_acceptor_atoms(smi)
        target_idxs = [a.GetIdx() for a in canon_mol.GetAtoms() if a.GetAtomicNum() == target_z]
        assert target_idxs and set(target_idxs).issubset(a_nd)

        pose_mol, pts = _embed_heavy(smi)
        mapped = map_a_nd_to_pose_indices(canon_mol, a_nd, pose_mol)
        assert len(mapped) >= 1
        anchor_idx = next(iter(mapped))
        tyr_o = pts[anchor_idx] + np.array([2.65, 0.0, 0.0], dtype=np.float64)
        flags = evaluate_hard_geometric_defects(
            ligand_coords=pts,
            a_nd_pose_indices=mapped,
            tyr130_o_coord=tyr_o,
            receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
            confirmed_space_group=None,
        )
        assert flags.blpr_tyr130 is True
        assert abs(flags.min_blpr_dist_a - 2.65) < 1.0e-9


def test_aminomethyl_benzonitrile_and_chemical_smarts_rev004_rev016() -> None:
    """CIVER REV-004/016: skeleton collapse fixed; ester/pyrimidine in A_nd; amide N/acid out."""
    # REV-004: -C#N and -CH2-NH2 share single-bond connectivity; nitrile N MUST remain in A_nd.
    canon_mol, a_nd = classify_non_donor_acceptor_atoms("N#Cc1ccc(CN)cc1")
    nitrile_n = canon_mol.GetSubstructMatch(Chem.MolFromSmarts("[NX1]#[CX2]"))[0]
    assert nitrile_n in a_nd

    # REV-004: aldehyde carbonyl O in O=Cc1ccc(CO)cc1 MUST remain in A_nd.
    ald_mol, ald_and = classify_non_donor_acceptor_atoms("O=Cc1ccc(CO)cc1")
    ald_o = ald_mol.GetSubstructMatch(Chem.MolFromSmarts("[OX1]=[CX3H1]"))[0]
    assert ald_o in ald_and

    # REV-016: ester carbonyl O and pyrimidine sp2 N admitted; planar tertiary amide N & acid out.
    ester_mol, ester_and = classify_non_donor_acceptor_atoms("COC(=O)c1ccccc1")
    ester_co = ester_mol.GetSubstructMatch(Chem.MolFromSmarts("[OX1]=[CX3]O[#6]"))[0]
    assert ester_co in ester_and

    pyr_mol, pyr_and = classify_non_donor_acceptor_atoms("c1cncnc1")
    pyr_ns = {a.GetIdx() for a in pyr_mol.GetAtoms() if a.GetAtomicNum() == 7}
    assert pyr_ns.issubset(pyr_and)

    amide_mol, amide_and = classify_non_donor_acceptor_atoms("CN(C)C(=O)c1ccccc1")
    amide_n = amide_mol.GetSubstructMatch(Chem.MolFromSmarts("[NX3;H0][CX3](=O)"))[0]
    assert amide_n not in amide_and

    acid_mol, acid_and = classify_non_donor_acceptor_atoms("O=C(O)c1ccccc1")
    acid_os = {a.GetIdx() for a in acid_mol.GetAtoms() if a.GetAtomicNum() == 8}
    assert acid_os.isdisjoint(acid_and)

    # REV-016: cyclic amidine tautomer resonance match (7H2H_A1AJ4) gives exact 0.0 A RMSD.
    cyc_a, pts_cyc = _embed_heavy("N#CCC1=N[C@H]2CCCC[C@H]2N1")
    cyc_b = Chem.RemoveAllHs(Chem.MolFromSmiles("N#CCC1=N[C@H]2CCCC[C@H]2N1"))
    assert resonance_invariant_rmsd(pts_cyc, pts_cyc, cyc_a, cyc_b) == 0.0
