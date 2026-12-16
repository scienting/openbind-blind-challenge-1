# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TASK-04 unit tests closing DEF-506 (local clearance, pocket anchor, cross-family floor)."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from scienting.openbind1.stage0_audit import (
    CandidatePoseRecord,
    HardDefectFlags,
    enumerate_resonance_automorphisms,
    select_consensus_repair,
)


def _coords_tuple(arr: np.ndarray) -> tuple[tuple[float, float, float], ...]:
    return tuple((float(r[0]), float(r[1]), float(r[2])) for r in arr)


def _build_16atom_fixture() -> tuple[
    Chem.Mol, CandidatePoseRecord, list[CandidatePoseRecord], frozenset[int]
]:
    """Build exact DEF-506 16-heavy-atom local tail-repair vs exterior c_junk fixture."""
    mol = Chem.RemoveAllHs(Chem.MolFromSmiles("CCCCCCCCCCCCCCCC"))
    s10_arr = np.zeros((16, 3), dtype=np.float64)
    s10_arr[:, 0] = np.arange(16, dtype=np.float64) * 1.4
    tail_idxs = frozenset({12, 13, 14, 15})
    pocket_res = frozenset({("B", r) for r in (51, 75, 129, 130, 131, 132, 135, 150, 151, 161)})

    s10 = CandidatePoseRecord(
        candidate_id="s10",
        family="P1",
        ligand_coords=_coords_tuple(s10_arr),
        defects=HardDefectFlags(
            blpr_tyr130=True,
            min_blpr_dist_a=2.70,
            clash_asu=False,
            min_asu_dist_a=3.10,
            clash_sym_bb=False,
            min_sym_bb_dist_a=float("inf"),
            pb_all_pass=True,
        ),
        pocket_contact_count=18,
        contact_residues=pocket_res,
        pocket_ca_rmsd_to_7h2o_a=0.30,
        schema_remap_ok=True,
    )

    # 18 cross-family consensus tail repairs: core moves 0.25 A, 4-atom tail moves 2.00 A
    # -> whole-ligand RMSD = sqrt((12*0.25^2 + 4*2.0^2)/16) = 1.023 A (<= 1.50 A!).
    repair_arr = s10_arr.copy()
    repair_arr[:12, 1] += 0.25
    repair_arr[12:, 1] += 2.00

    pool: list[CandidatePoseRecord] = []
    for i in range(9):
        for fam in ("P1", "P2"):
            pool.append(
                CandidatePoseRecord(
                    candidate_id=f"{fam}_repair_{i:02d}",
                    family=fam,
                    ligand_coords=_coords_tuple(repair_arr),
                    defects=HardDefectFlags(
                        blpr_tyr130=False,
                        min_blpr_dist_a=3.60,
                        clash_asu=False,
                        min_asu_dist_a=3.20,
                        clash_sym_bb=False,
                        min_sym_bb_dist_a=float("inf"),
                        pb_all_pass=True,
                    ),
                    pocket_contact_count=18,
                    contact_residues=pocket_res,
                    pocket_ca_rmsd_to_7h2o_a=0.25 + 0.01 * i,
                    schema_remap_ok=True,
                )
            )

    # 1 exterior singleton outlier c_junk shifted 9.5 A outside active site.
    junk_arr = s10_arr.copy()
    junk_arr[:, 2] += 9.5
    c_junk = CandidatePoseRecord(
        candidate_id="c_junk_exterior",
        family="P1",
        ligand_coords=_coords_tuple(junk_arr),
        defects=HardDefectFlags(
            blpr_tyr130=False,
            min_blpr_dist_a=11.20,
            clash_asu=False,
            min_asu_dist_a=3.10,
            clash_sym_bb=False,
            min_sym_bb_dist_a=float("inf"),
            pb_all_pass=True,
        ),
        pocket_contact_count=2,
        contact_residues=frozenset({("B", 20)}),
        pocket_ca_rmsd_to_7h2o_a=0.20,
        schema_remap_ok=True,
    )
    pool.append(c_junk)
    return mol, s10, pool, tail_idxs


def test_16atom_local_tail_repair_selected() -> None:
    """Verify DEF-506: local tail repair (1.023 A whole-ligand) is selected over c_junk."""
    mol, s10, pool, tail_idxs = _build_16atom_fixture()
    dec = select_consensus_repair(
        target_id="blind_001",
        s10_pose=s10,
        pool_candidates=pool,
        ligand_mol=mol,
        defect_atom_indices=tail_idxs,
    )
    assert dec is not None
    assert "repair" in dec.selected_candidate_id
    assert dec.n_p1_adm == 9 and dec.n_p2_adm == 9
    assert dec.local_defect_shift_a >= 1.99
    assert dec.residue_jaccard == 1.0


def test_exterior_singleton_cjunk_rejected() -> None:
    """Verify DEF-506: exterior singleton c_junk alone cannot win selection."""
    mol, s10, pool, tail_idxs = _build_16atom_fixture()
    only_junk = [c for c in pool if c.candidate_id == "c_junk_exterior"]
    dec = select_consensus_repair(
        target_id="blind_001",
        s10_pose=s10,
        pool_candidates=only_junk,
        ligand_mol=mol,
        defect_atom_indices=tail_idxs,
    )
    assert dec is None


def test_cross_family_floor_enforced() -> None:
    """Verify DEF-506: single-family-only consensus (P1=9, P2=0) is rejected."""
    mol, s10, pool, tail_idxs = _build_16atom_fixture()
    only_p1 = [c for c in pool if c.family == "P1" and "repair" in c.candidate_id]
    dec = select_consensus_repair(
        target_id="blind_001",
        s10_pose=s10,
        pool_candidates=only_p1,
        ligand_mol=mol,
        defect_atom_indices=tail_idxs,
    )
    assert dec is None


def test_symmetric_bisnitrile_swapped_indices_rejected_rev010() -> None:
    """CIVER REV-010: 0.0 A symmetry-permuted bis-nitrile yields 0.0 A local_shift -> rejected."""
    mol_h = Chem.AddHs(Chem.MolFromSmiles("N#Cc1ccc(C#N)cc1"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 20250630
    assert AllChem.EmbedMolecule(mol_h, params) == 0
    mol = Chem.RemoveAllHs(mol_h)
    conf = mol.GetConformer()
    pts = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    perms = enumerate_resonance_automorphisms(mol, mol)
    n_idxs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7]
    assert len(n_idxs) == 2
    swap_perm = next(p for p in perms if p[n_idxs[0]] == n_idxs[1])
    pts_swapped = pts[list(swap_perm)]

    pocket_res = frozenset({("B", r) for r in (51, 75, 129, 130, 131, 132, 135, 150, 151, 161)})
    s10 = CandidatePoseRecord(
        candidate_id="s10",
        family="P1",
        ligand_coords=_coords_tuple(pts),
        defects=HardDefectFlags(
            blpr_tyr130=True,
            min_blpr_dist_a=2.70,
            clash_asu=False,
            min_asu_dist_a=3.10,
            clash_sym_bb=False,
            min_sym_bb_dist_a=float("inf"),
            pb_all_pass=True,
        ),
        pocket_contact_count=18,
        contact_residues=pocket_res,
        pocket_ca_rmsd_to_7h2o_a=0.30,
        schema_remap_ok=True,
    )
    pool = [
        CandidatePoseRecord(
            candidate_id=f"{fam}_sym_{i}",
            family=fam,
            ligand_coords=_coords_tuple(pts_swapped),
            defects=HardDefectFlags(
                blpr_tyr130=False,
                min_blpr_dist_a=3.35,
                clash_asu=False,
                min_asu_dist_a=3.20,
                clash_sym_bb=False,
                min_sym_bb_dist_a=float("inf"),
                pb_all_pass=True,
            ),
            pocket_contact_count=18,
            contact_residues=pocket_res,
            pocket_ca_rmsd_to_7h2o_a=0.25,
            schema_remap_ok=True,
        )
        for i in range(3)
        for fam in ("P1", "P2")
    ]
    dec = select_consensus_repair(
        target_id="blind_sym",
        s10_pose=s10,
        pool_candidates=pool,
        ligand_mol=mol,
        defect_atom_indices=frozenset({n_idxs[0]}),
    )
    assert dec is None
