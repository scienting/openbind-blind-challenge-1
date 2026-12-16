# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TASK-06 unit tests closing DEF-505 and DEF-510 (100% U_276 streaming MCS & determinism)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from rdkit import Chem

from scienting.openbind1.stage0_audit import (
    BudgetExceededError,
    compute_deterministic_mcs_coverage,
    plan_streaming_extraction_and_pb_budget,
)


def test_all_276_unlocked_mcs_coverage() -> None:
    """Verify DEF-505: S10-first MCS screens 100% of U_276 and captures 20 injected Tier-1 flips."""
    unlocked_s10: dict[str, tuple[float, float, bool]] = {}
    for i in range(276):
        tid = f"blind_{i:03d}"
        if i < 20:
            # 20 non-flagged, non-soaked HPD_pred==0 Tier-1 MCS scaffold flips.
            unlocked_s10[tid] = (0.85, 3.80, False)
        else:
            unlocked_s10[tid] = (0.85, 0.90, False)

    plan = plan_streaming_extraction_and_pb_budget(
        unlocked_s10_mcs_rmsd=unlocked_s10,
        f_flag=frozenset({f"blind_{i:03d}" for i in range(200, 212)}),  # 12 flagged targets
        unseen17_targets=frozenset({f"unseen_{i:02d}" for i in range(17)}),
        d_soak_targets=frozenset({f"blind_{i:03d}" for i in range(100, 120)}),  # 20 drifted soaked
    )
    assert plan.n_unlocked_mcs_screened == 276
    assert len(plan.m_flip_targets) == 20
    assert plan.m_flip_targets.issubset(plan.extraction_targets)
    assert plan.within_budget is True


def test_p1_vs_p24_bit_determinism() -> None:
    """Verify DEF-510: zero-timeout deterministic MCS produces 0 bit mismatches across threads."""
    pairs = [
        (
            "O=C(Nc1ccc2c(c1)CNC2)c1cccc2cn[nH]c12",
            "O=C(Nc1ccc2c(c1)CNC2)c1cc(Cl)cc2cc[nH]c12",
        ),
        (
            "Cc1ccc(C(=O)Nc2ccc3c(c2)CNC3)c2[nH]ccc12",
            "Cn1ccc2cccc(C(=O)Nc3ccc4c(c3)CNC4)c21",
        ),
        (
            "c1ccc2[nH]c(C3CCNCC3)nc2c1",
            "Fc1ccc2[nH]c(C3CCNCC3)nc2c1",
        ),
    ]
    mols = [(Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)) for a, b in pairs]

    seq_out = [compute_deterministic_mcs_coverage(qa, tb) for qa, tb in mols]
    with ThreadPoolExecutor(max_workers=8) as ex:
        par_out = list(ex.map(lambda p: compute_deterministic_mcs_coverage(p[0], p[1]), mols))

    assert seq_out == par_out
    assert all(n > 0 and 0.0 < cov <= 1.0 for n, cov, _ in seq_out)


def test_budget_pb_under_1700_and_scratch_under_500mb() -> None:
    """Verify DEF-505: realistic Stage-0 plan stays <=1,700 PB & <=0.50 GB; overloads fail fast."""
    unlocked = {f"blind_{i:03d}": (0.80, 3.10 if i < 25 else 0.70, False) for i in range(276)}
    ok_plan = plan_streaming_extraction_and_pb_budget(
        unlocked_s10_mcs_rmsd=unlocked,
        f_flag=frozenset({f"blind_{i:03d}" for i in range(250, 276)}),  # 26 flagged
        unseen17_targets=frozenset({f"unseen_{i:02d}" for i in range(17)}),
        d_soak_targets=frozenset({f"blind_{i:03d}" for i in range(100, 125)}),  # 25 drifted
    )
    assert ok_plan.estimated_pb_evals <= 1700
    assert ok_plan.estimated_scratch_gb <= 0.50

    # Uncapped 276-target PB explosion MUST raise BudgetExceededError (fail closed).
    with pytest.raises(BudgetExceededError):
        plan_streaming_extraction_and_pb_budget(
            unlocked_s10_mcs_rmsd=unlocked,
            f_flag=frozenset(unlocked.keys()),
            unseen17_targets=frozenset({f"unseen_{i:02d}" for i in range(17)}),
            d_soak_targets=frozenset(),
        )


def test_macrocycle_rascal_single_connected_fragment_rev011() -> None:
    """CIVER REV-011: >45-atom macrocycle RascalMCES fallback returns connected SMARTS (no '.')."""
    q_mol = Chem.MolFromSmiles("c1ccccc1OCC(=O)NCCc2ccccn2")
    # 7ZTM_JVU (58 heavy atoms > EXACT_FMCS_MAX_HEAVY_ATOMS=45 -> triggers rdRascalMCES branch).
    macro_smi = (
        "N=C(N)N[C@@H]1CCCCNC(=O)[C@H](CCCCN)NC(=O)[C@H](Cc2ccc3ccccc3c2)"
        "NC(=O)Cc2cccc(c2)CNC(=O)[C@@H](CC2CCCCC2)NC1=O"
    )
    t_mol = Chem.MolFromSmiles(macro_smi)
    assert t_mol.GetNumHeavyAtoms() > 45

    n_atoms, cov, smarts = compute_deterministic_mcs_coverage(q_mol, t_mol)
    assert "." not in smarts
    assert 0.0 <= cov <= 1.0
    with ThreadPoolExecutor(max_workers=4) as ex:
        par = list(ex.map(lambda _: compute_deterministic_mcs_coverage(q_mol, t_mol), range(4)))
    assert all(r == (n_atoms, cov, smarts) for r in par)
