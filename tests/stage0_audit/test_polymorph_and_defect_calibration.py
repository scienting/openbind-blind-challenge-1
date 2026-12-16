# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TASK-03 unit tests closing DEF-507 and DEF-509 (polymorph-safe CLASH_SYM_bb & frozen HPD)."""

from __future__ import annotations

import gemmi
import numpy as np
import pytest

from scienting.openbind1.stage0_audit import (
    HardDefectFlags,
    Stage0AuditError,
    evaluate_frozen_native_calibration,
    evaluate_hard_geometric_defects,
    extract_symmetry_wall_backbone_coords,
)


def _make_sym_wall_structure() -> gemmi.Structure:
    """Create a synthetic symmetry mate with backbone at x=10 and sidechain at x=1.45."""
    st = gemmi.Structure()
    model = gemmi.Model(1)
    ch = gemmi.Chain("S")
    res = gemmi.Residue()
    res.name = "ARG"
    res.seqid = gemmi.SeqId("50")
    for aname, el, pos in (
        ("N", "N", (10.0, 0.0, 0.0)),
        ("CA", "C", (10.0, 1.4, 0.0)),
        ("C", "C", (10.0, 2.8, 0.0)),
        ("O", "O", (10.0, 3.8, 0.0)),
        # Flexible surface sidechain sticking out to x = 1.45 A from ligand at origin.
        ("NH1", "N", (1.45, 0.0, 0.0)),
    ):
        at = gemmi.Atom()
        at.name = aname
        at.element = gemmi.Element(el)
        at.pos = gemmi.Position(*pos)
        res.add_atom(at)
    ch.add_residue(res)
    model.add_chain(ch)
    st.add_model(model)
    return st


def test_p43212_polymorph_skipped() -> None:
    """Verify DEF-507: P 43 21 2 polymorph crystals skip P 43 2 2 CLASH_SYM_bb unconditionally."""
    lig = np.array([[10.0, 0.0, 1.25]], dtype=np.float64)  # 1.25 A from P4322 wall backbone.
    bb = extract_symmetry_wall_backbone_coords(_make_sym_wall_structure())
    flags = evaluate_hard_geometric_defects(
        ligand_coords=lig,
        a_nd_pose_indices=frozenset(),
        tyr130_o_coord=None,
        receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
        confirmed_space_group="P 43 21 2",
        sym_wall_backbone_coords=bb,
    )
    assert flags.clash_sym_bb is False


def test_unknown_sg_blind_pose_skipped() -> None:
    """Verify DEF-507: unknown-space-group blind predictions set CLASH_SYM_bb == False."""
    lig = np.array([[10.0, 0.0, 1.25]], dtype=np.float64)
    bb = extract_symmetry_wall_backbone_coords(_make_sym_wall_structure())
    flags = evaluate_hard_geometric_defects(
        ligand_coords=lig,
        a_nd_pose_indices=frozenset(),
        tyr130_o_coord=None,
        receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
        confirmed_space_group=None,
        sym_wall_backbone_coords=bb,
    )
    assert flags.clash_sym_bb is False


def test_p4322_sidechain_flip_ignored() -> None:
    """Verify DEF-507: flexible symmetry-mate sidechain contact (1.45 A) is ignored."""
    lig = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)  # 1.45 A from ARG:NH1, 10 A from backbone.
    bb = extract_symmetry_wall_backbone_coords(_make_sym_wall_structure())
    assert bb.shape == (4, 3)
    flags = evaluate_hard_geometric_defects(
        ligand_coords=lig,
        a_nd_pose_indices=frozenset(),
        tyr130_o_coord=None,
        receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
        confirmed_space_group="P 43 2 2",
        sym_wall_backbone_coords=bb,
    )
    assert flags.clash_sym_bb is False
    assert flags.min_sym_bb_dist_a > 2.8


def test_p4322_backbone_clash_flagged() -> None:
    """Verify confirmed P 43 2 2 crystal ligand < 1.80 A from symmetry-mate backbone is flagged."""
    lig = np.array([[10.0, 0.0, 1.25]], dtype=np.float64)
    bb = extract_symmetry_wall_backbone_coords(_make_sym_wall_structure())
    flags = evaluate_hard_geometric_defects(
        ligand_coords=lig,
        a_nd_pose_indices=frozenset(),
        tyr130_o_coord=None,
        receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
        confirmed_space_group="P 43 2 2",
        sym_wall_backbone_coords=bb,
    )
    assert flags.clash_sym_bb is True
    assert abs(flags.min_sym_bb_dist_a - 1.25) < 1.0e-9


def test_no_posthoc_term_disabling() -> None:
    """Verify DEF-509: 4/154 CLASH_SYM_bb violations fail frozen monotonic calibration cleanly."""
    clean = HardDefectFlags(
        blpr_tyr130=False,
        min_blpr_dist_a=4.5,
        clash_asu=False,
        min_asu_dist_a=3.1,
        clash_sym_bb=False,
        min_sym_bb_dist_a=3.0,
    )
    sym_fail = HardDefectFlags(
        blpr_tyr130=False,
        min_blpr_dist_a=4.5,
        clash_asu=False,
        min_asu_dist_a=3.1,
        clash_sym_bb=True,
        min_sym_bb_dist_a=1.5,
    )
    report = evaluate_frozen_native_calibration([clean] * 150 + [sym_fail] * 4, max_fpr=0.02)
    assert report.n_crystals == 154
    assert report.n_clash_sym_bb_fp == 4
    assert report.n_hpd_geom_fp == 4
    assert report.fpr_hpd_geom > 0.02
    assert report.passed is False


def test_shape_nan_guards_and_non_aa_symwall_filtering_rev007_rev014() -> None:
    """CIVER REV-007/014: reject (1,3) Tyr130 broadcast & NaNs; ignore HOH/ACE in symwall."""
    # REV-007: shape (1, 3) tyr130_o_coord MUST raise Stage0AuditError (never broadcast to 0.0 A).
    with pytest.raises(Stage0AuditError, match=r"\(3,\)"):
        evaluate_hard_geometric_defects(
            ligand_coords=np.array([[10.0, 0.0, 0.0]], dtype=np.float64),
            a_nd_pose_indices=frozenset({0}),
            tyr130_o_coord=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
            receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
            confirmed_space_group=None,
        )

    # REV-007: NaN in receptor_asu_heavy_coords MUST raise Stage0AuditError (never False).
    with pytest.raises(Stage0AuditError, match="Non-finite"):
        evaluate_hard_geometric_defects(
            ligand_coords=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
            a_nd_pose_indices=frozenset(),
            tyr130_o_coord=None,
            receptor_asu_heavy_coords=np.array([[np.nan, 0.0, 0.0]], dtype=np.float64),
            confirmed_space_group=None,
        )

    # REV-014: HOH 'O' and ACE 'C'/'O' close to ligand must NOT be extracted as protein backbone.
    st = _make_sym_wall_structure()
    ch = st[0]["S"]
    for rname, aname, el in (("HOH", "O", "O"), ("ACE", "O", "O"), ("CA", "CA", "Ca")):
        het = gemmi.Residue()
        het.name = rname
        het.seqid = gemmi.SeqId("200")
        at = gemmi.Atom()
        at.name = aname
        at.element = gemmi.Element(el)
        at.pos = gemmi.Position(0.0, 0.0, 1.25)
        het.add_atom(at)
        ch.add_residue(het)

    bb = extract_symmetry_wall_backbone_coords(st)
    assert bb.shape == (4, 3)
    flags = evaluate_hard_geometric_defects(
        ligand_coords=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        a_nd_pose_indices=frozenset(),
        tyr130_o_coord=None,
        receptor_asu_heavy_coords=np.zeros((0, 3), dtype=np.float64),
        confirmed_space_group="P 43 2 2",
        sym_wall_backbone_coords=bb,
    )
    assert flags.clash_sym_bb is False
