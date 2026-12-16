# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Falsifiable Go/No-Go tests for Track-1 cQM-IntCycle physics & pH 4.8 protonation hardening."""

from __future__ import annotations

import ast
import csv
import importlib.util
import math
import re
import stat
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pytest
from rdkit import Chem

import scienting.openbind1.physics.cqm_cycle as cqm_cycle_mod
import scienting.openbind1.physics.xtb_cutout as xtb_cutout_mod
from scienting.openbind1.physics.amber_prep import (
    _write_tleap_input_pdb,
    prepare_receptor_amber_ph48,
)
from scienting.openbind1.physics.cqm_cycle import (
    ApoCacheKey,
    _compute_baseline_pocket_sp_eh,
    evaluate_cqm_interaction_cycle,
    make_apo_pocket_cache_key,
)
from scienting.openbind1.physics.cqm_obc2 import (
    build_cqm_relax_input_text,
    compute_v2_env_obc2_correction_kcal,
)
from scienting.openbind1.physics.types import (
    AmberPrmtopData,
    PocketCutout,
    ReceptorMicrostate,
    ReceptorPrepError,
)
from scienting.openbind1.physics.xtb_cutout import (
    build_pocket_cutout,
    redistribute_boundary_charges_intra_residue,
)
from scienting.openbind1.physics.xtb_runner import write_xtb_embedding_files
from scienting.openbind1.prep.protonation import (
    _CHEMOTYPE_SMARTS,
    _build_water_lone_pair_vectors,
    flag_special_chemotypes,
    optimize_water_hydrogens,
    protonate_ligand_ph48,
    write_clean_pdbqt_from_amber,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_7H1T_PDB = REPO_ROOT / "data/holo_library/receptors_154/7H1T.pdb"
TRACKED_7I9N_PDB = REPO_ROOT / "data/holo_library/receptors_154/7I9N.pdb"
TRACKED_7H2O_SOAK_PDB = REPO_ROOT / "data/holo_library/receptors_soak_ph48/7H2O.pdb"
TRACKED_M4_CSV = REPO_ROOT / "data/triage/ligand_prep_telemetry.csv"
PREPARE_PROTOMERS_SCRIPT = REPO_ROOT / "scripts/prepare_protomers.py"
BUILD_SOAK_SHELLS_SCRIPT = REPO_ROOT / "scripts/build_soak_shells.py"


def _minimal_pocket(*, with_mm: bool = False) -> PocketCutout:
    full_xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [1.5, 1.5, 1.5],
            [12.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    full_q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    full_r = np.array([1.70, 1.55, 1.50, 1.70, 1.50, 1.70], dtype=np.float64)
    full_s = np.array([0.72, 0.79, 0.85, 0.72, 0.85, 0.72], dtype=np.float64)
    mm_xyz = full_xyz[5:6].copy() if with_mm else np.zeros((0, 3), dtype=np.float64)
    mm_q = full_q[5:6].copy() if with_mm else np.zeros((0,), dtype=np.float64)
    return PocketCutout(
        label="test_v2",
        receptor_key="7H1T",
        dg_rec0_prior_kcal=0.0,
        numbers=(6, 7, 8, 6, 8),
        coords_ang=full_xyz[:5].copy(),
        charge=0,
        n_electrons=36,
        fixed_pocket_1idx=(1, 2, 3, 4),
        tethered_sidechain_heavy_1idx=(5,),
        tethered_water_o_1idx=(),
        anchor_fixed_1idx=(1, 2, 3, 4),
        mm_xyz_ang=mm_xyz,
        mm_charges_unscreened_e=mm_q,
        cutout_to_full_amber_idx={i: i for i in range(5)},
        full_amber_coords_ang=full_xyz,
        full_amber_charges_e=full_q,
        full_amber_radii_ang=full_r,
        full_amber_screens=full_s,
    )


def _write_synthetic_3res_receptor(tmp_path: Path) -> ReceptorMicrostate:
    """Build a 3-residue synthetic Amber receptor at 4 A, 12 A, and 25 A from the origin."""
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch = gemmi.Chain("B")
    res_specs = [
        # (seqid, resname, x_offset, charges for [N, CA, C, O, H])
        (50, "GLY", 4.0, [-0.40, 0.10, 0.60, -0.50, 0.20]),
        (51, "ASP", 12.0, [-0.40, 0.10, 0.30, -1.20, 0.20]),
        (52, "ASP", 25.0, [-0.40, 0.10, 0.30, -1.20, 0.20]),
    ]
    all_q: list[float] = []
    all_z: list[int] = []
    res_map: dict[int, tuple[str, int, str]] = {}
    atom_offsets = [
        ("N", "N", 7, (0.0, 0.0, 0.0)),
        ("CA", "C", 6, (1.45, 0.0, 0.0)),
        ("C", "C", 6, (2.20, 1.30, 0.0)),
        ("O", "O", 8, (1.70, 2.40, 0.0)),
        ("H", "H", 1, (-0.50, 0.85, 0.0)),
    ]
    for aseq, (seqid, rname, x0, qs) in enumerate(res_specs, start=1):
        res_map[aseq] = ("B", seqid, rname)
        r = gemmi.Residue()
        r.name = rname
        r.seqid = gemmi.SeqId(seqid, " ")
        r.entity_type = gemmi.EntityType.Polymer
        for (aname, el, z, (dx, dy, dz)), q in zip(atom_offsets, qs, strict=True):
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(el)
            a.pos = gemmi.Position(x0 + dx, dy, dz)
            a.occ = 1.0
            a.b_iso = 20.0
            r.add_atom(a)
            all_q.append(q)
            all_z.append(z)
        ch.add_residue(r)
    model.add_chain(ch)
    st.add_model(model)
    amb_pdb = tmp_path / "synth_amber.pdb"
    amb_pdb.write_text(st.make_pdb_string(), encoding="utf-8")
    n = len(all_q)
    dummy_prm = tmp_path / "dummy.prmtop"
    prmtop = AmberPrmtopData(
        prmtop_path=dummy_prm,
        atom_names=tuple(an for _ in res_specs for an, *_ in atom_offsets),
        atomic_numbers=tuple(all_z),
        charges_e=np.asarray(all_q, dtype=np.float64),
        radii_ang=np.full(n, 1.70, dtype=np.float64),
        screens=np.full(n, 0.72, dtype=np.float64),
        total_charge_e=float(sum(all_q)),
    )
    return ReceptorMicrostate(
        pdb_id="SYN1",
        state_key="SYN1_major",
        rotamer_label="major",
        tyr161_chi1_deg=-60.0,
        dg_rec0_prior_kcal=0.0,
        clean_pdb_path=amb_pdb,
        amber_pdb_path=amb_pdb,
        prmtop_path=dummy_prm,
        amber_res_map=res_map,
        n_clean_heavy_atoms=12,
        n_amber_all_atoms=n,
        prmtop_data=prmtop,
    )


def test_amber_prep_preserves_hip47_hip51_and_guards_post_tleap_drop(tmp_path: Path) -> None:
    """P0 fix: amber_prep preserves B:HIP47 and catalytic B:HIP51 with zero -2 residue shift."""
    for pdb_id, pdb_path in (("7H1T", TRACKED_7H1T_PDB), ("7I9N", TRACKED_7I9N_PDB)):
        st = gemmi.read_structure(str(pdb_path))
        st.setup_entities()
        st.remove_alternative_conformations()
        out_in = tmp_path / f"{pdb_id}_tleap_in.pdb"
        res_map = _write_tleap_input_pdb(st, out_in, pdb_id=pdb_id)

        assert len(res_map) == 195
        assert res_map[71] == ("B", 47, "HIP")
        assert res_map[75] == ("B", 51, "HIP")
        assert res_map[153] == ("B", 129, "ASP")

        text = out_in.read_text(encoding="utf-8")
        assert not any(ln.startswith("HETATM") for ln in text.splitlines())

        st_reloaded = gemmi.read_pdb_string(text)
        written = [
            (ch.name, int(r.seqid.num or -1), r.name.strip().upper())
            for ch in st_reloaded[0]
            for r in ch
        ]
        assert len(written) == 195
        assert written[70] == ("B", 47, "HIP")
        assert written[74] == ("B", 51, "HIP")
        assert written[152] == ("B", 129, "ASP")

    # Post-tleap mismatch guard: a fake tleap that drops B:HIP47/51 MUST raise ReceptorPrepError.
    fake_tleap = tmp_path / "fake_tleap.sh"
    fake_tleap.write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        "grep -v ' HIP ' 7H1T_tleap_in.pdb > 7H1T_pH48_amber.pdb\n"
        "touch 7H1T_pH48.prmtop 7H1T_pH48.inpcrd\n",
        encoding="utf-8",
    )
    fake_tleap.chmod(fake_tleap.stat().st_mode | stat.S_IXUSR)
    with pytest.raises(ReceptorPrepError, match="residue mismatch"):
        prepare_receptor_amber_ph48(
            "7H1T", TRACKED_7H1T_PDB, tmp_path / "run_bad_tleap", tleap_bin=fake_tleap
        )


def test_xtb_cutout_v2_boundary_charge_conservation_and_docstring(tmp_path: Path) -> None:
    """xtb_cutout documents single-atom H caps and conserves outer-ASU + intra-residue charge."""
    doc = xtb_cutout_mod.__doc__ or ""
    assert "1.01" in doc and "1.09" in doc
    assert "NOT ACE/NME" in doc

    # 1. Intra-residue redistribution + empty-shell orphan fallback
    cap_pts = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    coords = np.array(
        [
            # Res 1: 2 dropped (<2.20 A), 2 kept (1 heavy C, 1 H)
            [1.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.5, 0.0, 0.0],
            # Res 2: untouched far residue
            [10.0, 0.0, 0.0],
            # Res 3: ALL atoms < 2.20 A (empty surviving shell; dq = +0.25)
            [0.8, 0.5, 0.0],
            [1.2, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    charges = np.array([-0.20, -0.15, 0.40, -0.05, -1.00, 0.15, 0.10], dtype=np.float64)
    zs = [6, 8, 6, 1, 8, 6, 1]
    rkeys = [("ASU", 1), ("ASU", 1), ("ASU", 1), ("ASU", 1), ("ASU", 2), ("ASU", 3), ("ASU", 3)]

    out_xyz, out_q, out_z = redistribute_boundary_charges_intra_residue(
        coords, charges, zs, rkeys, cap_pts, cap_cutoff_ang=2.20
    )
    assert len(out_q) == 3
    assert float(np.min(np.linalg.norm(out_xyz - cap_pts[0], axis=1))) >= 2.20
    assert math.isclose(float(np.sum(out_q)), float(np.sum(charges)), abs_tol=1e-12)
    # Res 1 heavy atom (idx 0 in out_q) got Res 1's dq=-0.35 + Res 3's orphan +0.25 within 4.5 A
    assert math.isclose(float(out_q[0]), 0.40 - 0.35 + 0.25, abs_tol=1e-12)
    # Res 1 H atom (idx 1) and far Res 2 (idx 2) were NOT perturbed
    assert math.isclose(float(out_q[1]), -0.05, abs_tol=1e-12)
    assert math.isclose(float(out_q[2]), -1.00, abs_tol=1e-12)
    assert out_z == (6, 1, 8)

    # 2. All-dropped with non-zero charge MUST fail loudly instead of leaking charge silently
    with pytest.raises(ValueError, match="zero surviving outer MM atoms"):
        redistribute_boundary_charges_intra_residue(
            np.array([[0.5, 0.0, 0.0]], dtype=np.float64),
            np.array([0.42], dtype=np.float64),
            [6],
            [("ASU", 9)],
            cap_pts,
        )

    # 3. Complete outer ASU retention in build_pocket_cutout(..., v2_boundary=True)
    rec = _write_synthetic_3res_receptor(tmp_path)
    query_xyz = np.array([[4.0, 0.0, 0.0]], dtype=np.float64)
    cut_v1 = build_pocket_cutout(
        rec,
        query_xyz,
        forced_residue_ids=frozenset({("B", 50)}),
        water_coords=(),
        v2_boundary=False,
    )
    cut_v2 = build_pocket_cutout(
        rec,
        query_xyz,
        forced_residue_ids=frozenset({("B", 50)}),
        water_coords=(),
        v2_boundary=True,
    )
    # v1 slices ASU at 14.0 A (dropping B:52) AND atom-slices sym mate B:50 (1 H atom, +0.2 e)
    assert len(cut_v1.mm_charges_unscreened_e) == 6
    assert math.isclose(float(np.sum(cut_v1.mm_charges_unscreened_e)), -0.8, abs_tol=1e-6)
    # v2 retains complete outer ASU (B:51 + B:52 = 10 atoms, -2.0 e) AND whole-residue sym mate
    # (B:50 = 5 atoms, 0.0 e) -> exact integer total charge -2.000000 e!
    assert len(cut_v2.mm_charges_unscreened_e) == 15
    assert math.isclose(float(np.sum(cut_v2.mm_charges_unscreened_e)), -2.0, abs_tol=1e-12)


def test_xtb_embedding_files_5col_elements_and_compat(tmp_path: Path) -> None:
    """write_xtb_embedding_files preserves 4-col callers and emits 5-col element symbols."""
    xyz = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float64)
    q = np.array([0.4, -0.6, 0.2], dtype=np.float64)

    d4 = tmp_path / "pc4"
    d4.mkdir()
    blk4 = write_xtb_embedding_files(d4, xyz, q, eps_emb=4.0)
    assert "input=pcharge" in blk4
    lines4 = (d4 / "pcharge").read_text(encoding="utf-8").splitlines()
    assert lines4[0] == "3"
    assert all(len(ln.split()) == 4 for ln in lines4[1:])

    d5 = tmp_path / "pc5_z"
    d5.mkdir()
    write_xtb_embedding_files(d5, xyz, q, eps_emb=2.0, mm_atomic_numbers=[6, 8, 16])
    lines5 = (d5 / "pcharge").read_text(encoding="utf-8").splitlines()
    assert [ln.split()[4] for ln in lines5[1:]] == ["C", "O", "S"]
    assert math.isclose(float(lines5[1].split()[0]), 0.2, abs_tol=1e-6)

    d5e = tmp_path / "pc5_el"
    d5e.mkdir()
    write_xtb_embedding_files(d5e, xyz, q, eps_emb=2.0, mm_elements=["N", "H", "C"])
    assert [
        ln.split()[4] for ln in (d5e / "pcharge").read_text(encoding="utf-8").splitlines()[1:]
    ] == ["N", "H", "C"]

    with pytest.raises(ValueError, match="not both"):
        write_xtb_embedding_files(d5, xyz, q, 2.0, mm_atomic_numbers=[6, 8, 16], mm_elements=["C"])
    with pytest.raises(ValueError, match="mm_atomic_numbers length"):
        write_xtb_embedding_files(d5, xyz, q, 2.0, mm_atomic_numbers=[6, 8])


def test_cqm_obc2_v2_physics_constrain_prefactor_and_obc2_cancellation() -> None:
    """v2_physics halves $constrain fc_au cleanly and screens long-range OBC2 without blow-up."""
    pocket = _minimal_pocket()
    fc_pat = re.compile(r"force constant=([0-9.]+)")
    for mcs in ([0, 2], []):
        txt_v1 = build_cqm_relax_input_text(
            pocket, n_lig_atoms=4, mcs_lig_0idx=mcs, v2_physics=False
        )
        txt_v2 = build_cqm_relax_input_text(
            pocket, n_lig_atoms=4, mcs_lig_0idx=mcs, v2_physics=True
        )
        fcs_v1 = [float(m) for m in fc_pat.findall(txt_v1)]
        fcs_v2 = [float(m) for m in fc_pat.findall(txt_v2)]
        assert len(fcs_v1) >= 1 and len(fcs_v1) == len(fcs_v2)
        for v1, v2 in zip(fcs_v1, fcs_v2, strict=True):
            assert math.isclose(v2, 0.5 * v1, rel_tol=1e-5, abs_tol=1e-6)

    # Long-range (25 A) Coulomb + OBC2 (eps_in=1.0, I=0.68 M) cancels cleanly instead of blowing up
    cut_env = (
        np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([1.70], dtype=np.float64),
        np.array([0.72], dtype=np.float64),
    )
    outer_env = (
        np.array([[25.0, 0.0, 0.0]], dtype=np.float64),
        np.array([-1.0], dtype=np.float64),
        np.array([1.70], dtype=np.float64),
        np.array([0.72], dtype=np.float64),
    )
    lig_env = (
        np.array([[0.0, 1.5, 0.0]], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
        np.array([1.55], dtype=np.float64),
        np.array([0.79], dtype=np.float64),
    )
    ddg_v2 = compute_v2_env_obc2_correction_kcal(cut_env, outer_env, lig_env)
    ddg_broken_eps4 = compute_v2_env_obc2_correction_kcal(
        cut_env, outer_env, lig_env, solute_dielectric=4.0
    )
    assert abs(ddg_v2) < 0.5  # Properly screened by 1/eps_w + Debye-Huckel at 25 A
    assert abs(ddg_broken_eps4) > 8.0  # Broken eps_in=4.0 leaks ~3/4 * 332 / 25 = -9.9 kcal/mol

    # Distance floor guard (0.5 A) prevents inf/nan even under degenerate overlap
    overlap_outer = (
        np.array([[0.0, 1.5, 0.0]], dtype=np.float64),
        np.array([-1.0], dtype=np.float64),
        np.array([1.70], dtype=np.float64),
        np.array([0.72], dtype=np.float64),
    )
    ddg_overlap = compute_v2_env_obc2_correction_kcal(cut_env, overlap_outer, lig_env)
    assert math.isfinite(ddg_overlap)


def test_cqm_cycle_v2_physics_cache_key_and_zero_embedding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P_0* cache keys differentiate cutout stoichiometries and v2_physics runs zero-embedding."""
    res_17 = [("B", i) for i in range(45, 62)]
    res_23 = [("B", i) for i in range(45, 68)]
    k17_a = make_apo_pocket_cache_key("7H1T", res_17, (True, False))
    k17_b = make_apo_pocket_cache_key("7H1T", list(reversed(res_17)), (True, False))
    k23 = make_apo_pocket_cache_key("7H1T", res_23, (True, False))
    k17_minor = make_apo_pocket_cache_key("7I9N", res_17, (True, False))
    k17_wat = make_apo_pocket_cache_key("7H1T", res_17, (True, True))

    assert k17_a == k17_b
    assert k17_a != k23  # NEVER collide across 17- vs 23-residue cutouts!
    assert k17_a != k17_minor
    assert k17_a != k17_wat

    # Verify _compute_baseline_pocket_sp_eh hits cache for same key and misses on distinct union_res
    opt_calls: list[str] = []
    sp_calls: list[tuple[str, str | None]] = []

    def _fake_opt(xtb_bin: Path, xyz_name: str, charge: int, work_dir: Path, **kwargs: Any) -> bool:
        opt_calls.append(xyz_name)
        (work_dir / "xtbopt.xyz").write_text(
            (work_dir / xyz_name).read_text(encoding="utf-8"), encoding="utf-8"
        )
        return False

    def _fake_sp(
        xtb_bin: Path, xyz_name: str, charge: int, work_dir: Path, **kwargs: Any
    ) -> tuple[bool, float, float, np.ndarray, float]:
        sp_calls.append((xyz_name, kwargs.get("input_file")))
        n_at = int((work_dir / xyz_name).read_text(encoding="utf-8").splitlines()[0])
        return True, -10.0 - 0.1 * len(sp_calls), -0.1, np.zeros(n_at, dtype=np.float64), 0.01

    monkeypatch.setattr(cqm_cycle_mod, "run_xtb_opt_alpb", _fake_opt)
    monkeypatch.setattr(cqm_cycle_mod, "run_xtb_sp_detailed", _fake_sp)
    monkeypatch.setattr(cqm_cycle_mod, "resolve_xtb_bin", lambda _p=None: tmp_path / "fake_xtb")

    pocket = _minimal_pocket(with_mm=True)
    cache: dict[ApoCacheKey, float] = {}
    e1 = _compute_baseline_pocket_sp_eh(
        pocket,
        use_embedding=True,
        eps_emb=4.0,
        sp_timeout_s=30,
        xtb_bin=tmp_path / "fake_xtb",
        stationary=True,
        v2_physics=True,
        cache_key=k17_a,
        apo_cache=cache,
    )
    e2 = _compute_baseline_pocket_sp_eh(
        pocket,
        use_embedding=True,
        eps_emb=4.0,
        sp_timeout_s=30,
        xtb_bin=tmp_path / "fake_xtb",
        stationary=True,
        v2_physics=True,
        cache_key=k17_b,
        apo_cache=cache,
    )
    e3 = _compute_baseline_pocket_sp_eh(
        pocket,
        use_embedding=True,
        eps_emb=4.0,
        sp_timeout_s=30,
        xtb_bin=tmp_path / "fake_xtb",
        stationary=True,
        v2_physics=True,
        cache_key=k23,
        apo_cache=cache,
    )
    assert e1 is not None and e2 == e1 and e3 != e1
    assert len(opt_calls) == 2  # 1st miss + 2nd hit + 3rd miss
    assert all(inp is None for _, inp in sp_calls)  # zero embedding under v2_physics=True

    # Verify evaluate_cqm_interaction_cycle enforces zero-embedding & folds OBC2 under v2_physics
    sp_calls.clear()
    lig_xyz = np.array([[5.0, 0.0, 0.0], [6.2, 0.0, 0.0]], dtype=np.float64)
    res_v2 = evaluate_cqm_interaction_cycle(
        pocket,
        pocket.coords_ang,
        (7, 1),
        lig_xyz,
        lig_charge=1,
        use_embedding=True,
        v2_physics=True,
    )
    assert res_v2.ok and res_v2.dg_bind_cqm_kcal is not None
    assert res_v2.ddg_pol_full_obc2_kcal is not None
    assert all(inp is None for _, inp in sp_calls)
    expected_v2 = (
        (res_v2.de_int_kcal or 0.0)
        + (res_v2.dg_strain_lig_kcal or 0.0)
        + (res_v2.de_rec_reorg_kcal or 0.0)
        + res_v2.dg_rec0_prior_kcal
        + res_v2.ddg_pol_full_obc2_kcal
    )
    assert math.isclose(res_v2.dg_bind_cqm_kcal, expected_v2, abs_tol=1e-3)


def test_protonation_docstrings_smarts_and_v2_ph48() -> None:
    """Docstrings, fixed chemotype SMARTS, carboxylate idempotency, and v2_ph48 targets."""
    doc = protonate_ligand_ph48.__doc__ or ""
    assert "+1.0 in 20% DMSO" not in doc
    assert "pKa2 < 4.5" not in doc
    assert "+0.32" in doc and "5.35" in doc

    # Fixed _CHEMOTYPE_SMARTS checks
    for key in (
        "aldehyde",
        "isatin",
        "alpha_ketoamide",
        "michael_acceptor",
        "carboxylic_acid",
        "nitrile",
        "iodine",
        "acidic_tetrazole",
        "secondary_piperazine",
        "cyclic_aniline",
    ):
        assert key in _CHEMOTYPE_SMARTS
    assert flag_special_chemotypes("c1ccc(-c2nnn[nH]2)cc1")["acidic_tetrazole"] is True
    assert flag_special_chemotypes("c1ccc(-c2nn[nH]n2)cc1")["acidic_tetrazole"] is True
    assert flag_special_chemotypes("c1ccc(-c2nnn[n-]2)cc1")["acidic_tetrazole"] is True
    assert flag_special_chemotypes("C1CNCCN1")["secondary_piperazine"] is True
    assert flag_special_chemotypes("c1ccc(N2CCNCC2)cc1")["secondary_piperazine"] is False
    assert flag_special_chemotypes("CC(=O)N1CCNCC1")["secondary_piperazine"] is False
    assert flag_special_chemotypes("CS(=O)(=O)N1CCNCC1")["secondary_piperazine"] is False
    assert flag_special_chemotypes("c1ccc2c(c1)CCN2")["cyclic_aniline"] is True
    assert flag_special_chemotypes("CN1CCCc2ccccc21")["cyclic_aniline"] is True
    assert flag_special_chemotypes("CC(=O)N1CCc2ccccc21")["cyclic_aniline"] is False

    # Carboxylate idempotency under v2_ph48=True, neutralize_all_carboxylates=False
    acid_pairs = [
        ("CC(=O)O", "CC(=O)[O-]", 0),
        ("O=C(O)c1ccccc1", "O=C([O-])c1ccccc1", -1),
        ("O=C(O)CCBr", "O=C([O-])CCBr", -1),
        ("O=C(O)CCCl", "O=C([O-])CCCl", -1),
        ("O=C(O)Cc1ccccc1", "O=C([O-])Cc1ccccc1", -1),
    ]
    for smi_h, smi_m, exp_q in acid_pairs:
        _, q_h, out_h = protonate_ligand_ph48(
            smi_h, v2_ph48=True, neutralize_all_carboxylates=False
        )
        _, q_m, out_m = protonate_ligand_ph48(
            smi_m, v2_ph48=True, neutralize_all_carboxylates=False
        )
        assert q_h == exp_q and q_m == exp_q and out_h == out_m

    # Br (Z=35) EWG and non-CSV edge cases
    assert protonate_ligand_ph48("Brc1ccc2[nH]cnc2c1", v2_ph48=True)[1] == 0
    assert protonate_ligand_ph48("Nc1ncnc2[nH]cnc12", v2_ph48=True)[1] == 0  # adenine
    assert protonate_ligand_ph48("FCCN1CCNCC1", v2_ph48=True)[1] == 1  # beta-F piperazine
    assert protonate_ligand_ph48("C1CNCCN1", v2_ph48=False)[1] == 1
    assert protonate_ligand_ph48("C1CNCCN1", v2_ph48=True)[1] == 2

    # Full 542-ligand corpus checks: v1 parity, v2 idempotency, 0 new chiral N, & specific targets
    with TRACKED_M4_CSV.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r["ligand_id"]: r for r in rows}
    assert (
        flag_special_chemotypes(by_id["blind_challenge_228"]["input_smiles"])["acidic_tetrazole"]
        is False
    )
    assert (
        flag_special_chemotypes(by_id["blind_challenge_253"]["input_smiles"])["acidic_tetrazole"]
        is False
    )
    assert (
        flag_special_chemotypes(by_id["blind_challenge_015"]["input_smiles"])[
            "secondary_piperazine"
        ]
        is True
    )

    chem_any: Any = Chem
    for r in rows:
        smi = r["input_smiles"]
        m1, q1, s1 = protonate_ligand_ph48(smi, v2_ph48=False)
        assert q1 == int(r["formal_charge_ph48"]) and s1 == r["smiles_ph48"]
        m2, q2, s2 = protonate_ligand_ph48(smi, v2_ph48=True)
        _, q2_re, s2_re = protonate_ligand_ph48(s2, v2_ph48=True)
        assert q2 == q2_re and s2 == s2_re
        c1 = {
            i
            for i, _ in chem_any.FindMolChiralCenters(
                m1, includeUnassigned=True, useLegacyImplementation=False
            )
            if m1.GetAtomWithIdx(i).GetAtomicNum() == 7
        }
        c2 = {
            i
            for i, _ in chem_any.FindMolChiralCenters(
                m2, includeUnassigned=True, useLegacyImplementation=False
            )
            if m2.GetAtomWithIdx(i).GetAtomicNum() == 7
        }
        assert len(c2) <= len(c1), f"New chiral N on {r['ligand_id']}: {c1} -> {c2}"

    expected_v2 = {
        "blind_challenge_015": 2,
        "blind_challenge_016": 1,
        "blind_challenge_026": 1,
        "blind_challenge_044": 1,
        "blind_challenge_091": 1,
        "blind_challenge_158": 2,
        "blind_challenge_294": 1,
        "blind_challenge_327": 1,
        "blind_challenge_329": 0,
        "blind_challenge_362": 1,
        "7HPD_A1BGV": 1,
        "7HPE_A1BGU": 1,
        "7H1U_A1AJR": 1,
        "7I1V_A1BXN": 1,
        "7H1W_A1AJT": 1,
        "7H2D_GWP": 0,
        "7H2J_K07": 0,
        "7HPC_A1BGW": 2,
        "7HPF_A1BG9": 1,
    }
    for lid, exp_q in expected_v2.items():
        m_v2, q_v2, _ = protonate_ligand_ph48(by_id[lid]["input_smiles"], v2_ph48=True)
        assert q_v2 == exp_q, f"{lid}: got {q_v2}, expected {exp_q}"
        if lid in ("blind_challenge_016", "blind_challenge_026"):
            # Verify protonation is strictly on para-N1 (distance 3 from C4 bearing exocyclic amino)
            dmat = Chem.GetDistanceMatrix(m_v2)
            nh_plus = [
                a.GetIdx()
                for a in m_v2.GetAtoms()
                if a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1
            ]
            assert len(nh_plus) == 1
            c4_match = m_v2.GetSubstructMatches(
                Chem.MolFromSmarts("[c;r6](-[NX3;H2,H1,H0;+0])(:[c,n]):[c,n]")
            )
            assert any(int(dmat[nh_plus[0]][mt[0]]) == 3 for mt in c4_match)


def test_water_h_hardening_cys_pro_lp_guards_and_7h2o(tmp_path: Path) -> None:
    """Water-H placement detects CYS S-H 1.336 A, excludes PRO:N, guards LP math & multi-water."""
    # 1. Lone-pair vector normalization (unequal bond lengths) and degenerate input guards
    h1_u = np.array([[0.9572, 0.0, 0.0]], dtype=np.float64)
    h2_u = np.array([[0.0, 1.40, 0.0]], dtype=np.float64)
    lp1, lp2 = _build_water_lone_pair_vectors(h1_u, h2_u)
    assert math.isclose(float(np.linalg.norm(lp1[0])), 1.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(lp2[0])), 1.0, abs_tol=1e-12)
    u_bis = (h1_u[0] / np.linalg.norm(h1_u[0])) + (h2_u[0] / np.linalg.norm(h2_u[0]))
    assert math.isclose(float(np.dot(lp1[0], u_bis)), float(np.dot(lp2[0], u_bis)), abs_tol=1e-12)
    cos_lp = float(np.dot(lp1[0], lp2[0]))
    assert abs(math.degrees(math.acos(cos_lp)) - 109.47) < 0.05

    for bad_h1, bad_h2 in (
        (np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]])),  # zero-norm
        (np.array([[1.0, 0.0, 0.0]]), np.array([[-1.0, 0.0, 0.0]])),  # collinear 180 deg
        (np.array([[1.0, 0.0, 0.0]]), np.array([[2.0, 0.0, 0.0]])),  # coincident 0 deg
    ):
        with pytest.raises(ValueError):
            _build_water_lone_pair_vectors(bad_h1, bad_h2)

    # 2. CYS:SG-HG at Amber 1.336 A detected as thiol donor -> water LP points toward HG
    w_o = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    cys_xyz = np.array([[3.30, 0.0, 0.0], [1.964, 0.0, 0.0]], dtype=np.float64)  # d(SG-HG)=1.336 A
    h1_c, h2_c, clr_c = optimize_water_hydrogens(
        w_o, cys_xyz, ["S", "H"], hbond_aware=True, min_clearance=2.0
    )
    lp1_c, lp2_c = _build_water_lone_pair_vectors((h1_c - w_o)[None, :], (h2_c - w_o)[None, :])
    u_hg = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    assert max(float(np.dot(lp1_c[0], u_hg)), float(np.dot(lp2_c[0], u_hg))) > 0.90
    assert float(np.dot((h1_c - w_o) / np.linalg.norm(h1_c - w_o), u_hg)) < 0.2
    assert clr_c >= 2.0

    # 3. PRO:N tertiary amide excluded from acceptors (both metadata & peptide C=O geometry)
    # Place PRO:N along +X at 2.8 A (bonded to C=O) and real acceptor O along -X at 2.8 A
    pro_xyz = np.array(
        [
            [2.80, 0.0, 0.0],  # N (PRO:N)
            [3.80, 0.90, 0.0],  # C (amide carbonyl C, d(N-C)=1.345 A)
            [3.80, 2.13, 0.0],  # O (carbonyl O, d(C-O)=1.23 A)
            [-2.80, 0.0, 0.0],  # Real acceptor O along -X
        ],
        dtype=np.float64,
    )
    for use_meta in (True, False):
        h1_p, h2_p, _ = optimize_water_hydrogens(
            w_o,
            pro_xyz,
            ["N", "C", "O", "O"],
            hbond_aware=True,
            receptor_resnames=["PRO", "ALA", "ALA", "ALA"] if use_meta else None,
            receptor_atom_names=["N", "C", "O", "O"] if use_meta else None,
        )
        d_to_real_o = min(
            float(np.linalg.norm(h1_p - pro_xyz[3])), float(np.linalg.norm(h2_p - pro_xyz[3]))
        )
        d_to_pro_n = min(
            float(np.linalg.norm(h1_p - pro_xyz[0])), float(np.linalg.norm(h2_p - pro_xyz[0]))
        )
        assert d_to_real_o < 1.95
        assert d_to_pro_n >= 2.0

    # 4. Real tracked 7H2O soak shell: all 5 Chain W waters pass >= 2.0 A steric & W03/W07 < 1.85 A
    st = gemmi.read_structure(str(TRACKED_7H2O_SOAK_PDB))
    p_xyz, p_els, p_res, p_ans = [], [], [], []
    waters: dict[int, np.ndarray] = {}
    for ch in st[0]:
        for r in ch:
            if r.name.upper() == "HOH":
                for a in r:
                    if a.element.name.upper() == "O":
                        waters[int(r.seqid.num or 0)] = np.array([a.pos.x, a.pos.y, a.pos.z])
            else:
                for a in r:
                    p_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                    p_els.append(a.element.name.upper())
                    p_res.append(r.name.upper())
                    p_ans.append(a.name.strip().upper())
    p_arr = np.asarray(p_xyz, dtype=np.float64)
    o_arr = p_arr[np.asarray(p_els) == "O"]
    for wid, w_pos in sorted(waters.items()):
        h1_w, h2_w, st_clr = optimize_water_hydrogens(
            w_pos,
            p_arr,
            p_els,
            hbond_aware=True,
            receptor_resnames=p_res,
            receptor_atom_names=p_ans,
        )
        assert st_clr >= 2.0
        min_ho = float(
            np.min(
                np.minimum(
                    np.linalg.norm(o_arr - h1_w, axis=1), np.linalg.norm(o_arr - h2_w, axis=1)
                )
            )
        )
        if wid in (3, 7):
            assert min_ho < 1.85

    # 5. Multi-water write_clean_pdbqt_from_amber: water_bonded_hs index precedes extend
    rec = _write_synthetic_3res_receptor(tmp_path)
    out_pdbqt = tmp_path / "two_waters.pdbqt"
    info = write_clean_pdbqt_from_amber(
        rec.amber_pdb_path,
        out_pdbqt,
        water_coords=[(0.0, 8.0, 0.0), (2.8, 8.0, 0.0)],
        hbond_aware=True,
    )
    assert len(info["water_min_clearances"]) == 2
    assert all(c >= 2.0 for c in info["water_min_clearances"])
    assert out_pdbqt.is_file()


def test_soak_scripts_his51_state_cli_contract() -> None:
    """prepare_protomers.py & build_soak_shells.py expose opt-in --his51-state {hid,hip}."""
    for script_path in (PREPARE_PROTOMERS_SCRIPT, BUILD_SOAK_SHELLS_SCRIPT):
        src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert "build_arg_parser" in fn_names
        assert '"--his51-state"' in src
        assert 'default="hid"' in src
        assert 'choices=("hid", "hip")' in src
        assert "resolve_his51_variant" in src
        assert 'abs(r["q_his51"] - expected_q_his51) < 1e-4' in src

    if importlib.util.find_spec("openmm") is not None:
        import sys

        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import build_soak_shells as s4
        import prepare_protomers as s3

        assert s3.build_arg_parser().parse_args([]).his51_state == "hid"
        assert s3.build_arg_parser().parse_args(["--his51-state", "hip"]).his51_state == "hip"
        assert s4.build_arg_parser().parse_args([]).his51_state == "hid"
        assert s4.build_arg_parser().parse_args(["--his51-state", "hip"]).his51_state == "hip"
        assert s3.resolve_his51_variant("hid") == ("HID", 0.0)
        assert s3.resolve_his51_variant("hip") == ("HIP", 1.0)
        with pytest.raises(ValueError, match="Unsupported --his51-state"):
            s3.resolve_his51_variant("hie")
