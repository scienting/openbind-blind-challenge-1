# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-2b iso-pocket and multi-microstate GFN2-xTB + ALPB(water) pose scoring."""

from __future__ import annotations

import contextlib
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from scienting.openbind1.physics.se3_grid import (
    EDensityAtlas,
    score_pose_in_edensity_atlas,
)
from scienting.openbind1.physics.types import (
    DEFAULT_EDENSITY_WEIGHT,
    HARTREE_TO_KCAL,
    PocketCutout,
    PoseCandidate,
    ReceptorMicrostate,
)
from scienting.openbind1.physics.xtb_cutout import build_pocket_cutout
from scienting.openbind1.physics.xtb_runner import (
    prepare_ph48_ligand_3d,
    read_xyz,
    resolve_xtb_bin,
    run_xtb_sp_detailed,
    sym_for_z,
    write_xyz,
    xtb_worker_env,
)

HIGH_COV_THRESHOLD: float = 0.80
HIGH_COV_SYM_GATE: float = 0.83
HIGH_COV_Q_GATE: float = 0.85
HIGH_COV_MARGIN_KCAL: float = 2.0
HRELAX_TIMEOUT_S: int = 90
SP_TIMEOUT_S: int = 180
LARGE_CUTOUT_ATOMS: int = 420
LARGE_CUTOUT_MAXCYCLE: int = 15


def _hrelax_ligand_in_cutout(
    cutout: PocketCutout,
    lig_numbers: tuple[int, ...],
    lig_coords_init: NDArray[np.float64],
    lig_charge: int,
    *,
    xtb_bin: Path,
    work_dir: Path,
    hrelax_timeout_s: int,
) -> NDArray[np.float64]:
    p_els = [sym_for_z(z) for z in cutout.numbers]
    l_els = [sym_for_z(z) for z in lig_numbers]
    heavy_idx = [i for i, z in enumerate(lig_numbers) if z > 1]
    n_p = len(p_els)
    n_tot = n_p + len(l_els)
    tot_chg = int(cutout.charge) + int(lig_charge)

    hdir = work_dir / "hrelax"
    hdir.mkdir(exist_ok=True)
    write_xyz(hdir / "init.xyz", p_els + l_els, np.vstack([cutout.coords_ang, lig_coords_init]))
    heavy_1idx = [n_p + i + 1 for i in heavy_idx]
    fix_spec = f"1-{n_p}," + ",".join(str(x) for x in heavy_1idx)
    fix_txt = f"$fix\n   atoms: {fix_spec}\n$end\n"
    if n_tot > LARGE_CUTOUT_ATOMS:
        fix_txt += f"$opt\n   maxcycle={LARGE_CUTOUT_MAXCYCLE}\n$end\n"
    (hdir / "fix.inp").write_text(fix_txt, encoding="utf-8")

    with contextlib.suppress(subprocess.TimeoutExpired):
        subprocess.run(
            [
                str(xtb_bin),
                "init.xyz",
                "--gfn",
                "2",
                "--alpb",
                "water",
                "--chrg",
                str(tot_chg),
                "--opt",
                "crude",
                "--input",
                "fix.inp",
                "--parallel",
                "1",
            ],
            cwd=hdir,
            capture_output=True,
            text=True,
            check=False,
            env=xtb_worker_env(),
            timeout=int(hrelax_timeout_s),
        )

    opt_p = hdir / "xtbopt.xyz"
    l_xyz = lig_coords_init.copy()
    if opt_p.is_file():
        _, opt_all = read_xyz(opt_p)
        if len(opt_all) == n_tot and np.all(np.isfinite(opt_all)):
            l_xyz = opt_all[n_p:].copy()
            l_xyz[heavy_idx] = lig_coords_init[heavy_idx]
    return l_xyz


def score_pose_gfn2_alpb(
    cutout: PocketCutout,
    lig_numbers: tuple[int, ...],
    lig_coords_init: NDArray[np.float64],
    lig_charge: int,
    *,
    xtb_bin: Path,
    vertical_interaction: bool = False,
    e_pocket_eh: float | None = None,
    hrelax_timeout_s: int = HRELAX_TIMEOUT_S,
    sp_timeout_s: int = SP_TIMEOUT_S,
) -> float | None:
    """Run constrained H-only GFN2-xTB + ALPB(water) relax + SP (0.000 A heavy drift).

    When ``vertical_interaction=True``, returns ``(E(PL) - E(P) - E(L)) * HARTREE_TO_KCAL +
    cutout.dg_rec0_prior_kcal`` so candidates across distinct receptor microstates are directly
    commensurate without cross-microstate steric artifacts.
    """
    p_els = [sym_for_z(z) for z in cutout.numbers]
    l_els = [sym_for_z(z) for z in lig_numbers]
    tot_chg = int(cutout.charge) + int(lig_charge)

    with tempfile.TemporaryDirectory(prefix="ob1_gfn2_") as tmp:
        td = Path(tmp)
        l_xyz = _hrelax_ligand_in_cutout(
            cutout,
            lig_numbers,
            lig_coords_init,
            lig_charge,
            xtb_bin=xtb_bin,
            work_dir=td,
            hrelax_timeout_s=hrelax_timeout_s,
        )
        sdir = td / "sp"
        sdir.mkdir()
        write_xyz(sdir / "cplx.xyz", p_els + l_els, np.vstack([cutout.coords_ang, l_xyz]))
        ok_c, e_c, _, _, _ = run_xtb_sp_detailed(
            xtb_bin, "cplx.xyz", tot_chg, sdir, alpb_solvent="water", timeout_s=sp_timeout_s
        )
        if not ok_c or e_c is None:
            return None
        if not vertical_interaction:
            return round(float(e_c) * HARTREE_TO_KCAL, 4)

        e_p = e_pocket_eh
        if e_p is None:
            pdir = td / "pock"
            pdir.mkdir()
            write_xyz(pdir / "pock.xyz", p_els, cutout.coords_ang)
            ok_p, e_p, _, _, _ = run_xtb_sp_detailed(
                xtb_bin,
                "pock.xyz",
                cutout.charge,
                pdir,
                alpb_solvent="water",
                timeout_s=sp_timeout_s,
            )
            if not ok_p or e_p is None:
                return None

        ldir = td / "lig"
        ldir.mkdir()
        write_xyz(ldir / "lig.xyz", l_els, l_xyz)
        ok_l, e_l, _, _, _ = run_xtb_sp_detailed(
            xtb_bin, "lig.xyz", lig_charge, ldir, alpb_solvent="water", timeout_s=sp_timeout_s
        )
        if not ok_l or e_l is None:
            return None

        de_int_kcal = (float(e_c) - float(e_p) - float(e_l)) * HARTREE_TO_KCAL
        return round(de_int_kcal + cutout.dg_rec0_prior_kcal, 4)


def apply_gfn2_selection_and_margin_gate(
    candidates: list[PoseCandidate],
    *,
    best_cov: float,
    top_sym_cov: float,
    top_q_cov: float,
    w_ed: float = DEFAULT_EDENSITY_WEIGHT,
) -> list[PoseCandidate]:
    """Rank GFN2-scored candidates by ``E_GFN2 + w_ed * E_edensity`` with high-cov margin gate."""
    if not candidates:
        return []

    for c in candidates:
        if c.e_gfn2_55_kcal is not None and math.isfinite(c.e_gfn2_55_kcal):
            ed_term = (
                w_ed * float(c.edensity_energy)
                if (c.edensity_energy is not None and math.isfinite(c.edensity_energy))
                else 0.0
            )
            c.combined_energy_kcal = round(float(c.e_gfn2_55_kcal) + ed_term, 4)

    def _gates_ok(c: PoseCandidate) -> bool:
        return c.site_gate_ok and c.chirality_ok and c.sym_clearance_ok

    def _pb_ok(c: PoseCandidate) -> bool:
        return c.posebusters_ok is not False

    def _sort_key(c: PoseCandidate) -> tuple[int, int, int, float]:
        g_flag = 0 if _gates_ok(c) else 1
        pb_flag = 0 if _pb_ok(c) else 1
        if c.combined_energy_kcal is not None and math.isfinite(c.combined_energy_kcal):
            return (g_flag, pb_flag, 0, float(c.combined_energy_kcal))
        return (g_flag, pb_flag, 1, -c.pocket_contact_score)

    ordered = sorted(candidates, key=_sort_key)

    orig_idx = next((i for i, c in enumerate(ordered) if c.is_base_rank1), None)
    if (
        best_cov >= HIGH_COV_THRESHOLD
        and (top_sym_cov >= HIGH_COV_SYM_GATE or top_q_cov >= HIGH_COV_Q_GATE)
        and orig_idx is not None
        and orig_idx > 0
    ):
        orig_c = ordered[orig_idx]
        win_c = ordered[0]
        if (
            _gates_ok(orig_c)
            and _pb_ok(orig_c)
            and orig_c.combined_energy_kcal is not None
            and win_c.combined_energy_kcal is not None
        ):
            delta_e = float(win_c.combined_energy_kcal) - float(orig_c.combined_energy_kcal)
            if delta_e > -HIGH_COV_MARGIN_KCAL:
                ordered = [orig_c, *(c for i, c in enumerate(ordered) if i != orig_idx)]
    return ordered


def score_iso_pocket_gfn2_batch(
    candidates: list[PoseCandidate],
    smiles: str,
    microstates: dict[str, ReceptorMicrostate],
    *,
    atlas: EDensityAtlas | None = None,
    w_ed: float = DEFAULT_EDENSITY_WEIGHT,
    xtb_bin: Path | None = None,
) -> list[PoseCandidate]:
    """Score candidates on matched 5.5 A cutouts (iso-pocket or multi-state vertical dE_int)."""
    if not candidates:
        return []
    resolved_xtb = resolve_xtb_bin(xtb_bin)

    if atlas is not None:
        for cand in candidates:
            if cand.edensity_energy is None:
                cand.edensity_energy = score_pose_in_edensity_atlas(cand.lig_mol, smiles, atlas)

    by_rk: dict[
        str, list[tuple[int, tuple[int, ...], NDArray[np.float64], int, NDArray[np.float64]]]
    ] = {}
    for idx, cand in enumerate(candidates):
        if cand.receptor_key not in microstates:
            continue
        _, l_nums, l_xyz, q_lig = prepare_ph48_ligand_3d(smiles, cand.lig_mol)
        h_xyz = np.array([l_xyz[i] for i, z in enumerate(l_nums) if z > 1], dtype=np.float64)
        if len(h_xyz) > 0:
            by_rk.setdefault(cand.receptor_key, []).append((idx, l_nums, l_xyz, q_lig, h_xyz))

    if not by_rk:
        return candidates

    multi_microstate = len(by_rk) > 1
    for rk, items in by_rk.items():
        ms = microstates[rk]
        cutout = build_pocket_cutout(
            ms,
            np.vstack([it[4] for it in items]),
            label=f"{rk}_iso5.5A",
            include_outer_embedding=False,
        )
        e_p_cached: float | None = None
        if multi_microstate:
            with tempfile.TemporaryDirectory(prefix="ob1_gfn2_p_") as ptmp:
                ptd = Path(ptmp)
                write_xyz(
                    ptd / "pock.xyz", [sym_for_z(z) for z in cutout.numbers], cutout.coords_ang
                )
                ok_p, e_p, _, _, _ = run_xtb_sp_detailed(
                    resolved_xtb,
                    "pock.xyz",
                    cutout.charge,
                    ptd,
                    alpb_solvent="water",
                    timeout_s=SP_TIMEOUT_S,
                )
                if ok_p:
                    e_p_cached = e_p
        for idx, l_nums, l_xyz, q_lig, _ in items:
            candidates[idx].e_gfn2_55_kcal = score_pose_gfn2_alpb(
                cutout,
                l_nums,
                l_xyz,
                q_lig,
                xtb_bin=resolved_xtb,
                vertical_interaction=multi_microstate,
                e_pocket_eh=e_p_cached,
            )

    best_cov = max((c.q_cov for c in candidates), default=0.0)
    top_sym = candidates[0].sym_cov
    top_q = candidates[0].q_cov
    candidates[0].is_base_rank1 = True
    return apply_gfn2_selection_and_margin_gate(
        candidates,
        best_cov=best_cov,
        top_sym_cov=top_sym,
        top_q_cov=top_q,
        w_ed=w_ed,
    )
