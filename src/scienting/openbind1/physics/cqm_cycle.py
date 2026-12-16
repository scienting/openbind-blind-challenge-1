# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage-2c dual-Tyr161 cQM-IntCycle strict subtraction cycle and lead selector."""

from __future__ import annotations

import hashlib
import math
import tempfile
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from scienting.openbind1.physics.amber_prep import apply_relaxed_pocket_sidechains
from scienting.openbind1.physics.cqm_obc2 import (
    Obc2AtomSet,
    build_cqm_relax_input_text,
    compute_free_ligand_alpb_minimum,
    compute_obc2_binding_polar_kcal,
    compute_v2_env_obc2_correction_kcal,
    run_cqm_relax,
)
from scienting.openbind1.physics.types import (
    BONDI_RADII_BY_Z,
    DEFAULT_CQM_RELAX_MAXCYCLE,
    DEFAULT_EMBEDDING_EPS,
    DEFAULT_W03_W07_COORDS_ANG,
    DEFAULT_WATER_CLASH_CUTOFF_ANG,
    HARTREE_TO_KCAL,
    OBC2_SCREEN_BY_Z,
    CQMInteractionResult,
    DualTyr161Ensemble,
    PocketCutout,
    ReceptorMicrostate,
)
from scienting.openbind1.physics.xtb_cutout import (
    build_pocket_cutout,
    compute_union_cutout_residues,
    extract_intact_sym_mate_obc2_env,
)
from scienting.openbind1.physics.xtb_runner import (
    prepare_ph48_ligand_3d,
    project_heavy_coords_to_smiles_template,
    resolve_xtb_bin,
    run_xtb_opt_alpb,
    run_xtb_sp_detailed,
    sym_for_z,
    write_xtb_embedding_files,
    write_xyz,
)

ApoCacheKey = tuple[str, tuple[tuple[str, int], ...], tuple[bool, ...], str]
LeadResult = tuple[ReceptorMicrostate, gemmi.Structure, Chem.Mol, float, dict[str, float]]


def make_apo_pocket_cache_key(
    microstate: str,
    union_res: Iterable[tuple[str, int]],
    water_mask: Sequence[bool],
    *,
    mm_xyz_ang: NDArray[np.float64] | None = None,
    mm_charges_e: NDArray[np.float64] | None = None,
    use_embedding: bool = False,
    eps_emb: float = DEFAULT_EMBEDDING_EPS,
) -> ApoCacheKey:
    """Build stoichiometry-safe ``P_0*`` cache key ``(microstate, union_res, waters, mm_hash)``."""
    h = hashlib.sha256()
    has_mm = use_embedding and eps_emb > 0.0 and mm_xyz_ang is not None and mm_charges_e is not None
    if has_mm and mm_xyz_ang is not None and mm_charges_e is not None and len(mm_charges_e) > 0:
        h.update(f"emb:{round(float(eps_emb), 6)}:".encode())
        h.update(np.round(np.asarray(mm_xyz_ang, dtype=np.float64), 6).tobytes())
        h.update(np.round(np.asarray(mm_charges_e, dtype=np.float64), 8).tobytes())
    else:
        h.update(b"noemb")
    res_sorted = tuple(sorted((str(c), int(n)) for c, n in union_res))
    return (str(microstate), res_sorted, tuple(bool(w) for w in water_mask), h.hexdigest()[:16])


def _compute_baseline_pocket_sp_eh(
    pocket: PocketCutout,
    *,
    use_embedding: bool,
    eps_emb: float,
    sp_timeout_s: int,
    xtb_bin: Path,
    stationary: bool = False,
    v2_physics: bool = False,
    cache_key: ApoCacheKey | None = None,
    apo_cache: dict[ApoCacheKey, float] | None = None,
    maxcycle: int = DEFAULT_CQM_RELAX_MAXCYCLE,
) -> float | None:
    """Evaluate baseline ``E(P_0)`` or stationary ``E(P_0*)`` with stoichiometry-safe caching."""
    if stationary and apo_cache is not None and cache_key is not None and cache_key in apo_cache:
        return apo_cache[cache_key]
    p_els = [sym_for_z(z) for z in pocket.numbers]
    has_emb = (
        (not v2_physics)
        and use_embedding
        and len(pocket.mm_charges_unscreened_e) > 0
        and eps_emb > 0.0
    )
    with tempfile.TemporaryDirectory(prefix="ob1_cqm_p0_") as tmp:
        td = Path(tmp)
        write_xyz(td / "pock0.xyz", p_els, pocket.coords_ang)
        emb_txt = (
            write_xtb_embedding_files(
                td, pocket.mm_xyz_ang, pocket.mm_charges_unscreened_e, eps_emb
            )
            if has_emb
            else ""
        )
        sp_inp: str | None = None
        if emb_txt:
            (td / "emb.inp").write_text(emb_txt, encoding="utf-8")
            sp_inp = "emb.inp"
        target_xyz = "pock0.xyz"
        if stationary:
            inp = build_cqm_relax_input_text(
                pocket, 0, (), maxcycle=maxcycle, embedding_block=emb_txt, v2_physics=v2_physics
            )
            (td / "apo.inp").write_text(inp, encoding="utf-8")
            run_xtb_opt_alpb(
                xtb_bin,
                "pock0.xyz",
                pocket.charge,
                td,
                input_file="apo.inp",
                timeout_s=sp_timeout_s,
            )
            target_xyz = next(
                (c for c in ("xtbopt.xyz", "xtblast.xyz") if (td / c).is_file()), "pock0.xyz"
            )
        ok_p0, e_p0, _, _, _ = run_xtb_sp_detailed(
            xtb_bin, target_xyz, pocket.charge, td, input_file=sp_inp, timeout_s=sp_timeout_s
        )
    if ok_p0 and e_p0 is not None:
        if stationary and apo_cache is not None and cache_key is not None:
            apo_cache[cache_key] = float(e_p0)
        return float(e_p0)
    return None


def _eval_pocket_obc2(
    pocket: PocketCutout,
    pocket_coords_star_ang: NDArray[np.float64],
    lig_numbers: tuple[int, ...],
    lig_coords_star_ang: NDArray[np.float64],
    lig_charge: int,
    lig_q: NDArray[np.float64] | None,
    *,
    v2_physics: bool,
    sym_env: Obc2AtomSet | None,
) -> float | None:
    fx, fq = pocket.full_amber_coords_ang, pocket.full_amber_charges_e
    fr, fs = pocket.full_amber_radii_ang, pocket.full_amber_screens
    if fx is None or fq is None or fr is None or fs is None:
        return None
    prot_xyz = fx.copy()
    for c_i, g_i in pocket.cutout_to_full_amber_idx.items():
        prot_xyz[g_i] = pocket_coords_star_ang[c_i]
    q_l = (
        lig_q
        if (lig_q is not None and len(lig_q) == len(lig_numbers))
        else np.full(len(lig_numbers), float(lig_charge) / max(1, len(lig_numbers)))
    )
    r_l = np.array([BONDI_RADII_BY_Z.get(z, 1.70) for z in lig_numbers], dtype=np.float64)
    s_l = np.array([OBC2_SCREEN_BY_Z.get(z, 0.80) for z in lig_numbers], dtype=np.float64)
    lig_env: Obc2AtomSet = (lig_coords_star_ang, q_l, r_l, s_l)
    if not v2_physics:
        return compute_obc2_binding_polar_kcal((prot_xyz, fq, fr, fs), lig_env)
    c_map = sorted(pocket.cutout_to_full_amber_idx)
    g_map = [pocket.cutout_to_full_amber_idx[c] for c in c_map]
    o_idx = [i for i in range(len(prot_xyz)) if i not in set(g_map)]
    outer: Obc2AtomSet = (prot_xyz[o_idx], fq[o_idx], fr[o_idx], fs[o_idx])
    if sym_env is not None and len(sym_env[1]):
        outer = (
            np.vstack([outer[0], sym_env[0]]) if len(outer[0]) else sym_env[0],
            np.concatenate([outer[1], sym_env[1]]) if len(outer[1]) else sym_env[1],
            np.concatenate([outer[2], sym_env[2]]) if len(outer[2]) else sym_env[2],
            np.concatenate([outer[3], sym_env[3]]) if len(outer[3]) else sym_env[3],
        )
    cut: Obc2AtomSet = (pocket_coords_star_ang[c_map], fq[g_map], fr[g_map], fs[g_map])
    return compute_v2_env_obc2_correction_kcal(cut, outer, lig_env)


def evaluate_cqm_interaction_cycle(
    pocket: PocketCutout,
    pocket_coords_star_ang: NDArray[np.float64],
    lig_numbers: tuple[int, ...],
    lig_coords_star_ang: NDArray[np.float64],
    lig_charge: int,
    *,
    e_pock_init_eh: float | None = None,
    e_lig_aq_min_eh: float | None = None,
    use_embedding: bool = True,
    eps_emb: float = DEFAULT_EMBEDDING_EPS,
    sp_timeout_s: int = 180,
    xtb_bin: Path | None = None,
    v2_physics: bool = False,
    sym_env: Obc2AtomSet | None = None,
) -> CQMInteractionResult:
    """Evaluate Stage-4B ``dE_int = E(P*L*) - E(P*) - E(L*)`` + strain + reorg + prior + OBC2."""
    t0 = time.perf_counter()
    resolved_xtb = resolve_xtb_bin(xtb_bin)
    p_els, l_els = [sym_for_z(z) for z in pocket.numbers], [sym_for_z(z) for z in lig_numbers]
    has_emb = (
        (not v2_physics)
        and use_embedding
        and len(pocket.mm_charges_unscreened_e) > 0
        and eps_emb > 0.0
    )
    with tempfile.TemporaryDirectory(prefix="ob1_cqm_sp_") as tmp:
        td = Path(tmp)
        c_dir, p_dir, l_dir = td / "cplx", td / "pock", td / "lig"
        for d in (c_dir, p_dir, l_dir):
            d.mkdir()
        write_xyz(
            c_dir / "cplx.xyz",
            p_els + l_els,
            np.vstack([pocket_coords_star_ang, lig_coords_star_ang]),
        )
        write_xyz(p_dir / "pock.xyz", p_els, pocket_coords_star_ang)
        write_xyz(l_dir / "lig.xyz", l_els, lig_coords_star_ang)
        inp_name: str | None = None
        if has_emb:
            for d in (c_dir, p_dir):
                emb = write_xtb_embedding_files(
                    d, pocket.mm_xyz_ang, pocket.mm_charges_unscreened_e, eps_emb
                )
                (d / "emb.inp").write_text(emb, encoding="utf-8")
            inp_name = "emb.inp"
        ok_c, ec, _, _, _ = run_xtb_sp_detailed(
            resolved_xtb,
            "cplx.xyz",
            pocket.charge + lig_charge,
            c_dir,
            input_file=inp_name,
            timeout_s=sp_timeout_s,
        )
        ok_p, ep, _, _, _ = run_xtb_sp_detailed(
            resolved_xtb,
            "pock.xyz",
            pocket.charge,
            p_dir,
            input_file=inp_name,
            timeout_s=sp_timeout_s,
        )
        ok_l, el, _, lig_q, _ = run_xtb_sp_detailed(
            resolved_xtb, "lig.xyz", lig_charge, l_dir, timeout_s=sp_timeout_s
        )

    dt = round(time.perf_counter() - t0, 3)
    if not (ok_c and ok_p and ok_l and ec is not None and ep is not None and el is not None):
        return CQMInteractionResult(
            False, None, None, None, pocket.dg_rec0_prior_kcal, None, None, ec, ep, el, dt
        )

    de_int = (ec - ep - el) * HARTREE_TO_KCAL
    e_ref = (
        min(el, e_lig_aq_min_eh)
        if (e_lig_aq_min_eh is not None and math.isfinite(e_lig_aq_min_eh))
        else el
    )
    dg_strain = max(0.0, (el - e_ref) * HARTREE_TO_KCAL)
    p_moved = float(np.max(np.abs(pocket_coords_star_ang - pocket.coords_ang))) > 1e-7
    de_reorg = (
        max(0.0, (ep - e_pock_init_eh) * HARTREE_TO_KCAL)
        if (e_pock_init_eh is not None and math.isfinite(e_pock_init_eh) and p_moved)
        else 0.0
    )
    dg_bind = de_int + dg_strain + de_reorg + pocket.dg_rec0_prior_kcal
    ddg_raw = _eval_pocket_obc2(
        pocket,
        pocket_coords_star_ang,
        lig_numbers,
        lig_coords_star_ang,
        lig_charge,
        lig_q,
        v2_physics=v2_physics,
        sym_env=sym_env,
    )
    ddg_obc2 = round(ddg_raw, 4) if ddg_raw is not None else None
    if v2_physics and ddg_raw is not None:
        dg_bind += ddg_raw
    prior_r = round(pocket.dg_rec0_prior_kcal, 4)
    return CQMInteractionResult(
        True,
        round(de_int, 6),
        round(dg_strain, 6),
        round(de_reorg, 6),
        prior_r,
        round(dg_bind, 6),
        ddg_obc2,
        ec,
        ep,
        el,
        dt,
    )


def refine_high_cov_lead_dual_tyr161(
    smiles: str,
    base_lig_mol: Chem.Mol,
    dual_ens: DualTyr161Ensemble,
    *,
    mcs_atom_indices: Sequence[int] | None = None,
    check_posebusters: bool = True,
    xtb_bin: Path | None = None,
    v2_physics: bool = False,
    apo_cache: dict[ApoCacheKey, float] | None = None,
) -> LeadResult | None:
    """Evaluate iso-stoichiometric dual ``{7H1T, 7I9N}`` cQM-IntCycle and pick lower ``dG_bind``."""
    resolved_xtb = resolve_xtb_bin(xtb_bin)
    mol_h, l_nums, l_xyz, q_lig = prepare_ph48_ligand_3d(smiles, base_lig_mol)
    heavy_xyz = np.array([l_xyz[i] for i, z in enumerate(l_nums) if z > 1], dtype=np.float64)
    union_res = compute_union_cutout_residues([dual_ens.major, dual_ens.minor], heavy_xyz)
    e_lig_min = compute_free_ligand_alpb_minimum(l_nums, l_xyz, q_lig, xtb_bin=resolved_xtb)
    w_arrs = [np.asarray(w, dtype=np.float64)[None, :] for w in DEFAULT_W03_W07_COORDS_ANG]
    water_mask = tuple(
        float(np.min(np.linalg.norm(heavy_xyz - w, axis=1))) >= DEFAULT_WATER_CLASH_CUTOFF_ANG
        for w in w_arrs
    )
    local_cache: dict[ApoCacheKey, float] = {} if apo_cache is None else apo_cache
    best: LeadResult | None = None
    for ms in (dual_ens.major, dual_ens.minor):
        pocket = build_pocket_cutout(
            ms,
            heavy_xyz,
            label=f"{ms.pdb_id}_union",
            forced_residue_ids=union_res,
            v2_boundary=v2_physics,
        )
        ckey = (
            make_apo_pocket_cache_key(ms.pdb_id, union_res, water_mask, use_embedding=False)
            if v2_physics
            else None
        )
        e_pock_init = _compute_baseline_pocket_sp_eh(
            pocket,
            use_embedding=not v2_physics,
            eps_emb=DEFAULT_EMBEDDING_EPS,
            sp_timeout_s=180,
            xtb_bin=resolved_xtb,
            stationary=v2_physics,
            v2_physics=v2_physics,
            cache_key=ckey,
            apo_cache=local_cache,
        )
        sym_env = extract_intact_sym_mate_obc2_env(ms, heavy_xyz) if v2_physics else None
        rel = run_cqm_relax(
            pocket,
            l_nums,
            l_xyz,
            q_lig,
            lig_mol_h=mol_h,
            expected_smiles=smiles,
            mcs_atom_indices=mcs_atom_indices,
            use_embedding=not v2_physics,
            check_posebusters=check_posebusters,
            xtb_bin=resolved_xtb,
            v2_physics=v2_physics,
        )
        if not rel.chirality_ok or not rel.posebusters_ok or rel.lig_mol_star is None:
            continue
        cyc = evaluate_cqm_interaction_cycle(
            pocket,
            rel.pocket_coords_star_ang,
            l_nums,
            rel.lig_coords_star_ang,
            q_lig,
            e_pock_init_eh=e_pock_init,
            e_lig_aq_min_eh=e_lig_min,
            use_embedding=not v2_physics,
            xtb_bin=resolved_xtb,
            v2_physics=v2_physics,
            sym_env=sym_env,
        )
        if not cyc.ok or cyc.dg_bind_cqm_kcal is None:
            continue
        score = float(cyc.dg_bind_cqm_kcal)
        neutral_lig = project_heavy_coords_to_smiles_template(rel.lig_mol_star, smiles)
        rec_star_st = apply_relaxed_pocket_sidechains(ms, pocket, rel.pocket_coords_star_ang)
        diag = {
            "dg_bind_cqm_kcal": score,
            "de_int_kcal": float(cyc.de_int_kcal or 0.0),
            "dg_strain_lig_kcal": float(cyc.dg_strain_lig_kcal or 0.0),
            "de_rec_reorg_kcal": float(cyc.de_rec_reorg_kcal or 0.0),
            "dg_rec0_prior_kcal": float(cyc.dg_rec0_prior_kcal),
            "ddg_pol_full_obc2_kcal": float(cyc.ddg_pol_full_obc2_kcal or 0.0),
            "heavy_rmsd_drift_ang": float(rel.heavy_rmsd_drift_ang),
        }
        if best is None or score < best[3]:
            best = (ms, rec_star_st, neutral_lig, score, diag)
    return best
