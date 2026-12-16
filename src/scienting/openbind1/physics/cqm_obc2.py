# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Vectorized OBC2 polar solvation and Stage-2c cQM-Relax xTB control builders."""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Geometry import Point3D

from scienting.openbind1.physics.conformer_guard import verify_3d_stereo_and_sp3
from scienting.openbind1.physics.types import (
    COULOMB_KCAL_ANG_E2,
    DEFAULT_CQM_RELAX_MAXCYCLE,
    DEFAULT_EMBEDDING_EPS,
    DEFAULT_FULL_PROTEIN_GB_EPS_IN,
    DEFAULT_MAX_MCS_DRIFT_ANG,
    DEFAULT_MCS_TETHER_K_KCAL_A2,
    DEFAULT_SIDECHAIN_TETHER_K_KCAL_A2,
    KCAL_A2_TO_EH_BOHR2,
    CQMRelaxResult,
    PocketCutout,
)
from scienting.openbind1.physics.xtb_runner import (
    format_index_ranges,
    project_heavy_coords_to_smiles_template,
    read_xyz,
    resolve_xtb_bin,
    run_xtb_opt_alpb,
    run_xtb_sp_detailed,
    sym_for_z,
    write_xtb_embedding_files,
    write_xyz,
)
from scienting.openbind1.validation.gates import _run_posebusters_dock

V2_OBC2_SOLUTE_DIELECTRIC: float = 1.0
V2_OBC2_IONIC_STRENGTH_M: float = 0.68
V2_COULOMB_DIST_FLOOR_ANG: float = 0.5
Obc2AtomSet = tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]


def _update_mol_coords(mol_h: Chem.Mol, coords_ang: NDArray[np.float64]) -> Chem.Mol:
    out = Chem.Mol(mol_h)
    conf = out.GetConformer()
    for i, (x, y, z) in enumerate(coords_ang):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    return out


def _subset_rmsd(a: NDArray[np.float64], b: NDArray[np.float64], idxs: Sequence[int]) -> float:
    return float(np.sqrt(np.mean(np.sum((a[idxs] - b[idxs]) ** 2, axis=1)))) if idxs else 0.0


def _check_covalent_bonds_intact(
    mol_h: Chem.Mol,
    coords_init: NDArray[np.float64],
    coords_opt: NDArray[np.float64],
    *,
    max_stretch_a: float = 0.25,
) -> tuple[bool, str]:
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        d0 = float(np.linalg.norm(coords_init[i] - coords_init[j]))
        d1 = float(np.linalg.norm(coords_opt[i] - coords_opt[j]))
        if abs(d1 - d0) > max_stretch_a:
            return False, f"bond_{i}_{j}_delta={abs(d1 - d0):.3f}A"
    return True, "ok"


def build_cqm_relax_input_text(
    pocket: PocketCutout,
    n_lig_atoms: int,
    mcs_lig_0idx: Sequence[int],
    *,
    k_mcs_kcal_a2: float = DEFAULT_MCS_TETHER_K_KCAL_A2,
    k_sidechain_kcal_a2: float = DEFAULT_SIDECHAIN_TETHER_K_KCAL_A2,
    maxcycle: int = DEFAULT_CQM_RELAX_MAXCYCLE,
    embedding_block: str = "",
    v2_physics: bool = False,
) -> str:
    """Build ``xtb`` ``$fix`` + rigid-frame 4-anchor tetrahedral trilateration ``$constrain``."""
    blocks: list[str] = []
    if pocket.fixed_pocket_1idx:
        blocks.append(f"$fix\n   atoms: {format_index_ranges(pocket.fixed_pocket_1idx)}\n$end")
    anchors = pocket.anchor_fixed_1idx
    mcs_1idx = sorted(
        {pocket.n_atoms + int(i) + 1 for i in mcs_lig_0idx if 0 <= int(i) < n_lig_atoms}
    )
    sc_1idx = list(pocket.tethered_sidechain_heavy_1idx)
    wat_o_1idx = list(pocket.tethered_water_o_1idx)
    if anchors and (mcs_1idx or sc_1idx or wat_o_1idx):
        base_k = float(k_mcs_kcal_a2) if mcs_1idx else float(k_sidechain_kcal_a2)
        fc_scale = 0.5 if v2_physics else 1.0
        fc_au = max(
            0.0010 * fc_scale,
            fc_scale * (3.0 / max(1, len(anchors))) * base_k * KCAL_A2_TO_EH_BOHR2,
        )
        c_lines = ["$constrain", f"   force constant={fc_au:.6f}"]
        sc_reps = max(1, round(float(k_sidechain_kcal_a2) / max(1e-6, base_k)))
        for idx_1 in mcs_1idx + wat_o_1idx + sc_1idx * sc_reps:
            c_lines.extend(f"   distance: {idx_1}, {a1}, auto" for a1 in anchors if idx_1 != a1)
        blocks.append("\n".join([*c_lines, "$end"]))
    if int(maxcycle) > 0:
        blocks.append(f"$opt\n   maxcycle={int(maxcycle)}\n$end")
    if embedding_block:
        blocks.append(embedding_block.strip())
    return "\n".join(blocks) + "\n"


def run_cqm_relax(
    pocket: PocketCutout,
    lig_numbers: tuple[int, ...],
    lig_coords_init: NDArray[np.float64],
    lig_charge: int,
    *,
    lig_mol_h: Chem.Mol,
    expected_smiles: str,
    mcs_atom_indices: Sequence[int] | None = None,
    max_mcs_drift_ang: float = DEFAULT_MAX_MCS_DRIFT_ANG,
    maxcycle: int = DEFAULT_CQM_RELAX_MAXCYCLE,
    use_embedding: bool = True,
    eps_emb: float = DEFAULT_EMBEDDING_EPS,
    relax_timeout_s: float = 240.0,
    check_posebusters: bool = True,
    xtb_bin: Path | None = None,
    v2_physics: bool = False,
) -> CQMRelaxResult:
    """Execute Stage-4A soft-tethered GFN2-xTB + ALPB(water) heavy-atom + 1st-shell relaxation."""
    t0 = time.perf_counter()
    resolved_xtb = resolve_xtb_bin(xtb_bin)
    p_els, l_els = [sym_for_z(z) for z in pocket.numbers], [sym_for_z(z) for z in lig_numbers]
    p_xyz0, l_xyz0 = pocket.coords_ang.copy(), lig_coords_init.copy()
    n_p, n_tot = len(p_els), len(p_els) + len(l_els)
    tot_chg = int(pocket.charge) + int(lig_charge)
    heavy_0idx = [i for i, z in enumerate(lig_numbers) if z > 1]
    mcs_set = {int(i) for i in (mcs_atom_indices or ())}
    mcs_heavy_0idx = [i for i in heavy_0idx if i in mcs_set]

    init_pb_ok = True
    rec_pdb = pocket.clean_receptor_pdb_path
    if check_posebusters and rec_pdb is not None and rec_pdb.is_file():
        init_neutral = project_heavy_coords_to_smiles_template(
            _update_mol_coords(lig_mol_h, l_xyz0), expected_smiles
        )
        init_pb_ok, _, _ = _run_posebusters_dock(init_neutral, rec_pdb)

    timed_out = False
    raw_opt_xyz: NDArray[np.float64] | None = None
    eff_use_emb = False if v2_physics else use_embedding
    with tempfile.TemporaryDirectory(prefix="ob1_cqm_rel_") as tmp:
        td = Path(tmp)
        write_xyz(td / "init.xyz", p_els + l_els, np.vstack([p_xyz0, l_xyz0]))
        emb_block = (
            write_xtb_embedding_files(
                td, pocket.mm_xyz_ang, pocket.mm_charges_unscreened_e, eps_emb
            )
            if (eff_use_emb and len(pocket.mm_charges_unscreened_e) > 0 and eps_emb > 0.0)
            else ""
        )
        inp_txt = build_cqm_relax_input_text(
            pocket,
            len(l_els),
            mcs_heavy_0idx,
            maxcycle=maxcycle,
            embedding_block=emb_block,
            v2_physics=v2_physics,
        )
        (td / "relax.inp").write_text(inp_txt, encoding="utf-8")
        timed_out = run_xtb_opt_alpb(
            resolved_xtb,
            "init.xyz",
            tot_chg,
            td,
            opt_level="crude",
            input_file="relax.inp",
            timeout_s=relax_timeout_s,
        )
        for cand_name in ("xtbopt.xyz", "xtblast.xyz"):
            if (td / cand_name).is_file():
                _, parsed_xyz = read_xyz(td / cand_name)
                if len(parsed_xyz) == n_tot and np.all(np.isfinite(parsed_xyz)):
                    raw_opt_xyz = parsed_xyz
                    break

    def _result(
        p_c: NDArray[np.float64],
        l_c: NDArray[np.float64],
        mol_c: Chem.Mol,
        h_d: float,
        m_d: float,
        fb: bool,
        reason: str,
        ch_ok: bool,
        pb_ok: bool,
    ) -> CQMRelaxResult:
        dt = round(time.perf_counter() - t0, 3)
        return CQMRelaxResult(
            p_c, l_c, mol_c, round(h_d, 4), round(m_d, 4), timed_out, fb, reason, ch_ok, pb_ok, dt
        )

    def _fallback(reason: str) -> CQMRelaxResult:
        mol_fb = _update_mol_coords(lig_mol_h, l_xyz0)
        ch_ok, _ = verify_3d_stereo_and_sp3(mol_fb, expected_smiles)
        return _result(p_xyz0, l_xyz0, mol_fb, 0.0, 0.0, True, reason, ch_ok, init_pb_ok)

    if raw_opt_xyz is None:
        return _fallback("timeout_no_coords" if timed_out else "xtb_opt_failed")

    p_star, l_star = raw_opt_xyz[:n_p].copy(), raw_opt_xyz[n_p:].copy()
    if pocket.fixed_pocket_1idx:
        fix_0 = [i - 1 for i in pocket.fixed_pocket_1idx]
        p_star[fix_0] = p_xyz0[fix_0]

    ok_bonds, bond_msg = _check_covalent_bonds_intact(lig_mol_h, l_xyz0, l_star)
    if not ok_bonds:
        return _fallback(f"covalent_bond_guard:{bond_msg}")

    heavy_rmsd = _subset_rmsd(l_star, l_xyz0, heavy_0idx)
    mcs_rmsd = _subset_rmsd(l_star, l_xyz0, mcs_heavy_0idx)
    if mcs_heavy_0idx and mcs_rmsd > max_mcs_drift_ang:
        return _fallback(f"mcs_drift_exceeded:{mcs_rmsd:.3f}A")

    mol_star = _update_mol_coords(lig_mol_h, l_star)
    ch_ok, ch_msg = verify_3d_stereo_and_sp3(mol_star, expected_smiles)
    if not ch_ok:
        return _fallback(f"chirality_guard:{ch_msg}")

    full_pb_ok = True
    if check_posebusters and rec_pdb is not None and rec_pdb.is_file():
        star_neutral = project_heavy_coords_to_smiles_template(mol_star, expected_smiles)
        full_pb_ok, _, pb_msg = _run_posebusters_dock(star_neutral, rec_pdb)
        if init_pb_ok and not full_pb_ok:
            return _fallback(f"posebusters_guard:{pb_msg}")

    return _result(p_star, l_star, mol_star, heavy_rmsd, mcs_rmsd, False, "", ch_ok, full_pb_ok)


def compute_obc2_polar_energy_numpy(
    coords_ang: NDArray[np.float64],
    charges_e: NDArray[np.float64],
    radii_ang: NDArray[np.float64],
    screens: NDArray[np.float64],
    *,
    solute_dielectric: float = DEFAULT_FULL_PROTEIN_GB_EPS_IN,
    solvent_dielectric: float = 78.4,
    salt_conc_molar: float = 0.15,
) -> float:
    """Vectorized pure-NumPy analytical Amber ``igb=5`` (OBC2) polar solvation energy (kcal/mol)."""
    if len(charges_e) == 0:
        return 0.0
    coords = np.asarray(coords_ang, dtype=np.float64)
    charges = np.asarray(charges_e, dtype=np.float64)
    rho = np.maximum(0.80, np.asarray(radii_ang, dtype=np.float64))
    rho_tilde = np.maximum(0.40, rho - 0.09)
    s_j = np.asarray(screens, dtype=np.float64) * rho_tilde

    diff = coords[:, None, :] - coords[None, :, :]
    r_mat = np.sqrt(np.sum(diff * diff, axis=2, dtype=np.float64))
    np.fill_diagonal(r_mat, 1e12)

    rho_i = rho_tilde[:, None]
    sj_row = s_j[None, :]
    active = (r_mat < 1e11) & ((r_mat + sj_row) > rho_i)
    l_mat = np.where(active, np.maximum(rho_i, np.abs(r_mat - sj_row)), 1.0)
    u_mat = np.where(active, r_mat + sj_row, 1.0)

    inv_l, inv_u = 1.0 / l_mat, 1.0 / u_mat
    inv_l2, inv_u2 = inv_l * inv_l, inv_u * inv_u
    inv_r = np.where(active, 1.0 / np.maximum(1e-8, r_mat), 0.0)
    partial = (
        (inv_l - inv_u)
        + 0.25 * r_mat * (inv_u2 - inv_l2)
        + 0.5 * inv_r * np.log(l_mat * inv_u)
        + 0.25 * (sj_row * sj_row) * inv_r * (inv_l2 - inv_u2)
    )
    # Exact HCT complete-overlap contribution when atom i lies strictly inside scaled sphere j
    buried = active & ((r_mat + rho_i) < sj_row)
    overlap_extra = np.where(buried, 2.0 * ((1.0 / rho_i) - inv_l), 0.0)
    integ = np.where(active, 0.5 * (partial + overlap_extra), 0.0)
    psi = rho_tilde * np.sum(integ, axis=1, dtype=np.float64)
    tanh_val = np.tanh(psi * (1.0 - 0.8 * psi + 4.85 * psi * psi))
    born_r = 1.0 / np.maximum(1e-4, (1.0 / rho_tilde) - (tanh_val / rho))

    np.fill_diagonal(r_mat, 0.0)
    r2 = r_mat * r_mat
    rb_prod = born_r[:, None] * born_r[None, :]
    f_gb = np.sqrt(r2 + rb_prod * np.exp(-r2 / np.maximum(1e-8, 4.0 * rb_prod)))
    # Amber igb=5 / OpenMM GBSAOBCForce Debye-Huckel salt screening factor (0.73 * kappa_DH)
    kappa = 0.73 * 0.1272 * math.sqrt(salt_conc_molar / 0.15) if salt_conc_molar > 0.0 else 0.0
    prefac = (1.0 / solute_dielectric) - (np.exp(-kappa * f_gb) / solvent_dielectric)
    q_prod = charges[:, None] * charges[None, :]
    return float(
        -0.5
        * COULOMB_KCAL_ANG_E2
        * np.sum(q_prod * prefac / np.maximum(1e-6, f_gb), dtype=np.float64)
    )


def compute_obc2_binding_polar_kcal(
    prot_env: Obc2AtomSet,
    lig_env: Obc2AtomSet,
    *,
    solute_dielectric: float = DEFAULT_FULL_PROTEIN_GB_EPS_IN,
    salt_conc_molar: float = 0.15,
) -> float:
    """Compute ``E_OBC2(P+L) - E_OBC2(P) - E_OBC2(L)`` polar desolvation energy (kcal/mol)."""
    p_xyz, p_q, p_r, p_s = prot_env
    l_xyz, l_q, l_r, l_s = lig_env
    e_pl = compute_obc2_polar_energy_numpy(
        np.vstack([p_xyz, l_xyz]),
        np.concatenate([p_q, l_q]),
        np.concatenate([p_r, l_r]),
        np.concatenate([p_s, l_s]),
        solute_dielectric=solute_dielectric,
        salt_conc_molar=salt_conc_molar,
    )
    e_p = compute_obc2_polar_energy_numpy(
        p_xyz, p_q, p_r, p_s, solute_dielectric=solute_dielectric, salt_conc_molar=salt_conc_molar
    )
    e_l = compute_obc2_polar_energy_numpy(
        l_xyz, l_q, l_r, l_s, solute_dielectric=solute_dielectric, salt_conc_molar=salt_conc_molar
    )
    return float(e_pl - e_p - e_l)


def compute_v2_env_obc2_correction_kcal(
    cut_env: Obc2AtomSet,
    outer_env: Obc2AtomSet,
    lig_env: Obc2AtomSet,
    *,
    solute_dielectric: float = V2_OBC2_SOLUTE_DIELECTRIC,
    ionic_strength_m: float = V2_OBC2_IONIC_STRENGTH_M,
) -> float:
    """Compute intact full-protein+sym OBC2 (eps_in=1.0, I=0.68 M) correction for zero-emb QM."""
    o_xyz, o_q, o_r, o_s = outer_env
    l_xyz, l_q, _, _ = lig_env
    e_coul = 0.0
    if len(o_q) and len(l_q):
        d_raw = np.linalg.norm(o_xyz[:, None, :] - l_xyz[None, :, :], axis=2)
        e_coul = float(
            COULOMB_KCAL_ANG_E2
            * np.sum(np.outer(o_q, l_q) / np.maximum(V2_COULOMB_DIST_FLOOR_ANG, d_raw))
        )
    ddg_cut = compute_obc2_binding_polar_kcal(
        cut_env, lig_env, solute_dielectric=solute_dielectric, salt_conc_molar=0.0
    )
    c_xyz, c_q, c_r, c_s = cut_env
    full_env: Obc2AtomSet = (
        (
            np.vstack([c_xyz, o_xyz]),
            np.concatenate([c_q, o_q]),
            np.concatenate([c_r, o_r]),
            np.concatenate([c_s, o_s]),
        )
        if len(o_q)
        else cut_env
    )
    ddg_full = compute_obc2_binding_polar_kcal(
        full_env, lig_env, solute_dielectric=solute_dielectric, salt_conc_molar=ionic_strength_m
    )
    return float(e_coul + ddg_full - ddg_cut)


def compute_free_ligand_alpb_minimum(
    lig_numbers: tuple[int, ...],
    lig_coords_init: NDArray[np.float64],
    lig_charge: int,
    *,
    xtb_bin: Path,
    timeout_s: int = 120,
) -> float | None:
    """Optimize isolated ligand ``L_aq_min`` in GFN2-xTB + ALPB(water) for strain reference."""
    l_els = [sym_for_z(z) for z in lig_numbers]
    with tempfile.TemporaryDirectory(prefix="ob1_freelig_") as tmp:
        td = Path(tmp)
        write_xyz(td / "free.xyz", l_els, lig_coords_init)
        run_xtb_opt_alpb(
            xtb_bin, "free.xyz", lig_charge, td, opt_level="normal", timeout_s=float(timeout_s)
        )
        opt_name = "xtbopt.xyz" if (td / "xtbopt.xyz").is_file() else "free.xyz"
        ok, e_eh, _, _, _ = run_xtb_sp_detailed(
            xtb_bin, opt_name, lig_charge, td, alpb_solvent="water", timeout_s=timeout_s
        )
        return e_eh if ok else None
