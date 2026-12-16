# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
r"""Soak-assembly parsing, Patch 1b mixed MMFF94s/AMBER14 relief, and charge-invariant SuCOS.

Provides AMBER14/TIP3P soak-shell parsing (`load_amber14_params`, `parse_soak_pdb_atoms`),
standalone mixed-potential relief (`relax_ligand_in_soak_mmff94s`, Engine `E1`: intramolecular
RDKit `MMFF94s` + intermolecular AMBER14/TIP3P LJ 12-6 & softened Coulomb
$\varepsilon_{\text{eff}}(r) = 4r + 1.44/r$, $C^2$ quintic `[7.5, 8.5] A` switching, MMFF94s
polar-H LJ floor `2.3286 A` / `0.021574 kcal/mol` before `DARAD=0.80`/`DAEPS=0.50`, padded
`x_h0 +/- 11.0 A` neighbor box, symmetric `1.55/1.85 A` H-walls, harmonic `tether_wall_a=0.0`
default), and `compute_sucos_charge_invariant`.

Note:
    Stage-08 production (`scripts/select_and_assemble.py`) ONLY imports
    `compute_sucos_charge_invariant` from this module; it does not call
    `relax_ligand_in_soak_mmff94s` (all 73 soaked complexes in `submission.zip` used Stage-08's
    separate all-MMFF94s shell engine `E2`). `relax_ligand_in_soak_mmff94s` is called only by
    `scripts/build_fragment_merges.py` (A5 Recovery Step 4).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures, rdShapeHelpers
from rdkit.Chem.FeatMaps import FeatMaps
from rdkit.Geometry import Point3D

from scienting.openbind1.prep._soak_potential import (
    COULOMB_SOFT_PREFACTOR,
    COULOMB_SOFT_R2_A2,
    H_WALL_DA_FLOOR_A,
    H_WALL_K_KCAL,
    H_WALL_NONDA_FLOOR_A,
    MMFF_DAEPS,
    MMFF_DARAD,
    POLAR_H_LJ_EPS_KCAL,
    POLAR_H_LJ_SIGMA_A,
    SOAK_CUTOFF_A,
    SOAK_NEIGHBOR_PAD_A,
    SOAK_SWITCH_ON_A,
    _eval_heavy_tether_energy_and_grad,
    _eval_soak_interaction_energy_and_grad,
    _eval_steric_walls_energy_and_grad,
    _make_soak_meta,
    _precompute_soak_pair_tables,
)
from scienting.openbind1.prep._soak_roles import (
    AMBER14_DATA_DIR,
    ELEM_LJ_FALLBACK,
    ELEM_RVDW,
    _classify_lig_hbond_roles,
    _classify_rec_hbond_roles,
    _extract_lig_mmff_nb,
    load_amber14_params,
    parse_soak_pdb_atoms,
)
from scienting.openbind1.prep.lbfgsb import _numpy_lbfgsb_minimize

__all__ = [
    "AMBER14_DATA_DIR",
    "COULOMB_SOFT_PREFACTOR",
    "COULOMB_SOFT_R2_A2",
    "ELEM_LJ_FALLBACK",
    "ELEM_RVDW",
    "H_WALL_DA_FLOOR_A",
    "H_WALL_K_KCAL",
    "H_WALL_NONDA_FLOOR_A",
    "MMFF_DAEPS",
    "MMFF_DARAD",
    "POLAR_H_LJ_EPS_KCAL",
    "POLAR_H_LJ_SIGMA_A",
    "SOAK_CUTOFF_A",
    "SOAK_NEIGHBOR_PAD_A",
    "SOAK_SWITCH_ON_A",
    "compute_sucos_charge_invariant",
    "load_amber14_params",
    "parse_soak_pdb_atoms",
    "relax_ligand_in_soak_mmff94s",
]

_EZ_E = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
_EZ_Z = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
_FEAT_FACTORY: Any = None


def _check_3d_stereo(
    mol_3d: Chem.Mol,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    conf_id: int = -1,
) -> tuple[bool, list[int]]:
    """Verify 3D CIP chirality (non-legacy) and E/Z parity; return `(valid, inverted_atoms)`."""
    m = Chem.Mol(mol_3d)
    if conf_id >= 0:
        c = Chem.Conformer(mol_3d.GetConformer(conf_id))
        m.RemoveAllConformers()
        m.AddConformer(c, assignId=True)
    m = Chem.RemoveAllHs(m)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    found_cip = dict(
        Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)  # type: ignore[no-untyped-call]
    )
    bad_atoms = [idx for idx, exp in expected_cip.items() if found_cip.get(idx) != exp]
    ez_ok = True
    for b in m.GetBonds() if expected_ez else ():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            key = (
                min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            )
            if key in expected_ez:
                st = b.GetStereo()
                got = "E" if st in _EZ_E else ("Z" if st in _EZ_Z else "NONE")
                ez_ok = ez_ok and (got == expected_ez[key])
    return (len(bad_atoms) == 0 and ez_ok), bad_atoms


def relax_ligand_in_soak_mmff94s(
    mol_noh: Chem.Mol,
    soak_data: dict[str, Any],
    *,
    e_unconstrained: float,
    expected_cip: dict[int, str],
    expected_ez: dict[tuple[int, int], str],
    k_tether: float = 12.0,
    tether_wall_a: float = 0.0,
    vdw_ratio_target: float = 0.82,
    k_vdw_wall: float = 180.0,
    max_iters: int = 160,
    use_protein_field: bool = True,
) -> tuple[Chem.Mol, dict[str, Any]]:
    r"""Tethered mixed MMFF94s/AMBER14 soak relief (Patch 1b) inside `receptors_soak_ph48/`.

    Minimizes intramolecular `MMFF94s` + intermolecular AMBER14/TIP3P LJ 12-6 and softened
    Coulomb ($\varepsilon_{\text{eff}}(r) = 4r + 1.44/r$) with $C^2$ quintic `[7.5, 8.5] A`
    switching, MMFF94s polar-H LJ floor before `DARAD=0.80`/`DAEPS=0.50`, padded `x_h0 +/- 11.0 A`
    neighbor box, symmetric `1.55/1.85 A` H-walls, and harmonic (`tether_wall_a=0.0` default) or
    opt-in flat-bottom (`tether_wall_a > 0`) tether. Unused by Stage-08 production.
    """
    t0 = time.perf_counter()
    mol_work = Chem.RemoveAllHs(Chem.Mol(mol_noh))
    n_heavy = mol_work.GetNumAtoms()
    x0_heavy = np.asarray(mol_work.GetConformer().GetPositions(), dtype=np.float64)
    bu = np.asarray([b.GetBeginAtomIdx() for b in mol_work.GetBonds()], dtype=np.int64)
    bv = np.asarray([b.GetEndAtomIdx() for b in mol_work.GetBonds()], dtype=np.int64)
    init_bonds = np.linalg.norm(x0_heavy[bu] - x0_heavy[bv], axis=1) if len(bu) else np.empty(0)

    mol_h = Chem.AddHs(mol_work, addCoords=True)
    n_atoms = mol_h.GetNumAtoms()
    conf_h = mol_h.GetConformer()
    conf_h.SetId(0)
    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")  # type: ignore[attr-defined]
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props) if props is not None else None  # type: ignore[attr-defined]
    if ff is None:
        ff = AllChem.UFFGetMoleculeForceField(mol_h)  # type: ignore[attr-defined]
    if ff is None:
        return Chem.Mol(mol_work), _make_soak_meta(
            relaxed_ok=False,
            e_inter=0.0,
            e_strain=0.0,
            disp_rmsd=0.0,
            max_stretch=0.0,
            stereo_ok=True,
            iters=0,
            evals=0,
            conv=False,
            t0=t0,
        )

    z_arr = np.asarray(
        [mol_h.GetAtomWithIdx(i).GetAtomicNum() for i in range(n_atoms)], dtype=np.int64
    )
    heavy_idx, h_idx = np.flatnonzero(z_arr > 1), np.flatnonzero(z_arr <= 1)
    lig_q, lig_sig, lig_eps, lig_rvdw = _extract_lig_mmff_nb(mol_h, props)
    lig_pol_h, lig_acc = _classify_lig_hbond_roles(mol_h, props)
    x_h0 = np.asarray(conf_h.GetPositions(), dtype=np.float64)

    all_rec_xyz = soak_data["xyz"]
    lo, hi = x_h0.min(axis=0) - SOAK_NEIGHBOR_PAD_A, x_h0.max(axis=0) + SOAK_NEIGHBOR_PAD_A
    near = np.all((all_rec_xyz >= lo) & (all_rec_xyz <= hi), axis=1)
    rec_xyz = all_rec_xyz[near]
    rec_q, rec_sig, rec_eps = soak_data["q"][near], soak_data["sig"][near], soak_data["eps"][near]
    rec_heavy_mask = soak_data["is_heavy"][near]
    rec_heavy_idx, rec_h_idx = np.flatnonzero(rec_heavy_mask), np.flatnonzero(~rec_heavy_mask)
    rec_heavy_xyz, rec_h_xyz = rec_xyz[rec_heavy_idx], rec_xyz[rec_h_idx]
    if "elems" in soak_data and "anames" in soak_data:
        rec_res = soak_data["resnames"][near] if "resnames" in soak_data else None
        rec_pol_h, rec_acc = _classify_rec_hbond_roles(
            soak_data["elems"][near], soak_data["anames"][near], rec_q, rec_res
        )
    else:
        rec_pol_h = np.zeros(len(rec_xyz), dtype=bool)
        rec_acc = np.zeros(len(rec_xyz), dtype=bool)

    ii, jj = np.triu_indices(n_heavy, k=1)
    nb_mask = Chem.GetDistanceMatrix(mol_work)[ii, jj] >= 3.0
    hi_i, hi_j = heavy_idx[ii[nb_mask]], heavy_idx[jj[nb_mask]]
    rsum_hh = lig_rvdw[heavy_idx][:, None] + soak_data["rvdw"][near][rec_heavy_idx][None, :]
    tables = _precompute_soak_pair_tables(
        lig_q,
        lig_sig,
        lig_eps,
        rec_q,
        rec_sig,
        rec_eps,
        lig_is_polar_h=lig_pol_h,
        lig_is_acceptor=lig_acc,
        rec_is_polar_h=rec_pol_h,
        rec_is_acceptor=rec_acc,
    )
    is_da = tables["is_da"]
    h_floor_lh = np.where(
        is_da[np.ix_(h_idx, rec_heavy_idx)], H_WALL_DA_FLOOR_A, H_WALL_NONDA_FLOOR_A
    )
    h_floor_lH = np.where(
        is_da[np.ix_(heavy_idx, rec_h_idx)], H_WALL_DA_FLOOR_A, H_WALL_NONDA_FLOOR_A
    )
    n_evals = 0

    def _obj_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal n_evals
        n_evals += 1
        pos = x_flat.tolist()
        e_ff = float(ff.CalcEnergy(pos))
        g_ff = np.asarray(ff.CalcGrad(pos), dtype=np.float64).reshape(n_atoms, 3)
        if not math.isfinite(e_ff) or not np.all(np.isfinite(g_ff)):
            return 1e12, np.zeros(n_atoms * 3, dtype=np.float64)
        x = x_flat.reshape(n_atoms, 3)
        e_tot, grad = e_ff, g_ff.copy()
        if k_tether > 0.0:
            e_t, g_t = _eval_heavy_tether_energy_and_grad(
                x[heavy_idx], x0_heavy, k_tether, tether_wall_a
            )
            e_tot += e_t
            grad[heavy_idx] += g_t
        if use_protein_field and len(rec_xyz) > 0:
            e_pf, g_pf = _eval_soak_interaction_energy_and_grad(x, rec_xyz, tables)
            e_tot += e_pf
            grad += g_pf
        e_w, g_w = _eval_steric_walls_energy_and_grad(
            x,
            heavy_idx,
            h_idx,
            rec_heavy_xyz,
            rec_h_xyz,
            rsum_hh,
            h_floor_lh,
            h_floor_lH,
            hi_i,
            hi_j,
            vdw_ratio_target,
            k_vdw_wall,
        )
        return e_tot + e_w, (grad + g_w).ravel()

    x_opt_flat, _, lbfgs_conv, lbfgs_iters = _numpy_lbfgsb_minimize(
        _obj_and_grad, x_h0.ravel(), max_iters=max_iters
    )
    x_opt = x_opt_flat.reshape(n_atoms, 3)
    if not np.all(np.isfinite(x_opt)):
        x_opt = x_h0
    for i in range(n_atoms):
        conf_h.SetAtomPosition(
            i, Point3D(float(x_opt[i, 0]), float(x_opt[i, 1]), float(x_opt[i, 2]))
        )

    e_strain = max(0.0, float(ff.CalcEnergy(x_opt.ravel().tolist())) - float(e_unconstrained))
    e_inter, _ = _eval_soak_interaction_energy_and_grad(x_opt, rec_xyz, tables)
    mol_out = Chem.RemoveAllHs(mol_h)
    st_ok, _ = _check_3d_stereo(mol_out, expected_cip, expected_ez)
    x1_heavy = x_opt[heavy_idx]
    disp_rmsd = float(np.sqrt(np.mean(np.sum((x1_heavy - x0_heavy) ** 2, axis=1))))
    max_stretch = (
        float(np.max(np.abs(np.linalg.norm(x1_heavy[bu] - x1_heavy[bv], axis=1) - init_bonds)))
        if len(bu)
        else 0.0
    )
    if not st_ok:
        mol_out, disp_rmsd, max_stretch = Chem.Mol(mol_work), 0.0, 0.0
        e_strain = max(0.0, float(ff.CalcEnergy(x_h0.ravel().tolist())) - float(e_unconstrained))
        e_inter, _ = _eval_soak_interaction_energy_and_grad(x_h0, rec_xyz, tables)
        st_ok, _ = _check_3d_stereo(mol_out, expected_cip, expected_ez)

    return mol_out, _make_soak_meta(
        relaxed_ok=st_ok,
        e_inter=e_inter,
        e_strain=e_strain,
        disp_rmsd=disp_rmsd,
        max_stretch=max_stretch,
        stereo_ok=st_ok,
        iters=lbfgs_iters,
        evals=n_evals,
        conv=lbfgs_conv,
        t0=t0,
    )


def _get_feat_factory() -> Any:
    global _FEAT_FACTORY
    if _FEAT_FACTORY is None:
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FEAT_FACTORY = ChemicalFeatures.BuildFeatureFactory(fdef)  # type: ignore[attr-defined]
    return _FEAT_FACTORY


def compute_sucos_charge_invariant(
    pose_mol: Chem.Mol,
    tmpl_mol: Chem.Mol,
    canonical_neutral_smiles: str,
) -> float:
    """Compute charge-invariant SuCOS (`0.5*FeatMap + 0.5*ShapeTanimoto`) vs template."""
    pose_noh, tmpl_noh = Chem.RemoveAllHs(Chem.Mol(pose_mol)), Chem.RemoveAllHs(Chem.Mol(tmpl_mol))
    canon_raw = Chem.MolFromSmiles(canonical_neutral_smiles)
    canon = Chem.RemoveAllHs(canon_raw) if canon_raw is not None else None
    eval_mol = pose_noh
    if (
        canon is not None
        and canon.GetNumAtoms() == pose_noh.GetNumAtoms()
        and pose_noh.GetNumConformers() > 0
    ):
        try:
            from scienting.openbind1.scoring import _neutralize_protonation_heavy

            match: tuple[int, ...] = ()
            try:
                q_n = _neutralize_protonation_heavy(canon)
                p_n = _neutralize_protonation_heavy(pose_noh)
                match = p_n.GetSubstructMatch(q_n, useChirality=True)
                if len(match) != canon.GetNumAtoms():
                    match = p_n.GetSubstructMatch(q_n, useChirality=False)
            except Exception:
                match = ()
            if len(match) != canon.GetNumAtoms():
                q_c, p_c = Chem.RWMol(canon), Chem.RWMol(pose_noh)
                for m_tmp in (q_c, p_c):
                    for a in m_tmp.GetAtoms():
                        a.SetFormalCharge(0)
                        a.SetNumExplicitHs(0)
                        a.SetIsAromatic(False)
                    for b in m_tmp.GetBonds():
                        b.SetBondType(Chem.BondType.SINGLE)
                        b.SetIsAromatic(False)
                match = p_c.GetMol().GetSubstructMatch(q_c.GetMol())
            if len(match) == canon.GetNumAtoms():
                mapped = Chem.Mol(canon)
                mapped.RemoveAllConformers()
                src_conf, new_conf = pose_noh.GetConformer(), Chem.Conformer(mapped.GetNumAtoms())
                new_conf.SetId(0)
                for c_idx, p_idx in enumerate(match):
                    pt = src_conf.GetAtomPosition(int(p_idx))
                    new_conf.SetAtomPosition(c_idx, Point3D(float(pt.x), float(pt.y), float(pt.z)))
                mapped.AddConformer(new_conf, assignId=True)
                Chem.SanitizeMol(mapped)
                eval_mol = mapped
        except Exception:
            eval_mol = pose_noh

    fgen = _get_feat_factory()
    fams = ("Donor", "Acceptor", "Aromatic", "Hydrophobe", "PosIonizable", "NegIonizable")
    feats_p = [f for f in fgen.GetFeaturesForMol(eval_mol) if f.GetFamily() in fams]
    feats_t = [f for f in fgen.GetFeaturesForMol(tmpl_noh) if f.GetFamily() in fams]
    if feats_p and feats_t:
        fmp = {k: FeatMaps.FeatMapParams() for k in fgen.GetFeatureFamilies()}
        fm: Any = FeatMaps.FeatMap(feats=feats_t, weights=[1.0] * len(feats_t), params=fmp)  # type: ignore[no-untyped-call]
        fm.scoreMode = FeatMaps.FeatMapScoreMode.Best
        fm_score = float(fm.ScoreFeats(feats_p)) / float(max(len(feats_p), len(feats_t), 1))
    else:
        fm_score = 0.0
    try:
        shape_sim = 1.0 - float(rdShapeHelpers.ShapeTanimotoDist(eval_mol, tmpl_noh))
    except Exception:
        shape_sim = 0.0
    return round(float(0.5 * fm_score + 0.5 * shape_sim), 4)
