# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Structural evaluation, stereo parity auditing, and pose error decomposition."""

from __future__ import annotations

import math
import zipfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem, RDLogger

from scienting.openbind1 import scoring
from scienting.openbind1._resonance_core import (
    DEFAULT_MAX_AUTOMORPHISM_MATCHES,
    _resonance_symmetrize_mol,
)
from scienting.openbind1.pocket_prior.featurizer import measure_receptor_quadrant
from scienting.openbind1.postmortem import types as pm_types
from scienting.openbind1.postmortem.types import PostmortemError, TargetEvalRecord
from scienting.openbind1.structure_analysis import alignment as sa_align
from scienting.openbind1.structure_analysis import geometry as sa_geom
from scienting.openbind1.structure_analysis import types as sa_types

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
_Block = tuple[FloatArray, BoolArray, FloatArray | None, BoolArray | None, FloatArray, BoolArray]
_WORKER_REF_7H2O: sa_align.ReferenceFrame7H2O | None = None


def _nonchiral_matches(
    query: Chem.Mol, target: Chem.Mol, *, max_matches: int = DEFAULT_MAX_AUTOMORPHISM_MATCHES
) -> tuple[tuple[int, ...], ...]:
    """Return resonance-symmetrized non-chiral graph matches of ``query`` onto ``target``."""
    for neutralize in (False, True):
        try:
            q_m = scoring._neutralize_protonation_heavy(query) if neutralize else query
            t_m = scoring._neutralize_protonation_heavy(target) if neutralize else target
            q_s, t_s = _resonance_symmetrize_mol(q_m), _resonance_symmetrize_mol(t_m)
        except (ValueError, RuntimeError):
            return ()
        if q_s.GetNumAtoms() != t_s.GetNumAtoms():
            return ()
        if raw := t_s.GetSubstructMatches(
            q_s, uniquify=False, useChirality=False, maxMatches=max_matches
        ):
            if len(raw) >= max_matches:
                raise PostmortemError(f"Non-chiral automorphism count hit ceiling ({max_matches})")
            return tuple(tuple(int(i) for i in m) for m in raw)
    return ()


def _classify_stereo(
    inp_mol: Chem.Mol, ref_h: Chem.Mol, pred_h: Chem.Mol, inp_vs_ref: tuple[tuple[int, ...], ...]
) -> tuple[bool, str, str, str, str]:
    """Compare input, predicted, and crystal CIP centers independently of prediction parity."""
    find_c: Any = Chem.FindMolChiralCenters
    inp_c: list[tuple[int, str]] = list(find_c(inp_mol, includeUnassigned=False))
    pred_c: list[tuple[int, str]] = list(find_c(pred_h, includeUnassigned=False))
    ref_c: list[tuple[int, str]] = list(find_c(ref_h, includeUnassigned=False))
    inp_s, pred_s, ref_s = (
        ";".join(f"{i}:{lb}" for i, lb in sorted(cs)) for cs in (inp_c, pred_c, ref_c)
    )
    if inp_vs_ref:
        return True, "none", inp_s, pred_s, ref_s
    if not inp_c:
        return False, "cis_trans_ring_inversion", inp_s, pred_s, ref_s
    rmap, m_all = dict(ref_c), _nonchiral_matches(inp_mol, ref_h)
    diff = (
        min(sum(1 for i, lb in inp_c if rmap.get(m[i]) != lb) for m in m_all)
        if m_all
        else sum(1 for i, lb in inp_c if rmap.get(i) != lb)
    )
    if diff == 0:
        return False, "cis_trans_ring_inversion", inp_s, pred_s, ref_s
    kind = "enantiomer_inversion" if diff == len(inp_c) else "diastereomer_inversion"
    return False, kind, inp_s, pred_s, ref_s


def _res_pred_coords(
    pr: gemmi.Residue | None,
    heavy: list[gemmi.Atom],
    tr: gemmi.Transform,
    smap: dict[str, str] | None = None,
) -> tuple[FloatArray, BoolArray]:
    """Extract superposed predicted residue heavy-atom coordinates with optional atom swaps."""
    pts, val = np.zeros((len(heavy), 3), dtype=np.float64), np.zeros(len(heavy), dtype=bool)
    if pr is not None:
        for i, a in enumerate(heavy):
            tn = smap.get(a.name, a.name) if smap is not None else a.name
            if tn in pr:
                pp = tr.apply(pr[tn][0].pos)
                pts[i], val[i] = [pp.x, pp.y, pp.z], True
    return pts, val


def _score_matches(
    ref_clean: gemmi.Structure,
    ref_lig: FloatArray,
    pred_lig: FloatArray,
    tr: gemmi.Transform,
    aligned_pairs: list[tuple[gemmi.Residue, gemmi.Residue]],
    matches: tuple[tuple[int, ...], ...],
) -> tuple[float, float, tuple[int, ...]]:
    """Compute exact OpenStructure-aligned BiSyRMSD, best match, and lDDT-PLI over ``matches``."""
    best_m = min(matches, key=lambda m: float(np.sum((pred_lig[list(m)] - ref_lig) ** 2)))
    best_rmsd = float(np.sqrt(np.mean(np.sum((pred_lig[list(best_m)] - ref_lig) ** 2, axis=1))))
    ref_ns2b, ref_ns3 = scoring._get_polymer_residue_lists(ref_clean[0], ref_lig_coords=ref_lig)
    amap = {id(rr): pr for rr, pr in aligned_pairs}
    rad, thrs = scoring.LDDT_INCLUSION_RADIUS, scoring.LDDT_THRESHOLDS
    blocks: list[_Block] = []
    for rr in ref_ns2b + ref_ns3:
        heavy = [a for a in rr.first_conformer() if a.element.name not in ("H", "D")]
        if not heavy:
            continue
        r_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in heavy], dtype=np.float64)
        d_ref = np.linalg.norm(r_pts[:, None, :] - ref_lig[None, :, :], axis=2)
        m_ref, pr = d_ref <= rad, amap.get(id(rr))
        p_pts, p_val = _res_pred_coords(pr, heavy, tr)
        if not bool(np.any(m_ref)):
            if not bool(np.any(p_val)):
                continue
            d_any = np.linalg.norm(p_pts[p_val, None, :] - pred_lig[None, :, :], axis=2)
            if not bool(np.any(d_any <= rad)):
                continue
        p_sw, v_sw = None, None
        sw = scoring._SYMMETRIC_SIDECHAIN_SWAPS.get(scoring._std_aa_name(rr.name))
        if pr is not None and sw is not None:
            smap = dict(sw) | {b: a for a, b in sw}
            if any(a.name in smap for a in heavy):
                p_sw, v_sw = _res_pred_coords(pr, heavy, tr, smap)
        blocks.append((p_pts, p_val, p_sw, v_sw, d_ref, m_ref))
    if not blocks:
        return best_rmsd, 0.0, best_m

    def _dmat(pts: FloatArray, val: BoolArray, mapped: FloatArray) -> FloatArray:
        d = np.linalg.norm(pts[:, None, :] - mapped[None, :, :], axis=2)
        return d if bool(np.all(val)) else np.where(val[:, None], d, np.inf)

    best_lddt, n_thr = 0.0, float(len(thrs))
    for m in matches:
        mapped, preserved, total_p = pred_lig[list(m)], 0.0, 0
        for p_pts, p_val, p_sw, v_sw, d_ref, m_ref in blocks:
            d_p = _dmat(p_pts, p_val, mapped)
            m_res = m_ref | (d_p <= rad)
            if (n_p := int(np.sum(m_res))) == 0:
                continue
            total_p += n_p
            hits = sum(float(np.sum(np.abs(d_p[m_res] - d_ref[m_res]) < t)) for t in thrs)
            if p_sw is not None and v_sw is not None:
                d_s = _dmat(p_sw, v_sw, mapped)
                sw_h = sum(float(np.sum(np.abs(d_s[m_res] - d_ref[m_res]) < t)) for t in thrs)
                hits = max(hits, sw_h)
            preserved += hits
        if total_p > 0:
            best_lddt = max(best_lddt, preserved / (n_thr * float(total_p)))
    return best_rmsd, best_lddt, best_m


def _compute_pocket_errors(
    ref_clean: gemmi.Structure,
    ref_lig: FloatArray,
    r_tr: FloatArray,
    t_tr: FloatArray,
    aligned_pairs: list[tuple[gemmi.Residue, gemmi.Residue]],
    ref_7h2o: sa_align.ReferenceFrame7H2O,
    target_id: str,
) -> tuple[float, float, float | None, float | None, float | None]:
    """Compute superposed pocket CA/heavy RMSD, Tyr161 OH, Asp129 OD, and Loop157-159 CA errors."""
    units = sa_align.find_protease_units(ref_clean, ref_7h2o)
    if not units:
        raise PostmortemError(f"No canonical ZIKV protease unit found for {target_id}")
    _ud = scoring._chain_min_dist_to_points
    unit = min(units, key=lambda u: _ud([*u["m_a"].values(), *u["m_b"].values()], ref_lig))
    amap_id = {id(rr): pr for rr, pr in aligned_pairs}
    ns2b_0, ns3_0 = sa_types.CANONICAL_NS2B_RANGE[0], sa_types.CANONICAL_NS3_RANGE[0]
    canon = {
        (ch, st + off): (rr, pr)
        for ch, st, umap in (("A", ns2b_0, unit["m_a"]), ("B", ns3_0, unit["m_b"]))
        for off, rr in umap.items()
        if (pr := amap_id.get(id(rr))) is not None
    }
    sel = sa_align.select_best_altloc_heavy_atoms
    ca_sq, hv_sq, lp_sq = list[float](), list[float](), list[float]()
    tyr_err: float | None = None
    asp_err: float | None = None
    for rk in sa_types.ORTHOSTERIC_POCKET_RESIDUES:
        if (pair := canon.get(rk)) is None:
            continue
        rr, pr = pair
        r_at = {an: xyz for an, (xyz, _, _, _) in sel(rr).items()}
        p_tr = {an: (x @ r_tr.T + t_tr, el, b, oc) for an, (x, el, b, oc) in sel(pr).items()}
        p_c = sa_geom.canonicalize_symmetric_sidechain_atoms(rr.name, p_tr, r_at)
        if "CA" in r_at and "CA" in p_c:
            ca_sq.append(float(np.sum((p_c["CA"][0] - r_at["CA"]) ** 2)))
        hv_sq.extend(float(np.sum((p_c[a][0] - rx) ** 2)) for a, rx in r_at.items() if a in p_c)
        if rk == ("B", 161) and "OH" in r_at and "OH" in p_c:
            tyr_err = float(np.linalg.norm(p_c["OH"][0] - r_at["OH"]))
        if rk == ("B", 129) and {"OD1", "OD2"} <= r_at.keys() and {"OD1", "OD2"} <= p_c.keys():
            od_sq = sum(float(np.sum((p_c[a][0] - r_at[a]) ** 2)) for a in ("OD1", "OD2"))
            asp_err = math.sqrt(0.5 * od_sq)
    for rn in pm_types.LOOP157_159_RESSEQS:
        if (pair := canon.get(("B", rn))) is not None and "CA" in pair[0] and "CA" in pair[1]:
            rp, pp = pair[0]["CA"][0].pos, pair[1]["CA"][0].pos
            p_vec = np.array([pp.x, pp.y, pp.z], dtype=np.float64) @ r_tr.T + t_tr
            r_vec = np.array([rp.x, rp.y, rp.z], dtype=np.float64)
            lp_sq.append(float(np.sum((p_vec - r_vec) ** 2)))
    if not ca_sq or not hv_sq:
        raise PostmortemError(f"No aligned orthosteric pocket atoms found for {target_id}")
    ca_r, hv_r = math.sqrt(float(np.mean(ca_sq))), math.sqrt(float(np.mean(hv_sq)))
    return ca_r, hv_r, tyr_err, asp_err, (math.sqrt(float(np.mean(lp_sq))) if lp_sq else None)


def evaluate_target_complex(
    *,
    target_id: str,
    smiles: str,
    ref_pdb_text: str,
    pred_pdb_text: str,
    ref_7h2o: sa_align.ReferenceFrame7H2O,
) -> TargetEvalRecord:
    """Evaluate one predicted complex against its unblinded crystal structure."""
    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    try:
        ref_clean = gemmi.read_pdb_string(ref_pdb_text)
        pred_clean = gemmi.read_pdb_string(pred_pdb_text)
    except Exception as err:
        raise PostmortemError(f"Failed to parse PDB text for {target_id}: {err}") from err
    if len(ref_clean) == 0 or len(pred_clean) == 0:
        raise PostmortemError(f"Empty PDB model encountered for {target_id}")
    for st in (ref_clean, pred_clean):
        st.remove_alternative_conformations()
        for ch in st[0]:
            for res in ch:
                if (std := scoring._std_aa_name(res.name)) != res.name:
                    res.name = std
    if (input_raw := Chem.MolFromSmiles(smiles)) is None:
        raise PostmortemError(f"Invalid input SMILES for {target_id}")
    input_mol = Chem.RemoveAllHs(input_raw)
    Chem.AssignStereochemistry(input_mol, cleanIt=True, force=True)
    try:
        ext = scoring.extract_ligand_mol_from_structure
        ref_mol, ref_lig_raw = ext(ref_clean, "LIG", smiles)
        pred_mol, pred_lig_raw = ext(pred_clean, "LIG", smiles)
    except (ValueError, RuntimeError) as err:
        raise PostmortemError(f"Failed ligand extraction for {target_id}: {err}") from err

    ref_lig = np.asarray(ref_lig_raw, dtype=np.float64)
    pred_raw = np.asarray(pred_lig_raw, dtype=np.float64)
    if not (np.all(np.isfinite(ref_lig)) and np.all(np.isfinite(pred_raw))):
        raise PostmortemError(f"Non-finite ligand coordinates for {target_id}")
    tr, aligned_pairs = scoring._binding_site_superpose(
        ref_clean, pred_clean, ref_lig, bs_radius=4.0, pred_lig_coords=pred_raw
    )
    r_tr = np.array(tr.mat.tolist(), dtype=np.float64)
    t_tr = np.array([tr.vec.x, tr.vec.y, tr.vec.z], dtype=np.float64)
    pred_lig = pred_raw @ r_tr.T + t_tr
    chiral_m = scoring._get_chiral_symmetry_matches(ref_mol, pred_mol)
    nonchiral_m = _nonchiral_matches(ref_mol, pred_mol)
    inp_vs_ref = scoring._get_chiral_symmetry_matches(input_mol, ref_mol)
    inp_vs_pred = scoring._get_chiral_symmetry_matches(input_mol, pred_mol)
    if not (chiral_m or nonchiral_m):
        raise PostmortemError(f"Zero ligand graph matches for {target_id}")
    used_fb = (not bool(chiral_m)) and (not bool(inp_vs_ref)) and bool(inp_vs_pred)
    if chiral_m:
        bisy_v, pli_v, best_m = _score_matches(
            ref_clean, ref_lig, pred_lig, tr, aligned_pairs, chiral_m
        )
        bisy_c, pli_c = bisy_v, pli_v
    elif used_fb:
        bisy_v, pli_v, best_m = _score_matches(
            ref_clean, ref_lig, pred_lig, tr, aligned_pairs, nonchiral_m
        )
        bisy_c, pli_c = pm_types.CHIRAL_FALLBACK_PENALTY_RMSD_A, 0.0
    else:
        best_m = min(nonchiral_m, key=lambda m: float(np.sum((pred_lig[list(m)] - ref_lig) ** 2)))
        bisy_v = bisy_c = pm_types.CHIRAL_FALLBACK_PENALTY_RMSD_A
        pli_v = pli_c = 0.0
    lddt_lp = float(
        scoring.compute_lddt_lp(ref_clean, pred_clean, ref_mol=ref_mol, pred_mol=pred_mol)
    )
    ok_st, mm_type, inp_c, pred_c, ref_c = _classify_stereo(
        input_mol, ref_mol, pred_mol, inp_vs_ref
    )

    mapped = pred_lig[list(best_m)]
    c_p, c_q = np.mean(mapped, axis=0), np.mean(ref_lig, axis=0)
    c_shift = float(np.linalg.norm(c_p - c_q))
    if ref_lig.shape[0] >= 3:
        r_lig, _, int_rmsd = sa_geom.kabsch_superpose(mapped, ref_lig)
        p_cent = mapped - c_p
        rot_comp = float(np.sqrt(np.mean(np.sum((p_cent @ r_lig.T - p_cent) ** 2, axis=1))))
    else:
        int_rmsd = 0.0
        rot_comp = float(np.sqrt(np.mean(np.sum(((mapped - c_p) - (ref_lig - c_q)) ** 2, axis=1))))
    p_ca, p_hv, tyr_e, asp_e, lp_ca = _compute_pocket_errors(
        ref_clean, ref_lig, r_tr, t_tr, aligned_pairs, ref_7h2o, target_id
    )
    try:
        sub_q, sub_tyr, sub_asp = measure_receptor_quadrant(pred_clean, ref_7h2o)
    except Exception as err:
        raise PostmortemError(f"Failed submitted quadrant measurement for {target_id}") from err
    sub_y, sub_d, _ = sa_geom.classify_quadrant(tyr161_oh_shift_a=sub_tyr, asp129_chi1_deg=sub_asp)

    return TargetEvalRecord(
        target_id=target_id,
        bisy_rmsd_a=round(bisy_v, 6),
        lddt_pli=round(pli_v, 6),
        lddt_lp=round(lddt_lp, 6),
        bisy_rmsd_chiral_a=round(bisy_c, 6),
        lddt_pli_chiral=round(pli_c, 6),
        used_nonchiral_fallback=used_fb,
        n_chiral_matches=len(chiral_m),
        n_nonchiral_matches=len(nonchiral_m),
        crystal_matches_input_stereo=ok_st,
        crystal_stereo_mismatch_type=mm_type,
        input_cip_str=inp_c,
        pred_cip_str=pred_c,
        crystal_cip_str=ref_c,
        lig_centroid_shift_a=round(c_shift, 6),
        lig_internal_rmsd_a=round(float(int_rmsd), 6),
        lig_rotational_component_a=round(rot_comp, 6),
        pred_pocket_ca_rmsd_a=round(p_ca, 6),
        pred_pocket_heavy_rmsd_a=round(p_hv, 6),
        pred_tyr161_oh_err_a=None if tyr_e is None else round(tyr_e, 6),
        pred_asp129_od_err_a=None if asp_e is None else round(asp_e, 6),
        pred_loop157_159_ca_rmsd_a=None if lp_ca is None else round(lp_ca, 6),
        sub_quadrant=sub_q,
        sub_tyr161_oh_shift_a=None if sub_tyr is None else round(sub_tyr, 4),
        sub_tyr161_state=sub_y.value,
        sub_asp129_chi1_deg=None if sub_asp is None else round(sub_asp, 2),
        sub_asp129_rotamer=sub_d.value,
    )


def _init_eval_worker(ref_7h2o_pdb_str: str) -> None:
    """Initialize per-process 7H2O reference frame and suppress RDKit warnings."""
    global _WORKER_REF_7H2O
    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    _WORKER_REF_7H2O = sa_align.load_reference_7h2o(Path(ref_7h2o_pdb_str))


def _eval_worker(task: tuple[str, str, str, str]) -> TargetEvalRecord:
    """Evaluate a single target complex inside a worker process."""
    if _WORKER_REF_7H2O is None:
        raise PostmortemError("Evaluator worker invoked before 7H2O reference initialization")
    t, s, r, p = task
    return evaluate_target_complex(
        target_id=t, smiles=s, ref_pdb_text=r, pred_pdb_text=p, ref_7h2o=_WORKER_REF_7H2O
    )


def evaluate_all_targets(
    *,
    target_smiles: Mapping[str, str],
    unblinded_dir: Path,
    submission_zip: Path,
    ref_7h2o_pdb: Path,
    workers: int = 8,
) -> list[TargetEvalRecord]:
    """Evaluate all targets in ``target_smiles`` against unblinded crystals and submission zip."""
    if not unblinded_dir.is_dir() or not submission_zip.is_file() or not ref_7h2o_pdb.is_file():
        raise PostmortemError("Required evaluation input path missing")
    tasks: list[tuple[str, str, str, str]] = []
    with zipfile.ZipFile(submission_zip, "r") as zf:
        members = set(zf.namelist())
        for tid in sorted(target_smiles):
            rpath, mname = unblinded_dir / f"{tid}.pdb", f"{tid}.pdb"
            if not rpath.is_file() or mname not in members:
                raise PostmortemError(f"Missing reference or submitted PDB for {tid}")
            r_t = rpath.read_text(encoding="utf-8", errors="replace")
            p_t = zf.read(mname).decode("utf-8", errors="replace")
            tasks.append((tid, target_smiles[tid], r_t, p_t))
    if workers <= 1:
        ref = sa_align.load_reference_7h2o(ref_7h2o_pdb)
        return [
            evaluate_target_complex(
                target_id=t, smiles=s, ref_pdb_text=r, pred_pdb_text=p, ref_7h2o=ref
            )
            for t, s, r, p in tasks
        ]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_eval_worker, initargs=(str(ref_7h2o_pdb),)
    ) as pool:
        return sorted(pool.map(_eval_worker, tasks), key=lambda rec: rec.target_id)
