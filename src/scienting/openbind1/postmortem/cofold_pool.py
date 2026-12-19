# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Parallel OST-parity scoring of all 5,560 raw dual-engine co-fold mmCIFs against crystals."""

from __future__ import annotations

import dataclasses
import math
import zipfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from scienting.openbind1 import scoring
from scienting.openbind1.pocket_prior.featurizer import measure_receptor_quadrant
from scienting.openbind1.postmortem.chem_utils import nonchiral_matches as _nonchiral_matches
from scienting.openbind1.postmortem.cofold_pool_io import (
    CofoldPoolPoseRecord,
    compute_calibrated_lig_confidence,
    discover_and_verify_cofold_tarballs,
    extract_seed_id,
    load_and_verify_cofold_pool_pb27,
    read_tarballs_by_target,
)
from scienting.openbind1.postmortem.evaluator import _score_matches
from scienting.openbind1.postmortem.types import (
    CHIRAL_FALLBACK_PENALTY_RMSD_A,
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    TRIAGE_BISY_MAX_A,
    TRIAGE_LDDT_PLI_MIN,
    PostmortemError,
)
from scienting.openbind1.structure_analysis import alignment as sa_align
from scienting.openbind1.structure_analysis import geometry as sa_geom

_WATER_NAMES: frozenset[str] = frozenset({"HOH", "WAT", "DOD"})
_MIN_TET_VOL_DEG4_A3: float = 0.35
_MIN_TET_VOL_DEG3_A3: float = 0.20
_WORKER_REF_7H2O: sa_align.ReferenceFrame7H2O | None = None


def _clean_structure_aa(st: gemmi.Structure) -> None:
    """Remove altlocs and normalize Amber residue names in-place."""
    if len(st) == 0:
        raise ValueError("Empty structure model encountered")
    st.remove_alternative_conformations()
    for ch in st[0]:
        for res in ch:
            if (std := scoring._std_aa_name(res.name)) != res.name:
                res.name = std


def _find_ligand_comp_id(st: gemmi.Structure) -> str | None:
    """Return the first non-amino-acid, non-water residue name in model 0."""
    for ch in st[0]:
        for res in ch:
            if not scoring._is_aa(res) and res.name.upper() not in _WATER_NAMES:
                return str(res.name)
    return None


def _heavy_tet_volume_a3(mol_noh: Chem.Mol, atom_idx: int) -> tuple[float, int]:
    """Compute Stage-08 heavy-atom tetrahedral volume |V| in A^3 (deg-4 simplex / deg-3 apex)."""
    atom = mol_noh.GetAtomWithIdx(atom_idx)
    nbs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
    conf = mol_noh.GetConformer()
    if len(nbs) == 4:
        p0 = np.array(conf.GetAtomPosition(nbs[0]), dtype=np.float64)
        vecs = [np.array(conf.GetAtomPosition(n), dtype=np.float64) - p0 for n in nbs[1:]]
        return abs(float(np.linalg.det(np.vstack(vecs)))) / 6.0, 4
    if len(nbs) == 3:
        pc = np.array(conf.GetAtomPosition(atom_idx), dtype=np.float64)
        vecs = [np.array(conf.GetAtomPosition(n), dtype=np.float64) - pc for n in nbs]
        return abs(float(np.linalg.det(np.vstack(vecs)))) / 6.0, 3
    return 1.0, len(nbs)


def check_heavy_tetrahedral_volume(
    inp_mol: Chem.Mol,
    pred_mol: Chem.Mol,
    inp_vs_pred: tuple[tuple[int, ...], ...],
) -> tuple[bool, float | None]:
    """Check Stage-08 heavy tetrahedral volume flatness across defined IUPAC-2013 CIP centers."""
    find_c: Any = Chem.FindMolChiralCenters
    defined = [
        idx for idx, _ in find_c(inp_mol, includeUnassigned=False, useLegacyImplementation=False)
    ]
    if not defined:
        return True, None
    if not inp_vs_pred:
        return False, 0.0
    best_ok, best_min_v = False, -1.0
    for match in inp_vs_pred:
        min_v, all_ok = float("inf"), True
        for t_idx in defined:
            vol, deg = _heavy_tet_volume_a3(pred_mol, int(match[t_idx]))
            thr = _MIN_TET_VOL_DEG3_A3 if deg == 3 else _MIN_TET_VOL_DEG4_A3
            min_v = min(min_v, vol)
            if vol < thr:
                all_ok = False
        if (all_ok and not best_ok) or (all_ok == best_ok and min_v > best_min_v):
            best_ok, best_min_v = all_ok, min_v
    return best_ok, (round(best_min_v, 6) if math.isfinite(best_min_v) else None)


def _failed_pose_record(
    tid: str,
    eng: str,
    seed_id: str,
    pose_tag: str,
    is_win: bool,
    conf: Mapping[str, float],
) -> CofoldPoolPoseRecord:
    """Build explicit ``extract_ok=False`` sentinel record with ``cal_conf=None``."""
    return CofoldPoolPoseRecord(
        target_id=tid,
        engine=eng,
        seed_id=seed_id,
        pose_tag=pose_tag,
        extract_ok=False,
        is_submitted_winner=is_win,
        lig_iptm=conf.get("lig_iptm"),
        iptm=conf.get("iptm"),
        ranking_score=conf.get("ranking_score"),
        plddt=conf.get("plddt"),
        cal_conf=None,
        bisy_rmsd_a=CHIRAL_FALLBACK_PENALTY_RMSD_A,
        lddt_pli=0.0,
        bisy_rmsd_nonchiral_a=CHIRAL_FALLBACK_PENALTY_RMSD_A,
        lddt_pli_nonchiral=0.0,
        lddt_lp=0.0,
        raw_cif_stereo_ok=False,
        raw_cif_tet_vol_ok=False,
        raw_min_tet_vol_a3=None,
        raw_cif_pb27_pass=False,
        used_nonchiral_fallback=False,
        pass_raw_geom_stereo_1p5=False,
        pass_raw_official=False,
        pass_raw_stage08_strict=False,
        pass_raw_triage_2p0=False,
        pass_geometry_only_1p5=False,
        pass_geometry_only_2p0=False,
        lig_rmsd_to_submitted_a=None,
        cif_quadrant="extract_failed",
        cif_tyr161_state="unknown",
        cif_asp129_rotamer="unknown",
    )


def _score_one_target_pool(
    task: tuple[
        str,
        str,
        str,
        str,
        str,
        list[tuple[str, str, bytes, dict[str, float], bool]],
    ],
) -> list[CofoldPoolPoseRecord]:
    """Score all raw co-fold CIFs for one unlocked target against crystal and submitted PDB."""
    if _WORKER_REF_7H2O is None:
        raise PostmortemError("Cofold pool worker invoked before 7H2O reference initialization")
    tid, smiles, ref_pdb_text, sub_pdb_text, winner_tag, entries = task
    ref_clean = gemmi.read_pdb_string(ref_pdb_text)
    sub_clean = gemmi.read_pdb_string(sub_pdb_text)
    _clean_structure_aa(ref_clean)
    _clean_structure_aa(sub_clean)

    inp_raw = Chem.MolFromSmiles(smiles)
    if inp_raw is None:
        raise PostmortemError(f"Invalid input SMILES for {tid}")
    inp_mol = Chem.RemoveAllHs(inp_raw)
    Chem.AssignStereochemistry(inp_mol, cleanIt=True, force=True)
    n_heavy = int(inp_mol.GetNumHeavyAtoms())

    ref_mol, ref_lig_raw = scoring.extract_ligand_mol_from_structure(ref_clean, "LIG", smiles)
    ref_lig = np.asarray(ref_lig_raw, dtype=np.float64)
    inp_vs_ref = scoring._get_chiral_symmetry_matches(inp_mol, ref_mol)

    sub_mol, sub_lig_raw = scoring.extract_ligand_mol_from_structure(sub_clean, "LIG", smiles)
    sub_raw = np.asarray(sub_lig_raw, dtype=np.float64)
    sub_tr, _ = scoring._binding_site_superpose(
        ref_clean, sub_clean, ref_lig, bs_radius=4.0, pred_lig_coords=sub_raw
    )
    sub_r = np.array(sub_tr.mat.tolist(), dtype=np.float64)
    sub_t = np.array([sub_tr.vec.x, sub_tr.vec.y, sub_tr.vec.z], dtype=np.float64)
    sub_lig_in_ref = sub_raw @ sub_r.T + sub_t

    out: list[CofoldPoolPoseRecord] = []
    for eng, pose_tag, cif_bytes, conf, pb27_ok in entries:
        seed_id = extract_seed_id(pose_tag)
        cal_conf_v = compute_calibrated_lig_confidence(conf, eng, n_heavy)
        cal_conf = None if cal_conf_v is None else round(cal_conf_v, 6)
        is_win = pose_tag == winner_tag
        try:
            pred_st = gemmi.make_structure_from_block(
                gemmi.cif.read_string(cif_bytes.decode("utf-8", errors="replace")).sole_block()
            )
            _clean_structure_aa(pred_st)
            comp_id = _find_ligand_comp_id(pred_st)
            if comp_id is None:
                raise ValueError("No non-polymer ligand residue found in raw CIF")
            pred_mol, pred_lig_raw = scoring.extract_ligand_mol_from_structure(
                pred_st, comp_id, smiles
            )
            pred_raw = np.asarray(pred_lig_raw, dtype=np.float64)
            if not np.all(np.isfinite(pred_raw)):
                raise ValueError("Non-finite coordinates in raw CIF ligand")
            tr, aligned_pairs = scoring._binding_site_superpose(
                ref_clean, pred_st, ref_lig, bs_radius=4.0, pred_lig_coords=pred_raw
            )
        except (ValueError, RuntimeError):
            out.append(_failed_pose_record(tid, eng, seed_id, pose_tag, is_win, conf))
            continue

        r_tr = np.array(tr.mat.tolist(), dtype=np.float64)
        t_tr = np.array([tr.vec.x, tr.vec.y, tr.vec.z], dtype=np.float64)
        pred_lig = pred_raw @ r_tr.T + t_tr

        chiral_m = scoring._get_chiral_symmetry_matches(ref_mol, pred_mol)
        nonchiral_m = _nonchiral_matches(ref_mol, pred_mol)
        inp_vs_pred = scoring._get_chiral_symmetry_matches(inp_mol, pred_mol)
        if not (chiral_m or nonchiral_m):
            out.append(_failed_pose_record(tid, eng, seed_id, pose_tag, is_win, conf))
            continue
        raw_stereo_ok = bool(inp_vs_pred)
        tet_vol_ok, min_tet_vol = check_heavy_tetrahedral_volume(inp_mol, pred_mol, inp_vs_pred)
        used_fb = (not bool(chiral_m)) and (not bool(inp_vs_ref)) and raw_stereo_ok
        bisy_nc, pli_nc, _ = _score_matches(
            ref_clean, ref_lig, pred_lig, tr, aligned_pairs, nonchiral_m or chiral_m
        )
        # Gate on raw_stereo_ok FIRST (REV-002): prevents unpenalized leakage when both
        # crystal and raw CIF invert into the same wrong enantiomer.
        if not raw_stereo_ok:
            bisy_v, pli_v = CHIRAL_FALLBACK_PENALTY_RMSD_A, 0.0
        elif chiral_m:
            bisy_v, pli_v, _ = _score_matches(
                ref_clean, ref_lig, pred_lig, tr, aligned_pairs, chiral_m
            )
        elif used_fb:
            bisy_v, pli_v = bisy_nc, pli_nc
        else:
            bisy_v, pli_v = CHIRAL_FALLBACK_PENALTY_RMSD_A, 0.0
        lddt_lp = float(
            scoring.compute_lddt_lp(ref_clean, pred_st, ref_mol=ref_mol, pred_mol=pred_mol)
        )
        sub_m = _nonchiral_matches(sub_mol, pred_mol)
        d_sub: float | None = None
        if sub_m:
            best_sq = min(
                float(np.mean(np.sum((pred_lig[list(m)] - sub_lig_in_ref) ** 2, axis=1)))
                for m in sub_m
            )
            d_sub = round(math.sqrt(best_sq), 6)
        try:
            quad, tyr_sh, asp_c1 = measure_receptor_quadrant(pred_st, _WORKER_REF_7H2O)
        except (ValueError, RuntimeError):
            quad, tyr_sh, asp_c1 = "missing", None, None
        tyr_s, asp_s, _ = sa_geom.classify_quadrant(
            tyr161_oh_shift_a=tyr_sh, asp129_chi1_deg=asp_c1
        )
        pass_gs15 = (
            (bisy_v < OFFICIAL_BISY_MAX_A) and (pli_v > OFFICIAL_LDDT_PLI_MIN) and raw_stereo_ok
        )
        pass_off = pass_gs15 and pb27_ok
        pass_s08 = pass_off and tet_vol_ok
        pass_tri = (bisy_v < TRIAGE_BISY_MAX_A) and (pli_v > TRIAGE_LDDT_PLI_MIN) and raw_stereo_ok
        pass_g15 = (bisy_nc < OFFICIAL_BISY_MAX_A) and (pli_nc > OFFICIAL_LDDT_PLI_MIN)
        pass_g20 = (bisy_nc < TRIAGE_BISY_MAX_A) and (pli_nc > TRIAGE_LDDT_PLI_MIN)
        out.append(
            CofoldPoolPoseRecord(
                target_id=tid,
                engine=eng,
                seed_id=seed_id,
                pose_tag=pose_tag,
                extract_ok=True,
                is_submitted_winner=is_win,
                lig_iptm=conf.get("lig_iptm"),
                iptm=conf.get("iptm"),
                ranking_score=conf.get("ranking_score"),
                plddt=conf.get("plddt"),
                cal_conf=cal_conf,
                bisy_rmsd_a=round(bisy_v, 6),
                lddt_pli=round(pli_v, 6),
                bisy_rmsd_nonchiral_a=round(bisy_nc, 6),
                lddt_pli_nonchiral=round(pli_nc, 6),
                lddt_lp=round(lddt_lp, 6),
                raw_cif_stereo_ok=raw_stereo_ok,
                raw_cif_tet_vol_ok=tet_vol_ok,
                raw_min_tet_vol_a3=min_tet_vol,
                raw_cif_pb27_pass=pb27_ok,
                used_nonchiral_fallback=used_fb,
                pass_raw_geom_stereo_1p5=pass_gs15,
                pass_raw_official=pass_off,
                pass_raw_stage08_strict=pass_s08,
                pass_raw_triage_2p0=pass_tri,
                pass_geometry_only_1p5=pass_g15,
                pass_geometry_only_2p0=pass_g20,
                lig_rmsd_to_submitted_a=d_sub,
                cif_quadrant=quad,
                cif_tyr161_state=tyr_s.value,
                cif_asp129_rotamer=asp_s.value,
            )
        )
    return out


def _init_pool_worker(ref_7h2o_pdb_str: str) -> None:
    """Initialize per-process 7H2O reference frame and quiet RDKit warnings."""
    global _WORKER_REF_7H2O
    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    _WORKER_REF_7H2O = sa_align.load_reference_7h2o(Path(ref_7h2o_pdb_str))


def evaluate_cofold_pool(
    *,
    cofold_chunks_dir: Path | None,
    cofold_sha256sums: Path,
    cofold_pool_pb27_json: Path,
    target_smiles: Mapping[str, str],
    sub_tel: Mapping[str, Any],
    unblinded_dir: Path,
    submission_zip: Path,
    ref_7h2o_pdb: Path,
    workers: int = 8,
    require: bool = False,
) -> tuple[pl.DataFrame, dict[str, str], str] | None:
    """Verify six tarballs and PB-27 ledger, then score all 5,560 CIFs against crystals."""
    verified = discover_and_verify_cofold_tarballs(
        cofold_chunks_dir, cofold_sha256sums, require=require
    )
    if verified is None:
        return None
    tar_paths, digests = verified
    pb27_map, pb27_sha = load_and_verify_cofold_pool_pb27(cofold_pool_pb27_json, digests)
    winner_by_tid = {
        str(rec["target_id"]): str(rec.get("selected_pose_tag") or "")
        for rec in sub_tel["per_target"]
    }
    by_target = read_tarballs_by_target(tar_paths, set(target_smiles))
    tasks: list[
        tuple[str, str, str, str, str, list[tuple[str, str, bytes, dict[str, float], bool]]]
    ] = []
    with zipfile.ZipFile(submission_zip, "r") as zf:
        for tid in sorted(by_target):
            rpath = unblinded_dir / f"{tid}.pdb"
            if not rpath.is_file():
                raise PostmortemError(f"Missing unblinded crystal PDB for co-fold target {tid}")
            ref_txt = rpath.read_text(encoding="utf-8", errors="replace")
            sub_txt = zf.read(f"{tid}.pdb").decode("utf-8", errors="replace")
            pose_entries: list[tuple[str, str, bytes, dict[str, float], bool]] = []
            for eng, ptag, cbytes, conf in by_target[tid]:
                pkey = (tid, eng, ptag)
                if pkey not in pb27_map:
                    raise PostmortemError(f"Missing pose {pkey} in co-fold PB-27 ledger")
                pose_entries.append((eng, ptag, cbytes, conf, pb27_map[pkey]))
            tasks.append(
                (
                    tid,
                    target_smiles[tid],
                    ref_txt,
                    sub_txt,
                    winner_by_tid.get(tid, ""),
                    pose_entries,
                )
            )
    records: list[CofoldPoolPoseRecord] = []
    if workers <= 1:
        _init_pool_worker(str(ref_7h2o_pdb))
        for task in tasks:
            records.extend(_score_one_target_pool(task))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_pool_worker, initargs=(str(ref_7h2o_pdb),)
        ) as pool:
            for batch in pool.map(_score_one_target_pool, tasks):
                records.extend(batch)
    df = pl.DataFrame([dataclasses.asdict(r) for r in records], infer_schema_length=None).sort(
        ["target_id", "engine", "pose_tag"]
    )
    return df, digests, pb27_sha
