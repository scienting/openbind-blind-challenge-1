# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Post-hoc Blind-400 GNINA+Vina and 5,520-CIF Track-2 OST-parity LOSO diagnostic extractor.

Strictly post-hoc diagnostic: GNINA and Vina poses are NEVER candidate poses in submission assembly.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import gemmi
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.corpus import load_ref_dimer_and_ca, run_cached_pool
from scienting.openbind1.risk_triage.geometry import (
    compute_heavy_physical_geometry,
    extract_wall_heavy,
)
from scienting.openbind1.risk_triage.gnina_oracle import run_gnina_oracle_single
from scienting.openbind1.risk_triage.pocket_lddt import (
    build_canonical_receptor_template,
    compute_pocket_mask_for_ligand,
)
from scienting.openbind1.risk_triage.star_scorer import score_directed_star_edge
from scienting.openbind1.risk_triage.types import GninaOracleConfig


def _extract_winner_seed(selected_pose_tag: str | None) -> str | None:
    if not selected_pose_tag:
        return None
    for part in str(selected_pose_tag).split("__"):
        if part.startswith("seed_"):
            return part
    return None


def _blind400_gnina_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    idx, tid, smiles, track, policy, sub_pdb, seed, ref_s, wall_s, g_cfg_d = args
    _, ref_ca = load_ref_dimer_and_ca(pathlib.Path(ref_s))
    wall_xyz, wall_vdw = extract_wall_heavy(pathlib.Path(wall_s))
    sub_st = gemmi.read_pdb_string(sub_pdb)
    rec_dimer = scoring.extract_active_heterodimer(sub_st)
    sub_mol, _ = scoring.extract_ligand_mol_from_structure(sub_st, "LIG", smiles)
    rvdw, s1_den, tot_den = compute_heavy_physical_geometry(
        rec_dimer, sub_mol, ref_ca, wall_xyz, wall_vdw
    )
    g_dict = dataclasses.asdict(
        run_gnina_oracle_single(
            rec_dimer, sub_mol, smiles, config=GninaOracleConfig(**g_cfg_d), seed=seed
        )
    )
    g_dict.pop("top1_cnn_mol_block", None)
    mol_sm = Chem.MolFromSmiles(smiles)
    row: dict[str, Any] = {
        "idx": idx,
        "target_id": tid,
        "track": track,
        "receptor_policy": policy,
        "n_heavy": int(Chem.RemoveAllHs(sub_mol).GetNumAtoms()),
        "n_rot": int(rdMolDescriptors.CalcNumRotatableBonds(mol_sm)) if mol_sm is not None else 0,
        "rvdw": rvdw,
        "s1_den": s1_den,
        "tot_den": tot_den,
    }
    row.update(g_dict)
    return row


def _track2_loso_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    tid, smiles, w_eng, w_seed, sub_pdb, cif_entries, ref_s = args
    t0 = time.perf_counter()
    _, ref_ca = load_ref_dimer_and_ca(pathlib.Path(ref_s))
    mdl_st = gemmi.read_pdb_string(sub_pdb)
    mdl_mol, _ = scoring.extract_ligand_mol_from_structure(mdl_st, "LIG", smiles)
    pmask = compute_pocket_mask_for_ligand(mdl_st, mdl_mol, radius_aa=6.0)
    pcache = build_canonical_receptor_template(mdl_st, pmask)

    ptx_s: dict[str, list[tuple[float, float, float, float]]] = {}
    of3_s: dict[str, list[tuple[float, float, float, float]]] = {}
    n_nan = n_exc = 0
    for engine, seed_id, cif_bytes in cif_entries:
        try:
            ref_st = gemmi.make_structure_from_block(
                gemmi.cif.read_string(cif_bytes.decode("utf-8")).sole_block()
            )
            comp_id = next(
                (
                    res.name
                    for ch in ref_st[0]
                    for res in ch
                    if not scoring._is_aa(res) and res.name not in {"HOH", "WAT"}
                ),
                None,
            )
            if comp_id is None:
                tup = (1.0, 10.0, 0.0, 0.0)
            else:
                ref_mol, _ = scoring.extract_ligand_mol_from_structure(ref_st, comp_id, smiles)
                tup = score_directed_star_edge(
                    ref_st,
                    ref_mol,
                    mdl_st,
                    mdl_mol,
                    ref_ca,
                    pcache,
                    allow_raw_cif_chiral_fallback=True,
                )
        except (ValueError, RuntimeError, KeyError, IndexError):
            n_exc += 1
            tup = (1.0, 10.0, 0.0, 0.0)
        if any(not math.isfinite(x) for x in tup):
            n_nan += 1
        (ptx_s if engine == "protenix" else of3_s).setdefault(seed_id, []).append(tup)

    ptx_k, of3_k = sorted(ptx_s), sorted(of3_s)
    w_idx = (
        ptx_k.index(w_seed)
        if w_eng == "protenix" and w_seed in ptx_s
        else (of3_k.index(w_seed) if w_eng == "openfold3" and w_seed in of3_s else None)
    )
    return {
        "target_id": tid,
        "winner_engine": w_eng,
        "winner_seed": w_seed,
        "winner_cluster_idx": w_idx,
        "n_cifs": len(cif_entries),
        "n_ptx_seeds": len(ptx_k),
        "n_of3_seeds": len(of3_k),
        "ptx_clusters_json": json.dumps([ptx_s[k] for k in ptx_k]),
        "of3_clusters_json": json.dumps([of3_s[k] for k in of3_k]),
        "n_nan": n_nan,
        "n_exc": n_exc,
        "loso_wall_s": time.perf_counter() - t0,
    }


def run_blind400_diagnostic_extraction(
    *,
    submission_zip: pathlib.Path,
    submission_telemetry: pathlib.Path,
    blind_triage_csv: pathlib.Path,
    cofold_chunks_dir: pathlib.Path,
    ref_7h2o_pdb: pathlib.Path,
    sym_wall_pdb: pathlib.Path,
    cache_dir: pathlib.Path,
    gnina_config: GninaOracleConfig,
    n_workers: int = 10,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Extract Blind-400 Track-2 5,520-CIF OST-parity LOSO and 400-target GNINA+Vina scores."""
    tel = json.loads(submission_telemetry.read_text(encoding="utf-8"))
    triage = pd.read_csv(blind_triage_csv).set_index("molecule_name")
    per_t = {str(r["target_id"]): r for r in tel["per_target"]}
    all_tids = sorted(per_t)
    pdb_by_tid: dict[str, str] = {}
    with zipfile.ZipFile(submission_zip, "r") as zf:
        zmap = {pathlib.Path(n).stem: n for n in zf.namelist() if n.endswith(".pdb")}
        for tid in all_tids:
            pdb_by_tid[tid] = zf.read(zmap[tid]).decode("utf-8")

    t2_tids = [
        tid
        for tid in all_tids
        if per_t[tid].get("unlocked")
        and per_t[tid].get("receptor_policy") != "hybrid_c_track1_verbatim"
    ]
    t2_set = set(t2_tids)
    cifs_by_tid: dict[str, list[tuple[str, str, bytes]]] = {tid: [] for tid in t2_tids}
    tar_paths = sorted(cofold_chunks_dir.rglob("*_raw_cofold_outputs.tar.gz"))
    if not tar_paths:
        msg = f"No co-fold raw output tarballs found under {cofold_chunks_dir}"
        raise FileNotFoundError(msg)
    for tar_p in tar_paths:
        with tarfile.open(tar_p, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.name.endswith(".cif"):
                    continue
                parts = member.name.split("/")
                if len(parts) < 4:
                    continue
                tid = parts[2].replace("_195aa", "")
                if tid not in t2_set:
                    continue
                eng = "openfold3" if parts[0].startswith("of3") else "protenix"
                fobj = tf.extractfile(member)
                if fobj is not None:
                    cifs_by_tid[tid].append((eng, parts[3], fobj.read()))

    loso_tasks = [
        (
            tid,
            str(triage.loc[tid, "smiles"]),
            str(per_t[tid].get("selected_engine") or ""),
            _extract_winner_seed(per_t[tid].get("selected_pose_tag")),
            pdb_by_tid[tid],
            cifs_by_tid[tid],
            str(ref_7h2o_pdb),
        )
        for tid in t2_tids
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        loso_rows = list(ex.map(_track2_loso_worker, loso_tasks))
    loso_pq = cache_dir / "blind400_track2_loso.parquet"
    pd.DataFrame(loso_rows).to_parquet(loso_pq, index=False)

    g_cfg_d = dataclasses.asdict(gnina_config)
    gnina_tasks = [
        (
            idx,
            tid,
            str(triage.loc[tid, "smiles"]),
            "Track-2" if tid in t2_set else "Track-1",
            str(per_t[tid].get("receptor_policy", "")),
            pdb_by_tid[tid],
            1000 + idx,
            str(ref_7h2o_pdb),
            str(sym_wall_pdb),
            g_cfg_d,
        )
        for idx, tid in enumerate(all_tids)
    ]
    g_rows = run_cached_pool(
        cache_dir / "blind400_gnina_cache.jsonl",
        "idx",
        gnina_tasks,
        _blind400_gnina_worker,
        n_workers=n_workers,
    )
    gnina_pq = cache_dir / "blind400_gnina_features.parquet"
    pd.DataFrame(g_rows).to_parquet(gnina_pq, index=False)
    return gnina_pq, loso_pq
