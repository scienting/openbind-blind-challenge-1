# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Closed P4_3 2 2 holo corpus loader, pairwise lDDT-LP builder, and strict JSON sanitizer."""

from __future__ import annotations

import json
import math
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from rdkit import Chem, DataStructs

from scienting.openbind1 import scoring
from scienting.openbind1.risk_triage.geometry import (
    align_structure_to_ref_ca,
    compute_heavy_physical_geometry,
    extract_ca_map,
    extract_protein_heavy,
    extract_wall_heavy,
    mol_heavy_xyz_and_vdw,
)
from scienting.openbind1.risk_triage.holo_kernel import morgan_fp, murcko_scaffolds
from scienting.openbind1.risk_triage.pocket_lddt import (
    build_canonical_receptor_template,
    fast_lddt_lp_cached,
    project_receptor_to_cache,
)
from scienting.openbind1.risk_triage.types import S1_ANCHOR_RESIDUES, CanonicalReceptorCache


@dataclass(frozen=True, slots=True)
class HoloCorpus:
    """Pre-aligned closed P4_3 2 2 holo corpus and pairwise pocket lDDT-LP matrix."""

    records: list[dict[str, Any]]
    structures: list[gemmi.Structure]
    fps: list[DataStructs.ExplicitBitVect]
    quadrants: list[str]
    scaffolds: list[tuple[str, str]]
    lp_matrix: NDArray[np.float64]
    union_cache: CanonicalReceptorCache


def load_ref_dimer_and_ca(
    ref_7h2o_pdb: pathlib.Path,
) -> tuple[gemmi.Structure, dict[tuple[str, int], NDArray[np.float64]]]:
    """Load canonical 7H2O heterodimer and C-alpha coordinate lookup."""
    st_ref = scoring.extract_active_heterodimer(gemmi.read_structure(str(ref_7h2o_pdb)))
    return st_ref, extract_ca_map(st_ref)


def _load_holo_worker(
    args: tuple[int, str, str, str, str, str, str, str, str],
) -> dict[str, Any]:
    idx, entry_id, pdb_id, smiles, rec_s, sdf_s, quad, ref_s, wall_s = args
    _, ref_ca = load_ref_dimer_and_ca(pathlib.Path(ref_s))
    wall_xyz, wall_vdw = extract_wall_heavy(pathlib.Path(wall_s))
    st_raw = gemmi.read_structure(rec_s)
    suppl = Chem.SDMolSupplier(sdf_s, removeHs=True)
    mol = suppl[0] if len(suppl) > 0 else None
    if mol is None:
        msg = f"Failed to parse aligned S1 ligand SDF: {sdf_s}"
        raise ValueError(msg)
    st_dimer = align_structure_to_ref_ca(scoring.extract_active_heterodimer(st_raw), ref_ca)
    rvdw, s1_den, tot_den = compute_heavy_physical_geometry(
        st_dimer, mol, ref_ca, wall_xyz, wall_vdw
    )
    scaf = murcko_scaffolds(smiles)
    return {
        "idx": idx,
        "entry_id": entry_id,
        "pdb_id": pdb_id,
        "smiles": smiles,
        "quadrant": quad,
        "n_heavy": int(Chem.RemoveAllHs(mol).GetNumAtoms()),
        "rvdw": rvdw,
        "s1_den": s1_den,
        "tot_den": tot_den,
        "scaf_exact": scaf[0],
        "scaf_gen": scaf[1],
        "pdb_str": st_dimer.make_pdb_string(),
        "sdf_block": Chem.MolToMolBlock(mol),
    }


def _compute_lp_rows(
    args: tuple[
        list[int],
        NDArray[np.float64],
        NDArray[np.bool_],
        CanonicalReceptorCache,
    ],
) -> list[tuple[int, NDArray[np.float64]]]:
    rows, all_coords, all_present, cache = args
    n = all_coords.shape[0]
    out: list[tuple[int, NDArray[np.float64]]] = []
    for i in rows:
        vec = np.ones(n, dtype=np.float64)
        for j in range(i + 1, n):
            vec[j] = fast_lddt_lp_cached(
                all_coords[i], all_present[i], all_coords[j], all_present[j], cache
            )
        out.append((i, vec))
    return out


def load_p4322_holo_corpus(
    holo_catalog_csv: pathlib.Path,
    plasticity_parquet: pathlib.Path,
    receptors_dir: pathlib.Path,
    aligned_ligands_dir: pathlib.Path,
    ref_7h2o_pdb: pathlib.Path,
    sym_wall_pdb: pathlib.Path,
    *,
    n_workers: int = 8,
) -> HoloCorpus:
    """Load closed P4_3 2 2 holo receptors and pairwise pocket lDDT-LP matrix (fail-fast)."""
    hc = pd.read_csv(holo_catalog_csv)
    pp = pd.read_parquet(plasticity_parquet)
    p4322 = (
        hc[hc["space_group"] == "P 43 2 2"]
        .merge(pp[["pdb_id", "quadrant"]].drop_duplicates("pdb_id"), on="pdb_id", how="left")
        .reset_index(drop=True)
    )
    if p4322.empty:
        msg = f"No P 43 2 2 entries found in holo catalog: {holo_catalog_csv}"
        raise ValueError(msg)

    missing_pdbs: list[str] = []
    holo_args: list[tuple[int, str, str, str, str, str, str, str, str]] = []
    for i, row in enumerate(p4322.itertuples(index=False)):
        pdb_id = str(row.pdb_id)
        rec_p = receptors_dir / f"{pdb_id}.pdb"
        if not rec_p.is_file():
            missing_pdbs.append(pdb_id)
            continue
        sdf_p = aligned_ligands_dir / pathlib.Path(str(row.sdf_path)).name
        if not sdf_p.is_file():
            msg = f"Missing aligned S1 ligand SDF: {sdf_p}"
            raise FileNotFoundError(msg)
        holo_args.append(
            (
                i,
                str(row.entry_id),
                pdb_id,
                str(row.canonical_smiles),
                str(rec_p),
                str(sdf_p),
                str(row.quadrant),
                str(ref_7h2o_pdb),
                str(sym_wall_pdb),
            )
        )
    if missing_pdbs:
        sample = ", ".join(missing_pdbs[:8])
        msg = (
            f"Missing {len(missing_pdbs)} standardized P 43 2 2 receptor PDB(s) in {receptors_dir} "
            f"(e.g. {sample}). Materialize all 154 receptors via Stage-03 standardize_receptors "
            "(--config mode=full_gpu) before running full Bench-142/holo diagnostics."
        )
        raise FileNotFoundError(msg)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        holo_recs = sorted(ex.map(_load_holo_worker, holo_args), key=lambda d: d["idx"])

    st_ref, _ = load_ref_dimer_and_ca(ref_7h2o_pdb)
    rec7_xyz, _, rec7_meta = extract_protein_heavy(st_ref)
    union_p: set[tuple[str, int]] = set(S1_ANCHOR_RESIDUES)
    for hr in holo_recs[::5]:
        mh = Chem.MolFromMolBlock(hr["sdf_block"], removeHs=True)
        if mh is None:
            continue
        lxyz, _ = mol_heavy_xyz_and_vdw(mh)
        md = np.linalg.norm(rec7_xyz[:, None, :] - lxyz[None, :, :], axis=2).min(axis=1)
        for j in np.where(md <= 6.0)[0]:
            union_p.add((rec7_meta[j][0], rec7_meta[j][1]))
    union_cache = build_canonical_receptor_template(st_ref, frozenset(union_p))

    n_holo = len(holo_recs)
    holo_sts = [gemmi.read_pdb_string(hr["pdb_str"]) for hr in holo_recs]
    holo_coords = np.zeros((n_holo, len(union_cache.atom_keys), 3), dtype=np.float64)
    holo_present = np.zeros((n_holo, len(union_cache.atom_keys)), dtype=bool)
    holo_fps: list[DataStructs.ExplicitBitVect] = []
    holo_quads: list[str] = []
    holo_scafs: list[tuple[str, str]] = []
    for i, hr in enumerate(holo_recs):
        holo_coords[i], holo_present[i] = project_receptor_to_cache(holo_sts[i], union_cache)
        holo_fps.append(morgan_fp(hr["smiles"]))
        holo_quads.append(str(hr["quadrant"]))
        holo_scafs.append((str(hr["scaf_exact"]), str(hr["scaf_gen"])))

    row_chunks = [list(range(w, n_holo, n_workers)) for w in range(n_workers)]
    holo_lp_mat = np.ones((n_holo, n_holo), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(
            _compute_lp_rows, [(rc, holo_coords, holo_present, union_cache) for rc in row_chunks]
        ):
            for i, vec in res:
                holo_lp_mat[i, i + 1 :] = vec[i + 1 :]
                holo_lp_mat[i + 1 :, i] = vec[i + 1 :]

    return HoloCorpus(
        records=holo_recs,
        structures=holo_sts,
        fps=holo_fps,
        quadrants=holo_quads,
        scaffolds=holo_scafs,
        lp_matrix=holo_lp_mat,
        union_cache=union_cache,
    )


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [sanitize_json_value(v) for v in obj]
    return obj


def run_cached_pool(
    cache_jsonl: pathlib.Path,
    key_col: str,
    tasks: list[tuple[Any, ...]],
    worker_fn: Any,
    *,
    n_workers: int,
) -> list[dict[str, Any]]:
    """Execute worker pool with incremental RFC-8259 JSONL checkpoint/resume caching."""
    cached: dict[int, dict[str, Any]] = {}
    if cache_jsonl.is_file():
        for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[int(rec[key_col])] = rec
    todo = [t for t in tasks if int(t[0]) not in cached]
    rows = list(cached.values())
    if todo:
        with (
            cache_jsonl.open("a", encoding="utf-8") as cfh,
            ProcessPoolExecutor(max_workers=n_workers) as ex,
        ):
            for fut in as_completed([ex.submit(worker_fn, t) for t in todo]):
                res = fut.result()
                rows.append(res)
                cfh.write(json.dumps(sanitize_json_value(res), allow_nan=False) + "\n")
                cfh.flush()
    rows.sort(key=lambda d: int(d[key_col]))
    return rows
