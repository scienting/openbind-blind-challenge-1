# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Stage-2 Track-1 Pure-Physics pipeline orchestrator."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem

from scienting.openbind1.physics.amber_prep import (
    prepare_receptor_amber_ph48,
    verify_dual_tyr161_ensemble,
)
from scienting.openbind1.physics.conformer_guard import build_unconstrained_fallback_pose
from scienting.openbind1.physics.cqm_cycle import refine_high_cov_lead_dual_tyr161
from scienting.openbind1.physics.edensity_multistart import generate_edensity_multistart_poses
from scienting.openbind1.physics.gfn2_scorer import score_iso_pocket_gfn2_batch
from scienting.openbind1.physics.manifold import build_closed_holo_manifold
from scienting.openbind1.physics.pdb_io import (
    load_blind_targets_csv,
    package_deterministic_zip,
    write_canonical_complex_pdb,
)
from scienting.openbind1.physics.pocket_pca import (
    extract_p4322_sym_wall_29hn,
    select_pocket_pca_medoids,
)
from scienting.openbind1.physics.se3_grid import EDensityAtlas, build_edensity_atlas
from scienting.openbind1.physics.template_search import (
    evaluate_lazy_posebusters,
    generate_template_candidates,
)
from scienting.openbind1.physics.types import (
    DEFAULT_CQM_HIGH_COV_MIN_COV,
    DEFAULT_CQM_HIGH_COV_MIN_HA,
    DEFAULT_EDENSITY_COV_CUTOFF,
    DualTyr161Ensemble,
    HoloTemplateRecord,
    PoseCandidate,
    ReceptorMicrostate,
    Track1Config,
    Track1PhysicsError,
)
from scienting.openbind1.validation.gates import (
    run_post_serialization_gate,
    validate_submission_zip,
)


def solve_single_blind_target(
    target_id: str,
    smiles: str,
    *,
    templates: list[HoloTemplateRecord],
    microstates: dict[str, ReceptorMicrostate],
    dual_ens: DualTyr161Ensemble | None,
    atlas: EDensityAtlas,
    sym_wall_xyz: NDArray[np.float64],
    out_pdb: Path,
    ref_29hn_cif: Path,
    run_gfn2_scoring: bool = True,
    run_cqm_intcycle: bool = True,
    run_posebusters: bool = True,
    xtb_bin: Path | None = None,
) -> dict[str, Any]:
    """Generate, score, refine, and serialize one Track-1 pure-physics complex PDB."""
    t0 = time.perf_counter()
    cands = generate_template_candidates(smiles, templates, microstates, sym_wall_xyz=sym_wall_xyz)
    best_cov = max((c.q_cov for c in cands), default=0.0)

    if best_cov < DEFAULT_EDENSITY_COV_CUTOFF:
        ed_cands = generate_edensity_multistart_poses(
            smiles, atlas, microstates, sym_wall_xyz=sym_wall_xyz
        )
        cands.extend(ed_cands)

    if not cands:
        fb = build_unconstrained_fallback_pose(smiles, microstates, sym_wall_xyz=sym_wall_xyz)
        if fb is None:
            msg = f"Could not generate any valid 3D pose for {target_id}"
            raise Track1PhysicsError(msg)
        cands = [fb]

    if run_posebusters:
        cands = evaluate_lazy_posebusters(cands, microstates, top_k=6)

    if run_gfn2_scoring:
        cands = score_iso_pocket_gfn2_batch(
            cands[:6], smiles, microstates, atlas=atlas, xtb_bin=xtb_bin
        )

    winner: PoseCandidate = cands[0]
    win_rec_st = winner.rec_st
    win_lig_mol = winner.lig_mol
    win_rec_key = winner.receptor_key
    stage_used = winner.source
    cqm_diag: dict[str, float] = {}

    qmol_ref = Chem.MolFromSmiles(smiles)
    n_ha = int(qmol_ref.GetNumHeavyAtoms()) if qmol_ref is not None else 0

    if (
        run_cqm_intcycle
        and dual_ens is not None
        and n_ha >= DEFAULT_CQM_HIGH_COV_MIN_HA
        and best_cov >= DEFAULT_CQM_HIGH_COV_MIN_COV
    ):
        cqm_res = refine_high_cov_lead_dual_tyr161(
            smiles,
            win_lig_mol,
            dual_ens,
            mcs_atom_indices=winner.core_atom_indices,
            check_posebusters=run_posebusters,
            xtb_bin=xtb_bin,
        )
        if cqm_res is not None:
            cqm_ms, cqm_rec_st, cqm_mol, _, cqm_diag = cqm_res
            win_rec_st = cqm_rec_st
            win_lig_mol = cqm_mol
            win_rec_key = cqm_ms.pdb_id
            stage_used = "cqm_intcycle_dual_tyr161"

    write_canonical_complex_pdb(win_rec_st, win_lig_mol, out_pdb)
    gate = run_post_serialization_gate(
        out_pdb,
        expected_smiles=smiles,
        ref_29hn_cif=ref_29hn_cif,
        run_posebusters=run_posebusters,
    )
    if not gate.passed and stage_used == "cqm_intcycle_dual_tyr161":
        write_canonical_complex_pdb(winner.rec_st, winner.lig_mol, out_pdb)
        win_rec_key = winner.receptor_key
        stage_used = f"{winner.source}_cqm_rollback"
        gate = run_post_serialization_gate(
            out_pdb,
            expected_smiles=smiles,
            ref_29hn_cif=ref_29hn_cif,
            run_posebusters=run_posebusters,
        )

    return {
        "target_id": target_id,
        "heavy_atoms": n_ha,
        "best_cov": round(best_cov, 4),
        "stage_used": stage_used,
        "receptor_key": win_rec_key,
        "tmpl_tag": winner.tmpl_tag,
        "tmpl_tier": winner.tmpl_tier,
        "e_gfn2_55_kcal": winner.e_gfn2_55_kcal,
        "edensity_energy": winner.edensity_energy,
        "cqm_diag": cqm_diag,
        "gate_passed": bool(gate.passed),
        "gate_errors": list(gate.errors),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _solve_worker_task(
    payload: tuple[
        str,
        str,
        list[HoloTemplateRecord],
        dict[str, ReceptorMicrostate],
        DualTyr161Ensemble | None,
        EDensityAtlas,
        NDArray[np.float64],
        Path,
        Path,
        bool,
        bool,
        bool,
        Path | None,
    ],
) -> tuple[dict[str, Any], Path]:
    (
        tid,
        smi,
        templates,
        microstates,
        dual_ens,
        atlas,
        sym_wall_xyz,
        out_pdb,
        ref_29hn_cif,
        run_gfn2_scoring,
        run_cqm_intcycle,
        run_posebusters,
        xtb_bin,
    ) = payload
    rec = solve_single_blind_target(
        tid,
        smi,
        templates=templates,
        microstates=microstates,
        dual_ens=dual_ens,
        atlas=atlas,
        sym_wall_xyz=sym_wall_xyz,
        out_pdb=out_pdb,
        ref_29hn_cif=ref_29hn_cif,
        run_gfn2_scoring=run_gfn2_scoring,
        run_cqm_intcycle=run_cqm_intcycle,
        run_posebusters=run_posebusters,
        xtb_bin=xtb_bin,
    )
    return rec, out_pdb


def run_track1_physics_pipeline(
    config: Track1Config,
    *,
    limit_targets: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end Stage-2 Track-1 pure-physics build from raw provsnap inputs."""
    t0 = time.perf_counter()
    config.work_dir.mkdir(parents=True, exist_ok=True)
    sym_wall_xyz = extract_p4322_sym_wall_29hn(config.ref_29hn_cif)

    manifold_dir = config.work_dir / "holo_manifold"
    templates = build_closed_holo_manifold(
        raw_openbind_dir=config.raw_openbind_dir,
        raw_ccd_dir=config.raw_ccd_dir,
        ref_29hn_cif=config.ref_29hn_cif,
        ldq_parquet=config.ldq_parquet,
        entries_parquet=config.entries_parquet,
        sym_wall_xyz=sym_wall_xyz,
        out_dir=manifold_dir,
    )
    if not templates:
        msg = "Closed holo manifold build produced 0 valid templates."
        raise Track1PhysicsError(msg)

    pca_cands = [
        (t.pdb_id, t.rec_pdb_path, t.resolution_angstrom)
        for t in templates
        if t.space_group == "P 43 2 2" and t.rec_pdb_path.is_file()
    ]
    medoid_ids = select_pocket_pca_medoids(pca_cands, n_microstates=config.n_pca_microstates)
    rec_by_pdb = {t.pdb_id: t.rec_pdb_path for t in templates}

    pca_dir = config.work_dir / "pca_receptors"
    microstates: dict[str, ReceptorMicrostate] = {}
    for pid in medoid_ids:
        microstates[pid] = prepare_receptor_amber_ph48(
            pid, rec_by_pdb[pid], pca_dir / pid, tleap_bin=config.tleap_bin
        )

    dual_ens: DualTyr161Ensemble | None = None
    if config.run_cqm_intcycle:
        dual_ens = verify_dual_tyr161_ensemble(microstates)

    atlas = build_edensity_atlas(templates)
    blind_rows = load_blind_targets_csv(config.blinded_csv)
    if limit_targets is not None:
        blind_rows = blind_rows[: int(limit_targets)]

    pdbs_dir = config.work_dir / "pdbs"
    pdbs_dir.mkdir(parents=True, exist_ok=True)
    smi_map = dict(blind_rows)
    tasks = [
        (
            tid,
            smi,
            templates,
            microstates,
            dual_ens,
            atlas,
            sym_wall_xyz,
            pdbs_dir / f"{tid}.pdb",
            config.ref_29hn_cif,
            config.run_gfn2_scoring,
            config.run_cqm_intcycle,
            config.run_posebusters,
            config.xtb_bin,
        )
        for tid, smi in blind_rows
    ]

    workers = max(1, min(int(config.max_workers), len(tasks)))
    results_by_tid: dict[str, tuple[dict[str, Any], Path]] = {}
    if workers == 1:
        for task in tasks:
            rec, p_out = _solve_worker_task(task)
            results_by_tid[rec["target_id"]] = (rec, p_out)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_solve_worker_task, task) for task in tasks]
            for fut in as_completed(futs):
                rec, p_out = fut.result()
                results_by_tid[rec["target_id"]] = (rec, p_out)

    per_target = [results_by_tid[tid][0] for tid, _ in blind_rows]
    pdb_paths = [results_by_tid[tid][1] for tid, _ in blind_rows]

    failed_targets = [r for r in per_target if not r["gate_passed"]]
    if failed_targets:
        sample = [(r["target_id"], r["gate_errors"][:2]) for r in failed_targets[:5]]
        msg = (
            f"Track-1 post-serialization gate failed on {len(failed_targets)}/{len(per_target)} "
            f"targets: {sample}"
        )
        raise Track1PhysicsError(msg)

    zip_sha = package_deterministic_zip(pdb_paths, config.out_zip)
    zip_ok, zip_errs = validate_submission_zip(
        config.out_zip,
        expected_ids=set(smi_map.keys()),
        expected_ligand_smiles=smi_map,
        expected_count=len(blind_rows),
        require_lig_resname=True,
        run_full_gate=True,
        run_posebusters=config.run_posebusters,
    )
    if not zip_ok:
        msg = f"Track-1 archive failed full-gate validation: {zip_errs[:5]}"
        raise Track1PhysicsError(msg)

    telemetry: dict[str, Any] = {
        "protocol": (
            "Stage-2 Track-1 Pure Physics "
            "(Pocket-PCA + MCS/EDensity + GFN2-xTB/ALPB + Dual-Tyr161 cQM-IntCycle)"
        ),
        "out_zip": str(config.out_zip),
        "sha256": zip_sha,
        "n_templates": len(templates),
        "pca_microstates": sorted(microstates.keys()),
        "n_targets": len(per_target),
        "n_gate_passed": sum(1 for r in per_target if r["gate_passed"]),
        "stage_counts": dict(Counter(r["stage_used"] for r in per_target)),
        "receptor_counts": dict(Counter(r["receptor_key"] for r in per_target)),
        "workers_used": workers,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_target": per_target,
    }
    config.out_telemetry.parent.mkdir(parents=True, exist_ok=True)
    config.out_telemetry.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    return telemetry
