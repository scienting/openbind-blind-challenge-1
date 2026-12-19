# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Post-mortem oracle evaluation of all 81 hygiene-passing A5 two-fragment merge SDFs."""

from __future__ import annotations

import json
import math
import zipfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from scienting.openbind1.postmortem.counterfactual import _pose_rmsd_worker
from scienting.openbind1.postmortem.counterfactual_summary import mcnemar_exact_p
from scienting.openbind1.postmortem.evaluator import evaluate_target_complex
from scienting.openbind1.postmortem.metrics import wilson_ci95
from scienting.openbind1.postmortem.types import (
    OFFICIAL_BISY_MAX_A,
    OFFICIAL_LDDT_PLI_MIN,
    PostmortemError,
)
from scienting.openbind1.structure_analysis import alignment as sa_align

_WORKER_REF_7H2O: sa_align.ReferenceFrame7H2O | None = None


def _rate_block(k: int, n: int) -> dict[str, Any]:
    """Return hit count, denominator, rate, and Wilson 95% CI."""
    lo, hi = wilson_ci95(k, n) if n > 0 else (math.nan, math.nan)
    return {
        "n": int(n),
        "hits": int(k),
        "rate": (k / float(n)) if n > 0 else math.nan,
        "wilson95": [lo, hi],
    }


def _init_worker(ref_7h2o_pdb_str: str) -> None:
    """Initialize worker 7H2O reference frame and silence RDKit warnings."""
    global _WORKER_REF_7H2O
    rdlogger: Any = RDLogger
    rdlogger.DisableLog("rdApp.warning")
    _WORKER_REF_7H2O = sa_align.load_reference_7h2o(Path(ref_7h2o_pdb_str))


def build_a5_complex_pdb(rec_pdb_text: str, sdf_path: Path) -> str:
    """Combine a canonical 7H2O-frame medoid receptor PDB with an aligned A5 merge SDF."""
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
    mols = [m for m in suppl if m is not None]
    if not mols:
        raise PostmortemError(f"Failed to parse A5 merge SDF: {sdf_path.name}")
    mol = Chem.RemoveAllHs(Chem.Mol(mols[0]))
    if mol.GetNumConformers() == 0:
        raise PostmortemError(f"A5 merge SDF lacks 3D coordinates: {sdf_path.name}")
    elem_counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol().upper()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        aname = f"{sym}{elem_counts[sym]}"[:4]
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f" {aname:<3s}" if len(sym) == 1 and len(aname) < 4 else f"{aname:<4s}")
        info.SetResidueName("LIG")
        info.SetChainId("C")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        info.SetOccupancy(1.0)
        info.SetTempFactor(20.0)
        atom.SetMonomerInfo(info)
    rec_lines = [
        ln.rstrip() for ln in rec_pdb_text.splitlines() if ln.startswith(("ATOM  ", "TER"))
    ]
    if rec_lines and not rec_lines[-1].startswith("TER"):
        rec_lines.append("TER")
    rec_serials = [
        int(ln[6:11])
        for ln in rec_lines
        if ln.startswith(("ATOM  ", "TER")) and ln[6:11].strip().isdigit()
    ]
    max_ser = max(rec_serials) if rec_serials else 0
    if max_ser + mol.GetNumAtoms() > 99999:
        raise PostmortemError(
            f"PDB 5-digit serial overflow assembling {sdf_path.name}: "
            f"{max_ser} + {mol.GetNumAtoms()} > 99999"
        )
    out_lines = list(rec_lines)
    for ln in Chem.MolToPDBBlock(mol, flavor=4).splitlines():
        if ln.startswith(("HETATM", "ATOM  ")):
            ser = int(ln[6:11]) + max_ser
            out_lines.append(f"{ln[:6]}{ser:5d}{ln[11:]}")
        elif ln.startswith("CONECT"):
            toks = [
                int(ln[i : i + 5]) + max_ser
                for i in range(6, len(ln), 5)
                if ln[i : i + 5].strip().isdigit()
            ]
            out_lines.append("CONECT" + "".join(f"{t:5d}" for t in toks))
    out_lines.append("END")
    return "\n".join(out_lines) + "\n"


def _eval_a5_worker(
    task: tuple[str, str, str, str, str, str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate one A5 merge complex against unblinded crystal, S5, and S10 poses."""
    if _WORKER_REF_7H2O is None:
        raise PostmortemError("A5 worker invoked before 7H2O reference initialization")
    tid, smi, ref_txt, a5_pdb, s5_pdb, s10_pdb, meta = task
    rec = evaluate_target_complex(
        target_id=tid,
        smiles=smi,
        ref_pdb_text=ref_txt,
        pred_pdb_text=a5_pdb,
        ref_7h2o=_WORKER_REF_7H2O,
    )
    _, d_s5 = _pose_rmsd_worker((tid, smi, a5_pdb, s5_pdb))
    _, d_s10 = _pose_rmsd_worker((tid, smi, a5_pdb, s10_pdb))
    pb_pass = bool(meta.get("pb27_pass", False))
    pass_off = (
        (rec.bisy_rmsd_a < OFFICIAL_BISY_MAX_A)
        and (rec.lddt_pli > OFFICIAL_LDDT_PLI_MIN)
        and pb_pass
    )
    return {
        "target_id": tid,
        "medoid_rec": str(meta.get("medoid_rec", "")),
        "parent1": str(meta.get("parent1", "")),
        "parent2": str(meta.get("parent2", "")),
        "total_cov": float(meta.get("total_cov", math.nan)),
        "mmff_strain_kcal": float(meta.get("mmff_strain", math.nan)),
        "d_asp129_a": float(meta.get("d_D129_A", math.nan)),
        "s1_ifp_count": int(meta.get("s1_ifp_count", 0)),
        "pb27_pass": pb_pass,
        "unlocked_for_stage2": bool(meta.get("unlocked_for_stage2", False)),
        "tier_v2": str(meta.get("tier_v2", "")),
        "a5_bisy_rmsd_a": rec.bisy_rmsd_a,
        "a5_lddt_pli": rec.lddt_pli,
        "a5_lddt_lp": rec.lddt_lp,
        "a5_pass_bisy_1p5": rec.bisy_rmsd_a < OFFICIAL_BISY_MAX_A,
        "a5_pass_lddt_pli": rec.lddt_pli > OFFICIAL_LDDT_PLI_MIN,
        "a5_pass_official": pass_off,
        "a5_vs_s5_lig_rmsd_a": d_s5,
        "a5_vs_s10_lig_rmsd_a": d_s10,
        "a5_quadrant": rec.sub_quadrant,
    }


def _slice_summary(sub: pl.DataFrame) -> dict[str, Any]:
    """Summarize A5, S5, S10, and hybrid oracle metrics across one slice."""
    k_a5 = int(sub["a5_pass_official"].cast(pl.Int64).sum())
    k_s5 = int(sub["s5_pass_official"].cast(pl.Int64).sum())
    k_s10 = int(sub["s10_pass_official"].cast(pl.Int64).sum())
    k_or = int(sub["oracle_a5_or_s10_pass"].cast(pl.Int64).sum())
    k_res = int(sub["a5_rescues_s10_miss"].cast(pl.Int64).sum())
    a5_only = int((sub["a5_pass_official"] & (~sub["s5_pass_official"])).cast(pl.Int64).sum())
    s5_only = int(((~sub["a5_pass_official"]) & sub["s5_pass_official"]).cast(pl.Int64).sum())
    return {
        "n": sub.height,
        "a5": _rate_block(k_a5, sub.height),
        "s5": _rate_block(k_s5, sub.height),
        "s10": _rate_block(k_s10, sub.height),
        "oracle_a5_or_s10": _rate_block(k_or, sub.height),
        "a5_rescues_s10_miss_count": k_res,
        "a5_vs_s5_mcnemar_p": mcnemar_exact_p(a5_only, s5_only),
        "a5_mean_bisy_a": float(np.mean(sub["a5_bisy_rmsd_a"].to_numpy()))
        if sub.height
        else math.nan,
        "a5_median_bisy_a": float(np.median(sub["a5_bisy_rmsd_a"].to_numpy()))
        if sub.height
        else math.nan,
        "a5_mean_lddt_pli": float(np.mean(sub["a5_lddt_pli"].to_numpy()))
        if sub.height
        else math.nan,
        "a5_mean_lddt_lp": float(np.mean(sub["a5_lddt_lp"].to_numpy())) if sub.height else math.nan,
        "median_rmsd_a5_vs_s5_a": float(np.median(sub["a5_vs_s5_lig_rmsd_a"].to_numpy()))
        if sub.height
        else math.nan,
        "median_rmsd_a5_vs_s10_a": float(np.median(sub["a5_vs_s10_lig_rmsd_a"].to_numpy()))
        if sub.height
        else math.nan,
    }


def evaluate_a5_merges_oracle(
    *,
    a5_manifest_json: Path,
    receptors_154_dir: Path,
    target_smiles: Mapping[str, str],
    unblinded_dir: Path,
    track1_physics_zip: Path,
    submission_zip: Path,
    ref_7h2o_pdb: Path,
    df_per_target: pl.DataFrame,
    df_cf: pl.DataFrame,
    workers: int = 8,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score all 81 hygiene-passing A5 two-fragment merge SDFs against crystals, S5, and S10."""
    raw_man = json.loads(a5_manifest_json.read_text(encoding="utf-8"))
    entries = [e for e in raw_man.get("entries", []) if e.get("all_hygiene_pass")]
    if not entries:
        raise PostmortemError(f"Zero all_hygiene_pass entries found in {a5_manifest_json}")

    a5_dir = a5_manifest_json.parent
    rec_cache: dict[str, str] = {}
    tasks: list[tuple[str, str, str, str, str, str, dict[str, Any]]] = []
    with (
        zipfile.ZipFile(track1_physics_zip, "r") as z5,
        zipfile.ZipFile(submission_zip, "r") as z10,
    ):
        for entry in sorted(entries, key=lambda e: str(e["molecule_name"])):
            tid = str(entry["molecule_name"])
            med = str(entry["medoid_rec"])
            if med not in rec_cache:
                rec_path = receptors_154_dir / f"{med}.pdb"
                if not rec_path.is_file():
                    raise PostmortemError(f"Missing A5 medoid receptor PDB: {rec_path}")
                rec_cache[med] = rec_path.read_text(encoding="utf-8", errors="replace")
            sdf_path = a5_dir / f"{tid}_a5.sdf"
            if not sdf_path.is_file():
                raise PostmortemError(f"Missing A5 merge SDF for {tid}: {sdf_path.name}")
            a5_pdb = build_a5_complex_pdb(rec_cache[med], sdf_path)
            ref_txt = (unblinded_dir / f"{tid}.pdb").read_text(encoding="utf-8", errors="replace")
            s5_txt = z5.read(f"{tid}.pdb").decode("utf-8", errors="replace")
            s10_txt = z10.read(f"{tid}.pdb").decode("utf-8", errors="replace")
            tasks.append((tid, target_smiles[tid], ref_txt, a5_pdb, s5_txt, s10_txt, entry))

    if workers <= 1:
        _init_worker(str(ref_7h2o_pdb))
        rows = [_eval_a5_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(str(ref_7h2o_pdb),)
        ) as pool:
            rows = list(pool.map(_eval_a5_worker, tasks))

    s10_s5 = df_per_target.select(
        [
            "target_id",
            "track",
            "selected_engine",
            "a5_loaded",
            pl.col("bisy_rmsd_a").alias("s10_bisy_rmsd_a"),
            pl.col("lddt_pli").alias("s10_lddt_pli"),
            pl.col("pass_official").alias("s10_pass_official"),
        ]
    ).join(
        df_cf.select(["target_id", "s5_bisy_rmsd_a", "s5_lddt_pli", "s5_pass_official"]),
        on="target_id",
        how="inner",
    )
    df = (
        pl.DataFrame(rows, infer_schema_length=None)
        .join(s10_s5, on="target_id", how="inner")
        .with_columns(
            (pl.col("a5_pass_official") & (~pl.col("s10_pass_official"))).alias(
                "a5_rescues_s10_miss"
            ),
            (pl.col("a5_pass_official") | pl.col("s10_pass_official")).alias(
                "oracle_a5_or_s10_pass"
            ),
            (pl.col("a5_pass_official") | pl.col("s5_pass_official")).alias("oracle_a5_or_s5_pass"),
        )
        .sort("target_id")
    )
    by_tier = {
        str(t): _slice_summary(df.filter(pl.col("tier_v2") == t))
        for t in sorted(df["tier_v2"].unique().to_list())
    }
    summary = {
        "n_hygiene_pass_scored": df.height,
        "all_81": _slice_summary(df),
        "unlocked_for_stage2": _slice_summary(df.filter(pl.col("unlocked_for_stage2"))),
        "locked_track1": _slice_summary(df.filter(~pl.col("unlocked_for_stage2"))),
        "by_tier": by_tier,
        "a5_rescues_s10_miss_targets": df.filter(pl.col("a5_rescues_s10_miss"))[
            "target_id"
        ].to_list(),
    }
    return df, summary
