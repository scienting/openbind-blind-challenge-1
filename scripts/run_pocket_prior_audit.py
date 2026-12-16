# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Opt-in CLI for calibrated soft Tyr161/Asp129 receptor-state prior & co-fold pocket audit."""

from __future__ import annotations

import argparse
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gemmi
import polars as pl

from scienting.openbind1.pocket_prior import (
    SoftReceptorStatePrior,
    load_holo_training_examples,
    measure_receptor_quadrant,
)
from scienting.openbind1.structure_analysis import load_reference_7h2o


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the soft receptor-state prior audit."""
    parser = argparse.ArgumentParser(
        description="Fit pre-cutoff soft Tyr161/Asp129 receptor-state prior and audit Blind-400."
    )
    parser.add_argument(
        "--holo-catalog",
        type=Path,
        default=Path("data/holo_library/s1_holo_catalog.csv"),
        help="Pre-cutoff aligned S1 holo ligand catalog CSV.",
    )
    parser.add_argument(
        "--plasticity-parquet",
        type=Path,
        default=Path("data/processed/pocket_plasticity.parquet"),
        help="Processed pocket plasticity Parquet (schema >= 2.0.0).",
    )
    parser.add_argument(
        "--entries-catalog",
        type=Path,
        default=Path("data/processed/zikv_entries_catalog.parquet"),
        help="ZIKV entries catalog Parquet with public_on dates for <= 2025-06-30 cutoff.",
    )
    parser.add_argument(
        "--blind-triage-csv",
        type=Path,
        default=Path("data/triage/blind400_triage.csv"),
        help="Blind-400 ligand SMILES table.",
    )
    parser.add_argument(
        "--ref-7h2o-pdb",
        type=Path,
        default=Path("data/holo_library/receptors_154/7H2O.pdb"),
        help="Canonical 7H2O reference PDB for optional co-fold quadrant measurement.",
    )
    parser.add_argument(
        "--submission-zip",
        type=Path,
        default=None,
        help="Optional submission ZIP whose co-folded receptors will be audited for discrepancies.",
    )
    parser.add_argument(
        "--out-parquet",
        type=Path,
        default=Path("results/audit/blind400_pocket_prior.parquet"),
        help="Output Parquet path for per-ligand soft quadrant probabilities.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/audit/pocket_prior_summary.json"),
        help="Output JSON path for leave-one-scaffold-out CV and audit summary.",
    )
    return parser.parse_args(argv)


def _audit_submission_zip(
    *,
    zip_path: Path,
    smiles_by_target: dict[str, str],
    prior: SoftReceptorStatePrior,
    ref_7h2o_pdb: Path,
) -> list[dict[str, Any]]:
    ref = load_reference_7h2o(ref_7h2o_pdb)
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if member.endswith("/") or not member.lower().endswith((".pdb", ".cif")):
                continue
            tid = Path(member).stem
            smi = smiles_by_target.get(tid)
            if smi is None:
                continue
            raw_text = zf.read(member).decode("utf-8", errors="replace")
            st = (
                gemmi.read_pdb_string(raw_text)
                if member.lower().endswith(".pdb")
                else gemmi.make_structure_from_block(gemmi.cif.read_string(raw_text).sole_block())
            )
            obs_quad, obs_tyr, obs_asp = measure_receptor_quadrant(st, ref)
            rec = prior.audit_cofold_pocket_state(
                target_id=tid,
                smiles=smi,
                observed_quadrant=obs_quad,
                observed_tyr161_oh_shift_a=obs_tyr,
                observed_asp129_chi1_deg=obs_asp,
            )
            rows.append(asdict(rec))
    return rows


def main(argv: list[str] | None = None) -> int:
    """Fit prior, evaluate leave-one-scaffold-out CV, score Blind-400, and optionally audit ZIP."""
    args = parse_args(argv)
    examples = load_holo_training_examples(
        s1_holo_catalog_csv=args.holo_catalog,
        pocket_plasticity_parquet=args.plasticity_parquet,
        entries_catalog_parquet=args.entries_catalog,
    )
    prior = SoftReceptorStatePrior(examples)
    cv = prior.evaluate_leave_one_scaffold_out_cv()

    blind_df = pl.read_csv(args.blind_triage_csv)
    smiles_by_target: dict[str, str] = {}
    pred_rows: list[dict[str, Any]] = []
    for row in blind_df.iter_rows(named=True):
        tid = str(row["molecule_name"])
        smi = str(row["smiles"])
        smiles_by_target[tid] = smi
        pred = prior.predict_smiles(query_id=tid, smiles=smi)
        pred_rows.append(
            {
                "molecule_name": tid,
                "modal_quadrant": pred.modal_quadrant,
                "p_compact_t": round(pred.quadrant_probs["compact_t"], 5),
                "p_expanded_t": round(pred.quadrant_probs["expanded_t"], 5),
                "p_compact_gminus": round(pred.quadrant_probs["compact_g-"], 5),
                "p_expanded_gminus": round(pred.quadrant_probs["expanded_g-"], 5),
                "p_tyr161_expanded": round(pred.p_tyr161_expanded, 5),
                "p_asp129_gminus": round(pred.p_asp129_gminus, 5),
                "shannon_entropy_bits": round(pred.shannon_entropy_bits, 5),
                "effective_neighbor_count": round(pred.effective_neighbor_count, 4),
                "max_tanimoto_to_holo": round(pred.max_tanimoto_to_holo, 5),
                "nearest_holo_entry_id": pred.nearest_holo_entry_id,
            }
        )

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df = pl.DataFrame(pred_rows)
    out_df.write_parquet(args.out_parquet)

    modal_counts = {
        str(r["modal_quadrant"]): int(r["len"])
        for r in out_df.group_by("modal_quadrant")
        .len()
        .sort("modal_quadrant")
        .iter_rows(named=True)
    }
    audit_rows: list[dict[str, Any]] = []
    if args.submission_zip is not None:
        if not args.submission_zip.is_file():
            msg = f"Explicit --submission-zip not found: {args.submission_zip}"
            raise FileNotFoundError(msg)
        audit_rows = _audit_submission_zip(
            zip_path=args.submission_zip,
            smiles_by_target=smiles_by_target,
            prior=prior,
            ref_7h2o_pdb=args.ref_7h2o_pdb,
        )

    summary = {
        "schema_version": "1.0.0",
        "n_holo_training_examples": prior.n_training_examples,
        "empirical_base_rates": {k: round(v, 5) for k, v in prior.base_rates.items()},
        "leave_one_scaffold_out_cv": {
            k: round(v, 5) if isinstance(v, float) else v for k, v in asdict(cv).items()
        },
        "blind400_summary": {
            "n_targets": len(pred_rows),
            "modal_quadrant_counts": modal_counts,
            "n_high_confidence_neff_ge_3": int(
                out_df.filter(pl.col("effective_neighbor_count") >= 3.0).height
            ),
            "mean_shannon_entropy_bits": round(float(out_df["shannon_entropy_bits"].mean()), 4),
        },
        "cofold_pocket_audit": {
            "submission_zip": str(args.submission_zip) if args.submission_zip else None,
            "n_audited": len(audit_rows),
            "n_discrepancies": sum(1 for r in audit_rows if r["is_induced_fit_discrepancy"]),
            "discrepancies": [r for r in audit_rows if r["is_induced_fit_discrepancy"]],
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
