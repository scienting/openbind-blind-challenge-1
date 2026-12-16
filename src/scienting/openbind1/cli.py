# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for the Scienting OpenBind Blind Challenge 1 package."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Annotated

import typer

from scienting.openbind1 import __version__
from scienting.openbind1.validation.gates import validate_submission_zip

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _load_expected_smiles_csv(csv_path: Path) -> dict[str, str]:
    """Load ``target_id -> SMILES`` from Blind-400 triage or official blinded CSV."""
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            msg = f"CSV file has no header row: {csv_path}"
            raise ValueError(msg)
        cols = {c.lower(): c for c in reader.fieldnames}
        id_col = cols.get("molecule_name") or cols.get("target_id") or cols.get("id")
        smi_col = cols.get("smiles") or cols.get("canonical_smiles")
        if id_col is None or smi_col is None:
            msg = f"Expected molecule_name/SMILES columns in {csv_path}, found {reader.fieldnames}"
            raise ValueError(msg)
        return {
            row[id_col].strip(): row[smi_col].strip()
            for row in reader
            if row.get(id_col) and row.get(smi_col)
        }


@app.callback()
def main() -> None:
    """OpenBind Blind Challenge 1 (ZIKV NS2B-NS3) utilities."""


@app.command()
def version() -> None:
    """Print package version."""
    typer.echo(__version__)


@app.command()
def verify(
    zip_path: Annotated[Path, typer.Argument(help="Path to submission zip archive.")],
    blinded_csv: Annotated[
        Path,
        typer.Option(help="Path to Blind-400 SMILES CSV."),
    ] = Path("data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv"),
    full_gate: Annotated[
        bool,
        typer.Option(
            help="Run full post-serialization chirality, bond, and P4_3 2 2 symwall gate."
        ),
    ] = True,
    posebusters: Annotated[
        bool,
        typer.Option(help="Run PoseBusters v0.6.5 redock (27 non-RMSD checks) inside the gate."),
    ] = False,
    ref_29hn_cif: Annotated[
        Path | None,
        typer.Option(help="Optional 29HN reference mmCIF for P4_3 2 2 symmetry-mate alignment."),
    ] = Path("data/holo_library/pdb_000029hn.cif.gz"),
) -> None:
    """Run structural, chirality, symmetry, and format verification gates on a release archive."""
    if not blinded_csv.exists():
        typer.echo(json.dumps({"ok": False, "errors": [f"SMILES CSV not found: {blinded_csv}"]}))
        raise typer.Exit(code=1)

    smiles_map = _load_expected_smiles_csv(blinded_csv)
    ref_cif = ref_29hn_cif if (ref_29hn_cif is not None and ref_29hn_cif.exists()) else None
    is_valid, errors = validate_submission_zip(
        zip_path,
        expected_ids=set(smiles_map),
        expected_ligand_smiles=smiles_map,
        expected_count=len(smiles_map),
        run_full_gate=full_gate,
        ref_29hn_cif=ref_cif,
        run_posebusters=posebusters,
    )
    report = {
        "zip_path": str(zip_path),
        "expected_count": len(smiles_map),
        "run_full_gate": full_gate,
        "run_posebusters": posebusters,
        "ok": bool(is_valid),
        "n_errors": len(errors),
        "errors": errors,
    }
    typer.echo(json.dumps(report, indent=2))
    if not is_valid:
        raise typer.Exit(code=1)
