# Vendored OpenBind Official Submission Validator

[`structure_validation.py`](structure_validation.py) is the verbatim [OpenADMET](https://openadmet.org/) / [OpenBind](https://openbind.uk/) Blind Challenge 1 official structure submission validator (`validate_structure_submission`), re-exported by [`__init__.py`](__init__.py). OpenADMET / OpenBind Consortium licenses both files under `Apache-2.0` (see [`REUSE.toml`](../../REUSE.toml) and [`NOTICE`](../../NOTICE)).

## What It Checks

For a `.zip` archive of PDB files, `validate_structure_submission` verifies four requirements:

- Every expected target ID exists in the archive (or `400` `.pdb` entries when `expected_ids` is `None`).
- Each PDB parses in `MDAnalysis.Universe` with at most three chains (`u.segments`).
- Every structure contains exactly one `LIG` residue.
- If the caller supplies `expected_ligand_smiles`, RDKit parses `LIG` and matches its bond graph to the reference SMILES via `AllChem.AssignBondOrdersFromTemplate`.

## Why It Runs in an Isolated Subprocess

Our pipeline keeps this file verbatim and runs it in a dedicated subprocess rather than importing it directly:

1. **Optional `MDAnalysis` environment split:** [`pixi.toml`](../../pixi.toml) declares `mdanalysis >= 2.8` inside `[feature.validation]` (locked to `2.11.0` in `pixi.lock`), which enters the Pixi `dev` environment rather than `default`, `prep`, or `physics`. Spawning `.pixi/envs/dev/bin/python` keeps [`gates.py`](../../src/scienting/openbind1/validation/gates.py) importable without `MDAnalysis`.
2. **File-handle and logger isolation:** Upstream `structure_validation.py` opens a fresh `MDAnalysis.Universe` per PDB without closing `u.trajectory`, leaving reader handles open until cyclic garbage collection. It also toggles process-global `RDLogger` state without a `finally:` block. A short-lived subprocess reclaims all handles on exit and protects caller logging.

## Call Sites

- **Stage-08 release certification:** [`scripts/apply_hygiene_rules.py`](../../scripts/apply_hygiene_rules.py) (`_run_isolated_mdanalysis_validation`) certifies the Stage-08 hygiene archive (`hygiene_rules_ab.zip`). [`scripts/build_final_release.py`](../../scripts/build_final_release.py) reuses that helper to certify `results/releases/submission.zip` and write `mdanalysis_isolated_audit` to `submission.telemetry.json` for Stage 09.
- **Archive-level verification gate:** [`src/scienting/openbind1/validation/gates.py`](../../src/scienting/openbind1/validation/gates.py) (`_run_official_openbind_validator`) runs the validator from `validate_submission_archive`, which [`scripts/package_and_verify_submission.py`](../../scripts/package_and_verify_submission.py) calls under `--assert-pb-400`. Lightweight `validate_submission_zip` and `scienting-openbind1 verify` instead run `MDAnalysis`-free `gemmi` + `RDKit` parity checks.
