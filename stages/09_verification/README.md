# Stage 09 — Structural Certification, Scoring Parity, and Test Suite

Stage 09 serves as the terminal verification gate of `rule all`. Its Snakemake rule `certify_submission_archive` checks the `submission.zip` SHA-256 digest and the certification ledger in [`results/releases/submission.telemetry.json`](../../results/releases/submission.telemetry.json). Stage 09 then runs `pytest`, `ruff`, and strict `mypy` to emit `logs/09_verification_passed.ok`.

## Hard Release Certification Gates

Every PDB in `results/releases/submission.zip` must clear seven orthogonal gates with zero exceptions:

| Gate | Tool / Implementation | Final Submission Result |
|---|---|---|
| PoseBusters `redock` (27 non-RMSD columns; Buttenschoen et al., 2024) | `posebusters==0.6.5` (`config="redock"`, 3D ETKDGv3 template + cleared-tag stereo) | **`400 / 400`** |
| Official challenge validator ([`resources/openbind_tutorial/structure_validation.py`](../../resources/openbind_tutorial/structure_validation.py)) | Isolated `MDAnalysis==2.11.0` (run live in Stage-08 `apply_hygiene_rules.py` & `build_final_release.py`) | **`400 / 400` (`0` errors)** |
| Dual-topology `CONECT` + 3D proximity bonding & IUPAC-2013 stereo | RDKit `proximityBonding=False` & CONECT-stripped `proximityBonding=True` + cleared-tag `AssignStereochemistryFrom3D` | **`400 / 400` (`0` mismatches)** |
| Protein covalent, Proline-aware peptide, `omega`, & `ILE`/`THR` `CB` chirality | Hardened `gates.check_protein_bond_integrity` (`|d_pep - ideal| <= 0.15 Å` [`1.341` Pro / `1.329` non-Pro] + `5σ` warn, `omega`, `ILE`/`THR` `CB`) | **`400 / 400` (`0` violations)** |
| `P4_3 2 2` crystal symmetry-mate clearance | `>= 2.35 Å` via live `gemmi` periodic `P4_3 2 2` symmetry search (`pdb_000029hn.cif.gz` frame) | **`400 / 400` (`0` clashes)** |
| Receptor hygiene and locked-122 immutability | Zero `{7IAD, 7H22, 7I9Q, 7I9O}`; max drift vs. Track-1 physics trunk | **`0` banned; `0.000000 Å` drift** |
| PDB formatting and zero metadata leakage | Flat `blind_challenge_001..400.pdb`, exact `n_ter == 2`, `flavor=4` `CONECT`, `0` `HEADER`/`REMARK` | **`400 / 400`** |

**Validator scope notes.** PoseBusters `redock` enforces a necessary geometric floor. It does not predict binding affinity or pose accuracy. Inside [`src/scienting/openbind1/validation/gates.py`](../../src/scienting/openbind1/validation/gates.py), `validate_submission_zip` adds `useRandomCoords=True` ETKDGv3 retries, wwPDB `5σ` peptide warnings at `0.080`/`0.070 Å` (Engh & Huber, 1991), and `d_pep <= 2.0 Å` guarded `omega` checks. Non-planar `45° < |ω| < 135°` and cis non-Pro `|ω| <= 30°` angles hard-fail, whereas `30–45°` and `135–150°` emit warnings. Post-hardening metrics on `submission.zip` live in [`results/SUBMISSION_CERTIFICATION.md`](../../results/SUBMISSION_CERTIFICATION.md): minimum non-bonded intramolecular distance `2.0294 Å`, maximum `d_pep = 1.4741 Å`, and `0/400` `ILE`/`THR` `CB` inversions.

**CLI coverage boundary.** `scienting-openbind1 verify --posebusters` calls MDAnalysis-free `validate_submission_zip`, running `gemmi`, `RDKit`, and `PoseBusters` across all `400` PDBs. It does **not** run Gate 2 (isolated `MDAnalysis==2.11.0`) or Gate 6 (banned receptors and locked-122 drift). Live official `MDAnalysis==2.11.0` validation runs inside Stage-08 `apply_hygiene_rules.py` and `build_final_release.py`, or via `gates.validate_submission_archive` through [`scripts/package_and_verify_submission.py`](../../scripts/package_and_verify_submission.py) with `--assert-pb-400`.

## OpenStructure `2.12.0` Local Scorer Parity

Local scoring must match the challenge evaluator numerically. Small definition mismatches invalidate internal benchmarks. Across all `10` archived OpenStructure `2.12.0` ground-truth JSONs in [`data/benchmark_142/ost_parity/`](../../data/benchmark_142/ost_parity/) (Studer et al., 2026; Mariani et al., 2013), `src/scienting/openbind1/scoring.py` uses `pocket_mode = "p2p"`, `add_mdl_contacts = True`, `bs_radius = 4.0 Å`, `R0 = 15.0 Å`, and OST's frozen `mask_res`:

| Metric | Max Discrepancy vs. OST `2.12.0` (`10` JSONs) | Parity Tightening |
|---|---|---|
| `LDDT-LP` | `4.16 × 10⁻⁷` | Exact (`0.000000`) to `6` decimal places |
| `BiSyRMSD` | `<= 2.90 × 10⁻⁶ Å` | `30×` tighter than `8.71 × 10⁻⁵ Å` via exact `gemmi.Position` coordinates |
| `lDDT-PLI` | `<= 4.74 × 10⁻⁷` | `69×` tighter than `3.27 × 10⁻⁵` |

`scoring.py` also shares the resonance-automorphism engine in `src/scienting/openbind1/_resonance_core.py` (`Aut_res(G)`). That engine removes Kekulé phantom RMSDs—collapsing `1.03–1.08 Å` to `0.0000 Å` on 180°-flipped benzamidine, benzoate, and nitrobenzene—while keeping chiral penalties intact.

Two scoring flags matter most. Legacy pocket-to-all (`p2a`) drifts by up to `+0.019315` on `7I9M_A1B86`. Omitting `add_mdl_contacts = True` inflates `lDDT-PLI` by up to `+0.0183` across the `10` `ost_parity` complexes (`+0.0058` on `9QS2_A1I9X`) and up to `+0.0559` on misplaced Batch-0 co-fold poses of `9QS2_A1I9X`. `tests/test_lddt_lp.py` locks those defaults and `10/10` OST parity; `tests/test_scoring_gates_and_ranking.py` asserts the tightened `< 5e-6 Å` and `< 1e-6` bounds. Note that `LDDT-LP` acts as an auxiliary pocket diagnostic inside `SCRMSDScorer`. Binary challenge success requires `BiSyRMSD < 1.5 Å`, `lDDT-PLI > 0.8`, and PoseBusters pass.

## Automated Test Suite (`tests/`, 25 Modules)

The deterministic `pytest` suite spans `25` modules—`18` root modules plus `7` under `tests/stage0_audit/`—comprising `191` test functions and `221` collected parametrized items.

| Module (`tests/`) | Verified Scope |
|---|---|
| `test_assembly_soak_relief.py` | Stage-08 `submission.zip` immutability, zero restraint-energy leak in stripped strain, screened `dielModel=2, D=4.0`, `Calib-A` torsion FAR/FRR, `--soak-v2` rollback, and Stage-10 workflow guards. |
| `test_checkpoint_integrity.py` | `checkpoint_manifest.json` (`474` entries), `release_asset` and tracked release-archive (`track1_physics_trunk.zip`, `submission.zip`) digest parity, `.gitignore`/tracking hygiene, REUSE/SPDX and `CITATION.cff` lockstep, notebook PII checks, and zero stale-path guards. |
| `test_cli.py` | Package CLI smoke tests (`version`, `verify`). |
| `test_cqm_and_protonation.py` | Track-1 `amber_prep.py` `HIP` preservation (`B:HIP47`/`B:HIP51`, `195` residues), `xtb_cutout.py` boundary charges and `.pc` format, `v2_physics` `$constrain`/`P_0*` keys, `v2_ph48`, and `optimize_water_hydrogens`. |
| `test_gates_and_scoring.py` | `BiSyRMSD`, `lDDT-PLI`, PoseBusters, protonation, Amber-to-PDBQT, `TER`/`CONECT`/header rules, and protein-bond integrity unit tests. |
| `test_lddt_lp.py` | OpenStructure `2.12.0` `10/10` JSON parity, default `add_mdl_contacts`/`p2p` lock, and `p2p` vs. `p2a` guards. |
| `test_license_and_provenance.py` | [`provsnap`](https://github.com/scienting/provsnap) license checks and `955/955` `raw_sha256` provenance verification across `scripts/` and `src/`. |
| `test_pipeline_regressions.py` | Cross-stage checkpoint lineage (`ref_7h2o_canonical.pdb`, `ligand_prep_telemetry.csv` SHA-256 parity), soak atom counts, submission telemetry invariants, and Snakemake path guards. |
| `test_pocket_prior.py` | Deterministic unit and integration tests for the soft `Tyr161`/`Asp129` receptor-state prior. |
| `test_postmortem_analysis.py` | Zero-`scipy` AST guard, pure-NumPy statistical/AURC/adaptive-ECE/Murcko-cluster invariants, stereo & resonance-automorphism evaluator checks, leaderboard rank/tie stability, and materialized Stage-10 Parquet/summary parity and leak guards. |
| `test_prep_soak.py` | `prep/soak.py` finite-difference gradients, `8.5 Å` quintic switch, polar-H LJ floor, H-bond masks, `x_h0 ± 11.0 Å` box, and ZIKV soak-shell regression. |
| `test_presubmission_invariants.py` | In-place pH 4.8 protonation and CIP preservation, blank-element/valence rejection, peptide and D-AA `CA` chirality checks, `Tyr161` tie-breaking, symwall/strain constants, uppercase halogens, and `%8.3f` PDB-rounding peptide checks. |
| `test_prospective_risk_triage.py` | Unit, calibration, `sys.addaudithook` zero-leaderboard enforcement, and Bench-142/Blind-400 JSON self-consistency tests for Stage-10 `risk_triage`. |
| `test_scoring_gates_and_ranking.py` | `Aut_res(G)` 180°-flip invariance, tightened `10/10` OST parity (`< 5e-6 Å` / `< 1e-6`), serial-order and sulfinate/phosphinate symmetry, dual-topology/`n_ter == 2`/27-col `redock`/peptide/`omega`/`CB` gates, and `CORE v2.2` hardening invariants. |
| `test_splits_regression.py` | Symmetric `max(tan_canon, tan_raw)` tautomer-fingerprint masking, Crystal-LOO zero-leakage self-audit, and `benchmark_splits.json` SHA-256 immutability. |
| `test_structure_analysis.py` | Mathematical, geometric, and integration tests for Stage-02 `structure_analysis`. |
| `test_structure_analysis_and_density.py` | Symmetric side-chain canonicalization (`B:Tyr150`), Proline-aware `compute_backbone_peptide_stats`, altloc deduplication, `26`-connected periodic percolation, and `pdbx_DELPHWT` `Fo-Fc` map recovery. |
| `test_track1_physics.py` | Unit and numerical parity tests for Stage-06 Track-1 physics and `full_gpu` helpers. |
| `stage0_audit/test_archives_flagging_and_remap.py` | PoseBusters-first flagging, zero-drift `195`-aa schema remap, and archive SHA-256 verification. |
| `stage0_audit/test_consensus_selector.py` | Local clearance, pocket anchor, and cross-family consensus floor checks. |
| `stage0_audit/test_gate_router.py` | Non-vacuous `GATE-001` branch router and fail-closed Stage-10 CLI guards. |
| `stage0_audit/test_official_metric_parity.py` | Official OpenBind BC1 metric parity inside `stage0_audit/official_metrics.py`. |
| `stage0_audit/test_polymorph_and_defect_calibration.py` | Polymorph-safe symmetry clash checks and frozen native hard-defect calibration guards. |
| `stage0_audit/test_resonance_and_tautomer_acceptors.py` | `Aut_res(G)` serial-order invariance and tautomer-safe non-donor acceptor checks. |
| `stage0_audit/test_streaming_mcs_and_budget.py` | Streaming `276`-target MCS scaffold-flip checks, multi-thread determinism, and budget caps. |

## Scripts, Checkpoints, and Snakemake Rules

- **Snakemake rules:** [`workflow/rules/09_verification.smk`](../../workflow/rules/09_verification.smk) defines `certify_submission_archive`, `run_pytest_suite`, `run_static_checks`, and `verification_gate`.
- **Verification CLIs and validators:** [`src/scienting/openbind1/cli.py`](../../src/scienting/openbind1/cli.py) (`scienting-openbind1 verify`), [`src/scienting/openbind1/validation/gates.py`](../../src/scienting/openbind1/validation/gates.py), [`resources/openbind_tutorial/structure_validation.py`](../../resources/openbind_tutorial/structure_validation.py) (see [`resources/openbind_tutorial/README.md`](../../resources/openbind_tutorial/README.md)), [`scripts/package_and_verify_submission.py`](../../scripts/package_and_verify_submission.py), and [`scripts/build_checkpoint_manifest.py`](../../scripts/build_checkpoint_manifest.py).
- **Checkpoints (`3` manifest entries):** [`results/audit/MODEL_PROVENANCE.json`](../../results/audit/MODEL_PROVENANCE.json), [`results/audit/submission_leaderboard.json`](../../results/audit/submission_leaderboard.json), and `logs/09_verification_passed.ok`. [`results/audit/checkpoint_manifest.json`](../../results/audit/checkpoint_manifest.json), [`CHECKPOINTS.md`](../../CHECKPOINTS.md), and [`results/README.md`](../../results/README.md) index the full release ledger.

## Reproduction

```bash
# Run the full Stage-09 verification gate (archive SHA-256 + telemetry ledger, pytest, ruff, mypy):
pixi run -e dev snakemake --cores 12 logs/09_verification_passed.ok

# Live MDAnalysis-free re-execution (gemmi + RDKit + PoseBusters PB-27) across all 400 PDBs:
pixi run -e dev scienting-openbind1 verify --posebusters results/releases/submission.zip

# Run individual test, static, and manifest checks directly:
pixi run -e dev snakemake --cores 4 logs/09_pytest_passed.ok logs/09_static_checks_passed.ok
pixi run -e dev check-all
pixi run -e dev python scripts/build_checkpoint_manifest.py --check
```
