# Pipeline Stages (`01`–`10`) Index

Each stage in the OpenBind Blind Challenge 1 workflow maps one-to-one between a Snakemake rule file under [`workflow/rules/`](../workflow/rules/) and a guide below.
Start with [`WALKTHROUGH.md`](../WALKTHROUGH.md) for commands.
Cryptographic digests and storage classes for all `479` artifacts live in [`CHECKPOINTS.md`](../CHECKPOINTS.md).

## Stage Map

| Stage | Guide | Snakemake Rules | Key Scripts | Key Checkpoints | Execution Mode |
|---|---|---|---|---|---|
| **01** | [`01_data/`](01_data/README.md) | [`01_data.smk`](../workflow/rules/01_data.smk) | Drivers: `extract_canonical_7h2o.py`, `verify_provenance.py`; CLIs/helpers: `fetch_zikv_pdb_ids.py`, `prepare_msa_and_ost.py` | [`provsnap`](https://github.com/scienting/provsnap) locks (`data/manifests/`), `data/msa/195aa/`, `ref_7h2o_canonical.pdb`, `pdb_000029hn.cif.gz` | `mode=replay` (verify locks/MSA) & `mode=full_gpu` (fetch + bootstrap) |
| **02** | [`02_structure_analysis/`](02_structure_analysis/README.md) | [`02_structure_analysis.smk`](../workflow/rules/02_structure_analysis.smk) | `analyze_structures.py`, `export_molstar_{ensembles,pocket_features,density,channels}.py` | `15` `data/processed/*.parquet` tables, `crystallographic_stats.json`, `solvent_channels_summary.json`, `results/molstar/` | `mode=full_gpu` (`git_tracked` in `replay`; Mol\* rules explicit-target) |
| **03** | [`03_holo_library/`](03_holo_library/README.md) | [`03_holo_library.smk`](../workflow/rules/03_holo_library.smk) | `categorize_mmcifs.py`, `build_holo_library.py`, `build_benchmark_142.py`, `standardize_receptors.py` | `CATALOG.csv`, `187` S1 ligands, `receptors_154/`, `ZIKV-Bench-142`, `ost_parity/` | `mode=full_gpu` (`git_tracked` in `replay`) |
| **04** | [`04_triage_and_splits/`](04_triage_and_splits/README.md) | [`04_triage_and_splits.smk`](../workflow/rules/04_triage_and_splits.smk) | `build_triage.py`, `build_benchmark_splits.py`, `map_receptors.py`, `build_compatibility_matrix.py`, `audit_ligand_prep.py` | `blind400_starting_structure_map.csv`, `benchmark_splits.json`, `ligand_prep_telemetry.csv` | `mode=full_gpu` (`git_tracked` in `replay`) |
| **05** | [`05_soak_and_hotspots/`](05_soak_and_hotspots/README.md) | [`05_soak_and_hotspots.smk`](../workflow/rules/05_soak_and_hotspots.smk) | `prepare_waters_and_ensemble.py`, `build_mscs_hotspots.py`, `prepare_protomers.py`, `build_soak_shells.py` | `water_manifest_154.json`, `zicpro_mscs_hotspots.json`, `receptors_soak_ph48/`, 6-span wall | `mode=full_gpu` (`git_tracked` in `replay`; OpenMM uses `physics_soak.sif`) |
| **06** | [`06_physics_trunk/`](06_physics_trunk/README.md) | [`06_physics_trunk.smk`](../workflow/rules/06_physics_trunk.smk) | `run_track1_physics.py` | [`results/releases/track1_physics_trunk.zip`](../results/releases/track1_physics_trunk.zip) (`git_tracked`) | `mode=replay` (verify SHA-256) & `mode=full_gpu` (rebuild via `physics_soak.sif`) |
| **07** | [`07_cofolding/`](07_cofolding/README.md) | [`07_cofolding.smk`](../workflow/rules/07_cofolding.smk) | `run_batched_cofold.py`, `build_fragment_merges.py`, `cofold_utils.py` | `6` `ob1_stage2_chunk0{0..5}` tarballs (`5,560` CIFs), `81` `A5` SDFs, `batch0_cofold_validation.json` | `mode=replay` (verify SHA-256) & `mode=full_gpu` (GPU `cofold.sif` + A5) |
| **08** | [`08_assembly/`](08_assembly/README.md) | [`08_assembly.smk`](../workflow/rules/08_assembly.smk) | `select_and_assemble.py`, `apply_hygiene_rules.py`, `build_final_release.py` | `submission.zip`, `submission.telemetry.json`, `base_assembly.telemetry.json`, `base_assembly.zip` | Both `mode=replay` (byte-exact CPU) & `mode=full_gpu` |
| **09** | [`09_verification/`](09_verification/README.md) | [`09_verification.smk`](../workflow/rules/09_verification.smk) | Rules: inline certification, `pytest`, `ruff`, `mypy`; opt-in CLI: `scienting-openbind1 verify` | `logs/09_verification_passed.ok`; tracked ledgers: `MODEL_PROVENANCE.json`, `submission_leaderboard.json` | Both `mode=replay` & `mode=full_gpu` |
| **10** | [`10_audits/`](10_audits/README.md) | [`10_audits.smk`](../workflow/rules/10_audits.smk) | Drivers: `run_stage0_gate.py`, `run_pocket_prior_audit.py`, `extract_gnina_loso_diagnostics.py`, `run_prospective_risk_triage.py`, `run_postmortem_analysis.py`; CLIs: `install_gnina_audit_binary.py`, `package_and_verify_submission.py` | `stage0_verdict.json`, `pocket_prior_summary.json`, `blind400_pocket_prior.parquet`, `bench142_gnina_oof_report.json`, `blind400_prospective_risk_{triage.csv,manifest.json}`, `track1_physics_trunk_posebusters.json`, `cofold_pool_posebusters.json`, `11` `postmortem_*.parquet` tables, `postmortem_summary.json` | Opt-in (`opt_in_audits` flags in [`config/workflow.yaml`](../config/workflow.yaml)) |

## Related Navigation Guides

- **Project overview:** [`README.md`](../README.md) summarizes final Blind-400 and public-200 results, key terms, and quickstart commands.
- **Package architecture:** [`src/README.md`](../src/README.md) maps `100` modules across `8` subpackages.
- **Script catalog:** [`scripts/README.md`](../scripts/README.md) classifies all `37` pipeline scripts by stage and execution role.
- **Data and results:** [`data/README.md`](../data/README.md) and [`results/README.md`](../results/README.md) cover layouts, licensing, and tracked checkpoints across the repository.
- **Container environments:** [`containers/README.md`](../containers/README.md) lists Apptainer and Docker build recipes plus public weight mounts.
