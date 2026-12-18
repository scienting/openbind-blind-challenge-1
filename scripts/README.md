# Pipeline Scripts (`scripts/`, `37` Files)

All `37` tracked Python scripts under `scripts/` fall into three roles: `31` Snakemake rule drivers, `4` standalone CLIs, and `2` shared helper modules.
Stage `09` ([`09_verification.smk`](../workflow/rules/09_verification.smk)) invokes `pytest`, `ruff`, `mypy`, and inline verification checks directly rather than a separate driver under `scripts/`.

## 1. Snakemake Rule Drivers (`31` Scripts)

| Stage | Script | Snakemake Rule | Rule File | Mode | Purpose |
|---|---|---|---|---|---|
| **01** | [`extract_canonical_7h2o.py`](extract_canonical_7h2o.py) | `bootstrap_reference_7h2o` | [`01_data.smk`](../workflow/rules/01_data.smk) | `full_gpu` | Extract canonical `195-aa` (`1,476` heavy-atom) `7H2O` reference PDB from raw mmCIF. |
| **01** | [`verify_provenance.py`](verify_provenance.py) | `verify_provenance` | [`01_data.smk`](../workflow/rules/01_data.smk) | `full_gpu` | Audit [`provsnap`](https://github.com/scienting/provsnap) lockfiles, raw exports, lockfile licensing, and `results/` hygiene. |
| **02** | [`analyze_structures.py`](analyze_structures.py) | `analyze_raw_structures` | [`02_structure_analysis.smk`](../workflow/rules/02_structure_analysis.smk) | `full_gpu` | Compute all `15` native-frame/aligned Parquets under `data/processed/` and `crystallographic_stats.json`. |
| **02** | [`export_molstar_ensembles.py`](export_molstar_ensembles.py) | `export_molstar_ensembles` | [`02_structure_analysis.smk`](../workflow/rules/02_structure_analysis.smk) | `full_gpu` (explicit) | Export curated Mol\* quadrant, NS2B switch, medoid, and RMSF `.mvsx` scenes. |
| **02** | [`export_molstar_pocket_features.py`](export_molstar_pocket_features.py) | `export_molstar_pocket_features` | [`02_structure_analysis.smk`](../workflow/rules/02_structure_analysis.smk) | `full_gpu` (explicit) | Export Mol\* subpocket, chemotype, water/DMSO cluster, and symmetry-wall `.mvsx` scenes. |
| **02** | [`export_molstar_density.py`](export_molstar_density.py) | `export_molstar_density` | [`02_structure_analysis.smk`](../workflow/rules/02_structure_analysis.smk) | `full_gpu` (explicit) | Export native-frame mmCIFs, trimmed `2Fo-Fc` CCP4 density maps, and Mol\* density scenes. |
| **02** | [`export_molstar_channels.py`](export_molstar_channels.py) | `export_molstar_channels` | [`02_structure_analysis.smk`](../workflow/rules/02_structure_analysis.smk) | `full_gpu` (explicit) | Compute periodic `26`-connected `P4_3 2 2` solvent channels and export `.mvsx` channel scene. |
| **03** | [`categorize_mmcifs.py`](categorize_mmcifs.py) | `categorize_mmcifs` | [`03_holo_library.smk`](../workflow/rules/03_holo_library.smk) | `full_gpu` | Categorize all `243` ZIKV and flavivirus mmCIFs by site and space group into `CATALOG.csv`. |
| **03** | [`build_holo_library.py`](build_holo_library.py) | `build_holo_library` | [`03_holo_library.smk`](../workflow/rules/03_holo_library.smk) | `full_gpu` | Build the `187`-entry clean S1 holo catalog, aligned SDFs, `5`-state panel, waters, and symwall. |
| **03** | [`build_benchmark_142.py`](build_benchmark_142.py) | `build_benchmark_142` | [`03_holo_library.smk`](../workflow/rules/03_holo_library.smk) | `full_gpu` | Build and freeze the `142`-target non-covalent `P4_3 2 2` `ZIKV-Bench-142` benchmark. |
| **03** | [`standardize_receptors.py`](standardize_receptors.py) | `standardize_receptors` | [`03_holo_library.smk`](../workflow/rules/03_holo_library.smk) | `full_gpu` | Standardize all `154` closed WT `P4_3 2 2` receptors (`1,476` heavy atoms), rank by LOO `LDDT-LP`, and trim symwall. |
| **04** | [`build_triage.py`](build_triage.py) | `build_triage` | [`04_triage_and_splits.smk`](../workflow/rules/04_triage_and_splits.smk) | `full_gpu` | Compute clean S1-only Blind-400 chemical triage tiers (`blind400_triage.{csv,json}`). |
| **04** | [`build_benchmark_splits.py`](build_benchmark_splits.py) | `build_benchmark_splits` | [`04_triage_and_splits.smk`](../workflow/rules/04_triage_and_splits.smk) | `full_gpu` | Build zero-leakage Crystal-LOO, Series-LOO, subgraph, and temporal splits (`unseen17`). |
| **04** | [`map_receptors.py`](map_receptors.py) | `map_receptors` | [`04_triage_and_splits.smk`](../workflow/rules/04_triage_and_splits.smk) | `full_gpu` | Benchmark zero-leakage starting-receptor mapping policies across `ZIKV-Bench-142`. |
| **04** | [`build_compatibility_matrix.py`](build_compatibility_matrix.py) | `build_compatibility_matrix` | [`04_triage_and_splits.smk`](../workflow/rules/04_triage_and_splits.smk) | `full_gpu` | Build 3D compatibility matrix and final Track-1 (`122`) vs. Track-2 (`278`) routing map. |
| **04** | [`audit_ligand_prep.py`](audit_ligand_prep.py) | `audit_ligand_prep` | [`04_triage_and_splits.smk`](../workflow/rules/04_triage_and_splits.smk) | `full_gpu` | Audit `pH 4.8` ligand protonation, stereochemistry, and PDB `CONECT` serialization (`542` ligands). |
| **05** | [`prepare_waters_and_ensemble.py`](prepare_waters_and_ensemble.py) | `prepare_waters_and_ensemble` | [`05_soak_and_hotspots.smk`](../workflow/rules/05_soak_and_hotspots.smk) | `full_gpu` | Compile `154`-receptor conserved water manifest and `5`-state in-Python OST-2.12.0-parity `LDDT-LP` ensemble ablation. |
| **05** | [`build_mscs_hotspots.py`](build_mscs_hotspots.py) | `build_mscs_hotspots` | [`05_soak_and_hotspots.smk`](../workflow/rules/05_soak_and_hotspots.smk) | `full_gpu` | Compile the `131`-DMSO all-atom crystallographic MSCS hotspot map (`zicpro_mscs_hotspots.json`). |
| **05** | [`prepare_protomers.py`](prepare_protomers.py) | `prepare_protomers` | [`05_soak_and_hotspots.smk`](../workflow/rules/05_soak_and_hotspots.smk) | `full_gpu` | Protonate `154` `pH 4.8` receptors (OpenMM) and enumerate `175` protomer pairs + ring-NH tautomers. |
| **05** | [`build_soak_shells.py`](build_soak_shells.py) | `build_soak_shells` | [`05_soak_and_hotspots.smk`](../workflow/rules/05_soak_and_hotspots.smk) | `full_gpu` | Build ACE/NME-capped 6-span `P4_3 2 2` symwall and `154` OpenMM `pH 4.8` crystal-soak shells. |
| **06** | [`run_track1_physics.py`](run_track1_physics.py) | `build_track1_physics_trunk` | [`06_physics_trunk.smk`](../workflow/rules/06_physics_trunk.smk) | `full_gpu` | Rebuild the `400`-target Track-1 `GFN2-xTB+ALPB` `cQM-IntCycle` archive from raw inputs. |
| **07** | [`run_batched_cofold.py`](run_batched_cofold.py) | `run_cofold_chunk` | [`07_cofolding.smk`](../workflow/rules/07_cofolding.smk) | `full_gpu` | Run batched template-free `Protenix-v1` + `OpenFold3` GPU inference for one chunk (`00`–`05`). |
| **07** | [`build_fragment_merges.py`](build_fragment_merges.py) | `build_fragment_merges` | [`07_cofolding.smk`](../workflow/rules/07_cofolding.smk) | `full_gpu` | Generate `81` hygiene-passing `A5` two-fragment crystallographic tie-breaker SDFs (Engine `E4`/`E1`). |
| **08** | [`select_and_assemble.py`](select_and_assemble.py) | `assemble_base` | [`08_assembly.smk`](../workflow/rules/08_assembly.smk) | `replay + full_gpu` | Run `CORE v2.2` ranking, Hybrid `(a)/(b1)/(b2)/(c)` assembly, and Engine `E2` soak to emit `base_assembly.zip`. |
| **08** | [`apply_hygiene_rules.py`](apply_hygiene_rules.py) | `apply_hygiene_rules` | [`08_assembly.smk`](../workflow/rules/08_assembly.smk) | `replay + full_gpu` | Apply bounded Hygiene Rules `(a)+(b)` and run isolated `MDAnalysis` official-validator certification. |
| **08** | [`build_final_release.py`](build_final_release.py) | `build_submission` | [`08_assembly.smk`](../workflow/rules/08_assembly.smk) | `replay + full_gpu` | Merge `base_assembly.zip` with the `3` Hygiene Rules `(a)+(b)` targets, apply `4`-target medoid arbitration (`mode=replay`) or algorithmic Policy `(a)` arbitration (`mode=full_gpu`), 4-way certify (including isolated `MDAnalysis` validation), and emit `submission.zip` + telemetry. |
| **10** | [`run_stage0_gate.py`](run_stage0_gate.py) | `run_stage0_gate_audit` | [`10_audits.smk`](../workflow/rules/10_audits.smk) | `opt-in` | Execute opt-in `GATE-001` Stage-0 falsification audit (`results/audit/stage0_verdict.json`). |
| **10** | [`run_pocket_prior_audit.py`](run_pocket_prior_audit.py) | `run_pocket_prior_audit` | [`10_audits.smk`](../workflow/rules/10_audits.smk) | `opt-in` | Fit opt-in soft `Tyr161`/`Asp129` receptor-state prior and audit `submission.zip`. |
| **10** | [`extract_gnina_loso_diagnostics.py`](extract_gnina_loso_diagnostics.py) | `extract_gnina_vina_loso_diagnostics` | [`10_audits.smk`](../workflow/rules/10_audits.smk) | `opt-in` | Extract strictly post-hoc CPU GNINA+Vina and `5,520`-CIF Track-2 LOSO diagnostics into `3` feature Parquets and `bench142_gnina_oof_report.json`. |
| **10** | [`run_prospective_risk_triage.py`](run_prospective_risk_triage.py) | `run_prospective_risk_triage_audit` | [`10_audits.smk`](../workflow/rules/10_audits.smk) | `opt-in` | Calibrate zero-leaderboard monotone GLMs and emit Blind-400 prospective risk triage CSV/manifest. |
| **10** | [`run_postmortem_analysis.py`](run_postmortem_analysis.py) | `run_postmortem_analysis` | [`10_audits.smk`](../workflow/rules/10_audits.smk) | `opt-in` | Evaluate `submission.zip`, `track1_physics_trunk.zip`, `A5` merges, and companion release archives (`base_assembly.zip`, `6` co-fold tarballs) against local unblinded crystals and full leaderboard into `11` Parquets plus `postmortem_summary.json` (also supports `--write-s5-pb27-audit` and `--write-cofold-pool-pb27-audit` with `--pb27-only` in `-e physics`). |

## 2. Standalone CLIs (`4` Scripts)

| Stage | Script | Purpose |
|---|---|---|
| **01** | [`fetch_zikv_pdb_ids.py`](fetch_zikv_pdb_ids.py) | Query RCSB Search API v2 to verify (`--check`) or regenerate `data/manifests/zikv_pdb_ids.txt`. |
| **01**–**10** | [`build_checkpoint_manifest.py`](build_checkpoint_manifest.py) | Deterministically build or verify (`--check`) all `479` entries in `results/audit/checkpoint_manifest.json`. |
| **10** | [`install_gnina_audit_binary.py`](install_gnina_audit_binary.py) | Download and SHA-256-verify upstream `gnina v1.3.3` into the isolated opt-in `gnina-audit` Pixi environment (`pixi run -e gnina-audit install-gnina`). |
| **10** | [`package_and_verify_submission.py`](package_and_verify_submission.py) | Opt-in verdict-gated submission packager and verifier obeying `results/audit/stage0_verdict.json`. |

## 3. Shared Helper Modules (`2` Scripts)

| Stage(s) | Script | Purpose |
|---|---|---|
| **01**, **03**, **07**, **08** | [`prepare_msa_and_ost.py`](prepare_msa_and_ost.py) | Generated the frozen offline `195-aa` `.a3m` MSA cache and `10` OpenStructure `2.12.0` ground-truth parity JSONs (`data/benchmark_142/ost_parity/`); actively imported at runtime by `run_batched_cofold.py`, `cofold_utils.py`, and `select_and_assemble.py`. |
| **07**, **08** | [`cofold_utils.py`](cofold_utils.py) | Shared co-fold extraction, Kabsch/VDW, and `flavor=4` PDB helpers imported by `run_batched_cofold.py`, `select_and_assemble.py`, and `apply_hygiene_rules.py`; also holds unused legacy inline soak Engine `E3` (skipped via `--skip-inline-relax`). |
