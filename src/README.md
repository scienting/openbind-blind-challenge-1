# Package Architecture (`src/scienting/openbind1/`)

The core Python library organizes `100` modules into `6` root modules and `8` acyclic domain subpackages; [`scripts/`](../scripts/README.md) calls them and [`tests/`](../stages/09_verification/README.md#automated-test-suite-tests-25-modules) verifies them.
[`LICENSE`](../LICENSE) (`Apache-2.0`) covers every module.

## Subpackage Overview

| Location | Files | Pipeline Stage(s) | Responsibility |
|---|---:|---|---|
| Root modules | `6` | `01`–`10` | Package entry point, CLI, shared `Aut_res(G)` engine, OpenStructure-exact scoring, experimental density/water benchmarks, and [`provsnap`](https://github.com/scienting/provsnap) triage. |
| [`physics/`](scienting/openbind1/physics/__init__.py) | `19` | `06`, `08` | Track-1 pure-physics trunk (`Pocket-PCA`, `SE(3)` electron-density atlas, `GFN2-xTB+ALPB`, `cQM-IntCycle`, `OBC2`, and `full_gpu` release arbitration). |
| [`structure_analysis/`](scienting/openbind1/structure_analysis/__init__.py) | `14` | `02`, `10` | Native-frame and `7H2O`-aligned structure/density/geometry/SASA/RMSF analysis, periodic solvent channels, and Mol\* `.mvsx` builders. |
| [`stage0_audit/`](scienting/openbind1/stage0_audit/__init__.py) | `8` | `10` | Opt-in `GATE-001` Stage-0 falsification audit, archive SHA checks, defect metrics, and branch router. |
| [`prep/`](scienting/openbind1/prep/__init__.py) | `7` | `02`, `04`, `06`–`08`, `10` | Deterministic `pH 4.8` ligand protonation, PDBQT water-H helper, charge-invariant SuCOS, and standalone mixed-potential soak minimizer (`E1`). |
| [`pocket_prior/`](scienting/openbind1/pocket_prior/__init__.py) | `4` | `10` | Opt-in calibrated empirical-Bayes soft `Tyr161`/`Asp129` receptor-state prior and co-fold pocket auditor. |
| [`risk_triage/`](scienting/openbind1/risk_triage/__init__.py) | `16` | `10` | Opt-in strictly post-hoc zero-leaderboard prospective failure-risk triage (`GNINA+Vina` + `5,520`-CIF Track-2 LOSO monotone GLMs). |
| [`postmortem/`](scienting/openbind1/postmortem/__init__.py) | `24` | `10` | Opt-in unblinded post-mortem OST-parity evaluation, confidence calibration, crystal audit, leaderboard analysis, paired `S5`-vs-`S10` counterfactuals, `5,560`-pose co-fold oracle, `+7` surgical patches, `A5` merges, chemically typed pH 4.8 3D interactions, and reproducible `PB-27` audits (pure NumPy/Polars, zero `scipy`). |
| [`validation/`](scienting/openbind1/validation/__init__.py) | `2` | `03`, `04`, `06`, `08`–`10` | Hard post-serialization structural, stereochemical, bond, symmetry-wall, PoseBusters, and ZIP release gates. |

## Module Index (`100` Files)

Each subpackage re-exports its public API in `__init__.py` (linked in the overview table above).

### Root Modules (`6`)

| Module | Stage(s) | Responsibility |
|---|---|---|
| [`__init__.py`](scienting/openbind1/__init__.py) | `01`–`10` | Package metadata and synced `__version__`. |
| [`_resonance_core.py`](scienting/openbind1/_resonance_core.py) | `01`, `03`–`10` | Shared resonance-symmetrized `Aut_res(G)` automorphism engine. |
| [`cli.py`](scienting/openbind1/cli.py) | `09` | Typer CLI (`scienting-openbind1`) exposing `version` and `verify`. |
| [`experimental_benchmark.py`](scienting/openbind1/experimental_benchmark.py) | `02` | Real-space `2Fo-Fc`/`Fo-Fc` density (`RSCC`, `EDIAm`), water network, and solvent benchmarks. |
| [`scoring.py`](scienting/openbind1/scoring.py) | `01`, `03`–`10` | OpenStructure `2.12.0`-exact `BiSyRMSD`, `lDDT-PLI`, `LDDT-LP`, and PoseBusters `PB-27` wrapper. |
| [`triage.py`](scienting/openbind1/triage.py) | `01`–`04`, `07`–`10` | [`provsnap`](https://github.com/scienting/provsnap)-backed crystallographic corpus loaders and chemical triage helpers. |

### `physics/` (`19` Files; Stages `06`, `08`)

| Module(s) | Responsibility |
|---|---|
| [`types.py`](scienting/openbind1/physics/types.py) | Domain contracts, physical constants, and error taxonomy for Track 1. |
| [`manifold.py`](scienting/openbind1/physics/manifold.py), [`manifold_io.py`](scienting/openbind1/physics/manifold_io.py) | Closed holo template manifold builder, `29HN` Kabsch alignment, CCD 3D reconstruction, and X-ray weights. |
| [`pocket_pca.py`](scienting/openbind1/physics/pocket_pca.py), [`amber_prep.py`](scienting/openbind1/physics/amber_prep.py) | Pocket-PCA receptor features/medoids, `P4_3 2 2` wall, and AmberTools `pH 4.8` (`B:HIS51 = HIP`) protonation. |
| [`se3_grid.py`](scienting/openbind1/physics/se3_grid.py), [`edensity_multistart.py`](scienting/openbind1/physics/edensity_multistart.py) | 4-channel pharmacophore density grid, trilinear gradients, and differentiable `SE(3)` multi-start placement. |
| [`template_search.py`](scienting/openbind1/physics/template_search.py), [`conformer_guard.py`](scienting/openbind1/physics/conformer_guard.py), [`mechanics.py`](scienting/openbind1/physics/mechanics.py) | Multi-template MCS placement, tail rotamers, RDKit 3D stereo guards, and Track-1 `T1` analytical `MMFF94s` minimizer. |
| [`xtb_cutout.py`](scienting/openbind1/physics/xtb_cutout.py), [`xtb_runner.py`](scienting/openbind1/physics/xtb_runner.py), [`gfn2_scorer.py`](scienting/openbind1/physics/gfn2_scorer.py) | `5.5 Å` single-H-cap pocket cutouts, outer MM embedding, `xtb` runner, and `GFN2-xTB+ALPB` scoring. |
| [`cqm_obc2.py`](scienting/openbind1/physics/cqm_obc2.py), [`cqm_cycle.py`](scienting/openbind1/physics/cqm_cycle.py) | Vectorized `OBC2` polar solvation, xTB control builders, and dual-`Tyr161` `cQM-IntCycle` subtraction cycle. |
| [`pdb_io.py`](scienting/openbind1/physics/pdb_io.py), [`pipeline.py`](scienting/openbind1/physics/pipeline.py), [`release_arbitration.py`](scienting/openbind1/physics/release_arbitration.py) | Canonical 3-chain PDB/ZIP serialization, end-to-end Track-1 orchestrator, and `full_gpu` Stage-08 Policy `(a)` arbitration. |

### `structure_analysis/` (`14` Files; Stages `02`, `10`)

| Module(s) | Responsibility |
|---|---|
| [`types.py`](scienting/openbind1/structure_analysis/types.py), [`alignment.py`](scienting/openbind1/structure_analysis/alignment.py), [`geometry.py`](scienting/openbind1/structure_analysis/geometry.py) | Domain ontologies/constants, `7H2O` reference alignment, Kabsch superposition, rotamers, and SASA primitives. |
| [`metrics.py`](scienting/openbind1/structure_analysis/metrics.py), [`interaction_geometry.py`](scienting/openbind1/structure_analysis/interaction_geometry.py), [`interactions.py`](scienting/openbind1/structure_analysis/interactions.py), [`ensemble.py`](scienting/openbind1/structure_analysis/ensemble.py) | Per-structure pocket geometry, PLIP/Auffinger 3D interactions, buried SASA, ensemble RMSF, and Blind-400 chemistry audits. |
| [`solvent_channels.py`](scienting/openbind1/structure_analysis/solvent_channels.py), [`pipeline.py`](scienting/openbind1/structure_analysis/pipeline.py), [`summary_report.py`](scienting/openbind1/structure_analysis/summary_report.py) | `26`-connected periodic `P4_3 2 2` solvent-channel percolation, two-frame analysis orchestrator, and `crystallographic_stats.json` builder. |
| [`molstar_helpers.py`](scienting/openbind1/structure_analysis/molstar_helpers.py), [`molstar_mvs.py`](scienting/openbind1/structure_analysis/molstar_mvs.py), [`molstar_solvents.py`](scienting/openbind1/structure_analysis/molstar_solvents.py) | Shared `gemmi` export helpers, YAML-styled MolViewSpec (`.mvsx`) builder, and water/DMSO/symwall scene generators. |

### `prep/` (`7` Files; Stages `02`, `04`, `06`–`08`, `10`)

| Module(s) | Responsibility |
|---|---|
| [`protonation.py`](scienting/openbind1/prep/protonation.py), [`_water_h.py`](scienting/openbind1/prep/_water_h.py) | Deterministic `pH 4.8` ligand protonation (default `v1` + opt-in `v2_ph48`), chemotype flagging, and PDBQT water-H placement. |
| [`soak.py`](scienting/openbind1/prep/soak.py), [`_soak_roles.py`](scienting/openbind1/prep/_soak_roles.py), [`_soak_potential.py`](scienting/openbind1/prep/_soak_potential.py), [`lbfgsb.py`](scienting/openbind1/prep/lbfgsb.py) | Standalone mixed `MMFF94s`/`AMBER14` soak minimizer (`E1`, Patch 1b, pure-NumPy box-projected two-loop L-BFGS) and charge-invariant SuCOS. |

### `validation/` (`2` Files; Stages `03`, `04`, `06`, `08`–`10`)

| Module | Responsibility |
|---|---|
| [`gates.py`](scienting/openbind1/validation/gates.py) | Hard release gates: `PB-27`, dual-topology CONECT/proximity bonding, IUPAC-2013 stereo, Proline-aware peptide/`omega`/`ILE`/`THR` `CB` checks, live `gemmi` `P4_3 2 2` symwall clearance, `validate_submission_archive` (invokes isolated `MDAnalysis` [`structure_validation.py`](../resources/openbind_tutorial/structure_validation.py); see [guide](../resources/openbind_tutorial/README.md)), and `MDAnalysis`-free `validate_submission_zip` (used by `scienting-openbind1 verify`). |

### `stage0_audit/` (`8` Files; Stage `10`, Opt-In)

| Module(s) | Responsibility |
|---|---|
| [`types.py`](scienting/openbind1/stage0_audit/types.py), [`archives_and_remap.py`](scienting/openbind1/stage0_audit/archives_and_remap.py) | `GATE-001` contracts, archive SHA-256 checks, PB-first flagging, and schema remapping. |
| [`official_metrics.py`](scienting/openbind1/stage0_audit/official_metrics.py), [`resonance.py`](scienting/openbind1/stage0_audit/resonance.py), [`defects.py`](scienting/openbind1/stage0_audit/defects.py) | Official metric parity, `Aut_res(G)`/tautomer-safe `A_nd`, and frozen geometric defect checks. |
| [`consensus_and_mcs.py`](scienting/openbind1/stage0_audit/consensus_and_mcs.py), [`gate_router.py`](scienting/openbind1/stage0_audit/gate_router.py) | Consensus repair selector, streaming MCS planner, non-vacuous `unseen17` guard, and `GATE-001` verdict router. |

### `pocket_prior/` (`4` Files; Stage `10`, Opt-In)

| Module(s) | Responsibility |
|---|---|
| [`types.py`](scienting/openbind1/pocket_prior/types.py), [`featurizer.py`](scienting/openbind1/pocket_prior/featurizer.py), [`model.py`](scienting/openbind1/pocket_prior/model.py) | Soft `Tyr161`/`Asp129` receptor-state contracts, S1 ligand featurization, Dirichlet-smoothed similarity-kernel prior, and Blind-400 discrepancy auditor. |

### `risk_triage/` (`16` Files; Stage `10`, Opt-In Post-Hoc Diagnostic)

| Module(s) | Responsibility |
|---|---|
| [`types.py`](scienting/openbind1/risk_triage/types.py), [`corpus.py`](scienting/openbind1/risk_triage/corpus.py), [`geometry.py`](scienting/openbind1/risk_triage/geometry.py) | Domain contracts, closed `P4_3 2 2` holo corpus loader, `SE(3)` Kabsch/vdW geometry, and `ZeroLeaderboardTracker` audit hook. |
| [`gnina_oracle.py`](scienting/openbind1/risk_triage/gnina_oracle.py), [`holo_kernel.py`](scienting/openbind1/risk_triage/holo_kernel.py), [`mcs_transfer.py`](scienting/openbind1/risk_triage/mcs_transfer.py), [`pocket_lddt.py`](scienting/openbind1/risk_triage/pocket_lddt.py) | Post-hoc pure-CPU GNINA+Vina diagnostic oracle, Murcko-isolated PAM holo kernel, bounded 3D MCS transfer, and OST-parity pocket `LDDT-LP` scorer. |
| [`star_scorer.py`](scienting/openbind1/risk_triage/star_scorer.py), [`bench142_extractor.py`](scienting/openbind1/risk_triage/bench142_extractor.py), [`blind400_extractor.py`](scienting/openbind1/risk_triage/blind400_extractor.py) | Directed Track-2 `5,520`-CIF LOSO star-graph scorer and Bench-142 / Blind-400 diagnostic feature extractors. |
| [`glms.py`](scienting/openbind1/risk_triage/glms.py), [`calibration.py`](scienting/openbind1/risk_triage/calibration.py), [`loso_bootstrap.py`](scienting/openbind1/risk_triage/loso_bootstrap.py), [`triage_runner.py`](scienting/openbind1/risk_triage/triage_runner.py), [`triage_manifest.py`](scienting/openbind1/risk_triage/triage_manifest.py) | Monotone GLMs, nested Murcko-scaffold OOF CV and conformal calibration, Bessel-calibrated LOSO bootstrap, triage runner, and strict RFC-8259 CSV/manifest writer. |

### `postmortem/` (`24` Files; Stage `10`, Opt-In Unblinded Audit)

| Module(s) | Responsibility |
|---|---|
| [`types.py`](scienting/openbind1/postmortem/types.py), [`metrics.py`](scienting/openbind1/postmortem/metrics.py), [`metrics_selective.py`](scienting/openbind1/postmortem/metrics_selective.py) | Domain contracts, frozen SHA-256 constants, and pure-NumPy statistical primitives (AUROC/AUPRC, Brier/BSS, tie-invariant adaptive ECE, prediction-interval diagnostics, discrete Geifman–El-Yaniv AURC, Fisher/Cochran–Armitage, Murcko-cluster bootstrap). |
| [`chem_utils.py`](scienting/openbind1/postmortem/chem_utils.py), [`evaluator.py`](scienting/openbind1/postmortem/evaluator.py), [`crystals.py`](scienting/openbind1/postmortem/crystals.py) | Shared S1-quartet orthosteric unit/altloc selection, IUPAC-2013 stereochemical classification, OST-parity structural evaluation with resonance-symmetrized fallback, pure Kabsch rotational decomposition, and coordinate-free unblinded crystal profiling. |
| [`calibration.py`](scienting/openbind1/postmortem/calibration.py), [`breakdowns.py`](scienting/openbind1/postmortem/breakdowns.py), [`leaderboard.py`](scienting/openbind1/postmortem/leaderboard.py) | Failure taxonomy, homogeneous-denominator confidence calibration and risk-coverage tables, pocket-prior validation, and sorted full Blind-400 leaderboard parity and tie-safe competition ranking. |
| [`counterfactual.py`](scienting/openbind1/postmortem/counterfactual.py), [`counterfactual_summary.py`](scienting/openbind1/postmortem/counterfactual_summary.py) | Paired 400-target `S5` (with `400/400` `PB-27` audit) vs. `S10` counterfactual builder, pose-to-pose RMSD, Murcko-clustered bootstrap CIs, self-excluded integer leaderboard ranks, and ledger-backed Hidden-200 deltas. |
| [`cofold_pool_io.py`](scienting/openbind1/postmortem/cofold_pool_io.py), [`cofold_pool.py`](scienting/openbind1/postmortem/cofold_pool.py), [`cofold_pool_summary.py`](scienting/openbind1/postmortem/cofold_pool_summary.py) | SHA-256-verified sequential tarball ingestion, OST-parity scoring of all `5,560` raw co-fold CIFs, sampling-vs-ranking ceilings, single-feature baselines, and causal Stage-08 soaking and chiral-rebuild audits. |
| [`surgical_patches.py`](scienting/openbind1/postmortem/surgical_patches.py), [`a5_merges.py`](scienting/openbind1/postmortem/a5_merges.py) | Byte-identity guard (`393/393`) plus before/after audit of Stage-08 `+7` surgical patches (`base_assembly.zip` vs. `submission.zip`) and `81`-SDF `A5` two-fragment merge oracle scoring. |
| [`interactions_typing.py`](scienting/openbind1/postmortem/interactions_typing.py), [`interactions_audit.py`](scienting/openbind1/postmortem/interactions_audit.py), [`interactions_summary.py`](scienting/openbind1/postmortem/interactions_summary.py) | Chemically typed pH 4.8 pharmacophore atom typing, native-frame 3D interaction recovery (`B:Asp129`, `B:Tyr161`, `B:His51`, oxyanion hole, `NS2B`), and buried-SASA profiling comparing `S5` and `S10` against crystals. |
| [`pb27_audit.py`](scienting/openbind1/postmortem/pb27_audit.py), [`pipeline_loaders.py`](scienting/openbind1/postmortem/pipeline_loaders.py), [`summary.py`](scienting/openbind1/postmortem/summary.py), [`pipeline.py`](scienting/openbind1/postmortem/pipeline.py) | Lazy-import PoseBusters `v0.6.5` `PB-27` CLI ledger generator, cryptographic anchor verification, telemetry/metadata loaders, summary JSON builder, and 11-Parquet orchestrator. |
