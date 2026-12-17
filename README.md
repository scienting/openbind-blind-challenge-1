# OpenBind Blind Challenge 1 — ZIKV NS2B–NS3 Protease Structure Prediction

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Data & Docs License: CC-BY-4.0](https://img.shields.io/badge/Data%20%26%20Docs-CC--BY--4.0-lightgrey.svg)](LICENSE-DATA)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB.svg)](pyproject.toml)
[![Snakemake](https://img.shields.io/badge/Workflow-Snakemake-1A8E5F.svg)](workflow/Snakefile)
[![PoseBusters 400/400](https://img.shields.io/badge/PoseBusters%20v0.6.5-400%2F400-brightgreen.svg)](results/SUBMISSION_CERTIFICATION.md)

This repository holds the reproducible codebase, [Snakemake](https://snakemake.readthedocs.io/) workflow, and curated data for [Scienting](https://scient.ing/)'s entry in [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1) (`400` blinded ligands bound to closed Zika virus NS2B–NS3 protease, `cZiPro`).
Here, we document our modeling approach, software architecture, verification gates, and reproduction commands using the public [OpenADMET](https://openadmet.org/) / [OpenBind](https://openbind.uk/) challenge [dataset](https://huggingface.co/datasets/openadmet/openbind-blind-challenge-1).
For full scientific analysis, ablations, and publication figures, see our separate [Model Report](https://research.scient.ing/artifacts/openbind-blind-challenge-1-model-report/), which consumes this repository as a Git submodule via `results/audit/`, `results/releases/`, and [`references.bib`](references.bib).

## Approach and Architecture

Crystallographic template transfer excels whenever a close S1 analogue exists, yet stalls on novel scaffolds and fragments.
Instead of forcing one method across every chemical regime, we partition Blind-400 into two complementary tracks:

- **Track 1 — Semiempirical QM Physics Trunk (`122` locked targets; `124/400` Policy `(c)` shipped):** Transfers `121` high-coverage S1 targets from clean crystal templates and initializes `blind_challenge_263` from a public-RCSB composite `2mFo-DFc` density atlas. Semiempirical [`GFN2-xTB+ALPB`](https://github.com/grimme-lab/xtb) refinement (`B:HIS51 = HIP`, `+1`) covers `103` `cQM-IntCycle` (`v8_sub1`) and `19` baseline `v6` locked complexes; two `v8_sub1` reverts (`blind_challenge_192`, `blind_challenge_372`) bring Policy `(c)` to `124` (`105` cQM + `19` `v6`).
- **Track 2 — Template-Free Dual-Engine Co-Folding and Hybrid Assembly (`278` remaining targets):** Generates `20` poses per target (`5,560` raw mmCIFs) from un-fine-tuned, template-free [`Protenix-v1`](https://github.com/bytedance/Protenix) and [`OpenBind-0`](https://github.com/aqlaboratory/openfold-3) (`OpenFold3`). Both engines run on a trimmed `195-aa` core with offline SHA-256-locked MSAs. Stage 08 ranks pools via `Tyr161`-gated `CORE v2.2` consensus (adapted from [Broster et al., 2026](https://arxiv.org/abs/2611.27058)) and cascades receptors through Hybrid `(a)/(b1)/(b2)/(c)`. All `73` soaked complexes (`56` `(b1)` + `17` `(b2)`) use Stage-08's [RDKit](https://www.rdkit.org/) `MMFF94s` frozen-shell solver (`E2`, `B:HIS51 = HID` in frozen replay).

No proprietary data entered this workflow.
We fine-tuned zero co-folding weights.
Opt-in post-submission hardening flags (`--soak-v2`, `--core-v22-hardened`, `--his51-state hip`) stay disabled by default; see [`stages/08_assembly/README.md`](stages/08_assembly/README.md) for `E1`–`E4` + `T1` attribution and the post-freeze Policy `(a)` peptide-gate boundary.

## How This Approach Differs

Comparing against `41` reviewed public model reports from the Blind Challenge 1 leaderboard (`37` competing teams plus `4` official baselines, many of which are brief closed-code summaries rather than full source releases) highlights four engineering and physical choices in this codebase:

- **Direct semiempirical QM paired with un-fine-tuned co-folding:** Higher-ranked entries commonly pretrained custom models, fine-tuned weights on ZIKV structures, or supplied templates and pocket hints to co-folding engines. Track 1 instead runs a direct `GFN2-xTB+ALPB` `cQM-IntCycle` end-point cycle (zero of `41` reviewed public model reports, many brief closed-code summaries, documented direct semiempirical QM). Track 2 runs strictly un-fine-tuned, template-free `Apache-2.0` `Protenix-v1` and `OpenBind-0` with offline SHA-256-pinned MSAs, alongside other open entries that also tested template-free public co-folding.
- **Crystallographic soaking physics:** Across the `41` reviewed public model reports (spanning both docking/template and co-folding entries), only one CPU docking report (`avogadro-labs`) documented checking `P4_3 2 2` symmetry mates, and only one commercial-prep report (`j3slp`) documented protonating ligands at `pH 4.8`. Zero surveyed co-folding reports documented enforcing periodic `P4_3 2 2` clearance (`>= 2.35 Å`) or auditing all `167` soaking buffers (`pH 4.6–4.8`). Zero of the `41` reviewed public model reports documented modeling catalytic `B:HIS51` (`HIP` vs. `HID`) at `pH 4.8` or extracting crystallographic `DMSO` MSCS hotspots (`131` sites across `78` PDBs; other teams documented modeling waters or running mixed-solvent MD).
- **Coupled `Tyr161 × Asp129` gating and a priori consensus:** `CORE v2.2` gates `Aut(G)`-invariant consensus on `B:Tyr161.OH` rotamer agreement with fixed a priori weights rather than live-leaderboard tuning. Stage 08 never grafts onto apo `29HN`. Instead, it keeps `84.4%` of induced-fit co-fold receptors, applies transactional `E2` soak relief, and bans distorted crystal templates (`7I9O`, `7I9Q`, `7H22`, `7IAD`).
- **Backbone certification and cryptographic provenance:** Every submitted PDB clears Proline-aware peptide (`|d_pep - ideal| <= 0.15 Å`), `omega`, and `ILE`/`THR` `CB` checks after `%8.3f` PDB rounding (zero of `41` reviewed public model reports documented gating protein covalent or backbone geometry). Every file also passes dual-topology bonding and matches [OpenStructure](https://openstructure.org/) `2.12.0` within `< 5 × 10⁻⁶ Å`. Packaging pairs a `10`-stage Snakemake DAG, locked [Pixi](https://pixi.prefix.dev/) environments, [`provsnap`](https://github.com/scienting/provsnap) locks (`955/955` raw SHA-256), dual [Apptainer](https://apptainer.org/)/Docker recipes, and a `24`-module CI suite. Stage 10 adds opt-in `GATE-001` falsification and `sys.addaudithook`-guarded zero-leaderboard risk triage.

## Final Submission Results

Official public-200 evaluation metrics live in [`results/audit/submission_leaderboard.json`](results/audit/submission_leaderboard.json).
`LDDT-LP` is an auxiliary pocket diagnostic and does not enter the binary success criterion (`BiSyRMSD < 1.5 Å`, `lDDT-PLI > 0.80`, and PoseBusters pass).

| Metric | Final Submission (`results/releases/submission.zip`) |
|---|---|
| **Public-200 Success Rate** | **`73.0%` (`146 / 200`)** |
| **Public-200 Leaderboard Rank** | **`17 / 97`** (`#1` among `20` `Open Code = Yes` entries; `0 / 16` higher-ranked entries publish open code) |
| **Mean `BiSyRMSD`** | **`1.5286 ± 0.1482 Å`** (`147 / 200 < 1.5 Å`) |
| **Mean `lDDT-PLI`** | **`0.8586 ± 0.0151`** (`0.85855` exact; `157 / 200 > 0.80`) |
| **Mean `LDDT-LP` (auxiliary)** | **`0.9803 ± 0.0015`** (`0.980288` exact; outside binary success) |
| **[PoseBusters](https://github.com/maabuu/posebusters) (`redock`)** | **`200 / 200` live (`400 / 400` offline)** |
| **Archive SHA-256** | `730f804fb3f5...` (`11,903,553` bytes) |

Inspect [`CHECKPOINTS.md`](CHECKPOINTS.md) and [`results/audit/checkpoint_manifest.json`](results/audit/checkpoint_manifest.json) for the Stage `01`–`10` cryptographic catalog.
Read [`results/SUBMISSION_CERTIFICATION.md`](results/SUBMISSION_CERTIFICATION.md) for the full `400/400` offline structural certification and Stage-08 `+7` refinement audit.

## Pipeline Stages

Each conceptual stage (`01` through `10`) maps one-to-one between [`workflow/rules/`](workflow/rules/) and [`stages/`](stages/README.md).

| Stage | Scope | Snakemake Rules | Documentation |
|---|---|---|---|
| **01** | [`provsnap`](https://github.com/scienting/provsnap) input acquisition, `7H2O` bootstrap, and `195-aa` MSA verification | [`workflow/rules/01_data.smk`](workflow/rules/01_data.smk) | [`stages/01_data/README.md`](stages/01_data/README.md) |
| **02** | Native-frame structure/density/SASA/RMSF analysis and styled [Mol\*](https://molstar.org/) `.mvsx` scenes | [`workflow/rules/02_structure_analysis.smk`](workflow/rules/02_structure_analysis.smk) | [`stages/02_structure_analysis/README.md`](stages/02_structure_analysis/README.md) |
| **03** | mmCIF categorization, `154`-structure `P4_3 2 2` holo library, and `ZIKV-Bench-142` | [`workflow/rules/03_holo_library.smk`](workflow/rules/03_holo_library.smk) | [`stages/03_holo_library/README.md`](stages/03_holo_library/README.md) |
| **04** | Blind-400 S1 chemical triage, zero-leakage splits, receptor map, and ligand prep audit | [`workflow/rules/04_triage_and_splits.smk`](workflow/rules/04_triage_and_splits.smk) | [`stages/04_triage_and_splits/README.md`](stages/04_triage_and_splits/README.md) |
| **05** | Conserved water manifest, `131`-DMSO MSCS hotspots, `pH 4.8` protomers, and soak shells | [`workflow/rules/05_soak_and_hotspots.smk`](workflow/rules/05_soak_and_hotspots.smk) | [`stages/05_soak_and_hotspots/README.md`](stages/05_soak_and_hotspots/README.md) |
| **06** | Track-1 semiempirical QM end-point trunk (`cQM-IntCycle`) and clean quadrant medoids | [`workflow/rules/06_physics_trunk.smk`](workflow/rules/06_physics_trunk.smk) | [`stages/06_physics_trunk/README.md`](stages/06_physics_trunk/README.md) |
| **07** | Dual-engine template-free co-folding (`5,560` CIFs) and A5 fragment merges | [`workflow/rules/07_cofolding.smk`](workflow/rules/07_cofolding.smk) | [`stages/07_cofolding/README.md`](stages/07_cofolding/README.md) |
| **08** | `CORE v2.2` consensus, Hybrid `(a)/(b1)/(b2)/(c)`, hygiene rules, and submission build | [`workflow/rules/08_assembly.smk`](workflow/rules/08_assembly.smk) | [`stages/08_assembly/README.md`](stages/08_assembly/README.md) |
| **09** | Archive certification ledger (`PB-27`, isolated [MDAnalysis](https://www.mdanalysis.org/)), `pytest`, `ruff`, `mypy` | [`workflow/rules/09_verification.smk`](workflow/rules/09_verification.smk) | [`stages/09_verification/README.md`](stages/09_verification/README.md) |
| **10** | Opt-in diagnostics: `GATE-001` Stage-0 falsification, soft `pocket_prior`, and post-hoc zero-leaderboard risk triage ([GNINA](https://github.com/gnina/gnina) in `-e gnina-audit`) | [`workflow/rules/10_audits.smk`](workflow/rules/10_audits.smk) | [`stages/10_audits/README.md`](stages/10_audits/README.md) |

## Quickstart Verification and Reproduction

### Local Code, Parity, and Provenance Check (`< 1 min`, Zero Containers Required)

Install the locked Pixi `dev` environment ([`pixi.toml`](pixi.toml), [`pixi.lock`](pixi.lock)).
Run static checks (`ruff`, strict `mypy`), all `215` `pytest` items (including OpenStructure `2.12.0` parity), offline MSA verification, and the `463`-entry checkpoint manifest audit (`~40–45 s` total after installation):

```bash
pixi install --locked -e dev
pixi run -e dev check-all
pixi run -e dev verify-provenance
pixi run -e dev python scripts/build_checkpoint_manifest.py --check
```

The Snakemake workflow supports two explicit modes in [`config/workflow.yaml`](config/workflow.yaml).
Without `--use-singularity`, `mode=replay` and all `core_cpu` rules run locally inside Pixi `dev`.
Full end-to-end `mode=full_gpu` runs require `--use-singularity` across all three Apptainer images (`core_cpu.sif`, `physics_soak.sif`, `cofold.sif`), because `-e dev` omits `openmm`/`ambertools`/`xtb` and Stage 07 needs isolated Python 3.12 engine environments (see [`containers/README.md`](containers/README.md)).

### Mode 1: Byte-Exact CPU Replay (`mode=replay`, Default)

Replay uses `7` companion input archives from GitHub Releases: `6` SHA-256-verified co-folding chunk tarballs (`256.81 MB` / `244.91 MiB`, `256,809,583` bytes; [`results/cofold_chunks/SHA256SUMS.txt`](results/cofold_chunks/SHA256SUMS.txt)) plus the `400`-target Track-1 trunk (`results/releases/track1_physics_trunk.zip`, `sha256: a9272c59fc0b...`, `12.28 MB` / `11.71 MiB`).
Place those archives at the paths listed in [`CHECKPOINTS.md`](CHECKPOINTS.md), then run locally or inside `containers/core_cpu.sif`:

```bash
pixi run -e dev snakemake -n --cores 12                       # Dry-run DAG
pixi run -e dev replay                                        # Local Pixi CPU replay
# Or containerized replay (see containers/README.md to build core_cpu.sif):
pixi run -e dev snakemake --cores 12 --use-singularity --singularity-args "--bind $PWD"
```

One post-freeze boundary applies on `HEAD`.
Pinned `base_assembly.zip` (`2eeebd3e...`) froze before post-submission hardening unconditionally added Proline-aware peptide checks inside Policy `(a)`.
See [`WALKTHROUGH.md`](WALKTHROUGH.md) and [`stages/08_assembly/README.md`](stages/08_assembly/README.md) for byte-exact replay instructions against pinned `base_assembly.zip`.

### Mode 2: Full End-to-End GPU Reproduction (`mode=full_gpu`)

Full reproduction fetches all `955` raw files (`~246 MB`) from [`provsnap`](https://github.com/scienting/provsnap) lockfiles, rebuilds Stages `02`–`05`, and regenerates the `400`-target `track1_physics_trunk.zip` via `GFN2-xTB+ALPB`.
It then executes all six GPU co-folding chunks (`5,560` mmCIFs), runs generalized Stage-08 assembly, and certifies every output.
Mount unmodified public Stage-07 weights at `/weights` (layout and precision notes in [`containers/README.md`](containers/README.md)):

```bash
pixi run -e dev snakemake --cores 12 --resources gpu=1 --use-singularity \
  --singularity-args "--nv --bind $PWD,/path/to/public_weights:/weights" \
  --config mode=full_gpu
```

Three boundaries prevent bit-for-bit identity under `mode=full_gpu`.
First, GPU diffusion is non-deterministic, and `protenix==2.0.0` exhibits batch-order RNG coupling ([Issue `#380`](https://github.com/bytedance/Protenix/issues/380); [`stages/07_cofolding/README.md`](stages/07_cofolding/README.md)).
Second, Track-1 `83231a3` vs. `HEAD` (`mcs_atom_indices`) provenance differs ([`stages/06_physics_trunk/README.md`](stages/06_physics_trunk/README.md)).
Third, post-freeze Policy `(a)` peptide hardening shifts fresh base-assembly rebuilds.
Exact bit-for-bit verification of frozen releases therefore uses `mode=replay`.

## Repository Layout

### Directories

| Directory | Contents |
|---|---|
| `config/` | Master Snakemake config ([`workflow.yaml`](config/workflow.yaml)), Mol\* styling palette ([`molstar_style.yaml`](config/molstar_style.yaml)), and opt-in Stage-0 audit config ([`stage0_gate.yaml`](config/stage0_gate.yaml)). |
| [`containers/`](containers/README.md) | Dual Apptainer (`.def`) and Docker (`Dockerfile.*`) build recipes plus `/weights` mount guide. |
| [`data/`](data/README.md) | [`provsnap`](https://github.com/scienting/provsnap) lockfiles, `195-aa` offline `.a3m` MSA caches, standardized `P4_3 2 2` holo library, Blind-400 triage tables, `ZIKV-Bench-142` parity fixtures, and data licensing table. |
| [`resources/`](resources/openbind_tutorial/README.md) | Vendored verbatim OpenADMET / OpenBind official submission validator ([`structure_validation.py`](resources/openbind_tutorial/structure_validation.py)). |
| [`results/`](results/README.md) | Certification ([`SUBMISSION_CERTIFICATION.md`](results/SUBMISSION_CERTIFICATION.md)), audit JSONs ([`checkpoint_manifest.json`](results/audit/checkpoint_manifest.json), [`submission_leaderboard.json`](results/audit/submission_leaderboard.json), [`MODEL_PROVENANCE.json`](results/audit/MODEL_PROVENANCE.json)), co-folding metadata, and tracked [`submission.zip`](results/releases/submission.zip) + telemetry ([`submission.telemetry.json`](results/releases/submission.telemetry.json), [`base_assembly.telemetry.json`](results/releases/base_assembly.telemetry.json)). |
| [`scripts/`](scripts/README.md) | Index of all `36` tracked scripts (`30` Snakemake rule drivers, `4` standalone CLIs, `2` shared helper modules). |
| [`src/`](src/README.md) | Architecture map of all `76` Python modules in `src/scienting/openbind1/` (`6` root modules + `7` subpackages). |
| [`stages/`](stages/README.md) | Stage `01`–`10` index and audited per-stage technical documentation (`01_data` through `10_audits`). |
| [`tests/`](stages/09_verification/README.md#automated-test-suite-tests-24-modules) | Deterministic `pytest` suite (`24` modules, `215` items) covering OpenStructure parity, structural gates, split leakage, pre-submission invariants, and prospective risk triage. |
| `workflow/` | Top-level [`Snakefile`](workflow/Snakefile) and modular stage rules under [`workflow/rules/`](workflow/rules/). |

### Key Root Files

| File | Role |
|---|---|
| [`WALKTHROUGH.md`](WALKTHROUGH.md) | End-to-end execution guide across Stages `01` through `10`. |
| [`CHECKPOINTS.md`](CHECKPOINTS.md) | Master catalog of all `463` checkpoints (`434` `git_tracked` = `26.55 MB`, `8` `release_asset` = `281.00 MB`, `21` `generated_on_demand`). |
| [`pyproject.toml`](pyproject.toml), [`pixi.toml`](pixi.toml), [`pixi.lock`](pixi.lock) | Package metadata, reproducible Pixi environments (`default`/`prep`, `dev`, `physics`, opt-in `gnina-audit`), and locked dependencies. |
| [`references.bib`](references.bib), [`CITATION.cff`](CITATION.cff) | Verified primary BibTeX bibliography and machine-readable repository citation metadata. |
| [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`LICENSE-DATA`](LICENSE-DATA), [`REUSE.toml`](REUSE.toml) | `Apache-2.0` code license and third-party attributions, `CC-BY-4.0` curated data/docs license, and per-path REUSE/SPDX annotations. |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | CI workflow running static checks, `pytest`, provenance verification, and manifest checks. |

## Key Terms and Naming Conventions

| Term | Meaning in This Repository |
|---|---|
| **`S1`** | Primary orthosteric specificity subpocket of closed ZIKV NS2B–NS3 protease (`cZiPro`), anchored by `B:Asp129` and `B:Tyr161`. |
| **`P4_3 2 2`** | Dominant space group of the closed WT ZIKV protease soaking system (`154` standardized holos) whose symmetry mate borders the pocket. |
| **`Track 1 / Track 2`** | Dual-track split: **Track 1** locks `122` high-coverage S1 targets to the `GFN2-xTB+ALPB` `cQM-IntCycle` physics trunk; **Track 2** runs dual-engine co-folding (`Protenix-v1` + `OpenBind-0`) on the `278` remaining targets. |
| **`v6 / v8_sub1`** | Track-1 physics archive sub-releases shipped under Policy `(c)`: `19` baseline fixed-charge `v6` poses + `105` `cQM-IntCycle` refined `v8_sub1` poses (`103` locked + `2` reverts). |
| **`ob1_stage2_chunk0*`** | Historical Colab archive prefix preserved verbatim inside Stage 07 (`results/cofold_chunks/`) to keep immutable SHA-256 parity with `SHA256SUMS.txt` and release tarballs. |
| **`A5`** | Crystallographic two-fragment merging candidates (`81` hygiene-passing SDFs in `results/poses/a5_merges_blind400/`), acting solely as an indirect `CORE v2.2` tie-breaker (`0/400` direct wins). |
| **`Batch-0`** | Post-`2025-06-30` temporal out-of-distribution validation set of `5` `P4_3 2 2` crystals (`9RM4`, `9RM6`, `9RM7`, `9QS2`, `9QSP`) used for co-fold plumbing and hygiene checks. |
| **`CORE v2.2`** | Per-pose, dual-engine Gaussian KDE consensus similarity function (adapted from Broster et al., 2026) with `Tyr161`-rotamer gating used to rank Stage-07 co-fold pools. |
| **`MSCS`** | Multiple Solvent Crystal Structures — here the `131`-DMSO crystallographic cosolvent hotspot map (`data/holo_library/zicpro_mscs_hotspots.json`). |
| **`OST`** | OpenStructure (`2.12.0`), the official reference evaluator whose `BiSyRMSD`, `lDDT-PLI`, and `LDDT-LP` scores `scoring.py` matches to `< 5 × 10⁻⁶`. |
| **`PB-27`** | The `27` non-RMSD physical validity checks from `PoseBusters v0.6.5` (`config="redock"`), passed `400/400` by `submission.zip`. |
| **`Stage-0 / GATE-001`** | Opt-in Stage-10 pre-submission falsification audit (`results/audit/stage0_verdict.json`; "Stage-0" denotes a pre-work Go/No-Go gate, not a stage before Stage 01). |
| **`S8 / S10`** | Submission iteration labels: `S8.zip` is an earlier baseline compared in Stage-10 `GATE-001`; `S10` is final Submission 10 (`results/releases/submission.zip`). |

## Known Limitations

- **Target- and lattice-specific priors:** Our `P4_3 2 2` symmetry wall, `pH 4.8` soak shells, `131`-DMSO MSCS hotspots, and `Tyr161 × Asp129` quadrant medoids target closed ZIKV NS2B–NS3 (`cZiPro`). Applying this workflow to another protein or crystal form requires rebuilding Stages `01`–`05` for that system.
- **Pre-training overlap (`2025-06-30` cutoff):** Both `Protenix-v1` and `OpenBind-0` saw `137/142` (`96.5%`) of `ZIKV-Bench-142` and `149/154` closed `P4_3 2 2` holos during pre-training ([`MODEL_PROVENANCE.json`](results/audit/MODEL_PROVENANCE.json)). Only `5` post-cutoff `P4_3 2 2` crystals (`Batch-0`) and `17` total (`unseen17`) remain for local out-of-distribution checks.
- **Frozen submission physics simplifications:** The shipped `submission.zip` used vacuum `MMFF94s` (`dielModel=1`) with `B:HIS51 = HID` during Stage-08 `E2` soaking (`73` targets) and `v1` cutout settings in Track 1 (`124` targets). Newer controls (`--soak-v2`, `--core-v22-hardened`, `--his51-state hip`, `v2_physics=True`) live in the codebase as opt-in flags rather than in the frozen archive.
- **Unresolved failure modes:** On public-200 evaluation, `54/200` targets still miss the `< 1.5 Å` and `> 0.80` bar. Stage-10 prospective risk triage flags `89` Track-2 engine-disagreement splits and `31` shared blind spots across Blind-400 where consensus and local minimization fail to recover the bound pose.

## Compute, Timeline, AI Disclosure, and Acknowledgments

- **Development sprint vs. pipeline runtime:** The five-day window (`2026-12-10 15:51:30 UTC` first validated submission to `2026-12-16 01:07 UTC` final submission) reflects human research time. It covers ideation, generating and testing hypotheses, auditing failures, and writing and rewriting code—not compute duration. Running the finished pipeline is much faster. Recorded telemetry logs `22.2` GPU-hours total across all six Stage-07 co-folding chunks on free [Google Colab](https://colab.research.google.com/) NVIDIA L4 GPUs (`3.1–4.4 h` per chunk; `3.45 GiB` peak VRAM). Running those six independent chunks in parallel finishes Stage 07 in `~4.4 h` wall-clock. All CPU stages ran on one Linux desktop (`Intel Core i9-12900K`, `16` cores / `24` threads, `32 GB` RAM, `NVIDIA GeForce RTX 3060 Ti` `8 GiB`). Prep stages take minutes: `89 s` for Stage-02 analysis, `79 s` for Stage-04 compatibility, and `5.8 min` for `A5` merges. Stage-08 CPU replay takes `~25 min` on `12` cores (`46.6 s` final release, `3.7 s` isolated `MDAnalysis`). Stage-09 offline checks finish in `~40 s`. Track-1 `GFN2-xTB+ALPB` refinement runs in parallel on the same desktop CPUs (its elapsed time is not logged in tracked telemetry).
- **AI assistance disclosure:** We used **Gemini Neon** and **Carbon** extensively to help generate code and written documentation throughout this repository. We designed all experiments, hypotheses, scientific ideas, and modeling decisions ourselves.
- **Due diligence and bug reports:** Even with `24` automated test modules, `7` structural release gates, and manual audits, mistakes can still slip into a codebase built at this pace. Open an issue if you spot an error, discrepancy, or broken command, and we will fix it promptly.
- **Perspective on pose prediction:** Reaching `73.0%` (`146/200`) still leaves roughly a quarter of blinded targets unsolved. Substantial work remains in structure-based pose prediction. Lasting progress depends on physical understanding, crystallographic care, and domain expertise rather than chasing small gains through iterative A/B tuning on a public leaderboard.
- **Acknowledgments:** At the University of Pittsburgh, we thank [Dr. Andrea Berman](https://www.bermanlabpitt.org/) and Sanjana Parimi for their experimental expertise, and [Dr. Jacob Durrant](https://durrantlab.pitt.edu/), Nacef Guessaymi, and May Ahmed for their computational expertise. We also thank the [OpenADMET](https://openadmet.org/) and [OpenBind](https://openbind.uk/) Consortium hosts for organizing [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1) and releasing a well-curated public benchmark. This past week was a blast, and we had a lot of fun participating.

## Licensing and Citation

Source code, Snakemake workflows, scripts, configuration, vendored challenge validator, and container definitions carry an **Apache-2.0** license ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
Curated tables, telemetry ledgers, and documentation carry a **CC-BY-4.0** license ([`LICENSE-DATA`](LICENSE-DATA)); upstream challenge inputs, MSAs, and RCSB structures retain their `Apache-2.0`, `CC-BY-4.0`, and `CC0-1.0` terms per [`REUSE.toml`](REUSE.toml), [`data/README.md`](data/README.md), and [`CITATION.cff`](CITATION.cff).

All predictions, structures, and analyses are research and benchmarking artifacts provided "as is" without warranty or fitness for clinical or therapeutic use, governed solely by [`LICENSE`](LICENSE) and [`LICENSE-DATA`](LICENSE-DATA).
