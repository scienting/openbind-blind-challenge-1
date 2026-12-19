# Pipeline Walkthrough — Reproducing the Submission

This guide traces the exact commands behind [Scienting](https://scient.ing/)'s final [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1) submission (`results/releases/submission.zip`, `sha256: 730f804fb3f5...`, `73.0%` / `146/200` public-200 success, `400/400` [PoseBusters](https://github.com/maabuu/posebusters) `v0.6.5`).
Read [`stages/README.md`](stages/README.md) for equations, design guardrails, and physical caveats at each stage.
Check [`CHECKPOINTS.md`](CHECKPOINTS.md), [`data/README.md`](data/README.md), [`results/README.md`](results/README.md), and [`results/audit/checkpoint_manifest.json`](results/audit/checkpoint_manifest.json) for all `479` checkpoint digests.

## 0. Environment Setup, Modes, and Prerequisites

All core Python tooling (`Python 3.13`, `snakemake`, [`provsnap`](https://github.com/scienting/provsnap), `rdkit`, `gemmi`, `posebusters==0.6.5`, `MDAnalysis==2.11.0`, `ruff`, `mypy`, `pytest`) pins in [`pixi.toml`](pixi.toml) and [`pixi.lock`](pixi.lock).
The workflow in [`workflow/Snakefile`](workflow/Snakefile) runs in two explicit modes set by [`config/workflow.yaml`](config/workflow.yaml), plus opt-in Stage-10 audits:

| Mode / Workflow Target | Prerequisites on Disk | Runtime Environment | Scope |
|---|---|---|---|
| **Fresh-clone offline checks** (`check-all`, manifest, `verify-provenance`, `dag-check-gpu`, live `verify`) | Git clone only (`submission.zip` and `track1_physics_trunk.zip` tracked in Git) | Local `pixi run -e dev` | Lint, strict `mypy`, `226` tests (`~40 s`), `479` checkpoint checks, `195-aa` MSA hashes, live `submission.zip` certification, and `38`-job `full_gpu` DAG. |
| **`mode=replay`** (default, CPU-only) | `6` external input release assets (`6` co-folding chunk tarballs; `track1_physics_trunk.zip` tracked in Git) | Local `pixi run -e dev` or `containers/core_cpu.sif` | Verifies inputs, runs Stage-08 assembly (`base_assembly.zip` -> `submission.zip`), and clears Stage-09 gates. |
| **`mode=full_gpu`** (end-to-end) | Public Stage-07 weights at `/weights` + network for Stage-01 `provsnap` | `--use-singularity` (`core_cpu.sif`, `physics_soak.sif`, `cofold.sif`) | Fetches `955` raw files, rebuilds Stages `02`–`07`, runs generalized Stage-08 assembly, and certifies outputs. |
| **Opt-in Stage-10 audits** | Tracked `submission.zip` (`risk-triage-audit` also needs `logs/09_verification_passed.ok`, companion archives, and all `154` `receptors_154/*.pdb`; `run_postmortem_analysis` needs gitignored unblinded crystals, full leaderboard CSV, `base_assembly.zip`, and `6` co-fold tarballs) | `pixi run -e dev` (`pocket_prior`, `stage0_gate`), `pixi run -e gnina-audit` (`risk-triage-audit`), or `pixi run -e default` / `-e physics` (`postmortem`) | Runs `GATE-001`, soft receptor-state prior, post-hoc zero-leaderboard risk triage, or the unblinded `11`-Parquet post-mortem audit. |

### Fresh-Clone Offline Smoke Checks (Zero External Archives)

Run these commands right after cloning to verify code quality, OpenStructure parity, offline MSA hashes, and the `full_gpu` DAG:

```bash
# Install the locked developer and verification environment:
pixi install --locked -e dev

# Run ruff, strict mypy, and all 226 offline pytest items (~40 s):
pixi run -e dev check-all

# Verify all 479 Stage 01-10 checkpoint entries and tracked SHA-256 digests:
pixi run -e dev python scripts/build_checkpoint_manifest.py --check

# Verify Stage-01 lockfile presence and offline 195-aa MSA SHA-256 hashes (< 2 s):
pixi run -e dev verify-provenance

# Dry-run the full 38-job end-to-end DAG (succeeds on a fresh clone):
pixi run -e dev dag-check-gpu
```

### Companion Release Assets and Replay Boundary

In `mode=replay`, Snakemake consumes Git-tracked [`results/releases/track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip) plus **`6`** external raw co-folding chunk tarballs to reproduce `base_assembly.zip` (the `7`th external `release_asset`) and Git-tracked [`results/releases/submission.zip`](results/releases/submission.zip).
GitHub Releases mirrors all `9` archives listed in [`CHECKPOINTS.md`](CHECKPOINTS.md).
Download those `6` external chunk tarballs from GitHub Releases into their relative paths before inspecting the replay DAG; `pixi run -e dev dag-check` fails with `MissingInputException` on a fresh clone:

```bash
# Dry-run mode=replay after placing the 6 co-folding chunk tarballs on disk:
pixi run -e dev dag-check
```

One post-freeze boundary applies on `HEAD`.
Post-submission gate hardening unconditionally added Proline-aware peptide (`|d_pep - ideal| <= 0.15 Å`), `omega`, and `ILE`/`THR` `CB` checks to `gates.check_protein_bond_integrity`.
Because `scripts/select_and_assemble.py` calls that gate in Policy `(a)`, rebuilding `base_assembly.zip` from raw chunk tarballs on `HEAD` rejects `blind_challenge_294` and `blind_challenge_339` directly instead of matching the pre-hardening archive (`2eeebd3e...`).
To replay `apply_hygiene_rules` and `build_submission` byte-identically against `2eeebd3e...` on `HEAD`, place pinned `base_assembly.zip` on disk alongside Git-tracked [`base_assembly.telemetry.json`](results/releases/base_assembly.telemetry.json) (see [`stages/08_assembly/README.md`](stages/08_assembly/README.md)).

### Local Pixi vs. Apptainer Execution (HPC)

Every Snakemake rule binds to an Apptainer `.sif` image declared in [`config/workflow.yaml`](config/workflow.yaml).
Passing `--use-singularity` enters those pinned containers; omitting it executes rules directly in your active shell.

Omitting `--use-singularity` works locally inside `pixi run -e dev` for `mode=replay` and all `core_cpu.sif` rules.
It fails on the three `mode=full_gpu` CPU rules bound to `physics_soak.sif` (`prepare_protomers`, `build_soak_shells`, `build_track1_physics_trunk`), because `-e dev` omits `openmm`, `ambertools`, and `xtb`.
Conversely, Pixi `-e physics` omits `snakemake`, so standalone script calls (`pixi run -e physics python ...`) work locally without containers, while full Snakemake `mode=full_gpu` runs require `--use-singularity`.
See [`containers/README.md`](containers/README.md) for Apptainer/Docker builds, `%test` checks, and `/weights` mounts.

---

## Stage 01 — Cryptographic Input Acquisition and Offline MSA Provenance

**Rules:** [`workflow/rules/01_data.smk`](workflow/rules/01_data.smk) · **Docs:** [`stages/01_data/README.md`](stages/01_data/README.md) · **Checkpoints:** [`CHECKPOINTS.md`](CHECKPOINTS.md) · [`data/README.md`](data/README.md)

Three [`provsnap`](https://github.com/scienting/provsnap) recipes under `data/manifests/` pin wwPDB weekly release `2026_50` (`as_of = 2026-12-09`) and the Hugging Face challenge snapshot (`5dd31e1f...`), locking all `955` raw upstream files (`~246 MB`):

| Recipe / Lockfile (`data/manifests/`) | Pinned Upstream Scope | Raw Files |
|---|---|---:|
| `openbind1_inputs.{toml,lock}` | Hugging Face `openadmet/openbind-blind-challenge-1` + `237` ZIKV NS3 protease PDBs (`zikv_pdb_ids.txt`) | `711` |
| `flavivirus_homolog_holo.{toml,lock}` | `6` closed flavivirus homolog holos (`2YOL`, `3E90`, `5IDK`, `6MO0`, `6MO1`, `6MO2`) | `28` |
| `zikv_ccd.{toml,lock}` | Chemical Component Dictionary (CCD) ligand definitions across all `237` ZIKV entries | `216` |

Verify the ZIKV PDB list (`80%` identity over the canonical `156-aa` NS3 domain) and run Stage 01:

```bash
# 1. Verify data/manifests/zikv_pdb_ids.txt against live RCSB Search API v2 (network, read-only):
pixi run -e dev python scripts/fetch_zikv_pdb_ids.py --as-of 2026-12-09 --check

# 2. Dry-run Stage 01 in both modes:
pixi run -e dev snakemake -n --cores 1 logs/01_provenance_verified.ok
pixi run -e dev snakemake -n --cores 1 logs/01_provenance_verified.ok --config mode=full_gpu

# 3. Run offline lockfile + 195-aa MSA SHA-256 verification (mode=replay, < 2 s):
pixi run -e dev snakemake --cores 1 logs/01_provenance_verified.ok

# 4. (Optional, full_gpu) Sync & export all 955 raw files into data/raw/ and audit:
pixi run -e dev snakemake --cores 4 logs/01_provenance_verified.ok --config mode=full_gpu
```

Direct lockfile checks split into two tasks.
Run `pixi run -e dev data-licenses` offline against `.lock` files, whereas `pixi run -e dev data-verify` checks blob digests in a synced local `provsnap` store (populated by `provsnap sync` or Step 4 above).

---

## Stages 02–05 — Structure Analysis, Holo Library, Triage, and Soak Shells

**Rules:** [`02_structure_analysis.smk`](workflow/rules/02_structure_analysis.smk) · [`03_holo_library.smk`](workflow/rules/03_holo_library.smk) · [`04_triage_and_splits.smk`](workflow/rules/04_triage_and_splits.smk) · [`05_soak_and_hotspots.smk`](workflow/rules/05_soak_and_hotspots.smk)

Eighteen single-script rules cover Stages `02`–`05` (`5 + 4 + 5 + 4`).
Core outputs already sit in Git for `mode=replay`; full regeneration runs under `mode=full_gpu`:

| Stage | Guide | Outputs and Operational Guardrails |
|---|---|---|
| **02** | [`02_structure_analysis`](stages/02_structure_analysis/README.md) | Evaluates `243` raw mmCIFs (`309` protease units) in native crystal frames for `2Fo-Fc`, `Fo-Fc` (`pdbx_DELFWT`/`pdbx_DELPHWT`), and symmetry contacts while aligning to `7H2O.pdb`; writes `15` tracked Parquets, [`crystallographic_stats.json`](results/audit/crystallographic_stats.json), and `4` explicit-target Mol\* `.mvsx` scenes (`26`-connected `P4_3 2 2` channels, [`molstar_style.yaml`](config/molstar_style.yaml)). |
| **03** | [`03_holo_library`](stages/03_holo_library/README.md) | Curates `187` clean S1 ligands (`185` unique PDBs), standardizes `154` closed WT `P4_3 2 2` receptors (`1,476` heavy atoms), and freezes `ZIKV-Bench-142`. |
| **04** | [`04_triage_and_splits`](stages/04_triage_and_splits/README.md) | Builds zero-leakage splits, routes Blind-400 (`122` locked Track-1 vs. `278` unlocked Track-2 in `data/triage/blind400_starting_structure_map.csv`), and audits `pH 4.8` protonation. |
| **05** | [`05_soak_and_hotspots`](stages/05_soak_and_hotspots/README.md) | Builds the `154`-receptor water manifest, `131`-DMSO MSCS hotspots, `ACE`/`NME`-capped 6-span `P4_3 2 2` wall, and OpenMM `pH 4.8` soak shells (`B:HIS51 = HID` in frozen Track-2 vs. `HIP` in Track-1; opt-in `--his51-state hip`). |

```bash
# Run Stage-02 structure analysis directly (requires data/raw/ ~246 MB from Stage 01;
# pass --skip-lock-verify if the local provsnap store is offline):
pixi run -e dev python scripts/analyze_structures.py

# Dry-run all 20 Stage 01 -> 05 jobs in mode=full_gpu (-F forces regeneration of
# tracked checkpoints on a fresh clone):
pixi run -e dev snakemake -n -F --cores 4 \
  results/audit/crystallographic_stats.json \
  data/holo_library/receptors_soak_ph48/7H2O.pdb \
  data/holo_library/zicpro_mscs_hotspots.json \
  data/triage/protomer_pairs_175.json \
  --config mode=full_gpu
```

Live execution requires Singularity.
When removing `-n` above, pass `--use-singularity --singularity-args "--bind $PWD"` so `prepare_protomers` and `build_soak_shells` execute inside `containers/physics_soak.sif` (`openmm` is absent from `-e dev`).

---

## Stage 06 — Track-1 Semiempirical QM Trunk (`cQM-IntCycle`) and Clean Quadrant Medoids

**Rules:** [`workflow/rules/06_physics_trunk.smk`](workflow/rules/06_physics_trunk.smk) · **Docs:** [`stages/06_physics_trunk/README.md`](stages/06_physics_trunk/README.md)

Track 1 produces Git-tracked [`results/releases/track1_physics_trunk.zip`](results/releases/track1_physics_trunk.zip) (`sha256: a9272c59fc0b...`, `12.28 MB` / `11.71 MiB`, `12,283,020` bytes), a **`400`-target** fixed-charge `GFN2-xTB+ALPB` and dual-`Tyr161` `cQM-IntCycle` archive.
Stage 08 pulls all `124` Policy `(c)` complexes shipped in `submission.zip` from that trunk: `122` locked S1 targets (`103` `v8_sub1` cQM + `19` `v6`) plus `2` `v8_sub1` reverts (`blind_challenge_192`, `blind_challenge_372`).
Cutouts in `xtb_cutout.py` use single-atom H link caps, and `amber_prep.py` assigns `B:HIS51 = HIP` (`+1`).

Stage 06 also fixes the `7` clean `P4_3 2 2` quadrant medoids (`7H1T`, `7I9N`, `7H26`, `7IA8`, `7H28`, `7H2O`, `7ZLC`).
Four crystal receptors stay banned: outliers `7H22`, `7I9Q`, and `7I9O`, plus low-resolution redundancy exclusion `7IAD` (`2.35 Å`, mean `B = 59.1 Å²`).
Note that the archived `105` `v8_sub1` shards ran at commit `83231a3` (`mcs_heavy_indices=None`), whereas `HEAD` adds optional `mcs_atom_indices` tethers and opt-in `v2_physics`/`v2_boundary` flags; exact match to `a9272c59fc0b...` therefore requires `mode=replay`.

```bash
# Replay mode (track1_physics_trunk.zip is tracked in Git): verify 400 PDBs + SHA-256:
pixi run -e dev snakemake --cores 1 logs/06_physics_trunk_verified.ok

# Full end-to-end mode: rebuild the 400-target Track-1 archive inside physics_soak.sif:
pixi run -e dev snakemake --cores 8 --use-singularity --singularity-args "--bind $PWD" \
  logs/06_physics_trunk_verified.ok --config mode=full_gpu
```

---

## Stage 07 — Dual-Engine Template-Free Co-Folding (`5,560` CIFs) and A5 Merges

**Rules:** [`workflow/rules/07_cofolding.smk`](workflow/rules/07_cofolding.smk) · **Docs:** [`stages/07_cofolding/README.md`](stages/07_cofolding/README.md)

Stage 07 folds all `278` unlocked targets across six chunks (`47 × 5 + 43`) with two unmodified public checkpoints.
Both engines disable protein templates and read identical frozen `195-aa` `.a3m` caches:

- **`Protenix-v1`** (`protenix_base_20250630_v1.0.0`, `protenix==2.0.0`): `10` seeds × `1` sample = `10` poses/target (`--use_template false --use_tfg_guidance false --sample 1 --use_seeds_in_json true`; reads `.a3m` paths from each chunk JSON).
- **`OpenBind-0` OpenFold3** (`of3-ob-2025-06-30-174k.pt`, `openfold3==0.5.1`): `5` seeds × `2` samples = `10` poses/target (`--use_templates false --use_msa_server false`).

Reference NVIDIA L4 runs peaked at `3.45 GiB` VRAM (`3.1–4.4 h`/chunk, `22.2 h` total).
Alongside `81` `A5` two-fragment crystallographic tie-breakers (`0/276` direct co-fold wins, `0/400` overall), Stage 07 outputs `5,560` raw mmCIFs (`256.81 MB` / `244.91 MiB`, `256,809,583` bytes across six tarballs pinned in [`results/cofold_chunks/SHA256SUMS.txt`](results/cofold_chunks/SHA256SUMS.txt)).
Rule `run_cofold_chunk` passes `--skip-inline-relax`, skipping legacy inline helper `E3` (`0/400` `E3` coordinates in `submission.zip`).

```bash
# Replay mode (requires all 6 chunk tarballs on disk): verify SHA-256 digests:
pixi run -e dev snakemake --cores 1 logs/07_cofold_chunks_verified.ok

# Full GPU mode: re-execute all six chunks inside containers/cofold.sif:
pixi run -e dev snakemake --cores 4 --resources gpu=1 --use-singularity \
  --singularity-args "--nv --bind $PWD,/path/to/public_weights:/weights" \
  logs/07_cofold_chunks_verified.ok --config mode=full_gpu
```

---

## Stage 08 — `CORE v2.2` Consensus Selection, Hybrid Cascade, and Final Submission

**Rules:** [`workflow/rules/08_assembly.smk`](workflow/rules/08_assembly.smk) · **Docs:** [`stages/08_assembly/README.md`](stages/08_assembly/README.md)

Stage 08 maps all `5,560` raw mmCIFs onto `7H2O.pdb` and repairs `706` diffusion-inverted poses across `54` targets in-frame.
Surviving poses clear S1 containment and `>= 2.35 Å` `P4_3 2 2` clearance, rank under `Tyr161`-gated `CORE v2.2` (adapted from Broster et al., 2026), and enter the Hybrid `(a)/(b1)/(b2)/(c)` cascade.

Only one soak engine touched the submitted archive.
All `73/73` soaked complexes (`56` `(b1)` + `17` `(b2)`) run through Stage-08's RDKit BFGS all-`MMFF94s` frozen-shell solver (`E2` in `scripts/select_and_assemble.py`, vacuum `dielModel=1`, `B:HIS51 = HID`, `0.20/0.25 Å -> 0.45/0.45 Å` tether, 6-predicate rollback).
Opt-in hardening flags (`--soak-v2`, `--core-v22-hardened`, `--his51-state hip`) stay off by default; see [`stages/08_assembly/README.md`](stages/08_assembly/README.md) for `E1`–`E4` + `T1` attribution and the post-freeze Policy `(a)` boundary from Section 0.

Three sequential rules build and certify the final release:

1. **Base assembly** (`results/releases/base_assembly.zip`, `sha256: 2eeebd3e9144...`) — combines `123` Track-1 verbatim targets (`122` locked + borderline-T1 split `blind_challenge_192`) with `277` Stage-07 co-folded targets (from the `278` unlocked pool).
2. **Hygiene pass** (`scripts/apply_hygiene_rules.py`) — applies Rules `(a)+(b)` (`blind_challenge_372` lone-outlier revert; clean peptide siblings on `blind_challenge_294` and `blind_challenge_339`) and runs live isolated `MDAnalysis==2.11.0` validation.
3. **Final release and certification** (`scripts/build_final_release.py`) — applies existing-pool medoid arbitration on `4` targets (`blind_challenge_067`, `137`, `354`, `356`; generalized Policy `(a)` arbitration in `mode=full_gpu`) and 4-way certification with live isolated `MDAnalysis==2.11.0`. Leaves `393/400` PDBs byte-identical to `base_assembly.zip` and emits `results/releases/submission.zip` (`sha256: 730f804fb3f5...`) plus [`results/releases/submission.telemetry.json`](results/releases/submission.telemetry.json).

```bash
# Dry-run Stage 08 (requires the 6 co-folding chunk tarballs on disk):
pixi run -e dev snakemake -n --cores 12 results/releases/submission.zip

# Execute CPU replay of Stage 08 (~25 min on 12 cores; see Section 0 for pinned base_assembly.zip):
pixi run -e dev snakemake --cores 12 results/releases/submission.zip
```

---

## Stage 09 — Independent Certification, Scorer Parity, and Test Suite

**Rules:** [`workflow/rules/09_verification.smk`](workflow/rules/09_verification.smk) · **Docs:** [`stages/09_verification/README.md`](stages/09_verification/README.md) · **Certification:** [`results/SUBMISSION_CERTIFICATION.md`](results/SUBMISSION_CERTIFICATION.md)

Every PDB in `results/releases/submission.zip` clears seven orthogonal release gates:

- `PoseBusters v0.6.5` `redock` (`27` non-RMSD checks, `400/400`).
- Dual-topology explicit `CONECT` and CONECT-stripped `proximityBonding=True` bonding (`400/400`).
- Isolated `MDAnalysis==2.11.0` official validator ([`resources/openbind_tutorial/structure_validation.py`](resources/openbind_tutorial/structure_validation.py), `400/400`).
- Cleared-tag IUPAC-2013 3D stereochemistry (`400/400`).
- Proline-aware peptide, covalent bond, `omega`, and `ILE`/`THR` `CB` chirality integrity (`0` violations).
- Live `gemmi` `P4_3 2 2` symmetry-mate clearance (`>= 2.35 Å`, `0` clashes).
- Receptor hygiene (`0` banned receptors, `0.000000 Å` locked-122 drift) and PDB formatting (`n_ter == 2`, `0` metadata leaks).

Verify what each Stage-09 command actually runs.
Inside [`workflow/rules/09_verification.smk`](workflow/rules/09_verification.smk), `certify_submission_archive` checks the `submission.zip` SHA-256 and the live Stage-08 certification ledger in `submission.telemetry.json`.
Rules `run_pytest_suite` and `run_static_checks` execute all `226` pytest items (`10/10` OpenStructure `2.12.0` parity), `ruff`, and strict `mypy`.
Standalone CLI checks cover less ground.
Calling `scienting-openbind1 verify --posebusters` runs **MDAnalysis-free** `validate_submission_zip` (`gemmi`, `RDKit`, and `PoseBusters`).
That CLI skips Gate 2 (isolated official `MDAnalysis`) and Gate 6 (banned receptors and locked-122 drift); see [`stages/09_verification/README.md`](stages/09_verification/README.md) for full `MDAnalysis` re-verification via `scripts/package_and_verify_submission.py`.

```bash
# Run the full Stage-09 verification gate via Snakemake (submission.zip is tracked in Git):
pixi run -e dev snakemake --cores 12 logs/09_verification_passed.ok

# Live MDAnalysis-free re-check (gemmi + RDKit + PoseBusters PB-27) on tracked submission.zip:
pixi run -e dev scienting-openbind1 verify --posebusters results/releases/submission.zip

# Run static checks, all 226 pytest items (10/10 OST 2.12.0 parity), and the manifest audit:
pixi run -e dev check-all
pixi run -e dev python scripts/build_checkpoint_manifest.py --check
```

---

## Stage 10 (Opt-In) — Falsification, Receptor-State Prior, Risk-Triage, and Post-Mortem Audits

**Rules:** [`workflow/rules/10_audits.smk`](workflow/rules/10_audits.smk) · **Docs:** [`stages/10_audits/README.md`](stages/10_audits/README.md)

All four Stage-10 audits stay disabled by default in [`config/workflow.yaml`](config/workflow.yaml) so canonical replay stays byte-identical.
Because [`results/releases/submission.zip`](results/releases/submission.zip) is tracked in Git, `pocket_prior` and `stage0_gate` run directly on a fresh clone.
Always pass Snakemake **`-f`** here—never `-F`—so Snakemake forces only the single audit rule instead of rebuilding Stages `01`–`09`.

The third audit (`risk-triage-audit`) executes strictly post-hoc downstream of `logs/09_verification_passed.ok` inside the isolated `gnina-audit` Pixi environment with zero leaderboard access (`sys.addaudithook`).
Rebuilding that audit requires three local prerequisites.
Ensure `logs/09_verification_passed.ok` (from `replay`), companion Stage-06/07/08 archives, and all `154` standardized receptors under `data/holo_library/receptors_154/*.pdb` (from `mode=full_gpu`) exist first.
Mind the threshold: risk triage flags failures at `BiSyRMSD >= 2.0 Å` or `lDDT-PLI <= 0.80`, looser than the official `< 1.5 Å` leaderboard cutoff.

The fourth audit (`run_postmortem_analysis`) evaluates frozen `submission.zip` and `track1_physics_trunk.zip` against locally staged, gitignored unblinded crystals (`data/raw/structure-dataset-unblinded/`) and the full `56`-entry leaderboard (`data/raw/structure_leaderboard_rpahli8m.csv`), writing `11` coordinate-free Parquets under `data/processed/postmortem_*.parquet` and [`results/audit/postmortem_summary.json`](results/audit/postmortem_summary.json).
Supply pinned `base_assembly.zip` and the `6` co-fold chunk tarballs alongside `--require-release-assets` to include the `5,560`-pose co-fold oracle and `+7` surgical-patch audits, and use `pixi run -e physics` with `--write-s5-pb27-audit --write-cofold-pool-pb27-audit --pb27-only` to regenerate both standalone PoseBusters `v0.6.5` ledgers without unblinded crystals.

```bash
# Soft Tyr161/Asp129 receptor-state prior audit (forces only this rule):
pixi run -e dev snakemake -f --cores 4 results/audit/pocket_prior_summary.json

# GATE-001 Stage-0 archive check (fail-closed without --metrics-json; see stages/10_audits/README.md):
pixi run -e dev snakemake -f --cores 4 results/audit/stage0_verdict.json

# Post-hoc zero-leaderboard failure-risk triage (isolated gnina-audit env; installs gnina v1.3.3;
# requires logs/09_verification_passed.ok, companion archives, and all 154 receptors_154/*.pdb):
pixi run -e gnina-audit risk-triage-audit

# Unblinded Stage-10 post-mortem audit (requires gitignored unblinded crystals, full leaderboard CSV,
# and release assets when passing --require-release-assets; see stages/10_audits/README.md):
pixi run -e default python scripts/run_postmortem_analysis.py --require-release-assets --workers 8
```
