# Data Directory Guide

This directory holds the inputs, lockfiles, offline MSAs, crystallographic priors, triage tables, benchmark fixtures, and Stage-10 post-mortem analytics used across Stages `01`–`05` and `10`.
Lightweight inputs and curated tables live in Git, so CPU replay (`mode=replay`) runs offline out of the box.
Raw exports, unblinded post-mortem PDB/leaderboard files, and full receptor mirrors stay gitignored and regenerate under `mode=full_gpu`.
See [`CHECKPOINTS.md`](../CHECKPOINTS.md) for the `473`-entry SHA-256 index and [`WALKTHROUGH.md`](../WALKTHROUGH.md) for execution commands.

## Directory Map

| Subfolder | Stage(s) | Storage Class | Role |
|---|---|---|---|
| [`manifests/`](manifests/) | `01` | Tracked (`8` files) | [`provsnap`](https://github.com/scienting/provsnap) recipes (`.toml`), lockfiles (`.lock`), and pinned PDB ID lists covering `955` raw upstream files. |
| [`msa/`](msa/) | `01` | Tracked (`9` files) | Frozen offline `195-aa` (`NS2B A:50–88` + `NS3 B:16–171`) `.a3m` cache (`4` canonical files + `4` OpenFold3 symlinks) and SHA-256 manifest. |
| [`processed/`](processed/) | `02`, `10` | Tracked (`22` Parquets) | `15` Stage-02 native-frame crystallographic Parquets plus `7` Stage-10 coordinate-free post-mortem Parquets (`postmortem_*.parquet`). |
| [`holo_library/`](holo_library/) | `01`, `03`–`05` | Selective + on-demand | Canonical `7H2O`, apo `29HN`, categorized mmCIF catalog, `187` aligned S1 ligands, symmetry walls, waters, `131`-DMSO MSCS hotspots, and selectively tracked receptors/soak shells. |
| [`triage/`](triage/) | `01`, `04`, `05` | Tracked (`11` files) | Official Blind-400 SMILES input, S1 chemical triage, Track-1 (`122`) vs. Track-2 (`278`) routing map, compatibility tables, and `pH 4.8` protomer/tautomer tables. |
| [`benchmark_142/`](benchmark_142/) | `03`, `04` | Tracked (`13` files) + on-demand | Frozen `ZIKV-Bench-142` targets, zero-leakage splits, post-`2025-06-30` `unseen17` manifest, and `10` OpenStructure `2.12.0` parity JSONs under [`ost_parity/`](benchmark_142/ost_parity/). |
| `raw/` | `01`, `10` | On-demand (gitignored) | [`provsnap`](https://github.com/scienting/provsnap)-exported RCSB mmCIFs, SF-mmCIFs, CCDs, and Hugging Face CSV (`955` raw files, `~246 MB`) plus local opt-in unblinded post-mortem structures and full leaderboard CSV. |
| `interim/` & `validation/` | `06`, `10` | On-demand (gitignored) | Stage-06 Track-1 physics scratch (`data/interim/track1_physics/`) and optional Stage-10 `unseen17` cache (`data/validation/unseen17/`). |

## Why Four Receptor Paths Exist (`data/holo_library/`)

Tracking every 154-structure receptor mirror and raw mmCIF copy would add over `120 MB` of redundant PDBs to Git. Git tracks only the reference, medoid, and Track-1 structures required for `mode=replay` and offline tests. The remaining structures regenerate under `mode=full_gpu`.

Four paths under `data/holo_library/` hold `7H2O` (and companion receptors) at distinct processing stages:

| Path | Tracked / Full | `7H2O` Composition | Stage & Role |
|---|---|---|---|
| [`ref_7h2o_canonical.pdb`](holo_library/ref_7h2o_canonical.pdb) | `1` / `1` | `1,476` heavy (`0` H, no `CRYST1`) | Stage-01 canonical `195-aa` alignment frame bootstrapped from raw `7H2O` mmCIF (byte-identical to `receptors_154/7H2O.pdb`). |
| [`receptors/`](holo_library/receptors/) | `5` / `5` | `1,476` heavy (`+1` dummy `P 1` `CRYST1` line) | Stage-03 pre-standardization `5`-state panel (`7H1T`, `7H26`, `7H2O`, `7IA8`, `7ZLC`) still read by Stage-04 triage and split scripts. |
| [`receptors_154/`](holo_library/receptors_154/) | `10` / `154` | `1,476` heavy (`0` H, no `CRYST1`) | Stage-03 standardized closed WT `P4_3 2 2` pool (`7` clean medoids + `3` Track-1 receptors tracked; `144` regenerated in `mode=full_gpu`). |
| [`receptors_soak_ph48/`](holo_library/receptors_soak_ph48/) | `7` / `154` | `3,359` total (`1,686` heavy + `1,673` `pH 4.8` H; `B:HIS51 = HID`) | Stage-05 OpenMM crystal-soak shells for Stage-08 `E2`: `ACE`/`NME`-capped Chains `A`/`B` (`+10` heavy), `ACE`/`NME`-capped 6-span `P4_3 2 2` wall (`Chains D..I`, `195` heavy), and `5` `Chain W` waters (`147` plus `receptors_prot_ph48/` regenerated in `mode=full_gpu`). |

## Key Entry Points by Subfolder

- **Input locks ([`manifests/`](manifests/), [Stage 01](../stages/01_data/README.md)):** Three [`provsnap`](https://github.com/scienting/provsnap) recipe/lockfile pairs pin wwPDB release `2026_50` (`as_of = 2026-12-09`) and the Hugging Face challenge snapshot. They cover [`openbind1_inputs`](manifests/openbind1_inputs.toml) (`237` ZIKV PDBs + Blind-400 CSV, `711` files), [`flavivirus_homolog_holo`](manifests/flavivirus_homolog_holo.toml) (`6` homolog holos, `28` files), and [`zikv_ccd`](manifests/zikv_ccd.toml) (`216` CCD definitions). Exact PDB ID lists sit in [`zikv_pdb_ids.txt`](manifests/zikv_pdb_ids.txt) and [`flavivirus_homolog_pdb_ids.txt`](manifests/flavivirus_homolog_pdb_ids.txt).
- **Offline MSA cache ([`msa/`](msa/), [Stage 01](../stages/01_data/README.md)):** [`195aa/chain_A/`](msa/195aa/chain_A/) and [`195aa/chain_B/`](msa/195aa/chain_B/) store four canonical `.a3m` files (`pairing.a3m`, `non_pairing.a3m`) and four OpenFold3 symlinks (`colabfold_paired.a3m`, `colabfold_main.a3m`). [`195aa/manifest.json`](msa/195aa/manifest.json) pins their SHA-256 digests. Both co-folding engines read this cache offline without templates.
- **Native-frame and post-mortem analytics ([`processed/`](processed/), [Stage 02](../stages/02_structure_analysis/README.md), [Stage 10](../stages/10_audits/README.md)):** [`scripts/analyze_structures.py`](../scripts/analyze_structures.py) builds `15` Stage-02 Parquet tables alongside [`results/audit/crystallographic_stats.json`](../results/audit/crystallographic_stats.json).
  [`scripts/run_postmortem_analysis.py`](../scripts/run_postmortem_analysis.py) builds `7` coordinate-free Stage-10 post-mortem Parquet tables (`postmortem_per_target.parquet`, `postmortem_unblinded_crystals.parquet`, `postmortem_confidence_calibration.parquet`, `postmortem_risk_coverage.parquet`, `postmortem_stratified_breakdown.parquet`, `postmortem_leaderboard.parquet`, and `postmortem_physics_vs_cofold.parquet`) alongside [`results/audit/postmortem_summary.json`](../results/audit/postmortem_summary.json).
- **Crystallographic priors ([`holo_library/`](holo_library/), [Stages 03–05](../stages/03_holo_library/README.md)):** [`pdb_000029hn.cif.gz`](holo_library/pdb_000029hn.cif.gz) provides the apo `P4_3 2 2` lattice reference for periodic symmetry-clearance gating and Stage-06 Track-1 builds. This folder also stores [`mmcif_categorized/CATALOG.csv`](holo_library/mmcif_categorized/CATALOG.csv) (`243` entries), [`s1_holo_catalog.csv`](holo_library/s1_holo_catalog.csv), [`aligned_s1_ligands/`](holo_library/aligned_s1_ligands/) (`187` aligned SDFs), [`p4322_symwall_6span_capped.pdb`](holo_library/p4322_symwall_6span_capped.pdb), [`water_manifest_154.json`](holo_library/water_manifest_154.json), and [`zicpro_mscs_hotspots.json`](holo_library/zicpro_mscs_hotspots.json) (`131` orthosteric DMSO instances).
- **Routing and ligand prep ([`triage/`](triage/), [Stages 04–05](../stages/04_triage_and_splits/README.md)):** [`openbind-blind-challenge-1-TEST-BLINDED.csv`](triage/openbind-blind-challenge-1-TEST-BLINDED.csv) supplies the `400` blinded challenge ligands. S1 chemical triage ([`blind400_triage.csv`](triage/blind400_triage.csv)), Track-1 (`122`) vs. Track-2 (`278`) routing ([`blind400_starting_structure_map.csv`](triage/blind400_starting_structure_map.csv)), compatibility matrices, and `pH 4.8` preparation tables ([`ligand_prep_telemetry.csv`](triage/ligand_prep_telemetry.csv), [`protomer_pairs_175.json`](triage/protomer_pairs_175.json), [`ring_nh_tautomers_blind400.json`](triage/ring_nh_tautomers_blind400.json)) sit alongside it.
- **Benchmark and scorer parity ([`benchmark_142/`](benchmark_142/), [Stages 03–04](../stages/03_holo_library/README.md)):** [`targets.csv`](benchmark_142/targets.csv) freezes the `142`-target non-covalent `P4_3 2 2` benchmark. [`benchmark_splits.json`](benchmark_142/benchmark_splits.json) defines zero-leakage Crystal-LOO, Series-LOO, and temporal splits, while [`unseen17_manifest.csv`](benchmark_142/unseen17_manifest.csv) pins the post-`2025-06-30` `17`-crystal holdout. Under [`ost_parity/`](benchmark_142/ost_parity/), `10` OpenStructure `2.12.0` JSONs verify lDDT-LP scorer parity in [`tests/test_lddt_lp.py`](../tests/test_lddt_lp.py).

## Data & Artifact Licensing

Per-path terms match [`REUSE.toml`](../REUSE.toml) and [`LICENSE-DATA`](../LICENSE-DATA) so upstream attributions stay intact:

| Path Scope | License | Rights Holder / Attribution |
|---|---|---|
| `data/manifests/**` | `Apache-2.0` | `2026 Scienting` (`provsnap` recipes, lockfiles, and PDB ID lists) |
| `data/triage/openbind-blind-challenge-1-TEST-BLINDED.csv` | `Apache-2.0` | [OpenADMET](https://openadmet.org/) / [OpenBind](https://openbind.uk/) Consortium (official challenge input SMILES) |
| `data/msa/195aa/**` | [`CC-BY-4.0`](https://creativecommons.org/licenses/by/4.0/) | `UniProt Consortium (UniRef30) / ColabFoldDB (Steinegger Lab) / Scienting` (filtered to `195-aa` construct, zero templates, anonymized headers) |
| `data/processed/**` & Scienting-curated tables (`triage/` `.csv`/`.csv.gz`/`.json`, `benchmark_142/**`, `holo_library/*.{csv,json}`, `CATALOG.csv`) | `CC-BY-4.0` | `2026 Scienting` |
| Upstream RCSB PDB coordinates (`holo_library/{receptors,receptors_154,receptors_soak_ph48,aligned_s1_ligands}/**`, `holo_library/*.pdb`, `pdb_000029hn.cif.gz`, `raw/` wwPDB exports) | `CC0-1.0` | `RCSB PDB Contributors / Worldwide Protein Data Bank (wwPDB)` |

## Verification

```bash
# Verify SHA-256 digests and sizes of every tracked file under data/ and results/ (including .lock files):
pixi run -e dev python scripts/build_checkpoint_manifest.py --check

# Verify offline 195-aa MSA SHA-256 digests and Stage-01 lockfile presence (mode=replay):
pixi run -e dev verify-provenance

# Audit lockfile JSON checksums and (when data/raw/ is populated) all 955 raw file digests:
pixi run -e dev python scripts/verify_provenance.py --scope v2-active --no-write
```
